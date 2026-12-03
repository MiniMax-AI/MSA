/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// ATTN on the tensor cores, page-centric (MegaAttention numerics per split: S = Q . QMUL4(K),
// P = exp2(s c - m c + log2 448) -> E4M3, l = sum of FP32 P, O = P . QMUL4(V)), and the row pairs'
// merge.
//
// Row R = 8 b + r is served by the CTA pair (cluster) 2 R, 2 R + 1: rank k runs the row's slots 8 k
// .. 8 k + 7 as one-row items on its worker groups (one item per selected page: the row's Q block
// (16 heads) times the page's decoded keys, the softmax per head, P times the decoded values, and
// the split's unnormalized BF16 (O * scale_v) with (m, l) staged in tensor memory). The two CTAs
// then exchange the staged words of each other's heads through distributed shared memory and each
// merges heads 8 k .. 8 k + 7 of the row's 16 splits in slot order into the MXFP8 output (o_out,
// o_sf_out in the 128x4 scale layout), read back by OPROJ.
#pragma once

#include "tc_score.cuh"

namespace mega_attention_b3_8::MEGA_ATTENTION_NS::attn {

// Scratch (after SCORE: the whole region is free): a 16 KB base region at kQTile (the row's Q block
// lies in it, kQRow), then the group items' images (kGVImage ..).
constexpr uint32_t kQTile = 0;

struct AttnItem {
  int logical, physical;
  uint8_t slot[kRows]; // the slot of each row that selected the page (0xff: not selected)
};
// A group item (run_group_items) holds at most kGroupRows rows (row pairs: one); kTmemGroupCols
// sizes the per-group S / O columns by it.
constexpr int kGroupRows = 2;

// Output record r (dims 8 r .. 8 r + 7) of (row, head), see arena::kOutRec.
__device__ __forceinline__ uint8_t *out_rec(const Params &p, int row, int head, int r) {
  return p.arena + arena::kOutRec + ((size_t(row) * kHeads + head) * 16 + r) * 16;
}
// The same from the arena base (out-of-line callers read p.arena once: a reference to the kernel
// parameters is a generic load there, which a poll loop's asm memory clobbers would otherwise
// repeat before every record load).
__device__ __forceinline__ uint8_t *out_rec_at(uint8_t *arena_base, int row, int head, int r) {
  return arena_base + arena::kOutRec + ((size_t(row) * kHeads + head) * 16 + r) * 16;
}
// The merged E4M3 pair of this lane (dims 2 pair, 2 pair + 1 of the head, pair = 32 half + lane) as
// output records: lanes 4 j .. 4 j + 3 hold one record's eight dims (lane 4 j stores it with the
// group's scale code). Whole warp.
__device__ __forceinline__ void store_out_rec(const Params &p, int row, int head, int half,
                                              uint32_t q, uint32_t code, int lane, uint32_t tag) {
  const uint32_t n1 = __shfl_down_sync(0xffffffffu, q, 1), n2 = __shfl_down_sync(0xffffffffu, q, 2),
                 n3 = __shfl_down_sync(0xffffffffu, q, 3);
  if ((lane & 3) == 0)
    st_rec(out_rec(p, row, head, 8 * half + (lane >> 2)), q | (n1 << 16), n2 | (n3 << 16), code,
           tag);
}

// Every request's visible K / V pages fit a small L2 budget (18 KB per page): the producers
// prefetch them all after SCORE (see the kernel), so the copies after TOPK read L2.
constexpr int kKvPrefetchPages = 512;
__device__ __forceinline__ bool kv_prefetch_all(const int (&kv)[kBatch]) {
  int total = 0;
#pragma unroll
  for (int b = 0; b < kBatch; ++b)
    total += visible_pages(kv[b], kRows - 1);
  return total <= kKvPrefetchPages;
}
// Request b's pages within its share of that budget (every request of a uniform call exactly when
// kv_prefetch_all; in a call with long requests, its short ones).
__device__ __forceinline__ bool kv_prefetch_request(const int (&kv)[kBatch], int b) {
  return visible_pages(kv[b], kRows - 1) * kBatch <= kKvPrefetchPages;
}

// Two FP32 lanes at once (fma.rn.f32x2 / mul.rn.f32x2: per element exactly fma.rn.f32 /
// mul.rn.f32).
__device__ __forceinline__ void fma2_rn(float &d0, float &d1, float a0, float a1, float b) {
  asm("{\n\t.reg .b64 a, b, d;\n\tmov.b64 a, {%2, %3};\n\tmov.b64 b, {%4, %4};\n\tmov.b64 d, {%0, "
      "%1};\n\t"
      "fma.rn.f32x2 d, a, b, d;\n\tmov.b64 {%0, %1}, d;\n\t}"
      : "+f"(d0), "+f"(d1)
      : "f"(a0), "f"(a1), "f"(b));
}
__device__ __forceinline__ void mul2_rn(float &d0, float &d1, float b) {
  asm("{\n\t.reg .b64 b, d;\n\tmov.b64 b, {%2, %2};\n\tmov.b64 d, {%0, %1};\n\t"
      "mul.rn.f32x2 d, d, b;\n\tmov.b64 {%0, %1}, d;\n\t}"
      : "+f"(d0), "+f"(d1)
      : "f"(b));
}

// ---- producer: the K / V page of every item (ring items from item0) ----
template <bool kDiag>
__device__ __forceinline__ void produce_attn(const Params &p, const Deadline<kDiag> &dl,
                                             const Ring &ring, int kv, const AttnItem *items,
                                             int count, uint32_t item0, uint64_t epoch) {
  const uint64_t policy = l2_evict_first();
  bool kv_ready = false;
  for (int i = 0; i < count; ++i) {
    const AttnItem &it = items[i];
    const uint32_t item = item0 + uint32_t(i);
    const uint32_t slot = ring_reserve<kDiag>(p, dl, ring, item);
    if (!kv_ready && it.logical >= new_row_page(kv)) {
      Counter::at(p.arena, arena::kCntKvReady)
          .spin<kDiag>(p, dl, 0x500u, uint64_t(kKvReadyArrivals) * epoch);
      fence_proxy_async_global();
      kv_ready = true;
    }
    ring_expect(ring, item, kKvBytes);
    tma_load_3d(slot + kKvKData, &p.tm_k, 0, 0, it.physical, ring.full_bar(item), policy);
    bulk_g2s(slot + kKvKScale, p.k_scale + int64_t(it.physical) * p.k_scale_stride, kPageScaleBytes,
             ring.full_bar(item), policy);
    bulk_g2s(slot + kKvVData, p.v_data + int64_t(it.physical) * p.v_data_stride, kPageDataBytes,
             ring.full_bar(item), policy);
    bulk_g2s(slot + kKvVScale, p.v_scale + int64_t(it.physical) * p.v_scale_stride, kPageScaleBytes,
             ring.full_bar(item), policy);
  }
}

// The K / V pages of one row's selection slots s0, s0 + step, .. (at most max_items; the
// selection's valid slots, logical page >= 0, are a prefix) as ring items item0 ..: the same items,
// in the same order, as the workers' list built from that selection (build_pair_items). The
// producer issues them as soon as the selection exists (topk_done) instead of after the workers'
// list. table (not null): every row of the request sees at most kTopK pages, so the selection is
// the row's vis pages in order (slot s = page s, no TopK ranking): the slots from the page table,
// issued without waiting for the selection. Returns the item count.
template <bool kDiag>
__device__ __forceinline__ int
produce_attn_slots(const Params &p, const Deadline<kDiag> &dl, const Ring &ring, int kv,
                   const int *ids, const int *phys, int s0, int step, int max_items, uint32_t item0,
                   uint64_t epoch, const int *table = nullptr, int vis = 0, int first = 0,
                   uint32_t done_bar = 0u) {
  const uint64_t policy = l2_evict_first();
  bool kv_ready = false;
  // (first: items 0 .. first - 1 are copied by the MMA warp, score::kEarlyAttnItems.)
  int i = first;
  // done_bar (if not 0): the selection's barrier (topk_done), waited after the first item's slot
  // reservation, so that the copy instructions directly follow the wait (code first run right after
  // a wait costs an instruction-fetch round trip).
  uint32_t pre = 0u;
  if (i < max_items && s0 + first * step < kTopK)
    pre = ring_reserve<kDiag>(p, dl, ring, item0 + uint32_t(i));
  if (done_bar != 0u)
    mbar_wait<kDiag>(p, dl, 0x749u, done_bar, 0u);
  for (int s = s0 + first * step; s < kTopK && i < max_items; s += step, ++i) {
    const int logical = table != nullptr ? (s < vis ? s : -1) : ids[s];
    if (logical < 0)
      break;
    const int physical = table != nullptr ? __ldg(table + s) : phys[s];
    const uint32_t item = item0 + uint32_t(i);
    const uint32_t slot = i == first ? pre : ring_reserve<kDiag>(p, dl, ring, item);
    if (!kv_ready && logical >= new_row_page(kv)) {
      Counter::at(p.arena, arena::kCntKvReady)
          .spin<kDiag>(p, dl, 0x501u, uint64_t(kKvReadyArrivals) * epoch);
      fence_proxy_async_global();
      kv_ready = true;
    }
    ring_expect(ring, item, kKvBytes);
    tma_load_3d(slot + kKvKData, &p.tm_k, 0, 0, physical, ring.full_bar(item), policy);
    bulk_g2s(slot + kKvKScale, p.k_scale + int64_t(physical) * p.k_scale_stride, kPageScaleBytes,
             ring.full_bar(item), policy);
    bulk_g2s(slot + kKvVData, p.v_data + int64_t(physical) * p.v_data_stride, kPageDataBytes,
             ring.full_bar(item), policy);
    bulk_g2s(slot + kKvVScale, p.v_scale + int64_t(physical) * p.v_scale_stride, kPageScaleBytes,
             ring.full_bar(item), policy);
  }
  return i;
}

// Row pairs: one thread's four V quarters (dims 32 qq .. 32 qq + 31 of key 32 u + gtid / 4, qq =
// gtid % 4) as packed codes and scale words, loaded from the slot with the key decode and decoded
// (QMUL4) into the [key][128 B] 128B-swizzled V image after the slot's release. A warp's eight keys
// x four quarters read the dense V rows as 512 contiguous bytes (one key per lane would put 16
// lanes on the same banks) and its image stores stay conflict-free.
struct VCodes {
  uint4 packed[4];
  uint32_t scales[4];
};
__device__ __forceinline__ void load_v_codes(uint32_t slot, int gtid, VCodes &vc) {
  const int qq = gtid & 3;
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    const int key = 32 * u + (gtid >> 2);
    vc.packed[u] = lds_128(slot + kKvVData + key * 64 + qq * 16);
    vc.scales[u] = lds_u32(slot + kKvVScale + key * 8 + (qq >> 1) * 4);
  }
}
__device__ __forceinline__ void store_v_codes(const VCodes &vc, uint32_t image, int gtid) {
  const int qq = gtid & 3;
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    const int key = 32 * u + (gtid >> 2);
    const uint4 packed = vc.packed[u];
    const uint32_t sw = vc.scales[u];
    const uint32_t s0 = __byte_perm(sw, 0, (2 * (qq & 1)) * 0x1111),
                   s1 = __byte_perm(sw, 0, (2 * (qq & 1) + 1) * 0x1111);
    uint4 o0, o1;
    o0.x = qmul4(uint16_t(packed.x), s0);
    o0.y = qmul4(uint16_t(packed.x >> 16), s0);
    o0.z = qmul4(uint16_t(packed.y), s0);
    o0.w = qmul4(uint16_t(packed.y >> 16), s0);
    o1.x = qmul4(uint16_t(packed.z), s1);
    o1.y = qmul4(uint16_t(packed.z >> 16), s1);
    o1.z = qmul4(uint16_t(packed.w), s1);
    o1.w = qmul4(uint16_t(packed.w >> 16), s1);
    sts_128(image + uint32_t(key * 128) + (uint32_t((2 * qq) ^ (key & 7)) << 4), o0);
    sts_128(image + uint32_t(key * 128) + (uint32_t((2 * qq + 1) ^ (key & 7)) << 4), o1);
  }
}

// Transposing butterfly over the warp: v[c] (16 columns per lane) -> the sum over all 32 lanes of
// column lane >> 1 (both lanes of a pair hold it). op is commutative, so pair partners agree
// bitwise.
__device__ __forceinline__ float butterfly16(const float (&v)[16], int lane) {
  auto op = [](float a, float b) { return __fadd_rn(a, b); };
  float w[8], x[4], y[2];
  const bool b4 = (lane & 16) != 0, b3 = (lane & 8) != 0, b2 = (lane & 4) != 0,
             b1 = (lane & 2) != 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float send = b4 ? v[j] : v[j + 8], keep = b4 ? v[j + 8] : v[j];
    w[j] = op(keep, __shfl_xor_sync(0xffffffffu, send, 16));
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float send = b3 ? w[j] : w[j + 4], keep = b3 ? w[j + 4] : w[j];
    x[j] = op(keep, __shfl_xor_sync(0xffffffffu, send, 8));
  }
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const float send = b2 ? x[j] : x[j + 2], keep = b2 ? x[j + 2] : x[j];
    y[j] = op(keep, __shfl_xor_sync(0xffffffffu, send, 4));
  }
  const float send = b1 ? y[0] : y[1], keep = b1 ? y[1] : y[0];
  const float z = op(keep, __shfl_xor_sync(0xffffffffu, send, 2));
  return op(z, __shfl_xor_sync(0xffffffffu, z, 1));
}

// ---- group items: one item per worker group (row pairs: a page selected by one row) ----
// Item j of the list -> group j % 4 (ring item item0 + j: a group always uses the same ring slot).
// The group decodes the page's keys into its tensor-memory operand (thread = key, the SCORE decode)
// and its values into its own V image, issues the QK products of the item's rows (TS form, S^T [128
// keys][16 heads] per row) and per row runs the softmax (P^T K-major in its own P image), the PV
// product (O^T [128 dims][16 heads], N = 16) and the epilogue. Scratch (after kQTile's 16 KB): per
// group a V image, a P image [16 heads][128 keys] and the per-quadrant column maxima / sums.
constexpr uint32_t kGVImage = kQTile + 16384; // [4 groups][128 keys][128 B] (SW128)
constexpr uint32_t kGPImage =
    kGVImage + 4 * 16384; // [4 groups][128 keys][16 B] (MN-major, no swizzle)
constexpr uint32_t kGPart = kGPImage + 4 * 2048; // f32 [4 groups][max | sum][4 quadrants][16 heads]
constexpr uint32_t kGScratchEnd = kGPart + 4 * 512;
static_assert(kGScratchEnd <= kAttnScratchBytes, "the group ATTN images fit the scratch");
// Tensor memory per group: key operand (32 columns), S^T and O^T of two rows.
constexpr uint32_t kTmemGroupCols = 32 + 2 * 16 * kGroupRows;
static_assert(kTmemAttn + kGroups * kTmemGroupCols <= kTmemCols, "the group ATTN columns fit");

// Row pairs: the row's Q block (16 heads x 128 B, 128B swizzle) at kQRow, staged by
// the MMA warp while the workers run TOPK (stage_q_row_warp, after the workers left SCORE's
// buffers): between the TopK scratch and its page table, and below every region ATTN, the pair
// merge, OPROJ and FINAL write before the CTA's items are done. The items' QK products wait for it
// (q_bar of run_group_items).
constexpr uint32_t kQRow = 6144;
static_assert(kQRow % 1024 == 0 && kQRow >= score::kCp4End && kQRow + 2048 <= score::kTopkTable,
              "the one-row Q block lies between the TopK scratch and its page table");
static_assert(kQRow + 2048 <= kGVImage, "the one-row Q block precedes the group V images");

// The MMA warp (idle once its SCORE products are issued): row's Q block from the Q finishers'
// tagged records into kQRow (eight records per lane, all in flight), then a proxy fence for the QK
// products (the caller then arrives on q_bar).
template <bool kDiag>
__device__ __forceinline__ void stage_q_row_warp(const Params &p, const Deadline<kDiag> &dl,
                                                 uint8_t *scratch, int row, uint32_t tag,
                                                 uint64_t epoch, int lane) {
  constexpr int kRecs = kHeads * (kHeadDim / 8); // 256: [head][m]
  constexpr int kPer = kRecs / 32;               // 8
#if MEGA_ATTENTION_BATCH == 4 || MEGA_ATTENTION_BATCH >= 6
  (void)tag;
  Counter::at(p.arena, arena::kCntQReadyReq0 + row / kRows)
      .spin<kDiag>(p, dl, 0x436u, uint64_t(kRows) * epoch);
  const uint8_t *base = p.q_out + size_t(row) * kHeads * kHeadDim;
  uint2 v[kPer];
#pragma unroll
  for (int k = 0; k < kPer; ++k)
    v[k] = ld_cg_64(base + size_t(lane + 32 * k) * 8);
#else
  (void)epoch;
  const uint8_t *base = p.arena + arena::kQRec + size_t(row) * kRecs * 16;
  uint4 v[kPer];
#pragma unroll
  for (int k = 0; k < kPer; ++k)
    v[k] = ld_rec(base + size_t(lane + 32 * k) * 16);
  uint32_t pending = 0u;
#pragma unroll
  for (int k = 0; k < kPer; ++k)
    pending |= v[k].w != tag ? 1u << k : 0u;
  while (pending) {
    dl.check(p, 0x436u, pending, tag);
#pragma unroll
    for (int k = 0; k < kPer; ++k)
      if (pending & (1u << k))
        v[k] = ld_rec(base + size_t(lane + 32 * k) * 16);
#pragma unroll
    for (int k = 0; k < kPer; ++k)
      if ((pending & (1u << k)) && v[k].w == tag)
        pending &= ~(1u << k);
  }
#endif
#pragma unroll
  for (int k = 0; k < kPer; ++k) {
    const int i = lane + 32 * k; // record [head i / 16][m i % 16]
    *reinterpret_cast<uint2 *>(scratch + kQRow +
                               sw128_offset(i / (kHeadDim / 8), 8 * (i % (kHeadDim / 8)))) =
        make_uint2(v[k].x, v[k].y);
  }
  fence_proxy_async_shared();
}

// Softmax of row r's 16 columns (S^T at s_col, this warp's quadrant) over the page's keys: P into
// the group's MN-major P image ([key][head] bytes) and the FP32 partial maxima per quadrant; e
// keeps the FP32 P values for the partial sums (group_row_sum, while the PV product runs).
__device__ __forceinline__ void softmax_group_row(uint8_t *pimg, float *pmax, uint32_t s_col,
                                                  int valid, float c, int group, int quad, int lane,
                                                  float (&e)[16]) {
  const int key = 32 * quad + lane;
  uint32_t v[16];
  tmem_ld16(s_col + (uint32_t(32 * quad) << 16), v);
  float s[16];
#pragma unroll
  for (int h = 0; h < kHeads; ++h)
    s[h] = __uint_as_float(v[h]);
  if (valid <
      kPage) { // the row's local page (uniform over the group): its keys >= valid are masked
#pragma unroll
    for (int h = 0; h < kHeads; ++h)
      s[h] = key < valid ? s[h] : -3.402823466e+38f;
  }
  // The warp's 16 column maxima (warp-uniform after redux.sync, the exact maximum) stored by lane 0
  // as four 16-byte stores.
  {
    float mx[16];
#pragma unroll
    for (int h = 0; h < kHeads; ++h) {
      float m = s[h];
      asm volatile("redux.sync.max.f32 %0, %1, 0xffffffff;" : "=f"(m) : "f"(m));
      mx[h] = m;
    }
    if (lane == 0) {
      float4 *dst = reinterpret_cast<float4 *>(pmax + quad * kHeads);
#pragma unroll
      for (int q = 0; q < 4; ++q)
        dst[q] = make_float4(mx[4 * q], mx[4 * q + 1], mx[4 * q + 2], mx[4 * q + 3]);
    }
  }
  group_sync(group);
  const int hc = lane >> 1;
  const float m = fmaxf(fmaxf(pmax[hc], pmax[kHeads + hc]),
                        fmaxf(pmax[2 * kHeads + hc], pmax[3 * kHeads + hc]));
  const float bias_mine = __fmaf_rn(m, -c, 8.807354922057604f);
#pragma unroll
  for (int h = 0; h < kHeads; ++h)
    e[h] = ex2_approx(__fmaf_rn(s[h], c, __shfl_sync(0xffffffffu, bias_mine, 2 * h)));
  // P [key][16 heads]: one 16-byte row per key (the PV product's MN-major B operand, see
  // mn16_desc).
  *reinterpret_cast<uint4 *>(pimg + key * 16) = make_uint4(
      f32x4_to_e4m3x4(e[0], e[1], e[2], e[3]), f32x4_to_e4m3x4(e[4], e[5], e[6], e[7]),
      f32x4_to_e4m3x4(e[8], e[9], e[10], e[11]), f32x4_to_e4m3x4(e[12], e[13], e[14], e[15]));
}
// The FP32 partial sums of the row's P per quadrant (the butterfly of the FP32 P values of
// softmax_group_row).
__device__ __forceinline__ void group_row_sum(float *psum, const float (&e)[16], int quad,
                                              int lane) {
  const float wsum = butterfly16(e, lane);
  if ((lane & 1) == 0)
    psum[quad * kHeads + (lane >> 1)] = wsum;
}

// ---- row pairs (see config.cuh) ----
// Tensor memory (after the four groups' item columns): the BF16 split partials of the CTA's eight
// slots, 8 columns per local slot (lane = dim d; column j = the record word of epilogue_pair_row:
// dims 2 (d >> 1), 2 (d >> 1) + 1 of head j + 8 (d & 1)), then the slots' (m, l), 2 columns per
// local slot (lane = head, quadrant 0).
constexpr uint32_t kTmemPairStage = kTmemAttn + kGroups * kTmemGroupCols;
constexpr uint32_t kTmemPairStats = kTmemPairStage + kPairSlots * 8;
static_assert(kTmemPairStats + kPairSlots * 2 <= kTmemCols,
              "the staged split partials fit tensor memory");
// Scratch, written after the CTA's items (their V images are free): the words of this CTA's heads
// (8 k .. 8 k + 7) of its own slots [8 local slots][8 heads][64 dim pairs] (u32), the same of the
// peer's slots (pushed by the peer with st.async once this CTA freed the region), then the (m, l)
// of both [8 local slots][8 heads] (float2). Above FINAL's region (a FINAL CTA may start while its
// peer still pushes) and overwritten only by OPROJ after OReady (which follows both merges).
constexpr uint32_t kPairOwn = 32768;
constexpr uint32_t kPairHalfBytes = kPairSlots * (kHeads / 2) * (kHeadDim / 2) * 4;
constexpr uint32_t kPairRecv = kPairOwn + kPairHalfBytes;
constexpr uint32_t kPairStatsBytes = kPairSlots * (kHeads / 2) * 8;
constexpr uint32_t kPairOwnStats = kPairRecv + kPairHalfBytes;
constexpr uint32_t kPairRecvStats = kPairOwnStats + kPairStatsBytes;
constexpr uint32_t kPairRecvBytes =
    kPairHalfBytes; // st.async bytes of words from the peer per call (pair_full)
// The merge's per-head split weights (f32 [8 heads][32]: w of the 16 splits, then 1 / L and the
// mask of the non-empty splits), computed by pair_merge_weights while the peer's words are in
// flight.
constexpr uint32_t kPairMergeW = kPairRecvStats + kPairStatsBytes;
// The words of the peer's heads, staged in this CTA's layout of the peer's receive region and
// pushed by one bulk copy into the peer's shared memory (pair_push). Above every region FINAL
// writes (a FINAL-only CTA starts FINAL right after its merge, before its copy is known to be read)
// and below the Wo scale atoms (landing during ATTN); next written by the OPROJ peer partial
// (oproj::kORecv) after OReady, which follows the peer's merge and so the copy's completion. 64
// bytes past a multiple of 128 from kPairOwn: pair_exchange's even lanes store their dim pair's
// words into kPairOwn and the odd lanes the same offsets here (or the other way round), so the two
// halves of a warp's store fall on different banks (at a multiple of 128 from kPairOwn each of its
// sixteen stores per thread would be a two-way conflict).
constexpr uint32_t kPairStage = 69632 + 64;
static_assert((kPairStage - kPairOwn) % 128 == 64,
              "pair_exchange's own and staged words fall on different banks");
static_assert(kPairOwn >= kGVImage && kPairRecvStats + kPairStatsBytes <= kGPImage,
              "the row pair's exchange regions reuse the V images");
static_assert(kPairMergeW % 16 == 0 && kPairMergeW + (kHeads / 2) * 32 * 4 <= kGPImage,
              "the merge weights fit");
static_assert(kPairStage % 16 == 0 && kPairStage >= kPairMergeW + (kHeads / 2) * 32 * 4 &&
                  kPairStage + kPairHalfBytes <= kGScratchEnd,
              "the staged peer words fit after the merge weights");

__device__ __forceinline__ void tmem_st2(uint32_t addr, uint32_t v0, uint32_t v1) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x2.b32 [%0], {%1, %2};" ::"r"(addr), "r"(v0), "r"(v1)
               : "memory");
}

// Row-pair epilogue of row r's split: the BF16 (O * scale_v) record words (lane = dim d, column j:
// dims 2 (d >> 1), 2 (d >> 1) + 1 of head j + 8 (d & 1), the kTmemPairStage layout) into the
// tensor-memory stage of the slot (stage_col), the (m, l) of the 16 heads into its statistics
// columns (quadrant 0's warp, lane = head).
__device__ __forceinline__ void epilogue_pair_row(const Params &p, const float *pmax,
                                                  const float *psum, uint32_t o_col,
                                                  uint32_t stage_col, uint32_t stats_col, int quad,
                                                  int lane) {
  const uint32_t lanes = uint32_t(32 * quad) << 16;
  uint32_t v[16];
  tmem_ld16(o_col + lanes, v);
  const float vs = p.v_out_scale;
  const bool odd = (lane & 1) != 0;
  uint32_t rec[kHeads / 2];
#pragma unroll
  for (int j = 0; j < kHeads / 2; ++j) {
    const __nv_bfloat162 o = __floats2bfloat162_rn(__fmul_rn(__uint_as_float(v[j]), vs),
                                                   __fmul_rn(__uint_as_float(v[j + 8]), vs));
    const uint32_t mine = *reinterpret_cast<const uint32_t *>(&o); // lo: head j, hi: head j + 8
    const uint32_t other = __shfl_xor_sync(0xffffffffu, mine, 1);
    rec[j] = odd ? __byte_perm(other, mine, 0x7632) : __byte_perm(mine, other, 0x5410);
  }
  tmem_st8(stage_col + lanes, rec);
  if (quad == 0) { // lanes >= 16 store values the merge never reads
    const int h = lane & (kHeads - 1);
    const float m =
        fmaxf(fmaxf(pmax[h], pmax[kHeads + h]), fmaxf(pmax[2 * kHeads + h], pmax[3 * kHeads + h]));
    const float l = __fadd_rn(__fadd_rn(__fadd_rn(psum[h], psum[kHeads + h]), psum[2 * kHeads + h]),
                              psum[3 * kHeads + h]);
    tmem_st2(stats_col, __float_as_uint(m), __float_as_uint(l));
  }
  tmem_wait_st();
}

// One worker group over its row-pair items (j = group, group + 4, ..; one row per item). qk_bar /
// pv_bar: the group's own barriers (one commit each per item / per row). slot0: the CTA's first
// slot (epilogue_pair_row's local index).
template <bool kDiag>
__device__ __forceinline__ void
run_group_items(const Params &p, const Deadline<kDiag> &dl, const Ring &ring, uint8_t *scratch,
                uint32_t tmem, const AttnItem *items, int count, int kv, uint32_t item0,
                uint32_t qk_bar, uint32_t pv_bar, int group, int quad, int lane, int slot0 = 0,
                uint32_t q_bar = 0u) {
  const uint32_t scratch_u32 = smem_u32(scratch);
  const int gtid = 32 * quad + lane;
  const float c = p.softmax_log2_scale;
  const uint32_t cols = tmem + kTmemAttn + uint32_t(kTmemGroupCols * group); // lane 0
  const uint32_t kop = cols, s_col = cols + 32u, o_col = cols + 32u + 16u * kGroupRows;
  const uint32_t vimg = scratch_u32 + kGVImage + 16384u * uint32_t(group);
  const uint32_t pimg_u32 = scratch_u32 + kGPImage + 2048u * uint32_t(group);
  uint8_t *pimg = scratch + kGPImage + 2048 * group;
  float *pmax = reinterpret_cast<float *>(scratch + kGPart + 512 * group);
  float *psum = pmax + 4 * kHeads;
  uint32_t qk_phase = 0u, pv_phase = 0u;
#pragma unroll 1
  for (int j = group; j < count; j += kGroups) {
    const AttnItem &it = items[j];
    const uint32_t item = item0 + uint32_t(j);
    const bool last_item = j + kGroups >= count;
    static_assert(kGroupRows == 2, "rows r0 (and r1) of a group item");
    // The item's row (a row-pair item holds one): the lowest byte of its slot words that is not
    // 0xff.
    const uint32_t sw0 = reinterpret_cast<const uint32_t *>(it.slot)[0],
                   sw1 = reinterpret_cast<const uint32_t *>(it.slot)[1];
    const uint64_t rows =
        (uint64_t(~__vcmpeq4(sw1, 0xffffffffu)) << 32) | uint64_t(~__vcmpeq4(sw0, 0xffffffffu));
    const int r0 = (__ffsll(int64_t(rows)) - 1) >> 3;
    const int r1 = -1; // row-pair items: one row
    const int nrows = r1 >= 0 ? 2 : 1;
    const uint32_t slot = ring_acquire<kDiag>(p, dl, ring, item);
    tc_fence_after(); // the group's earlier tensor-memory reads are ordered before this
    score::decode_page(slot + kKvKData, gtid, kop + (uint32_t(32 * quad) << 16));
    // Row pairs: the value codes go to registers with the key decode, so every thread is done with
    // the slot at the key-decode barrier and it is released right after it (the producer's next
    // copy into it starts one decode earlier).
    VCodes vc;
    load_v_codes(slot, gtid, vc);
    tc_fence_before();
    group_sync(group);
    if (gtid == 0)
      ring_release(ring, item);
    if (quad == 0) {
      if (elect_one()) {
        // One-row CTAs: the row's Q block is staged by the MMA warp (phase 0 of q_bar, once per
        // call).
        if (q_bar != 0u)
          mbar_wait<kDiag>(p, dl, 0x779u, q_bar, 0u);
        tc_fence_after();
        for (int i = 0; i < nrows; ++i) {
          const uint64_t qd = sw128_desc(scratch_u32 + kQRow);
#pragma unroll
          for (int k = 0; k < kHeadDim / 32; ++k)
            mma_f8_ts<kHeads>(s_col + uint32_t(16 * i), kop + uint32_t(8 * k), qd + uint64_t(2 * k),
                              k != 0);
        }
        tc_commit(qk_bar);
      }
      __syncwarp();
    }
    // Row pairs: the V image (no slot access) while the QK products run (the previous item's PV
    // products, which read the image, were waited before its epilogue; the proxy fence after the P
    // image orders these stores for this item's PV).
    store_v_codes(vc, vimg, gtid);
    mbar_wait<kDiag>(p, dl, 0x770u + uint32_t(group), qk_bar, qk_phase);
    qk_phase ^= 1u;
    tc_fence_after();
#pragma unroll 1
    for (int i = 0; i < nrows; ++i) {
      const int r = i == 0 ? r0 : r1;
      float e[kHeads];
      softmax_group_row(pimg, pmax, s_col + uint32_t(16 * i),
                        score::valid_tokens(kv, r, it.logical), c, group, quad, lane, e);
      fence_proxy_async_shared(); // the P image and (first row) the V image, for the PV products
      tc_fence_before();
      group_sync(group);
      if (quad == 0) {
        if (elect_one()) {
          tc_fence_after();
#pragma unroll
          for (int k = 0; k < kPage / 32; ++k)
            mma_f8_ss_t<kHeads, true, true>(
                o_col + uint32_t(16 * i), sw128_mn_desc(vimg) + uint64_t(k * (32 * 128 / 16)),
                mn16_desc(pimg_u32) + uint64_t(k * (32 * 16 / 16)), k != 0);
          tc_commit(pv_bar);
        }
        __syncwarp();
      }
      // The partial sums while the PV product runs (the epilogue's statistics read them after the
      // barrier).
      group_row_sum(psum, e, quad, lane);
      group_sync(group);
      mbar_wait<kDiag>(p, dl, 0x778u + uint32_t(group), pv_bar, pv_phase);
      pv_phase ^= 1u;
      tc_fence_after();
      const int js = int(it.slot[r]) - slot0; // the slot's local index
      epilogue_pair_row(p, pmax, psum, o_col + uint32_t(16 * i),
                        tmem + kTmemPairStage + uint32_t(8 * js),
                        tmem + kTmemPairStats + uint32_t(2 * js), quad, lane);
      tc_fence_before();
      // The P image, the partials, S / O and (after the last row) the V image are free. Row pairs
      // (one row per item): between items the next item's key-decode barrier orders the same
      // accesses (every thread waited this item's PV product itself, and the next item writes the P
      // image, the partials and the V image only after that barrier).
      if (last_item)
        group_sync(group);
    }
  }
}

// ---- row pairs: list, staged partials and the merge ----
// Row-pair list of CTA cta (row R = cta / 2, rank k = cta % 2): the slots 8 k .. 8 k + 7 that hold
// a page, in slot order, as one-row items (warp 0, lane = local slot). Without TopK (every row of
// the request sees at most kTopK pages) slot s holds page s while s < the row's visible pages; with
// TopK each rank reads its own selection of the row (logical pages at score::kIds, physical pages
// in own_phys). Writes the count to *count_out; returns it on every worker thread. (The row's Q
// block is staged by the MMA warp meanwhile: stage_q_row_warp.)
__device__ __forceinline__ int build_pair_items(const Params &p, int cta, int kv,
                                                const uint8_t *scratch, AttnItem *items,
                                                int *count_out, const int *own_phys, int tid) {
  const int row = cta >> 1, rank = cta & 1, b = row / kRows, r = row % kRows;
  const bool direct = visible_pages(kv, kRows - 1) <= kTopK;
  if (tid < 32) {
    const int lane = tid, s = kPairSlots * rank + lane;
    int logical = -1, physical = -1;
    if (lane < kPairSlots) {
      if (direct) {
        if (s < visible_pages(kv, r)) {
          logical = s;
          physical = __ldg(p.kv_indices + p.kv_table_stride * b + s);
        }
      } else {
        logical = reinterpret_cast<const int *>(scratch + score::kIds)[s];
        physical = own_phys[s];
      }
    }
    const bool valid = lane < kPairSlots && logical >= 0;
    const uint32_t vm = __ballot_sync(0xffffffffu, valid);
    if (valid) {
      // The slot bytes: 0xff except row r's (two little-endian words of four rows each).
      AttnItem &it = items[__popc(vm & ((1u << lane) - 1u))];
      const uint32_t mine =
          (0xffffffffu & ~(0xffu << (8 * (r & 3)))) | (uint32_t(s) << (8 * (r & 3)));
      it.logical = logical;
      it.physical = physical;
      reinterpret_cast<uint32_t *>(it.slot)[0] = r < 4 ? mine : 0xffffffffu;
      reinterpret_cast<uint32_t *>(it.slot)[1] = r < 4 ? 0xffffffffu : mine;
    }
    if (lane == 0)
      *reinterpret_cast<volatile int *>(count_out) = __popc(vm);
  }
  worker_sync();
  return *reinterpret_cast<volatile int *>(count_out);
}

__device__ __forceinline__ void st_async_32(uint32_t remote, uint32_t v, uint32_t remote_bar) {
  asm volatile(
      "st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" ::"r"(remote),
      "r"(v), "r"(remote_bar)
      : "memory");
}
__device__ __forceinline__ void st_async_64(uint32_t remote, uint32_t v0, uint32_t v1,
                                            uint32_t remote_bar) {
  asm volatile(
      "st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];" ::"r"(
          remote),
      "r"(v0), "r"(v1), "r"(remote_bar)
      : "memory");
}

// After every item of the CTA: the staged words and statistics from tensor memory, those of this
// CTA's heads into its own region, the peer's into kPairStage (pushed to the peer's receive region
// by pair_push after the worker barrier that follows; this function ends with the proxy fence for
// that bulk copy). Warp w: lane quadrant w % 4, local slots 2 (w / 4), 2 (w / 4) + 1; the words of
// dim d hold heads j + 8 (d & 1), so the lane parity selects the rank of their heads (quadrant 0's
// lanes h < 16: the (m, l) of head h). The selected slots of a row are a prefix (ascending pages,
// empty slots last): local slots >= count have no item, their statistics are m = -FLT_MAX, l = 0
// (the merge skips them) and their words stale ones it never reads.
__device__ __forceinline__ void pair_exchange(uint8_t *scratch, uint32_t tmem, int count, int rank,
                                              uint32_t peer_stats, uint32_t peer_stats_bar,
                                              int warp, int lane) {
  constexpr int kHalf = kHeads / 2;
  const int quad = warp % kGroupWarps, g = warp / kGroupWarps;
  const int pr = 16 * quad + (lane >> 1);
  uint32_t v[2][8], ml[2][8];
  // Every load in flight, one wait.
#pragma unroll
  for (int i = 0; i < 2; ++i)
    tmem_ld8_nowait(tmem + kTmemPairStage + uint32_t(8 * (2 * g + i)) + (uint32_t(32 * quad) << 16),
                    v[i]);
  if (quad == 0) {
#pragma unroll
    for (int i = 0; i < 2; ++i)
      tmem_ld8_nowait(tmem + kTmemPairStats + uint32_t(2 * (2 * g + i)), ml[i]); // columns 0, 1
  }
  tmem_wait_ld();
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    tmem_pin8(v[i]);
    tmem_pin8(ml[i]);
  }
  const uint32_t own = smem_u32(scratch + kPairOwn);
  const bool own_words = (lane & 1) == rank;
  const int h = lane & (kHeads - 1);
  const bool stats_lane = quad == 0 && lane < kHeads,
             own_stats_lane = stats_lane && h / kHalf == rank;
  {
    // The peer's words into kPairStage in the same [local slot][head][dim pair] layout (pushed by
    // pair_push).
    const uint32_t dst = own_words ? own : smem_u32(scratch + kPairStage);
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int j = 0; j < 8; ++j)
        sts_u32(dst + uint32_t((((2 * g + i) * kHalf + j) * (kHeadDim / 2) + pr) * 4), v[i][j]);
  }
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int js = 2 * g + i;
    const uint32_t m = js < count ? ml[i][0] : __float_as_uint(-3.402823466e+38f),
                   l = js < count ? ml[i][1] : 0u;
    if (own_stats_lane)
      *reinterpret_cast<uint2 *>(scratch + kPairOwnStats + (js * kHalf + h % kHalf) * 8) =
          make_uint2(m, l);
    ml[i][0] = m;
    ml[i][1] = l;
  }
  // The peer's heads' statistics into its dedicated region (always free: no wait), completing on
  // its stats barrier.
  if (stats_lane && !own_stats_lane) {
#pragma unroll
    for (int i = 0; i < 2; ++i)
      st_async_64(peer_stats + uint32_t(((2 * g + i) * kHalf + h % kHalf) * 8), ml[i][0], ml[i][1],
                  peer_stats_bar);
  }
  fence_proxy_async_shared(); // the staged peer words are read by pair_push's bulk copy (async
                              // proxy)
}
// One thread, after the worker barrier that follows pair_exchange: once the peer's receive region
// is free (its items are complete), the staged words of the peer's heads as one bulk copy into it,
// completing kPairRecvBytes on its pair_full.
template <bool kDiag>
__device__ __forceinline__ void pair_push(const Params &p, const Deadline<kDiag> &dl,
                                          uint8_t *scratch, int rank, uint32_t free_bar,
                                          uint32_t peer_full_bar) {
  while (!mbar_try(free_bar, 0u))
    dl.check(p, 0x746u, 0u, 0u);
  const uint32_t remote = mapa_shared(smem_u32(scratch + kPairRecv), uint32_t(rank ^ 1));
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], "
               "%2, [%3];" ::"r"(remote),
               "r"(smem_u32(scratch + kPairStage)), "r"(kPairRecvBytes), "r"(peer_full_bar)
               : "memory");
}

// The merge weights of the row's heads 8 k .. 8 k + 7 (rank k) over its 16 splits (slots 8 k' .. 8
// k' + 7 of rank k': this CTA's statistics when k' = k, else the peer's, peer_stats), once per head
// (the even worker warps, warp 2 hl: head hl; lane s < 16 holds split s's (m, l)): M, w_s = exp2(c
// (m_s - M)), L = sum of l_s w_s in split order, 1 / L and the mask of the non-empty splits, into
// kPairMergeW. The mega kernel's COMBINE arithmetic; a worker barrier follows. c:
// p.softmax_log2_scale (from the CTA's shared copy, SharedControl::late_params).
__device__ __forceinline__ void pair_merge_weights(uint8_t *scratch, const uint8_t *peer_stats,
                                                   int rank, int warp, int lane, float c) {
  constexpr int kHalf = kHeads / 2;
  if (warp & 1)
    return;
  const int hl = warp >> 1;
  const int sl = lane & (kTopK - 1);
  const uint2 st = *reinterpret_cast<const uint2 *>(
      ((sl / kPairSlots) == rank ? scratch + kPairOwnStats : peer_stats) +
      ((sl % kPairSlots) * kHalf + hl) * 8);
  const float m_mine = __uint_as_float(st.x), l_mine = __uint_as_float(st.y);
  float M = l_mine > 0.f ? m_mine : -3.402823466e+38f;
#pragma unroll
  for (int off = kTopK / 2; off > 0; off >>= 1)
    M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, off));
  const float w_mine = l_mine > 0.f ? ex2_approx(__fmul_rn(c, __fsub_rn(m_mine, M))) : 0.f;
  float L = 0.f;
#pragma unroll
  for (int s = 0; s < kTopK; ++s) {
    const float ws = __shfl_sync(0xffffffffu, w_mine, s), ls = __shfl_sync(0xffffffffu, l_mine, s);
    if (!(ls > 0.f))
      continue;
    L = __fmaf_rn(ls, ws, L);
  }
  const uint32_t mask = __ballot_sync(0xffffffffu, l_mine > 0.f) & ((1u << kTopK) - 1u);
  float *w = reinterpret_cast<float *>(scratch + kPairMergeW) + 32 * hl;
  if (lane < kTopK)
    w[lane] = w_mine;
  if (lane == kTopK)
    w[kTopK] = L > 0.f ? __frcp_rn(L) : 0.f;
  if (lane == kTopK + 1)
    w[kTopK + 1] = __uint_as_float(mask);
}

// The row's merge of heads 8 k .. 8 k + 7 (rank k), one (head, half of its dims) per warp, after
// pair_merge_weights, the peer's words and a worker barrier: per dim the split partials in split
// order (the non-empty splits), two dims per lane. recs: the row is the long request's in a
// two-pass call with one long request (its merged output is also stored as output records, read by
// the second pass of the OPROJ items: late_out_records). o_out / o_sf_out: p.o_out / p.o_sf_out
// (from the CTA's shared copy, SharedControl::late_params).
__device__ __forceinline__ void pair_merge(const Params &p, const uint8_t *scratch, int row,
                                           int rank, int warp, int lane, uint32_t tag, bool recs,
                                           uint8_t *o_out, uint8_t *o_sf_out) {
  constexpr int kHalf = kHeads / 2;
  const int hl = warp >> 1, h = kHalf * rank + hl, pr = 32 * (warp & 1) + lane;
  const uint32_t own = smem_u32(scratch + kPairOwn), recv = smem_u32(scratch + kPairRecv);
  const uint32_t lo = rank == 0 ? own : recv, hi = rank == 0 ? recv : own;
  uint32_t o[kTopK];
#pragma unroll
  for (int s = 0; s < kTopK; ++s)
    o[s] = lds_u32((s < kPairSlots ? lo : hi) +
                   uint32_t((((s % kPairSlots) * kHalf + hl) * (kHeadDim / 2) + pr) * 4));
  const uint32_t wa = smem_u32(scratch + kPairMergeW) + uint32_t(128 * hl);
  float w[kTopK + 4];
#pragma unroll
  for (int q = 0; q < (kTopK + 4) / 4; ++q) {
    const uint4 v = lds_128(wa + uint32_t(16 * q));
    w[4 * q] = __uint_as_float(v.x);
    w[4 * q + 1] = __uint_as_float(v.y);
    w[4 * q + 2] = __uint_as_float(v.z);
    w[4 * q + 3] = __uint_as_float(v.w);
  }
  const float inv_l = w[kTopK];
  const uint32_t mask = __float_as_uint(w[kTopK + 1]);
  float acc[2] = {0.f, 0.f};
#pragma unroll
  for (int s = 0; s < kTopK; ++s)
    if (mask & (1u << s))
      fma2_rn(acc[0], acc[1], bf16_lo(o[s]), bf16_hi(o[s]), w[s]);
  mul2_rn(acc[0], acc[1], inv_l);
  // The MXFP8 scale of the K32 group (16 lanes = 32 dims).
  float amax = fmaxf(fabsf(acc[0]), fabsf(acc[1]));
#pragma unroll
  for (int off = 1; off < 16; off <<= 1)
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  uint32_t code;
  float inv;
  attn_out_scale(amax, code, inv);
  const uint16_t q = f32x2_to_e4m3x2(__fmul_rn(acc[0], inv), __fmul_rn(acc[1], inv));
  *reinterpret_cast<uint16_t *>(o_out + (size_t(row) * kHeads + h) * kHeadDim + 2 * pr) = q;
  if ((lane & 15) == 0)
    o_sf_out[h * kSfAtomBytes + sf_atom_offset(row, pr >> 4)] = uint8_t(code);
  if (recs)
    store_out_rec(p, row, h, warp & 1, q, code, lane, tag);
}

} // namespace mega_attention_b3_8::MEGA_ATTENTION_NS::attn
