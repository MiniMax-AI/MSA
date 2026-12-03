/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// ATTN + COMBINE on the tensor cores, row-centric (MegaAttention numerics per split: S = Q . QMUL4(K),
// P = exp2(s c - m c + log2 448) -> E4M3, l = sum of FP32 P, O = P . QMUL4(V); the unnormalized BF16(O * scale_v)
// partials with (m, l) per split are merged in FP32 in split order).
//
// Row r runs on CTA r, right after its own TOPK: the producer streams the row's selected K / V pages (one split
// per slot, ascending) through the CTA's ring, and worker group g takes slots g, g + 4, .. (ring item item0 + j
// for slot j: a group always uses the same ring slot). Per slot the group decodes the page's keys into its
// tensor-memory operand (thread = key), multiplies them by the row's Q tile (S^T [128 keys][16 heads], TS form),
// runs the softmax (P^T K-major in its own P image), multiplies the decoded values by P (O^T [128 dims][16 heads],
// kept in tensor memory: one 16-column accumulator per slot) and records (m, l) in shared memory. The next slot's
// keys and QK product overlap the current slot's PV product. Once every slot is done, the CTA merges the 16
// splits (COMBINE arithmetic, split order) into the MXFP8 output (o_out, o_sf_out in the 128x4 scale layout),
// read back by OPROJ.
#pragma once

#include "tc_score.cuh"

namespace attention_b9_12::ATTENTION_NS::attn {

// Scratch (after TOPK: the whole region is free): the row's Q tile [16 heads][128 B] (128B swizzle), the splits'
// (m, l) and merge weights, then per worker group a V image [128 keys][128 B] (128B swizzle, MN-major for the PV
// product), a P image [16 heads][128 keys] (K-major, 128B swizzle) and the per-quadrant column maxima / sums.
constexpr uint32_t kQTile = 0;
constexpr uint32_t kRowStatM = 2048;                    // f32 [16 slots][16 heads]
constexpr uint32_t kRowStatL = kRowStatM + kTopK * kHeads * 4;  // f32 [16 slots][16 heads]
constexpr uint32_t kRowW = kRowStatL + kTopK * kHeads * 4;      // f32 [16 slots][16 heads]: merge weights
constexpr uint32_t kRowInvL = kRowW + kTopK * kHeads * 4;       // f32 [16 heads]: 1 / L
constexpr uint32_t kQTile2 = 8192;  // helpers: the second row's Q tile (1024-aligned, before the V images)
static_assert(kRowInvL + kHeads * 4 <= kQTile2 && kQTile2 + 2048 <= 16384, "the second Q tile fits");
constexpr uint32_t kGVImage = 16384;                     // [4 groups][128 keys][128 B] (SW128)
constexpr uint32_t kGPImage = kGVImage + 4 * 16384;      // [4 groups][16 heads][128 B] (K-major SW128)
constexpr uint32_t kGPart = kGPImage + 4 * 2048;         // f32 [4 groups][max | sum][4 quadrants][16 heads]
constexpr uint32_t kGScratchEnd = kGPart + 4 * 512;
constexpr uint32_t kAttnScratchEnd = kGScratchEnd;
static_assert(kRowInvL + kHeads * 4 <= kGVImage, "the row's Q tile and merge state fit before the V images");
// Row CTAs: the row's Q tile, staged by the issue warp while the workers run TOPK (stage_row_q_warp): between TOPK's short
// page table and the V images (free from the end of SCORE, whose side KI buffers held it, through ATTN; OPROJ's staging
// takes it after the merge).
constexpr uint32_t kQTileRow = 12288;
static_assert(kQTileRow % 1024 == 0 && kQTileRow >= score::kTopkTable + score::kTopkCopyPages * 4 &&
                  kQTileRow + kHeads * 128 <= kGVImage && kQTileRow >= kQTile2 + 2048,
              "the early Q tile keeps the 128B-swizzle alignment, after TOPK's table, before the V images");
// The row merge's copy of its helper's splits (after the row's ATTN, in the V images): BF16 [slot][head quad][dim][4 heads]
// (4 KB per slot), then the slots' (m, l) [slot][head] (128 B per slot); both read only by merge_row, before OPROJ's
// staging (kOut) and its scale atoms / receive buffer (kActScale on) reuse the region.
constexpr uint32_t kHelpSlotOBytes = kHeadDim * kHeads * 2;
constexpr uint32_t kHelpSlotStatBytes = kHeads * 8;
constexpr uint32_t kRowHelpO = kGVImage;  // worker group 0's V image (the group items' images: kGVImage + 16384 g)
static_assert(kRowHelpO + (kTopK - kRowSlots) * kHelpSlotOBytes <= kGVImage + 16384 &&
                  kRowHelpO + (kTopK - kRowSlots) * kHelpSlotOBytes <= kActScale,
              "the helper's copied splits fit group 0's V image, before OPROJ's scale atoms");
// The helper's (m, l) land earlier, as soon as the issue thread acquired the row's HelpDone (during the row's ATTN), in
// the row's free scratch between its merge state and the helpers' second Q tile (row CTAs never stage one; TOPK's
// scratch below it is dead once the row's TopK records were published, which HelpDone follows): the merge computes its
// weights while the helper's partials are still in flight.
constexpr uint32_t kRowHelpStat = 6144;
static_assert(kRowHelpStat >= kRowInvL + kHeads * 4 && kRowHelpStat >= score::kIds + 64 &&
                  kRowHelpStat + (kTopK - kRowSlots) * kHelpSlotStatBytes <= kQTile2,
              "the helper's (m, l) fit between the merge state and the second Q tile");
static_assert(kRowHelpO % 16 == 0 && kRowHelpStat % 16 == 0, "bulk copy destinations are 16-byte aligned");
static_assert(kGScratchEnd <= kAttnScratchBytes, "the row ATTN images fit the scratch");
// Tensor memory: the 16 splits' O^T accumulators (16 columns each, slot j at kTmemRowO + 16 j), then per worker
// group a key operand (32 columns) and S^T (16 columns), 64 columns apart.
constexpr uint32_t kTmemRowO = 0;
constexpr uint32_t kTmemRowGroup = kTmemRowO + kTopK * kHeads;  // 256
constexpr uint32_t kTmemGroupStride = 64;
static_assert(kTmemRowGroup + kGroups * kTmemGroupStride <= kTmemCols, "the row ATTN columns fit");

// One K / V page into its ring slot: the keys (codes + scales) complete the ring's full barrier of the item, the values
// their region's own vfull barrier, so the group decodes the keys (and issues QK) as soon as they landed while the
// values are still in flight. The values alternate between two regions of the slot by ATTN round (item j: region
// (j / kRingSlots) & 1, barrier vfull + 8 slot for region 0 and vfull2 + 8 slot for region 1, phase
// (j / (2 kRingSlots)) & 1): a slot's item goes back to the producer right after its keys are decoded (unless it is the
// group's last, see run_row_items), and the copy of the item a round later takes the keys' region and the other value
// region while this round's values are still decoded (after the group's previous PV product).
constexpr uint32_t kKvVRegionBytes = kPageDataBytes + kPageScaleBytes;
static_assert(kKvVScale == kKvVData + kPageDataBytes && kKvVData + 2 * kKvVRegionBytes <= kSlotBytes &&
                  kKvVRegionBytes % 16 == 0,
              "two value regions (codes + scales) fit one slot after the keys");
__host__ __device__ constexpr uint32_t kv_vregion(int j) { return uint32_t((j / kRingSlots) & 1) * kKvVRegionBytes; }
__device__ __forceinline__ uint32_t kv_vbar(uint32_t vfull, uint32_t vfull2, uint32_t item, int j) {
  return ((j / kRingSlots) & 1 ? vfull2 : vfull) + 8u * (item % kRingSlots);
}
// The bulk-copy sources of the K / V pages (scales, values) and their page strides, stashed in shared memory by the
// producer lane at the kernel start (kv_src_stash) and read back at the copies: this late in the kernel the parameters'
// constant-bank lines are cold, and the first page's scale copy would wait one L2 round trip after the selection.
struct KvSrc {
  uint64_t k_scale, v_data, v_scale, k_scale_stride, v_data_stride, v_scale_stride;
};
__device__ __forceinline__ void kv_src_stash(const Params &p, KvSrc &stash) {
  stash = KvSrc{reinterpret_cast<uint64_t>(p.k_scale), reinterpret_cast<uint64_t>(p.v_data),
                reinterpret_cast<uint64_t>(p.v_scale), uint64_t(p.k_scale_stride), uint64_t(p.v_data_stride),
                uint64_t(p.v_scale_stride)};
}
// j: the item's local ATTN index (ring item item0 + j).
__device__ __forceinline__ void load_kv_page(const Params &p, const KvSrc &src, const Ring &ring, uint32_t vfull,
                                             uint32_t vfull2, uint32_t item, uint32_t slot, int phys, uint64_t policy,
                                             int j) {
  const uint32_t vbar = kv_vbar(vfull, vfull2, item, j), vslot = slot + kv_vregion(j);
  ring_expect(ring, item, kPageDataBytes + kPageScaleBytes);
  tma_load_3d(slot + kKvKData, &p.tm_k, 0, 0, phys, ring.full_bar(item), policy);
  bulk_g2s(slot + kKvKScale, reinterpret_cast<const uint8_t *>(src.k_scale) + int64_t(phys) * int64_t(src.k_scale_stride),
           kPageScaleBytes, ring.full_bar(item), policy);
  mbar_arrive_expect_tx(vbar, kPageDataBytes + kPageScaleBytes);
  bulk_g2s(vslot + kKvVData, reinterpret_cast<const uint8_t *>(src.v_data) + int64_t(phys) * int64_t(src.v_data_stride),
           kPageDataBytes, vbar, policy);
  bulk_g2s(vslot + kKvVScale, reinterpret_cast<const uint8_t *>(src.v_scale) + int64_t(phys) * int64_t(src.v_scale_stride),
           kPageScaleBytes, vbar, policy);
}
// The values of ATTN item j (local index: ring item item0 + j) landed (its region's vfull barrier: the region's use
// (j / kRingSlots) >> 1 of the call).
template <bool kDiag>
__device__ __forceinline__ void wait_values(const Params &p, const Deadline<kDiag> &dl, uint32_t vfull, uint32_t vfull2,
                                            uint32_t item0, int j) {
  mbar_wait<kDiag>(p, dl, 0x7c0u + uint32_t(j), kv_vbar(vfull, vfull2, item0 + uint32_t(j), j),
                   (uint32_t(j) / (2u * kRingSlots)) & 1u);
}

// ---- producer: the row's selected K / V pages (ring items item0 .. item0 + count - 1, slot order) ----
// first_issued: one arrival once the copies of the first ring round are issued (the issue thread's L2 prefetches of
// the later pages queue behind them on the SM's copy engine).
template <bool kDiag>
__device__ __forceinline__ void produce_row_pages(const Params &p, const KvSrc &stash, const Deadline<kDiag> &dl,
                                                  const Ring &ring, int kv,
                                                  const int *logical, const int *physical, int count, uint32_t item0,
                                                  uint64_t epoch, uint32_t first_issued, uint32_t vfull,
                                                  uint32_t vfull2, uint32_t kv_acquired) {
  // A page may serve several rows of its request (each row CTA reads it once): normal L2 priority.
  uint64_t policy;
  asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(policy));
  const KvSrc src = stash;  // (shared memory: one LDS each)
  bool kv_ready = false;
  const int first_round = count < kRingSlots ? count : kRingSlots;
  if (first_round == 0) mbar_arrive(first_issued);
  for (int i = 0; i < count; ++i) {
    const uint32_t item = item0 + uint32_t(i);
    const uint32_t slot = ring_reserve<kDiag>(p, dl, ring, item);
    const int phys = physical[i];
    if (!kv_ready && logical[i] >= new_row_page(kv)) {
      // A page that may hold this call's rows (non-mega: the FIN stage's K / V cache rows): this thread's
      // griddepcontrol.wait, then its proxy fence before its copies. The history pages before it are inputs that no
      // stage of the call writes (a known row copies them before the wait).
      pdl_wait();
      fence_proxy_async_global();
      kv_ready = true;
    }
    load_kv_page(p, src, ring, vfull, vfull2, item, slot, phys, policy, i);
    if (i + 1 == first_round) mbar_arrive(first_issued);
  }
}

// ---- ATTN helpers ----
// A helper's item j: (row, slot) with its logical / physical page (ring item item0 + j, worker group j % 4).
struct HelperItems {
  int logical[kHelperMaxItems], physical[kHelperMaxItems], row[kHelperMaxItems], slot[kHelperMaxItems];
};
__device__ __forceinline__ __nv_bfloat16 *helper_o(const Params &p, int row, int slot) {
  return reinterpret_cast<__nv_bfloat16 *>(p.arena + arena::kHelperO) + (size_t(row) * kTopK + slot) * (kHeadDim * kHeads);
}
__device__ __forceinline__ float *helper_stat(const Params &p, int row, int slot) {
  return reinterpret_cast<float *>(p.arena + arena::kHelperStat) + (size_t(row) * kTopK + slot) * (2 * kHeads);
}
__device__ __forceinline__ uint64_t *help_done(const Params &p, int row) {
  return reinterpret_cast<uint64_t *>(p.arena + arena::kHelpDone + size_t(row) * arena::kLine);
}
// The producer lane: the helper's K / V pages (ring items item0 .. item0 + count - 1, item order).
template <bool kDiag>
__device__ __forceinline__ void produce_helper_pages(const Params &p, const KvSrc &stash, const Deadline<kDiag> &dl,
                                                     const Ring &ring,
                                                     const int (&kv)[kBatch], const HelperItems &items, int count,
                                                     uint32_t item0, uint64_t epoch, uint32_t first_issued,
                                                     uint32_t vfull, uint32_t vfull2, uint32_t kv_acquired) {
  uint64_t policy;
  asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(policy));
  const KvSrc src = stash;  // (shared memory: one LDS each)
  bool kv_ready = false;
  const int first_round = count < kRingSlots ? count : kRingSlots;
  if (first_round == 0) mbar_arrive(first_issued);
  for (int i = 0; i < count; ++i) {
    const uint32_t item = item0 + uint32_t(i);
    const uint32_t slot = ring_reserve<kDiag>(p, dl, ring, item);
    const int phys = items.physical[i];
    if (!kv_ready && items.logical[i] >= new_row_page(kv[items.row[i] / kRows])) {
      pdl_wait();
      fence_proxy_async_global();
      kv_ready = true;
    }
    load_kv_page(p, src, ring, vfull, vfull2, item, slot, phys, policy, i);
    if (i + 1 == first_round) mbar_arrive(first_issued);
  }
}

// The row's Q tile (row = head, 128 B of E4M3 dims, 128B swizzle) staged by one warp (the issue warp) at kQTileRow from the
// Q finishers' records: every lane's 8 records in flight at once, then a proxy fence for the tensor cores (the caller
// arrives on q_staged, which the first QK product of each worker group waits for). (Non-mega: the records were written
// by the FIN stage, completed by the caller's griddepcontrol.wait: each is read once, not polled.)
template <bool kDiag>
__device__ __forceinline__ void stage_row_q_warp(const Params &p, const Deadline<kDiag> &dl, uint8_t *scratch, int row,
                                                 uint32_t tag, int lane) {
  constexpr int kRecs = kHeads * (kHeadDim / 8);  // 256 records [head][m]
  constexpr int kPerLane = kRecs / 32;
  const uint8_t *src = p.arena + arena::kQRec + size_t(row) * kRecs * 16;
  uint4 v[kPerLane];
#pragma unroll
  for (int k = 0; k < kPerLane; ++k) v[k] = ld_rec(src + size_t(lane + 32 * k) * 16);
#pragma unroll
  for (int k = 0; k < kPerLane; ++k) {
    const int rec = lane + 32 * k, h = rec / (kHeadDim / 8), m = rec % (kHeadDim / 8);
    *reinterpret_cast<uint2 *>(scratch + kQTileRow + sw128_offset(h, 8 * m)) = make_uint2(v[k].x, v[k].y);
  }
  fence_proxy_async_shared();
}
// Position of key k (0..127) along the K dimension of the PV product: the P image's byte and the V image's row of k.
// Inside each 32-key block (one K32 step of the product) key 32 q + t1 + 8 i takes position 32 q + 4 t1 + i: the
// softmax thread holding keys t1 + 8 i (i < 4) of a warp then stores each head's four P bytes as one 32-bit word.
// The product sums over the same keys per K32 step (only their order inside the step differs).
__host__ __device__ constexpr int kv_pos(int key) { return (key & ~31) | ((key & 7) << 2) | ((key >> 3) & 3); }

// The 128 values of a K/V page decoded (QMUL4) into the group's [position][128 B] 128B-swizzled V image (key k at row
// kv_pos(k)). Warp quad covers keys 32 quad .. 32 quad + 31, dims 32 (l % 4) .. + 31 of a key per lane l: in step i
// lanes 4 m .. 4 m + 3 take key 8 i + m of the warp's 32 for even m and 8 (i ^ 1) + m for odd m, so each 8-lane phase
// reads two keys of opposite parity (the two 64-byte halves of the banks) and writes two image rows of opposite parity
// (kv_pos bit 0 = key bit 3: disjoint 128B-swizzle chunk sets): no bank conflicts on either side.
__device__ __forceinline__ void decode_v_page(uint32_t slot, uint32_t image, int quad, int lane) {
  const int qq = lane & 3, m = lane >> 2, p = m & 1;
  // Step i's offsets in closed form (the same addresses as k32 = 8 (i ^ p) + m, key = 32 quad + k32, image row kv_pos(key),
  // 16-byte chunks 2 qq ^ (row & 7) and its neighbour): step 0 = key 32 quad + 8 p + m at image row 32 quad + 4 m + p;
  // odd steps move 8 s keys (s = 1 - 2 p) and s rows with the chunk index changed by s (+144 s image bytes), steps 2, 3
  // two more key groups (+1024 source bytes) and two rows with chunk bit 1 flipped (+256 + 32 r, r = 1 - 2 (qq & 1)).
  // A key's scales sit at its source offset / 8; the second chunk is the first's address with bit 4 flipped.
  const int s = 1 - 2 * p, r = 1 - 2 * (qq & 1);
  const uint32_t src0 = uint32_t((32 * quad + 8 * p + m) * 64 + 16 * qq);
  const int row0 = 32 * quad + 4 * m + p;
  const uint32_t dst0 = uint32_t(row0 * 128) + (uint32_t((2 * qq) ^ (row0 & 7)) << 4);
  const uint32_t src_odd = uint32_t(512 * s), dst_odd = uint32_t(144 * s), dst_hi = uint32_t(256 + 32 * r);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t src = src0 + ((i & 1) ? src_odd : 0u) + ((i & 2) ? 1024u : 0u);
    const uint32_t dst = dst0 + ((i & 1) ? dst_odd : 0u) + ((i & 2) ? dst_hi : 0u);
    const uint4 packed = lds_128(slot + kKvVData + src);
    const uint32_t sw = lds_u16(slot + kKvVScale + (src >> 3));  // scales of dims 32 qq .. + 15, + 16 .. + 31
    const uint32_t s0 = __byte_perm(sw, 0, 0x0000), s1 = __byte_perm(sw, 0, 0x1111);
    uint4 o0, o1;
    o0.x = qmul4(uint16_t(packed.x), s0);
    o0.y = qmul4(uint16_t(packed.x >> 16), s0);
    o0.z = qmul4(uint16_t(packed.y), s0);
    o0.w = qmul4(uint16_t(packed.y >> 16), s0);
    o1.x = qmul4(uint16_t(packed.z), s1);
    o1.y = qmul4(uint16_t(packed.z >> 16), s1);
    o1.z = qmul4(uint16_t(packed.w), s1);
    o1.w = qmul4(uint16_t(packed.w >> 16), s1);
    sts_128(image + dst, o0);
    sts_128(image + (dst ^ 16u), o1);
  }
}
static_assert(kv_pos(0) == 0 && kv_pos(1) == 4 && kv_pos(8) == 1 && kv_pos(31) == 31 && kv_pos(33) == 36,
              "kv_pos permutes keys inside their 32-key block");

// Transposing butterfly over the warp: v[c] (16 columns per lane) -> the reduction over all 32 lanes of
// column lane >> 1 (both lanes of a pair hold it). op is commutative, so pair partners agree bitwise.
template <bool kMax>
__device__ __forceinline__ float butterfly16(const float (&v)[16], int lane) {
  auto op = [](float a, float b) { return kMax ? fmaxf(a, b) : __fadd_rn(a, b); };
  float w[8], x[4], y[2];
  const bool b4 = (lane & 16) != 0, b3 = (lane & 8) != 0, b2 = (lane & 4) != 0, b1 = (lane & 2) != 0;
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

// Softmax of row r's 16 columns (S^T at s_col, this warp's quadrant) over the page's keys: P^T into the
// group's K-major P image ([head][key position] bytes, see kv_pos) and the FP32 partial maxima / sums per (head,
// quadrant) ([head][4]).
// Thread (t0, t1) = (lane & 3, lane >> 2) holds keys 32 quad + t1 + 8 i (i < 4) of heads 2 t0, 2 t0 + 1, 2 t0 + 8,
// 2 t0 + 9 (two 16x256b loads), so the per-head reductions over the warp's keys take three shuffle levels (the lanes of
// equal t0) and each thread derives its four heads' bias itself.
template <bool kDiag>
__device__ __forceinline__ void softmax_group_row(uint8_t *pimg, float *pmax, float *psum, uint32_t s_col, int valid,
                                                  float c, int group, int quad, int lane, DiagLaps &dg) {
  const int t0 = lane & 3, t1 = lane >> 2;
  uint32_t va[8], vb[8];
  const uint32_t base = s_col + (uint32_t(32 * quad) << 16);
  tmem_ld_16x256b_x2_nowait(base, va);                 // keys 32 quad + t1 (+ 8)
  tmem_ld_16x256b_x2_nowait(base + (16u << 16), vb);  // keys 32 quad + 16 + t1 (+ 8)
  tmem_wait_ld();
  diag_lap<kDiag>(dg, 0);
  // s[i][hh]: key 32 quad + t1 + 8 i, head 2 t0 + (hh & 1) + 8 (hh >> 1).
  // (Keys past the row's visible tokens of its local page score -FLT_MAX: P = 0 there.)
  float s[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t *v = i < 2 ? va : vb;
    const int o = 2 * (i & 1);
    s[i][0] = __uint_as_float(v[o]);
    s[i][1] = __uint_as_float(v[o + 1]);
    s[i][2] = __uint_as_float(v[o + 4]);
    s[i][3] = __uint_as_float(v[o + 5]);
  }
  if (valid < kPage) {  // the row's local page (block-uniform)
#pragma unroll
    for (int i = 0; i < 4; ++i)
      if (32 * quad + t1 + 8 * i >= valid) {
#pragma unroll
        for (int hh = 0; hh < 4; ++hh) s[i][hh] = -3.402823466e+38f;
      }
  }
  // Per head the exact maximum over the warp's keys (the thread's four, then the eight lanes of equal t0), as a
  // transposing butterfly over t1: bit 0 of t1 splits the heads {hh 0, 1} | {2, 3}, bit 1 then the pair's element, bit 2
  // completes the maximum; the lane ends with head hh = 2 b0 + b1 (b0, b1 = t1 bits 0, 1), each such head on the two
  // lanes of t1 bit 2. Four shuffles instead of twelve, the same exact maxima.
  float mx[4];
#pragma unroll
  for (int hh = 0; hh < 4; ++hh) mx[hh] = fmaxf(fmaxf(s[0][hh], s[1][hh]), fmaxf(s[2][hh], s[3][hh]));
  const bool b0 = (t1 & 1) != 0, b1 = (t1 & 2) != 0;
  const int hown = 2 * t0 + int(b1) + 8 * int(b0);  // the head this lane reduces (hh = 2 b0 + b1)
  {
    const float k0 = b0 ? mx[2] : mx[0], k1 = b0 ? mx[3] : mx[1];
    const float x0 = b0 ? mx[0] : mx[2], x1 = b0 ? mx[1] : mx[3];
    const float a0 = fmaxf(k0, __shfl_xor_sync(0xffffffffu, x0, 4));
    const float a1 = fmaxf(k1, __shfl_xor_sync(0xffffffffu, x1, 4));
    float m = fmaxf(b1 ? a1 : a0, __shfl_xor_sync(0xffffffffu, b1 ? a0 : a1, 8));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 16));
    if ((t1 & 4) == 0) pmax[4 * hown + quad] = m;
  }
  diag_lap<kDiag>(dg, 1);
  group_sync(group);
  diag_lap<kDiag>(dg, 2);
  float mh[4];
#pragma unroll
  for (int hh = 0; hh < 4; ++hh) {
    const float4 q4 = *reinterpret_cast<const float4 *>(pmax + 4 * (2 * t0 + (hh & 1) + 8 * (hh >> 1)));
    mh[hh] = fmaxf(fmaxf(q4.x, q4.y), fmaxf(q4.z, q4.w));
  }
  // bias = m (-c) + log2 448 and the exponents s c + bias: the scalar FMAs as f32x2 pairs of heads (hh 0, 1 | 2, 3).
  const uint64_t c2 = f2_pack(c, c);
  const uint64_t b01 = f2_fma(f2_pack(mh[0], mh[1]), f2_pack(-c, -c), f2_pack(8.807354922057604f, 8.807354922057604f));
  const uint64_t b23 = f2_fma(f2_pack(mh[2], mh[3]), f2_pack(-c, -c), f2_pack(8.807354922057604f, 8.807354922057604f));
  float e[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 x01 = f2_unpack(f2_fma(f2_pack(s[i][0], s[i][1]), c2, b01));
    const float2 x23 = f2_unpack(f2_fma(f2_pack(s[i][2], s[i][3]), c2, b23));
    e[i][0] = ex2_approx(x01.x);
    e[i][1] = ex2_approx(x01.y);
    e[i][2] = ex2_approx(x23.x);
    e[i][3] = ex2_approx(x23.y);
  }
  // P^T at the keys' positions (kv_pos): keys 32 quad + t1 + 8 i (i < 4) are positions 32 quad + 4 t1 + i, so each
  // head's four bytes (i ascending) are one 32-bit store.
#pragma unroll
  for (int hh = 0; hh < 4; ++hh) {
    const uint32_t lo = f32x2_to_e4m3x2(e[0][hh], e[1][hh]);  // positions 4 t1, 4 t1 + 1
    const uint32_t hi = f32x2_to_e4m3x2(e[2][hh], e[3][hh]);  // positions 4 t1 + 2, 4 t1 + 3
    *reinterpret_cast<uint32_t *>(pimg + sw128_offset(2 * t0 + (hh & 1) + 8 * (hh >> 1), 32 * quad + 4 * t1)) =
        lo | (hi << 16);
  }
  // Per head the FP32 sum of P over the warp's keys (the same lanes; partners add commutatively, bitwise equal).
  // (the same additions in the same order per head, two heads per f32x2 instruction)
  uint64_t s01 = f2_add(f2_add(f2_pack(e[0][0], e[0][1]), f2_pack(e[1][0], e[1][1])),
                        f2_add(f2_pack(e[2][0], e[2][1]), f2_pack(e[3][0], e[3][1])));
  uint64_t s23 = f2_add(f2_add(f2_pack(e[0][2], e[0][3]), f2_pack(e[1][2], e[1][3])),
                        f2_add(f2_pack(e[2][2], e[2][3]), f2_pack(e[3][2], e[3][3])));
  // The same transposing butterfly for the sums, level by level in the order of the per-head butterfly (t1 bit 0, then
  // bit 1, then bit 2; partners add commutatively), so every head's sum is bitwise the former one.
  {
    const float2 p01 = f2_unpack(s01), p23 = f2_unpack(s23);
    const float sx = b0 ? p01.x : p23.x, sy = b0 ? p01.y : p23.y;
    const float2 av = f2_unpack(f2_add(b0 ? s23 : s01, f2_pack(__shfl_xor_sync(0xffffffffu, sx, 4),
                                                              __shfl_xor_sync(0xffffffffu, sy, 4))));
    float sum = __fadd_rn(b1 ? av.y : av.x, __shfl_xor_sync(0xffffffffu, b1 ? av.x : av.y, 8));
    sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 16));
    if ((t1 & 4) == 0) psum[4 * hown + quad] = sum;
  }
  diag_lap<kDiag>(dg, 3);
}
// The split's (m, l) of head h from the group's partials ([head][quadrant]; l in quadrant order).
__device__ __forceinline__ void split_stat(const float *pmax, const float *psum, int h, float &m, float &l) {
  const float4 m4 = *reinterpret_cast<const float4 *>(pmax + 4 * h);
  const float4 l4 = *reinterpret_cast<const float4 *>(psum + 4 * h);
  m = fmaxf(fmaxf(m4.x, m4.y), fmaxf(m4.z, m4.w));
  l = __fadd_rn(__fadd_rn(__fadd_rn(l4.x, l4.y), l4.z), l4.w);
}

// The warp of a worker group that issues the group's tensor-core products: quad `group` (warp 5 group), one per
// sub-partition (warp w runs on sub-partition w % 4). The four groups' QK / PV products then enter four MMA instruction
// queues instead of one (quad 0 of every group would put all of them on sub-partition 0's few queue entries).
__device__ __forceinline__ constexpr int issue_quad(int group) { return group & (kGroupWarps - 1); }

// One worker group over its slots j = group, group + 4, .. < count (software-pipelined): while PV(j) runs, the keys
// of slot j + 4 are decoded and its QK product issued; its values are decoded once PV(j) has read the V image.
// qk_bar / pv_bar: the group's own barriers (one commit each per slot).
template <bool kDiag>
__device__ __forceinline__ void run_row_items(const Params &p, const Deadline<kDiag> &dl, const Ring &ring,
                                              uint8_t *scratch, uint32_t tmem, const int *logical, int count, int kv,
                                              int r, uint32_t item0, uint32_t qk_bar, uint32_t pv_bar, int group,
                                              int quad, int lane, uint32_t round1, uint32_t vfull, uint32_t vfull2,
                                              uint32_t q_staged) {
  int j = group;
  // round1 (one arrival per group): the group's first page landed, or it has none.
  if (j >= count) {
    if (32 * quad + lane == 0) mbar_arrive(round1);
    return;
  }
  const uint32_t scratch_u32 = smem_u32(scratch);
  const int gtid = 32 * quad + lane;
  const float c = p.softmax_log2_scale;
  const uint32_t gcols = tmem + kTmemRowGroup + kTmemGroupStride * uint32_t(group);  // lane 0
  const uint32_t kop = gcols, s_col = gcols + 32u, quadrant = uint32_t(32 * quad) << 16;
  const uint32_t vimg = scratch_u32 + kGVImage + 16384u * uint32_t(group);
  const uint32_t pimg_u32 = scratch_u32 + kGPImage + 2048u * uint32_t(group);
  uint8_t *pimg = scratch + kGPImage + 2048 * group;
  float *pmax = reinterpret_cast<float *>(scratch + kGPart + 512 * group);
  float *psum = pmax + 4 * kHeads;
  float *stat_m = reinterpret_cast<float *>(scratch + kRowStatM);
  float *stat_l = reinterpret_cast<float *>(scratch + kRowStatL);
  uint32_t qk_phase = 0u, pv_phase = 0u;
  // The group's tensor-core operands as warp-uniform values (lane 0's): issued by an elected lane of the group's
  // first warp without per-instruction election loops.
  const uint32_t u_kop = warp_uniform(kop), u_scol = warp_uniform(s_col), u_qk = warp_uniform(qk_bar);
  const uint32_t u_pv = warp_uniform(pv_bar), u_vimg = warp_uniform(vimg), u_pimg = warp_uniform(pimg_u32);
  const uint32_t u_ocol = warp_uniform(tmem + kTmemRowO);
  const uint64_t u_qd = sw128_desc(warp_uniform(scratch_u32 + kQTileRow));
  // Slot j's keys into the operand and its QK product (the operand and S^T are free). The group's first product waits for
  // the issue warp's Q tile (q_staged), staged while TOPK ran.
  // Once every warp of the group decoded the keys (the group barrier), item jj goes back to the producer unless it is the
  // group's last (jj + kGroups >= count): the copy of item jj + kGroups then takes the keys' region and the other value
  // region (kv_vregion: last used by item jj - kGroups, whose values were decoded before these keys) while this item's
  // values are still decoded after the group's previous PV product. The group's last item is released after its values
  // (below): the ring item after it in this slot is a Wo item, which takes the whole slot.
  bool q_wait = true;
  auto keys_and_qk = [&](uint32_t slot, int jj) {
    score::decode_page(slot + kKvKData, gtid, kop + quadrant);
    tc_fence_before();
    group_sync(group);
    if (gtid == 0 && jj + kGroups < count) ring_release(ring, item0 + uint32_t(jj));
    if (quad == issue_quad(group) && elect_one()) {
      if (q_wait) mbar_wait<kDiag>(p, dl, 0x431u, q_staged, 0u);
      tc_fence_after();
#pragma unroll
      for (int k = 0; k < kHeadDim / 32; ++k)
        mma_f8_ts<kHeads>(u_scol, u_kop + uint32_t(8 * k), u_qd + uint64_t(2 * k), k != 0);
      tc_commit(u_qk);
    }
    q_wait = false;
  };
  // Diagnostics (group 0's thread 0): per-segment cycle sums over the group's slots.
  uint32_t t_pro = 0, t_qk = 0, t_soft = 0, t_acq = 0, t_kdec = 0, t_pv = 0, t_vdec = 0, t0 = dclk<kDiag>();
  DiagLaps dg = {{0u, 0u, 0u, 0u, 0u, 0u}, 0u};
  auto lap = [&](uint32_t &acc) {
    if constexpr (kDiag) {
      const uint32_t t = dclk<kDiag>();
      acc += t - t0;
      t0 = t;
    }
  };
  {
    const uint32_t slot = ring_acquire<kDiag>(p, dl, ring, item0 + uint32_t(j));
    if (gtid == 0) mbar_arrive(round1);
    tc_fence_after();
    keys_and_qk(slot, j);
    wait_values<kDiag>(p, dl, vfull, vfull2, item0, j);
    decode_v_page(slot + kv_vregion(j), vimg, quad, lane);
    fence_proxy_async_shared();
    group_sync(group);
    if (gtid == 0 && j + kGroups >= count) ring_release(ring, item0 + uint32_t(j));  // (the group's last item)
  }
  lap(t_pro);
#pragma unroll 1
  for (; j < count; j += kGroups) {
    const int jn = j + kGroups;
    const bool next = jn < count;
    // (non-mega) The group starts its last item: this CTA lets the next stage kernel (OPROJ) launch.
    if (!next && gtid == 0) pdl_trigger();
    mbar_wait<kDiag>(p, dl, 0x770u + uint32_t(group), qk_bar, qk_phase);
    qk_phase ^= 1u;
    tc_fence_after();
    lap(t_qk);
    if constexpr (kDiag) dg.t0 = dclk<kDiag>();
    softmax_group_row<kDiag>(pimg, pmax, psum, s_col, score::valid_tokens(kv, r, logical[j]), c, group, quad, lane, dg);
    fence_proxy_async_shared();
    tc_fence_before();
    if constexpr (kDiag) diag_lap<kDiag>(dg, 4);
    group_sync(group);  // P image and partial maxima / sums written; S^T read
    if constexpr (kDiag) diag_lap<kDiag>(dg, 5);
    if (quad == issue_quad(group)) {
      const uint32_t u_j = warp_uniform(uint32_t(j));
      if (elect_one()) {
        tc_fence_after();
        const uint32_t o_col = u_ocol + uint32_t(kHeads) * u_j;
#pragma unroll
        for (int k = 0; k < kPage / 32; ++k)
          mma_f8_ss_t<kHeads, true, false>(o_col, sw128_mn_desc(u_vimg) + uint64_t(k * (32 * 128 / 16)),
                                           sw128_desc(u_pimg) + uint64_t(2 * k), k != 0);
        tc_commit(u_pv);
      }
    }
    lap(t_soft);
    // The next slot's keys and QK product while PV(j) runs (QK(j) is complete and S^T was read).
    uint32_t nslot = 0u;
    if (next) {
      nslot = ring_acquire<kDiag>(p, dl, ring, item0 + uint32_t(jn));
      lap(t_acq);
      tc_fence_after();
      keys_and_qk(nslot, jn);
      lap(t_kdec);
    }
    mbar_wait<kDiag>(p, dl, 0x778u + uint32_t(group), pv_bar, pv_phase);
    pv_phase ^= 1u;
    tc_fence_after();
    lap(t_pv);
    // diagnostics: group 0's rounds (PV of slot j complete): j = 0 -> 7, 4 -> 15, 8 -> 20, 12 -> 19
    if (group == 0 && j == 0) trace<kDiag>(p, 7, gtid);
    // Split j's (m, l) per head (quadrant 0's warp), as the split stat records of the COMBINE contract.
    if (quad == 0 && lane < kHeads) {
      float m, l;
      split_stat(pmax, psum, lane, m, l);
      stat_m[j * kHeads + lane] = m;
      stat_l[j * kHeads + lane] = l;
    }
    if (next) {
      // PV(j) is complete: the V image is free.
      wait_values<kDiag>(p, dl, vfull, vfull2, item0, jn);
      decode_v_page(nslot + kv_vregion(jn), vimg, quad, lane);
      fence_proxy_async_shared();
    }
    group_sync(group);  // P image and partials read; the next V image complete; the next slot read
    if (next && gtid == 0 && jn + kGroups >= count) ring_release(ring, item0 + uint32_t(jn));  // (the group's last item)
    lap(t_vdec);
  }
  if constexpr (kDiag) {
    // softmax sub-segments: 16 TMEM load, 17 max + partial stores, 8 first group barrier, 20 bias / exp / P / sum,
    // 15 proxy + tcgen05 fences, 7 second group barrier; 18 the whole softmax segment (incl. the PV issue).
    const int t = group == 0 ? gtid : 1;
    (void)t;  // diagnostics: ids 15..20 carry the helpers' ATTN timeline and the HelpDone hand-off (see the kernel)
  }
}

// A helper's items on its worker groups (item j -> group j % 4, ring item item0 + j; the pipeline of run_row_items with
// the item's own row: Q tile, request length, valid tokens). After each PV product the group publishes the split:
// BF16(O scale_v) of every head for its dims and (m, l) per head, untagged (the caller releases HelpDone).
template <bool kDiag>
__device__ __forceinline__ void run_helper_items(const Params &p, const Deadline<kDiag> &dl, const Ring &ring,
                                                 uint8_t *scratch, uint32_t tmem, const HelperItems &items, int count,
                                                 const int (&kv)[kBatch], int row0, uint32_t item0, uint32_t qk_bar,
                                                 uint32_t pv_bar, int group, int quad, int lane, uint32_t row_done,
                                                 uint32_t round1, uint32_t vfull, uint32_t vfull2) {
  const int gtid = 32 * quad + lane;
  // row_done[k] (16 arrivals, one per worker warp): this warp stored every split of its group's items of the helper's
  // row k (k = 0: row0, the early row; k = 1: the other) — right after its last such item's stores (before the group
  // takes up its next item, whose pages may still be landing), or at once without any.
  int last0 = -1, last1 = -1;
  for (int i = group; i < count; i += kGroups) {
    if (items.row[i] == row0)
      last0 = i;
    else
      last1 = i;
  }
  if (lane == 0) {
    if (last0 < 0) mbar_arrive(row_done);
    if (last1 < 0) mbar_arrive(row_done + 8u);
  }
  int j = group;
  // round1 (one arrival per group): the group's first page landed, or it has none.
  if (j >= count) {
    if (gtid == 0) mbar_arrive(round1);
    return;
  }
  const uint32_t scratch_u32 = smem_u32(scratch);
  const float c = p.softmax_log2_scale, vs = p.v_out_scale;
  const uint32_t gcols = tmem + kTmemRowGroup + kTmemGroupStride * uint32_t(group);  // lane 0
  const uint32_t kop = gcols, s_col = gcols + 32u, quadrant = uint32_t(32 * quad) << 16;
  const uint32_t vimg = scratch_u32 + kGVImage + 16384u * uint32_t(group);
  const uint32_t pimg_u32 = scratch_u32 + kGPImage + 2048u * uint32_t(group);
  uint8_t *pimg = scratch + kGPImage + 2048 * group;
  float *pmax = reinterpret_cast<float *>(scratch + kGPart + 512 * group);
  float *psum = pmax + 4 * kHeads;
  uint32_t qk_phase = 0u, pv_phase = 0u;
  // The group's tensor-core operands as warp-uniform values (see run_row_items).
  const uint32_t u_kop = warp_uniform(kop), u_scol = warp_uniform(s_col), u_qk = warp_uniform(qk_bar);
  const uint32_t u_pv = warp_uniform(pv_bar), u_vimg = warp_uniform(vimg), u_pimg = warp_uniform(pimg_u32);
  const uint32_t u_ocol = warp_uniform(tmem + kTmemRowO), u_scratch = warp_uniform(scratch_u32);
  // Item i's Q tile (its row's: the first row's at kQTile, the second's at kQTile2), warp-uniform.
  auto qtile = [&](int i) { return items.row[i] == row0 ? kQTile : kQTile2; };
  // Item i's keys into the operand and its QK product (the operand and S^T are free).
  auto keys_and_qk = [&](uint32_t slot, uint32_t qt) {
    score::decode_page(slot + kKvKData, gtid, kop + quadrant);
    tc_fence_before();
    group_sync(group);
    if (quad == issue_quad(group)) {
      const uint64_t qd = sw128_desc(u_scratch + warp_uniform(qt));
      if (elect_one()) {
        tc_fence_after();
#pragma unroll
        for (int k = 0; k < kHeadDim / 32; ++k)
          mma_f8_ts<kHeads>(u_scol, u_kop + uint32_t(8 * k), qd + uint64_t(2 * k), k != 0);
        tc_commit(u_qk);
      }
    }
  };
  {
    const uint32_t slot = ring_acquire<kDiag>(p, dl, ring, item0 + uint32_t(j));
    if (gtid == 0) mbar_arrive(round1);
    tc_fence_after();
    keys_and_qk(slot, qtile(j));
    wait_values<kDiag>(p, dl, vfull, vfull2, item0, j);
    decode_v_page(slot + kv_vregion(j), vimg, quad, lane);
    fence_proxy_async_shared();
    group_sync(group);
    if (gtid == 0) ring_release(ring, item0 + uint32_t(j));
  }
#pragma unroll 1
  for (; j < count; j += kGroups) {
    const int jn = j + kGroups;
    const bool next = jn < count;
    const int row = items.row[j];
    mbar_wait<kDiag>(p, dl, 0x790u + uint32_t(group), qk_bar, qk_phase);
    qk_phase ^= 1u;
    tc_fence_after();
    DiagLaps no_laps;
    softmax_group_row<false>(pimg, pmax, psum, s_col, score::valid_tokens(kv[row / kRows], row % kRows, items.logical[j]),
                             c, group, quad, lane, no_laps);
    fence_proxy_async_shared();
    tc_fence_before();
    group_sync(group);  // P image and partial maxima / sums written; S^T read
    if (quad == issue_quad(group)) {
      const uint32_t u_j = warp_uniform(uint32_t(j));
      if (elect_one()) {
        tc_fence_after();
        const uint32_t o_col = u_ocol + uint32_t(kHeads) * u_j;
#pragma unroll
        for (int k = 0; k < kPage / 32; ++k)
          mma_f8_ss_t<kHeads, true, false>(o_col, sw128_mn_desc(u_vimg) + uint64_t(k * (32 * 128 / 16)),
                                           sw128_desc(u_pimg) + uint64_t(2 * k), k != 0);
        tc_commit(u_pv);
      }
    }
    // PV(j), then the split's stores and (at the row's last item of this group) this warp's arrival on the row's
    // row_done before the next item is taken up: a row's release does not wait for the next item's pages to land.
    mbar_wait<kDiag>(p, dl, 0x798u + uint32_t(group), pv_bar, pv_phase);
    pv_phase ^= 1u;
    tc_fence_after();
    // The split: (m, l) per head (quadrant 0's warp) and BF16(O scale_v) of this thread's dim for the 16 heads.
    if (quad == 0 && lane < kHeads) {
      float m, l;
      split_stat(pmax, psum, lane, m, l);
      *reinterpret_cast<float2 *>(helper_stat(p, row, items.slot[j]) + 2 * lane) = make_float2(m, l);
    }
    {
      uint32_t v[16];
      tmem_ld16(tmem + kTmemRowO + uint32_t(kHeads * j) + quadrant, v);
      uint32_t w[8];
#pragma unroll
      for (int h = 0; h < kHeads / 2; ++h) {
        const __nv_bfloat162 b = __floats2bfloat162_rn(__fmul_rn(__uint_as_float(v[2 * h]), vs),
                                                       __fmul_rn(__uint_as_float(v[2 * h + 1]), vs));
        w[h] = *reinterpret_cast<const uint32_t *>(&b);  // (low half: head 2 h)
      }
      // [head quad][dim][4 heads]: each warp's store of a quad is 256 contiguous bytes, as the merge's loads.
      uint2 *dst = reinterpret_cast<uint2 *>(helper_o(p, row, items.slot[j]));
#pragma unroll
      for (int q = 0; q < kHeads / 4; ++q) dst[q * kHeadDim + gtid] = make_uint2(w[2 * q], w[2 * q + 1]);
    }
    if (j == last0 || j == last1) {
      // This warp's stores of the row's splits are ordered before lane 0's arrival (the issue thread's release after
      // the 16 arrivals is cumulative over them).
      __syncwarp();
      if (lane == 0) mbar_arrive(j == last0 ? row_done : row_done + 8u);
    }
    // The next item's keys and QK product (QK(j) and PV(j) are complete: the operand, S^T and the P image are free).
    uint32_t nslot = 0u;
    if (next) {
      nslot = ring_acquire<kDiag>(p, dl, ring, item0 + uint32_t(jn));
      tc_fence_after();
      keys_and_qk(nslot, qtile(jn));
      // PV(j) is complete: the V image is free.
      wait_values<kDiag>(p, dl, vfull, vfull2, item0, jn);
      decode_v_page(nslot + kv_vregion(jn), vimg, quad, lane);
      fence_proxy_async_shared();
    }
    tc_fence_before();
    group_sync(group);  // P image and partials read; the next V image complete; the next slot read
    if (gtid == 0 && next) ring_release(ring, item0 + uint32_t(jn));
  }
}

// 32 lanes x 4 columns of 32 bits (this warp's lane quadrant), no wait.
__device__ __forceinline__ void tmem_ld4_nowait(uint32_t addr, uint32_t (&v)[4]) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x4.b32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3])
               : "r"(addr)
               : "memory");
}

// A kernel parameter pinned in a register (an asm move: the compiler cannot re-read it from the constant bank at its
// use): late in the kernel the parameters' constant-bank lines miss, and the merges' output stores come last.
__device__ __forceinline__ uint64_t pin_param(uint64_t v) {
  uint64_t r;
  asm volatile("mov.b64 %0, %1;" : "=l"(r) : "l"(v));
  return r;
}
// ---- COMBINE (local): the row's 16 splits merged in split order (the arithmetic of the split-record COMBINE:
// M = max of the valid splits' m (l > 0), w = exp2(c (m - M)), L = sum l w, O = sum BF16(O_s scale_v) w, then
// O / L as MXFP8). All 512 worker threads; every PV product is complete and visible (caller: tc_fence_before,
// worker barrier, tc_fence_after). Warp w: heads 4 (w / 4) .. + 3, dims 32 (w % 4) + lane.
// The slots past the row's valid ones carry l = 0, w = 0 and zero split values: their FMAs (fma(0, 0, x) = x, every
// running sum here starts at +0 and never holds -0) leave the sums bitwise unchanged, so the chains run branch-free over
// all 16 slots (the merge is issue-bound on its 16 warps).
template <bool kDiag>
__device__ __forceinline__ void merge_row(const Params &p, const Deadline<kDiag> &dl, uint8_t *scratch, uint32_t tmem,
                                          int row, int count, uint32_t tmem_read, uint32_t help_ready,
                                          uint32_t help_stat, int tid, int warp, int lane) {
  const uint64_t o_out_b = pin_param(reinterpret_cast<uint64_t>(p.o_out));
  const uint64_t o_sf_b = pin_param(reinterpret_cast<uint64_t>(p.o_sf_out));
  const uint64_t arena_b = pin_param(reinterpret_cast<uint64_t>(p.arena));
  const float c = p.softmax_log2_scale;
  float *stat_m = reinterpret_cast<float *>(scratch + kRowStatM);
  float *stat_l = reinterpret_cast<float *>(scratch + kRowStatL);
  float *wts = reinterpret_cast<float *>(scratch + kRowW);
  float *inv_l = reinterpret_cast<float *>(scratch + kRowInvL);
  const int h0 = 4 * (warp / kGroupWarps), quad = warp % kGroupWarps, dim = 32 * quad + lane;
  const int local = count < kRowSlots ? count : kRowSlots;
  // The CTA's own splits first (their tensor-memory reads overlap the helper's release): BF16(O scale_v) of this
  // thread's dim and heads h0 .. h0 + 3, packed (heads h0, h0 + 1 | h0 + 2, h0 + 3), the values the merge adds below
  // (zero past the valid slots).
  const uint32_t quadrant = uint32_t(32 * quad) << 16;
  const float vs = p.v_out_scale;
  // (Every slot's tensor-memory load in flight at once, one wait. The loads are unconditional: a predicated load, its
  // registers' zero default joined after the branch, made the compiler wait for each load before the next one, 12
  // serialized tensor-memory round trips. The slots past the valid ones read allocated columns whose values are dropped
  // below.)
  uint32_t own[kRowSlots][2];
  {
    uint32_t v[kRowSlots][4];
#pragma unroll
    for (int k = 0; k < kRowSlots; ++k) tmem_ld4_nowait(tmem + kTmemRowO + uint32_t(kHeads * k + h0) + quadrant, v[k]);
    // (the merge weights are computed while the loads land)
    // Weights and 1 / L: thread t < 256 = (head t / 16, slot t % 16); a half-warp holds one head's 16 slots. Every
    // slot's weight is written (0 for the slots without a split, l = 0). The helper's (m, l) (help_stat: the issue
    // warp's early bulk copy) usually landed during the row's ATTN.
    if (tid < kHeads * kTopK) {
      if (count > kRowSlots) mbar_wait<kDiag>(p, dl, 0x451u, help_stat, 0u);
      const int h = tid / kTopK, s = tid % kTopK;
      // (the own slots' (m, l) from the stats, the helper's from its copy)
      const float2 hs = s >= kRowSlots && s < count
                            ? *reinterpret_cast<const float2 *>(scratch + kRowHelpStat +
                                                                ((s - kRowSlots) * kHeads + h) * 8)
                            : make_float2(0.f, 0.f);
      const float m_mine = s < count ? (s < kRowSlots ? stat_m[s * kHeads + h] : hs.x) : -3.402823466e+38f;
      const float l_mine = s < count ? (s < kRowSlots ? stat_l[s * kHeads + h] : hs.y) : 0.f;
      float M = l_mine > 0.f ? m_mine : -3.402823466e+38f;
#pragma unroll
      for (int off = kTopK / 2; off > 0; off >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, off));
      const float w_mine = l_mine > 0.f ? ex2_approx(__fmul_rn(c, __fsub_rn(m_mine, M))) : 0.f;
      wts[s * kHeads + h] = w_mine;
      const int base = lane & ~(kTopK - 1);
      float L = 0.f;
#pragma unroll
      for (int k = 0; k < kTopK; ++k)
        L = __fmaf_rn(__shfl_sync(0xffffffffu, l_mine, base + k), __shfl_sync(0xffffffffu, w_mine, base + k), L);
      if (s == 0) inv_l[h] = L > 0.f ? __frcp_rn(L) : 0.f;
    }
    tmem_wait_ld();
    // (scale and BF16 rounding per value as before, two heads per f32x2 instruction)
    const uint64_t vs2 = f2_pack(vs, vs);
#pragma unroll
    for (int k = 0; k < kRowSlots; ++k) {
      const uint32_t lo =
          f2_to_bf16x2(f2_mul(f2_pack(__uint_as_float(v[k][0]), __uint_as_float(v[k][1])), vs2));
      const uint32_t hi =
          f2_to_bf16x2(f2_mul(f2_pack(__uint_as_float(v[k][2]), __uint_as_float(v[k][3])), vs2));
      own[k][0] = k < local ? lo : 0u;
      own[k][1] = k < local ? hi : 0u;
    }
  }
  // This warp's tensor-memory reads are complete: once every warp's are (tmem_read, one arrival per warp), the issue
  // thread may write OPROJ's columns (the Wo copies, then the scale atoms) while the merge runs.
  tc_fence_before();
  __syncwarp();
  if (lane == 0) mbar_arrive(tmem_read);
  worker_sync();  // the weights and 1 / L
  // The 16 slots in split order (the own slots, then the helper's): one weight load (16-byte broadcast) and four FMAs
  // per slot. The own slots' chains run while the helper's partials may still land (help_ready); the same order.
  // (each head's chain as before: one FP32 FMA per slot in split order; heads h0, h0 + 1 | h0 + 2, h0 + 3 as f32x2 pairs)
  uint64_t acc01 = f2_pack(0.f, 0.f), acc23 = f2_pack(0.f, 0.f);
#pragma unroll
  for (int s = 0; s < kRowSlots; ++s) {
    const float4 w4 = *reinterpret_cast<const float4 *>(wts + s * kHeads + h0);
    acc01 = f2_fma(f2_from_bf16x2(own[s][0]), f2_pack(w4.x, w4.y), acc01);
    acc23 = f2_fma(f2_from_bf16x2(own[s][1]), f2_pack(w4.z, w4.w), acc23);
  }
  // The helper's splits (slots kRowSlots .. count - 1): the BF16 values of this thread's dim and heads h0 .. h0 + 3 (zero
  // past the valid slots), once the issue warp's bulk copy ([head quad][dim][4 heads]: 256 contiguous bytes per warp load)
  // landed (help_ready).
  uint2 hv[kHelperSlots];
#pragma unroll
  for (int i = 0; i < kHelperSlots; ++i) hv[i] = make_uint2(0u, 0u);
  if (count > kRowSlots) {
    mbar_wait<kDiag>(p, dl, 0x450u, help_ready, 0u);
    const uint32_t src = smem_u32(scratch) + kRowHelpO + uint32_t((h0 / 4) * kHeadDim + dim) * 8u;
#pragma unroll
    for (int i = 0; i < kHelperSlots; ++i)
      if (kRowSlots + i < count) hv[i] = lds_64(src + uint32_t(i) * kHelpSlotOBytes);
  }
#pragma unroll
  for (int i = 0; i < kHelperSlots; ++i) {
    const float4 w4 = *reinterpret_cast<const float4 *>(wts + (kRowSlots + i) * kHeads + h0);
    acc01 = f2_fma(f2_from_bf16x2(hv[i].x), f2_pack(w4.x, w4.y), acc01);
    acc23 = f2_fma(f2_from_bf16x2(hv[i].y), f2_pack(w4.z, w4.w), acc23);
  }
  // The four heads' outputs and their K32 groups' maxima |o| (exact; the warp-wide reductions issued back to back),
  // then the MXFP8 bytes and (lane 0) the group scales.
  const float4 il = *reinterpret_cast<const float4 *>(inv_l + h0);
  const float2 o01 = f2_unpack(f2_mul(acc01, f2_pack(il.x, il.y))), o23 = f2_unpack(f2_mul(acc23, f2_pack(il.z, il.w)));
  const float ov[4] = {o01.x, o01.y, o23.x, o23.y};
  float am[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) asm volatile("redux.sync.max.abs.f32 %0, %1, 0xffffffff;" : "=f"(am[i]) : "f"(ov[i]));
  uint8_t *const o_dst = reinterpret_cast<uint8_t *>(o_out_b) + (size_t(row) * kHeads + h0) * kHeadDim + dim;
  uint8_t *const sf_dst = reinterpret_cast<uint8_t *>(o_sf_b) + h0 * kSfAtomBytes + sf_atom_offset(row, quad);
  uint8_t *const gsf_dst = reinterpret_cast<uint8_t *>(arena_b) + arena::kOGroupSf +
                           (size_t(row / kOGroupTokens) * kHeads + h0) * kSfAtomBytes +
                           sf_atom_offset(row % kOGroupTokens, quad);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint32_t code;
    float inv;
    attn_out_scale(am[i], code, inv);
    o_dst[i * kHeadDim] = uint8_t(f32x2_to_e4m3x2(__fmul_rn(ov[i], inv), 0.f) & 0xffu);
    if (lane == 0) {
      sf_dst[i * kSfAtomBytes] = uint8_t(code);
      // The same scale in the row's OPROJ token-group atom (group row row % 32: TMEM column 0 of the group's copy).
      gsf_dst[i * kSfAtomBytes] = uint8_t(code);
    }
  }
}

// ---- solo rows: the row's 16 splits merged from this CTA's tensor memory (merge_row without a helper's splits) ----
// All 512 worker threads; every PV product is complete and visible (the caller's tensor-memory fences and worker barrier).
// Warp w: heads 4 (w / 4) .. + 3, dims 32 (w % 4) + lane; the arithmetic, split order and outputs of merge_row.
template <bool kDiag>
__device__ __forceinline__ void merge_solo(const Params &p, const Deadline<kDiag> &dl, uint8_t *scratch, uint32_t tmem,
                                           int row, int count, uint32_t tmem_read, int tid, int warp, int lane) {
  const uint64_t o_out_b = pin_param(reinterpret_cast<uint64_t>(p.o_out));
  const uint64_t o_sf_b = pin_param(reinterpret_cast<uint64_t>(p.o_sf_out));
  const uint64_t arena_b = pin_param(reinterpret_cast<uint64_t>(p.arena));
  const float c = p.softmax_log2_scale;
  float *stat_m = reinterpret_cast<float *>(scratch + kRowStatM);
  float *stat_l = reinterpret_cast<float *>(scratch + kRowStatL);
  float *wts = reinterpret_cast<float *>(scratch + kRowW);
  float *inv_l = reinterpret_cast<float *>(scratch + kRowInvL);
  const int h0 = 4 * (warp / kGroupWarps), quad = warp % kGroupWarps, dim = 32 * quad + lane;
  const uint32_t quadrant = uint32_t(32 * quad) << 16;
  const uint64_t vs2 = f2_pack(p.v_out_scale, p.v_out_scale);
  // BF16(O scale_v) of this thread's dim and heads h0 .. h0 + 3 per slot (zero past the valid slots), in two batches of
  // eight unconditional tensor-memory loads (one wait each; see merge_row); the weights are computed under the first.
  constexpr int kBatchSlots = kTopK / 2;
  uint32_t own[kTopK][2];
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    uint32_t v[kBatchSlots][4];
#pragma unroll
    for (int k = 0; k < kBatchSlots; ++k)
      tmem_ld4_nowait(tmem + kTmemRowO + uint32_t(kHeads * (kBatchSlots * half + k) + h0) + quadrant, v[k]);
    if (half == 0 && tid < kHeads * kTopK) {
      // Weights and 1 / L: thread t < 256 = (head t / 16, slot t % 16); a half-warp holds one head's 16 slots. Every
      // slot's weight is written (0 for the slots without a split, l = 0).
      const int h = tid / kTopK, s = tid % kTopK;
      const float m_mine = s < count ? stat_m[s * kHeads + h] : -3.402823466e+38f;
      const float l_mine = s < count ? stat_l[s * kHeads + h] : 0.f;
      float M = l_mine > 0.f ? m_mine : -3.402823466e+38f;
#pragma unroll
      for (int off = kTopK / 2; off > 0; off >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, off));
      const float w_mine = l_mine > 0.f ? ex2_approx(__fmul_rn(c, __fsub_rn(m_mine, M))) : 0.f;
      wts[s * kHeads + h] = w_mine;
      const int base = lane & ~(kTopK - 1);
      float L = 0.f;
#pragma unroll
      for (int k = 0; k < kTopK; ++k)
        L = __fmaf_rn(__shfl_sync(0xffffffffu, l_mine, base + k), __shfl_sync(0xffffffffu, w_mine, base + k), L);
      if (s == 0) inv_l[h] = L > 0.f ? __frcp_rn(L) : 0.f;
    }
    tmem_wait_ld();
#pragma unroll
    for (int k = 0; k < kBatchSlots; ++k) {
      const int s = kBatchSlots * half + k;
      const uint32_t lo =
          f2_to_bf16x2(f2_mul(f2_pack(__uint_as_float(v[k][0]), __uint_as_float(v[k][1])), vs2));
      const uint32_t hi =
          f2_to_bf16x2(f2_mul(f2_pack(__uint_as_float(v[k][2]), __uint_as_float(v[k][3])), vs2));
      own[s][0] = s < count ? lo : 0u;
      own[s][1] = s < count ? hi : 0u;
    }
  }
  // This warp's tensor-memory reads are complete (tmem_read: one arrival per warp; see merge_row).
  tc_fence_before();
  __syncwarp();
  if (lane == 0) mbar_arrive(tmem_read);
  worker_sync();  // the weights and 1 / L
  // The 16 slots in split order (one FP32 FMA per slot and head; heads h0, h0 + 1 | h0 + 2, h0 + 3 as f32x2 pairs).
  uint64_t acc01 = f2_pack(0.f, 0.f), acc23 = f2_pack(0.f, 0.f);
#pragma unroll
  for (int s = 0; s < kTopK; ++s) {
    const float4 w4 = *reinterpret_cast<const float4 *>(wts + s * kHeads + h0);
    acc01 = f2_fma(f2_from_bf16x2(own[s][0]), f2_pack(w4.x, w4.y), acc01);
    acc23 = f2_fma(f2_from_bf16x2(own[s][1]), f2_pack(w4.z, w4.w), acc23);
  }
  // The four heads' outputs and their K32 groups' maxima |o|, then the MXFP8 bytes and (lane 0) the group scales.
  const float4 il = *reinterpret_cast<const float4 *>(inv_l + h0);
  const float2 o01 = f2_unpack(f2_mul(acc01, f2_pack(il.x, il.y))), o23 = f2_unpack(f2_mul(acc23, f2_pack(il.z, il.w)));
  const float ov[4] = {o01.x, o01.y, o23.x, o23.y};
  float am[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) asm volatile("redux.sync.max.abs.f32 %0, %1, 0xffffffff;" : "=f"(am[i]) : "f"(ov[i]));
  uint8_t *const o_dst = reinterpret_cast<uint8_t *>(o_out_b) + (size_t(row) * kHeads + h0) * kHeadDim + dim;
  uint8_t *const sf_dst = reinterpret_cast<uint8_t *>(o_sf_b) + h0 * kSfAtomBytes + sf_atom_offset(row, quad);
  uint8_t *const gsf_dst = reinterpret_cast<uint8_t *>(arena_b) + arena::kOGroupSf +
                           (size_t(row / kOGroupTokens) * kHeads + h0) * kSfAtomBytes +
                           sf_atom_offset(row % kOGroupTokens, quad);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint32_t code;
    float inv;
    attn_out_scale(am[i], code, inv);
    o_dst[i * kHeadDim] = uint8_t(f32x2_to_e4m3x2(__fmul_rn(ov[i], inv), 0.f) & 0xffu);
    if (lane == 0) {
      sf_dst[i * kSfAtomBytes] = uint8_t(code);
      gsf_dst[i * kSfAtomBytes] = uint8_t(code);
    }
  }
}

// ---- pair mode (kPairAttn): the split exchange and the merge of this CTA's heads ----
// After both CTAs of the row's pair ran their slots (half h: slots kPairSlots h .. + kPairSlots - 1, O^T of local slot j
// at kTmemRowO + 16 j, (m, l) at stat_m / stat_l [j][head]), each sends the other the BF16(O scale_v) of the other's heads
// (kPairHeads per CTA) and their (m, l), by asynchronous stores into the other's shared memory that complete the
// other's receive barrier. Receive layout (the V images are free once this CTA's ATTN is over): BF16 [head pair (4)]
// [dim (128)][peer slot (8)][2 heads] (32 contiguous bytes per (head pair, dim): two 16-byte stores per sending thread)
// and (m, l) [peer slot (8)][head (8)] (float2; invalid slots carry (-FLT_MAX, 0)).
constexpr uint32_t kPairRecvStat = kQTile2;  // the second Q tile's area (helpers only)
constexpr uint32_t kPairRecvStatBytes = uint32_t(kPairSlots * kPairHeads * 8);
constexpr uint32_t kPairRecvO = kGVImage;
constexpr uint32_t kPairRecvOBytes = uint32_t((kPairHeads / 2) * kHeadDim * kPairSlots * 4);
constexpr uint32_t kPairRecvBytes = kPairRecvStatBytes + kPairRecvOBytes;
// The CTA's partials of the peer's heads, staged in the receive layout for one bulk copy into the peer's receive buffer
// (1024 16-byte remote stores per CTA took ~1.5 us to land): OPROJ's split-exchange receive buffer (oproj::kXchg, after
// the token groups' scale atoms; tc_oproj.cuh asserts the identity), idle until this CTA's OPROJ releases peer_free,
// which follows the merge, and the peer's merge (which waits for this copy) precedes its writes there.
constexpr uint32_t kPairStageO = kActScale + uint32_t(kOGroups) * kOprojBlocks * kSfAtomBytes;
// Merge state: {w, l} per (slot, head) [16][8] and 1 / L per head [8] (over the row's merge weights' area).
constexpr uint32_t kPairWl = kRowW;
constexpr uint32_t kPairInvL = kPairWl + uint32_t(kTopK * kPairHeads * 8);
static_assert(kRowInvL + kHeads * 4 <= kPairRecvStat && kPairRecvStat + kPairRecvStatBytes <= kGVImage,
              "the received stats fit before the V images");
static_assert(kPairInvL + kPairHeads * 4 <= kPairRecvStat, "the pair merge state fits before the received stats");
static_assert(kPairRecvO + kPairRecvOBytes <= kActScale, "the received partials precede OPROJ's O scale atoms");
static_assert(kPairHeads * kTopK <= kWorkerThreads && kPairSlots * kPairHeads <= kWorkerThreads, "one thread per item");

__device__ __forceinline__ void tmem_ld2_nowait(uint32_t addr, uint32_t (&v)[2]) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x2.b32 {%0,%1}, [%2];" : "=r"(v[0]), "=r"(v[1]) : "r"(addr) : "memory");
}
// A bulk copy of shared-memory bytes into another CTA of the cluster, completing that CTA's mbarrier transaction count.
__device__ __forceinline__ void bulk_s2s_cluster(uint32_t dst, uint32_t src, uint32_t bytes, uint32_t remote_bar) {
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               ::"r"(dst), "r"(src), "r"(bytes), "r"(remote_bar)
               : "memory");
}
// An 8-byte store into another CTA of the cluster completing 8 bytes of that CTA's mbarrier transaction count.
__device__ __forceinline__ void st_async_cluster_v2(uint32_t addr, uint32_t a, uint32_t b, uint32_t remote_bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1,%2}, [%3];"
               ::"r"(addr), "r"(a), "r"(b), "r"(remote_bar)
               : "memory");
}
__device__ __forceinline__ uint32_t bf16x2_scaled(uint32_t lo, uint32_t hi, float vs) {
  const uint32_t a = __bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(__uint_as_float(lo), vs)));
  const uint32_t b = __bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(__uint_as_float(hi), vs)));
  return a | (b << 16);
}

// All 512 worker threads of one CTA of the pair, after its ATTN (every PV product complete and visible: the caller's
// tensor-memory fences and worker barrier) and the cluster wait (the peer's barriers are initialized). count = the row's
// valid slots (a prefix of the 16). recv_bar / free_bar: this CTA's receive barrier (one arrival with the expected bytes
// plus the peer's transactions) and its peer-free barrier (one remote arrival: the peer's receive buffer is armed and
// free). Warp w: head pair q = w / 4 (heads hb + 2 q, + 1 merged here, hp + 2 q, + 1 sent), dim 32 (w % 4) + lane.
template <bool kDiag>
__device__ __forceinline__ void merge_pair(const Params &p, const Deadline<kDiag> &dl, uint8_t *scratch, uint32_t tmem,
                                           int row, int half, int count, uint32_t tmem_read, uint32_t recv_bar,
                                           uint32_t free_bar,
                                           uint32_t stat_bar, uint32_t stat_recv, const float2 *recv_stat, int tid,
                                           int warp, int lane) {
  const uint64_t o_out_b = pin_param(reinterpret_cast<uint64_t>(p.o_out));
  const uint64_t o_sf_b = pin_param(reinterpret_cast<uint64_t>(p.o_sf_out));
  const uint64_t arena_b = pin_param(reinterpret_cast<uint64_t>(p.arena));
  const float c = p.softmax_log2_scale, vs = p.v_out_scale;
  const int peer = 1 - half;
  const int hb = kPairHeads * half, hp = kPairHeads * peer;  // this CTA's heads, the peer's heads
  const int s_own = kPairSlots * half;                        // global split index of local slot 0
  const int own_count = min(max(count - s_own, 0), kPairSlots);
  const int q = warp / kGroupWarps, quad = warp % kGroupWarps, dim = 32 * quad + lane;
  const uint32_t quadrant = uint32_t(32 * quad) << 16;
  const uint32_t scratch_u32 = smem_u32(scratch);
  float *stat_m = reinterpret_cast<float *>(scratch + kRowStatM);
  float *stat_l = reinterpret_cast<float *>(scratch + kRowStatL);
  // This CTA's receive buffer is free (its ATTN is over): arm the receive barriers (partials; the (m, l) records, whose
  // receive area is in the static shared memory, which no other phase uses), then release the buffer to the peer.
  if (tid == 0) {
    mbar_arrive_expect_tx(recv_bar, kPairRecvOBytes);
    mbar_arrive_expect_tx(stat_bar, kPairRecvStatBytes);
    mbar_arrive_remote(cluster_map(free_bar, uint32_t(peer)));
  }
  // The (m, l) of the peer's heads over the local slots first, into the peer's static receive area at once (no wait for
  // the peer's ATTN): the peer computes its merge weights while the partials below are converted and in flight.
  if (tid < kPairSlots * kPairHeads) {
    const int j = tid / kPairHeads, hl = tid % kPairHeads;
    const bool v = j < own_count;
    const float m = v ? stat_m[j * kHeads + hp + hl] : -3.402823466e+38f;
    const float l = v ? stat_l[j * kHeads + hp + hl] : 0.f;
    st_async_cluster_v2(cluster_map(stat_recv, uint32_t(peer)) + uint32_t(tid * 8), __float_as_uint(m),
                        __float_as_uint(l), cluster_map(stat_bar, uint32_t(peer)));
  }
  float *wl = reinterpret_cast<float *>(scratch + kPairWl);
  float *inv_l = reinterpret_cast<float *>(scratch + kPairInvL);
  // The local slots' BF16(O scale_v) of this thread's dim: own heads (merged here) and the peer's heads (sent).
  uint32_t own[kPairSlots], snd[kPairSlots];
  {
    // (unconditional loads, one wait: see merge_row; the values of slots past own_count are dropped below)
    uint32_t a[kPairSlots][2], b[kPairSlots][2];
#pragma unroll
    for (int j = 0; j < kPairSlots; ++j) {
      tmem_ld2_nowait(tmem + kTmemRowO + uint32_t(kHeads * j + hb + 2 * q) + quadrant, a[j]);
      tmem_ld2_nowait(tmem + kTmemRowO + uint32_t(kHeads * j + hp + 2 * q) + quadrant, b[j]);
    }
    tmem_wait_ld();
    // (bf16x2_scaled's values: each scaled in FP32 and rounded to BF16, two per f32x2 multiply / packed conversion)
    const uint64_t vs2 = f2_pack(vs, vs);
#pragma unroll
    for (int j = 0; j < kPairSlots; ++j) {
      const uint32_t ow = f2_to_bf16x2(f2_mul(f2_pack(__uint_as_float(a[j][0]), __uint_as_float(a[j][1])), vs2));
      const uint32_t sw = f2_to_bf16x2(f2_mul(f2_pack(__uint_as_float(b[j][0]), __uint_as_float(b[j][1])), vs2));
      own[j] = j < own_count ? ow : 0u;
      snd[j] = j < own_count ? sw : 0u;
    }
  }
  // This warp's tensor-memory reads are complete (tmem_read: one arrival per warp; see merge_row).
  tc_fence_before();
  __syncwarp();
  if (lane == 0) mbar_arrive(tmem_read);
  // The peer's heads of the local slots staged in the receive layout (32 contiguous bytes per (head pair, dim)), then,
  // once the peer's buffer is free, one bulk copy of all of them into it (a thread outside the weight threads issues it).
  {
    const uint32_t stage = scratch_u32 + kPairStageO + uint32_t((q * kHeadDim + dim) * kPairSlots * 4);
    sts_128(stage, make_uint4(snd[0], snd[1], snd[2], snd[3]));
    sts_128(stage + 16u, make_uint4(snd[4], snd[5], snd[6], snd[7]));
  }
  fence_proxy_async_shared();  // the staged partials (generic stores) before the bulk copy's reads
  worker_sync();
  if (tid == kPairHeads * kTopK) {
    mbar_wait_cluster<kDiag>(p, dl, 0x460u, free_bar, 0u);
    bulk_s2s_cluster(cluster_map(scratch_u32 + kPairRecvO, uint32_t(peer)), scratch_u32 + kPairStageO, kPairRecvOBytes,
                     cluster_map(recv_bar, uint32_t(peer)));
  }
  // Weights and 1 / L of this CTA's heads: thread t < 128 = (head hl = t / 16, global slot s = t % 16); a half-warp holds
  // one head's 16 slots (the arithmetic of merge_row); once the peer's (m, l) landed (its partials may still be in flight).
  // (After every thread's partials are staged and sent: computed while the loads landed, the weight threads' wait for the
  // peer's (m, l) held the sends, and the peer's merge waits for all of them.)
  if (tid < kPairHeads * kTopK) {
    mbar_wait_cluster<kDiag>(p, dl, 0x462u, stat_bar, 0u);
    const int hl = tid / kTopK, s = tid % kTopK;
    float m_mine = -3.402823466e+38f, l_mine = 0.f;
    if (s < count) {
      if (s >= s_own && s < s_own + kPairSlots) {
        m_mine = stat_m[(s - s_own) * kHeads + hb + hl];
        l_mine = stat_l[(s - s_own) * kHeads + hb + hl];
      } else {
        const float2 ml = recv_stat[(s - kPairSlots * peer) * kPairHeads + hl];
        m_mine = ml.x;
        l_mine = ml.y;
      }
    }
    float M = l_mine > 0.f ? m_mine : -3.402823466e+38f;
#pragma unroll
    for (int off = kTopK / 2; off > 0; off >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, off));
    const float w_mine = l_mine > 0.f ? ex2_approx(__fmul_rn(c, __fsub_rn(m_mine, M))) : 0.f;
    wl[s * kPairHeads + hl] = w_mine;  // [slot][head]: a thread's two heads 2 q, 2 q + 1 adjacent (one f32x2 operand)
    const int base = lane & ~(kTopK - 1);
    float L = 0.f;
    // (slots without a split: l = w = 0, fma(0, 0, L) = L; branch-free as merge_row)
#pragma unroll
    for (int k = 0; k < kTopK; ++k)
      L = __fmaf_rn(__shfl_sync(0xffffffffu, l_mine, base + k), __shfl_sync(0xffffffffu, w_mine, base + k), L);
    if (s == 0) inv_l[hl] = L > 0.f ? __frcp_rn(L) : 0.f;
  }
  worker_sync();  // the weights and 1 / L
  // The 16 splits in split order: slots 0..7 (half 0's), then 8..15 (half 1's); own values from registers, the peer's
  // from the receive buffer. The slots without a split carry zero values (own: past own_count; received: the peer sends
  // zeros past its own count) and w = 0, so the chains run branch-free (fma(0, 0, x) = x; the sums start at +0, as
  // merge_row). Half 0's own slots come first: their chains run while the peer's partials may still land.
  // (each head's chain as before: one FP32 FMA per slot in split order; heads 2 q, 2 q + 1 as one f32x2 pair)
  uint64_t acc = f2_pack(0.f, 0.f);
  auto fma_slots = [&](int s0, const uint32_t (&v)[kPairSlots]) {
#pragma unroll
    for (int j = 0; j < kPairSlots; ++j) {
      const float2 w2 = *reinterpret_cast<const float2 *>(wl + (s0 + j) * kPairHeads + 2 * q);  // w of heads 2q, 2q+1
      acc = f2_fma(f2_from_bf16x2(v[j]), f2_pack(w2.x, w2.y), acc);
    }
  };
  if (half == 0) fma_slots(0, own);
  // The peer's partials of this CTA's heads.
  mbar_wait_cluster<kDiag>(p, dl, 0x461u, recv_bar, 0u);
  const uint4 r0 = lds_128(scratch_u32 + kPairRecvO + uint32_t((q * kHeadDim + dim) * kPairSlots * 4));
  const uint4 r1 = lds_128(scratch_u32 + kPairRecvO + uint32_t((q * kHeadDim + dim) * kPairSlots * 4) + 16u);
  const uint32_t rcv[kPairSlots] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
  if (half == 0) {
    fma_slots(kPairSlots, rcv);
  } else {
    fma_slots(0, rcv);
    fma_slots(kPairSlots, own);
  }
  // The two heads' outputs and their K32 groups' maxima |o| (exact; the warp-wide reductions issued back to back), then
  // the MXFP8 bytes and (lane 0) the group scales.
  const float2 il = *reinterpret_cast<const float2 *>(inv_l + 2 * q);
  const float2 o2 = f2_unpack(f2_mul(acc, f2_pack(il.x, il.y)));
  const float ov[2] = {o2.x, o2.y};
  float am[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) asm volatile("redux.sync.max.abs.f32 %0, %1, 0xffffffff;" : "=f"(am[i]) : "f"(ov[i]));
  const int h0 = hb + 2 * q;
  uint8_t *const o_dst = reinterpret_cast<uint8_t *>(o_out_b) + (size_t(row) * kHeads + h0) * kHeadDim + dim;
  uint8_t *const sf_dst = reinterpret_cast<uint8_t *>(o_sf_b) + h0 * kSfAtomBytes + sf_atom_offset(row, quad);
  uint8_t *const gsf_dst = reinterpret_cast<uint8_t *>(arena_b) + arena::kOGroupSf +
                           (size_t(row / kOGroupTokens) * kHeads + h0) * kSfAtomBytes +
                           sf_atom_offset(row % kOGroupTokens, quad);
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    uint32_t code;
    float inv;
    attn_out_scale(am[i], code, inv);
    o_dst[i * kHeadDim] = uint8_t(f32x2_to_e4m3x2(__fmul_rn(ov[i], inv), 0.f) & 0xffu);
    if (lane == 0) {
      sf_dst[i * kSfAtomBytes] = uint8_t(code);
      gsf_dst[i * kSfAtomBytes] = uint8_t(code);
    }
  }
}

}  // namespace attention_b9_12::ATTENTION_NS::attn
