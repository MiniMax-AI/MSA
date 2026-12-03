/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// ATTN + COMBINE on the tensor cores, row-centric (MegaAttention numerics per split: S = Q .
// QMUL4(K), P = exp2(s c - m c + log2 448) -> E4M3, l = sum of FP32 P, O = P . QMUL4(V); the
// unnormalized BF16(O * scale_v) partials with (m, l) per split are merged in FP32 in split order).
//
// Row r runs on CTA r, right after its own TOPK: the producer streams the row's selected K / V
// pages (one split per slot, ascending) through the CTA's K / V page buffers, and worker group g
// takes slots g, g + 4, ... Per slot the group decodes the page's keys into its tensor-memory
// operand (thread = key), multiplies them by the row's Q tile (S^T [128 keys][16 heads], TS form),
// runs the softmax (P^T K-major in its own P image), multiplies the decoded values by P (O^T [128
// dims][16 heads], kept in tensor memory: one 16-column accumulator per slot) and records (m, l) in
// shared memory. The next slot's keys and QK product overlap the current slot's PV product. Once
// every slot is done, the CTA merges the 16 splits (COMBINE arithmetic, split order) into the MXFP8
// output (o_out, o_sf_out in the 128x4 scale layout), read back by OPROJ.
#pragma once

#include "tc_proj.cuh"
#include "tc_score.cuh"

namespace mega_attention_b13_16::MEGA_ATTENTION_NS::attn {

static_assert(proj::kQStash >= score::kTopkTable + kMaxPages * 4,
              "the row's Q stash lies past TOPK's page table");

// Scratch (after TOPK: the whole region is free): the row's Q tile [16 heads][128 B] (128B
// swizzle), the splits' l, merge weights and 1 / L, the softmax partials of every slot, then per
// worker group a V image [128 keys][128 B] (128B swizzle, MN-major for the PV product) and a P
// image [128 keys][16 heads] (MN-major, no swizzle).
constexpr uint32_t kQTile = 0;
constexpr uint32_t kRowStatL = 2048; // f32 [16 slots][16 heads]
constexpr uint32_t kRowW =
    kRowStatL + kTopK * kHeads * 4;                       // f32 [16 slots][16 heads]: merge weights
constexpr uint32_t kRowInvL = kRowW + kTopK * kHeads * 4; // f32 [16 heads]: 1 / L
// The softmax partials of every slot (kept until the merge): f32 [16 slots][max | sum][4
// quadrants][16 head positions], 132 floats apart (16-byte aligned: a softmax thread reads its four
// heads' quadrant maxima as one 16-byte vector).
constexpr uint32_t kRowPart = 5248;
constexpr uint32_t kRowPartSlot = 2 * kGroupWarps * kHeads + 4; // floats per slot
static_assert(kRowPart % 16 == 0 && kRowPartSlot % 4 == 0, "16-byte aligned partial vectors");
// Head positions: the P image row of a key, the per-quadrant partials, the split columns of O^T,
// the merge weights and 1 / L order the 16 heads as [0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7,
// 14, 15] (position 4 t + k holds head 2 t + (k & 1) + 8 (k >> 1)): a softmax thread's four heads
// (2 t, 2 t + 1, 8 + 2 t, 9 + 2 t of its S^T fragments) are four adjacent bytes of P and four
// adjacent floats of the partials. The PV product's N order is the P image's, so the O^T columns
// follow it; the merge maps positions back to heads for its outputs. (Values and summation orders
// are the ones of the natural order; only storage positions differ.)
__host__ __device__ constexpr int head_pos(int h) {
  return 4 * ((h & 7) >> 1) + (h & 1) + 2 * (h >> 3);
}
__host__ __device__ constexpr int pos_head(int n) {
  return 2 * (n >> 2) + (n & 1) + 8 * ((n >> 1) & 1);
}
static_assert(pos_head(head_pos(5)) == 5 && pos_head(head_pos(10)) == 10 &&
                  head_pos(pos_head(7)) == 7,
              "the head positions are a permutation");
constexpr uint32_t kGVImage = 16384; // [4 groups][128 keys][128 B] (SW128)
constexpr uint32_t kGPImage =
    kGVImage + 4 * 16384; // [4 groups][128 keys][16 heads] (MN-major, no swizzle)
constexpr uint32_t kGScratchEnd = kGPImage + 4 * 2048;
static_assert(kRowInvL + kHeads * 4 <= kRowPart && kRowPart + kTopK * kRowPartSlot * 4 <= kGVImage,
              "the row's Q tile, merge state and softmax partials fit before the V images");
static_assert(kGScratchEnd <= kAttnScratchBytes, "the row ATTN images fit the scratch");
// Tensor memory: the 16 splits' O^T accumulators (16 columns each, slot j at kTmemRowO + 16 j),
// then per worker group a key operand (32 columns) and S^T (16 columns), 64 columns apart.
constexpr uint32_t kTmemRowO = 0;
constexpr uint32_t kTmemRowGroup = kTmemRowO + kTopK * kHeads; // 256
constexpr uint32_t kTmemGroupStride = 64;
static_assert(kTmemRowGroup + kGroups * kTmemGroupStride <= kTmemCols, "the row ATTN columns fit");

// ---- K / V page buffers: kAttnBufs single-page buffers of kKvBytes (18 KB, 1024-byte aligned)
// packed into the ring's region (seven pages in flight instead of the four 32 KB ring slots). Page
// j of the row uses buffer j % kAttnBufs. The groups take the pages round robin, so one buffer's
// successive pages belong to different groups that are not ordered with each other: every page has
// its own single-use barriers (one phase per call, parity 0), full[j] completing on the producer's
// transaction count and freed[j] on the one release of the group that decoded page j; page j is
// copied once page j - kAttnBufs (the buffer's previous page) was freed. The ring's item sequence
// (PROJ weights, then OPROJ's Wo blocks) does not count them: the producer writes the region only
// once the ring items before attn_item0 were released (wait_ring_released) and SCORE left it
// (ring_free), and OPROJ's Wo blocks only once every page was freed (drain). ----
constexpr int kAttnBufs = int(kRingBytes / kKvBytes); // 7
static_assert(kKvBytes % 1024 == 0 && kAttnBufs >= kGroups && kAttnBufs * kKvBytes <= kRingBytes,
              "the K / V page buffers keep the 128B-swizzle alignment and fit the ring's region");
struct AttnBufs {
  uint32_t base, full,
      freed; // shared addresses: buffer 0, full[0], freed[0] (kTopK barriers each, 8 bytes apart)
  __device__ __forceinline__ uint32_t buffer(int j) const {
    return base + uint32_t(j % kAttnBufs) * kKvBytes;
  }
  __device__ __forceinline__ uint32_t full_bar(int j) const { return full + 8u * uint32_t(j); }
  __device__ __forceinline__ uint32_t freed_bar(int j) const { return freed + 8u * uint32_t(j); }
};
// The ring items before next_item have been released (every slot's previous phase completed): the
// region is free of PROJ's weights (a CTA without PROJ item: at once).
template <bool kDiag>
__device__ __forceinline__ void wait_ring_released(const Params &p, const Deadline<kDiag> &dl,
                                                   const Ring &ring, uint32_t next_item) {
  for (int s = 0; s < kRingSlots; ++s) {
    const uint32_t reuse =
        next_item + (uint32_t(s) + kRingSlots - next_item % kRingSlots) % kRingSlots;
    mbar_wait<kDiag>(p, dl, 0x2b0u + uint32_t(s), ring.empty_bar(reuse), Ring::phase(reuse) ^ 1u);
  }
}
// Every page of the row (count pages) was freed: the ring's region may take OPROJ's Wo blocks.
template <bool kDiag>
__device__ __forceinline__ void drain_row_pages(const Params &p, const Deadline<kDiag> &dl,
                                                const AttnBufs &bufs, int count) {
  for (int j = count > kAttnBufs ? count - kAttnBufs : 0; j < count; ++j)
    mbar_wait<kDiag>(p, dl, 0x2b8u + uint32_t(j), bufs.freed_bar(j), 0u);
}

// ---- the row's selected K / V pages: page i into buffer i % kAttnBufs once page i - kAttnBufs was
// freed (slot order). A row whose selection comes out of TOPK on a CTA with SCORE pages (its ring
// region was claimed for the KI buffers, so PROJ's weights left it) has every slot of the first
// buffer round (slots 0 .. kAttnBufs - 1) copied, when it holds no row written by this call, by the
// TOPK thread that placed it (lane 0 of the slot's warp: the copies' bulk operations issue from
// several warps at once), right after its topk_done arrival (early_page; no hand-over through the
// producer's wake-up, slot count and ring checks, and no single lane issuing the round's copies in
// turn); the producer copies the rest (each once its buffer's previous page was freed). direct >=
// 0: the row sees at most kTopK pages, so its selection is pages 0 .. count - 1 of request `direct`
// (read from the page table here; TOPK writes the same selection) ----
__device__ __forceinline__ bool early_page(int slot, int logical, int kv) {
  return slot < kAttnBufs && logical >= 0 && logical < new_row_page(kv);
}
// One page (K data by TMA, K scales, V data and V scales by bulk copies) into the buffer of slot j.
__device__ __forceinline__ void copy_row_page(const Params &p, const AttnBufs &bufs, int j,
                                              int phys) {
  // A page may serve several rows of its request (each row CTA reads it once): normal L2 priority.
  uint64_t policy;
  asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(policy));
  const uint32_t slot = bufs.buffer(j), full = bufs.full_bar(j);
  mbar_arrive_expect_tx(full, kKvBytes);
  tma_load_3d(slot + kKvKData, &p.tm_k, 0, 0, phys, full, policy);
  bulk_g2s(slot + kKvKScale, p.k_scale + int64_t(phys) * p.k_scale_stride, kPageScaleBytes, full,
           policy);
  bulk_g2s(slot + kKvVData, p.v_data + int64_t(phys) * p.v_data_stride, kPageDataBytes, full,
           policy);
  bulk_g2s(slot + kKvVScale, p.v_scale + int64_t(phys) * p.v_scale_stride, kPageScaleBytes, full,
           policy);
}
template <bool kDiag>
__device__ __forceinline__ void produce_row_pages(const Params &p, const Deadline<kDiag> &dl,
                                                  const AttnBufs &bufs, int kv, const int *logical,
                                                  const int *physical, int count, uint64_t epoch,
                                                  int direct = -1, bool early = false) {
  // A page may serve several rows of its request (each row CTA reads it once): normal L2 priority.
  uint64_t policy;
  asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(policy));
  bool kv_ready = false;
  for (int i = 0; i < count; ++i) {
    if (early && early_page(i, logical[i], kv))
      continue; // copied by TOPK
    if (i >= kAttnBufs)
      mbar_wait<kDiag>(p, dl, 0x2a0u + uint32_t(i), bufs.freed_bar(i - kAttnBufs), 0u);
    const uint32_t slot = bufs.buffer(i), full = bufs.full_bar(i);
    const int phys =
        direct >= 0 ? __ldg(p.kv_indices + p.kv_table_stride * direct + i) : physical[i];
    const int page = direct >= 0 ? i : logical[i];
    if (!kv_ready && page >= new_row_page(kv)) {
      Counter::at(p.arena, arena::kCntKvReady)
          .spin<kDiag>(p, dl, 0x500u, uint64_t(kKvReadyArrivals) * epoch);
      fence_proxy_async_global();
      kv_ready = true;
    }
    mbar_arrive_expect_tx(full, kKvBytes);
    tma_load_3d(slot + kKvKData, &p.tm_k, 0, 0, phys, full, policy);
    bulk_g2s(slot + kKvKScale, p.k_scale + int64_t(phys) * p.k_scale_stride, kPageScaleBytes, full,
             policy);
    bulk_g2s(slot + kKvVData, p.v_data + int64_t(phys) * p.v_data_stride, kPageDataBytes, full,
             policy);
    bulk_g2s(slot + kKvVScale, p.v_scale + int64_t(phys) * p.v_scale_stride, kPageScaleBytes, full,
             policy);
  }
}

// The row's Q tile from the CTA's Q stash (written by proj::finish_row_q after PROJ; SCORE and TOPK
// leave it alone), then a proxy fence and the worker barrier. The caller's barrier follows TOPK's
// last use of the scratch.
__device__ __forceinline__ void copy_row_q(uint8_t *scratch, int tid) {
  constexpr int kChunks =
      kHeads * kHeadDim / 16; // 128 chunks of 16 bytes, the stash's SW128 layout kept
  if (tid < kChunks)
    *reinterpret_cast<uint4 *>(scratch + kQTile + 16 * tid) =
        *reinterpret_cast<const uint4 *>(scratch + proj::kQStash + 16 * tid);
  fence_proxy_async_shared();
  worker_sync();
}

// The 128 values of a K/V page decoded (QMUL4) into the group's [key][128 B] 128B-swizzled V image,
// in two steps: the thread's raw V chunks (its four (key, quarter) 16-byte code chunks and their
// two scale bytes each) into registers, so that the ring slot can be released before the group's V
// image is free (PV of the previous slot), then the decode of those registers into the V image.
// Warp quad covers keys 32 quad .. 32 quad + 31; in step i lane l takes key 32 quad + 8 i + l / 4,
// dims 32 (l % 4) .. + 31: consecutive lanes read consecutive 16 bytes of the dense 64-byte V rows
// (one key per lane would put four lanes of each quarter-warp on the same banks).
struct VRaw {
  uint4 packed[4];
  uint32_t sw[4];
};
__device__ __forceinline__ void load_v_raw(uint32_t slot, int quad, int lane, VRaw &r) {
  const int qq = lane & 3;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int key = 32 * quad + 8 * i + (lane >> 2);
    r.packed[i] = lds_128(slot + kKvVData + key * 64 + qq * 16);
    r.sw[i] = lds_u16(slot + kKvVScale + key * 8 + qq * 2);
  }
}
__device__ __forceinline__ void decode_v_raw(const VRaw &r, uint32_t image, int quad, int lane) {
  const int qq = lane & 3;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int key = 32 * quad + 8 * i + (lane >> 2);
    const uint4 packed = r.packed[i];
    const uint32_t s0 = __byte_perm(r.sw[i], 0, 0x0000), s1 = __byte_perm(r.sw[i], 0, 0x1111);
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

// Softmax of row r's 16 columns (S^T at s_col, this warp's quadrant) over the page's keys: P^T into
// the group's MN-major P image ([key][16 heads] bytes) and the FP32 partial maxima / sums per
// quadrant. S^T is read as four 16-lane x 8-column fragments: thread T = 4 u + t holds keys 32 quad
// + u + 8 i (i = 0..3) of heads 2 t, 2 t + 1, 8 + 2 t, 9 + 2 t, so each column reduces over the
// thread's four keys first and over the eight threads of equal t with three butterfly levels (four
// shuffles per reduction instead of sixteen; the biases come from shared memory).
__device__ __forceinline__ void softmax_group_row(uint8_t *pimg, float *pmax, uint32_t s_col,
                                                  int valid, float c, int group, int quad, int lane,
                                                  uint32_t pready_bar, float (&xs)[4]) {
  const int t = lane & 3, u = lane >> 2;
  const uint32_t q0 = uint32_t(32 * quad) << 16, q16 = uint32_t(32 * quad + 16) << 16;
  uint32_t a0[4], a1[4], b0[4], b1[4];
  tmem_ld16x256b_nowait(s_col + q0, a0);       // keys u, u + 8; heads 2t, 2t + 1
  tmem_ld16x256b_nowait(s_col + q0 + 8u, a1);  // keys u, u + 8; heads 8 + 2t, 9 + 2t
  tmem_ld16x256b_nowait(s_col + q16, b0);      // keys 16 + u, 24 + u; heads 2t, 2t + 1
  tmem_ld16x256b_nowait(s_col + q16 + 8u, b1); // keys 16 + u, 24 + u; heads 8 + 2t, 9 + 2t
  tmem_wait_ld();
  // s[i][j]: key 32 quad + u + 8 i, head h_j (h = 2t, 2t + 1, 8 + 2t, 9 + 2t).
  float s[4][4];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    s[i][0] = __uint_as_float(a0[2 * i]);
    s[i][1] = __uint_as_float(a0[2 * i + 1]);
    s[i][2] = __uint_as_float(a1[2 * i]);
    s[i][3] = __uint_as_float(a1[2 * i + 1]);
    s[i + 2][0] = __uint_as_float(b0[2 * i]);
    s[i + 2][1] = __uint_as_float(b0[2 * i + 1]);
    s[i + 2][2] = __uint_as_float(b1[2 * i]);
    s[i + 2][3] = __uint_as_float(b1[2 * i + 1]);
  }
  if (valid <
      kPage) { // the local page: keys past the row's position are masked (group-uniform branch)
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j)
        s[i][j] = 32 * quad + u + 8 * i < valid ? s[i][j] : -3.402823466e+38f;
  }
  const bool b4 = (lane & 16) != 0, b3 = (lane & 8) != 0;
  // Column reduction over the warp's 32 keys: the thread's four keys, then lanes ^16, ^8
  // (transposing: the thread keeps heads h_{2 b4}, h_{2 b4 + 1}, then h_{2 b4 + b3}) and ^4. Lane T
  // ends with head 8 b4 + 2 t + b3.
  auto reduce = [&](const float(&x)[4], auto op) {
    const float y0 = b4 ? x[2] : x[0], y1 = b4 ? x[3] : x[1], z0 = b4 ? x[0] : x[2],
                z1 = b4 ? x[1] : x[3];
    const float w0 = op(y0, __shfl_xor_sync(0xffffffffu, z0, 16)),
                w1 = op(y1, __shfl_xor_sync(0xffffffffu, z1, 16));
    const float keep = b3 ? w1 : w0, send = b3 ? w0 : w1;
    const float w = op(keep, __shfl_xor_sync(0xffffffffu, send, 8));
    return op(w, __shfl_xor_sync(0xffffffffu, w, 4));
  };
  const auto fmax_op = [](float a, float b) { return fmaxf(a, b); };
  float x[4];
#pragma unroll
  for (int j = 0; j < 4; ++j)
    x[j] = fmaxf(fmaxf(s[0][j], s[1][j]), fmaxf(s[2][j], s[3][j]));
  const float wmax = reduce(x, fmax_op);
  // Head 8 b4 + 2 t + b3 at its position 4 t + b3 + 2 b4 (head_pos).
  if ((lane & 4) == 0)
    pmax[quad * kHeads + 4 * t + int(b3) + 2 * int(b4)] = wmax;
  group_sync(group);
  // The four heads' maxima over the group's 128 keys (one 16-byte load per quadrant: positions 4 t
  // .. 4 t + 3 hold heads 2 t, 2 t + 1, 8 + 2 t, 9 + 2 t) and their biases.
  float bias[4];
  {
    float m[4];
#pragma unroll
    for (int qd = 0; qd < kGroupWarps; ++qd) {
      const float4 q4 = *reinterpret_cast<const float4 *>(pmax + qd * kHeads + 4 * t);
      m[0] = qd == 0 ? q4.x : fmaxf(m[0], q4.x);
      m[1] = qd == 0 ? q4.y : fmaxf(m[1], q4.y);
      m[2] = qd == 0 ? q4.z : fmaxf(m[2], q4.z);
      m[3] = qd == 0 ? q4.w : fmaxf(m[3], q4.w);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
      bias[j] = __fmaf_rn(m[j], -c, 8.807354922057604f);
  }
  float e[4][4];
#pragma unroll
  for (int i = 0; i < 4; i += 2)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 t = fma2_rn(make_float2(s[i][j], s[i + 1][j]), make_float2(c, c),
                               make_float2(bias[j], bias[j]));
      e[i][j] = ex2_approx(t.x);
      e[i + 1][j] = ex2_approx(t.y);
    }
  // P of key 32 quad + u + 8 i: heads 2t, 2t + 1, 8 + 2t, 9 + 2t at bytes 4t .. 4t + 3 (their
  // positions) of its 16-byte row, one 4-byte store per key.
  const uint32_t prow = smem_u32(pimg) + uint32_t(32 * quad + u) * 16u + uint32_t(4 * t);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    asm volatile("st.shared.u32 [%0], %1;" ::"r"(prow + uint32_t(128 * i)),
                 "r"(f32x4_to_e4m3x4(e[i][0], e[i][1], e[i][2], e[i][3]))
                 : "memory");
  }
  // P to the PV product (async proxy) before the sums, which only the merge reads; S^T read (the
  // next QK product follows this warp's next arrival).
  fence_proxy_async_shared();
  tc_fence_before();
  __syncwarp();
  if (lane == 0)
    mbar_arrive(pready_bar);
    // The thread's partial row sums (its four keys of each head); the caller finishes the reduction
    // once the next slot's keys went to the issue thread (only the merge reads the sums).
#pragma unroll
  for (int j = 0; j < 4; j += 2) {
    const float2 x01 =
        add2_rn(make_float2(e[0][j], e[0][j + 1]), make_float2(e[1][j], e[1][j + 1]));
    const float2 x23 =
        add2_rn(make_float2(e[2][j], e[2][j + 1]), make_float2(e[3][j], e[3][j + 1]));
    const float2 s2 = add2_rn(x01, x23);
    xs[j] = s2.x;
    xs[j + 1] = s2.y;
  }
}
// The row sums of softmax_group_row's partials over the warp's 32 keys (the same transposing
// reduction as its maxima: lane T ends with head 8 b4 + 2 t + b3), stored as the quadrant's partial
// sums.
__device__ __forceinline__ void softmax_row_sums(const float (&x)[4], float *psum, int quad,
                                                 int lane) {
  const int t = lane & 3;
  const bool b4 = (lane & 16) != 0, b3 = (lane & 8) != 0;
  const float y0 = b4 ? x[2] : x[0], y1 = b4 ? x[3] : x[1], z0 = b4 ? x[0] : x[2],
              z1 = b4 ? x[1] : x[3];
  const float w0 = __fadd_rn(y0, __shfl_xor_sync(0xffffffffu, z0, 16));
  const float w1 = __fadd_rn(y1, __shfl_xor_sync(0xffffffffu, z1, 16));
  const float keep = b3 ? w1 : w0, send = b3 ? w0 : w1;
  const float w = __fadd_rn(keep, __shfl_xor_sync(0xffffffffu, send, 8));
  const float wsum = __fadd_rn(w, __shfl_xor_sync(0xffffffffu, w, 4));
  if ((lane & 4) == 0)
    psum[quad * kHeads + 4 * t + int(b3) + 2 * int(b4)] = wsum; // head 8 b4 + 2 t + b3
}

// One worker group over its slots j = group, group + 4, .. < count (software-pipelined): while
// PV(j) runs, the keys of slot j + 4 are decoded; its values are decoded once PV(j) has read the V
// image. The products are issued by the CTA's issue thread (issue_row_mma): the group's four warps
// arrive on kready_bar once a slot's keys are in the operand (QK, committed to qk_bar) and on
// pready_bar once its P image is written (PV, committed to pv_bar).
template <bool kDiag>
__device__ __forceinline__ void run_row_items(const Params &p, const Deadline<kDiag> &dl,
                                              uint8_t *scratch, uint32_t tmem, const int *logical,
                                              int count, int kv, int r, const AttnBufs &bufs,
                                              uint32_t qk_bar, uint32_t pv_bar, uint32_t kready_bar,
                                              uint32_t pready_bar, int group, int quad, int lane) {
  int j = group;
  if (j >= count)
    return;
  const uint32_t scratch_u32 = smem_u32(scratch);
  const int gtid = 32 * quad + lane;
  const float c = p.softmax_log2_scale;
  const uint32_t gcols = tmem + kTmemRowGroup + kTmemGroupStride * uint32_t(group); // lane 0
  const uint32_t kop = gcols, s_col = gcols + 32u, quadrant = uint32_t(32 * quad) << 16;
  const uint32_t vimg = scratch_u32 + kGVImage + 16384u * uint32_t(group);
  uint8_t *pimg = scratch + kGPImage + 2048 * group;
  float *part = reinterpret_cast<float *>(
      scratch + kRowPart); // slot j: part + kRowPartSlot j (max, then sum)
  uint32_t qk_phase = 0u, pv_phase = 0u;
  // A slot's keys into the operand (its previous QK product and every read of S^T are complete),
  // then this warp's arrival for the QK product.
  auto keys = [&](uint32_t slot) {
    score::decode_page(slot + kKvKData, gtid, kop + quadrant);
    tc_fence_before();
    __syncwarp();
    if (lane == 0)
      mbar_arrive(kready_bar);
  };
  VRaw vraw;
  {
    mbar_wait<kDiag>(p, dl, 0x7a0u + uint32_t(j), bufs.full_bar(j), 0u);
    const uint32_t slot = bufs.buffer(j);
    tc_fence_after();
    keys(slot);
    // Its values into registers, then the slot back to the producer at once (the group's next page
    // streams while the values are decoded and QK(j) runs), as in the loop below.
    load_v_raw(slot, quad, lane, vraw);
    __syncwarp(); // the warp's reads of the slot are performed before its release (no wait for the
                  // other warps)
    if (lane == 0)
      mbar_arrive(bufs.freed_bar(j));
    decode_v_raw(vraw, vimg, quad,
                 lane); // ordered for PV by softmax(j)'s proxy fence before its pready arrival
    group_sync(group);
  }
#pragma unroll 1
  for (; j < count; j += kGroups) {
    const int jn = j + kGroups;
    const bool next = jn < count;
    mbar_wait<kDiag>(p, dl, 0x770u + uint32_t(group), qk_bar, qk_phase);
    qk_phase ^= 1u;
    tc_fence_after();
    float xs[4];
    softmax_group_row(pimg, part + kRowPartSlot * j, s_col, score::valid_tokens(kv, r, logical[j]),
                      c, group, quad, lane, pready_bar, xs);
    // The next slot's keys while PV(j) runs (QK(j) is complete: the operand is free).
    uint32_t nslot = 0u;
    if (next) {
      mbar_wait<kDiag>(p, dl, 0x7a0u + uint32_t(jn), bufs.full_bar(jn), 0u);
      nslot = bufs.buffer(jn);
      tc_fence_after();
      keys(nslot);
      // Its values into registers, then the slot back to the producer (the next page's copy
      // overlaps PV(j)).
      load_v_raw(nslot, quad, lane, vraw);
      __syncwarp();
      if (lane == 0)
        mbar_arrive(bufs.freed_bar(jn));
    }
    softmax_row_sums(xs, part + kRowPartSlot * j + kGroupWarps * kHeads, quad, lane);
    // The group's last PV product is waited by the caller (merge_wait_last_pv), after the merge
    // weights.
    if (!next)
      break;
    mbar_wait<kDiag>(p, dl, 0x778u + uint32_t(group), pv_bar, pv_phase);
    pv_phase ^= 1u;
    tc_fence_after();
    // (Split j's (m, l) are formed from its partials in merge_row.)
    // PV(j) is complete: the V image is free. (The proxy fence of softmax(jn), before its pready
    // arrival, orders these stores for PV(jn) together with the P image.)
    decode_v_raw(vraw, vimg, quad, lane);
    // No group barrier here: PV(jn) is issued only once all four warps arrived on pready after
    // their softmax(jn), so after their V(jn) decodes; each warp rewrites the P image only after
    // its own PV(j) wait; QK(jn) follows all four keys arrivals; and softmax(jn)'s group barrier
    // keeps the warps within one slot of each other (named barriers stay balanced).
  }
}

// An issue thread of a row CTA: the QK and PV products of two groups' slots (groups g0, g0 + 1; the
// CTA's two issue threads serve groups 0, 1 and 2, 3, as SCORE's), in round order QK(n) of g0,
// QK(n) of g0 + 1, PV(n) of g0, PV(n) of g0 + 1, then round n + 1. Group g's slot n (j = g + 4 n):
// QK once its four warps decoded the keys (kready[g] phase n), committed to qk[g]; PV once they
// wrote P(j) (pready[g] phase n), committed to pv[g]. Each event's wait is a blocking try_wait (the
// thread sleeps in the barrier instead of spinning on test_waits, which would take issue slots from
// the worker warps of its SM sub-partition); a try_wait that returns unready issues the next page
// prefetch. The order follows every group's own arrival order (kready(n), pready(n), kready(n + 1):
// its keys of slot n + 1 need QK(n) only), so a wait never depends on a product issued after it.
template <bool kDiag>
__device__ __forceinline__ void issue_row_mma(const Params &p, const Deadline<kDiag> &dl,
                                              uint32_t tmem, uint32_t scratch_u32, int count,
                                              uint32_t kready, uint32_t pready, uint32_t qk,
                                              uint32_t pv, const int *prefetch, int npre, int g0) {
  constexpr int kIssueGroups = 2;
  const uint64_t qd = sw128_desc(scratch_u32 + kQTile);
  int ipre = 0;
  int rounds = 0; // slots of group g0 (it holds at least as many as g0 + 1)
  if (g0 < count)
    rounds = (count - g0 + kGroups - 1) / kGroups;
#pragma unroll 1
  for (int n = 0; n < rounds; ++n) {
#pragma unroll 1
    for (int e = 0; e < 2 * kIssueGroups; ++e) {
      const bool is_pv = e >= kIssueGroups;
      const int g = g0 + (e % kIssueGroups), j = g + kGroups * n;
      if (j >= count)
        continue;
      const uint32_t bar = (is_pv ? pready : kready) + 8u * uint32_t(g);
      while (!mbar_try(bar, uint32_t(n) & 1u)) {
        // Not ready within the try_wait's window: the next page of the selection beyond the first
        // ring round into L2 (ahead of the producer's copies), in slot order.
        if (ipre < npre) {
          if (prefetch[ipre] >= 0)
            score::prefetch_kv_page(p, prefetch[ipre]);
          ++ipre;
        }
        dl.check(p, 0x790u + uint32_t(g0), uint64_t(n), uint64_t(count));
      }
      tc_fence_after();
      const uint32_t gcols = tmem + kTmemRowGroup + kTmemGroupStride * uint32_t(g);
      if (!is_pv) {
#pragma unroll
        for (int k = 0; k < kHeadDim / 32; ++k)
          mma_f8_ts<kHeads>(gcols + 32u, gcols + uint32_t(8 * k), qd + uint64_t(2 * k), k != 0);
        tc_commit(qk + 8u * uint32_t(g));
      } else {
        const uint32_t vimg = scratch_u32 + kGVImage + 16384u * uint32_t(g);
        const uint32_t pimg = scratch_u32 + kGPImage + 2048u * uint32_t(g);
        const uint32_t o_col = tmem + kTmemRowO + uint32_t(kHeads * j);
#pragma unroll
        for (int k = 0; k < kPage / 32; ++k)
          mma_f8_ss_t<kHeads, true, true>(o_col,
                                          sw128_mn_desc(vimg) + uint64_t(k * (32 * 128 / 16)),
                                          mn16_desc(pimg) + uint64_t(k * (32 * 16 / 16)), k != 0);
        tc_commit(pv + 8u * uint32_t(g));
      }
    }
  }
}

// 32 lanes x 4 columns of 32 bits (this warp's lane quadrant), no wait.
__device__ __forceinline__ void tmem_ld4_nowait(uint32_t addr, uint32_t (&v)[4]) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x4.b32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3])
               : "r"(addr)
               : "memory");
}

// ---- COMBINE (local): the row's 16 splits merged in split order (the arithmetic of the
// split-record COMBINE: M = max of the valid splits' m (l > 0), w = exp2(c (m - M)), L = sum l w, O
// = sum BF16(O_s scale_v) w, then O / L as MXFP8). All 512 worker threads; every PV product is
// complete and visible (caller: tc_fence_before, worker barrier, tc_fence_after). Warp w: head
// positions 4 (w / 4) .. + 3 (head_pos order: the split columns, the partials, the weights and 1 /
// L are all stored by position; heads only at the outputs), dims 32 (w % 4) + lane. The warp's
// split columns are read from tensor memory 8 splits per round trip (unconditional loads: columns
// past count are allocated tensor memory whose values are never used) and rounded to the BF16
// partials; the FP32 sums follow the worker barrier that releases the split columns. The merge's
// weights and 1 / L of every (head, split) from the splits' softmax partials (thread t < 256 =
// (head position t / 16, slot t % 16); a half-warp holds one head's 16 slots), formed before the
// last PV products are complete (they only read the partials). Every worker thread calls, after a
// worker barrier (every slot's partials are written).
__device__ __forceinline__ void merge_weights(const Params &p, uint8_t *scratch, int count,
                                              int tid) {
  const float c = p.softmax_log2_scale;
  const float *part = reinterpret_cast<const float *>(scratch + kRowPart);
  float *wts = reinterpret_cast<float *>(scratch + kRowW);
  float *lsp = reinterpret_cast<float *>(scratch + kRowStatL);
  float *inv_l = reinterpret_cast<float *>(scratch + kRowInvL);
  if (tid < kHeads * kTopK) {
    const int h = tid / kTopK, s = tid % kTopK;
    float m_mine = -3.402823466e+38f, l_mine = 0.f;
    if (s < count) {
      const float *pm = part + kRowPartSlot * s + h, *ps = pm + kGroupWarps * kHeads;
      m_mine = fmaxf(fmaxf(pm[0], pm[kHeads]), fmaxf(pm[2 * kHeads], pm[3 * kHeads]));
      l_mine = __fadd_rn(__fadd_rn(__fadd_rn(ps[0], ps[kHeads]), ps[2 * kHeads]), ps[3 * kHeads]);
    }
    float M = l_mine > 0.f ? m_mine : -3.402823466e+38f;
#pragma unroll
    for (int off = kTopK / 2; off > 0; off >>= 1)
      M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, off));
    const float w_mine = l_mine > 0.f ? ex2_approx(__fmul_rn(c, __fsub_rn(m_mine, M))) : 0.f;
    wts[s * kHeads + h] = w_mine;
    lsp[s * kHeads + h] = l_mine;
    __syncwarp();
    if (s == 0) {
      float ls[kTopK], ws[kTopK];
#pragma unroll
      for (int k = 0; k < kTopK; ++k) {
        ls[k] = lsp[k * kHeads + h];
        ws[k] = wts[k * kHeads + h];
      }
      float L = 0.f;
#pragma unroll
      for (int k = 0; k < kTopK; ++k) {
        if (!(ls[k] > 0.f))
          continue;
        L = __fmaf_rn(ls[k], ws[k], L);
      }
      inv_l[h] = L > 0.f ? __frcp_rn(L) : 0.f;
    }
  }
}
// The group's last PV product (run_row_items leaves its wait to the caller): the group's n-th
// product completes phase n - 1 of its PV barrier.
template <bool kDiag>
__device__ __forceinline__ void merge_wait_last_pv(const Params &p, const Deadline<kDiag> &dl,
                                                   uint32_t pv_bar, int count, int group) {
  if (group < count) {
    const int n = (count - group + kGroups - 1) / kGroups; // the group's slots
    mbar_wait<kDiag>(p, dl, 0x778u + uint32_t(group), pv_bar, uint32_t(n - 1) & 1u);
  }
}
// The merge's epilogue from the accumulated FP32 sums of heads h0 .. h0 + 3 (positions) at dim: 1 /
// L, the MXFP8 scale of each head's K32 group (this warp's 32 dims) and the o_out / o_sf_out /
// pair-atom stores (merge_row's arithmetic).
__device__ __forceinline__ void merge_store(const Params &p, uint8_t *scratch, int row, int h0,
                                            int quad, int dim, int lane, float2 acc01,
                                            float2 acc23) {
  const float *inv_l = reinterpret_cast<const float *>(scratch + kRowInvL);
  const float4 il = *reinterpret_cast<const float4 *>(inv_l + h0);
  const float2 o01 = mul2_rn(acc01, make_float2(il.x, il.y)),
               o23 = mul2_rn(acc23, make_float2(il.z, il.w));
  const float o[4] = {o01.x, o01.y, o23.x, o23.y};
  const bool b4 = (lane & 16) != 0, b3 = (lane & 8) != 0;
  const float a0 = fabsf(o[0]), a1 = fabsf(o[1]), a2 = fabsf(o[2]), a3 = fabsf(o[3]);
  const float x0 = fmaxf(b4 ? a2 : a0, __shfl_xor_sync(0xffffffffu, b4 ? a0 : a2, 16));
  const float x1 = fmaxf(b4 ? a3 : a1, __shfl_xor_sync(0xffffffffu, b4 ? a1 : a3, 16));
  float amax = fmaxf(b3 ? x1 : x0, __shfl_xor_sync(0xffffffffu, b3 ? x0 : x1, 8));
#pragma unroll
  for (int off = 4; off > 0; off >>= 1)
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  uint32_t code;
  float inv;
  attn_out_scale(amax, code, inv);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float inv_i = __shfl_sync(0xffffffffu, inv, 8 * i);
    p.o_out[(size_t(row) * kHeads + pos_head(h0 + i)) * kHeadDim + dim] =
        uint8_t(f32x2_to_e4m3x2(__fmul_rn(o[i], inv_i), 0.f) & 0xffu);
  }
  if ((lane & 7) == 0) {
    p.o_sf_out[pos_head(h0 + (lane >> 3)) * kSfAtomBytes + sf_atom_offset(row, quad)] =
        uint8_t(code);
    p.arena[arena::kOPairSf +
            (size_t(row / (2 * kRows)) * kHeads + pos_head(h0 + (lane >> 3))) * kSfAtomBytes +
            uint32_t(row % (2 * kRows)) * 16u + uint32_t(quad)] = uint8_t(code);
  }
}

// A row with all kTopK slots (every group's last slot is 12 + g): the merge with the split columns
// of slots 0..7 (no group's last slot, so complete once the caller's barrier passed every group's
// earlier PV waits) read, rounded to the BF16 partials and accumulated before the groups' last PV
// products are waited, so only splits 8..15 remain behind the last products. The same values,
// rounding and split-order FP32 chain as merge_row (merge_weights forms the weights in between).
// Every worker thread calls, right after the barrier that follows run_row_items (whose tcgen05
// before-fence the caller issued); it waits the group's last PV product itself
// (merge_wait_last_pv).
template <bool kDiag>
__device__ __forceinline__ void merge_row_early(const Params &p, const Deadline<kDiag> &dl,
                                                uint8_t *scratch, uint32_t tmem, int row, int tid,
                                                int warp, int lane, uint32_t pv_bar, int group,
                                                uint32_t merge_done) {
  constexpr int count = kTopK;
  const float vs = p.v_out_scale;
  const float *wts = reinterpret_cast<const float *>(scratch + kRowW);
  const int h0 = 4 * (warp / kGroupWarps), quad = warp % kGroupWarps, dim = 32 * quad + lane;
  const uint32_t ocol = tmem + kTmemRowO + uint32_t(h0) + (uint32_t(32 * quad) << 16);
  uint32_t v[8][4];
  uint32_t pk[8][2];
  auto load8 = [&](int s0) {
#pragma unroll
    for (int k = 0; k < 8; ++k)
      tmem_ld4_nowait(ocol + uint32_t(kHeads * (s0 + k)), v[k]);
  };
  auto pack8 = [&]() {
    tmem_wait_ld();
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float2 a = mul2_rn(make_float2(__uint_as_float(v[k][0]), __uint_as_float(v[k][1])),
                               make_float2(vs, vs));
      const float2 b = mul2_rn(make_float2(__uint_as_float(v[k][2]), __uint_as_float(v[k][3])),
                               make_float2(vs, vs));
      pk[k][0] = f32x2_to_bf16x2_rn(a.x, a.y);
      pk[k][1] = f32x2_to_bf16x2_rn(b.x, b.y);
    }
  };
  float2 acc01 = make_float2(0.f, 0.f),
         acc23 = make_float2(0.f, 0.f); // heads h0, h0 + 1 | h0 + 2, h0 + 3
  auto fma8 = [&](int s0) {
#pragma unroll
    for (int q = 0; q < 8; q += 4) {
      float4 w4[4];
#pragma unroll
      for (int k = 0; k < 4; ++k)
        w4[k] = *reinterpret_cast<const float4 *>(wts + (s0 + q + k) * kHeads + h0);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        acc01 = fma2_rn(make_float2(bf16_lo(pk[q + k][0]), bf16_hi(pk[q + k][0])),
                        make_float2(w4[k].x, w4[k].y), acc01);
        acc23 = fma2_rn(make_float2(bf16_lo(pk[q + k][1]), bf16_hi(pk[q + k][1])),
                        make_float2(w4[k].z, w4[k].w), acc23);
      }
    }
  };
  tc_fence_after(); // every group's PV waits before the caller's barrier precede these reads
  load8(0);         // splits 0..7, in flight while the weights are formed
  merge_weights(p, scratch, count, tid);
  pack8();
  merge_wait_last_pv<kDiag>(p, dl, pv_bar, count, group);
  tc_fence_before();
  worker_sync(); // every PV product is complete (each group waited its own) and the weights are
                 // written
  tc_fence_after();
  load8(8); // splits 8..15, in flight while splits 0..7 accumulate
  fma8(0);
  pack8();
  // Every split column this warp reads is read (pack8 waited its loads): the warp releases them to
  // OPROJ's issue thread (one of merge_done's kWorkerWarps arrivals; 0: no OPROJ item, nothing to
  // release), whose scale copies and products overwrite them, before the last FP32 sums.
  if (merge_done != 0u) {
    tc_fence_before();
    __syncwarp();
    if (lane == 0)
      mbar_arrive(merge_done);
  }
  fma8(8);
  merge_store(p, scratch, row, h0, quad, dim, lane, acc01, acc23);
}

__device__ __forceinline__ void merge_row(const Params &p, uint8_t *scratch, uint32_t tmem, int row,
                                          int count, int tid, int warp, int lane,
                                          uint32_t merge_done) {
  const float vs = p.v_out_scale;
  float *wts = reinterpret_cast<float *>(scratch + kRowW);
  float *inv_l = reinterpret_cast<float *>(scratch + kRowInvL);
  const int h0 = 4 * (warp / kGroupWarps), quad = warp % kGroupWarps, dim = 32 * quad + lane;
  const uint32_t ocol = tmem + kTmemRowO + uint32_t(h0) + (uint32_t(32 * quad) << 16);
  // pk[s]: BF16(O_s s_v) of heads h0, h0 + 1 (word 0) and h0 + 2, h0 + 3 (word 1), one packed RN
  // conversion per pair.
  uint32_t pk[kTopK][2];
  uint32_t v[8][4];
  auto load8 = [&](int s0) {
#pragma unroll
    for (int k = 0; k < 8; ++k)
      tmem_ld4_nowait(ocol + uint32_t(kHeads * (s0 + k)), v[k]);
  };
  auto pack8 = [&](int s0) {
    tmem_wait_ld();
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float2 a = mul2_rn(make_float2(__uint_as_float(v[k][0]), __uint_as_float(v[k][1])),
                               make_float2(vs, vs));
      const float2 b = mul2_rn(make_float2(__uint_as_float(v[k][2]), __uint_as_float(v[k][3])),
                               make_float2(vs, vs));
      pk[s0 + k][0] = f32x2_to_bf16x2_rn(a.x, a.y);
      pk[s0 + k][1] = f32x2_to_bf16x2_rn(b.x, b.y);
    }
  };
  load8(0); // (the weights and 1 / L were formed by the caller's merge_weights)
  pack8(0);
  if (count > 8) {
    load8(8);
    pack8(8);
  }
  // Every split column is read (each thread waited its loads): the barrier also releases them to
  // OPROJ's issue thread (merge_done, 0: no OPROJ item), whose scale copies and products overwrite
  // them, before the merge's FP32 sums.
  tc_fence_before();
  worker_sync();
  if (tid == 0 && merge_done != 0u)
    mbar_arrive_count(merge_done, kWorkerWarps);
  float2 acc01 = make_float2(0.f, 0.f),
         acc23 = make_float2(0.f, 0.f); // heads h0, h0 + 1 | h0 + 2, h0 + 3
  // Every valid split has l > 0 (its maximum key has P = 448) and the splits past count are not
  // read, so the weight alone selects (w = 0 for l <= 0 adds +-0 to an accumulator that is never
  // -0): no per-element predicate. The weights four splits at a time ahead of their FMAs (16-byte
  // broadcast loads; every slot's weight is written, 0 past count), so the split-order chain runs
  // at FMA latency instead of a shared-load round trip per split.
#pragma unroll
  for (int s0 = 0; s0 < kTopK; s0 += 4) {
    if (s0 >= count)
      break;
    float4 w4[4];
#pragma unroll
    for (int k = 0; k < 4; ++k)
      w4[k] = *reinterpret_cast<const float4 *>(wts + (s0 + k) * kHeads + h0);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int s = s0 + k;
      if (s >= count)
        break;
      acc01 = fma2_rn(make_float2(bf16_lo(pk[s][0]), bf16_hi(pk[s][0])),
                      make_float2(w4[k].x, w4[k].y), acc01);
      acc23 = fma2_rn(make_float2(bf16_lo(pk[s][1]), bf16_hi(pk[s][1])),
                      make_float2(w4[k].z, w4[k].w), acc23);
    }
  }
  const float4 il = *reinterpret_cast<const float4 *>(inv_l + h0);
  const float2 o01 = mul2_rn(acc01, make_float2(il.x, il.y)),
               o23 = mul2_rn(acc23, make_float2(il.z, il.w));
  const float o[4] = {o01.x, o01.y, o23.x, o23.y};
  // The MXFP8 scale of each head's K32 group (this warp's 32 dims): the four maxima in one
  // transposing butterfly (lanes ^16, ^8 exchange heads, then ^4, ^2, ^1); lanes 8 i .. 8 i + 7 end
  // with head h0 + i.
  const bool b4 = (lane & 16) != 0, b3 = (lane & 8) != 0;
  const float a0 = fabsf(o[0]), a1 = fabsf(o[1]), a2 = fabsf(o[2]), a3 = fabsf(o[3]);
  const float x0 = fmaxf(b4 ? a2 : a0, __shfl_xor_sync(0xffffffffu, b4 ? a0 : a2, 16));
  const float x1 = fmaxf(b4 ? a3 : a1, __shfl_xor_sync(0xffffffffu, b4 ? a1 : a3, 16));
  float amax = fmaxf(b3 ? x1 : x0, __shfl_xor_sync(0xffffffffu, b3 ? x0 : x1, 8));
#pragma unroll
  for (int off = 4; off > 0; off >>= 1)
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  uint32_t code;
  float inv;
  attn_out_scale(amax, code, inv);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float inv_i = __shfl_sync(0xffffffffu, inv, 8 * i);
    p.o_out[(size_t(row) * kHeads + pos_head(h0 + i)) * kHeadDim + dim] =
        uint8_t(f32x2_to_e4m3x2(__fmul_rn(o[i], inv_i), 0.f) & 0xffu);
  }
  if ((lane & 7) == 0) {
    p.o_sf_out[pos_head(h0 + (lane >> 3)) * kSfAtomBytes + sf_atom_offset(row, quad)] =
        uint8_t(code);
    // The same code in the request pair's B-scale atom (OPROJ per pair: token 16 q + i at row i).
    p.arena[arena::kOPairSf +
            (size_t(row / (2 * kRows)) * kHeads + pos_head(h0 + (lane >> 3))) * kSfAtomBytes +
            uint32_t(row % (2 * kRows)) * 16u + uint32_t(quad)] = uint8_t(code);
  }
}

} // namespace mega_attention_b13_16::MEGA_ATTENTION_NS::attn
