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

namespace attention_b17_24::ATTENTION_NS::attn {

static_assert(proj::kQStash >= score::kTopkTable + kMaxPages * 4 && proj::kQStash >= kKiSideEnd,
              "the row's Q stash survives SCORE's side KI buffers and TOPK's page table");

// Scratch (after TOPK: the whole region is free): the row's Q tile [16 heads][128 B] (128B swizzle), the splits'
// (m, l) and merge weights, then per worker group a V image [128 keys][128 B] (128B swizzle, MN-major for the PV
// product), a P image [16 heads][128 keys] (K-major, 128B swizzle) and the per-quadrant column maxima / sums.
constexpr uint32_t kQTile = 0;
constexpr uint32_t kRowStatM = 2048;                    // f32 [16 slots][16 heads]
constexpr uint32_t kRowStatL = kRowStatM + kTopK * kHeads * 4;  // f32 [16 slots][16 heads]
constexpr uint32_t kRowW = kRowStatL + kTopK * kHeads * 4;      // f32 [16 slots][16 heads]: merge weights
constexpr uint32_t kRowInvL = kRowW + kTopK * kHeads * 4;       // f32 [16 heads]: 1 / L
// The softmax partials of every slot (kept until the merge): f32 [16 slots][max | sum][4 quadrants][16 heads], 130
// floats apart (2 mod 32 banks: the merge's loads of one head's 16 slots fall on distinct banks).
constexpr uint32_t kRowPart = 5248;
constexpr uint32_t kRowPartSlot = 2 * kGroupWarps * kHeads + 2;  // floats per slot
constexpr uint32_t kGVImage = 16384;                     // [4 groups][128 keys][128 B] (SW128)
constexpr uint32_t kGPImage = kGVImage + 4 * 16384;      // [4 groups][128 keys][16 heads] (MN-major, no swizzle)
constexpr uint32_t kGPart = kGPImage + 4 * 2048;         // f32 [4 groups][max | sum][4 quadrants][16 heads]
constexpr uint32_t kGScratchEnd = kGPart + 4 * 512;
constexpr uint32_t kAttnScratchEnd = kGScratchEnd;
static_assert(kRowInvL + kHeads * 4 <= kRowPart && kRowPart + kTopK * kRowPartSlot * 4 <= kGVImage,
              "the row's Q tile, merge state and softmax partials fit before the V images");
static_assert(kGScratchEnd <= kAttnScratchBytes, "the row ATTN images fit the scratch");
// Tensor memory: the 16 splits' O^T accumulators (16 columns each, slot j at kTmemRowO + 16 j), then per worker
// group a key operand (32 columns) and S^T (16 columns), 64 columns apart.
constexpr uint32_t kTmemRowO = 0;
constexpr uint32_t kTmemRowGroup = kTmemRowO + kTopK * kHeads;  // 256
constexpr uint32_t kTmemGroupStride = 64;
static_assert(kTmemRowGroup + kGroups * kTmemGroupStride <= kTmemCols, "the row ATTN columns fit");

// ---- producer: the row's selected K / V pages (page-ring items item0 .. item0 + count - 1, slot order). direct >= 0: the
// row sees at most kTopK pages, so its selection is pages 0 .. count - 1 of request `direct` (read from the page
// table here; TOPK writes the same selection) ----
// (Non-mega: pages that may hold this call's rows are copied after the stage wait, the FIN stage's K / V rows: the
// persistent kernel's KvReady acquire; a direct row's earlier pages stream before it.)
template <bool kDiag>
__device__ __forceinline__ void produce_row_pages(const Params &p, const Deadline<kDiag> &dl, const PageRing &ring, int kv,
                                                  const int *logical, const int *physical, int count, uint32_t item0,
                                                  int direct = -1) {
  // A page may serve several rows of its request (each row CTA reads it once): normal L2 priority.
  uint64_t policy;
  asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(policy));
  bool kv_ready = false;
  for (int i = 0; i < count; ++i) {
    const uint32_t item = item0 + uint32_t(i);
    const uint32_t slot = ring_reserve<kDiag>(p, dl, ring, item);
    const int phys = direct >= 0 ? __ldg(p.kv_indices + p.kv_table_stride * direct + i) : physical[i];
    const int page = direct >= 0 ? i : logical[i];
    if (!kv_ready && page >= new_row_page(kv)) {
      griddep_wait();  // (the ATTN stage triggers its dependents late, see attn_stage)  // generic stores of the FIN stage, read by the async proxy
      fence_proxy_async_global();
      kv_ready = true;
    }
    ring_expect(ring, item, kKvBytes);
    tma_load_3d(slot + kKvKData, &p.tm_k, 0, 0, phys, ring.full_bar(item), policy);
    bulk_g2s(slot + kKvKScale, p.k_scale + int64_t(phys) * p.k_scale_stride, kPageScaleBytes, ring.full_bar(item),
             policy);
    bulk_g2s(slot + kKvVData, p.v_data + int64_t(phys) * p.v_data_stride, kPageDataBytes, ring.full_bar(item), policy);
    bulk_g2s(slot + kKvVScale, p.v_scale + int64_t(phys) * p.v_scale_stride, kPageScaleBytes, ring.full_bar(item),
             policy);
  }
}

// The valid own slots of an owner's overflow row (a prefix of its first kOwnSlots selected pages).
__device__ __forceinline__ int own_slot_count(const volatile int *logical) {
  int n = 0;
#pragma unroll
  for (int s = 0; s < (kOwnSlots > 0 ? kOwnSlots : 1); ++s) n += (kOwnSlots > 0 && logical[s] >= 0) ? 1 : 0;
  return n;
}

// The primary row's Q tile [16 heads][128 B] (SW128: chunk c of head h at h * 128 + ((c ^ (h & 7)) << 4), the layout of the
// persistent kernel's Q stash) from the arena copy kQ8 (the FIN stage's, complete at this stage's wait), then a proxy
// fence and the worker barrier.
// The row's Q tile by asynchronous copies issued right after the stage wait (they overlap the merged TOPK's selection);
// load_row_q_join completes it: this thread's copies, the proxy fence and the worker barrier (which also publishes the
// selection to every worker), as load_row_q.
__device__ __forceinline__ void load_row_q_issue(const Params &p, uint8_t *scratch, int row, int tid) {
  constexpr int kChunks = kHeads * kHeadDim / 16;  // 128 chunks of 16 bytes
  if (tid < kChunks) {
    const int h = tid / (kHeadDim / 16), q = tid % (kHeadDim / 16);
    cp_async_16(smem_u32(scratch + kQTile + h * 128 + ((q ^ (h & 7)) << 4)),
                p.arena + arena::kQ8 + (size_t(row) * kHeads + h) * kHeadDim + 16 * q);
  }
  cp_async_commit();
}
__device__ __forceinline__ void load_row_q_join() {
  cp_async_wait_all();
  fence_proxy_async_shared();
  worker_sync();
}

__device__ __forceinline__ void load_row_q(const Params &p, uint8_t *scratch, int row, int tid) {
  constexpr int kChunks = kHeads * kHeadDim / 16;  // 128 chunks of 16 bytes
  if (tid < kChunks) {
    const int h = tid / (kHeadDim / 16), q = tid % (kHeadDim / 16);
    const uint4 v = ld_cg_128(p.arena + arena::kQ8 + (size_t(row) * kHeads + h) * kHeadDim + 16 * q);
    *reinterpret_cast<uint4 *>(scratch + kQTile + h * 128 + ((q ^ (h & 7)) << 4)) = v;
  }
  fence_proxy_async_shared();
  worker_sync();
}

// A quarter (dims 32 qq .. 32 qq + 31) of one key row of a K/V page decoded (QMUL4) into a [key][128 B]
// 128B-swizzled image. K: TMA-loaded 128B-swizzled 64-byte rows; V: dense rows.
template <bool kIsK>
__device__ __forceinline__ void decode_kv_quarter(uint32_t slot, uint32_t image, int key, int qq) {
  const uint4 packed = kIsK ? lds_128(slot + kKvKData + score::swizzled_page_offset(key, qq))
                            : lds_128(slot + kKvVData + key * 64 + qq * 16);
  const uint32_t sw = lds_u32(slot + (kIsK ? kKvKScale : kKvVScale) + key * 8 + (qq >> 1) * 4);
  const uint32_t s0 = __byte_perm(sw, 0, (2 * (qq & 1)) * 0x1111), s1 = __byte_perm(sw, 0, (2 * (qq & 1) + 1) * 0x1111);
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

// The 128 values of a K/V page decoded (QMUL4) into the group's [key][128 B] 128B-swizzled V image (the same bytes
// as decode_kv_quarter<false> over every (key, quarter)). Warp quad covers keys 32 quad .. 32 quad + 31; in step i
// lane l takes key 32 quad + 8 i + l / 4, dims 32 (l % 4) .. + 31: consecutive lanes read consecutive 16 bytes of
// the dense 64-byte V rows (one key per lane would put four lanes of each quarter-warp on the same banks). All four
// steps' loads are issued before the first image store (a store may alias a later load, so interleaved steps would
// serialize every load behind the previous step's stores).
// The page's V codes and scales of this thread (four steps), read from the ring slot; the image is written from them
// (store_v_image) once the group's previous PV product has read the V image, so the slot can be released first.
struct VRaw {
  uint4 packed[4];
  uint32_t sw[4];  // scales of dims 32 qq .. + 15, + 16 .. + 31
};
__device__ __forceinline__ void load_v_raw(uint32_t slot, int quad, int lane, VRaw &v) {
  const int qq = lane & 3;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int key = 32 * quad + 8 * i + (lane >> 2);
    v.packed[i] = lds_128(slot + kKvVData + key * 64 + qq * 16);
    v.sw[i] = lds_u16(slot + kKvVScale + key * 8 + qq * 2);
  }
}
__device__ __forceinline__ void store_v_image(const VRaw &v, uint32_t image, int quad, int lane) {
  const int qq = lane & 3;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int key = 32 * quad + 8 * i + (lane >> 2);
    const uint4 packed = v.packed[i];
    const uint32_t sw = v.sw[i];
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
    sts_128(image + uint32_t(key * 128) + (uint32_t((2 * qq) ^ (key & 7)) << 4), o0);
    sts_128(image + uint32_t(key * 128) + (uint32_t((2 * qq + 1) ^ (key & 7)) << 4), o1);
  }
}
__device__ __forceinline__ void decode_v_page(uint32_t slot, uint32_t image, int quad, int lane) {
  VRaw v;
  load_v_raw(slot, quad, lane, v);
  store_v_image(v, image, quad, lane);
}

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

// The FP32 sum half of softmax_group_row (only the merge reads l): the thread's four partial column sums x (its keys
// added pairwise) reduced over the warp's 32 keys by the same transposing butterfly, then lane T's head stored to psum.
// Called after the next slot's keys are decoded, so that slot's QK product is issued ahead of these shuffles.
__device__ __forceinline__ void softmax_sum(const float (&x)[4], float *psum, int quad, int lane) {
  const int t = lane & 3;
  const bool b4 = (lane & 16) != 0, b3 = (lane & 8) != 0;
  const float y0 = b4 ? x[2] : x[0], y1 = b4 ? x[3] : x[1], z0 = b4 ? x[0] : x[2], z1 = b4 ? x[1] : x[3];
  const float w0 = __fadd_rn(y0, __shfl_xor_sync(0xffffffffu, z0, 16));
  const float w1 = __fadd_rn(y1, __shfl_xor_sync(0xffffffffu, z1, 16));
  const float keep = b3 ? w1 : w0, send = b3 ? w0 : w1;
  const float w = __fadd_rn(keep, __shfl_xor_sync(0xffffffffu, send, 8));
  const float wsum = __fadd_rn(w, __shfl_xor_sync(0xffffffffu, w, 4));
  const int hmine = 8 * int(b4) + 2 * t + int(b3);
  if ((lane & 4) == 0) psum[quad * kHeads + hmine] = wsum;
}

// Softmax of row r's 16 columns (S^T at s_col, this warp's quadrant) over the page's keys: P^T into the group's
// MN-major P image ([key][16 heads] bytes) and the FP32 partial maxima / sums per quadrant. S^T is read as four
// 16-lane x 8-column fragments: thread T = 4 u + t holds keys 32 quad + u + 8 i (i = 0..3) of heads 2 t, 2 t + 1,
// 8 + 2 t, 9 + 2 t, so each column reduces over the thread's four keys first and over the eight threads of equal t
// with three butterfly levels (four shuffles per reduction instead of sixteen; the biases come from shared memory).
__device__ __forceinline__ void softmax_group_row(uint8_t *pimg, float *pmax, float *psum, uint32_t s_col, int valid,
                                                  float c, int group, int quad, int lane, uint32_t pready_bar,
                                                  float (&xs)[4]) {
  const int t = lane & 3, u = lane >> 2;
  const uint32_t q0 = uint32_t(32 * quad) << 16, q16 = uint32_t(32 * quad + 16) << 16;
  uint32_t a0[4], a1[4], b0[4], b1[4];
  tmem_ld16x256b_nowait(s_col + q0, a0);        // keys u, u + 8; heads 2t, 2t + 1
  tmem_ld16x256b_nowait(s_col + q0 + 8u, a1);   // keys u, u + 8; heads 8 + 2t, 9 + 2t
  tmem_ld16x256b_nowait(s_col + q16, b0);       // keys 16 + u, 24 + u; heads 2t, 2t + 1
  tmem_ld16x256b_nowait(s_col + q16 + 8u, b1);  // keys 16 + u, 24 + u; heads 8 + 2t, 9 + 2t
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
  if (valid < kPage) {  // the local page: keys past the row's position are masked (group-uniform branch)
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j) s[i][j] = 32 * quad + u + 8 * i < valid ? s[i][j] : -3.402823466e+38f;
  }
  const bool b4 = (lane & 16) != 0, b3 = (lane & 8) != 0;
  // Column reduction over the warp's 32 keys: the thread's four keys, then lanes ^16, ^8 (transposing: the thread
  // keeps heads h_{2 b4}, h_{2 b4 + 1}, then h_{2 b4 + b3}) and ^4. Lane T ends with head 8 b4 + 2 t + b3.
  auto reduce = [&](const float (&x)[4], auto op) {
    const float y0 = b4 ? x[2] : x[0], y1 = b4 ? x[3] : x[1], z0 = b4 ? x[0] : x[2], z1 = b4 ? x[1] : x[3];
    const float w0 = op(y0, __shfl_xor_sync(0xffffffffu, z0, 16)), w1 = op(y1, __shfl_xor_sync(0xffffffffu, z1, 16));
    const float keep = b3 ? w1 : w0, send = b3 ? w0 : w1;
    const float w = op(keep, __shfl_xor_sync(0xffffffffu, send, 8));
    return op(w, __shfl_xor_sync(0xffffffffu, w, 4));
  };
  const auto fmax_op = [](float a, float b) { return fmaxf(a, b); };
  const int hmine = 8 * int(b4) + 2 * t + int(b3);
  float x[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) x[j] = fmaxf(fmaxf(s[0][j], s[1][j]), fmaxf(s[2][j], s[3][j]));
  const float wmax = reduce(x, fmax_op);
  if ((lane & 4) == 0) pmax[quad * kHeads + hmine] = wmax;
  group_sync(group);
  // The four heads' maxima over the group's 128 keys (two 8-byte loads per quadrant) and their biases.
  float bias[4];
  {
    float m[4];
#pragma unroll
    for (int qd = 0; qd < kGroupWarps; ++qd) {
      const float2 lo = *reinterpret_cast<const float2 *>(pmax + qd * kHeads + 2 * t);
      const float2 hi = *reinterpret_cast<const float2 *>(pmax + qd * kHeads + 8 + 2 * t);
      m[0] = qd == 0 ? lo.x : fmaxf(m[0], lo.x);
      m[1] = qd == 0 ? lo.y : fmaxf(m[1], lo.y);
      m[2] = qd == 0 ? hi.x : fmaxf(m[2], hi.x);
      m[3] = qd == 0 ? hi.y : fmaxf(m[3], hi.y);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) bias[j] = __fmaf_rn(m[j], -c, 8.807354922057604f);
  }
  float e[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float t[4];
    fma2_rn(t[0], t[1], s[i][0], s[i][1], c, c, bias[0], bias[1]);
    fma2_rn(t[2], t[3], s[i][2], s[i][3], c, c, bias[2], bias[3]);
#pragma unroll
    for (int j = 0; j < 4; ++j) e[i][j] = ex2_approx(t[j]);
  }
  // P of key 32 quad + u + 8 i: heads 2t, 2t + 1 at byte 2t, heads 8 + 2t, 9 + 2t at byte 8 + 2t of its 16-byte row.
  const uint32_t prow = smem_u32(pimg) + uint32_t(32 * quad + u) * 16u + uint32_t(2 * t);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    asm volatile("st.shared.u16 [%0], %1;" ::"r"(prow + uint32_t(128 * i)), "h"(f32x2_to_e4m3x2(e[i][0], e[i][1]))
                 : "memory");
    asm volatile("st.shared.u16 [%0], %1;" ::"r"(prow + uint32_t(128 * i) + 8u), "h"(f32x2_to_e4m3x2(e[i][2], e[i][3]))
                 : "memory");
  }
  // P to the PV product (async proxy) before the sums, which only the merge reads; S^T read (the next QK product
  // follows this warp's next arrival).
  fence_proxy_async_shared();
  tc_fence_before();
  __syncwarp();
  if (lane == 0) mbar_arrive(pready_bar);
  {
    float a[4], b[4];
    add2_rn(a[0], a[1], e[0][0], e[0][1], e[1][0], e[1][1]);
    add2_rn(a[2], a[3], e[0][2], e[0][3], e[1][2], e[1][3]);
    add2_rn(b[0], b[1], e[2][0], e[2][1], e[3][0], e[3][1]);
    add2_rn(b[2], b[3], e[2][2], e[2][3], e[3][2], e[3][3]);
    add2_rn(xs[0], xs[1], a[0], a[1], b[0], b[1]);
    add2_rn(xs[2], xs[3], a[2], a[3], b[2], b[3]);
  }
  (void)psum;  // the sums: softmax_sum, once the next slot's keys are decoded
}

// One worker group over its slots j = group, group + 4, .. < count (software-pipelined): while PV(j) runs, the keys
// of slot j + 4 are decoded; its values are decoded once PV(j) has read the V image. (Slot j is page-ring item
// item0 + j: the producer loads later slots into the ring's other page slots meanwhile.) The products are issued by the
// CTA's issue thread (issue_row_mma): the group's four warps arrive on kready_bar once a slot's keys are in the
// operand (QK, committed to qk_bar) and on pready_bar once its P image is written (PV, committed to pv_bar). prior:
// the group's slots of earlier runs in this call (the primary row's, then the earlier chunks'): the barriers' phases
// continue from there.
__host__ __device__ constexpr int group_slots(int count, int group) {
  return count > group ? (count - group + kGroups - 1) / kGroups : 0;
}
template <bool kDiag>
__device__ __forceinline__ void run_row_items(const Params &p, const Deadline<kDiag> &dl, const PageRing &ring,
                                              uint8_t *scratch, uint32_t tmem, const int *logical, int count, int kv,
                                              int r, uint32_t item0, uint32_t qk_bar, uint32_t pv_bar,
                                              uint32_t kready_bar, uint32_t pready_bar, int group, int quad,
                                              int lane, int prior) {
  int j = group;
  if (j >= count) return;
  const uint32_t scratch_u32 = smem_u32(scratch);
  const int gtid = 32 * quad + lane;
  const float c = p.softmax_log2_scale;
  const uint32_t gcols = tmem + kTmemRowGroup + kTmemGroupStride * uint32_t(group);  // lane 0
  const uint32_t kop = gcols, s_col = gcols + 32u, quadrant = uint32_t(32 * quad) << 16;
  const uint32_t vimg = scratch_u32 + kGVImage + 16384u * uint32_t(group);
  uint8_t *pimg = scratch + kGPImage + 2048 * group;
  float *part = reinterpret_cast<float *>(scratch + kRowPart);  // slot j: part + kRowPartSlot j (max, then sum)
  uint32_t qk_phase = uint32_t(prior) & 1u, pv_phase = uint32_t(prior) & 1u;
  // Diagnostics (thread 0 of the CTA): cycles waiting for page data, for the QK / PV products, in the softmax, total.
  const bool dg = kDiag && gtid == 0 && group == 0 && item0 == 0u;  // the primary row's run
  long long t_all = 0, t_first = 0, t_data = 0, t_qk = 0, t_sm = 0, t_pv = 0, t0 = 0, t_dec = 0;
  if (dg) t_all = clock64();
  // A slot's keys into the operand (its previous QK product and every read of S^T are complete), then this warp's
  // arrival for the QK product.
  auto keys = [&](uint32_t slot) {
    score::decode_page(slot + kKvKData, gtid, kop + quadrant);
    tc_fence_before();
    __syncwarp();
    if (lane == 0) mbar_arrive(kready_bar);
  };
  {
    if (dg) t0 = clock64();
    const uint32_t slot = ring_acquire<kDiag>(p, dl, ring, item0 + uint32_t(j));
    if (dg) t_first += clock64() - t0;
    tc_fence_after();
    long long td = 0;
    if (dg) td = clock64();
    keys(slot);
    decode_v_page(slot, vimg, quad, lane);
    if (dg) t_dec += clock64() - td;
    // This warp has read its keys and values of the slot: its arrival on the slot's release (four per item). The
    // V image is published to the PV product by the group's P arrivals (each after its warp's V quarter and the proxy
    // fence of softmax_group_row).
    __syncwarp();
    if (lane == 0) ring_release(ring, item0 + uint32_t(j));
  }
#pragma unroll 1
  for (; j < count; j += kGroups) {
    const int jn = j + kGroups;
    const bool next = jn < count;
    if (dg) t0 = clock64();
    mbar_wait<kDiag>(p, dl, 0x770u + uint32_t(group), qk_bar, qk_phase);
    if (dg) t_qk += clock64() - t0;
    qk_phase ^= 1u;
    tc_fence_after();
    if (dg) t0 = clock64();
    float sums[4];  // slot j's partial column sums, reduced into its psum after the next slot's keys
    softmax_group_row(pimg, part + kRowPartSlot * j, part + kRowPartSlot * j + kGroupWarps * kHeads, s_col,
                      score::valid_tokens(kv, r, logical[j]), c, group, quad, lane, pready_bar, sums);
    if (dg) t_sm += clock64() - t0;
    // The next slot's keys while PV(j) runs (QK(j) is complete: the operand is free), and its V codes into registers:
    // this warp has then read the slot, which it releases at once (the producer refills it while PV(j) runs).
    VRaw vnext;
    if (next) {
      if (dg) t0 = clock64();
      const uint32_t nslot = ring_acquire<kDiag>(p, dl, ring, item0 + uint32_t(jn));
      if (dg) t_data += clock64() - t0;
      tc_fence_after();
      long long td = 0;
      if (dg) td = clock64();
      keys(nslot);
      load_v_raw(nslot, quad, lane, vnext);
      if (dg) t_dec += clock64() - td;
      __syncwarp();
      if (lane == 0) ring_release(ring, item0 + uint32_t(jn));
    }
    softmax_sum(sums, part + kRowPartSlot * j + kGroupWarps * kHeads, quad, lane);
    if (dg) t0 = clock64();
    mbar_wait<kDiag>(p, dl, 0x778u + uint32_t(group), pv_bar, pv_phase);
    if (dg) t_pv += clock64() - t0;
    pv_phase ^= 1u;
    tc_fence_after();
    // (Split j's (m, l) are formed from its partials in merge_row.)
    // PV(j) is complete: the V image is free (published to PV(jn) by the proxy fence before P(jn)'s arrival). No group
    // barrier: PV(j) completed for every warp before it rewrites the P / V images, and the next QK / PV products wait
    // for all four warps' arrivals.
    if (next) {
      long long td = 0;
      if (dg) td = clock64();
      store_v_image(vnext, vimg, quad, lane);
      if (dg) t_dec += clock64() - td;
    }
  }
  if (dg) {
    (void)t_dec;
    // Diagnostics: cycles / 2 (about ns) as durations from the CTA's entry stamp: the primary row's first page wait
    // (15), its later pages' waits (19), the QK + PV product waits (20) and the softmax (8) of group 0's slots.
    // (ids 15, 19, 20 and 8 now stamp the second runs and the overflow merge; these durations
    // are unused.)
    (void)t_first;
    (void)t_data;
    (void)t_qk;
    (void)t_pv;
    (void)t_sm;
  }
  (void)t_all;
}

// The issue thread of a row CTA: the QK and PV products of every group's slots, in readiness order. Group g's slot
// n (j = g + 4 n): QK once its four warps decoded the keys (kready[g] phase n), committed to qk[g]; PV once they wrote
// P(j) (pready[g] phase n), committed to pv[g]. Per group the events alternate QK(n), PV(n), QK(n + 1), ..
template <bool kDiag>
__device__ __forceinline__ void issue_row_mma(const Params &p, const Deadline<kDiag> &dl, uint32_t tmem,
                                              uint32_t scratch_u32, int count, uint32_t kready, uint32_t pready,
                                              uint32_t qk, uint32_t pv, const int *prefetch, int npre,
                                              const int (&prior)[kGroups], uint32_t q_tile = kQTile) {
  const uint64_t qd = sw128_desc(scratch_u32 + q_tile);
  int ev[kGroups] = {0, 0, 0, 0};  // 2 n + (0: QK(n) next, 1: PV(n) next)
  int ipre = 0;
  int left = 0;
#pragma unroll
  for (int g = 0; g < kGroups; ++g) left += g < count ? 2 * ((count - g + kGroups - 1) / kGroups) : 0;
  while (left > 0) {
    bool issued = false;
#pragma unroll
    for (int g = 0; g < kGroups; ++g) {
      const int n = ev[g] >> 1, j = g + kGroups * n;
      if (j >= count) continue;
      const bool is_pv = (ev[g] & 1) != 0;
      if (!mbar_test((is_pv ? pready : kready) + 8u * uint32_t(g), uint32_t(prior[g] + n) & 1u)) continue;
      issued = true;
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
          mma_f8_ss_t<kHeads, true, true>(o_col, sw128_mn_desc(vimg) + uint64_t(k * (32 * 128 / 16)),
                                          mn16_desc(pimg) + uint64_t(k * (32 * 16 / 16)), k != 0);
        tc_commit(pv + 8u * uint32_t(g));
      }
      ++ev[g];
      --left;
    }
    // Nothing ready: the next page of the selection beyond the first ring round into L2 (ahead of the producer's
    // copies), in slot order.
    if (!issued && ipre < npre) {
      if (prefetch[ipre] >= 0) score::prefetch_kv_page(p, prefetch[ipre]);
      ++ipre;
    }
    dl.check(p, 0x790u, uint64_t(left), uint64_t(count));
  }
}

// 32 lanes x 4 columns of 32 bits (this warp's lane quadrant), no wait.
__device__ __forceinline__ void tmem_ld4_nowait(uint32_t addr, uint32_t (&v)[4]) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x4.b32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3])
               : "r"(addr)
               : "memory");
}

// ---- COMBINE (local): the row's 16 splits merged in split order (the arithmetic of the split-record COMBINE:
// M = max of the valid splits' m (l > 0), w = exp2(c (m - M)), L = sum l w, O = sum BF16(O_s scale_v) w, then
// O / L as MXFP8). All 512 worker threads; every PV product is complete and visible (caller: tc_fence_before,
// worker barrier, tc_fence_after). Warp w: heads 4 (w / 4) .. + 3, dims 32 (w % 4) + lane. The warp's split columns
// are read from tensor memory 8 splits per round trip (unconditional loads: columns past count are allocated tensor
// memory whose values are never used) and rounded to the BF16 partials while warps 0..7 form the weights; the FP32
// sums follow the weights' barrier.
template <bool kDiag>
__device__ __forceinline__ void merge_row(const Params &p, uint8_t *scratch, uint32_t tmem, int row, int count, int tid,
                                          int warp, int lane) {
  const float c = p.softmax_log2_scale, vs = p.v_out_scale;
  const float *part = reinterpret_cast<const float *>(scratch + kRowPart);
  float *wts = reinterpret_cast<float *>(scratch + kRowW);
  float *inv_l = reinterpret_cast<float *>(scratch + kRowInvL);
  const int h0 = 4 * (warp / kGroupWarps), quad = warp % kGroupWarps, dim = 32 * quad + lane;
  const uint32_t ocol = tmem + kTmemRowO + uint32_t(h0) + (uint32_t(32 * quad) << 16);
  // pk[s]: BF16(O_s s_v) of heads h0, h0 + 1 (word 0) and h0 + 2, h0 + 3 (word 1), one packed RN conversion per pair.
  uint32_t pk[kTopK][2];
  uint32_t v[8][4];
  auto load8 = [&](int s0) {
#pragma unroll
    for (int k = 0; k < 8; ++k) tmem_ld4_nowait(ocol + uint32_t(kHeads * (s0 + k)), v[k]);
  };
  auto pack8 = [&](int s0) {
    tmem_wait_ld();
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      pk[s0 + k][0] = scaled_bf16x2(__uint_as_float(v[k][0]), __uint_as_float(v[k][1]), vs);
      pk[s0 + k][1] = scaled_bf16x2(__uint_as_float(v[k][2]), __uint_as_float(v[k][3]), vs);
    }
  };
  load8(0);  // in flight while the weights are formed
  // Weights and 1 / L: thread t < 256 = (head t / 16, slot t % 16); a half-warp holds one head's 16 slots.
  if (tid < kHeads * kTopK) {
    const int h = tid / kTopK, s = tid % kTopK;
    // Split s's (m, l) of head h: the maximum over the four quadrants' partial maxima, the quadrants' partial sums
    // added in quadrant order.
    float m_mine = -3.402823466e+38f, l_mine = 0.f;
    if (s < count) {
      const float *pm = part + kRowPartSlot * s + h, *ps = pm + kGroupWarps * kHeads;
      m_mine = fmaxf(fmaxf(pm[0], pm[kHeads]), fmaxf(pm[2 * kHeads], pm[3 * kHeads]));
      l_mine = __fadd_rn(__fadd_rn(__fadd_rn(ps[0], ps[kHeads]), ps[2 * kHeads]), ps[3 * kHeads]);
    }
    float M = l_mine > 0.f ? m_mine : -3.402823466e+38f;
#pragma unroll
    for (int off = kTopK / 2; off > 0; off >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, off));
    const float w_mine = l_mine > 0.f ? ex2_approx(__fmul_rn(c, __fsub_rn(m_mine, M))) : 0.f;
    wts[s * kHeads + h] = w_mine;
    const int base = lane & ~(kTopK - 1);
    float L = 0.f;
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
      const float ws = __shfl_sync(0xffffffffu, w_mine, base + k), ls = __shfl_sync(0xffffffffu, l_mine, base + k);
      if (!(ls > 0.f)) continue;
      L = __fmaf_rn(ls, ws, L);
    }
    if (s == 0) inv_l[h] = L > 0.f ? __frcp_rn(L) : 0.f;
  }
  pack8(0);
  if (count > 8) {
    load8(8);
    pack8(8);
  }
  worker_sync();
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  // Every valid split has l > 0 (its maximum key has P = 448) and the splits past count are not read, so the weight
  // alone selects (w = 0 for l <= 0 adds +-0 to an accumulator that is never -0): no per-element predicate.
  // Every split valid (the common case): no per-split branch, so the weight loads issue ahead of the FMA chain
  // (the same FMAs in the same split order).
  if (count == kTopK) {
#pragma unroll
    for (int s = 0; s < kTopK; ++s) {
      const float4 w4 = *reinterpret_cast<const float4 *>(wts + s * kHeads + h0);  // 16-byte broadcast load
      fma2_rn(acc[0], acc[1], bf16_lo(pk[s][0]), bf16_hi(pk[s][0]), w4.x, w4.y, acc[0], acc[1]);
      fma2_rn(acc[2], acc[3], bf16_lo(pk[s][1]), bf16_hi(pk[s][1]), w4.z, w4.w, acc[2], acc[3]);
    }
  } else {
#pragma unroll
    for (int s = 0; s < kTopK; ++s) {
      if (s >= count) break;
      const float4 w4 = *reinterpret_cast<const float4 *>(wts + s * kHeads + h0);  // 16-byte broadcast load
      fma2_rn(acc[0], acc[1], bf16_lo(pk[s][0]), bf16_hi(pk[s][0]), w4.x, w4.y, acc[0], acc[1]);
      fma2_rn(acc[2], acc[3], bf16_lo(pk[s][1]), bf16_hi(pk[s][1]), w4.z, w4.w, acc[2], acc[3]);
    }
  }
  const float4 il = *reinterpret_cast<const float4 *>(inv_l + h0);
  float o[4];
  mul2_rn(o[0], o[1], acc[0], acc[1], il.x, il.y);
  mul2_rn(o[2], o[3], acc[2], acc[3], il.z, il.w);
  // The MXFP8 scale of each head's K32 group (this warp's 32 dims): the four maxima in one transposing butterfly
  // (lanes ^16, ^8 exchange heads, then ^4, ^2, ^1); lanes 8 i .. 8 i + 7 end with head h0 + i.
  const bool b4 = (lane & 16) != 0, b3 = (lane & 8) != 0;
  const float a0 = fabsf(o[0]), a1 = fabsf(o[1]), a2 = fabsf(o[2]), a3 = fabsf(o[3]);
  const float x0 = fmaxf(b4 ? a2 : a0, __shfl_xor_sync(0xffffffffu, b4 ? a0 : a2, 16));
  const float x1 = fmaxf(b4 ? a3 : a1, __shfl_xor_sync(0xffffffffu, b4 ? a1 : a3, 16));
  float amax = fmaxf(b3 ? x1 : x0, __shfl_xor_sync(0xffffffffu, b3 ? x0 : x1, 8));
#pragma unroll
  for (int off = 4; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  uint32_t code;
  float inv;
  attn_out_scale(amax, code, inv);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float inv_i = __shfl_sync(0xffffffffu, inv, 8 * i);
    p.o_out[(size_t(row) * kHeads + h0 + i) * kHeadDim + dim] = uint8_t(f32x2_to_e4m3x2(__fmul_rn(o[i], inv_i), 0.f) & 0xffu);
  }
  if ((lane & 7) == 0)
    p.o_sf_out[size_t(row / kTileM) * (kHeads * kSfAtomBytes) + (h0 + (lane >> 3)) * kSfAtomBytes +
               sf_atom_offset(row % kTileM, quad)] = uint8_t(code);
}

// ---- overflow rows: chunk records and the owner's merge ----
// Split slot s of overflow row kGrid + o: BF16(O scale_v) [head quad][dim][4 heads] (4 KB, one 8-byte store per (dim,
// head quad)) and FP32 (m, l) per head; untagged, published by the row's HelpDone counter (one release per chunk).
__device__ __forceinline__ uint2 *chunk_o(const Params &p, int row, int slot) {
  return reinterpret_cast<uint2 *>(p.arena + arena::kHelperO) + (size_t(row - kGrid) * kTopK + slot) * (kHeadDim * kHeads / 4);
}
__device__ __forceinline__ float2 *chunk_stat(const Params &p, int row, int slot) {
  return reinterpret_cast<float2 *>(p.arena + arena::kHelperStat) + (size_t(row - kGrid) * kTopK + slot) * kHeads;
}
// The producer lane: an overflow row's Q tile (the FIN stage's arena image kOvQTile; the caller has passed the stage
// wait: the persistent kernel's QDone acquire) by one bulk copy into the run Q tile on run_q (the issue thread
// multiplies the second run's slots once it completes): a helper chunk's row, or an owner's own overflow row.
template <bool kDiag>
__device__ __forceinline__ void load_run_q(const Params &p, const Deadline<kDiag> &dl, uint32_t scratch_u32, int row,
                                           uint32_t bar) {
  fence_proxy_async_global();  // the FIN stage's generic stores, read by the bulk copy (async proxy)
  constexpr uint32_t kTileBytes = kHeads * kHeadDim;
  mbar_arrive_expect_tx(bar, kTileBytes);
  bulk_g2s(scratch_u32 + kRunQTile, p.arena + arena::kOvQTile + size_t(row - kGrid) * kTileBytes, kTileBytes, bar,
           l2_evict_first());
}
// Valid split slots of a row: TOPK selects every visible page up to kTopK (a prefix of the slots).
__device__ __forceinline__ int row_slots(int kv, int r) {
  const int visible = visible_pages(kv, r);
  return visible < kTopK ? visible : kTopK;
}

// Run slot j of the CTA's second run (its O at kTmemRowO + 16 j, its softmax partials at kRowPart + kRowPartSlot j) as
// the split records of (overflow row, record slot rs): its (m, l) per head, formed from the softmax partials exactly as
// merge_row forms them (quadrant 0's warp, lane = head), and BF16(O scale_v) of every head for the warp's dims (thread
// = dim). The four warps of one group call it for one slot.
__device__ __forceinline__ void slot_record(const Params &p, uint8_t *scratch, uint32_t tmem, int row, int rs, int j,
                                            int quad, int lane) {
  const float vs = p.v_out_scale;
  const float *part = reinterpret_cast<const float *>(scratch + kRowPart);
  if (quad == 0 && lane < kHeads) {
    const float *pm = part + kRowPartSlot * j + lane, *ps = pm + kGroupWarps * kHeads;
    const float m = fmaxf(fmaxf(pm[0], pm[kHeads]), fmaxf(pm[2 * kHeads], pm[3 * kHeads]));
    const float l = __fadd_rn(__fadd_rn(__fadd_rn(ps[0], ps[kHeads]), ps[2 * kHeads]), ps[3 * kHeads]);
    chunk_stat(p, row, rs)[lane] = make_float2(m, l);
  }
  uint32_t v[16];
  tmem_ld16(tmem + kTmemRowO + uint32_t(kHeads * j) + (uint32_t(32 * quad) << 16), v);
  uint2 *dst = chunk_o(p, row, rs);
  const int dim = 32 * quad + lane;
#pragma unroll
  for (int q = 0; q < kHeads / 4; ++q)
    dst[q * kHeadDim + dim] = make_uint2(scaled_bf16x2(__uint_as_float(v[4 * q]), __uint_as_float(v[4 * q + 1]), vs),
                                         scaled_bf16x2(__uint_as_float(v[4 * q + 2]), __uint_as_float(v[4 * q + 3]), vs));
}
// After a chunk's products (caller: tc_fence_before, worker barrier, tc_fence_after): worker group g publishes the
// chunk's slot g (< count) as the records of slot slot0 + g.
__device__ __forceinline__ void chunk_epilogue(const Params &p, uint8_t *scratch, uint32_t tmem, int row, int slot0,
                                               int count, int group, int quad, int lane) {
  if (group < count) slot_record(p, scratch, tmem, row, slot0 + group, group, quad, lane);
}
// kOwnSlots owners, after their own slots' products (caller: tc_fence_before, worker barrier, tc_fence_after): the own
// slots j < count (group g: j = g, g + 4, ..) as the overflow row's records of slots j (the persistent kernel kept them in
// tensor memory for the owner's merge; merge_overflow_row rounded and formed them exactly as here).
__device__ __forceinline__ void own_epilogue(const Params &p, uint8_t *scratch, uint32_t tmem, int row, int count,
                                             int group, int quad, int lane) {
#pragma unroll 1
  for (int j = group; j < count; j += kGroups) slot_record(p, scratch, tmem, row, j, j, quad, lane);
}

// ---- COMBINE (the COMBINE stage): an owner's overflow row merged from its 16 split slots' records (own slots and helper
// chunks), merge_row's arithmetic (split order, the BF16 partials and FP32 (m, l) as published). All 512 threads; the
// records are complete at the stage wait (the persistent kernel: HelpDone, and its own slots from tensor memory).
template <bool kDiag>
__device__ __forceinline__ void merge_overflow_row(const Params &p, const Deadline<kDiag> &dl, uint8_t *scratch, int row,
                                                   int count, int tid, int warp, int lane) {
  const float c = p.softmax_log2_scale;
  float *wts = reinterpret_cast<float *>(scratch + kRowW);
  float *inv_l = reinterpret_cast<float *>(scratch + kRowInvL);
  const int h0 = 4 * (warp / kGroupWarps), quad = warp % kGroupWarps, dim = 32 * quad + lane;
  uint32_t pk[kTopK][2];
#pragma unroll
  for (int s = 0; s < kTopK; ++s) {
    const uint2 w = s < count ? ld_cg_64(chunk_o(p, row, s) + (h0 / 4) * kHeadDim + dim) : make_uint2(0u, 0u);
    pk[s][0] = w.x;
    pk[s][1] = w.y;
  }
  if (tid < kHeads * kTopK) {
    const int h = tid / kTopK, s = tid % kTopK;
    float m_mine = -3.402823466e+38f, l_mine = 0.f;
    if (s < count) {
      const uint2 ml = ld_cg_64(chunk_stat(p, row, s) + h);
      m_mine = __uint_as_float(ml.x);
      l_mine = __uint_as_float(ml.y);
    }
    float M = l_mine > 0.f ? m_mine : -3.402823466e+38f;
#pragma unroll
    for (int off = kTopK / 2; off > 0; off >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, off));
    const float w_mine = l_mine > 0.f ? ex2_approx(__fmul_rn(c, __fsub_rn(m_mine, M))) : 0.f;
    wts[s * kHeads + h] = w_mine;
    const int base = lane & ~(kTopK - 1);
    float L = 0.f;
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
      const float ws = __shfl_sync(0xffffffffu, w_mine, base + k), ls = __shfl_sync(0xffffffffu, l_mine, base + k);
      if (!(ls > 0.f)) continue;
      L = __fmaf_rn(ls, ws, L);
    }
    if (s == 0) inv_l[h] = L > 0.f ? __frcp_rn(L) : 0.f;
  }
  worker_sync();
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  // Every split valid (the common case): no per-split branch, so the weight loads issue ahead of the FMA chain
  // (the same FMAs in the same split order).
  if (count == kTopK) {
#pragma unroll
    for (int s = 0; s < kTopK; ++s) {
      const float4 w4 = *reinterpret_cast<const float4 *>(wts + s * kHeads + h0);
      fma2_rn(acc[0], acc[1], bf16_lo(pk[s][0]), bf16_hi(pk[s][0]), w4.x, w4.y, acc[0], acc[1]);
      fma2_rn(acc[2], acc[3], bf16_lo(pk[s][1]), bf16_hi(pk[s][1]), w4.z, w4.w, acc[2], acc[3]);
    }
  } else {
#pragma unroll
    for (int s = 0; s < kTopK; ++s) {
      if (s >= count) break;
      const float4 w4 = *reinterpret_cast<const float4 *>(wts + s * kHeads + h0);
      fma2_rn(acc[0], acc[1], bf16_lo(pk[s][0]), bf16_hi(pk[s][0]), w4.x, w4.y, acc[0], acc[1]);
      fma2_rn(acc[2], acc[3], bf16_lo(pk[s][1]), bf16_hi(pk[s][1]), w4.z, w4.w, acc[2], acc[3]);
    }
  }
  const float4 il = *reinterpret_cast<const float4 *>(inv_l + h0);
  float o[4];
  mul2_rn(o[0], o[1], acc[0], acc[1], il.x, il.y);
  mul2_rn(o[2], o[3], acc[2], acc[3], il.z, il.w);
  const bool b4 = (lane & 16) != 0, b3 = (lane & 8) != 0;
  const float a0 = fabsf(o[0]), a1 = fabsf(o[1]), a2 = fabsf(o[2]), a3 = fabsf(o[3]);
  const float x0 = fmaxf(b4 ? a2 : a0, __shfl_xor_sync(0xffffffffu, b4 ? a0 : a2, 16));
  const float x1 = fmaxf(b4 ? a3 : a1, __shfl_xor_sync(0xffffffffu, b4 ? a1 : a3, 16));
  float amax = fmaxf(b3 ? x1 : x0, __shfl_xor_sync(0xffffffffu, b3 ? x0 : x1, 8));
#pragma unroll
  for (int off = 4; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  uint32_t code;
  float inv;
  attn_out_scale(amax, code, inv);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float inv_i = __shfl_sync(0xffffffffu, inv, 8 * i);
    p.o_out[(size_t(row) * kHeads + h0 + i) * kHeadDim + dim] = uint8_t(f32x2_to_e4m3x2(__fmul_rn(o[i], inv_i), 0.f) & 0xffu);
  }
  if ((lane & 7) == 0)
    p.o_sf_out[size_t(row / kTileM) * (kHeads * kSfAtomBytes) + (h0 + (lane >> 3)) * kSfAtomBytes +
               sf_atom_offset(row % kTileM, quad)] = uint8_t(code);
  (void)dl;
}

// ---- overflow pairs (non-mega, B = 24): a 2-CTA cluster runs an overflow row's 16 slots (8 per CTA) and the even CTA
// merges them. Each CTA stages its own slots' records (BF16(O scale_v) and FP32 (m, l): slot_record's values and
// rounding) in its page ring's region once every page of the CTA is consumed; the even CTA reads the odd CTA's records
// through distributed shared memory between two cluster barriers (pair_sync) and merges the row as merge_overflow_row
// does (split order). ----
constexpr uint32_t kPairRecO = 0;                                              // uint2 [kOwnSlots][4][128]
constexpr uint32_t kPairRecStat = uint32_t(kOwnSlots) * kHeadDim * kHeads * 2;  // float2 [kOwnSlots][16]
static_assert(kPairRecStat + uint32_t(kOwnSlots) * kHeads * 8 <= kRingBytes, "the pair records fit the ring's region");
// Every thread of both CTAs of the cluster (release / acquire at cluster scope: the staged records).
__device__ __forceinline__ void pair_sync() {
  asm volatile("barrier.cluster.arrive.release;\n\tbarrier.cluster.wait.acquire;" ::: "memory");
}
__device__ __forceinline__ uint32_t cluster_map(uint32_t addr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
__device__ __forceinline__ uint2 ld_cluster_64(uint32_t addr) {
  uint2 v;
  asm volatile("ld.shared::cluster.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(addr) : "memory");
  return v;
}
// After the CTA's own slots' products (caller: tc_fence_before, worker barrier, tc_fence_after): its own slots j < count
// (group g: j = g, g + 4) as records j in the ring's region (slot_record's arithmetic).
__device__ __forceinline__ void pair_epilogue(const Params &p, uint8_t *scratch, uint8_t *recs, uint32_t tmem, int count,
                                              int group, int quad, int lane) {
  const float vs = p.v_out_scale;
  const float *part = reinterpret_cast<const float *>(scratch + kRowPart);
#pragma unroll 1
  for (int j = group; j < count; j += kGroups) {
    if (quad == 0 && lane < kHeads) {
      const float *pm = part + kRowPartSlot * j + lane, *ps = pm + kGroupWarps * kHeads;
      const float m = fmaxf(fmaxf(pm[0], pm[kHeads]), fmaxf(pm[2 * kHeads], pm[3 * kHeads]));
      const float l = __fadd_rn(__fadd_rn(__fadd_rn(ps[0], ps[kHeads]), ps[2 * kHeads]), ps[3 * kHeads]);
      reinterpret_cast<float2 *>(recs + kPairRecStat)[j * kHeads + lane] = make_float2(m, l);
    }
    uint32_t v[16];
    tmem_ld16(tmem + kTmemRowO + uint32_t(kHeads * j) + (uint32_t(32 * quad) << 16), v);
    uint2 *dst = reinterpret_cast<uint2 *>(recs + kPairRecO) + j * (kHeadDim * kHeads / 4);
    const int dim = 32 * quad + lane;
#pragma unroll
    for (int q = 0; q < kHeads / 4; ++q)
      dst[q * kHeadDim + dim] = make_uint2(scaled_bf16x2(__uint_as_float(v[4 * q]), __uint_as_float(v[4 * q + 1]), vs),
                                           scaled_bf16x2(__uint_as_float(v[4 * q + 2]), __uint_as_float(v[4 * q + 3]), vs));
  }
}
// The even CTA's 512 workers, between the pair barriers: the overflow row's count (<= 16) slots, slot s < kOwnSlots from
// its own records, the others from the odd CTA's (cluster rank 1), merged exactly as merge_overflow_row merges the
// records (split order), then o_out / o_sf_out.
template <bool kDiag>
__device__ __forceinline__ void merge_pair_row(const Params &p, const Deadline<kDiag> &dl, uint8_t *scratch,
                                               const uint8_t *recs, int row, int count, int tid, int warp, int lane) {
  const float c = p.softmax_log2_scale;
  float *wts = reinterpret_cast<float *>(scratch + kRowW);
  float *inv_l = reinterpret_cast<float *>(scratch + kRowInvL);
  const int h0 = 4 * (warp / kGroupWarps), quad = warp % kGroupWarps, dim = 32 * quad + lane;
  const uint32_t rec_o = smem_u32(recs + kPairRecO), rec_stat = smem_u32(recs + kPairRecStat);
  const uint32_t peer_o = cluster_map(rec_o, 1u), peer_stat = cluster_map(rec_stat, 1u);
  uint32_t pk[kTopK][2];
#pragma unroll
  for (int s = 0; s < kTopK; ++s) {
    const int t = s % kOwnSlots;
    const uint32_t off = (uint32_t(t) * (kHeadDim * kHeads / 4) + uint32_t((h0 / 4) * kHeadDim + dim)) * 8u;
    uint2 w = make_uint2(0u, 0u);
    if (s < count) w = s < kOwnSlots ? lds_64(rec_o + off) : ld_cluster_64(peer_o + off);
    pk[s][0] = w.x;
    pk[s][1] = w.y;
  }
  if (tid < kHeads * kTopK) {
    const int h = tid / kTopK, s = tid % kTopK, t = s % kOwnSlots;
    float m_mine = -3.402823466e+38f, l_mine = 0.f;
    if (s < count) {
      const uint32_t off = (uint32_t(t) * kHeads + uint32_t(h)) * 8u;
      const uint2 ml = s < kOwnSlots ? lds_64(rec_stat + off) : ld_cluster_64(peer_stat + off);
      m_mine = __uint_as_float(ml.x);
      l_mine = __uint_as_float(ml.y);
    }
    float M = l_mine > 0.f ? m_mine : -3.402823466e+38f;
#pragma unroll
    for (int off = kTopK / 2; off > 0; off >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, off));
    const float w_mine = l_mine > 0.f ? ex2_approx(__fmul_rn(c, __fsub_rn(m_mine, M))) : 0.f;
    wts[s * kHeads + h] = w_mine;
    const int base = lane & ~(kTopK - 1);
    float L = 0.f;
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
      const float ws = __shfl_sync(0xffffffffu, w_mine, base + k), ls = __shfl_sync(0xffffffffu, l_mine, base + k);
      if (!(ls > 0.f)) continue;
      L = __fmaf_rn(ls, ws, L);
    }
    if (s == 0) inv_l[h] = L > 0.f ? __frcp_rn(L) : 0.f;
  }
  worker_sync();
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  // Every split valid (the common case): no per-split branch, so the weight loads issue ahead of the FMA chain
  // (the same FMAs in the same split order).
  if (count == kTopK) {
#pragma unroll
    for (int s = 0; s < kTopK; ++s) {
      const float4 w4 = *reinterpret_cast<const float4 *>(wts + s * kHeads + h0);
      fma2_rn(acc[0], acc[1], bf16_lo(pk[s][0]), bf16_hi(pk[s][0]), w4.x, w4.y, acc[0], acc[1]);
      fma2_rn(acc[2], acc[3], bf16_lo(pk[s][1]), bf16_hi(pk[s][1]), w4.z, w4.w, acc[2], acc[3]);
    }
  } else {
#pragma unroll
    for (int s = 0; s < kTopK; ++s) {
      if (s >= count) break;
      const float4 w4 = *reinterpret_cast<const float4 *>(wts + s * kHeads + h0);
      fma2_rn(acc[0], acc[1], bf16_lo(pk[s][0]), bf16_hi(pk[s][0]), w4.x, w4.y, acc[0], acc[1]);
      fma2_rn(acc[2], acc[3], bf16_lo(pk[s][1]), bf16_hi(pk[s][1]), w4.z, w4.w, acc[2], acc[3]);
    }
  }
  const float4 il = *reinterpret_cast<const float4 *>(inv_l + h0);
  float o[4];
  mul2_rn(o[0], o[1], acc[0], acc[1], il.x, il.y);
  mul2_rn(o[2], o[3], acc[2], acc[3], il.z, il.w);
  const bool b4 = (lane & 16) != 0, b3 = (lane & 8) != 0;
  const float a0 = fabsf(o[0]), a1 = fabsf(o[1]), a2 = fabsf(o[2]), a3 = fabsf(o[3]);
  const float x0 = fmaxf(b4 ? a2 : a0, __shfl_xor_sync(0xffffffffu, b4 ? a0 : a2, 16));
  const float x1 = fmaxf(b4 ? a3 : a1, __shfl_xor_sync(0xffffffffu, b4 ? a1 : a3, 16));
  float amax = fmaxf(b3 ? x1 : x0, __shfl_xor_sync(0xffffffffu, b3 ? x0 : x1, 8));
#pragma unroll
  for (int off = 4; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  uint32_t code;
  float inv;
  attn_out_scale(amax, code, inv);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float inv_i = __shfl_sync(0xffffffffu, inv, 8 * i);
    p.o_out[(size_t(row) * kHeads + h0 + i) * kHeadDim + dim] = uint8_t(f32x2_to_e4m3x2(__fmul_rn(o[i], inv_i), 0.f) & 0xffu);
  }
  if ((lane & 7) == 0)
    p.o_sf_out[size_t(row / kTileM) * (kHeads * kSfAtomBytes) + (h0 + (lane >> 3)) * kSfAtomBytes +
               sf_atom_offset(row % kTileM, quad)] = uint8_t(code);
  (void)dl;
}

}  // namespace attention_b17_24::ATTENTION_NS::attn
