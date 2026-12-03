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
// pages (one split per slot, ascending) through the CTA's page ring (AttnRing: kAttnSlots page
// slots), and worker group g takes slots g, g + 4, .. (page item item0 + j for slot j). Per slot
// the group decodes the page's keys into its tensor-memory operand (thread = key), multiplies them
// by the row's Q tile (S^T [128 keys][16 heads], TS form), runs the softmax (P^T K-major in its own
// P image), multiplies the decoded values by P (O^T [128 dims][16 heads], kept in tensor memory:
// one 16-column accumulator per slot) and records (m, l) in shared memory. The next slot's keys and
// QK product overlap the current slot's PV product. Once every slot is done, the CTA merges the 16
// splits (COMBINE arithmetic, split order) into the MXFP8 output (o_out, o_sf_out in the 128x4
// scale layout), read back by OPROJ.
#pragma once

#include "tc_proj.cuh"
#include "tc_score.cuh"

namespace mega_attention_b17_32_long::MEGA_ATTENTION_NS::attn {

static_assert(proj::kQStash >= score::kTopkTable + kMaxPages * 4,
              "the rows' Q stashes survive TOPK's page table");

// Scratch (after TOPK: the whole region is free): the row's Q tile [16 heads][128 B] (128B
// swizzle), the splits' merge weights and softmax partials, then per worker group a V image
// [128 keys][128 B] (128B swizzle, MN-major for the PV product) and a P image [128 keys][16 heads]
// (MN-major, no swizzle).
constexpr uint32_t kQTile = 0;
constexpr uint32_t kRowW = 2048;                          // f32 [16 slots][16 heads]: merge weights
constexpr uint32_t kRowInvL = kRowW + kTopK * kHeads * 4; // f32 [16 heads]: 1 / L
// The softmax partials of every slot (kept until the merge): f32 [16 slots][max | sum][4
// quadrants][16 heads], 130 floats apart (2 mod 32 banks: the merge's loads of one head's 16 slots
// fall on distinct banks).
constexpr uint32_t kRowPart = 5248;
constexpr uint32_t kRowPartSlot = 2 * kGroupWarps * kHeads + 2; // floats per slot
// An owner's second (overflow) row has its own Q tile (staged with the primary row's, before the V
// images take the stashes' bytes).
constexpr uint32_t kQTile2 = 14336;
constexpr uint32_t kGVImage = 16384; // [4 groups][128 keys][128 B] (SW128)
constexpr uint32_t kGPImage =
    kGVImage + 4 * 16384; // [4 groups][128 keys][16 heads] (MN-major, no swizzle)
constexpr uint32_t kGScratchEnd = kGPImage + 4 * 2048;
static_assert(kRowInvL + kHeads * 4 <= kRowPart && kRowPart + kTopK * kRowPartSlot * 4 <= kQTile2 &&
                  kQTile2 % 1024 == 0 && kQTile2 + kHeads * kHeadDim <= kGVImage,
              "the rows' Q tiles, merge state and softmax partials fit before the V images");
static_assert(kGScratchEnd <= kAttnScratchBytes, "the row ATTN images fit the scratch");
// Tensor memory: the 16 splits' O^T accumulators (16 columns each, slot j at kTmemRowO + 16 j),
// then per worker group a key operand (32 columns) and S^T (16 columns), 64 columns apart.
constexpr uint32_t kTmemRowO = 0;
constexpr uint32_t kTmemRowGroup = kTmemRowO + kTopK * kHeads; // 256
constexpr uint32_t kTmemGroupStride = 64;
static_assert(kTmemRowGroup + kGroups * kTmemGroupStride <= kTmemCols, "the row ATTN columns fit");

// ---- producer: the row's selected K / V pages (ring items item0 .. item0 + count - 1, slot
// order). direct >= 0: the row sees at most kTopK pages, so its selection is pages 0 .. count - 1
// of request `direct` (read from the page table here; TOPK writes the same selection) ----
template <bool kDiag>
__device__ __forceinline__ void produce_row_pages(const Params &p, const Deadline<kDiag> &dl,
                                                  const AttnRing &ring, int kv, const int *logical,
                                                  const int *physical, int count, uint32_t item0,
                                                  uint64_t epoch, int direct) {
  // A page may serve several rows of its request (each row CTA reads it once): normal L2 priority.
  uint64_t policy;
  asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(policy));
  bool kv_ready = false;
  for (int i = 0; i < count; ++i) {
    const uint32_t item = item0 + uint32_t(i);
    const uint32_t slot = attn_reserve<kDiag>(p, dl, ring, item);
    const int phys =
        direct >= 0 ? __ldg(p.kv_indices + p.kv_table_stride * direct + i) : physical[i];
    const int page = direct >= 0 ? i : logical[i];
    if (!kv_ready && page >= new_row_page(kv)) {
      Counter::at(p.arena, arena::kCntKvReady)
          .spin<kDiag>(p, dl, 0x500u, uint64_t(kKvReadyArrivals) * epoch);
      fence_proxy_async_global();
      kv_ready = true;
    }
    ring_expect(ring, item, kKvBytes);
    tma_load_3d(slot + kKvKData, &p.tm_k, 0, 0, phys, ring.full_bar(item), policy);
    bulk_g2s(slot + kKvKScale, p.k_scale + int64_t(phys) * p.k_scale_stride, kPageScaleBytes,
             ring.full_bar(item), policy);
    bulk_g2s(slot + kKvVData, p.v_data + int64_t(phys) * p.v_data_stride, kPageDataBytes,
             ring.full_bar(item), policy);
    bulk_g2s(slot + kKvVScale, p.v_scale + int64_t(phys) * p.v_scale_stride, kPageScaleBytes,
             ring.full_bar(item), policy);
  }
}

// Requests of at most kWarmPages pages have their K / V pages warmed into L2 before the selections
// (each of a request's eight rows warms its share); longer requests are prefetched by selection
// (issue_row_mma).
constexpr int kWarmPages = 64;

// The rows' Q tiles from the CTA's Q stashes (written by proj::finish_row_q after PROJ; SCORE and
// TOPK leave them alone): the primary row's into kQTile, an owner's overflow row's into kQTile2;
// then a proxy fence and the worker barrier. The caller's barrier follows TOPK's last use of the
// scratch.
__device__ __forceinline__ void copy_row_q(uint8_t *scratch, int tid, bool second) {
  constexpr int kChunks =
      kHeads * kHeadDim / 16; // 128 chunks of 16 bytes, the stash's SW128 layout kept
  if (tid < kChunks)
    *reinterpret_cast<uint4 *>(scratch + kQTile + 16 * tid) =
        *reinterpret_cast<const uint4 *>(scratch + proj::kQStash + 16 * tid);
  else if (second && tid < 2 * kChunks)
    *reinterpret_cast<uint4 *>(scratch + kQTile2 + 16 * (tid - kChunks)) =
        *reinterpret_cast<const uint4 *>(scratch + proj::kQStash2 + 16 * (tid - kChunks));
  fence_proxy_async_shared();
  worker_sync();
}

// The 128 values of a K/V page decoded (QMUL4) into the group's [key][128 B] 128B-swizzled V image
// (16-byte chunk c of key k at byte 128 k + 16 (c ^ (k & 7))), in two stages: the warp's values
// into registers (the slot's raw rows are then read and the slot may be released), then the stores
// into the V image once it is free (the group's previous PV product is complete). The image stores
// reach the tensor cores through the proxy fence ahead of the next P image's arrival
// (softmax_group_row), which precedes every product that reads this image. Warp quad covers keys 32
// quad .. 32 quad + 31; key 32 quad + 8 i + l / 4 of lane l, dims 32 (l % 4) .. + 31: consecutive
// lanes read consecutive 16 bytes of the dense 64-byte V rows (one key per lane would put four
// lanes of each quarter-warp on the same banks).
__device__ __forceinline__ void decode_v_regs(uint32_t slot, int quad, int lane, uint4 (&o)[8]) {
  const int qq = lane & 3;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int key = 32 * quad + 8 * i + (lane >> 2);
    const uint4 packed = lds_128(slot + kKvVData + key * 64 + qq * 16);
    const uint32_t sw =
        lds_u16(slot + kKvVScale + key * 8 + qq * 2); // scales of dims 32 qq .. + 15, + 16 .. + 31
    const uint32_t s0 = __byte_perm(sw, 0, 0x0000), s1 = __byte_perm(sw, 0, 0x1111);
    o[2 * i].x = qmul4(uint16_t(packed.x), s0);
    o[2 * i].y = qmul4(uint16_t(packed.x >> 16), s0);
    o[2 * i].z = qmul4(uint16_t(packed.y), s0);
    o[2 * i].w = qmul4(uint16_t(packed.y >> 16), s0);
    o[2 * i + 1].x = qmul4(uint16_t(packed.z), s1);
    o[2 * i + 1].y = qmul4(uint16_t(packed.z >> 16), s1);
    o[2 * i + 1].z = qmul4(uint16_t(packed.w), s1);
    o[2 * i + 1].w = qmul4(uint16_t(packed.w >> 16), s1);
  }
}
__device__ __forceinline__ void store_v_regs(uint32_t image, int quad, int lane,
                                             const uint4 (&o)[8]) {
  const int qq = lane & 3, k7 = lane >> 2; // key & 7 (keys 32 quad + 8 i + lane / 4)
  const uint32_t row = image + uint32_t((32 * quad + k7) * 128);
  const uint32_t c0 = uint32_t((2 * qq) ^ k7) << 4, c1 = uint32_t((2 * qq + 1) ^ k7) << 4;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    sts_128(row + uint32_t(i * 8 * 128) + c0, o[2 * i]);
    sts_128(row + uint32_t(i * 8 * 128) + c1, o[2 * i + 1]);
  }
}

// Softmax of row r's 16 columns (S^T at s_col, this warp's quadrant) over the page's keys: P^T into
// the group's MN-major P image ([key][16 heads] bytes) and the FP32 partial maxima / sums per
// quadrant. S^T is read as four 16-lane x 8-column fragments: thread T = 4 u + t holds keys 32 quad
// + u + 8 i (i = 0..3) of heads 2 t, 2 t + 1, 8 + 2 t, 9 + 2 t, so each column reduces over the
// thread's four keys first and over the eight threads of equal t with three butterfly levels (four
// shuffles per reduction instead of sixteen; the biases come from shared memory).
__device__ __forceinline__ void softmax_group_row(uint8_t *pimg, float *pmax, float *psum,
                                                  uint32_t s_col, int valid, float c, int group,
                                                  int quad, int lane, uint32_t pready_bar) {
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
  const auto fadd_op = [](float a, float b) { return __fadd_rn(a, b); };
  const int hmine = 8 * int(b4) + 2 * t + int(b3);
  float x[4];
#pragma unroll
  for (int j = 0; j < 4; ++j)
    x[j] = fmaxf(fmaxf(s[0][j], s[1][j]), fmaxf(s[2][j], s[3][j]));
  const float wmax = reduce(x, fmax_op);
  if ((lane & 4) == 0)
    pmax[quad * kHeads + hmine] = wmax;
  group_sync(group);
  // The four heads' maxima over the group's 128 keys (two 8-byte loads per quadrant) and their
  // biases.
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
    for (int j = 0; j < 4; ++j)
      bias[j] = __fmaf_rn(m[j], -c, 8.807354922057604f);
  }
  // The exponents' arguments two heads per packed FMA (bitwise the scalar fma.rn of each lane).
  float e[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; j += 2) {
      float a0, a1;
      fma2_rn(a0, a1, s[i][j], s[i][j + 1], c, c, bias[j], bias[j + 1]);
      e[i][j] = ex2_approx(a0);
      e[i][j + 1] = ex2_approx(a1);
    }
  // P of key 32 quad + u + 8 i: heads 2t, 2t + 1 at byte 2t, heads 8 + 2t, 9 + 2t at byte 8 + 2t of
  // its 16-byte row.
  const uint32_t prow = smem_u32(pimg) + uint32_t(32 * quad + u) * 16u + uint32_t(2 * t);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    asm volatile("st.shared.u16 [%0], %1;" ::"r"(prow + uint32_t(128 * i)),
                 "h"(f32x2_to_e4m3x2(e[i][0], e[i][1]))
                 : "memory");
    asm volatile("st.shared.u16 [%0], %1;" ::"r"(prow + uint32_t(128 * i) + 8u),
                 "h"(f32x2_to_e4m3x2(e[i][2], e[i][3]))
                 : "memory");
  }
  // P to the PV product (async proxy) before the sums, which only the merge reads; S^T read (the
  // next QK product follows this warp's next arrival).
  fence_proxy_async_shared();
  tc_fence_before();
  __syncwarp();
  if (lane == 0)
    mbar_arrive(pready_bar);
#pragma unroll
  for (int j = 0; j < 4; j += 2) {
    float u0, u1, v0, v1;
    add2_rn(u0, u1, e[0][j], e[0][j + 1], e[1][j], e[1][j + 1]);
    add2_rn(v0, v1, e[2][j], e[2][j + 1], e[3][j], e[3][j + 1]);
    add2_rn(x[j], x[j + 1], u0, u1, v0, v1);
  }
  const float wsum = reduce(x, fadd_op);
  if ((lane & 4) == 0)
    psum[quad * kHeads + hmine] = wsum;
}

// One worker group over its slots j = group, group + 4, .. < count (software-pipelined): while
// PV(j) runs, the keys of slot j + 4 are decoded; its values are decoded once PV(j) has read the V
// image. The products are issued by the CTA's issue thread (issue_row_mma): the group's four warps
// arrive on kready_bar once a slot's keys are in the operand (QK, committed to qk_bar) and on
// pready_bar once its P image is written (PV, committed to pv_bar). prior: the group's slots of
// earlier runs in this call (an owner's second row: the primary row's): the barriers' phases
// continue from there.
__host__ __device__ constexpr int group_slots(int count, int group) {
  return count > group ? (count - group + kGroups - 1) / kGroups : 0;
}
// The pv barrier phase of a group's last PV product of a row (prior: the group's slots of earlier
// rows; the group has group_slots(count, group) > 0 slots in this row).
__host__ __device__ constexpr uint32_t last_pv_parity(int count, int group, int prior) {
  return uint32_t(prior + group_slots(count, group) - 1) & 1u;
}
template <bool kDiag>
__device__ __forceinline__ void
run_row_items(const Params &p, const Deadline<kDiag> &dl, const AttnRing &ring, uint8_t *scratch,
              uint32_t tmem, const int *logical, int count, int kv, int r, uint32_t item0,
              uint32_t qk_bar, uint32_t pv_bar, uint32_t kready_bar, uint32_t pready_bar, int group,
              int quad, int lane, int prior) {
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
  uint32_t qk_phase = uint32_t(prior) & 1u, pv_phase = uint32_t(prior) & 1u;
  // A slot's keys into the operand (its previous QK product and every read of S^T are complete),
  // then this warp's arrival for the QK product.
  auto keys = [&](uint32_t slot) {
    score::decode_page(slot + kKvKData, gtid, kop + quadrant);
    tc_fence_before();
    __syncwarp();
    if (lane == 0)
      mbar_arrive(kready_bar);
  };
  // The group's first slot is loaded by a leading pass of the loop (j = group - kGroups: no product
  // of its own to wait for), so the key / value decodes exist once in the code (fetched once per
  // call instead of twice).
#pragma unroll 1
  for (j = group - kGroups; j < count; j += kGroups) {
    const int jn = j + kGroups;
    const bool next = jn < count, own = j >= 0;
    if (own) {
      mbar_wait<kDiag>(p, dl, 0x770u + uint32_t(group), qk_bar, qk_phase);
      qk_phase ^= 1u;
      tc_fence_after();
      softmax_group_row(pimg, part + kRowPartSlot * j,
                        part + kRowPartSlot * j + kGroupWarps * kHeads, s_col,
                        score::valid_tokens(kv, r, logical[j]), c, group, quad, lane, pready_bar);
    }
    if (!next)
      break; // the group's last slot: its PV product is waited by the caller (see last_pv_parity)
    // The next slot while PV(j) runs: its keys into the operand (QK(j) is complete: the operand is
    // free) and its values into registers; then this warp has read the slot's raw rows and releases
    // it (each of the group's four warps arrives on the slot's empty barrier).
    const uint32_t nslot = ring_acquire<kDiag>(p, dl, ring, item0 + uint32_t(jn));
    tc_fence_after();
    keys(nslot);
    uint4 vals[8];
    decode_v_regs(nslot, quad, lane, vals);
    __syncwarp();
    if (lane == 0)
      ring_release(ring, item0 + uint32_t(jn));
    if (own) {
      mbar_wait<kDiag>(p, dl, 0x778u + uint32_t(group), pv_bar, pv_phase);
      pv_phase ^= 1u;
      tc_fence_after();
    }
    // (Split j's (m, l) are formed from its partials in merge_weights.) PV(j) is complete: the V
    // image (and the P image, rewritten by softmax(jn)) are free; softmax(jn)'s proxy fence orders
    // these stores before PV(jn).
    store_v_regs(vimg, quad, lane, vals);
  }
}

// The issue thread of a row CTA: the QK and PV products of every group's slots, in readiness order.
// Group g's slot n (j = g + 4 n): QK once its four warps decoded the keys (kready[g] phase n),
// committed to qk[g]; PV once they wrote P(j) (pready[g] phase n), committed to pv[g]. Per group
// the events alternate QK(n), PV(n), QK(n + 1), ..
template <bool kDiag>
__device__ __forceinline__ void
issue_row_mma(const Params &p, const Deadline<kDiag> &dl, uint32_t tmem, uint32_t scratch_u32,
              uint32_t q_tile, int count, uint32_t kready, uint32_t pready, uint32_t qk,
              uint32_t pv, const int *prefetch, int npre, const int (&prior)[kGroups]) {
  const uint64_t qd = sw128_desc(scratch_u32 + q_tile);
  // Per group, in registers: the barrier of its next event (kready: QK(n), pready: PV(n)), that
  // phase's parity and the event's slot j (>= count: the group is done), so that a poll sweep is a
  // phase test per group.
  uint32_t wbar[kGroups], wpar[kGroups];
  int jcur[kGroups];
  uint32_t pvnext = 0u; // bit g: group g's next event is PV(n)
  int ipre = 0;
  int left = 0;
  // The idle sweeps' L2 prefetches start once the row's first product was issued (its first page
  // landed): until then the row's first ring round of page copies has HBM to itself (prefetches
  // issued with them only delayed the pages the groups start on; the copies beyond the first round
  // are issued as the slots free up, after the groups' first pages).
  bool warm = npre == 0;
#pragma unroll
  for (int g = 0; g < kGroups; ++g) {
    wbar[g] = kready + 8u * uint32_t(g);
    wpar[g] = uint32_t(prior[g]) & 1u;
    jcur[g] = g;
    left += g < count ? 2 * ((count - g + kGroups - 1) / kGroups) : 0;
  }
  while (left > 0) {
    bool issued = false;
#pragma unroll
    for (int g = 0; g < kGroups; ++g) {
      if (jcur[g] >= count || !mbar_test(wbar[g], wpar[g]))
        continue;
      const int j = jcur[g];
      const bool is_pv = (pvnext >> g) & 1u;
      issued = true;
      tc_fence_after();
      const uint32_t gcols = tmem + kTmemRowGroup + kTmemGroupStride * uint32_t(g);
      if (!is_pv) {
#pragma unroll
        for (int k = 0; k < kHeadDim / 32; ++k)
          mma_f8_ts<kHeads>(gcols + 32u, gcols + uint32_t(8 * k), qd + uint64_t(2 * k), k != 0);
        tc_commit(qk + 8u * uint32_t(g));
        wbar[g] = pready + 8u * uint32_t(g); // PV(n) next, the same phase
        pvnext |= 1u << g;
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
        wbar[g] = kready + 8u * uint32_t(g); // QK(n + 1) next, the next phase
        wpar[g] ^= 1u;
        jcur[g] = j + kGroups;
        pvnext &= ~(1u << g);
      }
      --left;
    }
    warm = warm || issued;
    // Nothing ready: the next page of the selection beyond the first ring round into L2 (ahead of
    // the producer's copies), in slot order.
    if (!issued) {
      if (warm && ipre < npre) {
        if (prefetch[ipre] >= 0)
          score::prefetch_kv_page(p, prefetch[ipre]);
        ++ipre;
      } else {
        __nanosleep(
            16); // nothing to issue: a short back-off instead of a tight poll (see issue_score)
      }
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

// ---- COMBINE (local): the row's 16 splits merged in split order (the arithmetic of the
// split-record COMBINE: M = max of the valid splits' m (l > 0), w = exp2(c (m - M)), L = sum l w, O
// = sum BF16(O_s scale_v) w, then O / L as MXFP8). All 512 worker threads; every PV product is
// complete and visible (caller: tc_fence_before, worker barrier, tc_fence_after). Warp w: heads 4
// (w / 4) .. + 3, dims 32 (w % 4) + lane. The warp's split columns are read from tensor memory 8
// splits per round trip (unconditional loads: columns past count are allocated tensor memory whose
// values are never used), rounded to the BF16 partials and summed in FP32 with the weights that
// merge_weights wrote before the caller's worker barrier. The weights and 1 / L from the splits'
// softmax partials (every slot's partials written: caller's worker barrier); the last PV products
// may still run. Thread t < 256 = (head t / 16, slot t % 16); a half-warp holds one head's 16
// slots.
__device__ __forceinline__ void merge_weights(const Params &p, uint8_t *scratch, int count, int tid,
                                              int lane) {
  const float c = p.softmax_log2_scale;
  const float *part = reinterpret_cast<const float *>(scratch + kRowPart);
  float *wts = reinterpret_cast<float *>(scratch + kRowW);
  float *inv_l = reinterpret_cast<float *>(scratch + kRowInvL);
  if (tid < kHeads * kTopK) {
    const int h = tid / kTopK, s = tid % kTopK;
    // Split s's (m, l) of head h: the maximum over the four quadrants' partial maxima, the
    // quadrants' partial sums added in quadrant order.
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
    const int base = lane & ~(kTopK - 1);
    // L in split order: one FMA chain over the half-warp's splits (four splits' (w, l) shuffles per
    // step: the weights are formed while the last PV products run, cold in the instruction cache).
    float L = 0.f;
#pragma unroll 4
    for (int k = 0; k < kTopK; ++k) {
      const float wk = __shfl_sync(0xffffffffu, w_mine, base + k),
                  lk = __shfl_sync(0xffffffffu, l_mine, base + k);
      if (lk > 0.f)
        L = __fmaf_rn(lk, wk, L);
    }
    if (s == 0)
      inv_l[h] = L > 0.f ? __frcp_rn(L) : 0.f;
  }
}
// The accumulation and the MXFP8 output once every PV product is complete and visible and the
// weights are written (caller: tc_fence_before, worker barrier, tc_fence_after).
__device__ __forceinline__ void merge_accumulate(const Params &p, uint8_t *scratch, uint32_t tmem,
                                                 int row, int count, int warp, int lane) {
  const float vs = p.v_out_scale;
  const float *wts = reinterpret_cast<const float *>(scratch + kRowW);
  const float *inv_l = reinterpret_cast<const float *>(scratch + kRowInvL);
  const int h0 = 4 * (warp / kGroupWarps), quad = warp % kGroupWarps, dim = 32 * quad + lane;
  const uint32_t ocol = tmem + kTmemRowO + uint32_t(h0) + (uint32_t(32 * quad) << 16);
  // (The merge runs once per row and call, cold in the instruction cache: its accumulation loop is
  // rolled, so the code fetched from L2 is a few dozen instructions per batch instead of 16
  // unrolled copies.)
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  // Splits in order, eight per tensor-memory round trip: BF16(O_s s_v) of heads h0, h0 + 1 (word 0)
  // and h0 + 2, h0 + 3 (word 1), one packed RN conversion per pair, times the split's weights.
  // Every valid split has l > 0 (its maximum key has P = 448) and the splits past count are not
  // accumulated, so the weight alone selects (w = 0 for l <= 0 adds +-0 to an accumulator that is
  // never -0): no per-element predicate. (Columns past count are allocated tensor memory whose
  // values are never used.)
  constexpr int kMergeBatch = 8;
  static_assert(kTopK % kMergeBatch == 0, "whole batches of split columns");
#pragma unroll 1
  for (int s0 = 0; s0 < count; s0 += kMergeBatch) {
    uint32_t v[kMergeBatch][4];
#pragma unroll
    for (int k = 0; k < kMergeBatch; ++k)
      tmem_ld4_nowait(ocol + uint32_t(kHeads * (s0 + k)), v[k]);
    tmem_wait_ld();
#pragma unroll
    for (int k = 0; k < kMergeBatch; ++k) {
      if (s0 + k < count) {
        // Two heads per packed multiply / FMA (each lane bitwise the scalar fmul.rn / fma.rn).
        float m0, m1, m2, m3;
        mul2_rn(m0, m1, __uint_as_float(v[k][0]), __uint_as_float(v[k][1]), vs, vs);
        mul2_rn(m2, m3, __uint_as_float(v[k][2]), __uint_as_float(v[k][3]), vs, vs);
        const uint32_t pk0 = f32x2_to_bf16x2_rn(m0, m1), pk1 = f32x2_to_bf16x2_rn(m2, m3);
        const float4 w4 = *reinterpret_cast<const float4 *>(wts + (s0 + k) * kHeads +
                                                            h0); // 16-byte broadcast load
        fma2_rn(acc[0], acc[1], bf16_lo(pk0), bf16_hi(pk0), w4.x, w4.y, acc[0], acc[1]);
        fma2_rn(acc[2], acc[3], bf16_lo(pk1), bf16_hi(pk1), w4.z, w4.w, acc[2], acc[3]);
      }
    }
  }
  const float4 il = *reinterpret_cast<const float4 *>(inv_l + h0);
  float o[4];
  mul2_rn(o[0], o[1], acc[0], acc[1], il.x, il.y);
  mul2_rn(o[2], o[3], acc[2], acc[3], il.z, il.w);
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
    p.o_out[(size_t(row) * kHeads + h0 + i) * kHeadDim + dim] =
        uint8_t(f32x2_to_e4m3x2(__fmul_rn(o[i], inv_i), 0.f) & 0xffu);
  }
  if ((lane & 7) == 0)
    p.o_sf_out[size_t(row / kTileM) * (kHeads * kSfAtomBytes) + (h0 + (lane >> 3)) * kSfAtomBytes +
               sf_atom_offset(row % kTileM, quad)] = uint8_t(code);
}

} // namespace mega_attention_b17_32_long::MEGA_ATTENTION_NS::attn
