/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// NORM, the tensor-core projection (one (head tile, K split) item per CTA) and the head finishers.
#pragma once

#include "../common/math.cuh"
#include "../common/pipe.cuh"
#include "../common/tc_mma.cuh"

namespace attention_b17_24::ATTENTION_NS::proj {

// ---- NORM ---------------------------------------------------------------------------
// The RMS statistic in the mega kernel's FP32 order (256 consumer threads, 3 vectors of 8 each,
// warp sums, the 8 warps in order), then the slice's MXFP8 quantization by the worker threads (4
// per K32 group, 8 values each): E4M3 bytes into the arena activation [token][6144] (read by TMA)
// and UE8M0 scales into the per-K128-block 128x4 atoms; the CTA then arrives on XqReady.
constexpr uint32_t kSumsq = 0;  // f32 [8]
// The token's global loads (the row for the RMS statistic and the values / gammas), issued before the CTA's setup
// barrier (first token) so that their latency overlaps the setup (epoch read, barrier init, TMEM alloc).
struct NormLoads {
  uint4 v[kHidden / 8 / kConsumerThreads];
  uint4 xv[kNormPasses], gv[kNormPasses];  // pass j: K32 group (tid / 4) + 128 j of the token
};
__device__ __forceinline__ void norm_load(const Params &p, int token, int tid, NormLoads &l) {
  constexpr int kPer = kHidden / 8 / kConsumerThreads;  // 3
  if (tid < kConsumerThreads) {
    const uint4 *row = reinterpret_cast<const uint4 *>(p.layer_input + size_t(token) * kHidden);
#pragma unroll
    for (int i = 0; i < kPer; ++i) l.v[i] = ldg_na_128(row + tid + i * kConsumerThreads);
  }
  const int part = tid & 3;
#pragma unroll
  for (int j = 0; j < kNormPasses; ++j) {
    const int group = (tid >> 2) + kNormGroupsPerPass * j;
    l.xv[j] = make_uint4(0u, 0u, 0u, 0u);
    l.gv[j] = make_uint4(0u, 0u, 0u, 0u);
    if (group < kNormSliceK / 32) {
      const int k = group * 32 + part * 8;
      // A statistic thread already holds pass j's values (norm_values): only the other threads load them.
      if (tid >= kConsumerThreads) l.xv[j] = ldg_na_128(p.layer_input + size_t(token) * kHidden + k);
      l.gv[j] = ldg_na_128(p.input_norm + k);
    }
  }
}
// Pass j's 8 values of a thread: K32 group (tid / 4) + 128 j, k = 32 group + 8 (tid % 4) = 8 (tid + 512 j), i.e. vector
// tid + 512 j of the token, which a statistic thread (tid < 256) holds as its vector 2 j (vector tid + 256 i).
__device__ __forceinline__ uint4 norm_values(const NormLoads &l, int tid, int j) {
  static_assert(kNormPasses == 2 && kNormGroupsPerPass * 4 == 2 * kConsumerThreads && kHidden / 8 / kConsumerThreads == 3,
                "pass j's vector of a statistic thread is its statistic vector 2 j");
  return tid < kConsumerThreads ? l.v[2 * j] : l.xv[j];
}
// One K32 group of a token (this thread's 8 values; four threads per group): y = BF16(x r (1 + g)) with each FP32 step
// rounded as the scalar form (paired f32x2 operations: each lane is the scalar IEEE result), the group's UE8M0 code and
// the E4M3 values y / 2^(code - 127), stored with the code into the activation image and its scale atoms.
__device__ __forceinline__ void norm_group(const Params &p, int token, int k, int part, float r, uint4 xv, uint4 gv) {
  const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w}, gw[4] = {gv.x, gv.y, gv.z, gv.w};
  float y[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float t0, t1, u0, u1;
    mul2_rn(t0, t1, bf16_lo(xw[i]), bf16_hi(xw[i]), r, r);
    add2_rn(u0, u1, 1.f, 1.f, bf16_lo(gw[i]), bf16_hi(gw[i]));
    mul2_rn(t0, t1, t0, t1, u0, u1);
    const uint32_t yb = f32x2_to_bf16x2_rn(t0, t1);
    y[2 * i] = bf16_lo(yb);
    y[2 * i + 1] = bf16_hi(yb);
  }
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(y[i]));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
  const uint32_t code = ue8m0_code_of_bf16_amax(amax);
  const float inv = ue8m0_inverse(code);
  float z[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) mul2_rn(z[2 * i], z[2 * i + 1], y[2 * i], y[2 * i + 1], inv, inv);
  *reinterpret_cast<uint2 *>(p.arena + arena::kXq + size_t(token) * kHidden + k) =
      make_uint2(f32x4_to_e4m3x4(z[0], z[1], z[2], z[3]), f32x4_to_e4m3x4(z[4], z[5], z[6], z[7]));
  if (part == 0)
    p.arena[arena::kXqAtoms + size_t(k / kBlockK) * kActBlockAtomBytes + size_t(token / kTileM) * kSfAtomBytes +
            sf_atom_offset(token % kTileM, (k / 32) % 4)] = uint8_t(code);
}
// loads_done is set once every global load of the CTA's first token has landed (the producer then prefetches its
// weights) and to 2 once its last token is published (XqReady; the producer then streams its weights).
__device__ __forceinline__ void norm_token(const Params &p, uint8_t *scratch, int token, int tid, int warp, int lane,
                                           const NormLoads &l, volatile uint32_t *loads_done, bool last) {
  float *sumsq = reinterpret_cast<float *>(scratch + kSumsq);
  if (tid < kConsumerThreads) {
    constexpr int kPer = kHidden / 8 / kConsumerThreads;  // 3
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
      const uint32_t w[4] = {l.v[i].x, l.v[i].y, l.v[i].z, l.v[i].w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float lo = bf16_lo(w[j]), hi = bf16_hi(w[j]);
        acc = __fmaf_rn(lo, lo, acc);
        acc = __fmaf_rn(hi, hi, acc);
      }
    }
    acc = warp_sum(acc);
    if (lane == 0) sumsq[warp] = acc;
  }
  const int part = tid & 3;
  worker_sync();
  if (tid == 0 && *loads_done == 0u) *loads_done = 1u;
  float total = 0.f;
#pragma unroll
  for (int w = 0; w < kConsumerWarps; ++w) total = __fadd_rn(total, sumsq[w]);
  const float r = __frcp_rn(__fsqrt_rn(__fadd_rn(__fdiv_rn(total, float(kHidden)), p.input_eps)));
#pragma unroll
  for (int j = 0; j < kNormPasses; ++j) {
    const int group = (tid >> 2) + kNormGroupsPerPass * j;
    if (group >= kNormSliceK / 32) continue;
    const int k = group * 32 + part * 8;
    const uint4 xv = norm_values(l, tid, j), gv = l.gv[j];
    norm_group(p, token, k, part, r, xv, gv);
  }
  // PROJ reads the image through TMA and bulk copies: its producer orders them after its XqReady
  // acquire with a proxy fence, which the release / acquire chain carries back to these stores. (The barrier also
  // closes this token's reads of the sum scratch before a second token's writes.)
  worker_sync();
  if (tid == 0 && last) *loads_done = 2u;  // (non-mega: PROJ reads the image after the NORM stage's completion)
}

// ---- NORM of two tokens side by side (a CTA with two NORM tokens, B >= 19): token h on worker warps 8 h .. 8 h + 7
// (thread u = tid % 256 of the half). Each half forms its token's statistic exactly as norm_token (256 threads, 3
// vectors each, warp sums, its 8 warps in order: the same FP32 order) and quantizes its token's 192 K32 groups in 3
// passes of 64 groups (4 threads each); every load of both tokens is issued before the CTA's setup barrier.
constexpr int kNorm2Groups = kConsumerThreads / 4;  // K32 groups of a pass: 64
constexpr int kNorm2Passes = kHidden / 32 / kNorm2Groups;  // 3
static_assert(kNorm2Passes * kNorm2Groups * 32 == kHidden && 2 * kConsumerThreads == kWorkerThreads,
              "two halves of 256 threads cover two tokens");
struct Norm2Loads {
  // The statistic's vectors of the half's token: vector u + 256 i, which is also pass i's 8 values of K32 group
  // (u / 4) + 64 i (k = 32 group + 8 (u % 4) = 8 (u + 256 i)): the passes quantize these registers (no second load).
  uint4 v[kHidden / 8 / kConsumerThreads];
  uint4 gv[kNorm2Passes];  // pass j: the gammas of K32 group (u / 4) + 64 j
};
__device__ __forceinline__ void norm2_load(const Params &p, int token0, int token1, int tid, Norm2Loads &l) {
  constexpr int kPer = kHidden / 8 / kConsumerThreads;  // 3
  const int u = tid % kConsumerThreads, token = tid < kConsumerThreads ? token0 : token1;
  const uint4 *row = reinterpret_cast<const uint4 *>(p.layer_input + size_t(token) * kHidden);
#pragma unroll
  for (int i = 0; i < kPer; ++i) l.v[i] = ldg_na_128(row + u + i * kConsumerThreads);
  const int part = u & 3;
  static_assert(kNorm2Passes == kPer && 4 * kNorm2Groups == kConsumerThreads, "pass j's values are statistic vector j");
#pragma unroll
  for (int j = 0; j < kNorm2Passes; ++j) {
    const int k = ((u >> 2) + kNorm2Groups * j) * 32 + part * 8;
    l.gv[j] = ldg_na_128(p.input_norm + k);
  }
}
__device__ __forceinline__ void norm2_tokens(const Params &p, uint8_t *scratch, int token0, int token1, int tid,
                                             int warp, int lane, const Norm2Loads &l, volatile uint32_t *loads_done) {
  float *sumsq = reinterpret_cast<float *>(scratch + kSumsq);  // [2 halves][8 warps]
  const int half = tid < kConsumerThreads ? 0 : 1, u = tid % kConsumerThreads, token = half ? token1 : token0;
  {
    constexpr int kPer = kHidden / 8 / kConsumerThreads;  // 3
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
      const uint32_t w[4] = {l.v[i].x, l.v[i].y, l.v[i].z, l.v[i].w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float lo = bf16_lo(w[j]), hi = bf16_hi(w[j]);
        acc = __fmaf_rn(lo, lo, acc);
        acc = __fmaf_rn(hi, hi, acc);
      }
    }
    acc = warp_sum(acc);
    if (lane == 0) sumsq[warp] = acc;  // warp 8 half + w' of the half
  }
  const int part = u & 3;
  worker_sync();
  if (tid == 0 && *loads_done == 0u) *loads_done = 1u;
  float total = 0.f;
#pragma unroll
  for (int w = 0; w < kConsumerWarps; ++w) total = __fadd_rn(total, sumsq[kConsumerWarps * half + w]);
  const float r = __frcp_rn(__fsqrt_rn(__fadd_rn(__fdiv_rn(total, float(kHidden)), p.input_eps)));
#pragma unroll
  for (int j = 0; j < kNorm2Passes; ++j) {
    const int group = (u >> 2) + kNorm2Groups * j;
    const int k = group * 32 + part * 8;
    const uint4 xv = l.v[j], gv = l.gv[j];  // statistic vector j (see Norm2Loads)
    norm_group(p, token, k, part, r, xv, gv);
  }
  // (As norm_token: PROJ's producer orders its TMA reads after its XqReady acquire with a proxy fence.)
  worker_sync();
  if (tid == 0) *loads_done = 2u;  // (non-mega: PROJ reads the image after the NORM stage's completion)
}

// ---- PROJ ---------------------------------------------------------------------------
// Shared address of activation block b (kProjTmemW: the first kActRingBlocks in the ring's region, the rest in the
// scratch; else the stream buffer b % kActBufs).
__device__ __forceinline__ uint32_t act_block_addr(uint32_t ring_base, uint32_t scratch_u32, int b) {
  if constexpr (kProjTmemW)
    return b < kActRingBlocks ? ring_base + uint32_t(b) * kActBlockBytes
                              : scratch_u32 + kActImage + uint32_t(b - kActRingBlocks) * kActBlockBytes;
  else
    return scratch_u32 + kActImage + uint32_t(b % kActBufs) * kActBufBytes;
}
// kProjTmemW: the item's 8 weight blocks from the ring (ring items 0 .. 3, two blocks each) into tensor memory (A
// operands: lane = weight row, column c = K bytes 4c .. 4c + 3 of the block; as oproj::wo_to_tmem): warp w copies its
// lane quadrant of blocks w / 4 and w / 4 + 4, undoing the TMA's 128B swizzle. Every worker thread; the caller orders
// the stores before the products (tensor-core fences around the worker barrier) and releases the ring items.
template <bool kDiag>
__device__ __forceinline__ void w_to_tmem(const Params &p, const Deadline<kDiag> &dl, const Ring &ring, uint32_t tmem,
                                          int warp, int lane) {
  const int quad = warp % kGroupWarps, row = 32 * quad + lane;
#pragma unroll 1
  for (int j = 0; j < kItemBlocks / kGroups; ++j) {
    const int b = warp / kGroupWarps + kGroups * j;
    const uint32_t item = uint32_t(b / kBlocksPerSlot);
    const uint32_t src = ring_acquire<kDiag>(p, dl, ring, item) + uint32_t(b % kBlocksPerSlot) * kBlockBytes +
                         uint32_t(row) * 128u;
    uint32_t v[32];
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const uint4 x = lds_128(src + (uint32_t(c ^ (row & 7)) << 4));
      v[4 * c] = x.x;
      v[4 * c + 1] = x.y;
      v[4 * c + 2] = x.z;
      v[4 * c + 3] = x.w;
    }
    tmem_st32(tmem + kTmemProjW + 32u * uint32_t(b) + (uint32_t(32 * quad) << 16), v);
  }
  tmem_wait_st();
}
// One issuing thread (worker warp 0): the item's weight scale atoms and the activation's scale atoms into tensor
// memory, then per K128 block (two per ring slot) 4 x K32 block-scaled MMAs (A: the weight block in the ring, B: the
// block's activation buffer, N = kTokens) into the kTokens accumulator columns, in block order (one FP32 accumulation
// chain). The activation streams through kActBufs buffers (block b in buffer b % kActBufs, act_full[b % kActBufs]
// phase b / kActBufs); act_free[b % kActBufs] commits once block b's products read it, a ring slot's empty barrier
// once both of its blocks were read, then acc_bar. kProjTmemW: A is the weight block in tensor memory (the workers
// moved it there) and every activation block has its own buffer and barrier (act_full[b]); only acc_bar commits.
template <bool kDiag>
__device__ __forceinline__ void issue_proj(const Params &p, const Deadline<kDiag> &dl, const Ring &ring, uint32_t tmem,
                                           uint32_t scratch_u32, const ProjItem &it, uint32_t act_full,
                                           uint32_t act_free, uint32_t sfa_full, uint32_t acc_bar, uint32_t item0) {
  const uint32_t sfa = tmem + kTmemProjSfa, sfb = tmem + kTmemProjSfb;
  // The weight scale atoms go to tensor memory before the activation is waited for: they landed long before it, so
  // only the activation's scale copies stay ahead of the MMAs.
  mbar_wait_lane<kDiag>(p, dl, 0x710u, sfa_full, 0u);
  tc_fence_after();
  for (int b = 0; b < it.blocks; ++b)
    tc_copy_sf(sfa + 4u * uint32_t(b), scratch_u32 + kWeightScale + uint32_t(b) * kSfAtomBytes);
  mbar_wait_lane<kDiag>(p, dl, 0x711u, act_full, 0u);  // block 0 with every scale atom
  tc_fence_after();
  for (int b = 0; b < it.blocks; ++b)
    for (int t = 0; t < kTokenTiles; ++t)
      tc_copy_sf(sfb + kTmemSfbBlockCols * uint32_t(b) + 4u * uint32_t(t),
                 scratch_u32 + kActScale + uint32_t(b) * kActBlockAtomBytes + uint32_t(t) * kSfAtomBytes);
  const uint32_t d = tmem + kTmemProjAcc;
  if constexpr (kProjTmemW) {
    // The weight blocks are in tensor memory (moved by the workers before this thread was reached); every activation
    // block has its own buffer and barrier (act_full[b], one phase), block 0's with every scale atom.
#pragma unroll 1
    for (int b = 0; b < it.blocks; ++b) {
      if (b > 0) mbar_wait_lane<kDiag>(p, dl, 0x713u, act_full + 8u * uint32_t(b), 0u);
      tc_fence_after();
      const uint64_t x = sw128_desc(act_block_addr(ring.base, scratch_u32, b));
#pragma unroll
      for (int k = 0; k < 4; ++k)
        mma_mxf8_ta<kTokens>(d, tmem + kTmemProjW + 32u * uint32_t(b) + 8u * uint32_t(k), x + 2 * k,
                             sfa + 4u * uint32_t(b), sfb + kTmemSfbBlockCols * uint32_t(b), (b | k) != 0, uint32_t(k));
    }
    tc_commit(acc_bar);
    return;
  }
#pragma unroll 1
  for (int b = 0; b < it.blocks; ++b) {
    const uint32_t item = item0 + uint32_t(b / kBlocksPerSlot), buf = uint32_t(b % kActBufs);
    if (b % kBlocksPerSlot == 0) mbar_wait_lane<kDiag>(p, dl, 0x100u | (item & 0xffu), ring.full_bar(item), Ring::phase(item));
    if (b > 0) mbar_wait_lane<kDiag>(p, dl, 0x713u, act_full + 8u * buf, uint32_t(b / kActBufs) & 1u);
    if (b == it.blocks - 1) trace_here<kDiag>(p, 15);  // diagnostics: PROJ last activation block landed
    tc_fence_after();
    const uint64_t a = sw128_desc(ring.slot(item) + uint32_t(b % kBlocksPerSlot) * kBlockBytes);
    const uint64_t x = sw128_desc(scratch_u32 + kActImage + buf * kActBlockBytes);
#pragma unroll
    for (int k = 0; k < 4; ++k)
      mma_mxf8<kTokens>(d, a + 2 * k, x + 2 * k, sfa + 4u * uint32_t(b), sfb + kTmemSfbBlockCols * uint32_t(b),
                        (b | k) != 0, uint32_t(k));
    tc_commit(act_free + 8u * buf);
    if (b % kBlocksPerSlot == kBlocksPerSlot - 1) tc_commit(ring.empty_bar(item));
  }
  tc_commit(acc_bar);
}
// Two-pass PROJ (kProjTwoPass), the issuing thread (worker warp 0, after the weights moved into tensor memory): the
// weight scale atoms, then token tile 1 (its activation and every scale atom landed together: act_full[blocks]): its
// scale atoms into the window, 8 K blocks x 4 K32 block-scaled MMAs (A: the weight block in tensor memory, B: the
// scratch block, N = T - 128) into accumulator columns 128.., committed to acc1_bar; once those products are complete
// (they read the window), tile 0's scale atoms into the window and its 8 K blocks (B: the ring's region, block b on
// act_full[b], N = 128) into columns 0..127, committed to acc_bar. Per token one FP32 accumulation chain in K block order.
template <bool kDiag>
__device__ __forceinline__ void issue_proj2(const Params &p, const Deadline<kDiag> &dl, uint32_t tmem,
                                            uint32_t scratch_u32, uint32_t ring_base, const ProjItem &it,
                                            uint32_t act_full, uint32_t sfa_full, uint32_t acc1_bar, uint32_t acc_bar) {
  if constexpr (kProjTwoPass) {
    const uint32_t sfa = tmem + kTmemProjSfa, sfb = tmem + kTmemP2Sfb, d = tmem + kTmemP2Acc;
    mbar_wait_lane<kDiag>(p, dl, 0x710u, sfa_full, 0u);
    tc_fence_after();
    for (int b = 0; b < it.blocks; ++b)
      tc_copy_sf(sfa + 4u * uint32_t(b), scratch_u32 + kWeightScale + uint32_t(b) * kSfAtomBytes);
    mbar_wait_lane<kDiag>(p, dl, 0x711u, act_full + 8u * uint32_t(kItemBlocks), 0u);
    tc_fence_after();
    for (int b = 0; b < it.blocks; ++b)
      tc_copy_sf(sfb + 4u * uint32_t(b), scratch_u32 + kActScale + uint32_t(b) * kActBlockAtomBytes + kSfAtomBytes);
#pragma unroll 1
    for (int b = 0; b < it.blocks; ++b) {
      const uint64_t x = sw128_desc(scratch_u32 + kActImage + uint32_t(b) * kActBufBytes);
#pragma unroll
      for (int k = 0; k < 4; ++k)
        mma_mxf8_ta<kTile1Tokens>(d + uint32_t(kTileM), tmem + kTmemProjW + 32u * uint32_t(b) + 8u * uint32_t(k),
                                  x + 2 * k, sfa + 4u * uint32_t(b), sfb + 4u * uint32_t(b), (b | k) != 0, uint32_t(k));
    }
    tc_commit(acc1_bar);
    mbar_wait_lane<kDiag>(p, dl, 0x715u, acc1_bar, 0u);  // tile 1's products read the window: complete before it changes
    tc_fence_after();
    for (int b = 0; b < it.blocks; ++b)
      tc_copy_sf(sfb + 4u * uint32_t(b), scratch_u32 + kActScale + uint32_t(b) * kActBlockAtomBytes);
#pragma unroll 1
    for (int b = 0; b < it.blocks; ++b) {
      mbar_wait_lane<kDiag>(p, dl, 0x713u, act_full + 8u * uint32_t(b), 0u);
      if (b == it.blocks - 1) trace_here<kDiag>(p, 15);  // diagnostics: tile 0's last activation block landed
      tc_fence_after();
      const uint64_t x = sw128_desc(ring_base + uint32_t(b) * kTile0BlockBytes);
#pragma unroll
      for (int k = 0; k < 4; ++k)
        mma_mxf8_ta<kTileM>(d, tmem + kTmemProjW + 32u * uint32_t(b) + 8u * uint32_t(k), x + 2 * k,
                            sfa + 4u * uint32_t(b), sfb + 4u * uint32_t(b), (b | k) != 0, uint32_t(k));
    }
    tc_commit(acc_bar);
  }
}
// The item's issuing thread on worker warp 0 (one elected lane), then every worker thread waits for the accumulator.
template <bool kDiag>
__device__ __forceinline__ void run_proj(const Params &p, const Deadline<kDiag> &dl, const Ring &ring, uint32_t tmem,
                                         uint32_t scratch_u32, const ProjItem &it, uint32_t act_full,
                                         uint32_t act_free, uint32_t sfa_full, uint32_t acc_bar, uint32_t item0,
                                         int warp, int lane) {
  if (warp == 0 && lane == 0)
    issue_proj<kDiag>(p, dl, ring, tmem, scratch_u32, it, act_full, act_free, sfa_full, acc_bar, item0);
  __syncwarp();
  mbar_wait<kDiag>(p, dl, 0x712u, acc_bar, 0u);
  tc_fence_after();
}
// Partials of (head, K split): FP32 [token][row].
__device__ __forceinline__ float *part_ptr(const Params &p, int head, int split) {
  return reinterpret_cast<float *>(p.arena + arena::kPartRec) + (size_t(head) * kMaxSplits + split) * (size_t(kTokens) * kTileM);
}
// The accumulator (lane = weight row, column = token) as untagged FP32 partials of head it.head (the caller releases
// the head's partial counter after a worker barrier). Worker warp w reads the lanes of quadrant w % 4; groups take the
// 8-token column chunks round robin, four chunks per pass, all in flight before one wait. Each warp store covers 128
// contiguous bytes (32 rows of one token).
constexpr int kTokenChunks = kTokens / 8;                                         // 17 .. 32
constexpr int kPartPasses = (kTokenChunks + 4 * kGroups - 1) / (4 * kGroups);  // 2
__device__ __forceinline__ void store_partials(const Params &p, uint32_t tmem, const ProjItem &it, int warp, int lane) {
  const int quad = warp % kGroupWarps, row = 32 * quad + lane, group = warp / kGroupWarps;
  float *base = part_ptr(p, it.head, it.split);
  const uint32_t col = tmem + kTmemProjAcc + (uint32_t(32 * quad) << 16);
#pragma unroll 1
  for (int pass = 0; pass < kPartPasses; ++pass) {
    uint32_t v[4][8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c = group + kGroups * (4 * pass + j);
      if (c < kTokenChunks) tmem_ld8_nowait(col + uint32_t(8 * c), v[j]);
    }
    tmem_wait_ld();
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c = group + kGroups * (4 * pass + j);
      if (c < kTokenChunks) {
#pragma unroll
        for (int i = 0; i < 8; ++i) base[size_t(8 * c + i) * kTileM + row] = __uint_as_float(v[j][i]);
      }
    }
  }
}

// Chunks [c_begin, c_end) of the accumulator (8 tokens each) on the warps of ng worker groups: this warp (lane
// quadrant quad of group g < ng) takes chunks c_begin + g, c_begin + g + ng, .., four per pass, all loads in flight before
// one wait. The same stores as store_partials.
__device__ __forceinline__ void store_partials_chunks(const Params &p, uint32_t tmem, const ProjItem &it, int quad,
                                                      int lane, int g, int ng, int c_begin, int c_end) {
  const int row = 32 * quad + lane;
  float *base = part_ptr(p, it.head, it.split);
  const uint32_t col = tmem + (kProjTwoPass ? kTmemP2Acc : kTmemProjAcc) + (uint32_t(32 * quad) << 16);
#pragma unroll 1
  for (int c0 = c_begin + g; c0 < c_end; c0 += 4 * ng) {
    uint32_t v[4][8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c = c0 + ng * j;
      if (c < c_end) tmem_ld8_nowait(col + uint32_t(8 * c), v[j]);
    }
    tmem_wait_ld();
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c = c0 + ng * j;
      if (c < c_end) {
#pragma unroll
        for (int i = 0; i < 8; ++i) base[size_t(8 * c + i) * kTileM + row] = __uint_as_float(v[j][i]);
      }
    }
  }
}
// Worker groups 1..3 (named barrier 14): the first token tile's partials are stored.
__device__ __forceinline__ void tile0_sync() {
  asm volatile("bar.sync 14, %0;" ::"n"((kGroups - 1) * kGroupWarps * 32) : "memory");
}

// ---- QKFIN --------------------------------------------------------------------------
__device__ __forceinline__ void store_nvfp4_row(uint8_t *data, uint8_t *scale, int64_t data_stride,
                                                int64_t scale_stride, int64_t slot, int lane,
                                                const float (&v)[4], float global_scale) {
  const float inv_gs = __frcp_rn(global_scale);
  float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
  const float sf = __fdiv_rn(__fmul_rn(amax, inv_gs), 6.f);
  const uint32_t byte = f32x2_to_e4m3x2(sf, sf) & 0xffu;
  float q[4] = {0.f, 0.f, 0.f, 0.f};
  if (byte != 0u) {
    const float inv_rs = __frcp_rn(e4m3_to_f32(byte));
#pragma unroll
    for (int i = 0; i < 4; ++i) q[i] = __fmul_rn(__fmul_rn(v[i], inv_gs), inv_rs);
  }
  const uint16_t codes = f32x4_to_e2m1x4(q[0], q[1], q[2], q[3]);
  const int64_t page = slot / kPage, row = slot % kPage;
  *reinterpret_cast<uint16_t *>(data + page * data_stride + row * (kHeadDim / 2) + 2 * lane) = codes;
  if ((lane & 3) == 0) scale[page * scale_stride + row * (kHeadDim / 16) + lane / 4] = uint8_t(byte);
}

// Per-token inputs of the head finish that do not depend on the projection; loaded before the
// finisher polls its head's partials. Lane owns dims 4 lane .. 4 lane + 3.
struct FinInputs {
  float gamma[4], gamma1[4];  // the task's first / second head (K: k_norm)
  float cosv[4], sinv[4];  // NeoX RoPE of dims 0..63 (lanes < 16)
  int64_t slot;
};
__device__ __forceinline__ int norm_index(int head) {
  return head < kHeads ? 0 : (head == kHeadK ? 1 : (head == kHeadQi ? 2 : 3));
}
// The finisher's work over the 16 worker warps: warp w serves tokens 32 j + w + 16 i (i < kFinTokensPerWarp) of the
// task's request group j (warps past the group's tokens are idle).
__device__ __forceinline__ int fin_token(const FinishTask &task, int warp, int i) {
  return kFinGroupTokens * task.group + warp + kWorkerWarps * i;
}
__device__ __forceinline__ bool fin_active(const FinishTask &task, int warp, int i) {
  return warp + kWorkerWarps * i < group_tokens(task.group);
}
__device__ __forceinline__ void fin_prefetch(const Params &p, const FinishTask &task, int tok, int lane, FinInputs &in) {
  const int d0 = lane * 4;
  {
    const uint2 g = *reinterpret_cast<const uint2 *>(p.head_norm[norm_index(task.heads[0])] + d0);
    in.gamma[0] = bf16_lo(g.x);
    in.gamma[1] = bf16_hi(g.x);
    in.gamma[2] = bf16_lo(g.y);
    in.gamma[3] = bf16_hi(g.y);
  }
  if (task.heads[1] == kHeadK) {
    const uint2 g = *reinterpret_cast<const uint2 *>(p.head_norm[norm_index(kHeadK)] + d0);
    in.gamma1[0] = bf16_lo(g.x);
    in.gamma1[1] = bf16_hi(g.x);
    in.gamma1[2] = bf16_lo(g.y);
    in.gamma1[3] = bf16_hi(g.y);
  }
  in.slot = p.slot_mapping[tok];
  if (lane < 16) {
    const int64_t pos = p.positions[tok];
    const __nv_bfloat16 *cs = p.cos_sin + pos * kRotaryDim;
    const int base = (lane < 8 ? d0 : d0 - 32);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      in.cosv[i] = __bfloat162float(cs[base + i]);
      in.sinv[i] = __bfloat162float(cs[32 + base + i]);
    }
  }
}

// Head RMSNorm with (1 + g), then NeoX RoPE on dims 0..63 (lane l < 8 pairs with lane l + 8).
__device__ __forceinline__ void norm_rope(const Params &p, const float (&g)[4], const FinInputs &in, int lane,
                                          float (&v)[4]) {
  {
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) ss = __fmaf_rn(v[i], v[i], ss);
    ss = warp_sum(ss);
    const float inv = __frcp_rn(__fsqrt_rn(__fadd_rn(__fdiv_rn(ss, float(kHeadDim)), p.head_eps)));
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = __fmul_rn(__fmul_rn(v[i], inv), __fadd_rn(1.f, g[i]));
    // NeoX RoPE on dims 0..63: lane l < 8 pairs with lane l + 8.
    float partner[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) partner[i] = __shfl_xor_sync(0xffffffffu, v[i], 8);
    if (lane < 16) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float c = in.cosv[i], s = in.sinv[i];
        v[i] = lane < 8 ? __fsub_rn(__fmul_rn(v[i], c), __fmul_rn(partner[i], s))
                        : __fadd_rn(__fmul_rn(v[i], c), __fmul_rn(partner[i], s));
      }
    }
  }
}
// Head RMSNorm (not V), NeoX RoPE (not V), then E4M3 QI or an NVFP4 cache row.
__device__ __forceinline__ void finish_head(const Params &p, int head, const float (&g)[4],
                                            const FinInputs &in, int tok, int lane, float (&v)[4],
                                            uint32_t tag, bool fence = true) {
  const int d0 = lane * 4;
  if (head != kHeadV) norm_rope(p, g, in, lane, v);
  if (head < kHeads) {
    const uint32_t q = f32x4_to_e4m3x4(v[0], v[1], v[2], v[3]);
    const size_t off = (size_t(tok) * kHeads + head) * kHeadDim + d0;
    *reinterpret_cast<uint32_t *>(p.arena + arena::kQ8 + off) = q;
    *reinterpret_cast<uint32_t *>(p.q_out + off) = q;
    (void)tag;  // (non-mega: no tagged Q records; the later stages read kQ8)
  } else if (head == kHeadQi) {
    const uint32_t q = f32x4_to_e4m3x4(v[0], v[1], v[2], v[3]);
    const size_t off = size_t(tok) * kHeadDim + d0;
    *reinterpret_cast<uint32_t *>(p.arena + arena::kQi8 + off) = q;
    *reinterpret_cast<uint32_t *>(p.qi_out + off) = q;
    // (Non-mega: no tagged QI records; the SCORE stage reads the arena copy kQi8 after its stage wait.)
  } else {
    const int64_t slot = in.slot;
    if (slot >= 0) {
      if (head == kHeadK)
        store_nvfp4_row(p.k_data, p.k_scale, p.k_data_stride, p.k_scale_stride, slot, lane, v, p.k_global);
      else if (head == kHeadV)
        store_nvfp4_row(p.v_data, p.v_scale, p.v_data_stride, p.v_scale_stride, slot, lane, v, p.v_global);
      else
        store_nvfp4_row(p.ki_data, p.ki_scale, p.ki_data_stride, p.ki_scale_stride, slot, lane, v, p.ki_global);
      // Later TMA / bulk copies of later stage kernels read these rows through the async proxy (the caller may fence
      // once after several rows instead).
      if (fence) fence_proxy_async_global();
    }
  }
}

// A head's K-split partials of one token are dead once their single reader (this warp) summed them: their L2 lines are
// dropped without a write-back (discard.global.L2: 6 splits x 512 B = 24 lines of 128 B, one per lane), so the next
// HBM-bound stream does not carry them back to memory. The QI partials are excluded (a row CTA may read them as well).
// The caller's warp has consumed every lane's loads of these lines.
template <int kSplits>
__device__ __forceinline__ void discard_partials(const Params &p, int head, int tok, int lane) {
  static_assert(kSplits * 4 <= 32, "one line per lane");
  __syncwarp();
  if (head != kHeadQi && lane < kSplits * 4) {
    const float *line = part_ptr(p, head, lane / 4) + size_t(tok) * kTileM + 32 * (lane % 4);
    asm volatile("discard.global.L2 [%0], 128;" ::"l"(line) : "memory");
  }
}

// The 12 split partials of (head, token), rows d0 .. d0 + 3 of this lane: one 16-byte load per split, all in flight,
// once the PROJ stage is complete (stage_wait: the persistent kernel's PartReady acquire); summed in split order.
template <bool kDiag, int kSplits>
__device__ __forceinline__ void load_sum_partials(const Params &p, const Deadline<kDiag> &dl, int head, int tok,
                                                  uint64_t epoch, int tid, float (&v)[4]) {
  const int d0 = (tid & 31) * 4;
  (void)epoch;
  stage_wait();
  const float *src = part_ptr(p, head, 0) + size_t(tok) * kTileM + d0;
  uint4 r[kSplits];
#pragma unroll
  for (int s = 0; s < kSplits; ++s) r[s] = ld_cg_128(src + size_t(s) * (size_t(kTokens) * kTileM));
  v[0] = __uint_as_float(r[0].x);
  v[1] = __uint_as_float(r[0].y);
  v[2] = __uint_as_float(r[0].z);
  v[3] = __uint_as_float(r[0].w);
#pragma unroll
  for (int s = 1; s < kSplits; ++s) {
    v[0] = __fadd_rn(v[0], __uint_as_float(r[s].x));
    v[1] = __fadd_rn(v[1], __uint_as_float(r[s].y));
    v[2] = __fadd_rn(v[2], __uint_as_float(r[s].z));
    v[3] = __fadd_rn(v[3], __uint_as_float(r[s].w));
  }
  discard_partials<kSplits>(p, head, tok, tid & 31);
}

// Two tokens per finisher warp (B = 17): both tokens' split partials of a head in flight at once (the second token's L2
// round trip overlaps the first's), each token's then summed in split order as load_sum_partials does.
template <bool kDiag, int kSplits>
__device__ __forceinline__ void load_partials_tokens(const Params &p, const Deadline<kDiag> &dl, const FinishTask &task,
                                                     int head, int warp, uint64_t epoch, int tid,
                                                     uint4 (&r)[kFinTokensPerWarp][kSplits]) {
  const int d0 = (tid & 31) * 4;
  // (A request group's tokens lie in one token tile: kFinGroupTokens divides 128.)
  static_assert(!kProjTwoPass || kTileM % kFinGroupTokens == 0, "a finisher group lies in one token tile");
  (void)epoch;
  stage_wait();  // the PROJ stage's partials (the persistent kernel's PartReady acquire)
#pragma unroll
  for (int i = 0; i < kFinTokensPerWarp; ++i)
    if (fin_active(task, warp, i)) {
      const float *src = part_ptr(p, head, 0) + size_t(fin_token(task, warp, i)) * kTileM + d0;
#pragma unroll
      for (int s = 0; s < kSplits; ++s) r[i][s] = ld_cg_128(src + size_t(s) * (size_t(kTokens) * kTileM));
    }
}
template <int kSplits>
__device__ __forceinline__ void sum_partials(const uint4 (&r)[kSplits], float (&v)[4]) {
  v[0] = __uint_as_float(r[0].x);
  v[1] = __uint_as_float(r[0].y);
  v[2] = __uint_as_float(r[0].z);
  v[3] = __uint_as_float(r[0].w);
#pragma unroll
  for (int s = 1; s < kSplits; ++s) {
    v[0] = __fadd_rn(v[0], __uint_as_float(r[s].x));
    v[1] = __fadd_rn(v[1], __uint_as_float(r[s].y));
    v[2] = __fadd_rn(v[2], __uint_as_float(r[s].z));
    v[3] = __fadd_rn(v[3], __uint_as_float(r[s].w));
  }
}

// The finisher CTA of request group j (every worker thread calls): head 0 (QI or KI), then head 1 (K or V) of the
// group's tokens (warp w: tokens 32 j + w, 32 j + w + 16; warps past the group's tokens idle but join the barriers).
// The QI records are pushed out / the KI rows released (KiReady) once head 0 is finished, the K / V rows (KvReady)
// after head 1.
template <bool kDiag>
__device__ __forceinline__ void idx_finish(const Params &p, const Deadline<kDiag> &dl, const FinishTask &task,
                                           const FinInputs (&fin)[kFinTokensPerWarp], uint64_t epoch, uint32_t tag,
                                           int tid) {
  const int lane = tid & 31, warp = tid >> 5;
  float v[4];
  bool rows = false;  // this warp stored cache rows of the head: one proxy fence after them
  if constexpr (kFinTokensPerWarp == 2) {
    uint4 r[kFinTokensPerWarp][kIdxSplits];
    load_partials_tokens<kDiag, kIdxSplits>(p, dl, task, task.heads[0], warp, epoch, tid, r);
#pragma unroll
    for (int i = 0; i < kFinTokensPerWarp; ++i)
      if (fin_active(task, warp, i)) {
        sum_partials<kIdxSplits>(r[i], v);
        finish_head(p, task.heads[0], fin[i].gamma, fin[i], fin_token(task, warp, i), lane, v, tag, false);
        rows |= task.heads[0] != kHeadQi && fin[i].slot >= 0;
      }
    if (rows) fence_proxy_async_global();
  } else {
#pragma unroll 1
    for (int i = 0; i < kFinTokensPerWarp; ++i)
      if (fin_active(task, warp, i)) {
        const int tok = fin_token(task, warp, i);
        load_sum_partials<kDiag, kIdxSplits>(p, dl, task.heads[0], tok, epoch, tid, v);
        finish_head(p, task.heads[0], fin[i].gamma, fin[i], tok, lane, v, tag);
      }
  }
  worker_sync();  // (non-mega: the QI / KI rows are published by the FIN stage's completion)
  trace<kDiag>(p, 6, tid);
  if constexpr (kFinTokensPerWarp == 2) {
    uint4 r[kFinTokensPerWarp][kKvSplits];
    load_partials_tokens<kDiag, kKvSplits>(p, dl, task, task.heads[1], warp, epoch, tid, r);
    rows = false;
#pragma unroll
    for (int i = 0; i < kFinTokensPerWarp; ++i)
      if (fin_active(task, warp, i)) {
        sum_partials<kKvSplits>(r[i], v);
        finish_head(p, task.heads[1], fin[i].gamma1, fin[i], fin_token(task, warp, i), lane, v, tag, false);
        rows |= fin[i].slot >= 0;
      }
    if (rows) fence_proxy_async_global();
  } else {
#pragma unroll 1
    for (int i = 0; i < kFinTokensPerWarp; ++i)
      if (fin_active(task, warp, i)) {
        const int tok = fin_token(task, warp, i);
        load_sum_partials<kDiag, kKvSplits>(p, dl, task.heads[1], tok, epoch, tid, v);
        finish_head(p, task.heads[1], fin[i].gamma1, fin[i], tok, lane, v, tag);
      }
  }
  worker_sync();  // (non-mega: the K / V rows are published by the FIN stage's completion)
}

// Row CTA (row = token tok): the 16 Q heads of its token (warp w: head w): split partials summed in split order, head
// RMSNorm, NeoX RoPE, E4M3 -> q_out and the arena copy, and the row's Q tile [16 heads][128 B] (SW128) at q_stash
// for the CTA's ATTN (kStash), or tagged Q records for an overflow row's chunk CTAs (!kStash). The gamma and RoPE row
// are loaded before the partial counter is acquired.
// Free from the end of PROJ through SCORE and TOPK (see attn::copy_row_q): after SCORE's side KI buffers and TOPK's
// page table (score::kTopkTable .. + kMaxPages * 4 = 40960).
constexpr uint32_t kQStash = kKiSideEnd > 40960u ? kKiSideEnd : 40960u;
static_assert(kQStash % 1024 == 0 && kQStash + kHeads * kHeadDim <= kQiTile,
              "the Q stash lies between SCORE's KI side buffers and its QI tiles");
// Non-mega (B >= 19): a row CTA finishes every head of its token (and an overflow owner every head of its overflow
// token after it): warp w the token's Q head w, warps 0..3 also its QI / KI / K / V head (the persistent kernel's
// request-group finisher CTAs, two heads one after the other plus their own row, defined the FIN stage's end). Every
// input (gammas, the RoPE row, the slot) before the stage wait; both heads' split partials in flight at once, each
// summed in split order; the index head finished as idx_finish's finish_head does.
struct RowAllInputs {
  float qg[4], xg[4];      // q_norm gammas; the index head's gammas (V: unused)
  float cosv[4], sinv[4];  // NeoX RoPE of dims 0..63 (lanes < 16)
  int64_t slot;
};
__device__ __forceinline__ int row_index_head(int warp) {
  return warp == 0 ? kHeadQi : warp == 1 ? kHeadKi : warp == 2 ? kHeadK : kHeadV;
}
// gammas = false (an owner's second token): only the token's slot and RoPE row; the caller copies the gammas (the same
// for every token) from the first token's inputs right before that token is finished.
__device__ __forceinline__ void row_all_inputs(const Params &p, int tok, int warp, int lane, RowAllInputs &in,
                                               bool gammas = true) {
  const int d0 = lane * 4;
  if (gammas) {
    const uint2 g = *reinterpret_cast<const uint2 *>(p.head_norm[0] + d0);
    in.qg[0] = bf16_lo(g.x);
    in.qg[1] = bf16_hi(g.x);
    in.qg[2] = bf16_lo(g.y);
    in.qg[3] = bf16_hi(g.y);
  }
  if (gammas) in.xg[0] = in.xg[1] = in.xg[2] = in.xg[3] = 0.f;
  in.slot = -1;
  if (warp < 4) {
    if (gammas) {
      const uint2 g = *reinterpret_cast<const uint2 *>(p.head_norm[norm_index(row_index_head(warp))] + d0);
      in.xg[0] = bf16_lo(g.x);
      in.xg[1] = bf16_hi(g.x);
      in.xg[2] = bf16_lo(g.y);
      in.xg[3] = bf16_hi(g.y);
    }
    in.slot = p.slot_mapping[tok];
  }
  if (lane < 16) {
    const int64_t pos = p.positions[tok];
    const __nv_bfloat16 *cs = p.cos_sin + pos * kRotaryDim;
    const int base = (lane < 8 ? d0 : d0 - 32);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      in.cosv[i] = __bfloat162float(cs[base + i]);
      in.sinv[i] = __bfloat162float(cs[32 + base + i]);
    }
  }
}
// kStash = false: an overflow token (tok = kGrid + o): its Q heads also into the arena tile kOvQTile (the ATTN stage's
// run Q tile), as finish_row_q<kStash = false>.
template <bool kDiag, bool kStash>
__device__ __forceinline__ void finish_tok_all(const Params &p, const Deadline<kDiag> &dl, int tok, int tid,
                                               const RowAllInputs &in) {
  const int lane = tid & 31, warp = tid >> 5, d0 = lane * 4;
  const bool idx = warp < 4;
  const int qh = warp, xh = row_index_head(warp & 3);
  static_assert(kQSplits == kIdxSplits && kKvSplits == kQSplits, "every head has six K splits");
  stage_wait();  // the PROJ stage's partials
  const float *qsrc = part_ptr(p, qh, 0) + size_t(tok) * kTileM + d0;
  const float *xsrc = part_ptr(p, xh, 0) + size_t(tok) * kTileM + d0;
  uint4 rq[kQSplits], rx[kQSplits];
#pragma unroll
  for (int s = 0; s < kQSplits; ++s) {
    rq[s] = ld_cg_128(qsrc + size_t(s) * (size_t(kTokens) * kTileM));
    rx[s] = idx ? ld_cg_128(xsrc + size_t(s) * (size_t(kTokens) * kTileM)) : make_uint4(0u, 0u, 0u, 0u);
  }
  float v[4] = {__uint_as_float(rq[0].x), __uint_as_float(rq[0].y), __uint_as_float(rq[0].z), __uint_as_float(rq[0].w)};
  float x[4] = {__uint_as_float(rx[0].x), __uint_as_float(rx[0].y), __uint_as_float(rx[0].z), __uint_as_float(rx[0].w)};
#pragma unroll
  for (int s = 1; s < kQSplits; ++s) {
    v[0] = __fadd_rn(v[0], __uint_as_float(rq[s].x));
    v[1] = __fadd_rn(v[1], __uint_as_float(rq[s].y));
    v[2] = __fadd_rn(v[2], __uint_as_float(rq[s].z));
    v[3] = __fadd_rn(v[3], __uint_as_float(rq[s].w));
    x[0] = __fadd_rn(x[0], __uint_as_float(rx[s].x));
    x[1] = __fadd_rn(x[1], __uint_as_float(rx[s].y));
    x[2] = __fadd_rn(x[2], __uint_as_float(rx[s].z));
    x[3] = __fadd_rn(x[3], __uint_as_float(rx[s].w));
  }
  discard_partials<kQSplits>(p, qh, tok, lane);
  if (idx) discard_partials<kIdxSplits>(p, xh, tok, lane);
  FinInputs fq;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    fq.gamma[i] = in.qg[i];
    fq.gamma1[i] = in.xg[i];
    fq.cosv[i] = in.cosv[i];
    fq.sinv[i] = in.sinv[i];
  }
  fq.slot = in.slot;
  // The Q head (finish_row_q's arithmetic and stores).
  norm_rope(p, fq.gamma, fq, lane, v);
  const uint32_t q = f32x4_to_e4m3x4(v[0], v[1], v[2], v[3]);
  const size_t off = (size_t(tok) * kHeads + qh) * kHeadDim + d0;
  *reinterpret_cast<uint32_t *>(p.arena + arena::kQ8 + off) = q;
  *reinterpret_cast<uint32_t *>(p.q_out + off) = q;
  if constexpr (!kStash) {
    *reinterpret_cast<uint32_t *>(p.arena + arena::kOvQTile + size_t(tok - kGrid) * (kHeads * kHeadDim) +
                                  sw128_offset(qh, d0)) = q;
  }
  // The index / cache head (idx_finish's finish_head; its cache row is read later by TMA / bulk copies: proxy fence).
  if (idx) finish_head(p, xh, fq.gamma1, fq, tok, lane, x, 0u, true);
}

// A row's Q-finish inputs (q_norm gammas, the RoPE row of its position; inputs of the call): loaded by the FIN stage
// before its wait (finish_row_q's pre), so that a CTA's second row (an owner's overflow row, a finisher's own row) does
// not start its dependent position -> cos / sin loads after the partials are available.
__device__ __forceinline__ FinInputs row_q_inputs(const Params &p, int tok, int lane) {
  const int d0 = lane * 4;
  FinInputs in;
  const uint2 g = *reinterpret_cast<const uint2 *>(p.head_norm[0] + d0);
  in.gamma[0] = bf16_lo(g.x);
  in.gamma[1] = bf16_hi(g.x);
  in.gamma[2] = bf16_lo(g.y);
  in.gamma[3] = bf16_hi(g.y);
  if (lane < 16) {
    const int64_t pos = p.positions[tok];
    const __nv_bfloat16 *cs = p.cos_sin + pos * kRotaryDim;
    const int base = (lane < 8 ? d0 : d0 - 32);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      in.cosv[i] = __bfloat162float(cs[base + i]);
      in.sinv[i] = __bfloat162float(cs[32 + base + i]);
    }
  }
  return in;
}
template <bool kDiag, bool kStash>
__device__ __forceinline__ void finish_row_q(const Params &p, const Deadline<kDiag> &dl, uint8_t *scratch, int tok,
                                             uint64_t epoch, uint32_t tag, int tid, bool run_tile = false,
                                             const FinInputs *pre = nullptr) {
  const int lane = tid & 31, head = tid >> 5, d0 = lane * 4;
  const FinInputs in = pre != nullptr ? *pre : row_q_inputs(p, tok, lane);
  float v[4];
  load_sum_partials<kDiag, kQSplits>(p, dl, head, tok, epoch, tid, v);
  norm_rope(p, in.gamma, in, lane, v);
  const uint32_t q = f32x4_to_e4m3x4(v[0], v[1], v[2], v[3]);
  const size_t off = (size_t(tok) * kHeads + head) * kHeadDim + d0;
  *reinterpret_cast<uint32_t *>(p.arena + arena::kQ8 + off) = q;
  *reinterpret_cast<uint32_t *>(p.q_out + off) = q;
  // Non-mega: a primary row's Q tile is rebuilt by the ATTN stage from kQ8 (the persistent kernel's shared-memory
  // stash); an overflow row's SW128 tile goes to the arena (kOvQTile) for the ATTN stage's owner and helpers (their run
  // Q tile, bulk-copied after the stage wait; the persistent kernel: the owner's own copy and QDone).
  if constexpr (!kStash) {
    *reinterpret_cast<uint32_t *>(p.arena + arena::kOvQTile + size_t(tok - kGrid) * (kHeads * kHeadDim) +
                                  sw128_offset(head, d0)) = q;
  }
  (void)scratch;
  (void)tag;
  (void)run_tile;
}


// (Non-mega: the persistent kernel's row-CTA QI double writer row_qi_finish is gone: the QI finisher writes the same
// bytes, and SCORE reads them after its stage wait.)

__device__ __forceinline__ int ready_counter(int head) {
  return head < kHeads ? arena::kCntQReady
                       : (head == kHeadQi ? arena::kCntQiReady
                                          : (head == kHeadKi ? arena::kCntKiReady : arena::kCntKvReady));
}

// Non-mega FIN, one token per CTA and one head per warp (kFinWarps warps): warp w < 16 finishes the token's Q head w,
// warp 16 + j its index / cache head row_index_head(j) (QI, KI, K, V). Every warp has its head's six split partials in
// flight at once (one L2 round trip per CTA; no CTA finishes a second token), sums them in split order and finishes the
// head with finish_tok_all's arithmetic and stores. The CTA's inputs (the five gamma rows, the token's RoPE row and slot)
// go into shared memory before the stage wait, so the warps' registers hold only the partials while they are in flight.
constexpr int kFinWarps = kHeads + 4;
constexpr int kFinThreads = 32 * kFinWarps;  // 640
__device__ __forceinline__ int fin_warp_head(int warp) { return warp < kHeads ? warp : row_index_head(warp - kHeads); }
struct FinShared {
  float g[1 + kFinWarps - kHeads][kHeadDim];  // [0]: q_norm (every Q head); [1 + j]: the index head row_index_head(j)'s
  float cs[kRotaryDim];                       // the token's RoPE row: cos of dims 0..31, then sin
  long long slot;                             // the token's cache slot
};
constexpr int kFinGammaPairs = 5 * kHeadDim / 2;  // 320 threads: one BF16 gamma pair each
static_assert(kFinThreads >= kFinGammaPairs + kRotaryDim + 1, "one input load per thread");
__device__ __forceinline__ void fin_shared_inputs(const Params &p, int tok, int tid, FinShared &fs) {
  if (tid < kFinGammaPairs) {
    const int r = tid / (kHeadDim / 2), d = 2 * (tid % (kHeadDim / 2));
    const int head = r == 0 ? 0 : row_index_head(r - 1);
    const uint32_t g = *reinterpret_cast<const uint32_t *>(p.head_norm[norm_index(head)] + d);
    fs.g[r][d] = bf16_lo(g);
    fs.g[r][d + 1] = bf16_hi(g);
  } else if (tid < kFinGammaPairs + kRotaryDim) {
    const int i = tid - kFinGammaPairs;
    const int64_t pos = p.positions[tok];
    fs.cs[i] = __bfloat162float(p.cos_sin[pos * kRotaryDim + i]);
  } else if (tid == kFinGammaPairs + kRotaryDim) {
    fs.slot = p.slot_mapping[tok];
  }
}
// The caller issued griddepcontrol.launch_dependents at the stage's entry and fin_shared_inputs before this call; the wait
// here orders the PROJ stage's partials, the CTA barrier the shared inputs.
template <bool kDiag>
__device__ __forceinline__ void finish_tok_head(const Params &p, const Deadline<kDiag> &dl, int tok, int tid,
                                                const FinShared &fs) {
  const int lane = tid & 31, warp = tid >> 5, d0 = lane * 4, head = fin_warp_head(warp);
  static_assert(kQSplits == kIdxSplits && kKvSplits == kQSplits, "every head has six K splits");
  (void)dl;
  griddep_wait();  // the PROJ stage's partials
  const float *src = part_ptr(p, head, 0) + size_t(tok) * kTileM + d0;
  uint4 r[kQSplits];
#pragma unroll
  for (int s = 0; s < kQSplits; ++s) r[s] = ld_cg_128(src + size_t(s) * (size_t(kTokens) * kTileM));
  __syncthreads();  // the shared inputs (written before the wait)
  float v[4] = {__uint_as_float(r[0].x), __uint_as_float(r[0].y), __uint_as_float(r[0].z), __uint_as_float(r[0].w)};
#pragma unroll
  for (int s = 1; s < kQSplits; ++s) {
    v[0] = __fadd_rn(v[0], __uint_as_float(r[s].x));
    v[1] = __fadd_rn(v[1], __uint_as_float(r[s].y));
    v[2] = __fadd_rn(v[2], __uint_as_float(r[s].z));
    v[3] = __fadd_rn(v[3], __uint_as_float(r[s].w));
  }
  discard_partials<kQSplits>(p, head, tok, lane);
  FinInputs fq;
  const int gr = warp < kHeads ? 0 : 1 + warp - kHeads;
  const int base = lane < 8 ? d0 : d0 - 32;  // lanes 0..15: RoPE dims (the pair partner lane + 8 shares the row)
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    fq.gamma[i] = fs.g[gr][d0 + i];
    fq.gamma1[i] = fq.gamma[i];
    fq.cosv[i] = lane < 16 ? fs.cs[base + i] : 0.f;
    fq.sinv[i] = lane < 16 ? fs.cs[32 + base + i] : 0.f;
  }
  fq.slot = head >= kHeads ? int64_t(fs.slot) : int64_t(-1);
  if (head < kHeads) {
    // The Q head (finish_row_q's arithmetic and stores).
    norm_rope(p, fq.gamma, fq, lane, v);
    const uint32_t q = f32x4_to_e4m3x4(v[0], v[1], v[2], v[3]);
    const size_t off = (size_t(tok) * kHeads + head) * kHeadDim + d0;
    *reinterpret_cast<uint32_t *>(p.arena + arena::kQ8 + off) = q;
    *reinterpret_cast<uint32_t *>(p.q_out + off) = q;
    if (tok >= kGrid)  // an overflow token: its Q heads also into the arena tile kOvQTile (the ATTN stage's run Q tile)
      *reinterpret_cast<uint32_t *>(p.arena + arena::kOvQTile + size_t(tok - kGrid) * (kHeads * kHeadDim) +
                                    sw128_offset(head, d0)) = q;
  } else {
    // The index / cache head (idx_finish's finish_head; its cache row is read later by TMA / bulk copies: proxy fence).
    finish_head(p, head, fq.gamma1, fq, tok, lane, v, 0u, true);
  }
}

}  // namespace attention_b17_24::ATTENTION_NS::proj
