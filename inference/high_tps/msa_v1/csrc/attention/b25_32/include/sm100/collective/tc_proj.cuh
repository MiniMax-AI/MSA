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

namespace attention_b25_32::ATTENTION_NS::proj {

// ---- NORM ---------------------------------------------------------------------------
// The RMS statistic in the mega kernel's FP32 order (256 consumer threads, 3 vectors of 8 each,
// warp sums, the 8 warps in order), then the slice's MXFP8 quantization by the worker threads (4
// per K32 group, 8 values each): E4M3 bytes into the arena activation [token][6144] (read by TMA)
// and UE8M0 scales into the per-K128-block 128x4 atoms (read by the PROJ stage kernel; the persistent kernel's XqReady
// arrival is the NORM stage kernel's completion).
constexpr uint32_t kSumsq = 0;  // f32 [8]
// The token's global loads (the row for the RMS statistic and the values / gammas), issued before the CTA's setup
// barrier (first token) so that their latency overlaps the setup (epoch read, barrier init, TMEM alloc).
// A NORM CTA with two tokens normalizes them concurrently, one per half of the workers (norm_token_pair): a half's
// 256 threads take its token's 192 K32 groups in three passes of 64. The loads of either form share one struct.
constexpr int kNormHalfGroupsPerPass = kConsumerThreads / 4;                    // 64
constexpr int kNormHalfPasses = kNormSliceK / 32 / kNormHalfGroupsPerPass;    // 3
static_assert(kNormHalfPasses * kNormHalfGroupsPerPass * 32 == kNormSliceK && kNormHalfPasses >= kNormPasses,
              "a half's passes cover the token");
struct NormLoads {
  uint4 v[kHidden / 8 / kConsumerThreads];
  uint4 xv[kNormHalfPasses], gv[kNormHalfPasses];  // pass j: K32 group (tid / 4) + 128 j (half: (t / 4) + 64 j)
};
__device__ __forceinline__ void norm_load(const Params &p, int token, int tid, NormLoads &l) {
  constexpr int kPer = kHidden / 8 / kConsumerThreads;  // 3
  if (tid < kConsumerThreads) {
    const uint4 *row = reinterpret_cast<const uint4 *>(p.layer_input + size_t(token) * kHidden);
#pragma unroll
    for (int i = 0; i < kPer; ++i) l.v[i] = ldg_nc_128(row + tid + i * kConsumerThreads);
  }
  const int part = tid & 3;
#pragma unroll
  for (int j = 0; j < kNormPasses; ++j) {
    const int group = (tid >> 2) + kNormGroupsPerPass * j;
    l.xv[j] = make_uint4(0u, 0u, 0u, 0u);
    l.gv[j] = make_uint4(0u, 0u, 0u, 0u);
    if (group < kNormSliceK / 32) {
      const int k = group * 32 + part * 8;
      l.xv[j] = ldg_nc_128(p.layer_input + size_t(token) * kHidden + k);
      l.gv[j] = ldg_nc_128(p.input_norm + k);
    }
  }
}
// A NORM CTA with two tokens issues the second token's values with the first token's loads (the gammas are the same):
// both rows' HBM round trips overlap the setup instead of following each other.
struct NormLoads2 {
  uint4 v[kHidden / 8 / kConsumerThreads];
  uint4 xv[kNormPasses];
};
__device__ __forceinline__ void norm_load2(const Params &p, int token, int tid, NormLoads2 &l) {
  constexpr int kPer = kHidden / 8 / kConsumerThreads;  // 3
  if (tid < kConsumerThreads) {
    const uint4 *row = reinterpret_cast<const uint4 *>(p.layer_input + size_t(token) * kHidden);
#pragma unroll
    for (int i = 0; i < kPer; ++i) l.v[i] = ldg_nc_128(row + tid + i * kConsumerThreads);
  }
  const int part = tid & 3;
#pragma unroll
  for (int j = 0; j < kNormPasses; ++j) {
    const int group = (tid >> 2) + kNormGroupsPerPass * j;
    l.xv[j] = make_uint4(0u, 0u, 0u, 0u);
    if (group < kNormSliceK / 32) l.xv[j] = ldg_nc_128(p.layer_input + size_t(token) * kHidden + group * 32 + part * 8);
  }
}
__device__ __forceinline__ void norm_use2(NormLoads &l, const NormLoads2 &l2) {
#pragma unroll
  for (int i = 0; i < kHidden / 8 / kConsumerThreads; ++i) l.v[i] = l2.v[i];
#pragma unroll
  for (int j = 0; j < kNormPasses; ++j) l.xv[j] = l2.xv[j];
}
// One half (thread t of 256) of a two-token NORM CTA: its token's loads (the RMS rows as norm_load's threads t < 256
// load them, the K32 groups (t / 4) + 64 j). The gammas: one copy in shared memory for both halves (norm_gamma_copy:
// asynchronous copies by all 512 workers, waited and published to the CTA in norm_token_pair; no registers held for
// them). One copy keeps the NORM stage's shared memory small enough for a PROJ CTA to be resident beside it (its
// weight copies then run during NORM).
constexpr uint32_t kNormGamma = 1024;  // bf16 [6144], shared by the halves
__device__ __forceinline__ void norm_load_half(const Params &p, int token, int t, NormLoads &l) {
  constexpr int kPer = kHidden / 8 / kConsumerThreads;  // 3
  const uint4 *row = reinterpret_cast<const uint4 *>(p.layer_input + size_t(token) * kHidden);
#pragma unroll
  for (int i = 0; i < kPer; ++i) l.v[i] = ldg_nc_128(row + t + i * kConsumerThreads);
  const int part = t & 3;
#pragma unroll
  for (int j = 0; j < kNormHalfPasses; ++j) {
    const int k = ((t >> 2) + kNormHalfGroupsPerPass * j) * 32 + part * 8;
    l.xv[j] = ldg_nc_128(p.layer_input + size_t(token) * kHidden + k);
  }
}
__device__ __forceinline__ void norm_gamma_copy(const Params &p, uint8_t *scratch, int tid) {
  const uint32_t g = smem_u32(scratch + kNormGamma);
  for (int c = tid; c < kHidden / 8; c += kWorkerThreads) cp_async_16(g + 16u * uint32_t(c), p.input_norm + 8 * c);
  cp_async_commit();
}

// loads_done is set once every global load of the CTA's first token has landed and to 2 once its last token is stored
// (the persistent kernel's producer paced its weight copies by it; the NORM stage kernel has no producer).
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
    const uint4 xv = l.xv[j], gv = l.gv[j];
    const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w}, gw[4] = {gv.x, gv.y, gv.z, gv.w};
    float y[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      y[2 * i] = bf16_round(__fmul_rn(__fmul_rn(bf16_lo(xw[i]), r), __fadd_rn(1.f, bf16_lo(gw[i]))));
      y[2 * i + 1] = bf16_round(__fmul_rn(__fmul_rn(bf16_hi(xw[i]), r), __fadd_rn(1.f, bf16_hi(gw[i]))));
    }
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(y[i]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const uint32_t code = ue8m0_round_up(__fdiv_rn(amax, 448.f));
    const float inv = ue8m0_inverse(code);
    *reinterpret_cast<uint2 *>(p.arena + arena::kXq + size_t(token) * kHidden + k) = make_uint2(
        f32x4_to_e4m3x4(__fmul_rn(y[0], inv), __fmul_rn(y[1], inv), __fmul_rn(y[2], inv), __fmul_rn(y[3], inv)),
        f32x4_to_e4m3x4(__fmul_rn(y[4], inv), __fmul_rn(y[5], inv), __fmul_rn(y[6], inv), __fmul_rn(y[7], inv)));
    if (part == 0)
      p.arena[arena::kXqAtoms + size_t(k / kBlockK) * kActBlockAtomBytes + size_t(token / kTileM) * kSfAtomBytes +
              sf_atom_offset(token % kTileM, (k / 32) % 4)] = uint8_t(code);
  }
  // PROJ reads the image through TMA and bulk copies: its producer orders them after its stage wait (the NORM stage
  // kernel's completion; the persistent kernel's XqReady acquire) with a proxy fence. (The barrier also closes this
  // token's reads of the sum scratch before a second token's writes.)
  worker_sync();
  if (tid == 0 && last) *loads_done = 2u;
}

// A two-token NORM CTA: warps 0..7 normalize `token`, warps 8..15 `token + kNormCtas`, concurrently (one CTA barrier
// after the shared gamma copy, sums at kSumsq / kSumsq + 64). A half's thread t sums the rows norm_token's thread t
// sums and the totals add the eight warp sums in the same order, so the RMS statistic is norm_token's; every K32 group
// is quantized by four threads exactly as there.
__device__ __forceinline__ void norm_token_pair(const Params &p, uint8_t *scratch, int token, int tid, int lane,
                                                const NormLoads &l, volatile uint32_t *loads_done) {
  const int half = tid >= kConsumerThreads ? 1 : 0, t = tid - half * kConsumerThreads, tok = token + half * kNormCtas;
  float *sumsq = reinterpret_cast<float *>(scratch + kSumsq + 64u * uint32_t(half));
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
    if (lane == 0) sumsq[t >> 5] = acc;
  }
  const int part = t & 3;
  cp_async_wait_all();  // this thread's gamma chunks; the CTA's barrier publishes all of them to both halves
  worker_sync();
  if (tid == 0 && *loads_done == 0u) *loads_done = 1u;
  const uint32_t gamma = smem_u32(scratch + kNormGamma);
  float total = 0.f;
#pragma unroll
  for (int w = 0; w < kConsumerWarps; ++w) total = __fadd_rn(total, sumsq[w]);
  const float r = __frcp_rn(__fsqrt_rn(__fadd_rn(__fdiv_rn(total, float(kHidden)), p.input_eps)));
  // The passes rolled (one copy of the quantization code, fetched once per call); the pass's values are selected from
  // registers (no dynamically indexed array).
  static_assert(kNormHalfPasses == 3, "three passes per half");
#pragma unroll 1
  for (int j = 0; j < kNormHalfPasses; ++j) {
    const int k = ((t >> 2) + kNormHalfGroupsPerPass * j) * 32 + part * 8;
    const uint4 xv = j == 0 ? l.xv[0] : (j == 1 ? l.xv[1] : l.xv[2]), gv = lds_128(gamma + uint32_t(k) * 2u);
    const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w}, gw[4] = {gv.x, gv.y, gv.z, gv.w};
    float y[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      y[2 * i] = bf16_round(__fmul_rn(__fmul_rn(bf16_lo(xw[i]), r), __fadd_rn(1.f, bf16_lo(gw[i]))));
      y[2 * i + 1] = bf16_round(__fmul_rn(__fmul_rn(bf16_hi(xw[i]), r), __fadd_rn(1.f, bf16_hi(gw[i]))));
    }
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(y[i]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const uint32_t code = ue8m0_round_up(__fdiv_rn(amax, 448.f));
    const float inv = ue8m0_inverse(code);
    *reinterpret_cast<uint2 *>(p.arena + arena::kXq + size_t(tok) * kHidden + k) = make_uint2(
        f32x4_to_e4m3x4(__fmul_rn(y[0], inv), __fmul_rn(y[1], inv), __fmul_rn(y[2], inv), __fmul_rn(y[3], inv)),
        f32x4_to_e4m3x4(__fmul_rn(y[4], inv), __fmul_rn(y[5], inv), __fmul_rn(y[6], inv), __fmul_rn(y[7], inv)));
    if (part == 0)
      p.arena[arena::kXqAtoms + size_t(k / kBlockK) * kActBlockAtomBytes + size_t(tok / kTileM) * kSfAtomBytes +
              sf_atom_offset(tok % kTileM, (k / 32) % 4)] = uint8_t(code);
  }
  // Both tokens stored (the PROJ stage kernel reads them after the NORM stage kernel's completion).
  worker_sync();
  if (tid == 0) *loads_done = 2u;
}

// ---- PROJ ---------------------------------------------------------------------------
// One issuing thread (worker warp 0): the item's weight scale atoms and the activation's scale atoms into tensor
// memory, then per K128 block 4 x K32 block-scaled MMAs (A: the weight block in its scratch buffer, B: the block's
// activation in its ring slot, N = kTokens) into the kTokens accumulator columns, in block order (one FP32 accumulation
// chain). Block b: ring item item0 + b (its slot's empty barrier commits once the block's products read it) and weight
// buffer b % kWBufs (w_full phase b / kWBufs; w_free commits with the same products), then acc_bar.
template <bool kDiag>
__device__ __forceinline__ void issue_proj(const Params &p, const Deadline<kDiag> &dl, const Ring &ring, uint32_t tmem,
                                           uint32_t scratch_u32, const ProjItem &it, uint32_t w_full,
                                           uint32_t w_free, uint32_t sfa_full, uint32_t acc_bar, uint32_t item0) {
  const uint32_t sfa = tmem + kTmemProjSfa, sfb = tmem + kTmemProjSfb;
  // The weight scale atoms go to tensor memory before the activation is waited for: they landed long before it, so
  // only the activation's scale copies stay ahead of the MMAs.
  mbar_wait<kDiag>(p, dl, 0x710u, sfa_full, 0u);
  tc_fence_after();
  for (int b = 0; b < it.blocks; ++b)
    tc_copy_sf(sfa + 4u * uint32_t(b), scratch_u32 + kWeightScale + uint32_t(b) * kSfAtomBytes);
  mbar_wait<kDiag>(p, dl, 0x711u, ring.full_bar(item0), Ring::phase(item0));  // block 0 with every scale atom
  tc_fence_after();
  for (int b = 0; b < it.blocks; ++b)
    for (int t = 0; t < kTokenTiles; ++t)
      tc_copy_sf(sfb + kTmemSfbBlockCols * uint32_t(b) + 4u * uint32_t(t),
                 scratch_u32 + kActScale + uint32_t(b) * kActBlockAtomBytes + uint32_t(t) * kSfAtomBytes);
  const uint32_t d = tmem + kTmemProjAcc;
#pragma unroll 1
  for (int b = 0; b < it.blocks; ++b) {
    const uint32_t item = item0 + uint32_t(b), wb = uint32_t(b % kWBufs);
    if (b > 0) mbar_wait<kDiag>(p, dl, 0x100u | (item & 0xffu), ring.full_bar(item), Ring::phase(item));
    mbar_wait<kDiag>(p, dl, 0x713u, w_full + 8u * wb, uint32_t(b / kWBufs) & 1u);
    tc_fence_after();
    const uint64_t a = sw128_desc(scratch_u32 + kWImage + wb * kBlockBytes);
    const uint64_t x = sw128_desc(ring.slot(item));
#pragma unroll
    for (int k = 0; k < 4; ++k)
      mma_mxf8<kTokens>(d, a + 2 * k, x + 2 * k, sfa + 4u * uint32_t(b), sfb + kTmemSfbBlockCols * uint32_t(b),
                        (b | k) != 0, uint32_t(k));
    tc_commit(w_free + 8u * wb);
    tc_commit(ring.empty_bar(item));
  }
  tc_commit(acc_bar);
}
// The item's issuing thread on worker warp 0 (one elected lane), then every worker thread waits for the accumulator.
template <bool kDiag>
__device__ __forceinline__ void run_proj(const Params &p, const Deadline<kDiag> &dl, const Ring &ring, uint32_t tmem,
                                         uint32_t scratch_u32, const ProjItem &it, uint32_t w_full,
                                         uint32_t w_free, uint32_t sfa_full, uint32_t acc_bar, uint32_t item0,
                                         int warp, int lane) {
  if (warp == 0 && lane == 0)
    issue_proj<kDiag>(p, dl, ring, tmem, scratch_u32, it, w_full, w_free, sfa_full, acc_bar, item0);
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

// A head's split partials of one token (kSplits x 512 B: four 128-byte lines per split) dropped from L2 once this warp
// has read them: each line has exactly one reader per call, nothing polls it, and the next call's PROJ item rewrites
// all of it before its PartReady release, so the dead FP32 partials are never written back to HBM. Lane i takes
// lines i, i + 32, .. (the caller orders every lane's reads of the lines before this: __syncwarp or a barrier).
__device__ __forceinline__ void discard_l2_line(const void *a) {
  asm volatile("discard.global.L2 [%0], 128;" ::"l"(a) : "memory");
}
template <int kSplits>
__device__ __forceinline__ void discard_partials(const Params &p, int head, int tok, int lane) {
#pragma unroll
  for (int i = lane; i < kSplits * 4; i += 32)
    discard_l2_line(part_ptr(p, head, i / 4) + size_t(tok) * kTileM + (i % 4) * 32);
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
// The finisher's per-token inputs, loaded after NORM (the head gammas are loaded by idx_finish itself, ahead of its
// first partial-counter wait: not held through the CTA's PROJ wait).
struct FinInputs {
  uint2 cosv, sinv;  // NeoX RoPE of dims 0..63 (lanes < 16): four BF16 each, widened at use (fewer live registers)
  int64_t slot;
};
__device__ __forceinline__ float bf16x4_at(uint2 w, int i) {
  return i == 0 ? bf16_lo(w.x) : (i == 1 ? bf16_hi(w.x) : (i == 2 ? bf16_lo(w.y) : bf16_hi(w.y)));
}
struct FinGammas {
  float qi[4], ki[4], k[4];  // the head RMSNorm gammas of QI, KI and K (V has none)
};
__device__ __forceinline__ int norm_index(int head) {
  return head < kHeads ? 0 : (head == kHeadK ? 1 : (head == kHeadQi ? 2 : 3));
}
// The finisher's work over the 16 worker warps: warp w serves token 32 j + 2 w + half of the task's request group j
// (warps past the group's tokens are idle).
__device__ __forceinline__ int fin_token(const FinishTask &task, int warp) {
  return kFinGroupTokens * task.group + kFinCtasPerGroup * warp + task.half;
}
__device__ __forceinline__ bool fin_active(const FinishTask &task, int warp) {
  return kFinCtasPerGroup * warp + task.half < group_tokens(task.group);
}
__device__ __forceinline__ void fin_gamma(const Params &p, int head, int lane, float (&g)[4]) {
  const uint2 w = *reinterpret_cast<const uint2 *>(p.head_norm[norm_index(head)] + lane * 4);
  g[0] = bf16_lo(w.x);
  g[1] = bf16_hi(w.x);
  g[2] = bf16_lo(w.y);
  g[3] = bf16_hi(w.y);
}
__device__ __forceinline__ void fin_gammas(const Params &p, int lane, FinGammas &in) {
  fin_gamma(p, kHeadQi, lane, in.qi);
  fin_gamma(p, kHeadKi, lane, in.ki);
  fin_gamma(p, kHeadK, lane, in.k);
}
__device__ __forceinline__ void fin_prefetch(const Params &p, int tok, int lane, FinInputs &in) {
  const int d0 = lane * 4;
  in.slot = p.slot_mapping[tok];
  if (lane < 16) {
    const int64_t pos = p.positions[tok];
    const __nv_bfloat16 *cs = p.cos_sin + pos * kRotaryDim;
    const int base = (lane < 8 ? d0 : d0 - 32);
    in.cosv = *reinterpret_cast<const uint2 *>(cs + base);  // 8-byte aligned: base % 4 == 0, rows of 128 B
    in.sinv = *reinterpret_cast<const uint2 *>(cs + 32 + base);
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
        const float c = bf16x4_at(in.cosv, i), s = bf16x4_at(in.sinv, i);
        v[i] = lane < 8 ? __fsub_rn(__fmul_rn(v[i], c), __fmul_rn(partner[i], s))
                        : __fadd_rn(__fmul_rn(v[i], c), __fmul_rn(partner[i], s));
      }
    }
  }
}
// Head RMSNorm (not V), NeoX RoPE (not V), then E4M3 QI or an NVFP4 cache row.
// (Non-mega: no tagged QI records; the SCORE stage reads the arena copy kQi8 after its stage boundary.)
__device__ __forceinline__ void finish_head(const Params &p, int head, const float (&g)[4],
                                            const FinInputs &in, int tok, int lane, float (&v)[4]) {
  const int d0 = lane * 4;
  if (head != kHeadV) norm_rope(p, g, in, lane, v);
  if (head < kHeads) {
    const uint32_t q = f32x4_to_e4m3x4(v[0], v[1], v[2], v[3]);
    const size_t off = (size_t(tok) * kHeads + head) * kHeadDim + d0;
    *reinterpret_cast<uint32_t *>(p.arena + arena::kQ8 + off) = q;
    *reinterpret_cast<uint32_t *>(p.q_out + off) = q;
  } else if (head == kHeadQi) {
    const uint32_t q = f32x4_to_e4m3x4(v[0], v[1], v[2], v[3]);
    const size_t off = size_t(tok) * kHeadDim + d0;
    *reinterpret_cast<uint32_t *>(p.arena + arena::kQi8 + off) = q;
    *reinterpret_cast<uint32_t *>(p.qi_out + off) = q;
  } else {
    const int64_t slot = in.slot;
    if (slot >= 0) {
      // One copy of the row store for the three caches (the head selects the cache).
      const bool k = head == kHeadK, vh = head == kHeadV;
      store_nvfp4_row(k ? p.k_data : (vh ? p.v_data : p.ki_data), k ? p.k_scale : (vh ? p.v_scale : p.ki_scale),
                      k ? p.k_data_stride : (vh ? p.v_data_stride : p.ki_data_stride),
                      k ? p.k_scale_stride : (vh ? p.v_scale_stride : p.ki_scale_stride), slot, lane, v,
                      k ? p.k_global : (vh ? p.v_global : p.ki_global));
      // Later TMA / bulk copies of later stage kernels read these rows through the async proxy.
      fence_proxy_async_global();
    }
  }
}

// The 12 split partials of (head, token), rows d0 .. d0 + 3 of this lane: one 16-byte load per split, all in flight,
// once the PROJ stage is complete (stage_wait: the persistent kernel's PartReady acquire); summed in split order.
template <bool kDiag, int kSplits>
__device__ __forceinline__ void load_sum_partials(const Params &p, const Deadline<kDiag> &dl, int head, int tok,
                                                  int tid, float (&v)[4]) {
  const int d0 = (tid & 31) * 4;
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
}

// The same for two heads of one token (K and V of a finisher: both heads' split partials in one round trip).
template <bool kDiag, int kSplits>
__device__ __forceinline__ void load_sum_partials_2h(const Params &p, const Deadline<kDiag> &dl, int head0, int head1,
                                                     int tok, int tid, float (&v0)[4], float (&v1)[4]) {
  const int d0 = (tid & 31) * 4;
  stage_wait();
  const float *src0 = part_ptr(p, head0, 0) + size_t(tok) * kTileM + d0;
  const float *src1 = part_ptr(p, head1, 0) + size_t(tok) * kTileM + d0;
  uint4 r0[kSplits], r1[kSplits];
#pragma unroll
  for (int s = 0; s < kSplits; ++s) r0[s] = ld_cg_128(src0 + size_t(s) * (size_t(kTokens) * kTileM));
#pragma unroll
  for (int s = 0; s < kSplits; ++s) r1[s] = ld_cg_128(src1 + size_t(s) * (size_t(kTokens) * kTileM));
  v0[0] = __uint_as_float(r0[0].x);
  v0[1] = __uint_as_float(r0[0].y);
  v0[2] = __uint_as_float(r0[0].z);
  v0[3] = __uint_as_float(r0[0].w);
  v1[0] = __uint_as_float(r1[0].x);
  v1[1] = __uint_as_float(r1[0].y);
  v1[2] = __uint_as_float(r1[0].z);
  v1[3] = __uint_as_float(r1[0].w);
#pragma unroll
  for (int s = 1; s < kSplits; ++s) {
    v0[0] = __fadd_rn(v0[0], __uint_as_float(r0[s].x));
    v0[1] = __fadd_rn(v0[1], __uint_as_float(r0[s].y));
    v0[2] = __fadd_rn(v0[2], __uint_as_float(r0[s].z));
    v0[3] = __fadd_rn(v0[3], __uint_as_float(r0[s].w));
    v1[0] = __fadd_rn(v1[0], __uint_as_float(r1[s].x));
    v1[1] = __fadd_rn(v1[1], __uint_as_float(r1[s].y));
    v1[2] = __fadd_rn(v1[2], __uint_as_float(r1[s].z));
    v1[3] = __fadd_rn(v1[3], __uint_as_float(r1[s].w));
  }
}

// The same for two tokens of one head (one counter acquire; the loads in flight in batches of at most 6 splits per
// token, 2 x 6 16-byte loads: 12 splits at once would hold 96 registers). !two: tok1's results are tok0's (its loads
// repeat tok0's addresses). The splits are summed in split order across the batches.
template <bool kDiag, int kSplits>
__device__ __forceinline__ void load_sum_partials2(const Params &p, const Deadline<kDiag> &dl, int head, int tok0,
                                                   int tok1, bool two, int tid, float (&v0)[4], float (&v1)[4]) {
  const int d0 = (tid & 31) * 4;
  stage_wait();
  const float *src0 = part_ptr(p, head, 0) + size_t(tok0) * kTileM + d0;
  const float *src1 = part_ptr(p, head, 0) + size_t(two ? tok1 : tok0) * kTileM + d0;
  constexpr int kBatch = kSplits < 6 ? kSplits : 6;
  static_assert(kSplits % kBatch == 0, "whole batches");
#pragma unroll
  for (int s0 = 0; s0 < kSplits; s0 += kBatch) {
    uint4 r0[kBatch], r1[kBatch];
#pragma unroll
    for (int s = 0; s < kBatch; ++s) r0[s] = ld_cg_128(src0 + size_t(s0 + s) * (size_t(kTokens) * kTileM));
#pragma unroll
    for (int s = 0; s < kBatch; ++s) r1[s] = ld_cg_128(src1 + size_t(s0 + s) * (size_t(kTokens) * kTileM));
#pragma unroll
    for (int s = 0; s < kBatch; ++s) {
      if (s0 + s == 0) {
        v0[0] = __uint_as_float(r0[0].x);
        v0[1] = __uint_as_float(r0[0].y);
        v0[2] = __uint_as_float(r0[0].z);
        v0[3] = __uint_as_float(r0[0].w);
        v1[0] = __uint_as_float(r1[0].x);
        v1[1] = __uint_as_float(r1[0].y);
        v1[2] = __uint_as_float(r1[0].z);
        v1[3] = __uint_as_float(r1[0].w);
      } else {
        v0[0] = __fadd_rn(v0[0], __uint_as_float(r0[s].x));
        v0[1] = __fadd_rn(v0[1], __uint_as_float(r0[s].y));
        v0[2] = __fadd_rn(v0[2], __uint_as_float(r0[s].z));
        v0[3] = __fadd_rn(v0[3], __uint_as_float(r0[s].w));
        v1[0] = __fadd_rn(v1[0], __uint_as_float(r1[s].x));
        v1[1] = __fadd_rn(v1[1], __uint_as_float(r1[s].y));
        v1[2] = __fadd_rn(v1[2], __uint_as_float(r1[s].z));
        v1[3] = __fadd_rn(v1[3], __uint_as_float(r1[s].w));
      }
    }
  }
}

// The finisher CTA of request group j, half h (every worker thread calls): QI, then K and V, then KI of the group's
// tokens 2 w + h (warp w, one token each: a phase's split partials in one round trip; warps past the group's tokens
// idle but join the barriers). Non-mega: the QI rows, the K / V rows and the KI rows are published to the later stages
// by the FIN stage kernel's completion (no QI records, KvReady or KiReady).
// ki_late: no request of this call has history pages (no SCORE page anywhere, so nothing in this call reads the new KI
// rows): the KI phase is left to idx_finish_ki in the FINAL stage kernel (the persistent kernel: after the CTA's rows
// and OPROJ jobs).
template <bool kDiag>
__device__ __forceinline__ void idx_finish(const Params &p, const Deadline<kDiag> &dl, const FinishTask &task,
                                           const FinInputs &fin, int tid, bool ki_late) {
  const int lane = tid & 31, warp = tid >> 5;
  const bool active = fin_active(task, warp);
  const int tok = fin_token(task, warp);
  FinGammas g;
  fin_gammas(p, lane, g);  // in flight during the first partial-counter wait
  const int phases = ki_late ? 2 : 3;
  // The three phases through one copy of the head finish (rolled: the finisher runs once per call).
#pragma unroll 1
  for (int ph = 0; ph < phases; ++ph) {
    if (active) {
      float v[4], w[4];
      if (ph == 1)
        load_sum_partials_2h<kDiag, kKvSplits>(p, dl, kHeadK, kHeadV, tok, tid, v, w);
      else
        load_sum_partials<kDiag, kIdxSplits>(p, dl, ph == 0 ? kHeadQi : kHeadKi, tok, tid, v);
      const int nh = ph == 1 ? 2 : 1;
#pragma unroll 1
      for (int i = 0; i < nh; ++i) {
        const int head = ph == 0 ? kHeadQi : (ph == 2 ? kHeadKi : (i == 0 ? kHeadK : kHeadV));
        float x[4], gg[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          x[e] = i == 0 ? v[e] : w[e];
          gg[e] = ph == 0 ? g.qi[e] : (ph == 2 ? g.ki[e] : g.k[e]);
        }
        finish_head(p, head, gg, fin, tok, lane, x);
      }
    }
    worker_sync();
    trace<kDiag>(p, ph == 0 ? 5 : 6, tid);  // diagnostics: the finisher's QI / K, V / KI phases done
  }
  // Every phase's partials were read (each phase's barrier): dropped from L2 once, after the last phase.
  if (active) {
    discard_partials<kIdxSplits>(p, kHeadQi, tok, lane);
    discard_partials<kKvSplits>(p, kHeadK, tok, lane);
    discard_partials<kKvSplits>(p, kHeadV, tok, lane);
    if (phases == 3) discard_partials<kIdxSplits>(p, kHeadKi, tok, lane);
  }
}

// Whether no request of the call has history pages (every SCORE range is empty): the same answer on every thread
// (kv read from the call's kv_len, as the SCORE ranges are; or from its copy in shared memory once work_ready was
// observed).
__device__ __forceinline__ bool no_history_pages(const Params &p, int lane) {
  const int kv = lane < kBatch ? __ldg(p.kv_len + lane) : 0;
  return !__any_sync(0xffffffffu, history_pages(kv) > 0);
}
__device__ __forceinline__ bool no_history_pages(const int (&kv)[kBatch], int lane) {
  return !__any_sync(0xffffffffu, lane < kBatch && history_pages(kv[lane < kBatch ? lane : 0]) > 0);
}
// The KI phase of a finisher CTA left to the FINAL stage kernel (idx_finish with ki_late), ahead of its FINAL token's
// mailbox wait: the inputs re-read, then the same head finish (every worker thread calls).
template <bool kDiag>
__device__ __forceinline__ void idx_finish_ki(const Params &p, const Deadline<kDiag> &dl, const FinishTask &task,
                                              int tid) {
  const int lane = tid & 31, warp = tid >> 5;
  const bool active = fin_active(task, warp);
  const int tok = fin_token(task, warp);
  if (active) {
    FinInputs fin;
    fin_prefetch(p, tok, lane, fin);
    float g[4], v[4];
    fin_gamma(p, kHeadKi, lane, g);
    load_sum_partials<kDiag, kIdxSplits>(p, dl, kHeadKi, tok, tid, v);
    finish_head(p, kHeadKi, g, fin, tok, lane, v);
  }
  worker_sync();
  trace<kDiag>(p, 6, tid);  // diagnostics: the finisher's KI phase done
  if (active) discard_partials<kIdxSplits>(p, kHeadKi, tok, lane);
}

// Row CTA (row = token tok): the 16 Q heads of its token (warp w: head w): split partials summed in split order, head
// RMSNorm, NeoX RoPE, E4M3 -> q_out and the arena copy kQ8. Non-mega: the ATTN stage kernel builds the row's Q tile
// [16 heads][128 B] (SW128) from kQ8 (the persistent kernel's shared-memory Q stash). The gamma and RoPE row are loaded
// before the stage wait.
// The token's gamma and RoPE row of the Q heads (lane: dims 4 lane .. 4 lane + 3).
__device__ __forceinline__ void q_gamma(const Params &p, int lane, float (&gamma)[4]) {
  const uint2 g = *reinterpret_cast<const uint2 *>(p.head_norm[0] + lane * 4);
  gamma[0] = bf16_lo(g.x);
  gamma[1] = bf16_hi(g.x);
  gamma[2] = bf16_lo(g.y);
  gamma[3] = bf16_hi(g.y);
}
__device__ __forceinline__ void q_inputs(const Params &p, int tok, int lane, FinInputs &in) {
  const int d0 = lane * 4;
  if (lane < 16) {
    const int64_t pos = p.positions[tok];
    const __nv_bfloat16 *cs = p.cos_sin + pos * kRotaryDim;
    const int base = (lane < 8 ? d0 : d0 - 32);
    in.cosv = *reinterpret_cast<const uint2 *>(cs + base);  // 8-byte aligned: base % 4 == 0, rows of 128 B
    in.sinv = *reinterpret_cast<const uint2 *>(cs + 32 + base);
  }
}
__device__ __forceinline__ void q_store(const Params &p, int tok, int head, int lane, const float (&v)[4]) {
  const int d0 = lane * 4;
  const uint32_t q = f32x4_to_e4m3x4(v[0], v[1], v[2], v[3]);
  const size_t off = (size_t(tok) * kHeads + head) * kHeadDim + d0;
  *reinterpret_cast<uint32_t *>(p.arena + arena::kQ8 + off) = q;
  *reinterpret_cast<uint32_t *>(p.q_out + off) = q;
}
// tok0 and, for an owner (two), tok1 (its overflow row): both tokens' partials in flight at once.
template <bool kDiag>
__device__ __forceinline__ void finish_row_q(const Params &p, const Deadline<kDiag> &dl, int tok0, int tok1, bool two,
                                             int tid) {
  const int lane = tid & 31, head = tid >> 5;
  FinInputs in0, in1;
  float gamma[4];  // the Q heads' gamma (both tokens)
  q_gamma(p, lane, gamma);
  q_inputs(p, tok0, lane, in0);
  if (two) q_inputs(p, tok1, lane, in1);
  float v0[4], v1[4];
  load_sum_partials2<kDiag, kQSplits>(p, dl, head, tok0, tok1, two, tid, v0, v1);
  // One copy of the per-token finish for both tokens (rolled).
  const int ntok = two ? 2 : 1;
#pragma unroll 1
  for (int t = 0; t < ntok; ++t) {
    float x[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] = t == 0 ? v0[i] : v1[i];
    FinInputs in;
    in.cosv = t == 0 ? in0.cosv : in1.cosv;
    in.sinv = t == 0 ? in0.sinv : in1.sinv;
    norm_rope(p, gamma, in, lane, x);
    q_store(p, t == 0 ? tok0 : tok1, head, lane, x);
  }
  // The tokens' partials of this head were read by this warp (summed above): dropped from L2.
  __syncwarp();
  discard_partials<kQSplits>(p, head, tok0, lane);
  if (two) discard_partials<kQSplits>(p, head, tok1, lane);
}

// ---- FIN stage kernel (non-mega): one round trip per warp ----------------------------------------------------------
// The persistent kernel's finishers ran QI, K / V and KI in three phases (one L2 round trip and a CTA barrier each, then
// the CTA's Q heads), so that SCORE and ATTN could start on the earlier phases' rows. The FIN stage kernel completes as
// a whole, so the head units are spread instead: warp w of every CTA finishes Q head w of the CTA's row (an owner: of
// both rows) and at most one indexer / cache head unit of one token (fin_unit: QI and KI units, 12 splits, on the warps
// of the CTAs with one row; K and V units, 6 splits, on the remaining warps of those CTAs, then on the owners' warps),
// every split partial of the warp's units in flight at once after the stage wait. The arithmetic of every head is the
// persistent kernel's (split-order sums, finish_head / norm_rope / q_store).
constexpr int kFinSoloCtas = kGrid - kOverflowRows;  // CTAs with one row
constexpr int kFinUnits = 4 * kTokens;                // QI, KI, K, V of every token (unit u: head u / kTokens)
static_assert(kPrimaryRows == kGrid, "every CTA holds a row");
static_assert(2 * kTokens <= kWorkerWarps * kFinSoloCtas, "the 12-split units lie on CTAs with one row");
static_assert(kFinUnits <= kWorkerWarps * kGrid, "at most one indexer / cache unit per warp");
// The warp's unit index (interleaved over the CTAs: one-row CTAs first, then the owners); none when >= kFinUnits.
__host__ __device__ constexpr int fin_unit(int cta, int warp) {
  return cta >= kOverflowRows ? warp * kFinSoloCtas + (cta - kOverflowRows)
                              : kWorkerWarps * kFinSoloCtas + warp * kOverflowRows + cta;
}
__host__ __device__ constexpr int fin_unit_head(int u) {
  return u < kTokens ? kHeadQi : (u < 2 * kTokens ? kHeadKi : (u < 3 * kTokens ? kHeadK : kHeadV));
}
__host__ __device__ constexpr bool fin_owner_units_short() {
  for (int c = 0; c < kOverflowRows; ++c)
    for (int w = 0; w < kWorkerWarps; ++w)
      if (fin_unit(c, w) < kFinUnits && (fin_unit_head(fin_unit(c, w)) == kHeadQi || fin_unit_head(fin_unit(c, w)) == kHeadKi))
        return false;
  return true;
}
static_assert(fin_owner_units_short(), "an owner's warps take 6-split units only (at most 18 loads per warp)");
// The kN split partials of (head, token), rows d0 .. d0 + 3: one 16-byte load each (issued, not waited).
template <int kN>
__device__ __forceinline__ void issue_partials(const Params &p, int head, int tok, int d0, uint4 (&r)[kN]) {
  const float *src = part_ptr(p, head, 0) + size_t(tok) * kTileM + d0;
#pragma unroll
  for (int s = 0; s < kN; ++s) r[s] = ld_cg_128(src + size_t(s) * (size_t(kTokens) * kTileM));
}
template <int kN>
__device__ __forceinline__ void sum_partials(const uint4 (&r)[kN], float (&v)[4]) {
  v[0] = __uint_as_float(r[0].x);
  v[1] = __uint_as_float(r[0].y);
  v[2] = __uint_as_float(r[0].z);
  v[3] = __uint_as_float(r[0].w);
#pragma unroll
  for (int s = 1; s < kN; ++s) {
    v[0] = __fadd_rn(v[0], __uint_as_float(r[s].x));
    v[1] = __fadd_rn(v[1], __uint_as_float(r[s].y));
    v[2] = __fadd_rn(v[2], __uint_as_float(r[s].z));
    v[3] = __fadd_rn(v[3], __uint_as_float(r[s].w));
  }
}
// The warp's units: Q head `head` of kQTok tokens (tok0, an owner's tok1) and, kXSplits > 0, head xhead of token xtok.
// The inputs (gammas, RoPE rows, slot) before the stage wait (inputs of the call), every partial load after it.
template <int kQTok, int kXSplits>
__device__ __forceinline__ void fin_warp_units(const Params &p, int tok0, int tok1, int head, int xhead, int xtok,
                                               int lane) {
  const int d0 = lane * 4;
  float qg[4];
  q_gamma(p, lane, qg);
  FinInputs in[kQTok];
  q_inputs(p, tok0, lane, in[0]);
  if constexpr (kQTok == 2) q_inputs(p, tok1, lane, in[1]);
  FinInputs xin;
  float xg[4] = {0.f, 0.f, 0.f, 0.f};
  if constexpr (kXSplits > 0) {
    fin_prefetch(p, xtok, lane, xin);
    if (xhead != kHeadV) fin_gamma(p, xhead, lane, xg);
  }
  stage_wait();  // the PROJ stage's partials (the persistent kernel's PartReady acquires)
  uint4 rx[kXSplits > 0 ? kXSplits : 1];
  uint4 rq[kQTok][kQSplits];
  if constexpr (kXSplits > 0) issue_partials<kXSplits>(p, xhead, xtok, d0, rx);
  issue_partials<kQSplits>(p, head, tok0, d0, rq[0]);
  if constexpr (kQTok == 2) issue_partials<kQSplits>(p, head, tok1, d0, rq[1]);
  if constexpr (kXSplits > 0) {
    float v[4];
    sum_partials<kXSplits>(rx, v);
    finish_head(p, xhead, xg, xin, xtok, lane, v);
  }
#pragma unroll
  for (int t = 0; t < kQTok; ++t) {
    float v[4];
    sum_partials<kQSplits>(rq[t], v);
    norm_rope(p, qg, in[t], lane, v);
    q_store(p, t == 0 ? tok0 : tok1, head, lane, v);
  }
  // Every partial of the warp's units was read (summed above): dropped from L2 (one reader per line and call).
  __syncwarp();
  discard_partials<kQSplits>(p, head, tok0, lane);
  if constexpr (kQTok == 2) discard_partials<kQSplits>(p, head, tok1, lane);
  if constexpr (kXSplits > 0) discard_partials<kXSplits>(p, xhead, xtok, lane);
}
// Every worker thread of a FIN CTA (cta = its row; an owner also finishes its overflow row).
__device__ __forceinline__ void fin_warp(const Params &p, int cta, int warp, int lane) {
  const int u = fin_unit(cta, warp);
  const int xhead = u < kFinUnits ? fin_unit_head(u) : -1, xtok = u % kTokens;
  const bool owner = is_overflow_owner(cta);
  const int tok1 = overflow_row(cta);
  if (owner) {
    if (xhead < 0)
      fin_warp_units<2, 0>(p, cta, tok1, warp, xhead, xtok, lane);
    else
      fin_warp_units<2, kKvSplits>(p, cta, tok1, warp, xhead, xtok, lane);
  } else {
    if (xhead < 0)
      fin_warp_units<1, 0>(p, cta, tok1, warp, xhead, xtok, lane);
    else if (xhead == kHeadQi || xhead == kHeadKi)
      fin_warp_units<1, kIdxSplits>(p, cta, tok1, warp, xhead, xtok, lane);
    else
      fin_warp_units<1, kKvSplits>(p, cta, tok1, warp, xhead, xtok, lane);
  }
}

}  // namespace attention_b25_32::ATTENTION_NS::proj
