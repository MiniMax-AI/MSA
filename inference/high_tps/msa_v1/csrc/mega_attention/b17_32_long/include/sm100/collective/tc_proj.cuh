/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// NORM, the tensor-core projection (one (head tile, K split) item per CTA) and the head finishers.
#pragma once

#include "../common/cp4.cuh"
#include "../common/math.cuh"
#include "../common/pipe.cuh"
#include "../common/tc_mma.cuh"

namespace mega_attention_b17_32_long::MEGA_ATTENTION_NS::proj {

// ---- NORM ---------------------------------------------------------------------------
// The RMS statistic in the mega kernel's FP32 order (256 consumer threads, 3 vectors of 8 each,
// warp sums, the 8 warps in order), then the slice's MXFP8 quantization by the worker threads (4
// per K32 group, 8 values each): E4M3 bytes into the arena activation [token][6144] (read by TMA)
// and UE8M0 scales into the per-K128-block 128x4 atoms; the CTA then arrives on XqReady.
constexpr uint32_t kSumsq = 0; // f32 [8]
// The token's global loads (the row for the RMS statistic and the values / gammas), issued before
// the CTA's setup barrier (first token) so that their latency overlaps the setup (epoch read,
// barrier init, TMEM alloc). A NORM CTA with two tokens normalizes them concurrently, one per half
// of the workers (norm_token_pair): a half's 256 threads take its token's 192 K32 groups in three
// passes of 64. The loads of either form share one struct.
constexpr int kNormHalfGroupsPerPass = kConsumerThreads / 4;               // 64
constexpr int kNormHalfPasses = kNormSliceK / 32 / kNormHalfGroupsPerPass; // 3
static_assert(kNormHalfPasses * kNormHalfGroupsPerPass * 32 == kNormSliceK &&
                  kNormHalfPasses >= kNormPasses,
              "a half's passes cover the token");
struct NormLoads {
  uint4 v[kHidden / 8 / kConsumerThreads];
  uint4 xv[kNormHalfPasses],
      gv[kNormHalfPasses]; // pass j: K32 group (tid / 4) + 128 j (half: (t / 4) + 64 j)
};
__device__ __forceinline__ void norm_load(const Params &p, int token, int tid, NormLoads &l) {
  constexpr int kPer = kHidden / 8 / kConsumerThreads; // 3
  if (tid < kConsumerThreads) {
    const uint4 *row = reinterpret_cast<const uint4 *>(p.layer_input + size_t(token) * kHidden);
#pragma unroll
    for (int i = 0; i < kPer; ++i)
      l.v[i] = ldg_nc_128(row + tid + i * kConsumerThreads);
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
// One half (thread t of 256) of a two-token NORM CTA: its token's loads (the RMS rows as
// norm_load's threads t < 256 load them, the K32 groups (t / 4) + 64 j) and its own copy of the
// gammas in shared memory (asynchronous copies, waited in norm_token_pair: no registers held for
// them).
constexpr uint32_t kNormGamma = 1024; // bf16 [2 halves][6144]
static_assert(kNormGamma + 2 * kHidden * 2 <= kWImage + kWBufs * kBlockBytes,
              "the halves' gammas lie in the PROJ weight buffers, which take the scratch only "
              "after NORM published");
__device__ __forceinline__ void norm_load_half(const Params &p, uint8_t *scratch, int token,
                                               int half, int t, NormLoads &l) {
  constexpr int kPer = kHidden / 8 / kConsumerThreads; // 3
  const uint4 *row = reinterpret_cast<const uint4 *>(p.layer_input + size_t(token) * kHidden);
#pragma unroll
  for (int i = 0; i < kPer; ++i)
    l.v[i] = ldg_nc_128(row + t + i * kConsumerThreads);
  const int part = t & 3;
#pragma unroll
  for (int j = 0; j < kNormHalfPasses; ++j) {
    const int k = ((t >> 2) + kNormHalfGroupsPerPass * j) * 32 + part * 8;
    l.xv[j] = ldg_nc_128(p.layer_input + size_t(token) * kHidden + k);
  }
  const uint32_t g = smem_u32(scratch + kNormGamma) + uint32_t(half) * (kHidden * 2);
#pragma unroll
  for (int i = 0; i < kPer; ++i)
    cp_async_16(g + 16u * uint32_t(t + i * kConsumerThreads),
                p.input_norm + 8 * (t + i * kConsumerThreads));
  cp_async_commit();
}

// published is set to 1 once the token is published (XqReady; the producer waits for it, then
// streams its weights).
__device__ __forceinline__ void norm_token(const Params &p, uint8_t *scratch, int token, int tid,
                                           int warp, int lane, const NormLoads &l,
                                           volatile uint32_t *published) {
  float *sumsq = reinterpret_cast<float *>(scratch + kSumsq);
  if (tid < kConsumerThreads) {
    constexpr int kPer = kHidden / 8 / kConsumerThreads; // 3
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
    if (lane == 0)
      sumsq[warp] = acc;
  }
  const int part = tid & 3;
  worker_sync();
  float total = 0.f;
#pragma unroll
  for (int w = 0; w < kConsumerWarps; ++w)
    total = __fadd_rn(total, sumsq[w]);
  const float r = __frcp_rn(__fsqrt_rn(__fadd_rn(__fdiv_rn(total, float(kHidden)), p.input_eps)));
#pragma unroll
  for (int j = 0; j < kNormPasses; ++j) {
    const int group = (tid >> 2) + kNormGroupsPerPass * j;
    if (group >= kNormSliceK / 32)
      continue;
    const int k = group * 32 + part * 8;
    const uint4 xv = l.xv[j], gv = l.gv[j];
    const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w}, gw[4] = {gv.x, gv.y, gv.z, gv.w};
    float y[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      y[2 * i] =
          bf16_round(__fmul_rn(__fmul_rn(bf16_lo(xw[i]), r), __fadd_rn(1.f, bf16_lo(gw[i]))));
      y[2 * i + 1] =
          bf16_round(__fmul_rn(__fmul_rn(bf16_hi(xw[i]), r), __fadd_rn(1.f, bf16_hi(gw[i]))));
    }
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      amax = fmaxf(amax, fabsf(y[i]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const uint32_t code = ue8m0_round_up(__fdiv_rn(amax, 448.f));
    const float inv = ue8m0_inverse(code);
    *reinterpret_cast<uint2 *>(p.arena + arena::kXq + size_t(token) * kHidden + k) =
        make_uint2(f32x4_to_e4m3x4(__fmul_rn(y[0], inv), __fmul_rn(y[1], inv), __fmul_rn(y[2], inv),
                                   __fmul_rn(y[3], inv)),
                   f32x4_to_e4m3x4(__fmul_rn(y[4], inv), __fmul_rn(y[5], inv), __fmul_rn(y[6], inv),
                                   __fmul_rn(y[7], inv)));
    if (part == 0)
      p.arena[arena::kXqAtoms + size_t(k / kBlockK) * kActBlockAtomBytes +
              size_t(token / kTileM) * kSfAtomBytes +
              sf_atom_offset(token % kTileM, (k / 32) % 4)] = uint8_t(code);
  }
  // PROJ reads the image through TMA and bulk copies: its producer orders them after its XqReady
  // acquire with a proxy fence, which the release / acquire chain carries back to these stores.
  // (The barrier also closes the reads of the sum scratch, which the PROJ weight buffers
  // overwrite.)
  worker_sync();
  if (tid == 0) {
    Counter::at(p.arena, arena::kCntXqReady).arrive_one();
    *published = 1u; // the producer may stream its weights (or KI pages) into shared memory
  }
}

// A two-token NORM CTA: warps 0..7 normalize `token`, warps 8..15 `token + kNormCtas`, concurrently
// (named barriers 12 / 13, sums at kSumsq / kSumsq + 64). A half's thread t sums the rows
// norm_token's thread t sums and the totals add the eight warp sums in the same order, so the RMS
// statistic is norm_token's; every K32 group is quantized by four threads exactly as there. One
// XqReady arrival once both halves stored their token.
__device__ __forceinline__ void norm_token_pair(const Params &p, uint8_t *scratch, int token,
                                                int tid, int lane, const NormLoads &l,
                                                volatile uint32_t *published) {
  const int half = tid >= kConsumerThreads ? 1 : 0, t = tid - half * kConsumerThreads,
            tok = token + half * kNormCtas;
  const uint32_t bar = 12u + uint32_t(half);
  float *sumsq = reinterpret_cast<float *>(scratch + kSumsq + 64u * uint32_t(half));
  {
    constexpr int kPer = kHidden / 8 / kConsumerThreads; // 3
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
    if (lane == 0)
      sumsq[t >> 5] = acc;
  }
  const int part = t & 3;
  cp_async_wait_all(); // this thread's gamma chunks; the half's barrier publishes all of them to
                       // the half
  asm volatile("bar.sync %0, %1;" ::"r"(bar), "n"(kConsumerThreads) : "memory");
  const uint32_t gamma = smem_u32(scratch + kNormGamma) + uint32_t(half) * (kHidden * 2);
  float total = 0.f;
#pragma unroll
  for (int w = 0; w < kConsumerWarps; ++w)
    total = __fadd_rn(total, sumsq[w]);
  const float r = __frcp_rn(__fsqrt_rn(__fadd_rn(__fdiv_rn(total, float(kHidden)), p.input_eps)));
  // The passes rolled (one copy of the quantization code, fetched once per call); the pass's values
  // are selected from registers (no dynamically indexed array).
  static_assert(kNormHalfPasses == 3, "three passes per half");
#pragma unroll 1
  for (int j = 0; j < kNormHalfPasses; ++j) {
    const int k = ((t >> 2) + kNormHalfGroupsPerPass * j) * 32 + part * 8;
    const uint4 xv = j == 0 ? l.xv[0] : (j == 1 ? l.xv[1] : l.xv[2]),
                gv = lds_128(gamma + uint32_t(k) * 2u);
    const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w}, gw[4] = {gv.x, gv.y, gv.z, gv.w};
    float y[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      y[2 * i] =
          bf16_round(__fmul_rn(__fmul_rn(bf16_lo(xw[i]), r), __fadd_rn(1.f, bf16_lo(gw[i]))));
      y[2 * i + 1] =
          bf16_round(__fmul_rn(__fmul_rn(bf16_hi(xw[i]), r), __fadd_rn(1.f, bf16_hi(gw[i]))));
    }
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      amax = fmaxf(amax, fabsf(y[i]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const uint32_t code = ue8m0_round_up(__fdiv_rn(amax, 448.f));
    const float inv = ue8m0_inverse(code);
    *reinterpret_cast<uint2 *>(p.arena + arena::kXq + size_t(tok) * kHidden + k) =
        make_uint2(f32x4_to_e4m3x4(__fmul_rn(y[0], inv), __fmul_rn(y[1], inv), __fmul_rn(y[2], inv),
                                   __fmul_rn(y[3], inv)),
                   f32x4_to_e4m3x4(__fmul_rn(y[4], inv), __fmul_rn(y[5], inv), __fmul_rn(y[6], inv),
                                   __fmul_rn(y[7], inv)));
    if (part == 0)
      p.arena[arena::kXqAtoms + size_t(k / kBlockK) * kActBlockAtomBytes +
              size_t(tok / kTileM) * kSfAtomBytes + sf_atom_offset(tok % kTileM, (k / 32) % 4)] =
          uint8_t(code);
  }
  // Both tokens stored: one XqReady release (cumulative over both halves' stores through the
  // barrier).
  worker_sync();
  if (tid == 0) {
    Counter::at(p.arena, arena::kCntXqReady).arrive_one();
    *published = 1u; // the producer may stream its weights (or KI pages) into shared memory
  }
}

// ---- PROJ ---------------------------------------------------------------------------
// One issuing thread (worker warp 0): the item's weight scale atoms and the activation's scale
// atoms into tensor memory, then per K128 block 4 x K32 block-scaled MMAs (A: the weight block in
// its scratch buffer, B: the block's activation in its ring slot, N = kTokens) into the kTokens
// accumulator columns, in block order (one FP32 accumulation chain). Block b: ring item b (the
// CTA's first ring items; its slot's empty barrier commits once the block's products read it) and
// weight buffer b % kWBufs (w_full phase b / kWBufs; w_free commits with the same products), then
// acc_bar.
template <bool kDiag>
__device__ __forceinline__ void issue_proj(const Params &p, const Deadline<kDiag> &dl,
                                           const Ring &ring, uint32_t tmem, uint32_t scratch_u32,
                                           const ProjItem &it, uint32_t w_full, uint32_t w_free,
                                           uint32_t sfa_full, uint32_t acc_bar) {
  const uint32_t sfa = tmem + kTmemProjSfa, sfb = tmem + kTmemProjSfb;
  // The weight scale atoms go to tensor memory before the activation is waited for: they landed
  // long before it, so only the activation's scale copies stay ahead of the MMAs.
  mbar_wait<kDiag>(p, dl, 0x710u, sfa_full, 0u);
  tc_fence_after();
  for (int b = 0; b < it.blocks; ++b)
    tc_copy_sf(sfa + 4u * uint32_t(b), scratch_u32 + kWeightScale + uint32_t(b) * kSfAtomBytes);
  // Block 0 with every scale atom.
  mbar_wait<kDiag>(p, dl, 0x711u, ring.full_bar(0u), Ring::phase(0u));
  tc_fence_after();
  for (int b = 0; b < it.blocks; ++b)
    for (int t = 0; t < kTokenTiles; ++t)
      tc_copy_sf(sfb + kTmemSfbBlockCols * uint32_t(b) + 4u * uint32_t(t),
                 scratch_u32 + kActScale + uint32_t(b) * kActBlockAtomBytes +
                     uint32_t(t) * kSfAtomBytes);
  const uint32_t d = tmem + kTmemProjAcc;
#pragma unroll 1
  for (int b = 0; b < it.blocks; ++b) {
    const uint32_t item = uint32_t(b), wb = uint32_t(b % kWBufs);
    if (b > 0)
      mbar_wait<kDiag>(p, dl, 0x100u | (item & 0xffu), ring.full_bar(item), Ring::phase(item));
    mbar_wait<kDiag>(p, dl, 0x713u, w_full + 8u * wb, uint32_t(b / kWBufs) & 1u);
    tc_fence_after();
    const uint64_t a = sw128_desc(scratch_u32 + kWImage + wb * kBlockBytes);
    const uint64_t x = sw128_desc(ring.slot(item));
#pragma unroll
    for (int k = 0; k < 4; ++k)
      mma_mxf8<kTokens>(d, a + 2 * k, x + 2 * k, sfa + 4u * uint32_t(b),
                        sfb + kTmemSfbBlockCols * uint32_t(b), (b | k) != 0, uint32_t(k));
    tc_commit(w_free + 8u * wb);
    tc_commit(ring.empty_bar(item));
  }
  tc_commit(acc_bar);
}
// The item's issuing thread on worker warp 0 (one elected lane), then every worker thread waits for
// the accumulator.
template <bool kDiag>
__device__ __forceinline__ void run_proj(const Params &p, const Deadline<kDiag> &dl,
                                         const Ring &ring, uint32_t tmem, uint32_t scratch_u32,
                                         const ProjItem &it, uint32_t w_full, uint32_t w_free,
                                         uint32_t sfa_full, uint32_t acc_bar, int warp, int lane) {
  if (warp == 0 && lane == 0)
    issue_proj<kDiag>(p, dl, ring, tmem, scratch_u32, it, w_full, w_free, sfa_full, acc_bar);
  __syncwarp();
  mbar_wait<kDiag>(p, dl, 0x712u, acc_bar, 0u);
  tc_fence_after();
}
// Partials of (head, K split): FP32 [token][row].
__device__ __forceinline__ float *part_ptr(const Params &p, int head, int split) {
  return reinterpret_cast<float *>(p.arena + arena::kPartRec) +
         (size_t(head) * kMaxSplits + split) * (size_t(kTokens) * kTileM);
}
// The accumulator (lane = weight row, column = token) as untagged FP32 partials of head it.head
// (the caller releases the head's partial counter after a worker barrier). Worker warp w reads the
// lanes of quadrant w % 4; groups take the 8-token column chunks round robin, four chunks per pass,
// all in flight before one wait. Each warp store covers 128 contiguous bytes (32 rows of one
// token).
constexpr int kTokenChunks = kTokens / 8;                                     // 17 .. 32
constexpr int kPartPasses = (kTokenChunks + 4 * kGroups - 1) / (4 * kGroups); // 2
__device__ __forceinline__ void store_partials(const Params &p, uint32_t tmem, const ProjItem &it,
                                               int warp, int lane) {
  const int quad = warp % kGroupWarps, row = 32 * quad + lane, group = warp / kGroupWarps;
  float *base = part_ptr(p, it.head, it.split);
  const uint32_t col = tmem + kTmemProjAcc + (uint32_t(32 * quad) << 16);
#pragma unroll 1
  for (int pass = 0; pass < kPartPasses; ++pass) {
    uint32_t v[4][8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c = group + kGroups * (4 * pass + j);
      if (c < kTokenChunks)
        tmem_ld8_nowait(col + uint32_t(8 * c), v[j]);
    }
    tmem_wait_ld();
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c = group + kGroups * (4 * pass + j);
      if (c < kTokenChunks) {
#pragma unroll
        for (int i = 0; i < 8; ++i)
          base[size_t(8 * c + i) * kTileM + row] = __uint_as_float(v[j][i]);
      }
    }
  }
}

// A head's split partials of one token (kSplits x 512 B: four 128-byte lines per split) dropped
// from L2 once this warp has read them: each line has exactly one reader per call, nothing polls
// it, and the next call's PROJ item rewrites all of it before its PartReady release, so the dead
// FP32 partials are never written back to HBM. Lane i takes lines i, i + 32, .. (the caller orders
// every lane's reads of the lines before this: __syncwarp or a barrier).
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
    for (int i = 0; i < 4; ++i)
      q[i] = __fmul_rn(__fmul_rn(v[i], inv_gs), inv_rs);
  }
  const uint16_t codes = f32x4_to_e2m1x4(q[0], q[1], q[2], q[3]);
  const int64_t page = slot / kPage, row = slot % kPage;
  *reinterpret_cast<uint16_t *>(data + page * data_stride + row * (kHeadDim / 2) + 2 * lane) =
      codes;
  if ((lane & 3) == 0)
    scale[page * scale_stride + row * (kHeadDim / 16) + lane / 4] = uint8_t(byte);
}

// The finisher's per-token inputs (lane: dims 4 lane .. 4 lane + 3), loaded after NORM (the head
// gammas are loaded by idx_finish itself, ahead of its first partial-counter wait: not held through
// the CTA's PROJ wait).
struct FinInputs {
  uint2 cosv, sinv; // NeoX RoPE of dims 0..63 (lanes < 16): four BF16 each, widened at use (fewer
                    // live registers)
  int64_t slot;
};
__device__ __forceinline__ float bf16x4_at(uint2 w, int i) {
  return i == 0 ? bf16_lo(w.x) : (i == 1 ? bf16_hi(w.x) : (i == 2 ? bf16_lo(w.y) : bf16_hi(w.y)));
}
struct FinGammas {
  float qi[4], ki[4], k[4]; // the head RMSNorm gammas of QI, KI and K (V has none)
};
// The head_norm gamma of K, QI or KI (the Q heads read theirs in q_gamma).
__device__ __forceinline__ int norm_index(int head) {
  return head == kHeadK ? 1 : (head == kHeadQi ? 2 : 3);
}
// The finisher's work over the 16 worker warps: warp w serves token 32 j + 2 w + half of the task's
// request group j (warps past the group's tokens are idle).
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
    in.cosv =
        *reinterpret_cast<const uint2 *>(cs + base); // 8-byte aligned: base % 4 == 0, rows of 128 B
    in.sinv = *reinterpret_cast<const uint2 *>(cs + 32 + base);
  }
}

// Head RMSNorm with (1 + g), then NeoX RoPE on dims 0..63 (lane l < 8 pairs with lane l + 8).
__device__ __forceinline__ void norm_rope(const Params &p, const float (&g)[4], const FinInputs &in,
                                          int lane, float (&v)[4]) {
  {
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      ss = __fmaf_rn(v[i], v[i], ss);
    ss = warp_sum(ss);
    const float inv = __frcp_rn(__fsqrt_rn(__fadd_rn(__fdiv_rn(ss, float(kHeadDim)), p.head_eps)));
#pragma unroll
    for (int i = 0; i < 4; ++i)
      v[i] = __fmul_rn(__fmul_rn(v[i], inv), __fadd_rn(1.f, g[i]));
    // NeoX RoPE on dims 0..63: lane l < 8 pairs with lane l + 8.
    float partner[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
      partner[i] = __shfl_xor_sync(0xffffffffu, v[i], 8);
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
// Head RMSNorm (not V), NeoX RoPE (not V), then E4M3 QI or an NVFP4 cache row. px_tag != 0: the
// token's request is CP4 (QI also to the other ranks' peer-exchange copies as LL records stamped
// px_tag, this call's PX epoch).
__device__ __forceinline__ void finish_head(const Params &p, int head, const float (&g)[4],
                                            const FinInputs &in, int tok, int lane, float (&v)[4],
                                            uint32_t tag, uint64_t px_tag) {
  const int d0 = lane * 4;
  if (head != kHeadV)
    norm_rope(p, g, in, lane, v);
  if (head == kHeadQi) {
    const uint32_t q = f32x4_to_e4m3x4(v[0], v[1], v[2], v[3]);
    const size_t off = size_t(tok) * kHeadDim + d0;
    *reinterpret_cast<uint32_t *>(p.qi_out + off) = q;
    // The same bytes as tagged records for SCORE: lane 2m writes dims 8m .. 8m + 7.
    const uint32_t partner = __shfl_xor_sync(0xffffffffu, q, 1);
    if ((lane & 1) == 0) {
      st_rec(p.arena + arena::kQiRec + (size_t(tok) * (kHeadDim / 8) + lane / 2) * 16, q, partner,
             0u, tag);
      if (px_tag != 0ull) {
#pragma unroll 1
        for (int r = 1; r < kWorld; ++r) {
          const int dst = (p.tp_rank + r) & (kWorld - 1);
          cp4::st_ll(cp4::payload(p, dst) + cp4::qi_off(px_tag, p.tp_rank, tok, lane / 2),
                     uint64_t(q) | (uint64_t(partner) << 32), px_tag);
        }
      }
    }
  } else {
    const int64_t slot = in.slot;
    if (slot >= 0) {
      // One copy of the row store for the three caches (the head selects the cache).
      const bool k = head == kHeadK, vh = head == kHeadV;
      store_nvfp4_row(k ? p.k_data : (vh ? p.v_data : p.ki_data),
                      k ? p.k_scale : (vh ? p.v_scale : p.ki_scale),
                      k ? p.k_data_stride : (vh ? p.v_data_stride : p.ki_data_stride),
                      k ? p.k_scale_stride : (vh ? p.v_scale_stride : p.ki_scale_stride), slot,
                      lane, v, k ? p.k_global : (vh ? p.v_global : p.ki_global));
      // Later TMA / bulk copies in other CTAs read these rows through the async proxy.
      fence_proxy_async_global();
    }
  }
}

// The 12 split partials of (head, token), rows d0 .. d0 + 3 of this lane: one 16-byte load per
// split, all in flight, once the head's partial counter (one release per K split) is acquired;
// summed in split order.
template <bool kDiag, int kSplits>
__device__ __forceinline__ void load_sum_partials(const Params &p, const Deadline<kDiag> &dl,
                                                  int head, int tok, uint64_t epoch, int tid,
                                                  float (&v)[4]) {
  const int d0 = (tid & 31) * 4;
  Counter::at(p.arena, arena::kCntPartReady0 + head)
      .spin<kDiag>(p, dl, 0x50u + uint32_t(head), uint64_t(head_splits(head)) * epoch);
  const float *src = part_ptr(p, head, 0) + size_t(tok) * kTileM + d0;
  uint4 r[kSplits];
#pragma unroll
  for (int s = 0; s < kSplits; ++s)
    r[s] = ld_cg_128(src + size_t(s) * (size_t(kTokens) * kTileM));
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

// The same for two heads of one token (K and V of a finisher: both heads' split partials in one
// round trip).
template <bool kDiag, int kSplits>
__device__ __forceinline__ void load_sum_partials_2h(const Params &p, const Deadline<kDiag> &dl,
                                                     int head0, int head1, int tok, uint64_t epoch,
                                                     int tid, float (&v0)[4], float (&v1)[4]) {
  const int d0 = (tid & 31) * 4;
  Counter::at(p.arena, arena::kCntPartReady0 + head0)
      .spin<kDiag>(p, dl, 0x50u + uint32_t(head0), uint64_t(head_splits(head0)) * epoch);
  Counter::at(p.arena, arena::kCntPartReady0 + head1)
      .spin<kDiag>(p, dl, 0x50u + uint32_t(head1), uint64_t(head_splits(head1)) * epoch);
  const float *src0 = part_ptr(p, head0, 0) + size_t(tok) * kTileM + d0;
  const float *src1 = part_ptr(p, head1, 0) + size_t(tok) * kTileM + d0;
  uint4 r0[kSplits], r1[kSplits];
#pragma unroll
  for (int s = 0; s < kSplits; ++s)
    r0[s] = ld_cg_128(src0 + size_t(s) * (size_t(kTokens) * kTileM));
#pragma unroll
  for (int s = 0; s < kSplits; ++s)
    r1[s] = ld_cg_128(src1 + size_t(s) * (size_t(kTokens) * kTileM));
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

// The same for two tokens of one head (one counter acquire; both tokens' 16-byte loads of every
// split in flight at once, 2 x 6 loads at most: 48 registers). !two: tok1's results are tok0's
// (its loads repeat tok0's addresses). The splits are summed in split order.
template <bool kDiag, int kSplits>
__device__ __forceinline__ void
load_sum_partials2(const Params &p, const Deadline<kDiag> &dl, int head, int tok0, int tok1,
                   bool two, uint64_t epoch, int tid, float (&v0)[4], float (&v1)[4]) {
  static_assert(kSplits <= 6, "at most 2 x 6 loads in flight");
  const int d0 = (tid & 31) * 4;
  Counter::at(p.arena, arena::kCntPartReady0 + head)
      .spin<kDiag>(p, dl, 0x50u + uint32_t(head), uint64_t(head_splits(head)) * epoch);
  const float *src0 = part_ptr(p, head, 0) + size_t(tok0) * kTileM + d0;
  const float *src1 = part_ptr(p, head, 0) + size_t(two ? tok1 : tok0) * kTileM + d0;
  uint4 r0[kSplits], r1[kSplits];
#pragma unroll
  for (int s = 0; s < kSplits; ++s)
    r0[s] = ld_cg_128(src0 + size_t(s) * (size_t(kTokens) * kTileM));
#pragma unroll
  for (int s = 0; s < kSplits; ++s)
    r1[s] = ld_cg_128(src1 + size_t(s) * (size_t(kTokens) * kTileM));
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

// The finisher CTA of request group j, half h (every worker thread calls): QI, then K and V, then
// KI of the group's tokens 2 w + h (warp w, one token each: a phase's split partials in one round
// trip; warps past the group's tokens idle but join the barriers). The QI records are pushed out
// once QI is finished (SCORE polls them), the K / V rows released after them (KvReady: every row's
// local page), the KI rows last (KiReady: only SCORE pages that may hold this call's rows wait for
// it). ki_late: no request of this call has history pages (no SCORE page anywhere, so nothing in
// this call waits for KiReady or reads the new KI rows): the KI phase is left to idx_finish_ki,
// after the CTA's rows and OPROJ jobs. px_state: shared memory {u64 the call's PX epoch, u32 its
// CP4 requests' mask}, written by the issue warp before head_ready's arrival (read in the QI phase,
// after the QI partials: head_ready completed long before).
template <bool kDiag>
__device__ __forceinline__ void idx_finish(const Params &p, const Deadline<kDiag> &dl,
                                           const FinishTask &task, const FinInputs &fin,
                                           uint64_t epoch, uint32_t tag, uint32_t px_state,
                                           uint32_t head_ready, int tid, bool ki_late) {
  const int lane = tid & 31, warp = tid >> 5;
  const bool active = fin_active(task, warp);
  const int tok = fin_token(task, warp);
  FinGammas g;
  fin_gammas(p, lane, g); // in flight during the first partial-counter wait
  const int phases = ki_late ? 2 : 3;
  // The three phases through one copy of the head finish (rolled: the finisher runs once per call).
#pragma unroll 1
  for (int ph = 0; ph < phases; ++ph) {
    if (active) {
      float v[4], w[4];
      if (ph == 1)
        load_sum_partials_2h<kDiag, kKvSplits>(p, dl, kHeadK, kHeadV, tok, epoch, tid, v, w);
      else
        load_sum_partials<kDiag, kIdxSplits>(p, dl, ph == 0 ? kHeadQi : kHeadKi, tok, epoch, tid,
                                             v);
      const int nh = ph == 1 ? 2 : 1;
      // The token's request is CP4: its QI goes to the other ranks as well (px_tag: the call's PX
      // epoch).
      uint64_t px_tag = 0ull;
      if (ph == 0) {
        mbar_wait<kDiag>(p, dl, 0x7c8u, head_ready, 0u);
        if ((lds_u32(px_state + 8u) >> (tok / kRows)) & 1u) {
          const uint2 pe = lds_64(px_state);
          px_tag = uint64_t(pe.x) | (uint64_t(pe.y) << 32);
        }
      }
#pragma unroll 1
      for (int i = 0; i < nh; ++i) {
        const int head = ph == 0 ? kHeadQi : (ph == 2 ? kHeadKi : (i == 0 ? kHeadK : kHeadV));
        float x[4], gg[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          x[e] = i == 0 ? v[e] : w[e];
          gg[e] = ph == 0 ? g.qi[e] : (ph == 2 ? g.ki[e] : g.k[e]);
        }
        finish_head(p, head, gg, fin, tok, lane, x, tag, ph == 0 ? px_tag : 0ull);
      }
    }
    worker_sync();
    if (tid == 0) {
      if (ph == 0) {
        fence_acq_rel_gpu(); // pushes the QI records out at once (SCORE polls them)
      } else {
        // K / V cache rows (KvReady), then KI rows (KiReady): later page copies of other CTAs wait
        // for these counters.
        uint64_t *c[1] = {
            Counter::at(p.arena, ph == 1 ? arena::kCntKvReady : arena::kCntKiReady).word};
        release_counters(c, 1);
      }
    }
  }
  // Every phase's partials were read (each phase's barrier): dropped from L2 once, after the last
  // phase's release (no discard between the phases, which other CTAs wait for).
  if (active) {
    discard_partials<kIdxSplits>(p, kHeadQi, tok, lane);
    discard_partials<kKvSplits>(p, kHeadK, tok, lane);
    discard_partials<kKvSplits>(p, kHeadV, tok, lane);
    if (phases == 3)
      discard_partials<kIdxSplits>(p, kHeadKi, tok, lane);
  }
}

// Whether no request of the call has history pages (every SCORE range is empty): the same answer on
// every thread (kv read from the call's kv_len, as the SCORE ranges are; or from its copy in shared
// memory once work_ready was observed).
__device__ __forceinline__ bool no_history_pages(const Params &p, int lane) {
  const int kv = lane < kBatch ? __ldg(p.kv_len + lane) : 0;
  return !__any_sync(0xffffffffu, history_pages(kv) > 0);
}
__device__ __forceinline__ bool no_history_pages(const int (&kv)[kBatch], int lane) {
  return !__any_sync(0xffffffffu, lane < kBatch && history_pages(kv[lane < kBatch ? lane : 0]) > 0);
}
// The KI phase of a finisher CTA left to after its rows and OPROJ jobs (idx_finish with ki_late),
// ahead of its FINAL token's mailbox wait: the inputs re-read, then the same head finish and the
// CTA's single KiReady release of the call (every worker thread calls).
template <bool kDiag>
__device__ __forceinline__ void idx_finish_ki(const Params &p, const Deadline<kDiag> &dl,
                                              const FinishTask &task, uint64_t epoch, uint32_t tag,
                                              int tid) {
  const int lane = tid & 31, warp = tid >> 5;
  const bool active = fin_active(task, warp);
  const int tok = fin_token(task, warp);
  if (active) {
    FinInputs fin;
    fin_prefetch(p, tok, lane, fin);
    float g[4], v[4];
    fin_gamma(p, kHeadKi, lane, g);
    load_sum_partials<kDiag, kIdxSplits>(p, dl, kHeadKi, tok, epoch, tid, v);
    finish_head(p, kHeadKi, g, fin, tok, lane, v, tag, 0ull);
  }
  worker_sync();
  if (tid == 0) {
    uint64_t *c[1] = {Counter::at(p.arena, arena::kCntKiReady).word};
    release_counters(c, 1);
  }
  if (active)
    discard_partials<kIdxSplits>(p, kHeadKi, tok, lane);
}

// Row CTA (row = token tok): the 16 Q heads of its token (warp w: head w): split partials summed in
// split order, head RMSNorm, NeoX RoPE, E4M3 -> q_out and the row's Q tile [16 heads][128 B]
// (SW128) at the stash offset for the CTA's ATTN (kQStash: the primary row, kQStash2: an owner's
// overflow row). The gamma and RoPE row are loaded before the partial counter is acquired. Both
// stashes are free from the end of PROJ through SCORE and TOPK (see attn::copy_row_q): after TOPK's
// page table (score::kTopkTable .. + kMaxPages * 4 = 40960) and before SCORE's QI tiles.
constexpr uint32_t kQStash = 40960u;
constexpr uint32_t kQStash2 = kQStash + kHeads * kHeadDim; // 43008
static_assert(kQStash % 1024 == 0 && kQStash2 % 1024 == 0 &&
                  kQStash2 + kHeads * kHeadDim <= kQiTile,
              "the Q stashes lie before SCORE's QI tiles");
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
    in.cosv =
        *reinterpret_cast<const uint2 *>(cs + base); // 8-byte aligned: base % 4 == 0, rows of 128 B
    in.sinv = *reinterpret_cast<const uint2 *>(cs + 32 + base);
  }
}
__device__ __forceinline__ void q_store(const Params &p, uint8_t *scratch, int tok, uint32_t stash,
                                        int head, int lane, const float (&v)[4]) {
  const int d0 = lane * 4;
  const uint32_t q = f32x4_to_e4m3x4(v[0], v[1], v[2], v[3]);
  const size_t off = (size_t(tok) * kHeads + head) * kHeadDim + d0;
  *reinterpret_cast<uint32_t *>(p.q_out + off) = q;
  *reinterpret_cast<uint32_t *>(scratch + stash + sw128_offset(head, d0)) = q;
}
// tok0 into kQStash and, for an owner (two), tok1 (its overflow row) into kQStash2: both tokens'
// partials in flight at once.
template <bool kDiag>
__device__ __forceinline__ void finish_row_q(const Params &p, const Deadline<kDiag> &dl,
                                             uint8_t *scratch, int tok0, int tok1, bool two,
                                             uint64_t epoch, int tid) {
  const int lane = tid & 31, head = tid >> 5;
  FinInputs in0, in1;
  float gamma[4]; // the Q heads' gamma (both tokens)
  q_gamma(p, lane, gamma);
  q_inputs(p, tok0, lane, in0);
  if (two)
    q_inputs(p, tok1, lane, in1);
  float v0[4], v1[4];
  load_sum_partials2<kDiag, kQSplits>(p, dl, head, tok0, tok1, two, epoch, tid, v0, v1);
  // One copy of the per-token finish for both tokens (rolled).
  const int ntok = two ? 2 : 1;
#pragma unroll 1
  for (int t = 0; t < ntok; ++t) {
    float x[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
      x[i] = t == 0 ? v0[i] : v1[i];
    FinInputs in;
    in.cosv = t == 0 ? in0.cosv : in1.cosv;
    in.sinv = t == 0 ? in0.sinv : in1.sinv;
    norm_rope(p, gamma, in, lane, x);
    q_store(p, scratch, t == 0 ? tok0 : tok1, t == 0 ? kQStash : kQStash2, head, lane, x);
  }
  // The tokens' partials of this head were read by this warp (summed above): dropped from L2.
  __syncwarp();
  discard_partials<kQSplits>(p, head, tok0, lane);
  if (two)
    discard_partials<kQSplits>(p, head, tok1, lane);
}

} // namespace mega_attention_b17_32_long::MEGA_ATTENTION_NS::proj
