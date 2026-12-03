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

namespace mega_attention_b13_16::MEGA_ATTENTION_NS::proj {

// ---- NORM ---------------------------------------------------------------------------
// The RMS statistic in the mega kernel's FP32 order (256 consumer threads, 3 vectors of 8 each,
// warp sums, the 8 warps in order), then the token's MXFP8 quantization by the worker threads (4
// per K32 group, 8 values each): E4M3 bytes into the arena activation [token][6144] (read by TMA)
// and UE8M0 scales into the per-K128-block 128x4 atoms; the CTA then arrives on XqReady.
constexpr uint32_t kSumsq = 0; // f32 [8 per token]
// The token of NORM CTA c (c = cta - kNormCtaBase) served by worker thread tid: token
// kNormTokensPerCta x c + h, h = tid / kNormTokenThreads (thread t = tid % kNormTokenThreads of
// that token).
__device__ __forceinline__ int norm_token(int c, int tid) {
  return c * kNormTokensPerCta + tid / kNormTokenThreads;
}
// The task's global loads (the row for the RMS statistic and the token's values / gammas), issued
// before the CTA's setup barrier so that their latency overlaps the setup (epoch read, barrier
// init, TMEM alloc).
struct NormLoads {
  uint4 v[kHidden / 8 / kConsumerThreads];
  uint4 xv[kNormPasses], gv[kNormPasses]; // pass j: K32 group (t / 4) + kNormGroupsPerPass j
};
__device__ __forceinline__ void norm_load(const Params &p, int c, int tid, NormLoads &l) {
  constexpr int kPer = kHidden / 8 / kConsumerThreads; // 3
  const int token = norm_token(c, tid), t = tid % kNormTokenThreads;
  if (t < kConsumerThreads) {
    const uint4 *row = reinterpret_cast<const uint4 *>(p.layer_input + size_t(token) * kHidden);
#pragma unroll
    for (int i = 0; i < kPer; ++i)
      l.v[i] = ldg_nc_128(row + t + i * kConsumerThreads);
  }
  const int part = tid & 3;
  if constexpr (kNormTokensPerCta == 2) {
    // Two tokens per CTA: pass j's K32 group (t / 4) + 64 j, part t % 4 covers elements 8 t + 2048
    // j .. + 7, the RMS vector v[j] this thread loaded above (no second load of the row); only the
    // gammas.
    static_assert(kNormTokensPerCta != 2 || (kNormPasses == kHidden / 8 / kConsumerThreads &&
                                             kNormGroupsPerPass * 4 == kConsumerThreads),
                  "pass j of a two-token CTA quantizes RMS vector j");
#pragma unroll
    for (int j = 0; j < kNormPasses; ++j)
      l.gv[j] = ldg_nc_128(p.input_norm + 8 * t + kHidden / kNormPasses * j);
  } else {
#pragma unroll
    for (int j = 0; j < kNormPasses; ++j) {
      const int group = (t >> 2) + kNormGroupsPerPass * j;
      l.xv[j] = make_uint4(0u, 0u, 0u, 0u);
      l.gv[j] = make_uint4(0u, 0u, 0u, 0u);
      if (group < kHidden / 32) {
        const int k = group * 32 + part * 8;
        l.xv[j] = ldg_nc_128(p.layer_input + size_t(token) * kHidden + k);
        l.gv[j] = ldg_nc_128(p.input_norm + k);
      }
    }
  }
}
// landed: one arrival once every global load of the task has landed (the producer then prefetches
// its weights); published: one arrival once the tokens are published (the producer then streams the
// weights into the ring).
__device__ __forceinline__ void norm_slice(const Params &p, uint8_t *scratch, int c, int tid,
                                           int warp, int lane, const NormLoads &l, uint32_t landed,
                                           uint32_t published) {
  const int token = norm_token(c, tid), t = tid % kNormTokenThreads;
  // Token h's consumer warps are 8 h .. 8 h + 7 (its sums sumsq[8 h ..]); one token: warps 0..7.
  const int h = tid / kNormTokenThreads;
  float *sumsq = reinterpret_cast<float *>(scratch + kSumsq);
  if (t < kConsumerThreads) {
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
  if (tid == 0)
    mbar_arrive(landed);
  float total = 0.f;
#pragma unroll
  for (int w = 0; w < kConsumerWarps; ++w)
    total = __fadd_rn(total, sumsq[kConsumerWarps * h + w]);
  const float r = __frcp_rn(__fsqrt_rn(__fadd_rn(__fdiv_rn(total, float(kHidden)), p.input_eps)));
#pragma unroll
  for (int j = 0; j < kNormPasses; ++j) {
    const int group = (t >> 2) + kNormGroupsPerPass * j;
    if (group >= kHidden / 32)
      continue;
    const int k = group * 32 + part * 8;
    const uint4 xv = kNormTokensPerCta == 2 ? l.v[j] : l.xv[j], gv = l.gv[j];
    const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w}, gw[4] = {gv.x, gv.y, gv.z, gv.w};
    float y[8];
    if constexpr (kNormTokensPerCta == 2) {
      // The same RN operations as below on packed pairs (each lane of a .f32x2 operation is the
      // scalar IEEE result; cvt.rn.bf16x2 rounds each lane as __float2bfloat16_rn).
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 g1 =
            add2_rn(make_float2(1.f, 1.f), make_float2(bf16_lo(gw[i]), bf16_hi(gw[i])));
        const float2 xr = mul2_rn(make_float2(bf16_lo(xw[i]), bf16_hi(xw[i])), make_float2(r, r));
        const float2 v2 = mul2_rn(xr, g1);
        const uint32_t b = f32x2_to_bf16x2_rn(v2.x, v2.y);
        y[2 * i] = bf16_lo(b);
        y[2 * i + 1] = bf16_hi(b);
      }
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        y[2 * i] =
            bf16_round(__fmul_rn(__fmul_rn(bf16_lo(xw[i]), r), __fadd_rn(1.f, bf16_lo(gw[i]))));
        y[2 * i + 1] =
            bf16_round(__fmul_rn(__fmul_rn(bf16_hi(xw[i]), r), __fadd_rn(1.f, bf16_hi(gw[i]))));
      }
    }
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      amax = fmaxf(amax, fabsf(y[i]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const uint32_t code = ue8m0_round_up(__fdiv_rn(amax, 448.f));
    const float inv = ue8m0_inverse(code);
    uint2 q8;
    if constexpr (kNormTokensPerCta == 2) {
      const float2 s01 = mul2_rn(make_float2(y[0], y[1]), make_float2(inv, inv));
      const float2 s23 = mul2_rn(make_float2(y[2], y[3]), make_float2(inv, inv));
      const float2 s45 = mul2_rn(make_float2(y[4], y[5]), make_float2(inv, inv));
      const float2 s67 = mul2_rn(make_float2(y[6], y[7]), make_float2(inv, inv));
      q8 = make_uint2(f32x4_to_e4m3x4(s01.x, s01.y, s23.x, s23.y),
                      f32x4_to_e4m3x4(s45.x, s45.y, s67.x, s67.y));
    } else {
      q8 = make_uint2(f32x4_to_e4m3x4(__fmul_rn(y[0], inv), __fmul_rn(y[1], inv),
                                      __fmul_rn(y[2], inv), __fmul_rn(y[3], inv)),
                      f32x4_to_e4m3x4(__fmul_rn(y[4], inv), __fmul_rn(y[5], inv),
                                      __fmul_rn(y[6], inv), __fmul_rn(y[7], inv)));
    }
    *reinterpret_cast<uint2 *>(p.arena + arena::kXq + size_t(token) * kHidden + k) = q8;
    if (part == 0)
      p.arena[arena::kXqAtoms + size_t(k / kBlockK) * kSfAtomBytes +
              sf_atom_offset(token, (k / 32) % 4)] = uint8_t(code);
  }
  // PROJ reads the image through TMA and bulk copies: its producer orders them after its XqReady
  // acquire with a proxy fence, which the release / acquire chain carries back to these stores.
  worker_sync();
  if (tid == 0) {
    if constexpr (arena::kTwoXqReadyCopies) {
      uint64_t *w[2] = {Counter::at(p.arena, arena::kCntXqReady).word,
                        Counter::at(p.arena, arena::kCntXqReady1).word};
      release_counters(w, 2);
    } else {
      Counter::at(p.arena, arena::kCntXqReady).arrive_one();
    }
    mbar_arrive(published); // the producer then streams the weights into the ring
  }
}

// ---- PROJ ---------------------------------------------------------------------------
// One issuing thread for the item: the weight and the operand's scale atoms into tensor memory,
// then per K128 block (two per ring slot) 4 x K32 block-scaled MMAs into the item's kTokens
// accumulator columns, in block order (one FP32 accumulation chain), then acc_bar. The operand
// image holds one box of 4 blocks: the item moves its weight blocks 4..7 into tensor memory
// (box_free commit), its box 1 then lands in ring slots 2..3 (act_full[1]) and blocks 4..7 multiply
// from tensor memory; its slots are released once every product is complete. Ring item of slot s:
// item0 + s (slots = blocks / 2).
template <bool kDiag>
__device__ __forceinline__ void
issue_proj_tile(const Params &p, const Deadline<kDiag> &dl, const Ring &ring, uint32_t tmem,
                uint32_t scratch_u32, const ProjItem &it, uint32_t act_full, uint32_t sfa_full,
                uint32_t acc_bar, uint32_t item0, uint32_t weight_scale, uint32_t box_free) {
  const uint32_t sfa = tmem + kTmemProjSfa;
  const uint32_t sfb = tmem + kTmemProjSfb;
  const int slots = it.blocks / kBlocksPerSlot;
  // The weight scale atoms go to tensor memory before the activation is waited for: they landed
  // long before it, so only the activation's scale copies stay ahead of the MMAs.
  mbar_wait<kDiag>(p, dl, 0x710u, sfa_full, 0u);
  tc_fence_after();
  for (int b = 0; b < it.blocks; ++b)
    tc_copy_sf(sfa + 4u * uint32_t(b), scratch_u32 + weight_scale + uint32_t(b) * kSfAtomBytes);
  const uint32_t d = tmem + kTmemProjAcc;
  // Weight blocks 4..7 (ring slots 2..3) into tensor memory as soon as they land, then ring slots
  // 2..3 take the activation's box 1 (box_free: the copies completed) while box 0 lands in the
  // scratch.
#pragma unroll 1
  for (int s = kXqBoxBlocks / kBlocksPerSlot; s < slots; ++s) {
    const uint32_t item = item0 + uint32_t(s);
    mbar_wait<kDiag>(p, dl, 0x100u | (item & 0xffu), ring.full_bar(item), Ring::phase(item));
    tc_fence_after();
#pragma unroll
    for (int j = 0; j < kBlocksPerSlot; ++j) {
      const int b = s * kBlocksPerSlot + j - kXqBoxBlocks;
      const uint64_t a = sw128_desc(ring.slot(item) + uint32_t(j) * kBlockBytes);
#pragma unroll
      for (int k = 0; k < 4; ++k)
        tc_copy_128x256b(tmem + kTmemProjW + 32u * uint32_t(b) + 8u * uint32_t(k), a + 2 * k);
    }
  }
  tc_commit(box_free);
  mbar_wait<kDiag>(p, dl, 0x711u, act_full, 0u); // box 0 with every scale atom
  tc_fence_after();
  for (int b = 0; b < it.blocks; ++b)
    tc_copy_sf(sfb + 4u * uint32_t(b), scratch_u32 + kActScale + b * kSfAtomBytes);
  for (int s = 0; s < slots; ++s) {
    const uint32_t item = item0 + uint32_t(s);
    if (s * kBlocksPerSlot == kXqBoxBlocks) {
      // Box 1 in ring slots 2..3, weight blocks 4..7 in tensor memory (TS form), the same
      // accumulation chain.
      mbar_wait<kDiag>(p, dl, 0x713u, act_full + 8u, 0u);
      tc_fence_after();
#pragma unroll 1
      for (int b = kXqBoxBlocks; b < it.blocks; ++b) {
        const uint64_t x =
            sw128_desc(ring.base + 2u * kSlotBytes + uint32_t(b - kXqBoxBlocks) * (kTokens * 128));
#pragma unroll
        for (int k = 0; k < 4; ++k)
          mma_mxf8_ta<kTokens>(
              d, tmem + kTmemProjW + 32u * uint32_t(b - kXqBoxBlocks) + 8u * uint32_t(k), x + 2 * k,
              sfa + 4u * uint32_t(b), sfb + 4u * uint32_t(b), true, uint32_t(k));
      }
      for (int r = 0; r < slots; ++r)
        tc_commit(ring.empty_bar(item0 + uint32_t(r))); // every slot read
      break;
    }
    mbar_wait<kDiag>(p, dl, 0x100u | (item & 0xffu), ring.full_bar(item), Ring::phase(item));
    tc_fence_after();
#pragma unroll
    for (int j = 0; j < kBlocksPerSlot; ++j) {
      const int b = s * kBlocksPerSlot + j;
      const uint64_t a = sw128_desc(ring.slot(item) + uint32_t(j) * kBlockBytes);
      const uint64_t x =
          sw128_desc(scratch_u32 + kActImage + uint32_t(b % kXqBoxBlocks) * (kTokens * 128));
#pragma unroll
      for (int k = 0; k < 4; ++k)
        mma_mxf8<kTokens>(d, a + 2 * k, x + 2 * k, sfa + 4u * uint32_t(b), sfb + 4u * uint32_t(b),
                          (b | k) != 0, uint32_t(k));
    }
  }
  tc_commit(acc_bar);
}
// The item's issuing thread on worker warp 0 (lane 0), then every worker thread waits for the
// accumulator.
template <bool kDiag>
__device__ __forceinline__ void
run_proj_parts(const Params &p, const Deadline<kDiag> &dl, const Ring &ring, uint32_t tmem,
               uint32_t scratch_u32, const ProjItem &it, uint32_t act_full, uint32_t sfa_full,
               uint32_t acc_bar, uint32_t item0, uint32_t weight_scale, uint32_t box_free, int warp,
               int lane) {
  if (warp == 0 && lane == 0)
    issue_proj_tile<kDiag>(p, dl, ring, tmem, scratch_u32, it, act_full, sfa_full, acc_bar, item0,
                           weight_scale, box_free);
  __syncwarp();
  mbar_wait<kDiag>(p, dl, 0x712u, acc_bar, 0u);
  tc_fence_after();
}
// Partials of (head, K split): FP32 [token][row].
__device__ __forceinline__ float *part_ptr(const Params &p, int head, int split) {
  return reinterpret_cast<float *>(p.arena + arena::kPartRec) +
         (size_t(head) * kMaxSplits + split) * (size_t(kTokens) * kTileM);
}
// The item's accumulator (lane = weight row, column = token) as untagged FP32 partials of head
// it.head (the caller releases the head's partial counter after a worker barrier). Worker warp w
// reads the lanes of quadrant w % 4; groups take the 8-token column chunks round robin. Each warp
// store covers 128 contiguous bytes (32 rows of one token).
// The warp's four chunks (c = group + 4 j <= 15: inside the accumulator's 128 columns) are loaded
// unconditionally, all in flight before one wait; chunks past the tokens are not stored.
__device__ __forceinline__ void store_partials(const Params &p, uint32_t tmem, const ProjItem &it,
                                               int warp, int lane) {
  const int quad = warp % kGroupWarps, row = 32 * quad + lane, group = warp / kGroupWarps;
  static_assert(kTokens / 8 <= 4 * kGroups && int(kTmemProjTile) >= 8 * 4 * kGroups,
                "four chunks per warp");
  float *base = part_ptr(p, it.head, it.split);
  uint32_t v[4][8];
  const uint32_t col = tmem + kTmemProjAcc + (uint32_t(32 * quad) << 16);
#pragma unroll
  for (int j = 0; j < 4; ++j)
    tmem_ld8_nowait(col + uint32_t(8 * (group + kGroups * j)), v[j]);
  tmem_wait_ld();
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int c = group + kGroups * j;
    if (c < kTokens / 8) {
#pragma unroll
      for (int i = 0; i < 8; ++i)
        base[size_t(8 * c + i) * kTileM + row] = __uint_as_float(v[j][i]);
    }
  }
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

// Per-token inputs of the head finish that do not depend on the projection; loaded before the
// finisher polls its head's partials. Lane owns dims 4 lane .. 4 lane + 3.
struct FinInputs {
  float gamma[4], gamma1[4]; // the task's first / second head (K: k_norm)
  float cosv[4], sinv[4];    // NeoX RoPE of dims 0..63 (lanes < 16)
  int64_t slot;
  int kv; // the token's request length (CP4, the context-parallel indexer mode: cp4::request_cp4)
};
// The head_norm gamma (q, k, qi, ki) of a finisher head with RMSNorm: K, QI or KI.
__device__ __forceinline__ int norm_index(int head) {
  return head == kHeadK ? 1 : (head == kHeadQi ? 2 : 3);
}
// The finisher's work over the 16 worker warps: warp w serves token 16 j + w of the task's request
// pair j (warps past the pair's tokens are idle).
__device__ __forceinline__ int fin_token(const FinishTask &task, int warp) {
  return 2 * kRows * task.pair + warp;
}
__device__ __forceinline__ bool fin_active(const FinishTask &task, int warp) {
  return warp < pair_tokens(task.pair);
}
__device__ __forceinline__ void fin_prefetch(const Params &p, const FinishTask &task, int tok,
                                             int lane, FinInputs &in) {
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
  in.kv = __ldg(p.kv_len + tok / kRows);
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
        const float c = in.cosv[i], s = in.sinv[i];
        v[i] = lane < 8 ? __fsub_rn(__fmul_rn(v[i], c), __fmul_rn(partner[i], s))
                        : __fadd_rn(__fmul_rn(v[i], c), __fmul_rn(partner[i], s));
      }
    }
  }
}
// An indexer / cache head (QI, KI, K or V: the row CTAs finish the Q heads, finish_row_q): head
// RMSNorm (not V), NeoX RoPE (not V), then E4M3 QI or an NVFP4 cache row. A QI token of a CP4
// request (px_epoch != 0) also goes to the three peers as LL records (their CP4 SCORE tiles hold
// the four index heads).
__device__ __forceinline__ void finish_head(const Params &p, int head, const float (&g)[4],
                                            const FinInputs &in, int tok, int lane, float (&v)[4],
                                            uint32_t tag, uint64_t px_epoch = 0ull) {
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
      if (px_epoch != 0ull) {
        const uint64_t off = cp4::qi_offset(p, px_epoch, p.tp_rank, tok, lane / 2);
#pragma unroll
        for (int d = 1; d < kWorld; ++d)
          cp4::st_ll(p.tp_peer[(p.tp_rank + d) % kWorld] + off,
                     uint64_t(q) | (uint64_t(partner) << 32), px_epoch);
      }
    }
  } else {
    const int64_t slot = in.slot;
    if (slot >= 0) {
      if (head == kHeadK)
        store_nvfp4_row(p.k_data, p.k_scale, p.k_data_stride, p.k_scale_stride, slot, lane, v,
                        p.k_global);
      else if (head == kHeadV)
        store_nvfp4_row(p.v_data, p.v_scale, p.v_data_stride, p.v_scale_stride, slot, lane, v,
                        p.v_global);
      else
        store_nvfp4_row(p.ki_data, p.ki_scale, p.ki_data_stride, p.ki_scale_stride, slot, lane, v,
                        p.ki_global);
      // Later TMA / bulk copies in other CTAs read these rows through the async proxy.
      fence_proxy_async_global();
    }
  }
}

// The kSplits (6) split partials of (head, token), rows d0 .. d0 + 3 of this lane: one 16-byte load
// per split, all in flight, once the head's partial counter (one release per K split) is acquired;
// summed in split order.
// Then the warp's partial lines are discarded from L2 (no write-back of dead data): every 128-byte
// line of the partials (32 rows of one (head, split, token)) has exactly one reader per call (this
// warp: the token's row CTA for a Q head, the pair's finisher otherwise), is never polled (read
// after the PartReady acquire), and every later call rewrites it completely (the split CTA stores
// every token's rows) before its PartReady release; nothing else reads it.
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
  __syncwarp();         // every lane's loads have returned (their values are consumed above)
  if ((tid & 7) == 0) { // lane 8 k: the line of rows 32 k .. 32 k + 31 (128-byte aligned)
#pragma unroll
    for (int s = 0; s < kSplits; ++s)
      asm volatile(
          "discard.global.L2 [%0], 128;" ::"l"(src + size_t(s) * (size_t(kTokens) * kTileM))
          : "memory");
  }
}

// The finisher CTA of request pair j (every worker thread calls), in two steps: idx_finish_first
// finishes head 0 (QI or KI) of the pair's tokens (warp w: token 16 j + w; warps past the pair's
// tokens idle but join the barriers) and pushes out the QI records / releases the KI rows (KiReady)
// before the CTA's SCORE range; idx_finish_second finishes head 1 (K or V) and releases the K / V
// rows (KvReady) after it: only ATTN's page copies of new rows wait for KvReady, so the finisher
// CTAs start SCORE with the row CTAs. A QI token of a CP4 request (cp4::request_cp4 of its
// request's own length: the bit the work split computes) waits for work_ready, which publishes the
// call's peer-exchange epoch (px_epoch), before it sends its records to the peers; the other tokens
// do not wait for the CTA's work split.
template <bool kDiag>
__device__ __forceinline__ void idx_finish_first(const Params &p, const Deadline<kDiag> &dl,
                                                 const FinishTask &task, const FinInputs &fin,
                                                 uint64_t epoch, uint32_t tag, int tid,
                                                 uint32_t work_ready, const uint64_t *px_epoch) {
  const int lane = tid & 31, warp = tid >> 5;
  const bool active = fin_active(task, warp);
  const int tok = fin_token(task, warp);
  float v[4];
  if (active) {
    load_sum_partials<kDiag, kIdxSplits>(p, dl, task.heads[0], tok, epoch, tid, v);
    const bool send = task.heads[0] == kHeadQi && cp4::request_cp4(p, fin.kv);
    uint64_t pe = 0ull;
    if (send) {
      mbar_wait<kDiag>(p, dl, 0x741u, work_ready, 0u);
      pe = *reinterpret_cast<const volatile uint64_t *>(px_epoch);
    }
    finish_head(p, task.heads[0], fin.gamma, fin, tok, lane, v, tag, pe);
  }
  worker_sync();
  if (tid == 0) {
    if (task.heads[0] == kHeadQi) {
      fence_acq_rel_gpu(); // pushes the QI records out at once (SCORE polls them)
    } else {
      uint64_t *w[1] = {Counter::at(p.arena, arena::kCntKiReady).word};
      release_counters(w, 1);
    }
  }
}
template <bool kDiag>
__device__ __forceinline__ void idx_finish_second(const Params &p, const Deadline<kDiag> &dl,
                                                  const FinishTask &task, uint64_t epoch,
                                                  uint32_t tag, int tid) {
  const int lane = tid & 31, warp = tid >> 5;
  const bool active = fin_active(task, warp);
  const int tok = fin_token(task, warp);
  float v[4];
  if (active) {
    // The per-token inputs again (L2 hits): no registers held across the CTA's SCORE range.
    FinInputs fin;
    fin_prefetch(p, task, tok, lane, fin);
    load_sum_partials<kDiag, kKvSplits>(p, dl, task.heads[1], tok, epoch, tid, v);
    finish_head(p, task.heads[1], fin.gamma1, fin, tok, lane, v, tag);
  }
  worker_sync();
  if (tid == 0) {
    // K / V cache rows: later page copies of other CTAs wait for this counter.
    uint64_t *w[1] = {Counter::at(p.arena, arena::kCntKvReady).word};
    release_counters(w, 1);
  }
}

// Row CTA (row = token tok): the 16 Q heads of its token (warp w: head w): split partials summed in
// split order, head RMSNorm, NeoX RoPE, E4M3 -> q_out, and the row's Q tile [16 heads][128 B]
// (SW128) at q_stash for the CTA's ATTN. The gamma and RoPE row are loaded before the partial
// counter is acquired.
// Free from the end of PROJ through SCORE and TOPK (see attn::copy_row_q): after TOPK's page table
// (score::kTopkTable .. + kMaxPages * 4 = 40960).
constexpr uint32_t kQStash = 40960u;
static_assert(kQStash % 1024 == 0 && kQStash + kHeads * kHeadDim <= kQiTile,
              "the Q stash lies before SCORE's QI tiles");
template <bool kDiag>
__device__ __forceinline__ void finish_row_q(const Params &p, const Deadline<kDiag> &dl,
                                             uint8_t *scratch, int tok, uint64_t epoch, int tid) {
  const int lane = tid & 31, head = tid >> 5, d0 = lane * 4;
  FinInputs in;
  {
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
  }
  float v[4];
  load_sum_partials<kDiag, kQSplits>(p, dl, head, tok, epoch, tid, v);
  norm_rope(p, in.gamma, in, lane, v);
  const uint32_t q = f32x4_to_e4m3x4(v[0], v[1], v[2], v[3]);
  const size_t off = (size_t(tok) * kHeads + head) * kHeadDim + d0;
  *reinterpret_cast<uint32_t *>(p.q_out + off) = q;
  *reinterpret_cast<uint32_t *>(scratch + kQStash + sw128_offset(head, d0)) = q;
}

} // namespace mega_attention_b13_16::MEGA_ATTENTION_NS::proj
