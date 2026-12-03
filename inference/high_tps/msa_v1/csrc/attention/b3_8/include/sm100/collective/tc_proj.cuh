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

namespace attention_b3_8::ATTENTION_NS::proj {

// ---- NORM ---------------------------------------------------------------------------
// The RMS statistic in the mega kernel's FP32 order (256 consumer threads, 3 vectors of 8 each,
// warp sums, the 8 warps in order), then the slice's MXFP8 quantization by the worker threads (4
// per K32 group, 8 values each): E4M3 bytes into the arena activation [token][6144] (read by TMA)
// and UE8M0 scales into the per-K128-block 128x4 atoms (read by the PROJ stage kernel after its griddepcontrol.wait).
constexpr uint32_t kSumsq = 0;  // f32 [8]
// The task's global loads (the row for the RMS statistic and the slice's values / gammas), issued before
// the CTA's setup barrier so that their latency overlaps the setup (epoch read, barrier init, TMEM alloc).
struct NormLoads {
  uint4 v[kHidden / 8 / kConsumerThreads];
  uint4 xv, gv;
};
__device__ __forceinline__ void norm_load(const Params &p, int token, int slice, int tid, NormLoads &l) {
  constexpr int kPer = kHidden / 8 / kConsumerThreads;  // 3
  if (tid < kConsumerThreads) {
    const uint4 *row = reinterpret_cast<const uint4 *>(p.layer_input + size_t(token) * kHidden);
#pragma unroll
    for (int i = 0; i < kPer; ++i) l.v[i] = ldg_nc_128(row + tid + i * kConsumerThreads);
  }
  const int group = tid >> 2, part = tid & 3;
  l.xv = make_uint4(0u, 0u, 0u, 0u);
  l.gv = make_uint4(0u, 0u, 0u, 0u);
  if (group < kNormSliceK / 32) {
    const int k = slice * kNormSliceK + group * 32 + part * 8;
    l.xv = ldg_nc_128(p.layer_input + size_t(token) * kHidden + k);
    l.gv = ldg_nc_128(p.input_norm + k);
  }
}
// loads_done is set once every global load of the task has landed (the producer then streams weights).
__device__ __forceinline__ void norm_slice(const Params &p, uint8_t *scratch, int token, int slice, int tid,
                                           int warp, int lane, const NormLoads &l, volatile uint32_t *loads_done) {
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
  const int group = tid >> 2, part = tid & 3;
  const bool quantizer = group < kNormSliceK / 32;
  const int k = slice * kNormSliceK + group * 32 + part * 8;
  const uint4 xv = l.xv, gv = l.gv;
  worker_sync();
  if (tid == 0) *loads_done = 1u;
  float total = 0.f;
#pragma unroll
  for (int w = 0; w < kConsumerWarps; ++w) total = __fadd_rn(total, sumsq[w]);
  const float r = __frcp_rn(__fsqrt_rn(__fadd_rn(__fdiv_rn(total, float(kHidden)), p.input_eps)));
  if (quantizer) {
    const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w}, gw[4] = {gv.x, gv.y, gv.z, gv.w};
    float y[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      y[2 * j] = bf16_round(__fmul_rn(__fmul_rn(bf16_lo(xw[j]), r), __fadd_rn(1.f, bf16_lo(gw[j]))));
      y[2 * j + 1] = bf16_round(__fmul_rn(__fmul_rn(bf16_hi(xw[j]), r), __fadd_rn(1.f, bf16_hi(gw[j]))));
    }
    float amax = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(y[j]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const uint32_t code = ue8m0_round_up(__fdiv_rn(amax, 448.f));
    const float inv = ue8m0_inverse(code);
    *reinterpret_cast<uint2 *>(p.arena + arena::kXq + size_t(token) * kHidden + k) = make_uint2(
        f32x4_to_e4m3x4(__fmul_rn(y[0], inv), __fmul_rn(y[1], inv), __fmul_rn(y[2], inv), __fmul_rn(y[3], inv)),
        f32x4_to_e4m3x4(__fmul_rn(y[4], inv), __fmul_rn(y[5], inv), __fmul_rn(y[6], inv), __fmul_rn(y[7], inv)));
    if (part == 0)
      p.arena[arena::kXqAtoms + size_t(k / kBlockK) * kSfAtomBytes + sf_atom_offset(token, (k / 32) % 4)] =
          uint8_t(code);
  }
  // PROJ reads the image through TMA and bulk copies in the next stage kernel (after its griddepcontrol.wait and a
  // proxy fence).
  worker_sync();
  if (tid == 0) *loads_done = 2u;
}

// ---- PROJ ---------------------------------------------------------------------------
// An item's issuing parts: one per ring slot (two K blocks), or one per K block for the short (four-block) QI / KI
// items, whose split partials feed the indexer's critical path: four shorter tensor-core issue chains in parallel.
__host__ __device__ constexpr int proj_bpp(const ProjItem &it) { return it.blocks <= kXqBoxBlocks ? 1 : kBlocksPerSlot; }
__host__ __device__ constexpr int proj_parts(const ProjItem &it) { return it.blocks / proj_bpp(it); }
static_assert(kXqBoxBlocks <= kMaxProjParts, "a four-block item's parts fit the accumulator parts");
// One issuing thread per part (part j: K blocks bpp j .. bpp j + bpp - 1, a different worker warp each, so the issue
// latency of the tensor-core instructions is paid in parallel): the part's scale atoms into tensor memory, then per
// K128 block 4 x K32 block-scaled MMAs into the part's own kTokens accumulator columns, then acc_bar; the slot is
// released (commit) once read: with one block per part, by the slot's second part after the first part's acc_bar.
// The epilogue adds the parts in part order. Shared by OPROJ (Wo tiles, ring items from item0).
template <bool kDiag>
__device__ __forceinline__ void issue_proj_part(const Params &p, const Deadline<kDiag> &dl, const Ring &ring,
                                                uint32_t tmem, uint32_t scratch_u32, const ProjItem &it,
                                                uint32_t act_full, uint32_t sfa_full, uint32_t acc_bars, int part,
                                                uint32_t item0, uint32_t weight_scale) {
  const int bpp = proj_bpp(it), b0 = part * bpp;
  const uint32_t item = item0 + uint32_t(b0 / kBlocksPerSlot);
  // The weight scale atoms go to tensor memory before the activation (or O image) is waited for: they landed
  // long before it, so only the activation's scale copies stay ahead of the MMAs.
  mbar_wait<kDiag>(p, dl, 0x710u, sfa_full, 0u);
  tc_fence_after();
  for (int b = b0; b < b0 + bpp; ++b) tc_copy_sf(tmem + kTmemProjSfa + 4 * b, scratch_u32 + weight_scale + b * kSfAtomBytes);
  mbar_wait<kDiag>(p, dl, 0x711u, act_full, 0u);  // box 0 with every scale atom
  // (EXPERIMENT: PROJ stamps 3 / 13 moved to FINAL)
  if (b0 >= kXqBoxBlocks) mbar_wait<kDiag>(p, dl, 0x711u, act_full + 8u * uint32_t(b0 / kXqBoxBlocks), 0u);
  mbar_wait<kDiag>(p, dl, 0x100u | item, ring.full_bar(item), Ring::phase(item));

  tc_fence_after();
  for (int b = b0; b < b0 + bpp; ++b) tc_copy_sf(tmem + kTmemProjSfb + 4 * b, scratch_u32 + kActScale + b * kSfAtomBytes);
  const uint32_t d = tmem + kTmemProjAcc + kTmemProjPart * uint32_t(part);
  for (int b = b0; b < b0 + bpp; ++b) {
    const uint64_t a = sw128_desc(ring.slot(item) + uint32_t(b % kBlocksPerSlot) * kBlockBytes);
    const uint64_t x = sw128_desc(scratch_u32 + kActImage + uint32_t(b) * (kTokens * 128));
#pragma unroll
    for (int k = 0; k < 4; ++k)
      mma_mxf8<kTokens>(d, a + 2 * k, x + 2 * k, tmem + kTmemProjSfa + 4 * b, tmem + kTmemProjSfb + 4 * b,
                        (b - b0 | k) != 0, uint32_t(k));
  }
  tc_commit(acc_bars + 8u * uint32_t(part));
  if (bpp == kBlocksPerSlot) {
    tc_commit(ring.empty_bar(item));
  } else if (b0 % kBlocksPerSlot == kBlocksPerSlot - 1) {
    // The slot's other block was read by part - 1: its products are complete once its acc_bar phase is.
    mbar_wait<kDiag>(p, dl, 0x713u, acc_bars + 8u * uint32_t(part - 1), 0u);
    tc_commit(ring.empty_bar(item));
  }
}
// The item's issuing parts on worker warps 0 .. parts - 1 (lane 0), then every worker thread waits for the
// accumulators.
template <bool kDiag>
__device__ __forceinline__ void run_proj_parts(const Params &p, const Deadline<kDiag> &dl, const Ring &ring,
                                               uint32_t tmem, uint32_t scratch_u32, const ProjItem &it,
                                               uint32_t act_full, uint32_t sfa_full, uint32_t acc_bars,
                                               uint32_t item0, uint32_t weight_scale, int warp, int lane) {
  const int parts = proj_parts(it);
  // elect.sync (not lane == 0): ptxas then knows the region is single-threaded and issues the tcgen05 instructions
  // directly instead of through a uniform-operand waterfall loop per instruction.
  if (warp < parts && elect_one())
    issue_proj_part<kDiag>(p, dl, ring, tmem, scratch_u32, it, act_full, sfa_full, acc_bars, warp, item0, weight_scale);
  __syncwarp();
  for (int j = 0; j < parts; ++j) mbar_wait<kDiag>(p, dl, 0x712u, acc_bars + 8u * uint32_t(j), 0u);
  tc_fence_after();
}
// Columns 8 c .. 8 c + 7 of the accumulator (this warp's lane quadrant): the parts added in part order.
__device__ __forceinline__ void load_acc8(uint32_t tmem, int parts, int c, int quad, uint32_t (&v)[8]) {
  const uint32_t at = tmem + kTmemProjAcc + uint32_t(8 * c) + (uint32_t(32 * quad) << 16);
  tmem_ld8(at, v);
  for (int j = 1; j < parts; ++j) {
    uint32_t u[8];
    tmem_ld8(at + kTmemProjPart * uint32_t(j), u);
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = __float_as_uint(__fadd_rn(__uint_as_float(v[i]), __uint_as_float(u[i])));
  }
}

// The same with the kParts loads in flight together (one wait): the parts added in part order.
template <int kParts>
__device__ __forceinline__ void load_acc8_batched(uint32_t tmem, int c, int quad, uint32_t (&v)[8]) {
  const uint32_t at = tmem + kTmemProjAcc + uint32_t(8 * c) + (uint32_t(32 * quad) << 16);
  uint32_t u[kParts][8];
#pragma unroll
  for (int j = 0; j < kParts; ++j) tmem_ld8_nowait(at + kTmemProjPart * uint32_t(j), u[j]);
  tmem_wait_ld();
#pragma unroll
  for (int j = 0; j < kParts; ++j) tmem_pin8(u[j]);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float a = __uint_as_float(u[0][i]);
#pragma unroll
    for (int j = 1; j < kParts; ++j) a = __fadd_rn(a, __uint_as_float(u[j][i]));
    v[i] = __float_as_uint(a);
  }
}

// Partials of (head, K split): FP32 [token][row].
__device__ __forceinline__ float *part_ptr(const Params &p, int head, int split) {
  return reinterpret_cast<float *>(p.arena + arena::kPartRec) + (size_t(head) * kMaxSplits + split) * (size_t(kTokens) * kTileM);
}
// The accumulator (lane = weight row, column = token; the parts added) as untagged FP32 partials (half the bytes of
// tagged records; the caller releases the head's partial counter after a worker barrier). Worker warp w reads the
// lanes of quadrant w % 4; groups take the 8-token column chunks round robin. Each warp store covers 128 contiguous
// bytes (32 rows of one token).
__device__ __forceinline__ void store_partials(const Params &p, uint32_t tmem, const ProjItem &it, int warp, int lane) {
  const int row = 32 * (warp % kGroupWarps) + lane, group = warp / kGroupWarps;
  float *base = part_ptr(p, it.head, it.split);
  for (int c = group; c < kTokens / 8; c += kGroups) {
    uint32_t v[8];
    static_assert(proj_parts(ProjItem{0, 0, 0, kIdxBlocks}) == kMaxProjParts &&
                      proj_parts(ProjItem{0, 0, 0, kQkvBlocks}) == kMaxProjParts,
                  "every PROJ item has kMaxProjParts accumulator parts");
    load_acc8_batched<kMaxProjParts>(tmem, c, warp % kGroupWarps, v);
#pragma unroll
    for (int i = 0; i < 8; ++i) base[size_t(8 * c + i) * kTileM + row] = __uint_as_float(v[i]);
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
  float gamma[4];
  float cosv[4], sinv[4];  // NeoX RoPE of dims 0..63 (lanes < 16)
  int64_t slot;
};
__device__ __forceinline__ int norm_index(int head) {
  return head < kHeads ? 0 : (head == kHeadK ? 1 : (head == kHeadQi ? 2 : 3));
}
// The finisher's work split over the 16 worker warps: warp w serves token 8 b + (w & 7); part = w >> 3 is
// the head index of a Q head pair, or the half of the splits of a 12-split head (QI / KI), or idle (part 1
// of a 6-split K / V head).
// A select, not a dynamically indexed array (which would put the task in local memory).
__device__ __forceinline__ int fin_head(const FinishTask &task, int part) {
  return task.nh == 2 && part != 0 ? task.heads[1] : task.heads[0];
}
__device__ __forceinline__ void fin_prefetch(const Params &p, int head, int tok, int lane, FinInputs &in) {
  const int d0 = lane * 4;
  if (head != kHeadV) {
    const uint2 g = *reinterpret_cast<const uint2 *>(p.head_norm[norm_index(head)] + d0);
    in.gamma[0] = bf16_lo(g.x);
    in.gamma[1] = bf16_hi(g.x);
    in.gamma[2] = bf16_lo(g.y);
    in.gamma[3] = bf16_hi(g.y);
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

// Head RMSNorm (not V), NeoX RoPE (not V), then E4M3 Q / QI or an NVFP4 cache row.
__device__ __forceinline__ void finish_head(const Params &p, int head, const float (&g)[4],
                                            const FinInputs &in, int tok, int lane, float (&v)[4],
                                            uint32_t tag) {
  const int d0 = lane * 4;
  if (head != kHeadV) {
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
  if (head < kHeads) {
    const uint32_t q = f32x4_to_e4m3x4(v[0], v[1], v[2], v[3]);
    const size_t off = (size_t(tok) * kHeads + head) * kHeadDim + d0;
    *reinterpret_cast<uint32_t *>(p.arena + arena::kQ8 + off) = q;
    *reinterpret_cast<uint32_t *>(p.q_out + off) = q;
    // Tagged records for ATTN: lane 2m writes dims 8m .. 8m + 7 of (token, head).
    const uint32_t partner = __shfl_xor_sync(0xffffffffu, q, 1);
    if ((lane & 1) == 0)
      st_rec(p.arena + arena::kQRec + ((size_t(tok) * kHeads + head) * (kHeadDim / 8) + lane / 2) * 16, q,
             partner, 0u, tag);
  } else if (head == kHeadQi) {
    const uint32_t q = f32x4_to_e4m3x4(v[0], v[1], v[2], v[3]);
    const size_t off = size_t(tok) * kHeadDim + d0;
    *reinterpret_cast<uint32_t *>(p.arena + arena::kQi8 + off) = q;
    *reinterpret_cast<uint32_t *>(p.qi_out + off) = q;
    // The same bytes as tagged records for SCORE: lane 2m writes dims 8m .. 8m + 7.
    const uint32_t partner = __shfl_xor_sync(0xffffffffu, q, 1);
    if ((lane & 1) == 0)
      st_rec(p.arena + arena::kQiRec + (size_t(tok) * (kHeadDim / 8) + lane / 2) * 16, q, partner, 0u, tag);
  } else {
    const int64_t slot = in.slot;
    if (slot >= 0) {
      if (head == kHeadK)
        store_nvfp4_row(p.k_data, p.k_scale, p.k_data_stride, p.k_scale_stride, slot, lane, v, p.k_global);
      else if (head == kHeadV)
        store_nvfp4_row(p.v_data, p.v_scale, p.v_data_stride, p.v_scale_stride, slot, lane, v, p.v_global);
      else
        store_nvfp4_row(p.ki_data, p.ki_scale, p.ki_data_stride, p.ki_scale_stride, slot, lane, v, p.ki_global);
      // Later TMA / bulk copies in other CTAs read these rows through the async proxy.
      fence_proxy_async_global();
    }
  }
}

// Finish the task's heads for the 8 tokens of its request (all 512 worker threads, see fin_head; after the stage
// kernel's griddepcontrol.wait: the PROJ stage kernel wrote every partial): every warp loads the splits' rows d0 .. d0 + 3
// (one 16-byte load per split, all in flight at once) and sums them in split order. A 12-split head is loaded by both
// halves (6 splits each); the second half hands its values to the first through the scratch. Ends with every
// worker thread past one CTA-uniform worker barrier at most.
constexpr int kHalfSplits = kQkvSplits;  // a warp's split loads (a 12-split head would take both halves)
static_assert(kMaxSplits <= 2 * kHalfSplits && kQkvSplits <= kHalfSplits, "the finisher halves cover every head");
constexpr uint32_t kFinExchange = 0;  // f32 [8 warps][32 lanes][kHalfSplits][4] (the FIN stage kernel's scratch)
template <bool kDiag>
__device__ __forceinline__ void qkfin_records(const Params &p, const Deadline<kDiag> &dl, const FinishTask &task,
                                              const FinInputs &fin, uint8_t *scratch, uint32_t tag, int tid) {
  const int lane = tid & 31, warp = tid >> 5, d0 = lane * 4, part = warp >> 3;
  const int tok = (warp & 7) + kRows * task.request, head = fin_head(task, part), splits = head_splits(head);
  const bool halves = task.nh == 1 && splits > kHalfSplits;  // CTA-uniform
  const bool active = task.nh == 2 || halves || part == 0;
  const int s0 = halves ? part * kHalfSplits : 0, n = halves ? kHalfSplits : splits;
  // Each 128-byte partial line is read by one warp of one FIN block (its token's 128 rows of a split: four lines, lanes
  // 0, 8, 16, 24 one each) and by nothing else before the next call's PROJ stage rewrites all of them, so once this warp
  // consumed its values the lines leave L2 without a write-back (the contract's whitelist: the PROJ K-split partials,
  // after their single reader; never polled). (The address is recomputed: no pointer stays live across the finish.)
  auto drop = [&]() {
    if ((lane & 7) == 0) {
      const float *line = part_ptr(p, head, s0) + size_t(tok) * kTileM + d0;
#pragma unroll
      for (int s = 0; s < kHalfSplits; ++s)
        if (s < n)
          asm volatile("discard.global.L2 [%0], 128;" ::"l"(line + size_t(s) * (size_t(kTokens) * kTileM)) : "memory");
    }
  };
  float x[kHalfSplits][4];
  if (active) {
    const float *src = part_ptr(p, head, s0) + size_t(tok) * kTileM + d0;
    uint4 r[kHalfSplits];
#pragma unroll
    for (int s = 0; s < kHalfSplits; ++s)
      if (s < n) r[s] = ld_cg_128(src + size_t(s) * (size_t(kTokens) * kTileM));
#pragma unroll
    for (int s = 0; s < kHalfSplits; ++s) {
      x[s][0] = __uint_as_float(r[s].x);
      x[s][1] = __uint_as_float(r[s].y);
      x[s][2] = __uint_as_float(r[s].z);
      x[s][3] = __uint_as_float(r[s].w);
    }
  }
  float *xchg = reinterpret_cast<float *>(scratch + kFinExchange) + ((warp & 7) * 32 + lane) * (kHalfSplits * 4);
  if (halves) {
    if (part == 1) {
#pragma unroll
      for (int s = 0; s < kHalfSplits; ++s)
        *reinterpret_cast<float4 *>(xchg + 4 * s) = make_float4(x[s][0], x[s][1], x[s][2], x[s][3]);
      drop();
    }
    worker_sync();
  }
  if (!active || (halves && part == 1)) return;
  float v[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int s = 0; s < kHalfSplits; ++s)
    if (s < n) {
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] = s == 0 ? x[s][i] : __fadd_rn(v[i], x[s][i]);
    }
  if (halves) {
#pragma unroll
    for (int s = 0; s < kHalfSplits; ++s) {
      const float4 y = *reinterpret_cast<const float4 *>(xchg + 4 * s);
      v[0] = __fadd_rn(v[0], y.x);
      v[1] = __fadd_rn(v[1], y.y);
      v[2] = __fadd_rn(v[2], y.z);
      v[3] = __fadd_rn(v[3], y.w);
    }
  }
  finish_head(p, head, fin.gamma, fin, tok, lane, v, tag);
  drop();
}

}  // namespace attention_b3_8::ATTENTION_NS::proj
