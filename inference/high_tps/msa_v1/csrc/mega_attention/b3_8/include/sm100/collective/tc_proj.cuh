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

namespace mega_attention_b3_8::MEGA_ATTENTION_NS::proj {

// ---- NORM ---------------------------------------------------------------------------
// The RMS statistic in the mega kernel's FP32 order (256 consumer threads, 3 vectors of 8 each,
// warp sums, the 8 warps in order), then the slice's MXFP8 quantization by the worker threads (4
// per K32 group, 8 values each): E4M3 bytes into the activation image [token][6144]
// (Params.xq_image, read by TMA) and UE8M0 scales into the per-K128-block 128x4 atoms; the CTA then
// arrives on XqReady.
constexpr uint32_t kSumsq = 0; // f32 [8]
// The task's global loads (the row for the RMS statistic and the slice's values / gammas), issued
// before the CTA's setup barrier so that their latency overlaps the setup (epoch read, barrier
// init, TMEM alloc).
struct NormLoads {
  uint4 v[kHidden / 8 / kConsumerThreads];
  uint4 xv, gv;
};
__device__ __forceinline__ void norm_load(const Params &p, int token, int slice, int tid,
                                          NormLoads &l) {
  constexpr int kPer = kHidden / 8 / kConsumerThreads; // 3
  if (tid < kConsumerThreads) {
    const uint4 *row = reinterpret_cast<const uint4 *>(p.layer_input + size_t(token) * kHidden);
#pragma unroll
    for (int i = 0; i < kPer; ++i)
      l.v[i] = ldg_nc_128(row + tid + i * kConsumerThreads);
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
// loads_done is set once every global load of the task has landed (the producer then streams
// weights).
__device__ __forceinline__ void norm_slice(const Params &p, uint8_t *scratch, int token, int slice,
                                           int tid, int warp, int lane, const NormLoads &l,
                                           volatile uint32_t *loads_done) {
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
  const int group = tid >> 2, part = tid & 3;
  const bool quantizer = group < kNormSliceK / 32;
  const int k = slice * kNormSliceK + group * 32 + part * 8;
  const uint4 xv = l.xv, gv = l.gv;
  worker_sync();
  if (tid == 0)
    *loads_done = 1u;
  float total = 0.f;
#pragma unroll
  for (int w = 0; w < kConsumerWarps; ++w)
    total = __fadd_rn(total, sumsq[w]);
  const float r = __frcp_rn(__fsqrt_rn(__fadd_rn(__fdiv_rn(total, float(kHidden)), p.input_eps)));
  if (quantizer) {
    const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w}, gw[4] = {gv.x, gv.y, gv.z, gv.w};
    float y[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      y[2 * j] =
          bf16_round(__fmul_rn(__fmul_rn(bf16_lo(xw[j]), r), __fadd_rn(1.f, bf16_lo(gw[j]))));
      y[2 * j + 1] =
          bf16_round(__fmul_rn(__fmul_rn(bf16_hi(xw[j]), r), __fadd_rn(1.f, bf16_hi(gw[j]))));
    }
    float amax = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j)
      amax = fmaxf(amax, fabsf(y[j]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const uint32_t code = ue8m0_round_up(__fdiv_rn(amax, 448.f));
    const float inv = ue8m0_inverse(code);
    *reinterpret_cast<uint2 *>(p.xq_image + size_t(token) * kHidden + k) =
        make_uint2(f32x4_to_e4m3x4(__fmul_rn(y[0], inv), __fmul_rn(y[1], inv), __fmul_rn(y[2], inv),
                                   __fmul_rn(y[3], inv)),
                   f32x4_to_e4m3x4(__fmul_rn(y[4], inv), __fmul_rn(y[5], inv), __fmul_rn(y[6], inv),
                                   __fmul_rn(y[7], inv)));
    if (part == 0)
      p.xq_atoms[size_t(k / kBlockK) * kSfAtomBytes + sf_atom_offset(token, (k / 32) % 4)] =
          uint8_t(code);
  }
  // PROJ reads the image through TMA and bulk copies: its producer orders them after its XqReady
  // acquire with a proxy fence, which the release / acquire chain carries back to these stores.
  worker_sync();
  if (tid == 0) {
    Counter::at(p.arena, arena::kCntXqReady0 + slice).arrive_one();
    *loads_done = 2u; // the producer may now stream the weights into the ring
  }
}

// ---- PROJ ---------------------------------------------------------------------------
// An item's issuing parts: kProjTsParts in TS form (config.cuh).
__host__ __device__ constexpr int proj_bpp(const ProjItem &it) { return it.blocks / kProjTsParts; }
__host__ __device__ constexpr int proj_parts(const ProjItem &it) {
  return it.blocks / proj_bpp(it);
}
static_assert(kXqBoxBlocks <= kMaxProjParts, "a four-block item's parts fit the accumulator parts");
// One issuing thread per part (part j: K blocks bpp j .. bpp j + bpp - 1, a different worker warp
// each, so the issue latency of the tensor-core instructions is paid in parallel): the part's scale
// atoms into tensor memory, then per K128 block 4 x K32 block-scaled MMAs into the part's own
// kTokens accumulator columns, then acc_bar (the slots were released by their stagers,
// stage_proj_slot). The epilogue adds the parts in part order. stage_proj_slot: one warp's lane
// quadrant (thread = weight row) of ring item `item` (the part's two K128 weight blocks) into the
// tensor-memory A operand, the 128B swizzle undone by the loads (oproj::stage_wo's copy).
template <bool kDiag>
__device__ __forceinline__ void stage_proj_slot(const Params &p, const Deadline<kDiag> &dl,
                                                const Ring &ring, uint32_t tmem, uint32_t item,
                                                int part, int quad, int lane) {
  const int row = 32 * quad + lane;
  const uint32_t slot = ring_acquire<kDiag>(p, dl, ring, item);
#pragma unroll 1
  for (int i = 0; i < kBlocksPerSlot; ++i) {
    const int b = kBlocksPerSlot * part + i;
    uint32_t v[32];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const uint4 c = lds_128(slot + uint32_t(i) * kBlockBytes + sw128_offset(row, 16 * j));
      v[4 * j] = c.x;
      v[4 * j + 1] = c.y;
      v[4 * j + 2] = c.z;
      v[4 * j + 3] = c.w;
    }
    tmem_st32(tmem + kTmemProjA + uint32_t(32 * b) + (uint32_t(32 * quad) << 16), v);
  }
  tmem_wait_st();
}
template <bool kDiag>
__device__ __forceinline__ void
issue_proj_part(const Params &p, const Deadline<kDiag> &dl, uint32_t tmem, uint32_t scratch_u32,
                const ProjItem &it, uint32_t act_full, uint32_t sfa_full, uint32_t acc_bars,
                int part, uint32_t weight_scale) {
  const int bpp = proj_bpp(it), b0 = part * bpp;
  // The weight scale atoms go to tensor memory before the activation (or O image) is waited for:
  // they landed long before it, so only the activation's scale copies stay ahead of the MMAs.
  mbar_wait<kDiag>(p, dl, 0x710u, sfa_full, 0u);
  tc_fence_after();
  for (int b = b0; b < b0 + bpp; ++b)
    tc_copy_sf(tmem + kTmemProjSfa + 4 * b, scratch_u32 + weight_scale + b * kSfAtomBytes);
  mbar_wait<kDiag>(p, dl, 0x711u, act_full, 0u); // box 0 with every scale atom
  if (b0 >= kXqBoxBlocks)
    mbar_wait<kDiag>(p, dl, 0x711u, act_full + 8u * uint32_t(b0 / kXqBoxBlocks), 0u);
  tc_fence_after();
  for (int b = b0; b < b0 + bpp; ++b)
    tc_copy_sf(tmem + kTmemProjSfb + 4 * b, scratch_u32 + kActScale + b * kSfAtomBytes);
  const uint32_t d = tmem + kTmemProjAcc + kTmemProjAccStride * uint32_t(part);
  for (int b = b0; b < b0 + bpp; ++b) {
    const uint64_t x = sw128_desc(scratch_u32 + kActImage + uint32_t(b) * (kTokens * 128));
#pragma unroll
    for (int k = 0; k < 4; ++k)
      mma_mxf8_ts<kTokens>(d, tmem + kTmemProjA + uint32_t(32 * b + 8 * k), x + 2 * k,
                           tmem + kTmemProjSfa + 4 * b, tmem + kTmemProjSfb + 4 * b,
                           (b - b0 | k) != 0, uint32_t(k));
  }
  tc_commit(acc_bars + 8u * uint32_t(part));
  // (The slots were released by their stagers: stage_proj_slot.)
}
// The item's issuing parts on worker warps 0 .. parts - 1 (lane 0), then every worker thread waits
// for the accumulators.
template <bool kDiag>
__device__ __forceinline__ void
run_proj_parts(const Params &p, const Deadline<kDiag> &dl, const Ring &ring, uint32_t tmem,
               uint32_t scratch_u32, const ProjItem &it, uint32_t act_full, uint32_t sfa_full,
               uint32_t acc_bars, uint32_t item0, uint32_t weight_scale, int warp, int lane) {
  const int parts = proj_parts(it);
  // Worker group g stages slot g (weight blocks 2 g, 2 g + 1) into tensor memory as soon as it
  // lands; part j's groups (one, or two: named barrier 11 + j of their 256 threads) then join, and
  // the first warp of its first group releases the part's slots and issues its TS products.
  static_assert(kProjTsParts == kGroups || 2 * kProjTsParts == kGroups,
                "one or two worker groups per PROJ part");
  static_assert(kMaxProjParts * kBlocksPerSlot == kMaxItemBlocks && kRingSlots == kGroups,
                "one ring slot per group");
  const int g = warp / kGroupWarps, quad = warp % kGroupWarps;
  constexpr int kGroupsPerPart = kGroups / kProjTsParts;
  stage_proj_slot<kDiag>(p, dl, ring, tmem, item0 + uint32_t(g), g, quad, lane);
  tc_fence_before();
  if constexpr (kGroupsPerPart == 1)
    group_sync(g);
  else
    asm volatile("bar.sync %0, %1;" ::"r"(11 + g / kGroupsPerPart),
                 "n"(kGroupsPerPart * kGroupWarps * 32)
                 : "memory");
  if (quad == 0 && g % kGroupsPerPart == 0) {
    if (elect_one()) {
      const int part = g / kGroupsPerPart;
      // (read by the joined groups)
#pragma unroll
      for (int s = 0; s < kGroupsPerPart; ++s)
        ring_release(ring, item0 + uint32_t(g + s));
      issue_proj_part<kDiag>(p, dl, tmem, scratch_u32, it, act_full, sfa_full, acc_bars, part,
                             weight_scale);
    }
    __syncwarp();
  }
  for (int j = 0; j < parts; ++j)
    mbar_wait<kDiag>(p, dl, 0x712u, acc_bars + 8u * uint32_t(j), 0u);
  tc_fence_after();
}
// Columns 8 c .. 8 c + 7 of the accumulator (this warp's lane quadrant), the kParts loads in flight
// together (one wait): the parts added in part order.
template <int kParts>
__device__ __forceinline__ void load_acc8_batched(uint32_t tmem, int c, int quad,
                                                  uint32_t (&v)[8]) {
  const uint32_t at = tmem + kTmemProjAcc + uint32_t(8 * c) + (uint32_t(32 * quad) << 16);
  uint32_t u[kParts][8];
#pragma unroll
  for (int j = 0; j < kParts; ++j)
    tmem_ld8_nowait(at + kTmemProjAccStride * uint32_t(j), u[j]);
  tmem_wait_ld();
#pragma unroll
  for (int j = 0; j < kParts; ++j)
    tmem_pin8(u[j]);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float a = __uint_as_float(u[0][i]);
#pragma unroll
    for (int j = 1; j < kParts; ++j)
      a = __fadd_rn(a, __uint_as_float(u[j][i]));
    v[i] = __float_as_uint(a);
  }
}

// From four requests the QI head's partials lie at Params.qi_part (the peer-exchange region on a
// context with peer mappings, else the arena's QI slot); three requests keep them in the arena.
constexpr bool kQiPartPxd = kBatch >= 4;
static_assert(kMaxSplits == 6,
              "the host places the arena's QI partials at [kHeadQi][6 splits] (Params.qi_part)");
__device__ __forceinline__ float *part_ptr(const Params &p, int head, int split) {
  if (kQiPartPxd && head == kHeadQi)
    return p.qi_part + size_t(split) * (size_t(kTokens) * kTileM);
  return reinterpret_cast<float *>(p.arena + arena::kPartRec) +
         (size_t(head) * kMaxSplits + split) * (size_t(kTokens) * kTileM);
}
// The accumulator (lane = weight row, column = token; the parts added) as untagged FP32 partials
// (half the bytes of tagged records; the caller releases the head's partial counter after a worker
// barrier). Worker warp w reads the lanes of quadrant w % 4; groups take the 8-token column chunks
// round robin. Each warp store covers 128 contiguous bytes (32 rows of one token).
__device__ __forceinline__ void store_partials(const Params &p, uint32_t tmem, const ProjItem &it,
                                               int warp, int lane) {
  const int row = 32 * (warp % kGroupWarps) + lane, group = warp / kGroupWarps;
  float *base = part_ptr(p, it.head, it.split);
  for (int c = group; c < kTokens / 8; c += kGroups) {
    uint32_t v[8];
    constexpr int kParts = proj_parts(ProjItem{0, 0, 0, kIdxBlocks});
    static_assert(proj_parts(ProjItem{0, 0, 0, kQkvBlocks}) == kParts && kParts <= kMaxProjParts,
                  "every PROJ item has the same accumulator parts");
    load_acc8_batched<kParts>(tmem, c, warp % kGroupWarps, v);
#pragma unroll
    for (int i = 0; i < 8; ++i)
      base[size_t(8 * c + i) * kTileM + row] = __uint_as_float(v[i]);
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
  float gamma[4];
  float cosv[4], sinv[4]; // NeoX RoPE of dims 0..63 (lanes < 16)
  int64_t slot;
};
__device__ __forceinline__ int norm_index(int head) {
  return head < kHeads ? 0 : (head == kHeadK ? 1 : (head == kHeadQi ? 2 : 3));
}
// The finisher's work split over the 16 worker warps: warp w serves token 8 b + (w & 7); part = w
// >> 3 is the head index of a two-head task (a Q head pair; kKvOnIdx: a QI / KI head and its
// request's K / V head), or idle (part 1 of a single-head task: QI, KI, K or V). A select, not a
// dynamically indexed array (which would put the task in local memory).
__device__ __forceinline__ int fin_head(const FinishTask &task, int part) {
  return task.nh == 2 && part != 0 ? task.heads[1] : task.heads[0];
}
__device__ __forceinline__ void fin_prefetch(const Params &p, int head, int tok, int lane,
                                             FinInputs &in) {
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

// Head RMSNorm and NeoX RoPE of one token's head (lane = dims 4 lane .. 4 lane + 3; cosv / sinv
// read on lanes < 16). The one copy of this arithmetic: the head finishers and SCORE's QI fold
// (stage_qi_fold) both run it, so the QI that SCORE multiplies is bitwise the finisher's qi_out /
// the QI rows of CP4 (the context-parallel indexer mode).
__device__ __forceinline__ void norm_rope(const Params &p, const float (&g)[4],
                                          const float (&cosv)[4], const float (&sinv)[4], int lane,
                                          float (&v)[4]) {
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i)
    ss = __fmaf_rn(v[i], v[i], ss);
  ss = warp_sum(ss);
  static_assert(kHeadDim == 128, "the mean's scaling by 2^-7 is exact (power of two)");
  const float inv =
      __frcp_rn(__fsqrt_rn(__fadd_rn(__fmul_rn(ss, 1.f / float(kHeadDim)), p.head_eps)));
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
      const float c = cosv[i], s = sinv[i];
      v[i] = lane < 8 ? __fsub_rn(__fmul_rn(v[i], c), __fmul_rn(partner[i], s))
                      : __fadd_rn(__fmul_rn(v[i], c), __fmul_rn(partner[i], s));
    }
  }
}

// Head RMSNorm (not V), NeoX RoPE (not V), then E4M3 Q / QI or an NVFP4 cache row.
// px_epoch != 0: the token's request is CP4 in this call (its QI rows go to every rank's
// peer-exchange region).
__device__ __forceinline__ void finish_head(const Params &p, int head, const float (&g)[4],
                                            const FinInputs &in, int tok, int lane, float (&v)[4],
                                            uint32_t tag, uint64_t px_epoch = 0ull) {
  const int d0 = lane * 4;
  if (head != kHeadV)
    norm_rope(p, g, in.cosv, in.sinv, lane, v);
  if (head < kHeads) {
    const uint32_t q = f32x4_to_e4m3x4(v[0], v[1], v[2], v[3]);
    const size_t off = (size_t(tok) * kHeads + head) * kHeadDim + d0;
    *reinterpret_cast<uint32_t *>(p.q_out + off) = q;
#if MEGA_ATTENTION_BATCH == 4 || MEGA_ATTENTION_BATCH >= 6
#else
    // Tagged records for ATTN: lane 2m writes dims 8m .. 8m + 7 of (token, head).
    const uint32_t partner = __shfl_xor_sync(0xffffffffu, q, 1);
    if ((lane & 1) == 0)
      st_rec(p.arena + arena::kQRec +
                 ((size_t(tok) * kHeads + head) * (kHeadDim / 8) + lane / 2) * 16,
             q, partner, 0u, tag);
#endif
  } else if (head == kHeadQi) {
    const uint32_t q = f32x4_to_e4m3x4(v[0], v[1], v[2], v[3]);
    const uint32_t partner = __shfl_xor_sync(0xffffffffu, q, 1);
    if (px_epoch != 0ull && (lane & 1) == 0) {
      // CP4: the same 8 dims as an LL record into every rank's QI slots of this head, issued ahead
      // of the local stores (the peers' SCORE products wait for them across the NVLink hop): the
      // three peers first, the own rank last.
      const int rec = (tok % kRows) * (kHeadDim / 8) + lane / 2;
      const uint64_t payload = uint64_t(q) | (uint64_t(partner) << 32);
#pragma unroll
      for (int i = 1; i <= kWorld; ++i)
        cp4::st_ll(cp4::payload(p, (p.tp_rank + i) % kWorld) +
                       cp4::qi_offset(px_epoch, tok / kRows, p.tp_rank, rec),
                   payload, px_epoch);
    }
    const size_t off = size_t(tok) * kHeadDim + d0;
    *reinterpret_cast<uint32_t *>(p.qi_out + off) = q;
    // The same bytes as tagged records for SCORE's head-sharded ranges (score::stage_qi_records; at
    // three to seven requests the short ranges fold the partials themselves, score::stage_qi_fold,
    // except on the finisher CTAs at five requests): lane 2m writes dims 8m .. 8m + 7.
    if ((lane & 1) == 0)
      st_rec(p.arena + arena::kQiRec + (size_t(tok) * (kHeadDim / 8) + lane / 2) * 16, q, partner,
             0u, tag);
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

// Finish the task's heads for the 8 tokens of its request (all 512 worker threads, see fin_head):
// every warp acquires its head's partial counter (one release per K split), then loads the splits'
// rows d0 .. d0 + 3 (one 16-byte load per split, all in flight at once) and sums them in split
// order. No worker barrier.
static_assert(kIdxSplits == kMaxSplits && kQkvSplits == kMaxSplits,
              "every head has kMaxSplits K splits");
template <bool kDiag>
__device__ __forceinline__ void qkfin_records(const Params &p, const Deadline<kDiag> &dl,
                                              const FinishTask &task, const FinInputs &fin,
                                              uint64_t epoch, uint32_t tag, int tid,
                                              uint32_t cp4_mask = 0u, uint64_t px_epoch = 0ull) {
  const int lane = tid & 31, warp = tid >> 5, d0 = lane * 4, part = warp >> 3;
  const int tok = (warp & 7) + kRows * task.request, head = fin_head(task, part);
  if (task.nh != 2 && part != 0)
    return; // part 1 of a single-head task
  Counter::at(p.arena, arena::kCntPartReady0 + head)
      .spin<kDiag>(p, dl, 0x50u + uint32_t(head), uint64_t(kMaxSplits) * epoch);
  const float *src = part_ptr(p, head, 0) + size_t(tok) * kTileM + d0;
  uint4 r[kMaxSplits];
#pragma unroll
  for (int s = 0; s < kMaxSplits; ++s)
    r[s] = ld_cg_128(src + size_t(s) * (size_t(kTokens) * kTileM));
  float v[4] = {__uint_as_float(r[0].x), __uint_as_float(r[0].y), __uint_as_float(r[0].z),
                __uint_as_float(r[0].w)};
#pragma unroll
  for (int s = 1; s < kMaxSplits; ++s) {
    v[0] = __fadd_rn(v[0], __uint_as_float(r[s].x));
    v[1] = __fadd_rn(v[1], __uint_as_float(r[s].y));
    v[2] = __fadd_rn(v[2], __uint_as_float(r[s].z));
    v[3] = __fadd_rn(v[3], __uint_as_float(r[s].w));
  }
  finish_head(p, head, fin.gamma, fin, tok, lane, v, tag,
              head == kHeadQi && ((cp4_mask >> (tok / kRows)) & 1u) != 0u ? px_epoch : 0ull);
}

// SCORE's QI fold (score::stage_qi_fold, short head-sharded ranges): the SCORE CTA folds its
// request's QI from the QI head's PROJ partials itself, as the QI finisher does, instead of polling
// the finisher's records (one cross-CTA hop fewer before SCORE's first product). The per-token
// inputs of norm_rope as packed BF16 pairs, loaded ahead of the fold (lane = dims 4 lane .. 4 lane
// + 3: gamma; lanes < 16: the RoPE row's cos / sin, the values fin_prefetch reads; pos = the
// token's position, from shared memory, so that no load waits here).
struct QiFoldIn {
  uint32_t g[2], c[2], s[2];
};
__device__ __forceinline__ void qi_fold_load(const Params &p, int64_t pos, int lane, QiFoldIn &in) {
  const uint2 g = *reinterpret_cast<const uint2 *>(p.head_norm[norm_index(kHeadQi)] + lane * 4);
  in.g[0] = g.x;
  in.g[1] = g.y;
  // Every lane loads (lanes >= 16 the values of lane & 7, unused): no predicated or packed result
  // waits for the loads here.
  const __nv_bfloat16 *cs = p.cos_sin + pos * kRotaryDim + 4 * (lane & 7);
  if ((reinterpret_cast<uintptr_t>(p.cos_sin) & 7u) == 0u) {
    const uint2 c = *reinterpret_cast<const uint2 *>(cs),
                s = *reinterpret_cast<const uint2 *>(cs + 32);
    in.c[0] = c.x;
    in.c[1] = c.y;
    in.s[0] = s.x;
    in.s[1] = s.y;
  } else { // (a cache not 8-byte aligned: element loads)
    const uint16_t *h = reinterpret_cast<const uint16_t *>(cs);
    in.c[0] = uint32_t(h[0]) | (uint32_t(h[1]) << 16);
    in.c[1] = uint32_t(h[2]) | (uint32_t(h[3]) << 16);
    in.s[0] = uint32_t(h[32]) | (uint32_t(h[33]) << 16);
    in.s[1] = uint32_t(h[34]) | (uint32_t(h[35]) << 16);
  }
}
// The E4M3 QI bytes of dims 4 lane .. 4 lane + 3 of token tok (the 4 bytes its finisher lane writes
// to qi_out): the splits' partials added in split order, then norm_rope and the E4M3 rounding of
// finish_head. After the QI head's PartReady acquire.
__device__ __forceinline__ uint32_t qi_fold(const Params &p, int tok, int lane,
                                            const QiFoldIn &in) {
  const float *src = part_ptr(p, kHeadQi, 0) + size_t(tok) * kTileM + lane * 4;
  uint4 r[kIdxSplits];
#pragma unroll
  for (int s = 0; s < kIdxSplits; ++s)
    r[s] = ld_cg_128(src + size_t(s) * (size_t(kTokens) * kTileM));
  float v[4] = {__uint_as_float(r[0].x), __uint_as_float(r[0].y), __uint_as_float(r[0].z),
                __uint_as_float(r[0].w)};
#pragma unroll
  for (int s = 1; s < kIdxSplits; ++s) {
    v[0] = __fadd_rn(v[0], __uint_as_float(r[s].x));
    v[1] = __fadd_rn(v[1], __uint_as_float(r[s].y));
    v[2] = __fadd_rn(v[2], __uint_as_float(r[s].z));
    v[3] = __fadd_rn(v[3], __uint_as_float(r[s].w));
  }
  const float g[4] = {bf16_lo(in.g[0]), bf16_hi(in.g[0]), bf16_lo(in.g[1]), bf16_hi(in.g[1])};
  const float cosv[4] = {bf16_lo(in.c[0]), bf16_hi(in.c[0]), bf16_lo(in.c[1]), bf16_hi(in.c[1])};
  const float sinv[4] = {bf16_lo(in.s[0]), bf16_hi(in.s[0]), bf16_lo(in.s[1]), bf16_hi(in.s[1])};
  norm_rope(p, g, cosv, sinv, lane, v);
  return f32x4_to_e4m3x4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ void drop_partials(const Params &p, const FinishTask &task, int t,
                                              int threads, bool keep_qi) {
  // (A task's heads: a Q pair, one head, or (kKvOnIdx) a QI / KI head and a K / V head; every head
  // has kMaxSplits splits.)
  const bool keep0 = keep_qi && task.heads[0] == kHeadQi;
  if (keep0 && task.nh == 1)
    return;
  const int first = keep0 ? 1 : 0;
  const int splits = kMaxSplits;
  const int lines = (task.nh - first) * splits * kRows * 4;
  for (int i = t; i < lines; i += threads) {
    const int quarter = i % 4, tok = kRows * task.request + (i / 4) % kRows,
              s = (i / (4 * kRows)) % splits;
    const int head = first + i / (4 * kRows * splits) == 0 ? task.heads[0] : task.heads[1];
    const float *line = part_ptr(p, head, s) + size_t(tok) * kTileM + 32 * quarter;
    asm volatile("discard.global.L2 [%0], 128;" ::"l"(line) : "memory");
  }
}

__device__ __forceinline__ int ready_counter(int head) {
  return head < kHeads
             ? arena::kCntQReady
             : (head == kHeadQi ? arena::kCntQiReady
                                : (head == kHeadKi ? arena::kCntKiReady : arena::kCntKvReady));
}

} // namespace mega_attention_b3_8::MEGA_ATTENTION_NS::proj
