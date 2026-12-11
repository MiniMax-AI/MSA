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

namespace attention_b9_12::ATTENTION_NS::proj {

// ---- NORM ---------------------------------------------------------------------------
// The RMS statistic in the mega kernel's FP32 order (256 consumer threads, 3 vectors of 8 each,
// warp sums, the 8 warps in order), then the slice's MXFP8 quantization by the worker threads (4
// per K32 group, 8 values each): E4M3 bytes into the arena activation [token][6144] (read by TMA)
// and UE8M0 scales into the per-K128-block 128x4 atoms; the CTA then arrives on XqReady.
constexpr uint32_t kSumsq = 0;  // f32 [8]
// The task's global loads (the row for the RMS statistic and the slice's values / gammas), issued before
// the CTA's setup barrier so that their latency overlaps the setup (epoch read, barrier init, TMEM alloc).
struct NormLoads {
  uint4 v[kHidden / 8 / kConsumerThreads];
  uint4 xv[kNormPasses], gv[kNormPasses];  // pass j: K32 group (tid / 4) + 128 j of the slice
};
__device__ __forceinline__ void norm_load(const Params &p, int token, int slice, int tid, NormLoads &l) {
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
      const int k = slice * kNormSliceK + group * 32 + part * 8;
      l.xv[j] = ldg_nc_128(p.layer_input + size_t(token) * kHidden + k);
      l.gv[j] = ldg_nc_128(p.input_norm + k);
    }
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
  const int part = tid & 3;
  worker_sync();
  if (tid == 0) *loads_done = 1u;
  float total = 0.f;
#pragma unroll
  for (int w = 0; w < kConsumerWarps; ++w) total = __fadd_rn(total, sumsq[w]);
  const float r = __frcp_rn(__fsqrt_rn(__fadd_rn(__fdiv_rn(total, float(kHidden)), p.input_eps)));
#pragma unroll
  for (int j = 0; j < kNormPasses; ++j) {
    const int group = (tid >> 2) + kNormGroupsPerPass * j;
    if (group >= kNormSliceK / 32) continue;
    const int k = slice * kNormSliceK + group * 32 + part * 8;
    const uint4 xv = l.xv[j], gv = l.gv[j];
    const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w}, gw[4] = {gv.x, gv.y, gv.z, gv.w};
    float y[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      // (the word's two values as one f32x2 pair: each lane is the scalar x r (1 + g), bitwise)
      const float2 yg = f2_unpack(
          f2_mul(f2_mul(f2_from_bf16x2(xw[i]), f2_pack(r, r)), f2_add(f2_pack(1.f, 1.f), f2_from_bf16x2(gw[i]))));
      y[2 * i] = bf16_round(yg.x);
      y[2 * i + 1] = bf16_round(yg.y);
    }
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(y[i]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const uint32_t code = ue8m0_round_up(__fdiv_rn(amax, 448.f));
    const float inv = ue8m0_inverse(code);
    const uint64_t inv2 = f2_pack(inv, inv);
    const float2 q01 = f2_unpack(f2_mul(f2_pack(y[0], y[1]), inv2)), q23 = f2_unpack(f2_mul(f2_pack(y[2], y[3]), inv2));
    const float2 q45 = f2_unpack(f2_mul(f2_pack(y[4], y[5]), inv2)), q67 = f2_unpack(f2_mul(f2_pack(y[6], y[7]), inv2));
    *reinterpret_cast<uint2 *>(p.arena + arena::kXq + size_t(token) * kHidden + k) =
        make_uint2(f32x4_to_e4m3x4(q01.x, q01.y, q23.x, q23.y), f32x4_to_e4m3x4(q45.x, q45.y, q67.x, q67.y));
    if (part == 0)
      p.arena[arena::kXqAtoms + size_t(k / kBlockK) * kSfAtomBytes + sf_atom_offset(token, (k / 32) % 4)] =
          uint8_t(code);
  }
  // (Non-mega: no XqReady arrival. PROJ is the next stage kernel: its producer reads the image through TMA and bulk
  // copies after its griddepcontrol.wait, i.e. after this kernel completed, plus a proxy fence.)
  worker_sync();
  if (tid == 0) *loads_done = 2u;
}

// ---- PROJ ---------------------------------------------------------------------------
// An 8-block item's box-1 half in the ring slot of its weights (once those are in tensor memory): the K-major image of
// its 2 K blocks (kTokens rows each), then their 2 scale atoms.
constexpr uint32_t kBox1SlotAtoms = uint32_t(kXqBoxBlocks / 2) * uint32_t(kTokens) * 128u;
static_assert(kBox1SlotAtoms % 512 == 0 && kBox1SlotAtoms + uint32_t(kXqBoxBlocks / 2) * kSfAtomBytes <= kSlotBytes,
              "a box-1 half and its scale atoms fit one ring slot");
// One issuing thread per tile of the item (a different worker warp each, so the issue latency of the tensor-core
// instructions is paid in parallel): the tile's weight and the operand's scale atoms into tensor memory, then per
// K128 block (two per ring slot) 4 x K32 block-scaled MMAs into the tile's own kTokens accumulator columns, in block
// order (one FP32 accumulation chain); each slot is released (commit) once read, then acc_bar. The operand image
// holds one box of 4 blocks: with 8 blocks (Q / K / V items) box 1 replaces box 0 half by half, each half once box
// 0's MMAs of its image blocks are done (box_free[h] commit, then act_full[1 + h]). Ring item of tile t, slot s:
// item0 + t * slots + s (slots = blocks / 2).
template <bool kDiag>
__device__ __forceinline__ void issue_proj_tile(const Params &p, const Deadline<kDiag> &dl, const Ring &ring,
                                                uint32_t tmem, uint32_t scratch_u32, const ProjItem &it,
                                                uint32_t act_full, uint32_t act_sf_full, uint32_t sfa_full,
                                                uint32_t acc_bar, int tile,
                                                uint32_t item0, uint32_t weight_scale, uint32_t box_free,
                                                uint32_t wts_ready) {
  const uint32_t sfa = tmem + kTmemProjSfa + 4u * uint32_t(tile * kMaxItemBlocks);
  const uint32_t sfb = tmem + kTmemProjSfb + 4u * uint32_t(tile * kMaxItemBlocks);
  const int slots = it.blocks / kBlocksPerSlot;
  // The weight scale atoms go to tensor memory before the activation (or O image) is waited for: they landed
  // long before it, so only the activation's scale copies stay ahead of the MMAs.
  mbar_wait<kDiag>(p, dl, 0x710u, sfa_full, 0u);
  tc_fence_after();
  for (int b = 0; b < it.blocks; ++b)
    tc_copy_sf(sfa + 4u * uint32_t(b), scratch_u32 + weight_scale + uint32_t(tile * kMaxItemBlocks + b) * kSfAtomBytes);
  // Box 0's scale atoms (their own barrier: they land ahead of the image) into tensor memory, then the image.
  mbar_wait<kDiag>(p, dl, 0x714u, act_sf_full, 0u);
  tc_fence_after();
  const int box_blocks = it.blocks < kXqBoxBlocks ? it.blocks : kXqBoxBlocks;
  for (int b = 0; b < box_blocks; ++b) tc_copy_sf(sfb + 4u * uint32_t(b), scratch_u32 + kActScale + b * kSfAtomBytes);
  mbar_wait<kDiag>(p, dl, 0x711u, act_full, 0u);  // box 0's image
  tc_fence_after();
  const uint32_t d = tmem + kTmemProjAcc + kTmemProjTile * uint32_t(tile);
  for (int s = 0; s < slots; ++s) {
    const uint32_t item = item0 + uint32_t(tile * slots + s);
    const int b0 = s * kBlocksPerSlot;  // the slot's first K block
    if constexpr (kBox1Early) {
      if (b0 == kXqBoxBlocks) {
        // An 8-block item's box 1 (its own image, loaded with box 0) and its scale atoms: one wait.
        mbar_wait<kDiag>(p, dl, 0x713u, act_full + 8u, 0u);
        tc_fence_after();
#pragma unroll
        for (int j = 0; j < kXqBoxBlocks; ++j)
          tc_copy_sf(sfb + 4u * uint32_t(kXqBoxBlocks + j), scratch_u32 + kActScale2 + uint32_t(j) * kSfAtomBytes);
      }
    } else if (b0 >= kXqBoxBlocks) {
      // An 8-block item's blocks b0, b0 + 1: their half h of box 1 and its scale atoms in ring slot h of the tile (box 0's
      // weight slot, loaded once the worker warps copied those weights into tensor memory).
      const uint32_t h = uint32_t(b0 - kXqBoxBlocks) / uint32_t(kBlocksPerSlot);
      mbar_wait<kDiag>(p, dl, 0x713u + h, act_full + 8u * (1u + h), 0u);
      tc_fence_after();
#pragma unroll
      for (int j = 0; j < kBlocksPerSlot; ++j)
        tc_copy_sf(sfb + 4u * uint32_t(b0 + j),
                   ring.slot(item0 + uint32_t(tile * slots) + h) + kBox1SlotAtoms + uint32_t(j) * kSfAtomBytes);
    }
    // The slot's weights in tensor memory (the worker warps' copies: wts_ready[s], the slot's quad of warps).
    mbar_wait<kDiag>(p, dl, 0x100u | (item & 0xffu), wts_ready + 8u * uint32_t(tile * slots + s), 0u);
    tc_fence_after();
#pragma unroll
    for (int j = 0; j < kBlocksPerSlot; ++j) {
      const int b = s * kBlocksPerSlot + j;
      const uint32_t image = kBox1Early && b >= kXqBoxBlocks ? kActImage2 : kActImage;
      const uint64_t x = sw128_desc(
          !kBox1Early && b >= kXqBoxBlocks
              ? ring.slot(item0 + uint32_t(tile * slots) + uint32_t(b - kXqBoxBlocks) / uint32_t(kBlocksPerSlot)) +
                    uint32_t(j) * (kTokens * 128)
              : scratch_u32 + image + uint32_t(b % kXqBoxBlocks) * (kTokens * 128));
#pragma unroll
      for (int k = 0; k < 4; ++k)
        mma_mxf8_ta<kTokens>(d, tmem + kTmemProjA + 32u * uint32_t(b) + 8u * uint32_t(k), x + 2 * k,
                             sfa + 4u * uint32_t(b), sfb + 4u * uint32_t(b), (b | k) != 0, uint32_t(k));
    }
    // (the worker copies read the slot's weights long before; the producer may refill it) An 8-block item's box-0 weight
    // slots hold box 1 until the products of blocks 4..7: released after them (below).
    if (kBox1Early || it.blocks <= kXqBoxBlocks || s >= kXqBoxBlocks / kBlocksPerSlot) tc_commit(ring.empty_bar(item));
  }
  if (!kBox1Early && it.blocks > kXqBoxBlocks)
    for (int s = 0; s < kXqBoxBlocks / kBlocksPerSlot; ++s) tc_commit(ring.empty_bar(item0 + uint32_t(tile * slots + s)));
  tc_commit(acc_bar);
}
// The item's weight blocks from the ring into tensor memory as A operands (block b at kTmemProjA + 32 b: lane = weight
// row, column c = K bytes 4c .. 4c + 3 of the block, the layout of the tensor-core copies), by the worker warps as each
// ring slot lands: warps 4 s .. 4 s + 3 take slot s (warp w its lane quadrant w % 4 of both blocks, undoing the TMA's
// 128B swizzle), then one arrival each on wts_ready[s] once their stores completed. The products then read only their
// activation operand from shared memory (A from tensor memory).
template <bool kDiag>
__device__ __forceinline__ void weights_to_tmem(const Params &p, const Deadline<kDiag> &dl, const Ring &ring,
                                                uint32_t tmem, const ProjItem &it, uint32_t item0, uint32_t wts_ready,
                                                int warp, int lane) {
  const int s = warp / kGroupWarps, quad = warp % kGroupWarps, row = 32 * quad + lane;
  if (s >= it.tiles * (it.blocks / kBlocksPerSlot)) return;
  const uint32_t item = item0 + uint32_t(s);
  mbar_wait<kDiag>(p, dl, 0x100u | (item & 0xffu), ring.full_bar(item), Ring::phase(item));
#pragma unroll
  for (int j = 0; j < kBlocksPerSlot; ++j) {
    const uint32_t src = ring.slot(item) + uint32_t(j) * kBlockBytes + uint32_t(row) * 128u;
    uint32_t v[32];
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const uint4 x = lds_128(src + (uint32_t(c ^ (row & 7)) << 4));
      v[4 * c] = x.x;
      v[4 * c + 1] = x.y;
      v[4 * c + 2] = x.z;
      v[4 * c + 3] = x.w;
    }
    tmem_st32(tmem + kTmemProjA + 32u * uint32_t(kBlocksPerSlot * s + j) + (uint32_t(32 * quad) << 16), v);
  }
  tmem_wait_st();
  tc_fence_before();
  __syncwarp();
  if (lane == 0) mbar_arrive(wts_ready + 8u * uint32_t(s));
}
// The item's issuing threads on worker warps 0 .. tiles - 1 (one elected lane each), then every worker thread
// waits for the accumulators.
template <bool kDiag>
__device__ __forceinline__ void run_proj_parts(const Params &p, const Deadline<kDiag> &dl, const Ring &ring,
                                               uint32_t tmem, uint32_t scratch_u32, const ProjItem &it,
                                               uint32_t act_full, uint32_t act_sf_full, uint32_t sfa_full,
                                               uint32_t acc_bars,
                                               uint32_t item0, uint32_t weight_scale, uint32_t box_free,
                                               uint32_t wts_ready, int warp, int lane) {
  // The weights into tensor memory first (every worker warp with a slot; the issuing warp 0 copies slot 0).
  weights_to_tmem<kDiag>(p, dl, ring, tmem, it, item0, wts_ready, warp, lane);
  // The whole issuing warp makes the tile's operands warp-uniform (lane 0's), then one elected lane issues: its
  // tensor-core instructions take uniform registers directly (no per-instruction election loop).
  if (warp < it.tiles) {
    __syncwarp();
    const int tile = int(warp_uniform(uint32_t(warp)));
    const uint32_t u_tmem = warp_uniform(tmem), u_scratch = warp_uniform(scratch_u32);
    if (elect_one())
      issue_proj_tile<kDiag>(p, dl, ring, u_tmem, u_scratch, it, act_full, act_sf_full, sfa_full,
                             acc_bars + 8u * uint32_t(tile), tile, item0, weight_scale, box_free, wts_ready);
  }
  __syncwarp();
  for (int j = 0; j < it.tiles; ++j) mbar_wait<kDiag>(p, dl, 0x712u, acc_bars + 8u * uint32_t(j), 0u);
  tc_fence_after();
}
// Columns 8 c .. 8 c + 7 of tile `tile`'s accumulator (this warp's lane quadrant).
__device__ __forceinline__ void load_acc8(uint32_t tmem, int tile, int c, int quad, uint32_t (&v)[8]) {
  tmem_ld8(tmem + kTmemProjAcc + kTmemProjTile * uint32_t(tile) + uint32_t(8 * c) + (uint32_t(32 * quad) << 16), v);
}
// Partials of (head, K split): FP32 [token][row].
__device__ __forceinline__ float *part_ptr(const Params &p, int head, int split) {
  return reinterpret_cast<float *>(p.arena + arena::kPartRec) + (size_t(head) * kMaxSplits + split) * (size_t(kTokens) * kTileM);
}
// Every tile's accumulator (lane = weight row, column = token) as untagged FP32 partials of head it.head + t (the
// caller releases the heads' partial counters after a worker barrier). Worker warp w reads the lanes of quadrant
// w % 4; groups take the 8-token column chunks round robin. Each warp store covers 128 contiguous bytes (32 rows of
// one token).
__device__ __forceinline__ void store_partials(const Params &p, uint32_t tmem, const ProjItem &it, int warp, int lane) {
  const int row = 32 * (warp % kGroupWarps) + lane, group = warp / kGroupWarps;
  constexpr int kChunksPerGroup = (kTokens / 8 + kGroups - 1) / kGroups;  // 3 at B = 9..12
  const uint32_t quadrant = uint32_t(32 * (warp % kGroupWarps)) << 16;
  for (int t = 0; t < it.tiles; ++t) {
    float *base = part_ptr(p, it.head + t, it.split);
    // The tile's chunks of this group (columns 8 c .. 8 c + 7, c = group + 4 j) loaded together, one wait (unconditional
    // loads: a predicated one made the compiler wait for each before the next; a chunk past the tokens reads allocated
    // accumulator columns that are not stored).
    uint32_t v[kChunksPerGroup][8];
#pragma unroll
    for (int j = 0; j < kChunksPerGroup; ++j) {
      const int c = group + kGroups * j;
      asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                   : "=r"(v[j][0]), "=r"(v[j][1]), "=r"(v[j][2]), "=r"(v[j][3]), "=r"(v[j][4]), "=r"(v[j][5]),
                     "=r"(v[j][6]), "=r"(v[j][7])
                   : "r"(tmem + kTmemProjAcc + kTmemProjTile * uint32_t(t) + uint32_t(8 * c) + quadrant)
                   : "memory");
    }
    tmem_wait_ld();
#pragma unroll
    for (int j = 0; j < kChunksPerGroup; ++j) {
      const int c = group + kGroups * j;
      if (c < kTokens / 8) {
#pragma unroll
        for (int i = 0; i < 8; ++i) base[size_t(8 * c + i) * kTileM + row] = __uint_as_float(v[j][i]);
      }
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
  int64_t pos;  // the token's position (lanes < 16; its RoPE row is loaded by fin_rope)
  uint2 graw;   // the head's gammas of dims 4 lane .. 4 lane + 3 (BF16; converted by fin_rope)
};
__device__ __forceinline__ int norm_index(int head) {
  return head < kHeads ? 0 : (head == kHeadK ? 1 : (head == kHeadQi ? 2 : 3));
}
// The finisher's work over the 16 worker warps: warp w serves token 16 j + w of the task's request pair j (warps
// past the pair's tokens are idle); a Q head-pair task finishes both heads (h, then h + 8) on every warp (the same
// gamma, slot and RoPE row: one FinInputs).
__device__ __forceinline__ int fin_token(const FinishTask &task, int warp) { return task.tok0 + warp; }
__device__ __forceinline__ bool fin_active(const FinishTask &task, int warp) { return warp < task.ntok; }
__device__ __forceinline__ void fin_prefetch(const Params &p, int head, int tok, int lane, FinInputs &in) {
  const int d0 = lane * 4;
  // (loads only: their values are first used by fin_rope, so no worker warp waits for them ahead of the PROJ copies)
  in.graw = head != kHeadV ? *reinterpret_cast<const uint2 *>(p.head_norm[norm_index(head)] + d0) : make_uint2(0u, 0u);
  in.slot = p.slot_mapping[tok];
  in.pos = lane < 16 ? p.positions[tok] : 0;
}
// fin_prefetch with the token's position already known (pos: read from the caller's shared copy of the positions).
__device__ __forceinline__ void fin_prefetch_pos(const Params &p, int head, int tok, int lane, int64_t pos,
                                                 FinInputs &in) {
  const int d0 = lane * 4;
  in.graw = head != kHeadV ? *reinterpret_cast<const uint2 *>(p.head_norm[norm_index(head)] + d0) : make_uint2(0u, 0u);
  in.slot = p.slot_mapping[tok];
  in.pos = lane < 16 ? pos : 0;
}
// The RoPE row of the token (its address depends on the position load of fin_prefetch): loaded after the CTA's PROJ
// item was issued and its weights copied, so that no worker warp waits for the position load ahead of those copies.
// Lane 0 also warms the lines the finish will store into (see kWarmL2): the token's Q / QI records, or its NVFP4 cache
// row (codes and scales) of K / V / KI, which the KiReady / KvReady release then need not wait to fill.
__device__ __forceinline__ void fin_rope(const Params &p, int head, int tok, int lane, FinInputs &in, bool warm = true) {
  if (kWarmL2 && warm && lane == 0) {
    if (head < kHeads) {
      const uint8_t *rec = p.arena + arena::kQRec + (size_t(tok) * kHeads + head) * (kHeadDim / 8) * 16;
      prefetch_line(rec);
      prefetch_line(rec + 128);
    } else if (head == kHeadQi) {
      const uint8_t *rec = p.arena + arena::kQiRec + size_t(tok) * (kHeadDim / 8) * 16;
      prefetch_line(rec);
      prefetch_line(rec + 128);
    } else if (in.slot >= 0) {
      const int64_t page = in.slot / kPage, row = in.slot % kPage;
      const uint8_t *data = head == kHeadK ? p.k_data : head == kHeadV ? p.v_data : p.ki_data;
      const uint8_t *scale = head == kHeadK ? p.k_scale : head == kHeadV ? p.v_scale : p.ki_scale;
      const int64_t dstride = head == kHeadK ? p.k_data_stride : head == kHeadV ? p.v_data_stride : p.ki_data_stride;
      const int64_t sstride = head == kHeadK ? p.k_scale_stride : head == kHeadV ? p.v_scale_stride : p.ki_scale_stride;
      prefetch_line(data + page * dstride + row * (kHeadDim / 2));
      prefetch_line(scale + page * sstride + row * (kHeadDim / 16));
    }
  }
  in.gamma[0] = bf16_lo(in.graw.x);
  in.gamma[1] = bf16_hi(in.graw.x);
  in.gamma[2] = bf16_lo(in.graw.y);
  in.gamma[3] = bf16_hi(in.graw.y);
  if (lane < 16) {
    const int d0 = lane * 4;
    const __nv_bfloat16 *cs = p.cos_sin + in.pos * kRotaryDim;
    const int base = (lane < 8 ? d0 : d0 - 32);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      in.cosv[i] = __bfloat162float(cs[base + i]);
      in.sinv[i] = __bfloat162float(cs[32 + base + i]);
    }
  }
}

// Head RMSNorm and NeoX RoPE of one token's head (every head but V; lane owns dims 4 lane .. 4 lane + 3).
__device__ __forceinline__ void norm_rope(const Params &p, const float (&g)[4], const FinInputs &in, int lane,
                                          float (&v)[4]) {
  {
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) ss = __fmaf_rn(v[i], v[i], ss);
    ss = warp_sum(ss);
    const float inv = __frcp_rn(__fsqrt_rn(__fadd_rn(__fdiv_rn(ss, float(kHeadDim)), p.head_eps)));
#pragma unroll
    for (int i = 0; i < 4; i += 2) {  // (dim pairs as f32x2: each lane is the scalar v inv (1 + g), bitwise)
      const float2 vg =
          f2_unpack(f2_mul(f2_mul(f2_pack(v[i], v[i + 1]), f2_pack(inv, inv)), f2_add(f2_pack(1.f, 1.f), f2_pack(g[i], g[i + 1]))));
      v[i] = vg.x;
      v[i + 1] = vg.y;
    }
    // NeoX RoPE on dims 0..63: lane l < 8 pairs with lane l + 8.
    float partner[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) partner[i] = __shfl_xor_sync(0xffffffffu, v[i], 8);
    if (lane < 16) {
#pragma unroll
      for (int i = 0; i < 4; i += 2) {
        const uint64_t vc = f2_mul(f2_pack(v[i], v[i + 1]), f2_pack(in.cosv[i], in.cosv[i + 1]));
        const uint64_t ps = f2_mul(f2_pack(partner[i], partner[i + 1]), f2_pack(in.sinv[i], in.sinv[i + 1]));
        const float2 rv = f2_unpack(lane < 8 ? f2_sub(vc, ps) : f2_add(vc, ps));
        v[i] = rv.x;
        v[i + 1] = rv.y;
      }
    }
  }
}

// Head RMSNorm (not V), NeoX RoPE (not V), then E4M3 Q / QI or an NVFP4 cache row.
__device__ __forceinline__ void finish_head(const Params &p, int head, const float (&g)[4],
                                            const FinInputs &in, int tok, int lane, float (&v)[4],
                                            uint32_t tag) {
  const int d0 = lane * 4;
  if (head != kHeadV) norm_rope(p, g, in, lane, v);
  if (head < kHeads) {
    const uint32_t q = f32x4_to_e4m3x4(v[0], v[1], v[2], v[3]);
    const size_t off = (size_t(tok) * kHeads + head) * kHeadDim + d0;
    // Tagged records for ATTN first (lane 2m writes dims 8m .. 8m + 7 of (token, head)), then the outputs (q_out's
    // kernel-parameter line is cold at its first use: its address must not hold the records behind it).
    const uint32_t partner = __shfl_xor_sync(0xffffffffu, q, 1);
    if ((lane & 1) == 0)
      st_rec(p.arena + arena::kQRec + ((size_t(tok) * kHeads + head) * (kHeadDim / 8) + lane / 2) * 16, q,
             partner, 0u, tag);
    *reinterpret_cast<uint32_t *>(p.arena + arena::kQ8 + off) = q;
    *reinterpret_cast<uint32_t *>(p.q_out + off) = q;
  } else if (head == kHeadQi) {
    const uint32_t q = f32x4_to_e4m3x4(v[0], v[1], v[2], v[3]);
    const size_t off = size_t(tok) * kHeadDim + d0;
    // The tagged records for SCORE first (lane 2m writes dims 8m .. 8m + 7: the indexer's critical path), then the
    // outputs (qi_out's kernel-parameter line is cold at its first use: its address must not hold the records behind it).
    const uint32_t partner = __shfl_xor_sync(0xffffffffu, q, 1);
    if ((lane & 1) == 0)
      st_rec(p.arena + arena::kQiRec + (size_t(tok) * (kHeadDim / 8) + lane / 2) * 16, q, partner, 0u, tag);
    *reinterpret_cast<uint32_t *>(p.arena + arena::kQi8 + off) = q;
    *reinterpret_cast<uint32_t *>(p.qi_out + off) = q;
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

// Finish the task's heads for the tokens of its request pair (every worker thread calls; see fin_token): per head
// the warp loads the 12 splits' rows d0 .. d0 + 3 of its token (one 16-byte load per split, all in flight at once) and
// sums them in split order. With two heads, the second head's loads are in flight while the first head is finished. No
// CTA barrier. (Non-mega: the caller's griddepcontrol.wait orders the loads after the PROJ stage; no PartReady counter.)
template <bool kDiag>
__device__ __forceinline__ void qkfin_records(const Params &p, const Deadline<kDiag> &dl, const FinishTask &task,
                                              const FinInputs &fin, uint8_t *scratch, uint64_t epoch, uint32_t tag,
                                              int tid) {
  const int lane = tid & 31, warp = tid >> 5, d0 = lane * 4;
  if (!fin_active(task, warp)) return;
  const int tok = fin_token(task, warp);
  uint4 r[kMaxSplits];
  int splits = 0;  // the K splits of the loaded head (12 for QI / KI, 6 for Q / K / V)
  auto load = [&](int head) {
    splits = head_splits(head);
    const float *src = part_ptr(p, head, 0) + size_t(tok) * kTileM + d0;
#pragma unroll
    for (int s = 0; s < kMaxSplits; ++s)
      if (s < splits) r[s] = ld_cg_128(src + size_t(s) * (size_t(kTokens) * kTileM));
  };
  auto sum = [&](float (&v)[4]) {
    v[0] = __uint_as_float(r[0].x);
    v[1] = __uint_as_float(r[0].y);
    v[2] = __uint_as_float(r[0].z);
    v[3] = __uint_as_float(r[0].w);
    // (dims 0, 1 | 2, 3 as f32x2 pairs: each lane's split-order chain is the scalar one, bitwise)
    uint64_t v01 = f2_pack(v[0], v[1]), v23 = f2_pack(v[2], v[3]);
#pragma unroll
    for (int s = 1; s < kMaxSplits; ++s) {
      if (s < splits) {
        v01 = f2_add(v01, f2_pack(__uint_as_float(r[s].x), __uint_as_float(r[s].y)));
        v23 = f2_add(v23, f2_pack(__uint_as_float(r[s].z), __uint_as_float(r[s].w)));
      }
    }
    const float2 s01 = f2_unpack(v01), s23 = f2_unpack(v23);
    v[0] = s01.x;
    v[1] = s01.y;
    v[2] = s23.x;
    v[3] = s23.y;
  };
  float v[4];
  load(task.heads[0]);
  sum(v);
  if (task.nh == 2) {
    load(task.heads[1]);
    finish_head(p, task.heads[0], fin.gamma, fin, tok, lane, v, tag);
    sum(v);
    finish_head(p, task.heads[1], fin.gamma, fin, tok, lane, v, tag);
  } else {
    finish_head(p, task.heads[0], fin.gamma, fin, tok, lane, v, tag);
  }
}

// Non-mega SCORE stage: a single-head finisher task (B <= 12: every Q task finishes one head) split in two around the
// CTA's own QI tile, so that the task's partial loads are in flight together with the tile's: task_load issues this
// warp's token's K-split loads, task_finish sums them in split order exactly as qkfin_records does and finishes the head
// (bitwise qkfin_records' outputs).
static_assert(kQSingleHead, "every finisher task finishes one head");
__device__ __forceinline__ void task_load(const Params &p, const FinishTask &task, int warp, int lane,
                                          uint4 (&r)[kMaxSplits]) {
  if (!fin_active(task, warp)) return;
  const int splits = head_splits(task.heads[0]);
  const float *src = part_ptr(p, task.heads[0], 0) + size_t(fin_token(task, warp)) * kTileM + lane * 4;
#pragma unroll
  for (int s = 0; s < kMaxSplits; ++s)
    if (s < splits) r[s] = ld_cg_128(src + size_t(s) * (size_t(kTokens) * kTileM));
}
__device__ __forceinline__ void task_finish(const Params &p, const FinishTask &task, const FinInputs &fin,
                                            const uint4 (&r)[kMaxSplits], uint32_t tag, int warp, int lane) {
  if (!fin_active(task, warp)) return;
  const int splits = head_splits(task.heads[0]);
  uint64_t v01 = f2_pack(__uint_as_float(r[0].x), __uint_as_float(r[0].y));
  uint64_t v23 = f2_pack(__uint_as_float(r[0].z), __uint_as_float(r[0].w));
#pragma unroll
  for (int s = 1; s < kMaxSplits; ++s) {
    if (s < splits) {
      v01 = f2_add(v01, f2_pack(__uint_as_float(r[s].x), __uint_as_float(r[s].y)));
      v23 = f2_add(v23, f2_pack(__uint_as_float(r[s].z), __uint_as_float(r[s].w)));
    }
  }
  const float2 s01 = f2_unpack(v01), s23 = f2_unpack(v23);
  float v[4] = {s01.x, s01.y, s23.x, s23.y};
  finish_head(p, task.heads[0], fin.gamma, fin, fin_token(task, warp), lane, v, tag);
}

// Non-mega SCORE stage (no FIN stage): one warp's token of an indexer head (QI, or KI on the CTA scoring the request's
// straddled page) summed from the PROJ stage's partials (the caller's griddepcontrol.wait orders the loads after the PROJ
// stage): the K splits loaded at once and summed in split order exactly as qkfin_records sums them (bitwise the values
// the head's output task finishes; several CTAs read these partials, so none of them is dropped from L2).
__device__ __forceinline__ void load_sum_head(const Params &p, int head, int tok, int lane, float (&v)[4]) {
  const int splits = head_splits(head);
  const float *src = part_ptr(p, head, 0) + size_t(tok) * kTileM + lane * 4;
  uint4 r[kMaxSplits];
#pragma unroll
  for (int s = 0; s < kMaxSplits; ++s)
    if (s < splits) r[s] = ld_cg_128(src + size_t(s) * (size_t(kTokens) * kTileM));
  uint64_t v01 = f2_pack(__uint_as_float(r[0].x), __uint_as_float(r[0].y));
  uint64_t v23 = f2_pack(__uint_as_float(r[0].z), __uint_as_float(r[0].w));
#pragma unroll
  for (int s = 1; s < kMaxSplits; ++s) {
    if (s < splits) {
      v01 = f2_add(v01, f2_pack(__uint_as_float(r[s].x), __uint_as_float(r[s].y)));
      v23 = f2_add(v23, f2_pack(__uint_as_float(r[s].z), __uint_as_float(r[s].w)));
    }
  }
  const float2 s01 = f2_unpack(v01), s23 = f2_unpack(v23);
  v[0] = s01.x;
  v[1] = s01.y;
  v[2] = s23.x;
  v[3] = s23.y;
}

// After the task's outputs (the caller's worker barrier orders every lane's partial loads before these): the 128-byte
// lines of the task's partials that this warp read (four per K split: lanes 0, 8, 16, 24 one each) dropped from L2
// without a write-back. This warp is the only reader of these lines in the call, they are never polled (non-mega: the
// FIN stage reads them once after its griddepcontrol.wait on the PROJ stage), and the split's PROJ CTA rewrites every
// one of them (all tokens and rows of its tile) in the PROJ stage of every later call, which completes before the next
// FIN stage reads them; dropped, their dirty data no longer takes HBM write bandwidth from a later KI / K / V stream
// when L2 evicts them.
__device__ __forceinline__ void drop_partials(const Params &p, const FinishTask &task, int tid) {
  const int lane = tid & 31, warp = tid >> 5;
  if (!fin_active(task, warp) || (lane & 7) != 0) return;
  const int tok = fin_token(task, warp);
  for (int k = 0; k < task.nh; ++k) {
    const int head = task.heads[k], splits = head_splits(head);
    const float *src = part_ptr(p, head, 0) + size_t(tok) * kTileM + lane * 4;
#pragma unroll
    for (int s = 0; s < kMaxSplits; ++s)
      if (s < splits) discard_l2_line(src + size_t(s) * (size_t(kTokens) * kTileM));
  }
}

__device__ __forceinline__ int ready_counter(int head) {
  return head < kHeads ? arena::kCntQReady
                       : (head == kHeadQi ? arena::kCntQiReady
                                          : (head == kHeadKi ? arena::kCntKiReady : arena::kCntKvReady));
}

}  // namespace attention_b9_12::ATTENTION_NS::proj
