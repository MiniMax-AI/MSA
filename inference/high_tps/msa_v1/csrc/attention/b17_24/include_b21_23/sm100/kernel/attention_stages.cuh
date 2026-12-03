/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// The non-mega form of the tensor-core mega kernel (this tree's request counts): one call is a fixed chain of nine stage
// kernels, NORM -> PROJ -> FIN -> SCORE -> TOPK -> ATTN -> COMBINE -> OPROJ (+ mailbox publish) -> FINAL, each running the
// persistent kernel's OP device code on the CTAs that have the OP's role in its role table (blockIdx = the persistent CTA
// id; OPROJ and COMBINE: compact maps). Every cross-CTA dependency of the persistent kernel between two OPs (an arrival
// counter or a tagged / polled record) is a stage boundary: the later stage is launched with programmatic stream
// serialization and waits (griddepcontrol.wait, stage_wait) at the program point of the persistent kernel's acquire /
// poll; the work before that point (barrier init, TMEM allocation, tensor-map prefetch, weight copies, inputs, page-table
// staging, cache pages that cannot hold this call's rows) runs before the wait. Shared-memory handoffs between OPs of one
// persistent CTA that cross a stage boundary go through the arena (the primary row's Q tile: kQ8; the QI tile: kQi8; the
// TopK selections of every row: kTopkRec; the overflow rows' Q tiles: kOvQTile) or are recomputed by the same pure
// functions (request lengths, score_work). The overflow rows' helper chunks (ATTN) and their owners' merges (COMBINE)
// meet through the arena chunk records at the ATTN | COMBINE boundary (the persistent kernel's HelpDone counters). The
// OPROJ split exchange (tagged partner records between the two K-split CTAs of a Wo tile) is a cross-CTA dependency
// inside one OP: it stays inside the OPROJ stage (tag = the call epoch), whose grid must be co-resident. The only poll
// left across kernels is FINAL's poll of the TP4 mailbox (the other ranks' vectors).
#pragma once

#include "../collective/tc_proj.cuh"
#include "../collective/tc_oproj.cuh"

namespace attention_b17_24::ATTENTION_NS {

// ---- stage geometry -----------------------------------------------------------------
// The ring-region kernels keep the persistent kernel's layout (ring 1024-aligned, then the scratch at the same
// offsets); the others use their scratch from the 128-aligned start of the dynamic shared memory.
__device__ __forceinline__ uint8_t *ring_region(uint8_t *dyn) {
  return dyn + ((1024u - (smem_u32(dyn) & 1023u)) & 1023u);
}
__device__ __forceinline__ uint8_t *scratch_region(uint8_t *dyn) {
  return dyn + ((128u - (smem_u32(dyn) & 127u)) & 127u);
}
constexpr int kNumStages = 8;  // NORM, PROJ, FIN, SCORE, TOPK + ATTN, COMBINE, OPROJ, FINAL
static_assert(kOverflowRows > 0, "this tree serves request counts with overflow rows");
// NORM: CTA kNormCtaBase + b (one or two tokens each). It also advances the call's epoch and multi-token mailbox
// generation word of every persistent CTA (the persistent kernel: each CTA at its entry), so it must cover the grid.
constexpr int kNormGrid = kTokens > kGrid ? kTokens : kGrid;  // one token per CTA (see norm_stage)
constexpr int kNormGridTokenBase = kNormGrid - kTokens;
static_assert(kNormGrid >= kGrid, "the NORM stage covers every persistent CTA (epoch words)");
constexpr uint32_t kNormSmem = 256u;  // the RMS warp sums (two halves x 8 warps)
// PROJ: CTA b = item b.
constexpr int kProjGrid = kProjItems;
constexpr uint32_t kProjSmem = kRingBytes + kProjScratchBytes + 1024u;
// FIN: the row CTAs (each finishes its row's Q heads; the head finishers and the overflow owners are row CTAs).
constexpr int kFinGrid = kTokens;  // one token per CTA (fin_stage)
static_assert(kIdxFinishBase + kIdxFinishers <= kFinGrid && kOverflowRows <= kFinGrid, "the finishers are FIN CTAs");
// SCORE: every persistent CTA (score_work decides each CTA's range at run time).
constexpr int kScoreGrid = kGrid;
constexpr uint32_t kScoreSmem = kRingBytes + kScoreScratchEnd + 1024u;
// TOPK and ATTN: the row CTAs (an owner also takes its overflow row's selection; a chunk CTA its chunks).
constexpr int kTopkGrid = kPrimaryRows;
constexpr uint32_t kTopkSmem = score::kTopkTable + kMaxPages * 4u + 128u;
static_assert(score::kHalfScratch1 + score::kHalfIds + 64 <= score::kTopkTable + kMaxPages * 4u, "the halves fit");
constexpr int kAttnGrid = kPrimaryRows;
constexpr uint32_t kAttnSmem = kRingBytes + attn::kGScratchEnd + 1024u;
// COMBINE: the overflow owners (CTA b = owner b).
constexpr int kCombineGrid = kOverflowRows;
constexpr uint32_t kCombineSmem = attn::kRowInvL + kHeads * 4u + 128u;
// OPROJ: the CTAs with an OPROJ item, the last kOprojItems CTAs (CTA kGrid - kOprojItems + b).
constexpr int kOprojGrid = kOprojItems;
constexpr int kOprojCta0 = kGrid - kOprojItems;
static_assert(!has_oproj_item(kOprojCta0 - 1) && has_oproj_item(kOprojCta0) && has_oproj_item(kGrid - 1),
              "the OPROJ items lie on the last CTAs");
constexpr uint32_t kOprojSmem = kRingBytes + oproj::kOWeightScale + kOprojBlocks * kSfAtomBytes + 1024u;
// FINAL: CTA kFinalCtaBase + b.
// Non-mega: one token per FINAL CTA (kTokens CTAs of oproj::kFinalThreads threads, two per SM where the tokens exceed
// the SMs; the persistent kernel's 148 CTAs took two tokens each past the grid).
constexpr int kFinalGrid = kTokens;
constexpr uint32_t kFinalSmem = oproj::kFinalGamma + kHidden * 2u + 128u;
static_assert(kProjSmem <= kDynamicSmemAlloc && kScoreSmem <= kDynamicSmemAlloc && kAttnSmem <= kDynamicSmemAlloc &&
                  kOprojSmem <= kDynamicSmemAlloc,
              "every stage fits the persistent kernel's shared memory");
// Diagnostics: stage s stamps its entry at trace id 21 + s (PROJ 22 .. FINAL 29; NORM: id 0, the call entry); the OP
// stamps keep the persistent kernel's ids (OPROJ / COMBINE: per blockIdx of their compact grids).
constexpr int kTraceStage0 = 21;
// The call epoch of persistent CTA cta (advanced by the NORM stage): the tag of this call's records.
__device__ __forceinline__ uint32_t call_tag(const Params &p, int cta) {
  return uint32_t(ld_relaxed_u64(reinterpret_cast<const uint64_t *>(p.arena + arena::kEpochs) + cta));
}
// The multi-token mailbox generation of this call for persistent CTA cta (its word, advanced by the NORM stage).
__device__ __forceinline__ int call_mt_stage(const Params &p, int cta) {
  return int(ld_relaxed_u32(oproj::mt_epoch_word(p, cta)) % uint32_t(mailbox::kGenerations));
}

// ---- NORM ---------------------------------------------------------------------------
template <bool kDiag>
__global__ __launch_bounds__(kWorkerThreads, 1) void norm_stage(const __grid_constant__ Params p) {
  extern __shared__ uint8_t dyn_smem[];
  __shared__ volatile uint32_t norm_loads_done;
  uint8_t *scratch = scratch_region(dyn_smem);
  // Non-mega NORM: one token per CTA on a grid of max(kGrid, kTokens) CTAs (the persistent kernel's 148 CTAs took two
  // tokens each past the grid); CTA b < kGrid also advances persistent CTA b's call words.
  const int b = int(blockIdx.x), tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int token = b - kNormGridTokenBase;
  const bool norm = (p.phase_mask & kPhProj) != 0 && token >= 0;
  proj::NormLoads norm_in;
  if (norm) proj::norm_load(p, token, tid, norm_in);
  if (tid == 0) {
    if (b < kGrid) {
      // The call's epoch of persistent CTA b and its multi-token mailbox generation word: each advances once per call
      // (the later stages read them: the call's record tag and mailbox stage).
      uint64_t *epoch_word = reinterpret_cast<uint64_t *>(p.arena + arena::kEpochs) + b;
      *epoch_word = *epoch_word + 1ull;
      if ((p.phase_mask & (kPhOproj | kPhFinal)) != 0) {
        uint32_t *mt = oproj::mt_epoch_word(p, b);
        *mt = *mt + 1u;
      }
    }
    norm_loads_done = 0u;
  }
  if (b < kGrid) trace<kDiag>(p, 0, tid);
  // The first stage (launched as the persistent kernel: no programmatic serialization): PROJ may launch at once.
  griddep_launch();
  __syncthreads();
  if (norm) {
    proj::norm_token(p, scratch, token, tid, warp, lane, norm_in, &norm_loads_done, true);
    if (b < kGrid) trace<kDiag>(p, 1, tid);
  }
}

// ---- PROJ ---------------------------------------------------------------------------
struct ProjControl {
  uint64_t bars[2 * kRingSlots];
  uint64_t sfa_full;            // the item's weight scale atoms landed (one transaction count)
  uint64_t act_full[kActBars];  // activation buffer b: its block landed ([0]: block 0 with every scale atom)
  uint64_t act_free[kActBufs];  // activation buffer b: the products of its block are complete (streaming)
  uint64_t w_moved;             // the workers moved the weights into tensor memory (the ring is free)
  uint64_t acc_part;            // the item's accumulator is complete (tensor-core commit)
  uint64_t acc_part0;           // two-pass PROJ: token tile 1's products are complete (tensor-core commit)
  uint32_t tmem_base;
};
// The producer lane: before the stage wait (weights only) the item's weight scale atoms and its 8 weight blocks (two
// K128 blocks per ring slot); then (the NORM stage's activation image and atoms: the persistent kernel's XqReady acquire)
// the activation as the persistent kernel's produce_proj streams it.
template <bool kDiag>
__device__ __forceinline__ void produce_proj(const Params &p, const Deadline<kDiag> &dl, const Ring &ring,
                                             ProjControl &ctl, uint32_t scratch_u32, const ProjItem &it) {
  const uint64_t policy = l2_evict_first();
  const uint32_t sf_bytes = uint32_t(it.blocks) * kSfAtomBytes;
  mbar_arrive_expect_tx(smem_u32(&ctl.sfa_full), sf_bytes);
  bulk_g2s(scratch_u32 + kWeightScale, p.proj_sf + (size_t(it.head) * kHiddenBlocks + it.block0) * kSfAtomBytes,
           sf_bytes, smem_u32(&ctl.sfa_full), policy);
  // Streamed products: the first kEarlyWeightSlots weight slots before the stage wait, the others right behind the first
  // round of activation blocks (the activation's TMA boxes, L2 hits, then queue behind half the item's HBM-bound weights
  // only; as the include_b17_18 tree). Tensor-memory forms: every slot before the wait.
  const int w_items = it.blocks / kBlocksPerSlot;
  auto load_weights = [&](int w) {
    const uint32_t item = uint32_t(w);
    const uint32_t slot = ring_reserve<kDiag>(p, dl, ring, item);
    ring_expect(ring, item, kSlotBytes);
    tma_load_3d(slot, &p.tm_proj, 0, it.head * kTileM, it.block0 + w * kBlocksPerSlot, ring.full_bar(item), policy);
  };
  constexpr bool kStreamed = !kProjTmemW && !kProjTwoPass;
  constexpr int kEarlyWeightSlots = kStreamed ? 2 : kRingSlots;
  for (int w = 0; w < w_items && w < kEarlyWeightSlots; ++w) load_weights(w);
  stage_wait();
  fence_proxy_async_global();
  const uint64_t keep = l2_evict_last();  // every head tile reads the same activation blocks
  if constexpr (kProjTmemW) {
    // Weights in tensor memory: once the workers moved them out of the ring (w_moved), every activation block at once
    // (block b on act_full[b], block 0 with every scale atom), the first kActRingBlocks into the ring's region; then
    // wait for the products (acc_part).
    mbar_wait<kDiag>(p, dl, 0x31du, smem_u32(&ctl.w_moved), 0u);
#pragma unroll 1
    for (int b = 0; b < it.blocks; ++b) {
      const uint32_t act = smem_u32(&ctl.act_full[b]);
      mbar_arrive_expect_tx(act, kActBlockBytes + (b == 0 ? uint32_t(it.blocks) * kActBlockAtomBytes : 0u));
      tma_load_3d(proj::act_block_addr(ring.base, scratch_u32, b), &p.tm_xq, 0, 0, it.block0 + b, act, keep);
      if (b == 0)
        bulk_g2s(scratch_u32 + kActScale, p.arena + arena::kXqAtoms + size_t(it.block0) * kActBlockAtomBytes,
                 uint32_t(it.blocks) * kActBlockAtomBytes, act, keep);
    }
    mbar_wait<kDiag>(p, dl, 0x31cu, smem_u32(&ctl.acc_part), 0u);
    return;
  }
  if constexpr (kProjTwoPass) {
    // Token tile 1's 8 blocks (one 64-row box each, zero-filled past the last token) with every scale atom into the
    // scratch (act_full[blocks]) at once; once the workers moved the weights out of the ring (w_moved), tile 0's 8
    // blocks into the ring's region (block b on act_full[b]); then wait for every product (acc_part).
    const uint32_t act1 = smem_u32(&ctl.act_full[kItemBlocks]);
    mbar_arrive_expect_tx(act1, uint32_t(it.blocks) * (kActBufBytes + kActBlockAtomBytes));
    for (int b = 0; b < it.blocks; ++b)
      for (int r = 0; r < kTile1BoxRows; r += kXqBoxRows)
        tma_load_3d(scratch_u32 + kActImage + uint32_t(b) * kActBufBytes + uint32_t(r) * 128u, &p.tm_xq, 0, kTileM + r,
                    it.block0 + b, act1, keep);
    bulk_g2s(scratch_u32 + kActScale, p.arena + arena::kXqAtoms + size_t(it.block0) * kActBlockAtomBytes,
             uint32_t(it.blocks) * kActBlockAtomBytes, act1, keep);
    mbar_wait<kDiag>(p, dl, 0x31du, smem_u32(&ctl.w_moved), 0u);
#pragma unroll 1
    for (int b = 0; b < it.blocks; ++b) {
      const uint32_t act = smem_u32(&ctl.act_full[b]);
      mbar_arrive_expect_tx(act, kTile0BlockBytes);
      for (int r = 0; r < kTileM; r += kXqBoxRows)
        tma_load_3d(ring.base + uint32_t(b) * kTile0BlockBytes + uint32_t(r) * 128u, &p.tm_xq, 0, r, it.block0 + b,
                    act, keep);
    }
    mbar_wait<kDiag>(p, dl, 0x31cu, smem_u32(&ctl.acc_part), 0u);
    return;
  }
#pragma unroll 1
  for (int b = 0; b < it.blocks; ++b) {
    if (kStreamed && b == kActBufs)
      for (int w = kEarlyWeightSlots; w < w_items; ++w) load_weights(w);
    const uint32_t buf = uint32_t(b % kActBufs), act = smem_u32(&ctl.act_full[buf]);
    if (b >= kActBufs) mbar_wait<kDiag>(p, dl, 0x31au, smem_u32(&ctl.act_free[buf]), uint32_t(b / kActBufs - 1) & 1u);
    mbar_arrive_expect_tx(act, kActBlockBytes + (b == 0 ? uint32_t(it.blocks) * kActBlockAtomBytes : 0u));
    tma_load_3d(scratch_u32 + kActImage + buf * kActBlockBytes, &p.tm_xq, 0, 0, it.block0 + b, act, keep);
    if (b == 0)
      bulk_g2s(scratch_u32 + kActScale, p.arena + arena::kXqAtoms + size_t(it.block0) * kActBlockAtomBytes,
               uint32_t(it.blocks) * kActBlockAtomBytes, act, keep);
  }
}

template <bool kDiag>
__global__ __launch_bounds__(kBlock, 1) void proj_stage(const __grid_constant__ Params p) {
  extern __shared__ uint8_t dyn_smem[];
  __shared__ __align__(16) ProjControl ctl;
  uint8_t *ring_mem = ring_region(dyn_smem);
  const uint32_t scratch_u32 = smem_u32(ring_mem + kRingBytes);
  const int cta = int(blockIdx.x), tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const bool proj = (p.phase_mask & kPhProj) != 0 && has_proj_item(cta);
  const ProjItem it = proj_item(cta);
  if (warp == kProducerWarp) {
    // Every barrier of the stage has count 1 (the ring's full / empty, the activation buffers', the scales', the
    // accumulators', w_moved).
    constexpr uint32_t kBars = offsetof(ProjControl, tmem_base) / 8;
    static_assert(offsetof(ProjControl, bars) == 0 && kBars <= 32, "one barrier per producer lane");
    if (uint32_t(lane) < kBars) mbar_init(smem_u32(&ctl) + 8u * uint32_t(lane), 1u);
    mbar_fence_init();
    if (lane == 0) {
      prefetch_tensormap(&p.tm_proj);
      prefetch_tensormap(&p.tm_xq);
    }
  }
  if (warp == kMmaWarp) tmem_alloc(smem_u32(&ctl.tmem_base), kTmemCols);
  trace<kDiag>(p, kTraceStage0 + 1, tid);
  tc_fence_before();
  cta_sync();
  tc_fence_after();
  const uint32_t tmem = ctl.tmem_base;
  Deadline<kDiag> dl;
  dl.start(p);
  const Ring ring = make_ring(ring_mem, ctl.bars);
  if (warp == kProducerWarp) {
    if (lane == 0) {
      if (proj)
        produce_proj<kDiag>(p, dl, ring, ctl, scratch_u32, it);
      else
        stage_wait();
    }
  } else if (warp < kWorkerWarps && proj) {
    // ---- PROJ: the accumulator as partial records (read by the FIN stage kernel after its stage wait) ----
    if constexpr (kProjTmemW) {
      // The item's weights into tensor memory (before the stage wait: weights), then the ring's region is free for the
      // activation: the ring items are released.
      proj::w_to_tmem<kDiag>(p, dl, ring, tmem, warp, lane);
      tc_fence_before();
      worker_sync();
      tc_fence_after();
      if (tid == 0) {
        for (int i = 0; i < proj_slots(it); ++i) ring_release(ring, uint32_t(i));
        mbar_arrive(smem_u32(&ctl.w_moved));
        trace<kDiag>(p, 17, tid);  // diagnostics: PROJ weights moved into tensor memory
      }
    }
    if constexpr (kProjTwoPass) {
      // The item's weights into tensor memory (the ring's region is then free for tile 0's activation: w_moved). Worker
      // warp 0 issues tile 1's products, then tile 0's; groups 1..3 store tile 1's partials while tile 0's activation
      // lands, then every worker stores tile 0's.
      proj::w_to_tmem<kDiag>(p, dl, ring, tmem, warp, lane);
      tc_fence_before();
      worker_sync();
      tc_fence_after();
      if (tid == 0) {
        for (int i = 0; i < proj_slots(it); ++i) ring_release(ring, uint32_t(i));
        mbar_arrive(smem_u32(&ctl.w_moved));
        trace<kDiag>(p, 17, tid);  // diagnostics: PROJ weights moved into tensor memory
      }
      if (warp == 0 && lane == 0)
        proj::issue_proj2<kDiag>(p, dl, tmem, scratch_u32, ring.base, it, smem_u32(&ctl.act_full[0]),
                                 smem_u32(&ctl.sfa_full), smem_u32(&ctl.acc_part0), smem_u32(&ctl.acc_part));
      __syncwarp();
      if (warp >= kGroupWarps) {
        mbar_wait<kDiag>(p, dl, 0x714u, smem_u32(&ctl.acc_part0), 0u);
        tc_fence_after();
        proj::store_partials_chunks(p, tmem, it, warp % kGroupWarps, lane, warp / kGroupWarps - 1, kGroups - 1,
                                    kTileM / 8, kTokens / 8);
        proj::tile1_sync();
      }
      mbar_wait<kDiag>(p, dl, 0x712u, smem_u32(&ctl.acc_part), 0u);
      tc_fence_after();
      trace<kDiag>(p, 3, tid);
      proj::store_partials_chunks(p, tmem, it, warp % kGroupWarps, lane, warp / kGroupWarps, kGroups, 0, kTileM / 8);
    } else {
      proj::run_proj<kDiag>(p, dl, ring, tmem, scratch_u32, it, smem_u32(&ctl.act_full[0]), smem_u32(&ctl.act_free[0]),
                            smem_u32(&ctl.sfa_full), smem_u32(&ctl.acc_part), 0u, warp, lane);
      trace<kDiag>(p, 3, tid);
      proj::store_partials(p, tmem, it, warp, lane);
    }
    trace<kDiag>(p, 4, tid);
  }
  // Every tensor-memory access of the CTA is complete before the allocating warp frees it.
  tc_fence_before();
  cta_sync();
  if (warp == kMmaWarp) {
    tc_fence_after();
    tmem_free(tmem, kTmemCols);
  }
}

// ---- FIN: one token per CTA (kFinGrid = kTokens), one head per warp (proj::kFinThreads = 640: 16 Q heads, QI, KI, K,
// V; an overflow token's Q heads also into the arena tile kOvQTile). 32 registers: a FIN CTA's 20 warps (five per SM
// sub-partition, 5120 registers) fit beside a PROJ or a SCORE CTA (18 warps, at most five per sub-partition at <= 64
// registers: 10240), so FIN's inputs load during PROJ and SCORE's prologue runs during FIN. The dependents' trigger is
// issued at entry (SCORE's prologue reads only inputs; its wait orders FIN's rows). ----
template <bool kDiag>
__global__ __maxnreg__(32) void fin_stage(const __grid_constant__ Params p) {
  const int cta = int(blockIdx.x), tid = int(threadIdx.x);
  const bool run = (p.phase_mask & kPhProj) != 0;
  griddep_launch();
  Deadline<kDiag> dl;
  dl.start(p);
  if (cta < kGrid) trace<kDiag>(p, kTraceStage0 + 2, tid);  // (the trace holds kGrid CTAs)
  static_assert(kIdxFinishers == 0, "no request-group finisher CTAs");
  if (run) {
    __shared__ proj::FinShared fs;
    proj::fin_shared_inputs(p, cta, tid, fs);
    proj::finish_tok_head<kDiag>(p, dl, cta, tid, fs);
    if (cta < kGrid) trace<kDiag>(p, 5, tid);
  } else {
    griddep_wait();
  }
}

// ---- SCORE: the CTA's range of history pages on the four worker groups ----
struct ScoreControl {
  uint64_t dq_ready[kGroups * kScoreStages];  // the group's four warps decoded a page into operand stage s
  uint64_t mma_done[kGroups * kScoreStages];  // the group's page product is in accumulator stage s
  uint64_t ki_full[kKiBufs];                  // the KI page buffers (one full barrier per buffer)
  uint64_t work_ready;   // kv and the SCORE range are in shared memory
  uint64_t pages_ready;  // the range's physical KI pages are in shared memory (score_pages)
  uint64_t side_free;    // the QI tiles are staged
  uint32_t tmem_base;
  int kv[kBatch];
  ScoreWork score;
};
template <bool kDiag>
// 64 registers (no spills): a SCORE CTA fits beside a FIN CTA (see fin_stage), so its barriers, TMEM, range, page
// table and first KI pages are set up while FIN runs.
__global__ __maxnreg__(64) void score_stage(const __grid_constant__ Params p) {
  extern __shared__ uint8_t dyn_smem[];
  __shared__ __align__(16) ScoreControl ctl;
  uint8_t *ring_mem = ring_region(dyn_smem);
  uint8_t *scratch = ring_mem + kRingBytes;
  const uint32_t scratch_u32 = smem_u32(scratch);
  const int cta = int(blockIdx.x), tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const bool run_score = (p.phase_mask & kPhScore) != 0;
  int *score_pages = reinterpret_cast<int *>(scratch + kScorePages);
  // The request lengths and this CTA's range (pure functions of the inputs), the barriers.
  if (warp == kMmaWarp) {
    if (lane < kBatch) ctl.kv[lane] = __ldg(p.kv_len + lane);
    __syncwarp();
    if (lane == 0) {
      if (run_score)
        score_work(ctl.kv, cta, &ctl.score);
      else
        ctl.score = ScoreWork{0, 0, 0, {}};
    }
  } else if (warp == kProducerWarp) {
    // dq_ready: one arrival per warp of the group; the rest: one thread or one tensor-core commit.
    constexpr uint32_t kBars = offsetof(ScoreControl, tmem_base) / 8;
    static_assert(offsetof(ScoreControl, dq_ready) == 0, "the barriers lead the control block");
#pragma unroll 1
    for (uint32_t i = uint32_t(lane); i < kBars; i += 32u)
      mbar_init(smem_u32(&ctl) + 8u * i, i < uint32_t(kGroups * kScoreStages) ? uint32_t(kGroupWarps) : 1u);
    mbar_fence_init();
    if (lane == 0) prefetch_tensormap(&p.tm_ki);
  }
  trace<kDiag>(p, kTraceStage0 + 3, tid);
  cta_sync();
  // A CTA without SCORE pages has nothing to do (it still waits, so that the stage completes after FIN).
  if (ctl.score.items == 0) {
    stage_wait();
    return;
  }
  if (warp == kMmaWarp) tmem_alloc(smem_u32(&ctl.tmem_base), kTmemCols);
  tc_fence_before();
  cta_sync();
  tc_fence_after();
  const uint32_t tmem = ctl.tmem_base;
  Deadline<kDiag> dl;
  dl.start(p);
  const score::KiRing ki{smem_u32(ring_mem), scratch_u32 + kKiSide, smem_u32(&ctl.ki_full[0])};
  if (warp == kProducerWarp) {
    if (lane == 0) {
      // The range's first KI fills (pages that may hold this call's rows after the stage wait), then the products of
      // worker groups 2 and 3 (the issue warp serves groups 0 and 1).
      mbar_wait<kDiag>(p, dl, 0x740u, smem_u32(&ctl.pages_ready), 0u);
      score::produce_score<kDiag>(p, dl, ki, ctl.score, ctl.kv, score_pages, smem_u32(&ctl.side_free));
      score::issue_score<kDiag>(p, dl, tmem, scratch_u32, ctl.score, smem_u32(&ctl.dq_ready[0]),
                                smem_u32(&ctl.mma_done[0]), 2);
    }
  } else if (warp == kMmaWarp) {
    if (lane == 0) mbar_arrive(smem_u32(&ctl.work_ready));
    // The range's physical KI pages by asynchronous 4-byte copies, all in flight at once (pages_ready gates the
    // producer's KI copies and the workers' SCORE).
    const ScoreWork &w = ctl.score;
    for (int s = 0; s < w.segs; ++s)
      for (int j = lane; j < w.seg[s].count; j += 32)
        cp_async_4(smem_u32(score_pages + w.seg[s].local + j),
                   p.indexer_table + p.indexer_table_stride * w.seg[s].request + w.seg[s].first + j);
    cp_async_commit();
    cp_async_wait_all();
    __syncwarp();
    if (lane == 0) {
      mbar_arrive(smem_u32(&ctl.pages_ready));
      trace_here<kDiag>(p, 8);  // diagnostics: pages_ready
    }
    if (elect_one())
      score::issue_score<kDiag>(p, dl, tmem, scratch_u32, ctl.score, smem_u32(&ctl.dq_ready[0]),
                                smem_u32(&ctl.mma_done[0]), 0);
    __syncwarp();
  } else {
    mbar_wait<kDiag>(p, dl, 0x741u, smem_u32(&ctl.work_ready), 0u);
    stage_wait();  // the FIN stage's QI rows (and its KI rows)
    const uint32_t tag = call_tag(p, cta);  // the score records' tag (TOPK reads them without a poll)
    score::stage_qi_tiles<kDiag>(p, dl, scratch, ctl.score, tid);
    if (tid == 0) mbar_arrive(smem_u32(&ctl.side_free));  // stage_qi_tiles joined the workers
    trace<kDiag>(p, 2, tid);
    mbar_wait<kDiag>(p, dl, 0x7a5u, smem_u32(&ctl.pages_ready), 0u);  // the range's physical pages (score_pages)
    score::score_group<kDiag>(p, dl, ki, scratch, tmem, ctl.score, ctl.kv, score_pages, smem_u32(&ctl.dq_ready[0]),
                              smem_u32(&ctl.mma_done[0]), tag, warp / kGroupWarps, warp % kGroupWarps, lane);
    trace<kDiag>(p, 9, tid);
  }
  tc_fence_before();
  cta_sync();
  if (warp == kMmaWarp) {
    tc_fence_after();
    tmem_free(tmem, kTmemCols);
  }
}

// ---- ATTN: the row's selected pages on the four worker groups, then the row's 16 splits merged in this CTA
// (merge_row: MXFP8 o_out / o_sf_out); then the CTA's overflow chunks (their slots as chunk records for the owners'
// COMBINE). (ATTN and the primary row's COMBINE stay one stage: the merge reads the splits' tensor-memory accumulators
// of this CTA, as in the persistent kernel.) ----
struct AttnControl {
  uint64_t attn_bars[2 * kAttnSlots];  // ATTN's page ring (full[kAttnSlots], empty[kAttnSlots])
  uint64_t attn_gqk[kGroups];     // the group's QK product of a slot is in tensor memory
  uint64_t attn_gpv[kGroups];     // the group's PV product of a slot is in tensor memory
  uint64_t attn_kready[kGroups];  // the group's four warps decoded a slot's keys (the issue thread runs QK)
  uint64_t attn_pready[kGroups];  // the group's four warps wrote a slot's P image (the issue thread runs PV)
  uint64_t topk_done;             // the row's 16 selected pages are in topk_logical / topk_phys (16 arrivals)
  uint64_t chunk_ready;           // chunk CTAs: every chunk's item list is in shared memory (the producer lane's arrival)
  uint64_t chunk_q[kChunkLists];  // chunk c's row's Q tile is staged (chunks with items; one phase)
  uint32_t pring_reserved;        // ATTN's page ring: items reserved by the producer (PageRing::reserved)
  uint32_t tmem_base;
  int topk_logical[kTopK];  // the row's selected logical pages, ascending (-1 padded: the valid slots are a prefix)
  int topk_phys[kTopK];
  int chunk_logical[kChunkLists][kChunkSlots];  // the chunks' valid slots (a prefix each)
  int chunk_phys[kChunkLists][kChunkSlots];
  int chunk_count[kChunkLists];
  int kv[kBatch];
};
template <bool kDiag>
__global__ __launch_bounds__(kBlock, 1) void attn_stage(const __grid_constant__ Params p) {
  extern __shared__ uint8_t dyn_smem[];
  __shared__ __align__(16) AttnControl ctl;
  uint8_t *ring_mem = ring_region(dyn_smem);
  uint8_t *scratch = ring_mem + kRingBytes;
  const uint32_t scratch_u32 = smem_u32(scratch);
  const int cta = int(blockIdx.x), tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const bool row_attn = (p.phase_mask & kPhAttn) != 0 && (p.phase_mask & kPhTopk) != 0 && is_row_cta(cta);
  const int chunks = row_attn ? cta_chunks(cta) : 0;
  auto attn_slots = [&]() {
    int n = 0;
    if (row_attn)
      for (int s = 0; s < kTopK; ++s) n += ctl.topk_logical[s] >= 0 ? 1 : 0;
    return n;
  };
  // The CTA's overflow chunks as its ATTN pipeline sees them.
  auto row_chunks = [&]() {
    attn::RowChunks rc;
    rc.chunks = chunks;
#pragma unroll
    for (int c = 0; c < kChunkLists; ++c) {
      const int q = cta_chunk(cta, c);
      rc.row[c] = chunk_row(q);
      rc.slot0[c] = chunk_slot0(q);
    }
    rc.logical = ctl.chunk_logical;
    rc.count = ctl.chunk_count;
    rc.ready = smem_u32(&ctl.chunk_ready);
    rc.q = smem_u32(&ctl.chunk_q[0]);
    return rc;
  };
  if (tid == kProducerWarp * 32) {
    page_ring_init(ctl.attn_bars);
    for (int g = 0; g < kGroups; ++g) {
      mbar_init(smem_u32(&ctl.attn_gqk[g]), 1);
      mbar_init(smem_u32(&ctl.attn_gpv[g]), 1);
      mbar_init(smem_u32(&ctl.attn_kready[g]), kGroupWarps);
      mbar_init(smem_u32(&ctl.attn_pready[g]), kGroupWarps);
    }
    mbar_init(smem_u32(&ctl.topk_done), kTopK);
    // chunk_ready: one arrival per chunk slot, by the worker thread that selected it (this CTA selects its chunks' rows
    // again: the merged TOPK hands every selection over in shared memory). A chunk's valid slots are a prefix of its
    // four: their count is a pure function of the row's length.
    mbar_init(smem_u32(&ctl.chunk_ready), uint32_t(chunks > 0 ? kChunkSlots * chunks : 1));
    for (int c = 0; c < kChunkLists; ++c) {
      mbar_init(smem_u32(&ctl.chunk_q[c]), 1);
      if (c < chunks) {
        const int q = cta_chunk(cta, c), crow = chunk_row(q), n = attn::row_slots(__ldg(p.kv_len + crow / kRows), crow % kRows);
        ctl.chunk_count[c] = n - chunk_slot0(q) < 0 ? 0 : (n - chunk_slot0(q) > kChunkSlots ? kChunkSlots : n - chunk_slot0(q));
      }
    }
    ctl.pring_reserved = 0u;
    mbar_fence_init();
    prefetch_tensormap(&p.tm_k);
  }
  if (warp == kMmaWarp) {
    tmem_alloc(smem_u32(&ctl.tmem_base), kTmemCols);
    if (lane < kBatch) ctl.kv[lane] = __ldg(p.kv_len + lane);
  }
  trace<kDiag>(p, kTraceStage0 + 5, tid);
  tc_fence_before();
  cta_sync();
  tc_fence_after();
  const uint32_t tmem = ctl.tmem_base;
  Deadline<kDiag> dl;
  dl.start(p);
  const PageRing pring = make_page_ring(ring_mem, ctl.attn_bars, &ctl.pring_reserved);

  if (warp == kProducerWarp) {
    if (lane == 0) {
      // The row's selected K / V pages through the ring, once the selection is known. A row that sees at most kTopK
      // pages selects all of them: they stream at once (the ring's region holds nothing else in this stage), straight
      // from the page table; the pages that may hold this call's rows wait for the stage (produce_row_pages).
      int slots = 0;
      const int row_b = cta / kRows, row_visible = row_attn ? visible_pages(ctl.kv[row_b], cta % kRows) : 0;
      if (row_attn && row_visible <= kTopK) {
        slots = row_visible;
        attn::produce_row_pages<kDiag>(p, dl, pring, ctl.kv[row_b], nullptr, nullptr, slots, 0u, row_b);
      } else if (row_attn) {
        mbar_wait<kDiag>(p, dl, 0x742u, smem_u32(&ctl.topk_done), 0u);
        slots = attn_slots();
        attn::produce_row_pages<kDiag>(p, dl, pring, ctl.kv[row_b], ctl.topk_logical, ctl.topk_phys, slots, 0u);
      }
      // The chunks' item lists (from their owners' TopK records of the TOPK stage), then their rows' Q tiles (bulk copies
      // of the FIN stage's images) and their pages: they land behind the primary row's, and the worker groups take them
      // right after their primary slots.
      if (chunks > 0) {
        griddep_wait();
#pragma unroll 1
        for (int j = 0; j < chunks; ++j)
          if (ctl.chunk_count[j] > 0)
            attn::load_chunk_q<kDiag>(p, dl, scratch_u32, j, chunk_row(cta_chunk(cta, j)), smem_u32(&ctl.chunk_q[j]));
        mbar_wait<kDiag>(p, dl, 0x74cu, smem_u32(&ctl.chunk_ready), 0u);  // the workers' selection of the chunk rows
      }
#pragma unroll 1
      for (int j = 0; j < chunks; ++j) {
        const int row = chunk_row(cta_chunk(cta, j)), count = ctl.chunk_count[j];
        attn::produce_row_pages<kDiag>(p, dl, pring, ctl.kv[row / kRows], ctl.chunk_logical[j], ctl.chunk_phys[j],
                                       count, uint32_t(slots));
        slots += count;
      }
      // The OPROJ stage's Wo tiles into L2 behind this CTA's last K / V pages (weights; hints, no completion; the include_b17_18
      // tree does the same): the OPROJ CTAs, which start on the SMs this stage leaves and load their Wo blocks before their
      // stage wait, then copy them from L2 instead of HBM. Box w (kBlocksPerSlot K128 blocks of one OPROJ item, as
      // produce_oproj loads them) on CTA w % kAttnGrid; the OPROJ items lie on the last kOprojItems CTAs.
      if ((p.phase_mask & kPhOproj) != 0) {
        constexpr int kBoxesPerItem = kOprojBlocks / kBlocksPerSlot;
        static_assert(has_oproj_item(kGrid - kOprojItems) && has_oproj_item(kGrid - 1), "the OPROJ CTAs are a suffix");
#pragma unroll 1
        for (int w = cta; w < kOprojItems * kBoxesPerItem; w += kAttnGrid) {
          const ProjItem it = oproj_item(kGrid - kOprojItems + w / kBoxesPerItem);
          tma_prefetch_3d(&p.tm_wo, 0, it.head * kTileM, it.block0 + (w % kBoxesPerItem) * kBlocksPerSlot);
        }
      }
    } else if (lane == 1 && row_attn && chunks > 0) {
      // The helper chunks' selected pages into L2 as soon as the workers selected the chunk rows (lane 0 streams the
      // primary row's pages meanwhile; the chunks' pages enter the ring only as the primary row's last pages leave).
      mbar_wait_lane<kDiag>(p, dl, 0x74cu, smem_u32(&ctl.chunk_ready), 0u);
#pragma unroll 1
      for (int j = 0; j < chunks; ++j)
        for (int s = 0; s < ctl.chunk_count[j]; ++s) score::prefetch_kv_page(p, ctl.chunk_phys[j][s]);
    }
  } else if (warp == kMmaWarp) {
    // Row CTAs: a row that sees at most kTopK pages has its pages beyond the first ring round prefetched into L2 (its
    // selection, all of them, is known before TOPK; hints, before the stage wait), then the row's QK / PV products once
    // the selection is in shared memory, then the chunks' slots (each once its item list and Q tile are staged).
    if (elect_one() && row_attn) {
      constexpr int kWarmPages = kTopK;
      const int row = cta, b = row / kRows, visible = visible_pages(ctl.kv[b], row % kRows);
      if (visible <= kTopK) {
        for (int s = kAttnSlots; s < visible; ++s)
          score::prefetch_kv_page(p, __ldg(p.kv_indices + p.kv_table_stride * b + s));
      } else {
        if (visible <= kWarmPages)
          for (int s = row % kRows; s < visible; s += kRows)
            score::prefetch_kv_page(p, __ldg(p.kv_indices + p.kv_table_stride * b + s));
      }
      mbar_wait<kDiag>(p, dl, 0x747u, smem_u32(&ctl.topk_done), 0u);
      const int own = attn_slots();
      const attn::RowChunks rc = row_chunks();
      attn::issue_row_slots<kDiag>(p, dl, tmem, scratch_u32, own, rc, smem_u32(&ctl.attn_kready[0]),
                                   smem_u32(&ctl.attn_pready[0]), smem_u32(&ctl.attn_gqk[0]),
                                   smem_u32(&ctl.attn_gpv[0]), ctl.topk_phys + kAttnSlots,
                                   visible > kWarmPages ? kTopK - kAttnSlots : 0);
    }
    __syncwarp();
  } else {
    if (row_attn) {  // the long rows' page tables into L2 (inputs; see prefetch_row_table)
      if (tid < 32) score::prefetch_row_table(p, cta, ctl.kv[cta / kRows], tid, 32);
      else if (chunks > 0 && tid < 64) {
        const int crow = chunk_row(cta_chunk(cta, 0));
        score::prefetch_row_table(p, crow, ctl.kv[crow / kRows], tid - 32, 32);
      }
    }
    griddep_wait();  // the SCORE stage's score records; the FIN stage's Q rows (an earlier stage)
    if (row_attn) {
      attn::load_row_q_issue(p, scratch, cta, tid);  // the row's Q tile in flight during the selection
      // TOPK, merged into this stage: the 512 workers select the primary row (handed to the producer / issue warps in
      // shared memory: topk_logical / topk_phys, topk_done) and, on a chunk CTA, each chunk's overflow row again (its
      // chunk's slots into chunk_logical / chunk_phys, chunk_ready; the row's kv_block_indexes and records from the CTA
      // of its first chunk). An overflow row's selection is the same exact selection on every CTA that makes it. The
      // selection scratch is the V images' region (written by ATTN only after load_row_q's worker barrier). A primary
      // row and one chunk row that rank at most kPairMaxPages pages each select at once on the two worker halves
      // (named barriers 12 / 13), longer rows one after the other on all 512 workers.
      uint8_t *sel = scratch + attn::kGVImage;
      const uint32_t tag = call_tag(p, cta);
      const int row0 = cta, kv0 = ctl.kv[row0 / kRows];
      score::SelSink own;
      own.logical = ctl.topk_logical;
      own.physical = ctl.topk_phys;
      own.n = kTopK;
      own.done = smem_u32(&ctl.topk_done);
      auto chunk_sink = [&](int j) {
        score::SelSink sk;
        sk.logical = ctl.chunk_logical[j];
        sk.physical = ctl.chunk_phys[j];
        sk.first = chunk_slot0(cta_chunk(cta, j));
        sk.n = kChunkSlots;
        sk.done = smem_u32(&ctl.chunk_ready);
        sk.publish = sk.first == 0;
        return sk;
      };
      static_assert(40960u <= 4u * 16384u && score::kTopkTable + score::kDirectTablePages * 4u <= 4u * 16384u &&
                        attn::chunk_q_tile(1) + 2048u <= attn::kGVImage,
                    "the selection scratch (halves: below 40960) fits the V images' region, past the chunk Q tiles");
      bool pair = false;
      if (chunks == 1) {
        const int crow = chunk_row(cta_chunk(cta, 0));
        pair = visible_pages(kv0, row0 % kRows) - 1 <= kPairMaxPages &&
               visible_pages(ctl.kv[crow / kRows], crow % kRows) - 1 <= kPairMaxPages;
      }
      if (pair) {
        const int crow = chunk_row(cta_chunk(cta, 0));
        if (tid < topk::half::kThreads)
          score::topk_row_half<kDiag, 12>(p, sel, row0, kv0, tag, tid, true, 0, own);
        else
          score::topk_row_half<kDiag, 13>(p, sel, crow, ctl.kv[crow / kRows], tag, tid - topk::half::kThreads, false,
                                          1, chunk_sink(0));
      } else {
        score::topk_row<kDiag>(p, sel, row0, kv0, tag, tid, true, own);
#pragma unroll 1
        for (int j = 0; j < chunks; ++j) {
          worker_sync();  // the previous selection's scratch has been read
          const int crow = chunk_row(cta_chunk(cta, j));
          score::topk_row<kDiag>(p, sel, crow, ctl.kv[crow / kRows], tag, tid, false, chunk_sink(j));
        }
      }
      trace<kDiag>(p, 10, tid);
      // The row's Q tile (its worker barrier also publishes the selection to every worker and orders every selection
      // scratch read before the V images' writes).
      attn::load_row_q_join();
      const int row = cta, b = row / kRows, slots = attn_slots();
      const int g = warp / kGroupWarps;
      // The primary row's slots.
      const attn::RowChunks rc = row_chunks();
      // The primary row's slots, then (chunk CTAs) the chunks' slots in the same pipeline (each chunk slot published as
      // split records by its group for the owners' COMBINE stage), then the primary row's merge.
      if (chunks > 0)
        attn::run_row_slots<kDiag, false, true>(p, dl, pring, scratch, tmem, ctl.topk_logical, slots, ctl.kv[b],
                                                row % kRows, ctl.kv, rc, smem_u32(&ctl.attn_gqk[g]),
                                                smem_u32(&ctl.attn_gpv[g]), smem_u32(&ctl.attn_kready[g]),
                                                smem_u32(&ctl.attn_pready[g]), g, warp % kGroupWarps, lane);
      else
        attn::run_row_slots<kDiag, false>(p, dl, pring, scratch, tmem, ctl.topk_logical, slots, ctl.kv[b], row % kRows,
                                          ctl.kv, rc, smem_u32(&ctl.attn_gqk[g]), smem_u32(&ctl.attn_gpv[g]),
                                          smem_u32(&ctl.attn_kready[g]), smem_u32(&ctl.attn_pready[g]), g,
                                          warp % kGroupWarps, lane);
      // Trigger the dependents late (an early trigger in a heavy stage delays its release): once worker group 0
      // has run its slots of the primary row (and, in the include_b19_20 / include_b21_23 trees, of the CTA's chunks).
      if (tid == 0) griddep_launch();
      tc_fence_before();
      worker_sync();  // every PV product is complete (each group waited its own) and the (m, l) are written
      tc_fence_after();
      trace<kDiag>(p, 11, tid);
      attn::merge_row<kDiag>(p, scratch, tmem, row, slots, tid, warp, lane);
      tc_fence_before();  // the merge's tensor-memory reads precede the free
      // o_out / o_sf_out are read by the OPROJ stage's TMA after its stage wait; the chunk records by COMBINE's.
      worker_sync();
      trace<kDiag>(p, 12, tid);
    }
  }
  // Every tensor-memory access of the CTA is complete before the allocating warp frees it.
  tc_fence_before();
  cta_sync();
  trace<kDiag>(p, 6, tid);  // diagnostics: the CTA's ATTN work is complete (it exits)
  if (warp == kMmaWarp) {
    tc_fence_after();
    tmem_free(tmem, kTmemCols);
  }
}

// ---- COMBINE: an owner's overflow row merged from its chunks' records (the persistent kernel: after the owner's own
// ATTN work, once the row's HelpDone counter was complete) ----
template <bool kDiag>
__global__ __launch_bounds__(kWorkerThreads, 1) void combine_stage(const __grid_constant__ Params p) {
  extern __shared__ uint8_t dyn_smem[];
  uint8_t *scratch = scratch_region(dyn_smem);
  const int cta = int(blockIdx.x), tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const bool run = (p.phase_mask & kPhAttn) != 0 && (p.phase_mask & kPhTopk) != 0 && is_overflow_owner(cta);
  Deadline<kDiag> dl;
  dl.start(p);
  trace<kDiag>(p, kTraceStage0 + 6, tid);
  // The OPROJ stage may launch at once (COMBINE is light): its CTAs take the SMs the ATTN stage's early rows leave and
  // load their Wo blocks behind ATTN's tail (weights only before their wait, which follows this stage's completion).
  griddep_launch();
  griddep_wait();   // every chunk record of the ATTN stage
  trace<kDiag>(p, 19, tid);  // diagnostics: the COMBINE stage wait passed
  if (run) {
    const int orow = overflow_row(cta), kv = __ldg(p.kv_len + orow / kRows);
    attn::merge_overflow_row<kDiag>(p, dl, scratch, orow, attn::row_slots(kv, orow % kRows), tid, warp, lane);
    trace<kDiag>(p, 30, tid);  // diagnostics: the overflow row merged
  }
}

// ---- OPROJ: the Wo blocks into tensor memory, the MMAs (issue warp), then the accumulator exchanged with the partner
// split (tagged records: a cross-CTA dependency inside this stage), reduced and published into the TP4 mailbox by the
// 16 worker warps (CTA = kOprojCta0 + blockIdx) ----
// The OPROJ stage runs in clusters of two CTAs (blocks 2 k, 2 k + 1): the two K splits of one Wo tile, which exchange
// their partner halves through distributed shared memory (oproj::reduce_publish_dsm).
__host__ __device__ constexpr bool oproj_pairs_ok() {
  for (int b = 0; b + 1 < kOprojGrid; b += 2) {
    const int c0 = kOprojCta0 + b, c1 = kOprojCta0 + b + 1;
    if (oproj_item(c0).head != oproj_item(c1).head || oproj_item(c0).split == oproj_item(c1).split) return false;
  }
  return kOprojGrid % 2 == 0;
}
static_assert(oproj_pairs_ok(), "each 2-CTA cluster of the OPROJ stage holds the two K splits of one tile");
struct OprojControl {
  uint64_t bars[2 * kRingSlots];
  uint64_t o_sfa_full;      // the Wo item's scale atoms landed
  uint64_t o_acc_part[2];   // the round's partner / own half multiplied (one phase per round)
  uint64_t o_act_full[2];   // the round's partner half (+ its O scale atoms) / own half landed
  uint64_t o_wo_moved;      // the Wo blocks are in tensor memory (the ring may take the O image)
  uint64_t o_img_free;      // round 0's products read both halves of its O image
  uint64_t o_acc_free;      // the workers read round 0's accumulator
  uint64_t o_pub_free;      // round 0 published from the staging scratch
  uint32_t tmem_base;
  uint32_t o_pad;
  uint64_t o_inbox_full[2];  // round t's inbox holds the partner's chunks (kWorkerWarps remote arrivals)
  uint64_t o_peer_free;      // the partner's Wo blocks left its ring (its remote arrival)
};
template <bool kDiag>
// 56 registers: an OPROJ CTA (18 warps, at most five per SM sub-partition) leaves room for a FINAL CTA (12 warps at
// <= 72 registers), so every FINAL CTA is resident while OPROJ runs (its inputs load before its wait).
__global__ __maxnreg__(56) void oproj_stage(const __grid_constant__ Params p) {
  extern __shared__ uint8_t dyn_smem[];
  __shared__ __align__(16) OprojControl ctl;
  uint8_t *ring_mem = ring_region(dyn_smem);
  uint8_t *scratch = ring_mem + kRingBytes;
  const uint32_t scratch_u32 = smem_u32(scratch);
  const int cta = kOprojCta0 + int(blockIdx.x), tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const bool oproj = (p.phase_mask & kPhOproj) != 0 && has_oproj_item(cta);
  const ProjItem oit = oproj_item(cta);
  if (warp == kProducerWarp) {
    // Every barrier of the stage has count 1 (one producer arrival + bytes, one tensor-core commit or one thread).
    constexpr uint32_t kBars = offsetof(OprojControl, tmem_base) / 8;
    static_assert(offsetof(OprojControl, bars) == 0 && kBars <= 32, "one barrier per producer lane");
    if (uint32_t(lane) < kBars) mbar_init(smem_u32(&ctl) + 8u * uint32_t(lane), 1u);
    if (lane == 0) {
      mbar_init(smem_u32(&ctl.o_inbox_full[0]), uint32_t(kWorkerWarps));
      mbar_init(smem_u32(&ctl.o_inbox_full[1]), uint32_t(kWorkerWarps));
      mbar_init(smem_u32(&ctl.o_peer_free), 1u);
    }
    mbar_fence_init();
    if (lane == 0) {
      prefetch_tensormap(&p.tm_wo);
      prefetch_tensormap(&p.tm_o);
    }
  }
  if (warp == kMmaWarp) tmem_alloc(smem_u32(&ctl.tmem_base), kTmemCols);
  trace<kDiag>(p, kTraceStage0 + 7, tid);
  trace<kDiag>(p, 16, tid);  // diagnostics: the OPROJ CTA started (reported id)
  tc_fence_before();
  cta_sync();
  tc_fence_after();
  oproj::cluster_sync_all();  // both CTAs of the split pair initialized their barriers
  const uint32_t tmem = ctl.tmem_base;
  Deadline<kDiag> dl;
  dl.start(p);
  const Ring ring = make_ring(ring_mem, ctl.bars);
  if (warp == kProducerWarp) {
    if (lane == 0) {
      if (oproj)
        oproj::produce_oproj<kDiag>(p, dl, ring, scratch_u32, oit, 0u, smem_u32(&ctl.o_sfa_full),
                                    smem_u32(&ctl.o_act_full[0]), smem_u32(&ctl.o_wo_moved), smem_u32(&ctl.o_img_free),
                                    smem_u32(&ctl.o_pub_free));
      else
        stage_wait();
    }
  } else if (warp == kMmaWarp) {
    // The products once the workers moved the Wo blocks into tensor memory: per round the partner's token half, then the
    // own half (the workers hand the partner's half over meanwhile).
    if (elect_one() && oproj) {
      mbar_wait_lane<kDiag>(p, dl, 0x748u, smem_u32(&ctl.o_wo_moved), 0u);
      tc_fence_after();
      oproj::issue_oproj<kDiag>(p, dl, tmem, scratch_u32, ring.base, smem_u32(&ctl.o_act_full[0]),
                                smem_u32(&ctl.o_sfa_full), smem_u32(&ctl.o_acc_part[0]), smem_u32(&ctl.o_img_free),
                                smem_u32(&ctl.o_acc_free), oit.split);
    }
    __syncwarp();
  } else if (oproj) {
    // The Wo blocks into tensor memory (before the stage wait: weights).
    oproj::wo_to_tmem<kDiag>(p, dl, ring, tmem, 0u, warp, lane);
    tc_fence_before();
    worker_sync();  // the Wo blocks are in tensor memory: the producer loads the O image into the ring's region
    if (tid == 0) {
      mbar_arrive(smem_u32(&ctl.o_wo_moved));
      oproj::arrive_peer(oproj::peer_smem(smem_u32(&ctl.o_peer_free)));  // the partner may write the inboxes
    }
    trace<kDiag>(p, 15, tid);  // diagnostics: the Wo blocks are in tensor memory
    stage_wait();  // the call's mailbox stage and record tag (NORM), every row's merge (the producer's images)
    oproj::reduce_publish_dsm<kDiag>(p, dl, scratch, tmem, oit, call_mt_stage(p, cta), ring.base,
                                     smem_u32(&ctl.o_acc_part[0]), smem_u32(&ctl.o_acc_free), smem_u32(&ctl.o_pub_free),
                                     smem_u32(&ctl.o_inbox_full[0]), smem_u32(&ctl.o_peer_free), tid, warp, lane);
    trace<kDiag>(p, 13, tid);
  } else {
    stage_wait();
  }
  tc_fence_before();
  cta_sync();
  oproj::cluster_sync_all();  // neither CTA of the pair exits while the other may still touch its shared memory
  if (warp == kMmaWarp) {
    tc_fence_after();
    tmem_free(tmem, kTmemCols);
  }
}

// ---- FINAL: the CTA's tokens (cta - kFinalCtaBase, + kFinalCtas): the TP4 mailbox consumed (rank-ordered sum), the
// residual and the post-attention RMSNorm ----
template <bool kDiag>
// 72 registers (two CTAs per SM; one beside an OPROJ CTA at <= 56)
__global__ __maxnreg__(72) void final_stage(const __grid_constant__ Params p) {
  extern __shared__ uint8_t dyn_smem[];
  uint8_t *scratch = scratch_region(dyn_smem);
  const int token = int(blockIdx.x), tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  // The call's mailbox stage from a persistent CTA's generation word (every word advanced once by this call's NORM).
  const int word = token < kGrid ? token : token - kGrid;
  Deadline<kDiag> dl;
  dl.start(p);
  if (token < kGrid) trace<kDiag>(p, kTraceStage0 + 8, tid);
  // The token's inputs that no stage of the call writes before the stage wait: its residual vectors and the post-norm
  // gammas (final_inputs).
  const bool fin = (p.phase_mask & kPhFinal) != 0;
  uint4 res0[oproj::kFinalPer];
  if (fin) oproj::final_inputs(p, scratch, token, tid, true, res0);
  stage_wait();  // the OPROJ stage's publish (this rank's mailbox copies) and every earlier stage
  if (fin) {
    const int stage = int(ld_relaxed_u32(oproj::mt_epoch_word(p, word)) % uint32_t(mailbox::kGenerations));
    oproj::final_token<kDiag>(p, dl, scratch, token, stage, tid, warp, lane, res0, token < kGrid);
    if (token < kGrid) trace<kDiag>(p, 14, tid);
  }
}

// ---- the call's stage kernels in launch order ----
struct StageLaunch {
  const void *fn;
  int grid, block;
  uint32_t smem;
  bool coresident;  // the stage holds a cross-CTA wait inside it: its whole grid must fit the device at once
  int cluster;      // CTAs per cluster (the OPROJ stage's split pairs: 2)
};
template <bool kDiag>
inline const StageLaunch *stage_table() {
  static const StageLaunch table[kNumStages] = {
      {reinterpret_cast<const void *>(norm_stage<kDiag>), kNormGrid, kWorkerThreads, kNormSmem, false, 1},
      {reinterpret_cast<const void *>(proj_stage<kDiag>), kProjGrid, kBlock, kProjSmem, false, 1},
      {reinterpret_cast<const void *>(fin_stage<kDiag>), kFinGrid, proj::kFinThreads, 0u, false, 1},
      {reinterpret_cast<const void *>(score_stage<kDiag>), kScoreGrid, kBlock, kScoreSmem, false, 1},
      {reinterpret_cast<const void *>(attn_stage<kDiag>), kAttnGrid, kBlock, kAttnSmem, false, 1},
      {reinterpret_cast<const void *>(combine_stage<kDiag>), kCombineGrid, kWorkerThreads, kCombineSmem, false, 1},
      {reinterpret_cast<const void *>(oproj_stage<kDiag>), kOprojGrid, kBlock, kOprojSmem, true, 2},
      {reinterpret_cast<const void *>(final_stage<kDiag>), kFinalGrid, oproj::kFinalThreads, kFinalSmem, false, 1},
  };
  return table;
}

}  // namespace attention_b17_24::ATTENTION_NS
