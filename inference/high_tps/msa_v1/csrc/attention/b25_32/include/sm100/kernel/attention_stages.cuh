/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// The non-mega form of the tensor-core mega kernel (25 to 32 requests per call): one call is a fixed chain of eight
// stage kernels, NORM -> PROJ -> FIN -> SCORE -> TOPK -> ATTN (+ COMBINE) -> OPROJ (+ mailbox publish) -> FINAL, each
// running the persistent kernel's OP device code on the CTAs that have the OP's role in its role table (blockIdx = the
// persistent CTA id, OPROJ: a compact map). Every cross-CTA dependency of the persistent kernel between two OPs (an
// arrival counter or a tagged / polled record) is a stage boundary: the later stage is launched with programmatic
// stream serialization and waits (griddepcontrol.wait, stage_wait) at the program point of the persistent kernel's
// acquire / poll; the work before that point (barrier init, TMEM allocation, tensor-map prefetch, weight copies,
// inputs, page-table staging, cache pages that cannot hold this call's rows) runs before the wait. Shared-memory
// handoffs between OPs of one persistent CTA that cross a stage boundary go through the arena (the Q tile: kQ8; the
// QI tile: kQi8; the TopK selection: kTopkRec) or are recomputed by the same pure functions (request lengths,
// score_work). The only poll left across kernels is FINAL's poll of the TP4 mailbox (the other ranks' vectors).
#pragma once

#include "../collective/tc_proj.cuh"
#include "../collective/tc_oproj.cuh"

namespace attention_b25_32::ATTENTION_NS {

// ---- stage geometry -----------------------------------------------------------------
// The ring-region kernels keep the persistent kernel's layout (ring 1024-aligned, then the scratch at the same
// offsets); the others use their scratch from the 128-aligned start of the dynamic shared memory.
__device__ __forceinline__ uint8_t *ring_region(uint8_t *dyn) {
  return dyn + ((1024u - (smem_u32(dyn) & 1023u)) & 1023u);
}
__device__ __forceinline__ uint8_t *scratch_region(uint8_t *dyn) {
  return dyn + ((128u - (smem_u32(dyn) & 127u)) & 127u);
}
constexpr int kNumStages = 7;
// NORM: CTA kNormCtaBase + b (one or two tokens each). It also advances the call's epoch and multi-token mailbox
// generation word of every persistent CTA (the persistent kernel: each CTA at its entry), so it must cover the grid.
constexpr int kNormGrid = kNormCtas;
static_assert(kNormCtaBase == 0 && kNormCtas == kGrid, "the NORM stage covers every persistent CTA (epoch words)");
constexpr uint32_t kNormSmem = proj::kNormGamma + kHidden * 2u + 128u;  // one gamma copy (a PROJ CTA fits beside it)
// PROJ: CTA b = item b.
constexpr int kProjGrid = kProjItems;
constexpr uint32_t kProjSmem = kRingBytes + kProjScratchBytes + 1024u;
// FIN: the row CTAs (each finishes its row's Q heads; the head finishers are row CTAs).
constexpr int kFinGrid = kPrimaryRows;
static_assert(kIdxFinishBase + kIdxFinishers <= kFinGrid, "the head finishers are FIN CTAs");
// SCORE: every persistent CTA (score_work decides each CTA's range at run time).
constexpr int kScoreGrid = kGrid;
constexpr uint32_t kScoreSmem = kRingBytes + kScoreScratchEnd + 1024u;
// TOPK + ATTN: the row CTAs (an owner also selects and computes its overflow row; a helper selects the overflow row it
// helps with itself: every CTA's ATTN consumes only selections made on that CTA).
constexpr int kAttnGrid = kPrimaryRows;
constexpr uint32_t kAttnSmem = kRingBytes + attn::kGScratchEnd + 1024u;
// OPROJ: CTA b = Wo tile b, its four token groups, see config.cuh oproj_job.
constexpr int kOprojGrid = kOprojCtas;
constexpr uint32_t kOprojSmem = kRingBytes + oproj::kOStage + oproj::kOStageBytes + 1024u;
static_assert(kOprojSmem + 1024u <= 232448u, "the OPROJ stage (with its publish staging) fits an SM's shared memory");
// FINAL: CTA kFinalCtaBase + b; the finishers' late KI phase runs there too.
constexpr int kFinalGrid = kFinalCtas;
static_assert(kFinalCtaBase <= kIdxFinishBase, "the head finishers are FINAL CTAs");
constexpr uint32_t kFinalSmem = oproj::kFinalGamma + 2u * (2u * kHidden * 2u) + 128u;
static_assert(kProjSmem <= kDynamicSmemAlloc && kScoreSmem <= kDynamicSmemAlloc && kAttnSmem <= kDynamicSmemAlloc,
              "every stage fits the persistent kernel's shared memory");
// Diagnostics: stage s stamps its entry at trace id 21 + s (PROJ 22 .. FINAL 27; NORM: id 0, the call entry); the OP stamps keep the
// persistent kernel's ids (OPROJ: per blockIdx of its compact grid).
constexpr int kTraceStage0 = 21;

// ---- NORM ---------------------------------------------------------------------------
template <bool kDiag>
__global__ __launch_bounds__(kWorkerThreads, 1) void norm_stage(const __grid_constant__ Params p) {
  extern __shared__ uint8_t dyn_smem[];
  __shared__ volatile uint32_t norm_loads_done;
  uint8_t *scratch = scratch_region(dyn_smem);
  const int cta = kNormCtaBase + int(blockIdx.x), tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const bool norm = (p.phase_mask & kPhProj) != 0;
  const bool pair = norm && norm_tokens(cta) == 2;
  // The token's loads first (a CTA with two tokens loads each on its own half of the workers).
  proj::NormLoads in;
  if (norm) {
    if (pair) {
      proj::norm_load_half(p, cta - kNormCtaBase + (tid >= kConsumerThreads ? kNormCtas : 0), tid % kConsumerThreads,
                           in);
      proj::norm_gamma_copy(p, scratch, tid);
    } else {
      proj::norm_load(p, cta - kNormCtaBase, tid, in);
    }
  }
  if (tid == 0) {
    // The call's epoch of this persistent CTA and its multi-token mailbox generation word: each advances once per call
    // (the OPROJ and FINAL stages read the generation word of their CTA: the stage of this call's mailbox). Both words
    // are read before either is written: one memory round trip ahead of the CTA barrier instead of two.
    uint64_t *epoch_word = reinterpret_cast<uint64_t *>(p.arena + arena::kEpochs) + cta;
    const bool mt_on = (p.phase_mask & (kPhOproj | kPhFinal)) != 0;
    uint32_t *mt = oproj::mt_epoch_word(p, cta);
    const uint64_t epoch = *epoch_word;
    const uint32_t gen = mt_on ? *mt : 0u;
    *epoch_word = epoch + 1ull;
    if (mt_on) *mt = gen + 1u;
    norm_loads_done = 0u;
  }
  trace<kDiag>(p, 0, tid);
  // The first stage (launched as the persistent kernel: no programmatic serialization): PROJ may launch at once.
  griddep_launch();
  __syncthreads();
  if (norm) {
    const int token = cta - kNormCtaBase;
    if (pair)
      proj::norm_token_pair(p, scratch, token, tid, lane, in, &norm_loads_done);
    else
      proj::norm_token(p, scratch, token, tid, warp, lane, in, &norm_loads_done, true);
  }
}

// ---- PROJ ---------------------------------------------------------------------------
struct ProjControl {
  uint64_t bars[2 * kRingSlots];
  uint64_t sfa_full;        // the item's weight scale atoms landed (one transaction count)
  uint64_t w_full[kWBufs];  // weight buffer b: its block landed
  uint64_t w_free[kWBufs];  // weight buffer b: the products of its block are complete
  uint64_t acc_part;        // the item's accumulator is complete (tensor-core commit)
  uint32_t tmem_base;
};
// The producer lane: before the stage wait (weights only) the item's weight scale atoms, its first kWBufs weight blocks
// into the scratch buffers and the remaining blocks into L2; then (the NORM stage's activation image and atoms: the
// persistent kernel's XqReady acquire) the activation block by block (one TMA box of every token each, one ring item
// per block, block 0 with the item's activation scale atoms), each behind its weight block (buffer b % kWBufs, refilled
// as the buffers free up: w_free).
template <bool kDiag>
__device__ __forceinline__ void produce_proj(const Params &p, const Deadline<kDiag> &dl, const Ring &ring,
                                             ProjControl &ctl, uint32_t scratch_u32, const ProjItem &it) {
  const uint64_t policy = l2_evict_first();
  const uint32_t sf_bytes = uint32_t(it.blocks) * kSfAtomBytes;
  mbar_arrive_expect_tx(smem_u32(&ctl.sfa_full), sf_bytes);
  bulk_g2s(scratch_u32 + kWeightScale, p.proj_sf + (size_t(it.head) * kHiddenBlocks + it.block0) * kSfAtomBytes,
           sf_bytes, smem_u32(&ctl.sfa_full), policy);
  for (int b = kWBufs; b < it.blocks; ++b) tma_prefetch_3d(&p.tm_proj, 0, it.head * kTileM, it.block0 + b);
  for (int b = 0; b < it.blocks && b < kWBufs; ++b) {
    const uint32_t bar = smem_u32(&ctl.w_full[b]);
    mbar_arrive_expect_tx(bar, kBlockBytes);
    tma_load_3d(scratch_u32 + kWImage + uint32_t(b) * kBlockBytes, &p.tm_proj, 0, it.head * kTileM, it.block0 + b, bar,
                policy);
  }
  stage_wait();
  fence_proxy_async_global();
  const uint64_t keep = l2_evict_last();  // every head tile reads the same activation blocks
#pragma unroll 1
  for (int b = 0; b < it.blocks; ++b) {
    if (b >= kWBufs) {
      // Weight block b into buffer b % kWBufs once block b - kWBufs's products are complete.
      const uint32_t wb = uint32_t(b % kWBufs), bar = smem_u32(&ctl.w_full[wb]);
      mbar_wait<kDiag>(p, dl, 0x31au, smem_u32(&ctl.w_free[wb]), uint32_t(b / kWBufs - 1) & 1u);
      mbar_arrive_expect_tx(bar, kBlockBytes);
      tma_load_3d(scratch_u32 + kWImage + wb * kBlockBytes, &p.tm_proj, 0, it.head * kTileM, it.block0 + b, bar, policy);
    }
    // Activation block b: the CTA's ring item b.
    const uint32_t item = uint32_t(b);
    const uint32_t slot = ring_reserve<kDiag>(p, dl, ring, item);
    ring_expect(ring, item, kActBlockBytes + (b == 0 ? uint32_t(it.blocks) * kActBlockAtomBytes : 0u));
    tma_load_3d(slot, &p.tm_xq, 0, 0, it.block0 + b, ring.full_bar(item), keep);
    if (b == 0)
      bulk_g2s(scratch_u32 + kActScale, p.arena + arena::kXqAtoms + size_t(it.block0) * kActBlockAtomBytes,
               uint32_t(it.blocks) * kActBlockAtomBytes, ring.full_bar(item), keep);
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
    // Every barrier of the stage has count 1 (the ring's full / empty, the weight buffers', the scales', the accumulator).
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
  } else if (warp < kWorkerWarps) {
    // ---- PROJ: the accumulator as partial records (read by the FIN stage kernel after its stage wait) ----
    if (proj) {
      proj::run_proj<kDiag>(p, dl, ring, tmem, scratch_u32, it, smem_u32(&ctl.w_full[0]), smem_u32(&ctl.w_free[0]),
                            smem_u32(&ctl.sfa_full), smem_u32(&ctl.acc_part), 0u, warp, lane);
      trace<kDiag>(p, 1, tid);  // diagnostics: PROJ accumulator complete
      proj::store_partials(p, tmem, it, warp, lane);
      trace<kDiag>(p, 3, tid);  // diagnostics: partials stored
    }
  }
  // Every tensor-memory access of the CTA is complete before the allocating warp frees it.
  tc_fence_before();
  cta_sync();
  if (warp == kMmaWarp) {
    tc_fence_after();
    tmem_free(tmem, kTmemCols);
  }
}

// ---- FIN: every CTA's row Q heads (an owner: both rows) and the indexer / cache heads (QI, KI, K, V of every token),
// spread over the warps (proj::fin_warp: one L2 round trip per warp) ----
// One more warp warms SCORE CTA cta's range into L2 before the stage wait (score::warm_score_range: inputs only).
constexpr int kFinBlock = kWorkerThreads + 32;
template <bool kDiag>
__global__ __launch_bounds__(kFinBlock, 1) void fin_stage(const __grid_constant__ Params p) {
  const int cta = int(blockIdx.x), tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  trace<kDiag>(p, kTraceStage0 + 2, tid);
  if (warp == kWorkerWarps) {
    if ((p.phase_mask & kPhScore) != 0) score::warm_score_range(p, cta, lane);
    stage_wait();  // every warp of every stage waits before it exits
    return;
  }
  if ((p.phase_mask & kPhProj) != 0)
    proj::fin_warp(p, cta, warp, lane);  // (waits for the PROJ stage after its inputs)
  else
    stage_wait();
  trace<kDiag>(p, 4, tid);  // diagnostics: warp 0's heads finished
}

// ---- SCORE: the CTA's range of history pages on the four worker groups ----
struct ScoreControl {
  uint64_t dq_ready[kGroups * kScoreStages];  // the group's four warps decoded a page into operand stage s
  uint64_t mma_done[kGroups * kScoreStages];  // the group's page product is in accumulator stage s
  uint64_t ki_full[kKiBufs];                  // the KI page buffers (one full barrier per buffer)
  uint64_t work_ready;  // the range's physical pages are in shared memory
  uint64_t head_ready;  // the range's first kScoreHeadEntries physical pages (the producer's)
  uint64_t side_free;   // the QI tiles are staged (the issue threads may multiply)
  uint32_t tmem_base;
  int kv[kBatch];
  ScoreWork score;
};
template <bool kDiag>
__global__ __launch_bounds__(kBlock, 1) void score_stage(const __grid_constant__ Params p) {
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
    const int kv_lane = lane < kBatch ? __ldg(p.kv_len + lane) : 0;
    if (lane < kBatch) ctl.kv[lane] = kv_lane;
    const ScoreWork w = run_score ? score_work_warp(kv_lane, cta, lane) : ScoreWork{0, 0, 0, {}};
    if (lane == 0) ctl.score = w;
  } else if (warp == kProducerWarp) {
    // dq_ready: one arrival per warp of the group; the rest: one thread or one tensor-core commit.
    constexpr uint32_t kBars = offsetof(ScoreControl, tmem_base) / 8;
    static_assert(offsetof(ScoreControl, dq_ready) == 0 && kBars <= 64, "two barriers per producer lane at most");
#pragma unroll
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
    // This CTA's arrival on the SCORE-local done counter (one per CTA and call: see score_group's tail).
    if (tid == 0) red_relaxed_add(Counter::at(p.arena, arena::kCntScoreDone).word, 1ull);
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
      // worker groups 2 and 3 (the issue warp serves groups 0 and 1) once the QI tiles are staged.
      mbar_wait<kDiag>(p, dl, 0x740u, smem_u32(&ctl.head_ready), 0u);
      score::produce_score<kDiag>(p, dl, ki, ctl.score, ctl.kv, score_pages, smem_u32(&ctl.side_free));
      mbar_wait<kDiag>(p, dl, 0x74au, smem_u32(&ctl.side_free), 0u);
      score::issue_score<kDiag>(p, dl, tmem, scratch_u32, ctl.score, smem_u32(&ctl.dq_ready[0]),
                                smem_u32(&ctl.mma_done[0]), 2);
    }
  } else if (warp == kMmaWarp) {
    // The range's physical KI pages by asynchronous 4-byte copies, all in flight at once, in two groups: the first
    // kScoreHeadEntries entries (all the producer reads: head_ready), then the rest (work_ready).
    const ScoreWork &w = ctl.score;
    const uint32_t dst = smem_u32(score_pages);
#pragma unroll 1
    for (int part = 0; part < 2; ++part) {
      for (int s = 0; s < w.segs; ++s) {
        const int *src = p.indexer_table + p.indexer_table_stride * w.seg[s].request + w.seg[s].first;
        const int local = w.seg[s].local, count = w.seg[s].count;
        const int split = min(count, max(0, kScoreHeadEntries - local));  // segment entries in the head
        for (int j = (part == 0 ? 0 : split) + lane; j < (part == 0 ? split : count); j += 32)
          cp_async_4(dst + 4u * uint32_t(local + j), src + j);
      }
      cp_async_commit();
    }
    cp_async_wait_group<1>();  // this lane's head copies
    __syncwarp();
    if (lane == 0) mbar_arrive(smem_u32(&ctl.head_ready));
    cp_async_wait_all();
    __syncwarp();
    if (lane == 0) {
      mbar_arrive(smem_u32(&ctl.work_ready));
    }
    // The products of groups 0 and 1 from the QI tiles' staging on (sleeping in the barrier wait until then).
    mbar_wait<kDiag>(p, dl, 0x749u, smem_u32(&ctl.side_free), 0u);
    __syncwarp();
    if (elect_one())
      score::issue_score<kDiag>(p, dl, tmem, scratch_u32, ctl.score, smem_u32(&ctl.dq_ready[0]),
                                smem_u32(&ctl.mma_done[0]), 0);
    __syncwarp();
  } else {
    stage_wait();  // the FIN stage's QI rows (and its KI rows)
    // The score records' tag: this CTA's call epoch (advanced by the NORM stage; TOPK reads the records without a poll).
    const uint64_t epoch = ld_relaxed_u64(reinterpret_cast<const uint64_t *>(p.arena + arena::kEpochs) + cta);
    const uint32_t tag = uint32_t(epoch);
    // The done counter's half-way mark of this call (every earlier call added kGrid arrivals).
    const uint64_t done_target = (epoch - 1ull) * uint64_t(kGrid) + uint64_t(kGrid / 2);
    // The QI tiles while the range's page table may still be in flight (they need the range's segments only).
    score::stage_qi_tiles<kDiag>(p, dl, scratch, ctl.score, tid);
    if (tid == 0) mbar_arrive(smem_u32(&ctl.side_free));  // stage_qi_tiles joined the workers
    trace<kDiag>(p, 2, tid);
    // The range's first pages (the producer's fills) need only the head of the page table; the refill lanes wait for
    // the rest (work_ready) before their first refill.
    mbar_wait<kDiag>(p, dl, 0x741u, smem_u32(&ctl.head_ready), 0u);
    score::score_group<kDiag>(p, dl, ki, scratch, tmem, ctl.score, ctl.kv, score_pages, smem_u32(&ctl.dq_ready[0]),
                              smem_u32(&ctl.mma_done[0]), tag, warp / kGroupWarps, warp % kGroupWarps, lane,
                              smem_u32(&ctl.work_ready), done_target);
    trace<kDiag>(p, 9, tid);
  }
  tc_fence_before();
  cta_sync();
  // This CTA's arrival on the SCORE-local done counter (one per CTA and call; read as a hint by the late CTAs).
  if (tid == 0) red_relaxed_add(Counter::at(p.arena, arena::kCntScoreDone).word, 1ull);
  trace<kDiag>(p, 6, tid);  // diagnostics: every warp of the SCORE CTA is done (9: worker group 0 only)
  if (warp == kMmaWarp) {
    tc_fence_after();
    tmem_free(tmem, kTmemCols);
  }
}

// ---- ATTN + COMBINE: the row's selected pages on the four worker groups, then the row's 16 splits merged in this CTA
// (MXFP8 o_out / o_sf_out); an owner's overflow row after its primary row. (ATTN and COMBINE stay one stage: the merge
// reads the splits' tensor-memory accumulators of this CTA, as in the persistent kernel.) ----
struct AttnControl {
  uint64_t page_bars[2 * kAttnItems];  // ATTN's page ring, one barrier per item (full, then empty): see AttnRing
  uint64_t attn_gqk[kGroups];     // the group's QK product of a slot is in tensor memory
  uint64_t attn_gpv[kGroups];     // the group's PV product of a slot is in tensor memory
  uint64_t attn_kready[kGroups];  // the group's four warps decoded a slot's keys (the issue thread runs QK)
  uint64_t attn_pready[kGroups];  // the group's four warps wrote a slot's P image (the issue thread runs PV)
  uint64_t topk_done;   // the row's 16 selected pages are in topk_logical / topk_phys (16 arrivals)
  uint64_t topk2_done;  // owner CTAs: the overflow row's selection is in topk2_logical / topk2_phys (16 arrivals)
  uint32_t tmem_base;
  int topk_logical[kTopK];  // the row's selected logical pages, ascending (-1 padded: the valid slots are a prefix)
  int topk_phys[kTopK];
  int topk2_phys[kTopK];  // (follows topk_phys: the issue thread's prefetch list runs over both)
  int topk2_logical[kTopK];
  int kv[kBatch];
};
static_assert(offsetof(AttnControl, topk2_phys) == offsetof(AttnControl, topk_phys) + kTopK * sizeof(int),
              "the overflow row's pages follow the primary row's");
// The selections' shared memory (two of score::kSelBytes) in the V / P images of the ATTN scratch.
constexpr uint32_t kSelBase = attn::kGVImage;
static_assert(kSelBase + 2 * score::kSelBytes <= attn::kGPart && kSelBase % 1024 == 0,
              "both selections fit the V / P images");
// The ATTN stage kernel has one more warp than the other ring-region stages: warp kPvWarp issues the PV products, the
// MMA warp the QK products (attn::issue_row_mma modes).
constexpr int kPvWarp = kWorkerWarps + 2;
constexpr int kAttnBlock = kBlock + 32;
__device__ __forceinline__ void attn_cta_sync() { asm volatile("bar.sync 0, %0;" ::"n"(kAttnBlock) : "memory"); }
// Share i of n of Wo (every tile's K blocks, in TMA boxes, and the tiles' scale atoms) into L2 (hints).
__device__ __forceinline__ void prefetch_wo_share(const Params &p, int i, int n) {
  constexpr int kTileBoxes = kAttnBlocks / kBlocksPerSlot;  // a TMA box of Wo: kBlocksPerSlot K blocks of one tile
  constexpr int kBoxes = kWoTiles * kTileBoxes;
  for (int b = i * kBoxes / n; b < (i + 1) * kBoxes / n; ++b)
    tma_prefetch_3d(&p.tm_wo, 0, (b / kTileBoxes) * kTileM, (b % kTileBoxes) * kBlocksPerSlot);
  for (int t = i * kWoTiles / n; t < (i + 1) * kWoTiles / n; ++t)
    prefetch_l2(p.wo_sf + size_t(t) * kAttnBlocks * kSfAtomBytes, kAttnBlocks * kSfAtomBytes);
}
// The ATTN CTAs with only their own row (no overflow row, no helper share) are done while the others run their
// second rows: they take Wo into L2 (weights; hints), so that the OPROJ CTAs, which start their Wo copies once ATTN is
// complete, find their tiles in L2.
constexpr int kAttnSoloBase = kAttnHelp ? 2 * kOverflowRows : kOverflowRows;
constexpr int kAttnSoloCtas = kGrid - kAttnSoloBase;
template <bool kDiag>
__global__ __launch_bounds__(kAttnBlock, 1) void attn_stage(const __grid_constant__ Params p) {
  extern __shared__ uint8_t dyn_smem[];
  __shared__ __align__(16) AttnControl ctl;
  uint8_t *ring_mem = ring_region(dyn_smem);
  uint8_t *scratch = ring_mem + kRingBytes;
  const uint32_t scratch_u32 = smem_u32(scratch);
  const int cta = int(blockIdx.x), tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  // TOPK: the CTA's rows' selections (its primary row; an owner's overflow row; a helper's helped row, selected again here
  // from the same records: the owner's selection, bitwise); ATTN: the rows' splits and merges.
  const bool run_topk = (p.phase_mask & kPhTopk) != 0 && is_row_cta(cta);
  const bool row_attn = (p.phase_mask & kPhAttn) != 0 && run_topk;
  const bool sel2 = run_topk && (is_overflow_owner(cta) || is_attn_helper(cta));
  const int row_b = is_overflow_owner(cta) ? overflow_row(cta) : (is_attn_helper(cta) ? overflow_row(helped_owner(cta)) : 0);
  const bool owner = row_attn && is_overflow_owner(cta);
  // The CTA's second row: an owner's overflow row (its slots 0 .. owner_local_slots - 1, after the primary row), or a
  // helper's share of its owner's overflow row (slots kHelpSplit .., before the primary row). The selections: the primary
  // row's in topk_logical / topk_phys, the second row's (all 16 entries) in topk2_logical / topk2_phys.
  const bool helper = row_attn && is_attn_helper(cta);
  const bool has2 = owner || helper;
  const int row2 = owner ? overflow_row(cta) : (helper ? overflow_row(helped_owner(cta)) : 0);
  const int nrows = row_attn ? (has2 ? 2 : 1) : 0;
  // Row rr of the CTA's sequence is the primary row (rr = 0, or rr = 1 on a helper) or the second row.
  auto is_primary = [&](int rr) { return helper ? rr == 1 : rr == 0; };
  auto attn_slots = [&]() {
    int n = 0;
    if (row_attn)
      for (int s = 0; s < kTopK; ++s) n += ctl.topk_logical[s] >= 0 ? 1 : 0;
    return n;
  };
  auto attn_slots2 = [&]() {  // the second row's valid slots (all 16 entries of its selection)
    int n = 0;
    if (has2)
      for (int s = 0; s < kTopK; ++s) n += ctl.topk2_logical[s] >= 0 ? 1 : 0;
    return n;
  };
  // The slots of the second row this CTA computes (of its c valid slots), and the first of them.
  auto second_count = [&](int c) { return helper ? helper_slots(c) : owner_local_slots(c); };
  const int second_first = helper ? kHelpSplit : 0;
  if (warp == kProducerWarp) {
    // The page ring: full (one producer arrival + bytes), empty (the four warps of the decoding group).
#pragma unroll 1
    for (int i = lane; i < kAttnItems; i += 32) {
      mbar_init(smem_u32(&ctl.page_bars[i]), 1u);
      mbar_init(smem_u32(&ctl.page_bars[kAttnItems + i]), uint32_t(kGroupWarps));
    }
    // Per group QK / PV commits (1), key / P arrivals of the group's warps (kGroupWarps); the selections (kTopK).
    if (lane < 4 * kGroups) {
      const int g = lane % kGroups, kind = lane / kGroups;
      const uint32_t bar = kind == 0 ? smem_u32(&ctl.attn_gqk[g])
                           : kind == 1 ? smem_u32(&ctl.attn_gpv[g])
                           : kind == 2 ? smem_u32(&ctl.attn_kready[g]) : smem_u32(&ctl.attn_pready[g]);
      mbar_init(bar, kind < 2 ? 1u : uint32_t(kGroupWarps));
    } else if (lane == 4 * kGroups) {
      mbar_init(smem_u32(&ctl.topk_done), uint32_t(kTopK));
    } else if (lane == 4 * kGroups + 1) {
      mbar_init(smem_u32(&ctl.topk2_done), uint32_t(kTopK));
    }
    static_assert(4 * kGroups + 2 <= 32, "one barrier per producer lane");
    mbar_fence_init();
    if (lane == 0) {
      prefetch_tensormap(&p.tm_k);
      prefetch_tensormap(&p.tm_wo);
    }
  }
  if (warp == kMmaWarp) {
    tmem_alloc(smem_u32(&ctl.tmem_base), kTmemCols);
    if (lane < kBatch) ctl.kv[lane] = __ldg(p.kv_len + lane);
  }
  trace<kDiag>(p, kTraceStage0 + 4, tid);
  tc_fence_before();
  attn_cta_sync();
  tc_fence_after();
  const uint32_t tmem = ctl.tmem_base;
  Deadline<kDiag> dl;
  dl.start(p);
  const AttnRing pages{smem_u32(ring_mem), smem_u32(&ctl.page_bars[0]), smem_u32(&ctl.page_bars[kAttnItems])};

  if (warp == kProducerWarp) {
    if (lane == 0) {
      // The rows' selected K / V pages through the ring, in the CTA's row order, once the selection is known. A row that
      // sees at most kTopK pages selects all of them: they stream at once (the ring's region holds nothing else in this
      // stage), without waiting for the selection; the pages that may hold this call's rows wait for the stage
      // (produce_row_pages). (A helper's share of a short overflow row: its pages kHelpSplit .., likewise.)
      int slots = 0;
      const int row_b = cta / kRows, row_visible = row_attn ? visible_pages(ctl.kv[row_b], cta % kRows) : 0;
      const int row2_b = row2 / kRows, row2_visible = helper ? visible_pages(ctl.kv[row2_b], row2 % kRows) : 0;
#pragma unroll 1
      for (int rr = 0; rr < nrows; ++rr) {
        const bool prim = is_primary(rr);
        const bool dr = prim ? row_visible <= kTopK : (helper && row2_visible <= kTopK);
        if (!dr) mbar_wait<kDiag>(p, dl, prim ? 0x742u : 0x745u, smem_u32(prim ? &ctl.topk_done : &ctl.topk2_done), 0u);
        const int count = prim ? (dr ? row_visible : attn_slots())
                               : second_count(dr ? row2_visible : attn_slots2());
        attn::produce_row_pages<kDiag>(p, dl, pages, ctl.kv[prim ? row_b : row2_b],
                                       prim ? ctl.topk_logical : ctl.topk2_logical + second_first,
                                       prim ? ctl.topk_phys : ctl.topk2_phys + second_first, count, uint32_t(slots),
                                       dr ? (prim ? row_b : row2_b) : -1, prim ? 0 : second_first);
        slots += count;
      }
    }
  } else if (warp == kMmaWarp) {
    // Row CTAs of a short request (at most attn::kWarmPages pages): its K / V pages into L2 before the selection is known
    // (this row's share: pages r, r + 8, ..; a row that sees at most kTopK pages: its pages beyond the first ring round),
    // so the ring's copies hit L2. At most one page per lane (hints, before the stage wait).
    // (A helper's primary row follows its share of the owner's row in the ring: all of its pages are beyond the first
    // ring round.)
    int warm = -1;
    if (row_attn) {
      const int b = cta / kRows, visible = visible_pages(ctl.kv[b], cta % kRows);
      const bool all = visible <= kTopK;
      const int s = all ? (helper ? lane : kAttnSlots + lane) : cta % kRows + kRows * lane;
      static_assert(kTopK - kAttnSlots <= 32 && attn::kWarmPages <= 32 * kRows, "one warm page per lane");
      if (s < (all || visible <= attn::kWarmPages ? visible : 0)) warm = __ldg(p.kv_indices + p.kv_table_stride * b + s);
    }
    if (warm >= 0) score::prefetch_kv_page(p, warm);
    __syncwarp();
    // The rows' QK products once the selections are in shared memory; a row of a request longer than kWarmPages pages
    // has its selected pages beyond the first ring round prefetched into L2 in the issue loop's idle sweeps.
    if (elect_one() && row_attn) {
      constexpr int kWarmPages = attn::kWarmPages;
      const int visible = visible_pages(ctl.kv[cta / kRows], cta % kRows);
      mbar_wait<kDiag>(p, dl, 0x747u, smem_u32(&ctl.topk_done), 0u);
      if (has2) mbar_wait<kDiag>(p, dl, 0x746u, smem_u32(&ctl.topk2_done), 0u);
      int prior[kGroups] = {0, 0, 0, 0};
      const int own = attn_slots(), second = has2 ? second_count(attn_slots2()) : 0;
      // The idle sweeps' L2 prefetches: the primary row's selection beyond the first ring round, then an owner's share of
      // its overflow row (topk2_phys follows topk_phys); a helper's primary row follows its share in the ring: all of it.
      const int *pre = ctl.topk_phys + kAttnSlots;
      int npre = visible > kWarmPages ? kTopK - kAttnSlots : 0;
      if (helper) {
        pre = ctl.topk_phys;
        npre = visible > kWarmPages ? kTopK : 0;
      } else if (owner) {
        if (npre == 0) pre = ctl.topk2_phys;
        npre += owner_local_slots(kTopK);
      }
      // The CTA's rows (their own Q tiles; the groups' phases continue) through one copy of the issue loop.
#pragma unroll 1
      for (int rr = 0; rr < nrows; ++rr) {
        const bool prim = is_primary(rr);
        const int count = prim ? own : second;
        if (rr > 0) {
          const int before = prim ? second : own;  // the slots of the CTA's first row
#pragma unroll
          for (int g = 0; g < kGroups; ++g) prior[g] = attn::group_slots(before, g);
          // The next row's products start once its keys are decoded, after the first row's merge / export.
          if (count > 0)
            mbar_wait<kDiag>(p, dl, 0x74bu, smem_u32(&ctl.attn_kready[0]), uint32_t(prior[0]) & 1u);
        }
        attn::issue_row_mma<kDiag, attn::kIssueQk>(p, dl, tmem, scratch_u32, prim ? attn::kQTile : attn::kQTile2,
                                                   count, smem_u32(&ctl.attn_kready[0]), smem_u32(&ctl.attn_pready[0]),
                                                   smem_u32(&ctl.attn_gqk[0]), smem_u32(&ctl.attn_gpv[0]),
                                                   rr == 0 ? pre : nullptr, rr == 0 ? npre : 0, prior);
      }
    }
    __syncwarp();
  } else if (warp == kPvWarp) {
    // The PV products of the rows' slots (the CTA's rows in order: the groups' phases continue).
    if (elect_one() && row_attn) {
      mbar_wait<kDiag>(p, dl, 0x74cu, smem_u32(&ctl.topk_done), 0u);
      if (has2) mbar_wait<kDiag>(p, dl, 0x74du, smem_u32(&ctl.topk2_done), 0u);
      int prior[kGroups] = {0, 0, 0, 0};
      const int own = attn_slots(), second = has2 ? second_count(attn_slots2()) : 0;
#pragma unroll 1
      for (int rr = 0; rr < nrows; ++rr) {
        const bool prim = is_primary(rr);
        const int count = prim ? own : second;
        if (rr > 0) {
          const int before = prim ? second : own;
#pragma unroll
          for (int g = 0; g < kGroups; ++g) prior[g] = attn::group_slots(before, g);
        }
        attn::issue_row_mma<kDiag, attn::kIssuePv>(p, dl, tmem, scratch_u32, prim ? attn::kQTile : attn::kQTile2,
                                                   count, smem_u32(&ctl.attn_kready[0]), smem_u32(&ctl.attn_pready[0]),
                                                   smem_u32(&ctl.attn_gqk[0]), smem_u32(&ctl.attn_gpv[0]), nullptr, 0,
                                                   prior);
      }
    }
    __syncwarp();
  } else {
    // The selections' shared memory: selection A (the primary row) and B (the second row) in the V / P images (free until
    // the rows' first V image, which follows every read of the selections). A CTA with two rows selects them on the two
    // halves of its workers at once (rows past 4096 ranked pages with 32 scores per thread); one row takes all 512.
    uint8_t *sel_a = scratch + kSelBase, *sel_b = scratch + kSelBase + score::kSelBytes;
    const int vis_a = run_topk ? visible_pages(ctl.kv[cta / kRows], cta % kRows) : 0;
    const int vis_b = sel2 ? visible_pages(ctl.kv[row_b / kRows], row_b % kRows) : 0;
    const bool dual = sel2;  // (a half ranks up to 32 x 256 pages: every row)
    const int half = tid >= kWorkerThreads / 2 ? 1 : 0, ht = tid - half * (kWorkerThreads / 2);
    if (run_topk) {
      // The rows' page tables (inputs) before the stage wait, by the threads that select the row.
      if (dual) {
        score::sel_table(p, half ? sel_b : sel_a, half ? row_b : cta, half ? vis_b : vis_a, ht, kWorkerThreads / 2);
      } else {
        score::sel_table(p, sel_a, cta, vis_a, tid, kWorkerThreads);
        if (sel2) score::sel_table(p, sel_b, row_b, vis_b, tid, kWorkerThreads);
      }
      cp_async_commit();
    }
    stage_wait();  // the SCORE stage's score records; the FIN stage's Q rows (an earlier stage)
    trace<kDiag>(p, 5, tid);  // diagnostics: the stage wait passed
    bool released = false;  // a helper's release of its owner's counter (once per call)
    if (run_topk) {
      if (dual) {
        if (half)
          score::sel_row<kWorkerThreads / 2>(p, sel_b, row_b, vis_b, ht, 13u);
        else
          score::sel_row<kWorkerThreads / 2>(p, sel_a, cta, vis_a, ht, 12u);
      } else {
        score::sel_row<kWorkerThreads>(p, sel_a, cta, vis_a, tid, 6u);
        if (sel2) score::sel_row<kWorkerThreads>(p, sel_b, row_b, vis_b, tid, 6u);
      }
      worker_sync();  // both selections (and their table copies) visible to every worker
      trace<kDiag>(p, 8, tid);  // diagnostics: the selections are made
      // The selections into the rows' shared arrays (threads 0..15: the primary row, 32..47: the second row), each
      // arriving on its row's barrier, and kv_block_indexes of the CTA's own rows (a helper's helped row is its owner's).
      if (tid < kTopK) {
        const int2 pg = score::sel_page(p, sel_a, cta, vis_a, tid);
        ctl.topk_logical[tid] = pg.x;
        ctl.topk_phys[tid] = pg.y;
        p.kv_block_indexes[cta * kTopK + tid] = pg.x;
        mbar_arrive(smem_u32(&ctl.topk_done));
      } else if (sel2 && tid >= 32 && tid < 32 + kTopK) {
        const int2 pg = score::sel_page(p, sel_b, row_b, vis_b, tid - 32);
        ctl.topk2_logical[tid - 32] = pg.x;
        ctl.topk2_phys[tid - 32] = pg.y;
        if (is_overflow_owner(cta)) p.kv_block_indexes[row_b * kTopK + tid - 32] = pg.x;
        mbar_arrive(smem_u32(&ctl.topk2_done));
      }
      trace<kDiag>(p, 15, tid);  // diagnostics: the CTA's selections are out
    }
    if (row_attn) {
      // The rows' Q tiles (its worker barrier also publishes the selections to every worker).
      attn::load_row_q(p, scratch, cta, row2, tid, has2);
      const int g = warp / kGroupWarps;
      // The CTA's rows through one copy of the row code: the second row's pages follow in the ring (a helper's share
      // precedes its primary row's), its splits reuse the first row's tensor-memory accumulators (the first row's merge /
      // export has read them) and the groups' barrier phases continue.
      int item_next = 0;  // ATTN ring items of this CTA so far
      int prior = 0;      // this group's slots of the earlier row
      // Row rr of the CTA's sequence: the slots this CTA computes, their logical pages, the row's valid slots.
      struct RowPlan {
        int row, total, slots;
        const int *logical;
      };
      auto plan = [&](int rr) {
        const bool prim = is_primary(rr);
        int total = 0;  // the row's valid slots (the second row: all of them, whoever computes them)
        for (int s = 0; s < kTopK; ++s) total += (prim ? ctl.topk_logical : ctl.topk2_logical)[s] >= 0 ? 1 : 0;
        return RowPlan{prim ? cta : row2, total, prim ? total : second_count(total),
                       prim ? ctl.topk_logical : ctl.topk2_logical + second_first};
      };
      // The next row's leading pass (its first slot per group: keys, QK product, V image) during this row's merge or
      // export: the group's PV products of this row are complete (waited by the caller); the next row's products write
      // the other S^T buffer and its own operand and images, never the O columns the merge / export reads.
      auto lead_next = [&](int rr, int slots_now) {
        if (rr + 1 >= nrows) return;
        const RowPlan nx = plan(rr + 1);
        attn::run_row_items<kDiag>(p, dl, pages, scratch, tmem, nx.logical, nx.slots, ctl.kv[nx.row / kRows],
                                   nx.row % kRows, uint32_t(item_next + slots_now), smem_u32(&ctl.attn_gqk[g]),
                                   smem_u32(&ctl.attn_gpv[g]), smem_u32(&ctl.attn_kready[g]),
                                   smem_u32(&ctl.attn_pready[g]), g, warp % kGroupWarps, lane,
                                   prior + attn::group_slots(slots_now, g), attn::kRowLead);
      };
#pragma unroll 1
      for (int rr = 0; rr < nrows; ++rr) {
        const bool prim = is_primary(rr);
        const RowPlan pl = plan(rr);
        const int row = pl.row, total = pl.total, slots = pl.slots;
        if (rr > 0) tc_fence_after();
        // An owner's overflow row with a helper: the helper's release of this call (one per call; target = the call's
        // epoch; long done here: the helper ran its share before its own row) is acquired before this row's slots, and
        // the helper's (m, l) of its splits load meanwhile (thread t < 256: head t / 16, split t % 16).
        const bool remote = !prim && !helper && kAttnHelp;
        uint2 help_ml = make_uint2(0u, 0u);
        if (remote) {
          if (tid == 0) {
            const uint64_t epoch = ld_relaxed_u64(reinterpret_cast<const uint64_t *>(p.arena + arena::kEpochs) + cta);
            const Counter help{reinterpret_cast<uint64_t *>(p.arena + arena::kHelpDone + size_t(cta) * arena::kLine)};
            help.spin<kDiag>(p, dl, 0x7a0u, epoch);
          }
          worker_sync();  // publishes the acquire to every worker
          if (tid < kHeads * kTopK && tid % kTopK >= slots && tid % kTopK < total)
            help_ml = ld_cg_64(attn::help_stats(p, row, tid % kTopK) + tid / kTopK);
        }
        attn::run_row_items<kDiag>(p, dl, pages, scratch, tmem, pl.logical, slots, ctl.kv[row / kRows], row % kRows,
                                   uint32_t(item_next), smem_u32(&ctl.attn_gqk[g]), smem_u32(&ctl.attn_gpv[g]),
                                   smem_u32(&ctl.attn_kready[g]), smem_u32(&ctl.attn_pready[g]), g, warp % kGroupWarps,
                                   lane, prior, rr > 0 ? attn::kRowMain : attn::kRowFull);
        // A helper's share is exported (no merge here); every other row is merged on this CTA.
        const bool share = !prim && helper;
        const int local = prim ? kTopK : slots;  // an owner with a helper: splits slots .. total - 1 are remote
        // Every group's softmax partials of the row are written: the merge weights are formed while the groups' last PV
        // products run, then each group waits its own and starts the next row's leading pass.
        worker_sync();
        if (!share) attn::merge_weights(p, scratch, total, tid, lane, local, help_ml);
        if (attn::group_slots(slots, g) > 0)
          mbar_wait<kDiag>(p, dl, 0x77cu + uint32_t(g), smem_u32(&ctl.attn_gpv[g]),
                           attn::last_pv_parity(slots, g, prior));
        lead_next(rr, slots);
        tc_fence_before();
        worker_sync();  // every PV product is complete (each group waited its own) and the weights are written
        tc_fence_after();
        if (share) {
          // A helper's share: its splits of the owner's row into the arena, then the release.
          attn::export_help_splits(p, scratch, tmem, row, kHelpSplit, slots, tid, warp);
          tc_fence_before();  // the export's tensor-memory reads precede the primary row's products
          // Every worker's partial stores (and shared-memory partial reads) precede the release; one release per call.
          worker_sync();
          if (tid == 0)
            red_release_add(reinterpret_cast<uint64_t *>(p.arena + arena::kHelpDone +
                                                         size_t(helped_owner(cta)) * arena::kLine),
                            1ull);
          released = true;
          trace<kDiag>(p, 17, tid);  // diagnostics: the helper's share is released
          item_next += slots;
          prior += attn::group_slots(slots, g);
          continue;
        }
        if (prim || !helper) trace<kDiag>(p, prim ? 11 : 17, tid);  // diagnostics: the row's splits are complete
        attn::merge_accumulate<kDiag>(p, scratch, tmem, row, total, tid, warp, lane, local);
        tc_fence_before();  // the merge's tensor-memory reads precede the second row's products
        item_next += slots;
        prior += attn::group_slots(slots, g);
        // o_out / o_sf_out are read by the OPROJ stage's TMA after its stage wait; the barrier closes this row's merge
        // (every warp's tensor-memory reads) before the second row's products.
        worker_sync();
        trace<kDiag>(p, prim ? 12 : 19, tid);  // diagnostics: the row's merge is stored (19: an owner's overflow row)
      }
    }
    if (is_attn_helper(cta) && !released) {
      // A helper without the ATTN phase still releases once per call (the counter follows the call epoch).
      worker_sync();
      if (tid == 0)
        red_release_add(reinterpret_cast<uint64_t *>(p.arena + arena::kHelpDone + size_t(helped_owner(cta)) * arena::kLine),
                        1ull);
    }
    if (kAttnSoloCtas > 0 && row_attn && cta >= kAttnSoloBase && tid == 0)
      prefetch_wo_share(p, cta - kAttnSoloBase, kAttnSoloCtas);
  }
  // Every tensor-memory access of the CTA is complete before the allocating warp frees it.
  tc_fence_before();
  attn_cta_sync();
  if (warp == kMmaWarp) {
    tc_fence_after();
    tmem_free(tmem, kTmemCols);
  }
}

// ---- OPROJ: the Wo blocks into tensor memory, the MMAs (issue warp), then the accumulator reduced / published into
// the TP4 mailbox by the 16 worker warps (CTA = blockIdx: its (Wo tile, token group) jobs) ----
struct OprojControl {
  uint64_t bars[2 * kRingSlots];
  uint64_t o_sfa_full;      // the tile's Wo scale atoms landed
  uint64_t o_acc;           // the job's products are complete (one phase per job)
  uint64_t o_act_full[2];   // the job's O image K blocks 8..15 (+ the round's O scale atoms) / 0..7 landed
  uint64_t o_wo_moved;      // the tile's K blocks 0..7 are in tensor memory (the ring may take the O image)
  uint64_t o_img_free;      // the job's products read its O image, Wo buffers and scale atoms
  uint64_t o_acc_free;      // the workers read the job's accumulator
  uint64_t o_pub_free;      // the job published from the staging scratch
  uint64_t o_wbuf_full[2];  // Wo buffer w holds the job's next streamed fill (two phases per job)
  uint64_t o_wbuf_free[2];  // the products of Wo buffer w's first fill are complete (one phase per job)
  uint32_t tmem_base;
};
template <bool kDiag>
__global__ __launch_bounds__(kBlock, 1) void oproj_stage(const __grid_constant__ Params p) {
  extern __shared__ uint8_t dyn_smem[];
  __shared__ __align__(16) OprojControl ctl;
  uint8_t *ring_mem = ring_region(dyn_smem);
  uint8_t *scratch = ring_mem + kRingBytes;
  const uint32_t scratch_u32 = smem_u32(scratch);
  const int cta = int(blockIdx.x), tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const bool oproj = (p.phase_mask & kPhOproj) != 0 && oproj_jobs(cta) > 0;
  if (warp == kProducerWarp) {
    // Every barrier of the stage has count 1 (one producer arrival + bytes, one tensor-core commit or one thread).
    constexpr uint32_t kBars = offsetof(OprojControl, tmem_base) / 8;
    static_assert(offsetof(OprojControl, bars) == 0 && kBars <= 32, "one barrier per producer lane");
    if (uint32_t(lane) < kBars) mbar_init(smem_u32(&ctl) + 8u * uint32_t(lane), 1u);
    mbar_fence_init();
    if (lane == 0) {
      prefetch_tensormap(&p.tm_wo);
      prefetch_tensormap(&p.tm_o);
    }
  }
  if (warp == kMmaWarp) tmem_alloc(smem_u32(&ctl.tmem_base), kTmemCols);
  trace<kDiag>(p, kTraceStage0 + 5, tid);
  tc_fence_before();
  cta_sync();
  tc_fence_after();
  const uint32_t tmem = ctl.tmem_base;
  Deadline<kDiag> dl;
  dl.start(p);
  const Ring ring = make_ring(ring_mem, ctl.bars);
  if (warp == kProducerWarp) {
    if (lane == 0) {
      if (oproj)
        oproj::produce_oproj<kDiag>(p, dl, ring, scratch_u32, cta, 0u, smem_u32(&ctl.o_sfa_full),
                                    smem_u32(&ctl.o_act_full[0]), smem_u32(&ctl.o_wo_moved), smem_u32(&ctl.o_img_free),
                                    smem_u32(&ctl.o_pub_free), smem_u32(&ctl.o_wbuf_full[0]),
                                    smem_u32(&ctl.o_wbuf_free[0]));
      else
        stage_wait();
    }
  } else if (warp == kMmaWarp) {
    // The products once the workers moved the Wo blocks into tensor memory: per job one FP32 chain over K.
    if (elect_one() && oproj)
      oproj::issue_oproj<kDiag>(p, dl, tmem, scratch_u32, ring.base, cta, smem_u32(&ctl.o_act_full[0]),
                                smem_u32(&ctl.o_sfa_full), smem_u32(&ctl.o_wo_moved), smem_u32(&ctl.o_acc),
                                smem_u32(&ctl.o_img_free), smem_u32(&ctl.o_acc_free), smem_u32(&ctl.o_wbuf_full[0]),
                                smem_u32(&ctl.o_wbuf_free[0]));
    __syncwarp();
  } else if (oproj) {
    // The CTA's jobs (config.cuh oproj_job): a job that loads its Wo item moves its 8 blocks from the ring into
    // tensor memory (the previous job's products are complete: publish_job waited its accumulator; the first job's
    // before the stage wait: weights) and releases their ring items; the products are issued by the issue warp.
    const int jobs = oproj_jobs(cta);
    uint32_t wo_item = 0u;
    int stage = 0;  // the multi-token mailbox generation of this call (the CTA's word, advanced by the NORM stage)
#pragma unroll 1
    for (int k = 0; k < jobs; ++k) {
      const OprojJob job = oproj_job(cta, k);
      if (!job.reuse) {
        oproj::wo_to_tmem<kDiag>(p, dl, ring, tmem, wo_item, warp, lane);
        tc_fence_before();
        worker_sync();  // the Wo blocks are in tensor memory: the producer may load an O image into the ring's region
        if (tid == 0) {
          for (int i = 0; i < kOprojBlocks / kBlocksPerSlot; ++i) ring_release(ring, wo_item + uint32_t(i));
          mbar_arrive(smem_u32(&ctl.o_wo_moved));
        }
        wo_item += uint32_t(kOprojBlocks / kBlocksPerSlot);
      }
      if (k == 0) {
        stage_wait();
        stage = int(ld_relaxed_u32(oproj::mt_epoch_word(p, cta)) % uint32_t(mailbox::kGenerations));
      }
      oproj::publish_job<kDiag>(p, dl, scratch, tmem, job, k, stage, smem_u32(&ctl.o_acc), smem_u32(&ctl.o_acc_free),
                                smem_u32(&ctl.o_pub_free), tid, warp, lane);
    }
    trace<kDiag>(p, 13, tid);
  } else {
    stage_wait();
  }
  tc_fence_before();
  cta_sync();
  if (warp == kMmaWarp) {
    tc_fence_after();
    tmem_free(tmem, kTmemCols);
  }
}

// ---- FINAL: tokens cta - kFinalCtaBase (and + kFinalCtas): the TP4 mailbox consumed (rank-ordered sum), the residual
// and the post-attention RMSNorm ----
template <bool kDiag>
__global__ __launch_bounds__(kWorkerThreads, 1) void final_stage(const __grid_constant__ Params p) {
  extern __shared__ uint8_t dyn_smem[];
  uint8_t *scratch = scratch_region(dyn_smem);
  const int cta = kFinalCtaBase + int(blockIdx.x), tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  Deadline<kDiag> dl;
  dl.start(p);
  trace<kDiag>(p, kTraceStage0 + 6, tid);
  const bool run_final = (p.phase_mask & kPhFinal) != 0 && is_final_cta(cta);
  // The tokens' residual rows and the post-norm gammas (inputs of the call) into shared memory before the stage wait
  // (oproj::final_inputs: each thread copies the vectors it reads).
  if (run_final) {
    if (final_tokens(cta) == 2)
      oproj::final_inputs_pair(p, scratch, cta - kFinalCtaBase, tid);
    else if (tid < oproj::kFinalThreads)
      oproj::final_inputs<oproj::kFinalThreads>(p, scratch, cta - kFinalCtaBase, tid, oproj::kFinalGamma);
  }
  stage_wait();  // the OPROJ stage's publish (this rank's mailbox copies) and every earlier stage
  trace<kDiag>(p, 16, tid);  // diagnostics: the FINAL stage wait passed
  if (run_final) {
    const int stage = int(ld_relaxed_u32(oproj::mt_epoch_word(p, cta)) % uint32_t(mailbox::kGenerations));
    if (final_tokens(cta) == 2) {
      // Two tokens concurrently, one per half of the workers (every two-token CTA: the FINAL stage starts once every
      // OPROJ job is published, so both tokens' mailbox rows arrive together; the post-norm sum of squares is grouped
      // per half, the persistent kernel's pair form).
      oproj::final_token_pair<kDiag>(p, dl, scratch, cta - kFinalCtaBase, stage, tid, lane);
      trace<kDiag>(p, 14, tid);
    } else if (tid < oproj::kFinalThreads) {
      // A one-token CTA (final_tokens(cta) == 1: its inputs were copied by final_inputs before the wait).
      oproj::final_token<kDiag>(p, dl, scratch, cta - kFinalCtaBase, stage, tid, warp, lane, 11u, oproj::kWarpSq,
                                oproj::kFinalGamma, true);
      trace<kDiag>(p, 14, tid);
    }
  }
}

// ---- the call's stage kernels in launch order ----
struct StageLaunch {
  const void *fn;
  int grid, block;
  uint32_t smem;
};
template <bool kDiag>
inline const StageLaunch *stage_table() {
  static const StageLaunch table[kNumStages] = {
      {reinterpret_cast<const void *>(norm_stage<kDiag>), kNormGrid, kWorkerThreads, kNormSmem},
      {reinterpret_cast<const void *>(proj_stage<kDiag>), kProjGrid, kBlock, kProjSmem},
      {reinterpret_cast<const void *>(fin_stage<kDiag>), kFinGrid, kFinBlock, 0u},
      {reinterpret_cast<const void *>(score_stage<kDiag>), kScoreGrid, kBlock, kScoreSmem},
      {reinterpret_cast<const void *>(attn_stage<kDiag>), kAttnGrid, kAttnBlock, kAttnSmem},
      {reinterpret_cast<const void *>(oproj_stage<kDiag>), kOprojGrid, kBlock, kOprojSmem},
      {reinterpret_cast<const void *>(final_stage<kDiag>), kFinalGrid, kWorkerThreads, kFinalSmem},
  };
  return table;
}

}  // namespace attention_b25_32::ATTENTION_NS
