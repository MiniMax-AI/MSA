/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// The non-mega form of the tensor-core mega kernel for 17 / 18 requests per call (include_b17_18): one call is a fixed chain
// of seven stage kernels, NORM -> PROJ -> FIN -> SCORE -> TOPK + ATTN (+ COMBINE) -> OPROJ (+ mailbox publish) ->
// FINAL (TOPK runs in the ATTN stage: each CTA selects its own row and hands the selection over in shared memory), each running the persistent kernel's OP device code on the CTAs that have the OP's role in its role table
// (blockIdx = the persistent CTA id, NORM / FINAL: offset by their base). Every cross-CTA dependency of the persistent
// kernel between two OPs (an arrival counter or a tagged / polled record) is a stage boundary: the later stage is
// launched with programmatic stream serialization and waits (griddepcontrol.wait, stage_wait) at the program point of
// the persistent kernel's acquire / poll; the work before that point (barrier init, TMEM allocation, tensor-map
// prefetch, weight copies, inputs, page-table staging, cache pages that cannot hold this call's rows) runs before the
// wait. Shared-memory handoffs between OPs of one persistent CTA that cross a stage boundary go through the arena (the Q
// tile: kQ8; the QI tile: kQi8; the TopK selection: kTopkRec) or are recomputed by the same pure functions (request
// lengths, score_work). OPROJ's split exchange (the two K-split CTAs of a tile hand each other token halves as tagged
// partial records) is a cross-CTA dependency inside one OP: it stays inside the OPROJ stage with its tag polls (tag =
// the CTA's call epoch). The only poll left across kernels is FINAL's poll of the TP4 mailbox.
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
constexpr int kNumStages = 7;  // NORM, PROJ, FIN, SCORE, TOPK + ATTN, OPROJ, FINAL
// NORM: every persistent CTA. CTA c >= kNormCtaBase normalizes token c - kNormCtaBase; every CTA also advances its call
// epoch and multi-token mailbox generation word (the persistent kernel: each of the 148 CTAs at its entry).
constexpr int kNormGrid = kGrid;
static_assert(kTokens <= kNormCtas, "one NORM token per CTA (17 / 18 requests)");
constexpr uint32_t kNormSmem = 256u;  // the RMS warp sums (proj::kSumsq) + alignment
// PROJ: CTA b = item b.
constexpr int kProjGrid = kProjItems;
constexpr uint32_t kProjSmem = kRingBytes + kProjScratchBytes + 1024u;
// FIN: every persistent CTA (the row CTAs finish their rows' Q heads, the last kIdxFinishers CTAs are the head
// finishers; B = 17: CTAs 136, 137 have neither role and only wait).
constexpr int kFinGrid = kTokens;  // one token per CTA (fin_stage)
// SCORE: every persistent CTA (score_work decides each CTA's range at run time).
constexpr int kScoreGrid = kGrid;
constexpr uint32_t kScoreSmem = kRingBytes + kScoreScratchEnd + 1024u;
// TOPK and ATTN: the row CTAs.
constexpr int kTopkGrid = kPrimaryRows;
constexpr uint32_t kTopkSmem = score::kTopkTable + score::kDirectTablePages * 4u + 128u;
constexpr int kAttnGrid = kPrimaryRows;
constexpr uint32_t kAttnSmem = kRingBytes + attn::kGScratchEnd + 1024u;
// The merged TOPK's selection scratch (topk::Scratch, ids, the copied page table) inside ATTN's V images.
static_assert(score::kTopkTable + score::kDirectTablePages * 4u <= 4u * 16384u && attn::kGVImage >= 2048u,
              "the selection scratch fits the V images' region, past the Q tile");
// OPROJ: CTAs 0 .. kOprojItems - 1 (item = CTA). The two K splits of a tile (CTAs 2 q, 2 q + 1) exchange partial records
// inside the stage: the stage's grid must be co-resident (init()).
constexpr int kOprojGrid = kOprojItems;
static_assert(has_oproj_item(kOprojItems - 1) && !has_oproj_item(kOprojItems), "the OPROJ CTAs are a prefix");
constexpr uint32_t kOprojSmem = kRingBytes + oproj::kOprojScratchEnd + 1024u;
// FINAL: CTA kFinalCtaBase + b, one token each.
constexpr int kFinalGrid = kTokens;  // one token per FINAL CTA (two per SM, one beside an OPROJ CTA)
constexpr uint32_t kFinalSmem = oproj::kFinalGamma + kHidden * 2u + 128u;
static_assert(kProjSmem <= kDynamicSmemAlloc && kScoreSmem <= kDynamicSmemAlloc && kAttnSmem <= kDynamicSmemAlloc &&
                  kOprojSmem <= kDynamicSmemAlloc,
              "every stage fits the persistent kernel's shared memory");
// Diagnostics: stage s stamps its entry at trace id 21 + s (PROJ 22 .. FINAL 28; NORM: id 0, the call entry); the OP
// stamps keep the persistent kernel's ids.
constexpr int kTraceStage0 = 21;

// ---- NORM ---------------------------------------------------------------------------
template <bool kDiag>
__global__ __launch_bounds__(kWorkerThreads, 1) void norm_stage(const __grid_constant__ Params p) {
  extern __shared__ uint8_t dyn_smem[];
  __shared__ volatile uint32_t norm_loads_done;
  uint8_t *scratch = scratch_region(dyn_smem);
  const int cta = int(blockIdx.x), tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const bool norm = (p.phase_mask & kPhProj) != 0 && cta >= kNormCtaBase;
  // The token's loads first (before the CTA's setup barrier).
  proj::NormLoads in;
  if (norm) proj::norm_load(p, cta - kNormCtaBase, tid, in);
  if (tid == 0) {
    // The call's epoch of this persistent CTA and its multi-token mailbox generation word: each advances once per call
    // (the OPROJ stage tags its split records with the epoch; OPROJ and FINAL read the generation word of their CTA).
    uint64_t *epoch_word = reinterpret_cast<uint64_t *>(p.arena + arena::kEpochs) + cta;
    *epoch_word = *epoch_word + 1ull;
    if ((p.phase_mask & (kPhOproj | kPhFinal)) != 0) {
      uint32_t *mt = oproj::mt_epoch_word(p, cta);
      *mt = *mt + 1u;
    }
    norm_loads_done = 0u;
  }
  trace<kDiag>(p, 0, tid);
  // The first stage (launched as the persistent kernel: no programmatic serialization): PROJ may launch at once.
  griddep_launch();
  __syncthreads();
  if (norm) {
    proj::norm_token(p, scratch, cta - kNormCtaBase, tid, warp, lane, in, &norm_loads_done, true);
    trace<kDiag>(p, 1, tid);
  }
}

// ---- PROJ ---------------------------------------------------------------------------
struct ProjControl {
  uint64_t bars[2 * kRingSlots];
  uint64_t sfa_full;            // the item's weight scale atoms landed (one transaction count)
  uint64_t act_full[kActBufs];  // activation buffer b: its block landed ([0]: block 0 with every scale atom)
  uint64_t act_free[kActBufs];  // activation buffer b: the products of its block are complete
  uint64_t acc_part;            // the item's accumulator is complete (tensor-core commit)
  uint32_t tmem_base;
};
// The producer lane: the item's weight scale atoms (one bulk copy) and its 8 weight blocks, two K128 blocks per ring
// slot (weights: before the stage wait, as the persistent kernel's CTAs without NORM tokens issue them), then, once the
// NORM stage is complete (stage_wait: the persistent kernel's XqReady acquire), the activation block by block (one TMA
// box of every token each) into the kActBufs buffers, block 0 with the item's activation scale atoms; a buffer is
// refilled once the products of its previous block are complete (act_free).
template <bool kDiag>
__device__ __forceinline__ void produce_proj(const Params &p, const Deadline<kDiag> &dl, const Ring &ring,
                                             ProjControl &ctl, uint32_t scratch_u32, const ProjItem &it) {
  const uint64_t policy = l2_evict_first();
  const uint32_t sf_bytes = uint32_t(it.blocks) * kSfAtomBytes;
  mbar_arrive_expect_tx(smem_u32(&ctl.sfa_full), sf_bytes);
  bulk_g2s(scratch_u32 + kWeightScale, p.proj_sf + (size_t(it.head) * kHiddenBlocks + it.block0) * kSfAtomBytes,
           sf_bytes, smem_u32(&ctl.sfa_full), policy);
  // The first kEarlyWeightSlots weight slots before the stage wait, the others right behind the first round of
  // activation blocks: the activation's TMA boxes (L2 hits) then queue behind half the item's HBM-bound weights only.
  const int w_items = it.blocks / kBlocksPerSlot;
  auto load_weights = [&](int w) {
    const uint32_t item = uint32_t(w);
    const uint32_t slot = ring_reserve<kDiag>(p, dl, ring, item);
    ring_expect(ring, item, kSlotBytes);
    tma_load_3d(slot, &p.tm_proj, 0, it.head * kTileM, it.block0 + w * kBlocksPerSlot, ring.full_bar(item), policy);
  };
  constexpr int kEarlyWeightSlots = 2;
  for (int w = 0; w < w_items && w < kEarlyWeightSlots; ++w) load_weights(w);
  stage_wait();  // the NORM stage's activation image and scale atoms
  trace_here<kDiag>(p, 15);  // diagnostics: the stage wait passed (the persistent kernel: XqReady observed)
  fence_proxy_async_global();
  const uint64_t keep = l2_evict_last();  // every head tile reads the same activation blocks
#pragma unroll 1
  for (int b = 0; b < it.blocks; ++b) {
    if (b == kActBufs)
      for (int w = kEarlyWeightSlots; w < w_items; ++w) load_weights(w);
    const uint32_t buf = uint32_t(b % kActBufs), act = smem_u32(&ctl.act_full[buf]);
    if (b >= kActBufs) mbar_wait_lane<kDiag>(p, dl, 0x31au, smem_u32(&ctl.act_free[buf]), uint32_t(b / kActBufs - 1) & 1u);
    mbar_arrive_expect_tx(act, kActBlockBytes + (b == 0 ? uint32_t(it.blocks) * kActBlockAtomBytes : 0u));
    tma_load_3d(scratch_u32 + kActImage + buf * kActBlockBytes, &p.tm_xq, 0, 0, it.block0 + b, act, keep);
    if (b == 0)
      bulk_g2s(scratch_u32 + kActScale, p.arena + arena::kXqAtoms + size_t(it.block0) * kActBlockAtomBytes,
               uint32_t(it.blocks) * kActBlockAtomBytes, act, keep);
  }
}

template <bool kDiag>
// 56 registers: a PROJ CTA (18 warps, at most five per SM sub-partition) leaves room for a FIN CTA (see fin_stage).
__global__ __maxnreg__(56) void proj_stage(const __grid_constant__ Params p) {
  extern __shared__ uint8_t dyn_smem[];
  __shared__ __align__(16) ProjControl ctl;
  uint8_t *ring_mem = ring_region(dyn_smem);
  const uint32_t scratch_u32 = smem_u32(ring_mem + kRingBytes);
  const int cta = int(blockIdx.x), tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const bool proj = (p.phase_mask & kPhProj) != 0 && has_proj_item(cta);
  const ProjItem it = proj_item(cta);
  if (warp == kProducerWarp) {
    // Every barrier of the stage has count 1 (the ring's full / empty, the activation buffers', the scales', the
    // accumulator).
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
      proj::run_proj<kDiag>(p, dl, ring, tmem, scratch_u32, it, smem_u32(&ctl.act_full[0]), smem_u32(&ctl.act_free[0]),
                            smem_u32(&ctl.sfa_full), smem_u32(&ctl.acc_part), 0u, warp, lane);
      trace<kDiag>(p, 3, tid);
      proj::store_partials(p, tmem, it, warp, lane);
      trace<kDiag>(p, 4, tid);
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

// ---- FIN: one token per CTA (kFinGrid = kTokens), one head per warp (proj::kFinThreads = 640: 16 Q heads, QI, KI, K,
// V): every warp's six split partials are in flight at once (one L2 round trip per CTA). 40 registers: a FIN CTA's 20
// warps (five per SM sub-partition, 6400 registers) fit beside a PROJ or a SCORE CTA (18 warps, at most five per
// sub-partition at <= 56 registers: 8960), so FIN's inputs load during PROJ and SCORE's prologue runs during FIN. The
// dependents' trigger is issued at entry (SCORE's prologue reads only inputs; its wait orders FIN's rows). ----
template <bool kDiag>
__global__ __maxnreg__(40) void fin_stage(const __grid_constant__ Params p) {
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
  uint64_t work_ready;   // the CTA's range is known (the workers' SCORE)
  uint64_t pages_ready;  // the range's physical KI pages are in shared memory (score_pages)
  uint64_t side_free;    // the QI tiles are staged (side buffers; none in this tree)
  uint32_t tmem_base;
  int kv[kBatch];
  ScoreWork score;
};
template <bool kDiag>
// 64 registers (no spills): a SCORE CTA fits beside a FIN CTA (see fin_stage), so its barriers, TMEM, range, page
// table and first KI pages are set up while FIN runs.
__global__ __maxnreg__(56) void score_stage(const __grid_constant__ Params p) {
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
      mbar_wait_lane<kDiag>(p, dl, 0x740u, smem_u32(&ctl.pages_ready), 0u);
      score::produce_score<kDiag>(p, dl, ki, ctl.score, ctl.kv, score_pages, smem_u32(&ctl.side_free));
      score::issue_score<kDiag>(p, dl, tmem, scratch_u32, ctl.score, smem_u32(&ctl.dq_ready[0]),
                                smem_u32(&ctl.mma_done[0]), 2);
    }
  } else if (warp == kMmaWarp) {
    if (lane == 0) mbar_arrive(smem_u32(&ctl.work_ready));
    // The range's physical KI pages by asynchronous 4-byte copies, all in flight at once (pages_ready gates the
    // producer's KI copies and the workers' SCORE).
    {
      const ScoreWork &w = ctl.score;
      for (int s = 0; s < w.segs; ++s)
        for (int j = lane; j < w.seg[s].count; j += 32)
          cp_async_4(smem_u32(score_pages + w.seg[s].local + j),
                     p.indexer_table + p.indexer_table_stride * w.seg[s].request + w.seg[s].first + j);
    }
    cp_async_commit();
    cp_async_wait_all();
    __syncwarp();
    if (lane == 0) mbar_arrive(smem_u32(&ctl.pages_ready));
    if (elect_one())
      score::issue_score<kDiag>(p, dl, tmem, scratch_u32, ctl.score, smem_u32(&ctl.dq_ready[0]),
                                smem_u32(&ctl.mma_done[0]), 0);
    __syncwarp();
  } else {
    mbar_wait<kDiag>(p, dl, 0x741u, smem_u32(&ctl.work_ready), 0u);
    stage_wait();  // the FIN stage's QI rows (and its KI rows)
    // The score records' tag: this CTA's call epoch (advanced by the NORM stage; TOPK reads the records without a poll).
    const uint32_t tag = uint32_t(ld_relaxed_u64(reinterpret_cast<const uint64_t *>(p.arena + arena::kEpochs) + cta));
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

// ---- ATTN + COMBINE: the row's selected pages on the four worker groups, then the row's 16 splits merged in this CTA
// (MXFP8 o_out / o_sf_out). (ATTN and COMBINE stay one stage: the merge reads the splits' tensor-memory accumulators of
// this CTA, as in the persistent kernel.) ----
struct AttnControl {
  uint64_t bars[2 * kAttnSlots];  // the page ring (kAttnSlots K / V page pairs: full count 1, empty count 1)
  uint64_t attn_gqk[kGroups];     // the group's QK product of a slot is in tensor memory
  uint64_t attn_gpv[kGroups];     // the group's PV product of a slot is in tensor memory
  uint64_t attn_kready[kGroups];  // the group's four warps decoded a slot's keys (the issue thread runs QK)
  uint64_t attn_pready[kGroups];  // the group's four warps wrote a slot's P image (the issue thread runs PV)
  uint64_t topk_done;             // the row's 16 selected pages are in topk_logical / topk_phys (16 arrivals)
  uint32_t tmem_base;
  int topk_logical[kTopK];  // the row's selected logical pages, ascending (-1 padded: the valid slots are a prefix)
  int topk_phys[kTopK];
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
  auto attn_slots = [&]() {
    int n = 0;
    if (row_attn)
      for (int s = 0; s < kTopK; ++s) n += ctl.topk_logical[s] >= 0 ? 1 : 0;
    return n;
  };
  if (warp == kProducerWarp) {
    if (lane < 2 * kAttnSlots) {
      mbar_init(smem_u32(&ctl.bars[lane]), 1u);
    } else if (lane < 2 * kAttnSlots + 4 * kGroups) {
      // Per group QK / PV commits (1), key / P arrivals of the group's warps (kGroupWarps).
      const int i = lane - 2 * kAttnSlots, g = i % kGroups, kind = i / kGroups;
      const uint32_t bar = kind == 0 ? smem_u32(&ctl.attn_gqk[g])
                           : kind == 1 ? smem_u32(&ctl.attn_gpv[g])
                           : kind == 2 ? smem_u32(&ctl.attn_kready[g]) : smem_u32(&ctl.attn_pready[g]);
      mbar_init(bar, kind < 2 ? 1u : uint32_t(kGroupWarps));
    } else if (lane == 2 * kAttnSlots + 4 * kGroups) {
      mbar_init(smem_u32(&ctl.topk_done), uint32_t(kTopK));
    }
    static_assert(2 * kAttnSlots + 4 * kGroups + 1 <= 32, "one barrier per producer lane");
    mbar_fence_init();
    if (lane == 0) prefetch_tensormap(&p.tm_k);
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
  const PageRing ring = make_page_ring(ring_mem, ctl.bars);

  if (warp == kProducerWarp) {
    if (lane == 0 && row_attn) {
      // The row's selected K / V pages through the ring, once the selection is known. A row that sees at most kTopK
      // pages selects all of them: they stream at once (the ring holds nothing else in this stage), without waiting for
      // the selection; the pages that may hold this call's rows wait for the stage (produce_row_pages).
      const int row_b = cta / kRows, row_visible = visible_pages(ctl.kv[row_b], cta % kRows);
      if (row_visible <= kTopK) {
        attn::produce_row_pages<kDiag>(p, dl, ring, ctl.kv[row_b], nullptr, nullptr, row_visible, 0u, row_b);
      } else {
        mbar_wait_lane<kDiag>(p, dl, 0x742u, smem_u32(&ctl.topk_done), 0u);
        attn::produce_row_pages<kDiag>(p, dl, ring, ctl.kv[row_b], ctl.topk_logical, ctl.topk_phys, attn_slots(), 0u);
      }
      // The OPROJ stage's Wo tiles into L2 behind this CTA's last K / V pages (weights; hints, no completion): the OPROJ
      // CTAs that start on the SMs this stage leaves last then copy their Wo blocks from L2 instead of HBM. Box w (two
      // K128 blocks of one OPROJ item, as produce_oproj loads them) on CTA w % kAttnGrid.
      if ((p.phase_mask & kPhOproj) != 0) {
        constexpr int kBoxesPerItem = kOprojBlocks / kBlocksPerSlot;
#pragma unroll 1
        for (int w = cta; w < kOprojItems * kBoxesPerItem; w += kAttnGrid) {
          const ProjItem it = oproj_item(w / kBoxesPerItem);
          tma_prefetch_3d(&p.tm_wo, 0, it.head * kTileM, it.block0 + (w % kBoxesPerItem) * kBlocksPerSlot);
        }
      }
    }
  } else if (warp == kMmaWarp) {
    // Row CTAs: the row's K / V pages beyond the first ring round into L2 ahead of the producer's copies (a row that sees
    // at most kTopK pages: its selection is all of them; hints, before the stage wait), then the row's QK / PV products
    // once the selection is in shared memory (a longer row's selected pages beyond the first ring round are prefetched
    // in the issue loop's idle sweeps).
    if (elect_one() && row_attn) {
      const int row = cta, b = row / kRows, visible = visible_pages(ctl.kv[b], row % kRows);
      if (visible <= kTopK)
        for (int s = kAttnSlots; s < visible; ++s)
          score::prefetch_kv_page(p, __ldg(p.kv_indices + p.kv_table_stride * b + s));
      mbar_wait_lane<kDiag>(p, dl, 0x747u, smem_u32(&ctl.topk_done), 0u);
      const int prior[kGroups] = {0, 0, 0, 0};
      attn::issue_row_mma<kDiag>(p, dl, tmem, scratch_u32, attn_slots(), smem_u32(&ctl.attn_kready[0]),
                                 smem_u32(&ctl.attn_pready[0]), smem_u32(&ctl.attn_gqk[0]),
                                 smem_u32(&ctl.attn_gpv[0]), ctl.topk_phys + kAttnSlots,
                                 visible > kTopK ? kTopK - kAttnSlots : 0, prior);
    }
    __syncwarp();
  } else {
    // TOPK, merged into this stage: the row's selection is made by this CTA's 512 workers and handed to its producer /
    // issue warps in shared memory (topk_logical / topk_phys + topk_done), as in the persistent kernel. The row's
    // page-table entries (an input) go into the selection scratch by cp.async before the stage wait; the scratch is the
    // V images' region, written by ATTN only after load_row_q's worker barrier (every selection read precedes it).
    uint8_t *topk_scratch = scratch + attn::kGVImage;
    const bool row_topk = (p.phase_mask & kPhTopk) != 0 && is_topk_cta(cta);
    const int topk_row_id = topk_cta_row(cta), topk_kv = row_topk ? ctl.kv[topk_row_id / kRows] : 0;
    if (row_topk) {
      score::topk_table(p, topk_scratch, topk_row_id, topk_kv, tid);
      if (tid < 32) score::prefetch_row_table(p, topk_row_id, topk_kv, tid, 32);
    }
    griddep_wait();  // the SCORE stage's score records; the FIN stage's Q rows (an earlier stage)
    if (row_attn) attn::load_row_q_issue(p, scratch, cta, tid);  // the row's Q tile in flight during the selection
    if (row_topk) {
      trace<kDiag>(p, 21, tid);  // diagnostics: TOPK start
      if (row_attn)
        score::topk_row<kDiag>(p, topk_scratch, topk_row_id, topk_kv, 0u, tid, ctl.topk_logical, ctl.topk_phys,
                               smem_u32(&ctl.topk_done));
      else
        score::topk_row<kDiag>(p, topk_scratch, topk_row_id, topk_kv, 0u, tid);
      trace<kDiag>(p, 10, tid);
    }
    if (row_attn) {
      // The row's Q tile (its worker barrier also publishes the selection to every worker).
      attn::load_row_q_join();
      const int row = cta, b = row / kRows, slots = attn_slots();
      const int g = warp / kGroupWarps;
      attn::run_row_items<kDiag>(p, dl, ring, scratch, tmem, ctl.topk_logical, slots, ctl.kv[b], row % kRows, 0u,
                                 smem_u32(&ctl.attn_gqk[g]), smem_u32(&ctl.attn_gpv[g]), smem_u32(&ctl.attn_kready[g]),
                                 smem_u32(&ctl.attn_pready[g]), g, warp % kGroupWarps, lane, 0);
      // Trigger the dependents late (an early trigger in a heavy stage delays its release): once worker group 0
      // has run its slots of the primary row (and, in the include_b19_20 / include_b21_23 trees, of the CTA's chunks).
      if (tid == 0) griddep_launch();
      tc_fence_before();
      worker_sync();  // every PV product is complete (each group waited its own) and the (m, l) are written
      tc_fence_after();
      trace<kDiag>(p, 11, tid);
      attn::merge_row<kDiag>(p, scratch, tmem, row, slots, tid, warp, lane);
      tc_fence_before();  // the merge's tensor-memory reads precede the free
      // o_out / o_sf_out are read by the OPROJ stage's TMA after its stage wait.
      worker_sync();
      trace<kDiag>(p, 8, tid);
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

// ---- OPROJ: the Wo blocks into tensor memory, the MMAs (issue warp), then the two K splits' exchange of token halves
// (tagged partial records, inside this stage), the reduce and the TP4 mailbox publish by the 16 worker warps ----
// The OPROJ stage runs in clusters of two CTAs (blocks 2 k, 2 k + 1): the two K splits of one Wo tile, which exchange
// their partner halves through distributed shared memory (oproj::reduce_publish_dsm).
__host__ __device__ constexpr bool oproj_pairs_ok() {
  for (int b = 0; b + 1 < kOprojGrid; b += 2)
    if (oproj_item(b).head != oproj_item(b + 1).head || oproj_item(b).split == oproj_item(b + 1).split) return false;
  return kOprojGrid % 2 == 0;
}
static_assert(oproj_pairs_ok(), "each 2-CTA cluster of the OPROJ stage holds the two K splits of one tile");
struct OprojControl {
  uint64_t bars[2 * kRingSlots];
  uint64_t o_sfa_full;     // the item's Wo scale atoms landed
  uint64_t o_acc_part[2];  // round 0's partner / own half multiplied
  uint64_t o_act_full[2];  // round 0's partner half (+ its O scale atoms) / own half landed
  uint64_t o_wo_moved;     // the Wo blocks are in tensor memory (the ring may take the O image)
  uint64_t o_act1;         // round 1's live half (+ its O scale atoms) landed
  uint64_t o_acc1;         // round 1's live half multiplied
  uint32_t tmem_base;
  uint32_t o_pad;
  uint64_t o_inbox_full[2];  // round 0's inbox / split 0's round-1 inbox hold the partner's chunks (kWorkerWarps)
  uint64_t o_box_free;       // the partner's partner-half products read its box: its round-0 inbox may be written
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
  const int cta = int(blockIdx.x), tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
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
      mbar_init(smem_u32(&ctl.o_box_free), 1u);
    }
    mbar_fence_init();
    if (lane == 0) {
      prefetch_tensormap(&p.tm_wo);
      prefetch_tensormap(&p.tm_o);
    }
  }
  if (warp == kMmaWarp) tmem_alloc(smem_u32(&ctl.tmem_base), kTmemCols);
  trace<kDiag>(p, kTraceStage0 + 6, tid);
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
                                    smem_u32(&ctl.o_act_full[0]), smem_u32(&ctl.o_act1), smem_u32(&ctl.o_wo_moved));
      else
        stage_wait();
    }
  } else if (warp == kMmaWarp) {
    // The products once the workers moved the Wo blocks into tensor memory: round 0's partner half, its own half, then
    // round 1's live half.
    if (elect_one() && oproj) {
      mbar_wait_lane<kDiag>(p, dl, 0x748u, smem_u32(&ctl.o_wo_moved), 0u);
      tc_fence_after();
      oproj::issue_oproj<kDiag>(p, dl, tmem, scratch_u32, ring.base, smem_u32(&ctl.o_act_full[0]),
                                smem_u32(&ctl.o_act1), smem_u32(&ctl.o_sfa_full), smem_u32(&ctl.o_acc_part[0]),
                                smem_u32(&ctl.o_acc1), oit.split);
    }
    __syncwarp();
  } else if (oproj) {
    // The Wo blocks from the ring into tensor memory (weights: before the stage wait), then the stage wait (the call's
    // epoch and mailbox generation, advanced by the NORM stage), the split exchange, the reduce and the publish.
    tc_fence_after();
    oproj::wo_to_tmem<kDiag>(p, dl, ring, tmem, 0u, warp, lane);
    tc_fence_before();
    worker_sync();  // the Wo blocks are in tensor memory: the producer loads the O image into the ring's region
    if (tid == 0) mbar_arrive(smem_u32(&ctl.o_wo_moved));
    trace<kDiag>(p, 15, tid);  // diagnostics: the Wo blocks are in tensor memory
    stage_wait();
    const uint32_t tag = uint32_t(ld_relaxed_u64(reinterpret_cast<const uint64_t *>(p.arena + arena::kEpochs) + cta));
    const int stage = int(ld_relaxed_u32(oproj::mt_epoch_word(p, cta)) % uint32_t(mailbox::kGenerations));
    oproj::reduce_publish_dsm<kDiag>(p, dl, scratch, tmem, oit, stage, smem_u32(&ctl.o_acc_part[0]),
                                     smem_u32(&ctl.o_acc1), smem_u32(&ctl.o_inbox_full[0]),
                                     smem_u32(&ctl.o_box_free), tid, warp, lane);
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

// ---- FINAL: one token per CTA (kFinalGrid = kTokens; its first oproj::kFinalThreads threads work): the TP4 mailbox
// consumed (rank-ordered sum), the residual and the post-attention RMSNorm ----
// One CTA per SM (kWorkerThreads threads): at 17 / 18 requests a FINAL CTA per SM beside the OPROJ CTAs or two per SM
// measured slower on every B17 cell than one per SM (the SMs without an OPROJ CTA take the first ones).
template <bool kDiag>
__global__ __launch_bounds__(kWorkerThreads, 1) void final_stage(const __grid_constant__ Params p) {
  extern __shared__ uint8_t dyn_smem[];
  uint8_t *scratch = scratch_region(dyn_smem);
  const int token = int(blockIdx.x), tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  // The call's mailbox stage from a persistent CTA's generation word (every word advanced once by this call's NORM).
  const int word = token < kGrid ? token : token - kGrid;
  Deadline<kDiag> dl;
  dl.start(p);
  if (token < kGrid) trace<kDiag>(p, kTraceStage0 + 7, tid);
  // The token's inputs that no stage of the call writes before the stage wait: its residual vectors and the post-norm
  // gammas (final_inputs).
  const bool fin = (p.phase_mask & kPhFinal) != 0 && tid < oproj::kFinalThreads;
  uint4 res0[oproj::kFinalPer];
  if (fin) oproj::final_inputs(p, scratch, token, tid, true, res0);
  stage_wait();  // the OPROJ stage's publish (this rank's mailbox copies) and every earlier stage
  if (fin) {
    const int stage = int(ld_relaxed_u32(oproj::mt_epoch_word(p, word)) % uint32_t(mailbox::kGenerations));
    oproj::final_token<kDiag>(p, dl, scratch, token, stage, tid, warp, lane, res0);
    if (token < kGrid) trace<kDiag>(p, 14, tid);
  }
}

// ---- the call's stage kernels in launch order ----
struct StageLaunch {
  const void *fn;
  int grid, block;
  uint32_t smem;
  bool coresident;  // the stage's CTAs wait on each other: its whole grid must fit the GPU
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
      {reinterpret_cast<const void *>(oproj_stage<kDiag>), kOprojGrid, kBlock, kOprojSmem, true, 2},
      {reinterpret_cast<const void *>(final_stage<kDiag>), kFinalGrid, kWorkerThreads, kFinalSmem, false, 1},
  };
  return table;
}

}  // namespace attention_b17_24::ATTENTION_NS
