/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// The non-mega Attention call (13..16 requests per call): the OPs of the persistent tensor-core mega
// kernel split into eight stage kernels chained with programmatic dependent launch (PDL), one per OP stage:
//   NORM -> PROJ -> FIN -> SCORE -> TOPK -> ATTN (+ COMBINE) -> OPROJ (+ TP4 mailbox publish) -> FINAL.
// Every dependency of the mega kernel that crossed CTAs through global memory between two OPs (XqReady, PartReady, the
// QI / score records, KiReady, KvReady, OReady) is a kernel boundary: the consumer reads after its griddepcontrol.wait,
// without counters or polls. Each stage runs the mega OP code on the CTAs of its role (blockIdx mapped to the mega CTA
// id), with the mega's warp roles (16 worker warps, the issue warp, the producer warp, the second issue warp), buffers,
// tensor-memory layout and numerics. Work that reads no predecessor output (barrier init, TMEM allocation, weight and
// history-page copies, page-table loads, L2 hints) runs before the wait; every CTA executes
// griddepcontrol.launch_dependents right after its first wait, and every CTA waits before it exits (so a stage completes
// only after its predecessor did, transitively for the whole call). The only cross-kernel poll left is FINAL's poll of
// the four ranks' TP4 mailbox units (cross-GPU).
#pragma once

#include "../collective/tc_proj.cuh"
#include "../collective/tc_oproj.cuh"

namespace attention_b13_16::ATTENTION_NS {

// The mega kernel's control block (static shared memory; each stage initializes and uses only its own barriers).
struct SharedControl {
  uint64_t bars[2 * kRingSlots];
  uint64_t sfa_full;  // the PROJ item's weight scale atoms landed (one transaction count)
  uint64_t act_full[2];  // the PROJ item's activation: [0] box 0 (4 K blocks) + every scale atom, [1] box 1 (8-block items)
  uint64_t box_free;     // 8-block PROJ items: weight blocks 4..7 moved to tensor memory (ring slots 2..3 take box 1)
  uint64_t acc_part[kMaxProjParts];  // the PROJ item's tile accumulators are complete (tensor-core commits)
  uint64_t dq_ready[kGroups * kScoreStages];  // SCORE: the group's four warps decoded a page into operand stage s
  uint64_t mma_done[kGroups * kScoreStages];  // SCORE: the group's page product is in accumulator stage s
  uint64_t pages_ready;        // SCORE: the range's physical KI pages are in shared memory (32 arrivals: issue warp)
  uint64_t ki_full[kKiBufs];  // SCORE's KI page buffers (one full barrier per buffer)
  uint64_t side_free;              // SCORE: the side KI buffers may be written (none in this tree; never waited)
  uint64_t o_sfa_full;              // OPROJ: as sfa_full for the Wo item
  uint64_t o_wo_moved[kRingSlots];   // OPROJ: ring slot s's Wo blocks are in tensor memory (it may take O images)
  uint64_t o_merge_done;             // OPROJ: the merge has read the split columns (non-mega: arrived at the setup)
  uint64_t o_sfb_rot;                // OPROJ: warp 18 rotated the full-token B-scale atoms for chains B1, B2 (one arrival)
  uint64_t o_pair_full[8];           // OPROJ queue slot n: the pair's O image boxes landed
  uint64_t o_sfb_full;               // OPROJ: the item's full-token B-scale atoms landed (copied ahead of slot 0's boxes)
  uint64_t o_pair_mma[8];            // OPROJ queue slot n: the pair's products are in the accumulator
  int o_pair_id[8];                  // OPROJ queue slot n: the request pair
  uint64_t x_full[8];   // OPROJ: the partner split's chunk of pair q landed in this CTA's exchange buffer (4096 bytes)
  uint64_t x_ready;     // OPROJ: the partner's exchange buffers are free (the partner's remote arrival)
  uint64_t topk_done;  // TOPK: the row's 16 selected pages are in topk_logical / topk_phys (16 arrivals); ATTN: the
                       // CTA's selection is in topk_logical / topk_phys (one arrival)
  uint64_t epoch;
  uint32_t tmem_base;
  int topk_logical[kTopK];  // the row's selected logical pages, ascending (-1 padded: the valid slots are a prefix)
  int topk_phys[kTopK];
  int kv[kBatch];
  ScoreWork score;
  uint64_t attn_gqk[kGroups];  // ATTN: the group's QK product of a slot is in tensor memory
  uint64_t attn_gpv[kGroups];  // ATTN: the group's PV product of a slot is in tensor memory
  uint64_t attn_kready[kGroups];  // ATTN: the group's four warps decoded a slot's keys (the issue thread runs QK)
  uint64_t attn_pready[kGroups];  // ATTN: the group's four warps wrote a slot's P image (the issue thread runs PV)
  uint64_t attn_gmax[kGroups];    // ATTN: the group's four warps stored a slot's partial maxima (one phase per slot)
  uint64_t attn_full[kTopK];   // ATTN: the row's K / V page j landed (producer's transaction count; one phase)
  uint64_t attn_freed[kTopK];  // ATTN: page j decoded by its group, its buffer free (one release; one phase)
};

// ---- per-stage shared memory (dynamic: the 1024-aligned ring, then the scratch; a stage without a ring starts its
// scratch at the aligned base) ----
namespace stage {
constexpr uint32_t kAlignSlack = 1024;
constexpr uint32_t kProjSmem = kAlignSlack + kRingBytes + kProjScratchBytes;
constexpr uint32_t kScoreSmem = kAlignSlack + kRingBytes + kScoreScratchEnd;
constexpr uint32_t kTopkScratchEnd = score::kTopkTable + kMaxPages * 4;  // (topk::Scratch, ids, the row's page table)
constexpr uint32_t kTopkSmem = kAlignSlack + kTopkScratchEnd;
constexpr uint32_t kAttnSmem = kAlignSlack + kRingBytes + attn::kGScratchEnd;
constexpr uint32_t kOprojSmem = kDynamicSmemAlloc;  // (the mega's layout: staging, exchange buffers, pair atoms, Wo atoms)
constexpr uint32_t kFinalSmem = 16 + oproj::kFinalScratchBytes;  // (final_token's warp sums and gammas, 16-aligned)
static_assert(kProjScratchBytes <= kScratchBytes && kScoreScratchEnd <= kScratchBytes &&
                  attn::kGScratchEnd <= kScratchBytes && kTopkScratchEnd <= kScratchBytes,
              "every stage's scratch lies inside the mega layout");
// Grids (mega CTA ids): NORM kNormCtaBase + i, PROJ i, FIN fin_stage_cta(i), SCORE i, TOPK / ATTN i (row CTAs), OPROJ
// oproj_stage_cta(i), FINAL final_stage_cta(token).
constexpr int kNormGrid = kNormCtas;
constexpr int kProjGrid = kProjItems;
constexpr int kFinGrid = kFinStageCtas;
constexpr int kScoreGrid = kGrid;
constexpr int kRowGrid = kTokens;
constexpr int kOprojGrid = kOprojStageCtas;
constexpr int kFinalGrid = kTokens;
// Block sizes: FIN 18 warps (16 workers + a row CTA's K and V warps), SCORE 18 warps (16 workers, issue, producer).
constexpr int kFinThreads = kWorkerThreads + 64;
constexpr int kScoreThreads = kBlock - 32;
static_assert(kScoreThreads == (kProducerWarp + 1) * 32 && kFinThreads == (kWorkerWarps + 2) * 32, "warp roles fit");
// Diagnostic trace ids of the stages' dependency points (thread 0's or the first waiter's griddepcontrol.wait returned):
// 22 PROJ, 23 FIN, 24 SCORE (active CTAs), 25 TOPK, 26 ATTN, 27 OPROJ, 28 FINAL; the mega's ids keep their stamps.
// (Reported by ring_trace: the ATTN / OPROJ / FINAL waits on ids 2 / 20 / 18, otherwise unused by those rows' stages.)
// The front: PROJ's producer wait on id 11 (rows 0 .. kProjItems - 1), every FIN CTA's end on id 12, the SCORE wait of
// the CTAs past the rows on id 10 (rows kTokens .. kGrid - 1; TOPK's end on the row CTAs' id 10).
constexpr int kTraceProjWait = 11, kTraceFinWait = 23, kTraceFinEnd = 12, kTraceScoreWait = 10, kTraceTopkWait = 25,
              kTraceAttnWait = 2, kTraceOprojWait = 20, kTraceFinalWait = 18;
}  // namespace stage

__device__ __forceinline__ uint8_t *aligned_smem(uint8_t *dyn) {
  return dyn + ((1024u - (smem_u32(dyn) & 1023u)) & 1023u);
}
// The trace row of this CTA (the mega CTA id), set before the stage's setup barrier (diagnostic binary only).
template <bool kDiag>
__device__ __forceinline__ void set_trace_row(int cta, int tid) {
  if constexpr (kDiag) {
    if (tid == 0) {
      s_trace_row = cta;
      s_trace_entry = globaltimer();  // (trace_add's durations: from this stage CTA's entry)
    }
  }
}
// The call epoch word (arena::kCallEpoch): advanced by the NORM stage, read by the later stages after their wait.
__device__ __forceinline__ uint64_t *call_epoch_word(const Params &p) {
  return reinterpret_cast<uint64_t *>(p.arena + arena::kCallEpoch);
}

// ---- PROJ producer (the producer lane): the item's weight scale atoms and its weight blocks (an 8-block item's blocks
// 4..7 first, as the mega), at the CTA's entry before the setup barrier (produce_proj_weights; weights: no stage of the
// call writes them); then, after the setup barrier and griddepcontrol.wait (the NORM stage's activation,
// produce_proj_act), box 0 of the activation with every scale atom, and an 8-block item's box 1 into ring slots 2..3
// once its weight blocks 4..7 moved to tensor memory (box_free). ----
template <bool kDiag>
__device__ __forceinline__ void produce_proj_weights(const Params &p, const Deadline<kDiag> &dl, const Ring &ring,
                                                     SharedControl &ctl, uint32_t scratch_u32, const ProjItem &it) {
  const uint64_t policy = l2_evict_first();
  const uint32_t tile_sf_bytes = uint32_t(it.blocks) * kSfAtomBytes;
  // K block of the item's i-th weight slot: blocks 4..7 first for an 8-block item.
  auto slot_block = [&](int i) { return it.blocks > kXqBoxBlocks ? (i + kXqBoxBlocks) % it.blocks : i; };
  mbar_arrive_expect_tx(smem_u32(&ctl.sfa_full), uint32_t(it.tiles) * tile_sf_bytes);
  for (int t = 0; t < it.tiles; ++t)
    bulk_g2s(scratch_u32 + kWeightScale + uint32_t(t) * uint32_t(kMaxItemBlocks) * kSfAtomBytes,
             p.proj_sf + (size_t(it.head + t) * kHiddenBlocks + it.block0) * kSfAtomBytes, tile_sf_bytes,
             smem_u32(&ctl.sfa_full), policy);
  for (int t = 0; t < it.tiles; ++t)
    for (int i = 0; i < it.blocks; i += kBlocksPerSlot) {
      const int b = slot_block(i);
      const uint32_t item = uint32_t((t * it.blocks + b) / kBlocksPerSlot);
      const uint32_t slot = ring_reserve<kDiag>(p, dl, ring, item);
      ring_expect(ring, item, kSlotBytes);
      tma_load_3d(slot, &p.tm_proj, 0, (it.head + t) * kTileM, it.block0 + b, ring.full_bar(item), policy);
    }
}
// The producer lane after the setup barrier: the NORM stage's MXFP8 activation (arena kXq, kXqAtoms) after the wait.
template <bool kDiag>
__device__ __forceinline__ void produce_proj_act(const Params &p, const Deadline<kDiag> &dl, const Ring &ring,
                                                 SharedControl &ctl, uint32_t scratch_u32, const ProjItem &it) {
  pdl_wait();
  pdl_trigger();
  trace<kDiag>(p, stage::kTraceProjWait, 0);
  fence_proxy_async_global();
  const uint64_t keep = l2_evict_last();  // every head tile reads the same activation blocks
  const uint32_t act = smem_u32(&ctl.act_full[0]);
  mbar_arrive_expect_tx(act, uint32_t(kXqBoxBlocks * kTokens * 128) + uint32_t(it.blocks) * kSfAtomBytes);
  tma_load_3d(scratch_u32 + kActImage, &p.tm_xq, 0, 0, it.block0, act, keep);
  bulk_g2s(scratch_u32 + kActScale, p.arena + arena::kXqAtoms + size_t(it.block0) * kSfAtomBytes,
           uint32_t(it.blocks) * kSfAtomBytes, act, keep);
  // An 8-block item: box 1 (blocks 4..7) into ring slots 2..3 once its weight blocks 4..7 moved to tensor memory.
  if (it.blocks > kXqBoxBlocks) {
    mbar_wait<kDiag>(p, dl, 0x31au, smem_u32(&ctl.box_free), 0u);
    const uint32_t act1 = smem_u32(&ctl.act_full[1]);
    mbar_arrive_expect_tx(act1, uint32_t(kXqBoxBlocks * kTokens * 128));
    tma_load_3d(ring.base + 2u * kSlotBytes, &p.tm_xq, 0, 0, it.block0 + kXqBoxBlocks, act1, keep);
  }
}

// ======================================= NORM (first stage) =======================================
// One task (B = 13: one token, else two tokens) per CTA (mega CTAs kNormCtaBase ..): RMS + MXFP8 activation into the
// arena. It also advances the kGrid multi-token mailbox generation words (each once per call: the mega and non-mega
// modules may alternate on one TP context; the OPROJ and FINAL stages of the call read them) and the call epoch (CTA 0).
// Launched without the PDL attribute: it starts once the stream's previous work (the previous call) is complete.
template <bool kDiag>
__global__ __launch_bounds__(kWorkerThreads, 1) void stage_norm(const __grid_constant__ Params p) {
  __shared__ __align__(16) uint8_t scratch[64];
  __shared__ volatile uint32_t loads_done;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int cta = kNormCtaBase + int(blockIdx.x), c = cta - kNormCtaBase;
  const bool run_proj = !kDiag || (p.phase_mask & kPhProj) != 0;
  const bool mt_calls = !kDiag || (p.phase_mask & (kPhOproj | kPhFinal)) != 0;
  set_trace_row<kDiag>(cta, tid);
  proj::NormLoads norm_in;
  if (run_proj) proj::norm_load(p, c, tid, norm_in);
  if (tid == 0) loads_done = 0u;
  pdl_wait();  // (no programmatic predecessor: returns at once)
  if (tid == 0) pdl_trigger();
  // Mailbox generations: CTA i advances words i, i + kNormCtas, .. (each word once per call); CTA 0 the call epoch. The
  // words' loads are issued here, their stores follow the task (the loads' latency overlaps NORM).
  constexpr int kWordsPerCta = (kGrid + kNormCtas - 1) / kNormCtas;
  const int w = int(blockIdx.x) + tid * kNormCtas;
  const bool mt_word = mt_calls && tid < kWordsPerCta && w < kGrid;
  uint32_t calls = 0u;
  if (mt_word) calls = ld_relaxed_u32(oproj::mt_epoch_word(p, w));
  const bool epoch_thread = blockIdx.x == 0 && tid == kWorkerThreads - 1;
  uint64_t prev_epoch = 0ull;
  if (epoch_thread) prev_epoch = ld_relaxed_u64(call_epoch_word(p));
  __syncthreads();  // (loads_done, the trace row)
  trace<kDiag>(p, 0, tid);
  if (run_proj) proj::norm_slice(p, scratch, c, tid, warp, lane, norm_in, &loads_done);
  if (mt_word) *oproj::mt_epoch_word(p, w) = calls + 1u;
  if (epoch_thread) *call_epoch_word(p) = prev_epoch + 1ull;
}

// ======================================= PROJ =======================================
// One (head tile, K split) item per CTA 0 .. kProjItems - 1: the weights into the ring before the wait, the activation
// after it; the accumulators as untagged FP32 partials (arena kPartRec, read by the FIN stage).
template <bool kDiag>
__global__ __launch_bounds__(kBlock, 1) void stage_proj(const __grid_constant__ Params p) {
  extern __shared__ uint8_t dyn_smem[];
  __shared__ __align__(16) SharedControl ctl;
  uint8_t *ring_mem = aligned_smem(dyn_smem);
  const uint32_t scratch_u32 = smem_u32(ring_mem + kRingBytes);
  const int cta = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const bool run_proj = !kDiag || (p.phase_mask & kPhProj) != 0;
  const ProjItem it = proj_item(cta);
  set_trace_row<kDiag>(cta, tid);
  Deadline<kDiag> dl;
  dl.start(p);
  const Ring ring = make_ring(ring_mem, ctl.bars);
  if (warp == kProducerWarp && elect_one()) {  // (one elected lane: its copies need no per-copy ELECT loop)
    ring_init(ctl.bars, true);
    mbar_init(smem_u32(&ctl.sfa_full), 1);
    mbar_init(smem_u32(&ctl.act_full[0]), 1);
    mbar_init(smem_u32(&ctl.act_full[1]), 1);
    mbar_init(smem_u32(&ctl.box_free), 1);
    for (int j = 0; j < kMaxProjParts; ++j) mbar_init(smem_u32(&ctl.acc_part[j]), 1);
    mbar_fence_init();
    prefetch_tensormap(&p.tm_proj);
    prefetch_tensormap(&p.tm_xq);
    // The item's weight scale atoms and weight blocks at the CTA's entry, before the setup barrier (the cold weight
    // stream is the stage's long pole; this thread initialized every barrier these copies complete on; the other threads
    // read them only after the setup barrier). No stage of the call writes the weights.
    if (run_proj) produce_proj_weights<kDiag>(p, dl, ring, ctl, scratch_u32, it);
  }
  if (warp == kMmaWarp) tmem_alloc(smem_u32(&ctl.tmem_base), kTmemCols);
  tc_fence_before();
  cta_sync();
  tc_fence_after();
  const uint32_t tmem = ctl.tmem_base;
  if (warp == kProducerWarp) {
    if (elect_one()) {
      if (run_proj) {
        produce_proj_act<kDiag>(p, dl, ring, ctl, scratch_u32, it);
      } else {
        pdl_wait();
        pdl_trigger();
      }
    }
    __syncwarp();
  } else if (warp == kMmaWarp2) {
    // (no PROJ role) The SCORE stage's first KI pages into L2 once NORM completed (inputs: history pages only; their
    // page-table entries are looked up before the wait, so the prefetches leave the moment it returns).
    if (!kDiag || (p.phase_mask & kPhScore) != 0) {
      if (lane < kBatch) ctl.kv[lane] = __ldg(p.kv_len + lane);
      __syncwarp();
      int warm[score::kWarmScoreCtas];
      score::warm_score_resolve(p, ctl.kv, cta, lane, warm);
      pdl_wait();
      score::warm_score_issue(p, warm);
    }
    __syncwarp();
  } else if (warp < kWorkerWarps && run_proj) {
    proj::run_proj_parts<kDiag>(p, dl, ring, tmem, scratch_u32, it, smem_u32(&ctl.act_full[0]), smem_u32(&ctl.sfa_full),
                                smem_u32(&ctl.acc_part[0]), 0u, kWeightScale, smem_u32(&ctl.box_free), warp, lane);
    trace<kDiag>(p, 3, tid);  // diagnostics: the item's products complete (thread 0)
    proj::store_partials(p, tmem, it, warp, lane);
    trace<kDiag>(p, 4, tid);  // diagnostics: thread 0's partials stored
  }
  // Every tensor-memory access of the CTA is complete before the allocating warp frees it.
  tc_fence_before();
  cta_sync();
  if (warp == kMmaWarp) {
    tc_fence_after();
    tmem_free(tmem, kTmemCols);
  }
}

// ======================================= FIN =======================================
// The head finishers: the row CTAs' 16 Q heads of their own token (proj::finish_row_q: E4M3 q_out and the arena copy kQ8,
// the ATTN stage's Q tile) and the request-pair finishers (QI then K, KI then V: QI records, NVFP4 cache rows). Inputs
// (gammas, positions, RoPE rows, slots) before the wait; the partials (the PROJ stage's) after it, in each thread
// (proj::load_sum_partials), then the 14..16-request partials discard.
template <bool kDiag>
// (kFinThreads = 576 threads at most 48 registers: a FIN CTA (576 x 48) and a SCORE CTA (576 x 64, its ring and
// scratch) fit one SM together, so the SCORE stage's CTAs become resident during FIN and run their prologue (page list,
// first KI pages) there.)
__global__ __maxnreg__(48) void stage_fin(const __grid_constant__ Params p) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int cta = fin_stage_cta(int(blockIdx.x));
  const bool run_proj = !kDiag || (p.phase_mask & kPhProj) != 0;
  Deadline<kDiag> dl;
  dl.start(p);
  set_trace_row<kDiag>(cta, tid);
  __syncthreads();  // (the trace row)
  // FIN is a light stage (no shared memory, capped registers): the SCORE stage launches at once, so its CTAs take the
  // SMs the PROJ CTAs leave and run their prologue (range, page list, first KI pages) during FIN instead of after FIN's
  // wait. (Every SCORE CTA still reads FIN's outputs only after its own griddepcontrol.wait.)
  if (tid == 0) pdl_trigger();
  if (!run_proj) {
    pdl_wait();
    return;
  }
  if (is_row_cta(cta)) {
    // Warps 0 .. 15: the token's 16 Q heads; warps 16, 17: its K and V heads (one head per warp: every FIN warp waits for
    // one round of partial loads). (The gamma and RoPE-row loads precede load_sum_partials' wait inside.)
    if (warp < kWorkerWarps) {
      proj::finish_row_q<kDiag>(p, dl, nullptr, cta, 0ull, tid);
    } else {
      // A request whose rows see at most kFinWarmPages pages: its K / V pages into L2 for the ATTN stage's copies
      // (inputs; this row's share: pages r, r + 8, .., one page per lane, every page-table load in flight at once), while
      // the PROJ stage runs. At most kTopK pages: the row selects all of them; up to kFinWarmPages: the selection's
      // pages (any 16 of them) then come from L2 instead of the HBM round trip after TOPK.
      constexpr int kFinWarmPages = 8 * kRows;
      if (warp == kWorkerWarps && lane < kFinWarmPages / kRows) {
        const int b = cta / kRows, r = cta % kRows, visible = visible_pages(__ldg(p.kv_len + b), kRows - 1);
        const int s = r + kRows * lane;
        if (visible <= kFinWarmPages && s < visible)
          score::prefetch_kv_page(p, __ldg(p.kv_indices + p.kv_table_stride * b + s));
      }
      __syncwarp();
      proj::finish_row_kv<kDiag>(p, dl, cta, warp == kWorkerWarps ? kHeadK : kHeadV, tid);
    }
    trace<kDiag>(p, stage::kTraceFinEnd, tid);  // diagnostics: thread 0's Q head done
    return;
  }
  // A request-pair finisher: one head (QI or KI) of the pair's tokens on worker warps 0 .. 15 (warp w: token 16 j + w).
  if (warp >= kWorkerWarps) {
    pdl_wait();  // (no work: the CTA completes after its predecessor)
    return;
  }
  const FinishTask task = finish_task(cta);
  proj::FinInputs fin;
  if (proj::fin_active(task, warp)) proj::fin_prefetch(p, task, proj::fin_token(task, warp), lane, fin);
  pdl_wait();  // the PROJ stage's partials
  if (tid == 0) pdl_trigger();
  trace<kDiag>(p, stage::kTraceFinWait, tid);
  // This call's epoch (the QI records' tag; its load overlaps the partial loads).
  const uint64_t epoch = ld_relaxed_u64(call_epoch_word(p));
  proj::idx_finish_first<kDiag>(p, dl, task, fin, epoch, uint32_t(epoch), tid);
  trace<kDiag>(p, stage::kTraceFinEnd, tid);  // diagnostics: the FIN CTA's work done (after its last worker barrier)
}


// ======================================= SCORE =======================================
// Every CTA with a SCORE range (score_work(kv, cta), a function of the request lengths only; the others wait and exit):
// the range's KI pages through the 12 KI buffers (history pages before the wait, pages that may hold this call's rows
// after the filling thread's own wait), the QI tiles from the FIN stage's records (after the workers' wait), the
// products (issue warp: groups 0, 1; producer lane: groups 2, 3) and the tagged 8 B score records (read by TOPK).
// (kScoreThreads = 576 (no second issue warp: it has no SCORE role) at most 64 registers: see stage_fin.)
__device__ __forceinline__ void score_cta_sync() { asm volatile("bar.sync 0, %0;" ::"n"(stage::kScoreThreads) : "memory"); }
template <bool kDiag>
__global__ __maxnreg__(64) void stage_score(const __grid_constant__ Params p) {
  extern __shared__ uint8_t dyn_smem[];
  __shared__ __align__(16) SharedControl ctl;
  uint8_t *ring_mem = aligned_smem(dyn_smem);
  uint8_t *scratch = ring_mem + kRingBytes;
  const uint32_t scratch_u32 = smem_u32(scratch);
  const int cta = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const bool run_score = !kDiag || (p.phase_mask & kPhScore) != 0;
  const bool run_topk = !kDiag || (p.phase_mask & kPhTopk) != 0;
  int *score_pages = reinterpret_cast<int *>(scratch + kScorePages);
  set_trace_row<kDiag>(cta, tid);
  if (warp == kMmaWarp) {
    // The request lengths and this CTA's SCORE range (the mega issue warp's entry work).
    if (lane < kBatch) ctl.kv[lane] = __ldg(p.kv_len + lane);
    __syncwarp();
    if (lane == 0) score_work(ctl.kv, cta, &ctl.score);
  }
  if (tid == kProducerWarp * 32) {
    ring_init(ctl.bars, true);
    mbar_init(smem_u32(&ctl.pages_ready), 32);
    for (int s = 0; s < kKiBufs; ++s) mbar_init(smem_u32(&ctl.ki_full[s]), 1);
    mbar_init(smem_u32(&ctl.side_free), 1);
    for (int g = 0; g < kGroups * kScoreStages; ++g) {
      mbar_init(smem_u32(&ctl.dq_ready[g]), kGroupWarps);
      mbar_init(smem_u32(&ctl.mma_done[g]), 1);
    }
    mbar_fence_init();
    prefetch_tensormap(&p.tm_ki);
  }
  score_cta_sync();
  trace_add<kDiag>(p, 16, tid, 0ull);  // diagnostics: the SCORE CTA's entry (resident)
  // griddepcontrol.launch_dependents at once: the ATTN stage's CTAs cannot share an SM with a SCORE CTA, so launched
  // while FIN runs they only wait for the SMs, each taking one as its SCORE CTA exits; after a short or idle SCORE stage
  // (no history pages to score) the ATTN grid's launch is then off the chain. (The trigger completes once every SCORE CTA
  // issued it, so every SCORE CTA is resident by then.)
  if (tid == 0) pdl_trigger();
  if (!run_score || ctl.score.items == 0) {
    // No SCORE range: this CTA only completes after the FIN stage (the chain's order), then exits.
    pdl_wait();
    return;
  }
  if (warp == kMmaWarp) tmem_alloc(smem_u32(&ctl.tmem_base), kTmemCols);
  tc_fence_before();
  score_cta_sync();
  tc_fence_after();
  const uint32_t tmem = ctl.tmem_base;
  Deadline<kDiag> dl;
  dl.start(p);
  const Ring ring = make_ring(ring_mem, ctl.bars);
  const score::KiRing ki{smem_u32(ring_mem), scratch_u32 + kKiSide, smem_u32(&ctl.ki_full[0])};
  if (warp == kProducerWarp) {
    // (One elected lane of the converged warp: inside a lane == 0 region every TMA and tensor-core issue takes an
    // ELECT + BRA.U.ANY retry loop.)
    if (elect_one()) {
      mbar_wait<kDiag>(p, dl, 0x749u, smem_u32(&ctl.pages_ready), 0u);
      score::produce_score<kDiag>(p, dl, ring, ki, ctl.score, ctl.kv, score_pages, 0u, smem_u32(&ctl.side_free), 0ull);
      // Then the products of worker groups 2 and 3 (the issue thread serves groups 0 and 1).
      score::issue_score<kDiag>(p, dl, tmem, scratch_u32, ctl.score, smem_u32(&ctl.dq_ready[0]),
                                smem_u32(&ctl.mma_done[0]), 2);
    }
    __syncwarp();
  } else if (warp == kMmaWarp) {
    // The range's physical KI pages (page table: an input): every entry of the lane in flight at once, then the lane's
    // arrival.
    {
      const ScoreWork &w = ctl.score;
      for (int s = 0; s < w.segs; ++s)
        for (int j = lane; j < w.seg[s].count; j += 32)
          cp_async_4(smem_u32(score_pages + w.seg[s].local + j),
                     p.indexer_table + p.indexer_table_stride * w.seg[s].request + w.seg[s].first + j);
      cp_async_wait_all();
    }
    mbar_arrive(smem_u32(&ctl.pages_ready));
    if (elect_one()) {
      // TOPK CTAs (14..16 requests): the row's page-table entries into L2 near the end of this CTA's SCORE range (TOPK
      // copies it into shared memory during its selection), as the mega.
      const void *pt = nullptr;
      uint32_t pt_bytes = 0u;
      if (kBatch != 13 && run_topk && is_topk_cta(cta)) {
        const int row = topk_cta_row(cta), b = row / kRows;
        const uintptr_t first = reinterpret_cast<uintptr_t>(p.kv_indices + p.kv_table_stride * b);
        const uintptr_t lo = (first + 15) & ~uintptr_t(15);
        const uintptr_t hi = (first + uintptr_t(visible_pages(ctl.kv[b], row % kRows)) * 4) & ~uintptr_t(15);
        if (hi > lo) {
          pt = reinterpret_cast<const void *>(lo);
          pt_bytes = uint32_t(hi - lo);
        }
      }
      score::issue_score<kDiag>(p, dl, tmem, scratch_u32, ctl.score, smem_u32(&ctl.dq_ready[0]),
                                smem_u32(&ctl.mma_done[0]), 0, pt, pt_bytes);
    }
    __syncwarp();
  } else if (warp < kWorkerWarps) {  // (the CTA has no second issue warp)
    pdl_wait();  // the FIN stage's QI records (and KI rows: the refill thread's pages that may hold this call's rows)
    if (cta >= kTokens) trace<kDiag>(p, stage::kTraceScoreWait, tid);
    const uint64_t epoch = ld_relaxed_u64(call_epoch_word(p));  // (the score records' tag)
    const uint4 qi_rec = score::qi_rec_load(p, ctl.score, tid);
    mbar_wait<kDiag>(p, dl, 0x74au, smem_u32(&ctl.pages_ready), 0u);  // the refills read the page list
    // The QI tiles are staged inside, once the group's first page is decoded (its decode overlaps the records' loads).
    score::score_group<kDiag>(p, dl, ki, scratch, tmem, ctl.score, ctl.kv, score_pages, smem_u32(&ctl.dq_ready[0]),
                              smem_u32(&ctl.mma_done[0]), epoch, uint32_t(epoch), warp / kGroupWarps, warp % kGroupWarps,
                              lane, [&]() {
                                score::stage_qi_tiles<kDiag>(p, dl, scratch, ctl.score, uint32_t(epoch), tid, qi_rec);
                                trace<kDiag>(p, 17, tid);  // diagnostics: the QI tiles staged
                              });
    trace<kDiag>(p, 9, tid);
  }
  tc_fence_before();
  score_cta_sync();
  if (warp == kMmaWarp) {
    tc_fence_after();
    tmem_free(tmem, kTmemCols);
  }
}

// ======================================= TOPK + ATTN + COMBINE =======================================
// Row CTAs 0 .. kTokens - 1 (row r on CTA r): the row's exact TopK selection over the SCORE stage's records (read after
// the wait) into this CTA's shared memory, kv_block_indexes, then the row's selected K / V pages through the 7 page
// buffers (single-use barriers per page), QK / softmax / PV per slot on the four worker groups (products issued by the
// issue warp for groups 0, 1 and the second issue warp for groups 2, 3; O^T in tensor memory), then the merge in split
// order into o_out / o_sf_out and the request pair's B-scale atoms (arena kOPairSf, read by the OPROJ stage). TOPK, ATTN
// and COMBINE are one stage: the selection is made on this CTA and consumed by this CTA only (the mega's shared-memory
// hand-off), the split partials live in this CTA's tensor memory. The Q tile: the FIN stage's arena copy kQ8. A row that
// sees at most kTopK pages selects all of them: its producer copies the history pages from the page table before the
// wait; pages that may hold this call's rows are copied after the producer's own wait. Otherwise the TOPK thread that
// places a first-round slot holding no row of this call copies its page right after the selection (the mega's early
// copies), the producer the rest.
template <bool kDiag>
__global__ __launch_bounds__(kBlock, 1) void stage_attn(const __grid_constant__ Params p) {
  extern __shared__ uint8_t dyn_smem[];
  __shared__ __align__(16) SharedControl ctl;
  uint8_t *ring_mem = aligned_smem(dyn_smem);
  uint8_t *scratch = ring_mem + kRingBytes;
  const uint32_t scratch_u32 = smem_u32(scratch);
  const int cta = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const bool run_topk = !kDiag || (p.phase_mask & kPhTopk) != 0;
  const bool run_attn = run_topk && (!kDiag || (p.phase_mask & kPhAttn) != 0);
  const bool run_oproj = !kDiag || (p.phase_mask & kPhOproj) != 0;
  const int row = cta, b = row / kRows, r = row % kRows;
  // The row's request length (an input) from the entry: its L2 round trip overlaps the setup instead of following the
  // tensor-memory allocation on the setup barrier's path (the CTA becomes resident only as its SM's SCORE CTA exits).
  const int kv_in = __ldg(p.kv_len + b);
  set_trace_row<kDiag>(cta, tid);
  if (tid == kProducerWarp * 32) {
    for (int g = 0; g < kGroups; ++g) {
      mbar_init(smem_u32(&ctl.attn_gqk[g]), 1);
      mbar_init(smem_u32(&ctl.attn_gpv[g]), 1);
      mbar_init(smem_u32(&ctl.attn_kready[g]), kGroupWarps);
      mbar_init(smem_u32(&ctl.attn_pready[g]), kGroupWarps);
      mbar_init(smem_u32(&ctl.attn_gmax[g]), kGroupWarps);
    }
    mbar_init(smem_u32(&ctl.topk_done), kTopK);  // one arrival per slot (topk_row's slot threads)
    for (int j = 0; j < kTopK; ++j) {
      mbar_init(smem_u32(&ctl.attn_full[j]), 1);
      mbar_init(smem_u32(&ctl.attn_freed[j]), kGroupWarps);  // one release per warp of the decoding group
    }
    mbar_fence_init();
    prefetch_tensormap(&p.tm_k);
  }
  if (warp == kMmaWarp) tmem_alloc(smem_u32(&ctl.tmem_base), kTmemCols);
  tc_fence_before();
  cta_sync();
  tc_fence_after();
  // (diagnostics: id 19 carries group 0's first page landing, id 16 the row's selection; see run_row_items, topk_row)
  const uint32_t tmem = ctl.tmem_base;
  Deadline<kDiag> dl;
  dl.start(p);
  const Ring ring = make_ring(ring_mem, ctl.bars);
  const attn::AttnBufs abufs{smem_u32(ring_mem), smem_u32(&ctl.attn_full[0]), smem_u32(&ctl.attn_freed[0])};
  const int kv = kv_in, visible = visible_pages(kv, r);
  const bool known = visible <= kTopK;
  // The row's selected pages (min(visible, kTopK)), from the selection in shared memory (after topk_done).
  auto attn_slots = [&]() {
    int n = 0;
    for (int s = 0; s < kTopK; ++s) n += ctl.topk_logical[s] >= 0 ? 1 : 0;
    return n;
  };
  if (warp == kProducerWarp) {
    // (elect_one, not lane == 0: the compiler then issues each TMA / bulk copy without a per-copy ELECT waterfall.)
    if (elect_one()) {
      if (run_attn) {
        if (known) {
          // The row's selection is pages 0 .. visible - 1 (TOPK selects the same): the history pages from the page
          // table at once (inputs), a page that may hold this call's rows after this thread's wait (inside).
          attn::produce_row_pages<kDiag>(p, dl, abufs, kv, nullptr, nullptr, visible, 0ull, b);
        } else {
          // The CTA's own selection (warp 0 of TOPK copied the first-round pages holding no row of this call).
          mbar_wait<kDiag>(p, dl, 0x742u, smem_u32(&ctl.topk_done), 0u);
          attn::produce_row_pages<kDiag>(p, dl, abufs, kv, ctl.topk_logical, ctl.topk_phys, kTopK, 0ull, -1, true);
        }
        // The item's Wo blocks and scale atoms into L2 once every ATTN page of the row is in flight (the OPROJ stage's
        // ring copies of the Wo blocks then hit L2), as the mega.
        // Non-mega: row CTA r takes OPROJ stage CTA r's item (rows 0 .. kOprojItems - 1: every item once).
        for (int i = row; i < kOprojItems; i += kTokens)
          if (run_oproj) oproj::prefetch_wo(p, oproj_item(oproj_stage_cta(i)));
      }
      pdl_wait();  // (this CTA completes after its predecessor; at once when waited above)
    }
    __syncwarp();
  } else if (warp == kMmaWarp) {
    // The row's page-table lines into L2 (an input) for TOPK's copy during the selection.
    if (lane == 1 && run_topk && !known) {
      const uintptr_t first = reinterpret_cast<uintptr_t>(p.kv_indices + p.kv_table_stride * b);
      const uintptr_t lo = (first + 15) & ~uintptr_t(15);
      const uintptr_t hi = (first + uintptr_t(visible) * 4) & ~uintptr_t(15);
      if (hi > lo) prefetch_l2(reinterpret_cast<const void *>(lo), uint32_t(hi - lo));
    }
    __syncwarp();
    if (run_attn && elect_one()) {
      constexpr int kWarmPages = kBatch == 13 ? 64 : kTopK;
      if (known) {
        // A row that sees at most kTopK pages: its pages beyond the first buffer round into L2 ahead of the producer's
        // copies.
        for (int s = attn::kAttnBufs; s < visible; ++s)
          score::prefetch_kv_page(p, __ldg(p.kv_indices + p.kv_table_stride * b + s));
      } else if (visible <= kWarmPages) {
        // 13 requests: a short request (17 .. 64 pages) has this row's share of its K / V pages (pages r, r + 8, ..)
        // warmed into L2 while TOPK runs (the mega's kWarmPages).
        for (int s = r; s < visible; s += kRows)
          score::prefetch_kv_page(p, __ldg(p.kv_indices + p.kv_table_stride * b + s));
      }
      // Then the row's QK / PV products of groups 0, 1 (the selection is in shared memory once topk_done completed); a
      // row selecting among more than kWarmPages pages has its selected pages beyond the first buffer round prefetched
      // into L2 in the issue loop's idle sweeps.
      mbar_wait<kDiag>(p, dl, 0x747u, smem_u32(&ctl.topk_done), 0u);
      attn::issue_row_mma<kDiag>(p, dl, tmem, scratch_u32, attn_slots(), smem_u32(&ctl.attn_kready[0]),
                                 smem_u32(&ctl.attn_pready[0]), smem_u32(&ctl.attn_gqk[0]), smem_u32(&ctl.attn_gpv[0]),
                                 ctl.topk_phys + attn::kAttnBufs, visible > kWarmPages ? kTopK - attn::kAttnBufs : 0, 0);
    }
    __syncwarp();
  } else if (warp == kMmaWarp2) {
    // The second issue thread: the row's products of worker groups 2, 3.
    if (run_attn && elect_one()) {
      mbar_wait<kDiag>(p, dl, 0x74eu, smem_u32(&ctl.topk_done), 0u);
      attn::issue_row_mma<kDiag>(p, dl, tmem, scratch_u32, attn_slots(), smem_u32(&ctl.attn_kready[0]),
                                 smem_u32(&ctl.attn_pready[0]), smem_u32(&ctl.attn_gqk[0]), smem_u32(&ctl.attn_gpv[0]),
                                 nullptr, 0, 2);
    }
    __syncwarp();
  } else {
    // The row's page table into shared memory (an input) before the wait. A row ranking more than 512 pages (the W = 2
    // .. 16 threshold selection paths) then runs its selection path over no pages (no record read; its instructions
    // into the SM's instruction cache ahead of the real selection): the long SCORE stream ends unevenly, so its CTAs are
    // resident early. The direct and W = 1 paths of shorter rows stay unwarmed: their warm-up would outlast the slack
    // before the wait.
    if (run_topk) {
      score::topk_table_copy(p, scratch, row, kv, tid);
      if (visible - 1 > topk::kSelThreads)
        topk::select_warm(visible, *reinterpret_cast<topk::Scratch *>(scratch + score::kTopkScratch));
    }
    pdl_wait();  // the SCORE stage's records (and, transitively, the FIN stage's Q heads kQ8)
    // (griddepcontrol.launch_dependents: when a worker group starts its last slot, run_row_items; without ATTN at once)
    if (tid == 0 && !run_attn) pdl_trigger();
    trace<kDiag>(p, stage::kTraceAttnWait, tid);
    // The row's Q pieces (the FIN stage's kQ8) in flight during TOPK.
    uint4 qv = make_uint4(0u, 0u, 0u, 0u);
    if (run_attn) qv = attn::load_row_q(p, row, tid);
    if (run_topk) {
      // The exact selection (the records are complete: read once, no tag poll), kv_block_indexes, the selection in
      // shared memory; then one elected lane of warp 0 (the slot threads' warp: their selection entries are visible to it
      // after its __syncwarp) copies each worker group's first page when it holds no row of this call (early_page).
      const bool early = run_attn && !known;
      score::topk_row<kDiag>(p, scratch, row, kv, 0u, tid, ctl.topk_logical, ctl.topk_phys, smem_u32(&ctl.topk_done),
                             [&](int, int, int) {}, true);
      if (early && warp == 0) {
        __syncwarp();
        if (elect_one()) {
#pragma unroll 1
          for (int s = 0; s < kGroups; ++s) {
            const int logical = ctl.topk_logical[s];
            if (attn::early_page(s, logical, kv)) attn::copy_row_page(p, abufs, s, ctl.topk_phys[s]);
          }
        }
        __syncwarp();
      }
      trace<kDiag>(p, 10, tid);
    }
    if (run_attn) {
      worker_sync();  // the selection is in shared memory; the TopK scratch may be reused
      const int slots = attn_slots();
      attn::store_row_q(scratch, qv, tid);
      const int g = warp / kGroupWarps;
      attn::run_row_items<kDiag>(p, dl, ring, scratch, tmem, ctl.topk_logical, slots, kv, r, abufs,
                                 smem_u32(&ctl.attn_gqk[g]), smem_u32(&ctl.attn_gpv[g]), smem_u32(&ctl.attn_kready[g]),
                                 smem_u32(&ctl.attn_pready[g]), smem_u32(&ctl.attn_gmax[g]), g, warp % kGroupWarps,
                                 lane, true);
      if (attn::kMergeOverlap && slots == kTopK) {
        // Every slot's softmax partials are written and every group's PV products but its last are waited: splits 0..7
        // are read and accumulated, and the merge's weights formed, while the groups' last PV products run.
        tc_fence_before();
        worker_sync();
        attn::merge_row_early<kDiag>(p, dl, scratch, tmem, row, tid, warp, lane, smem_u32(&ctl.attn_gpv[g]), g, 0u);
      } else {
        if constexpr (attn::kMergeOverlap) {
          worker_sync();
          attn::merge_weights(p, scratch, slots, tid);
          attn::merge_wait_last_pv<kDiag>(p, dl, smem_u32(&ctl.attn_gpv[g]), slots, g);
        }
        tc_fence_before();
        worker_sync();  // every PV product is complete (each group waited its own) and the (m, l) are written
        tc_fence_after();
        attn::merge_row<kDiag>(p, scratch, tmem, row, slots, tid, warp, lane, 0u);
      }
      trace<kDiag>(p, 21, tid);  // diagnostics: the row's splits merged (o_out written)
      tc_fence_before();  // the merge's tensor-memory reads precede the deallocation
      worker_sync();
    }
  }
  tc_fence_before();
  cta_sync();
  trace<kDiag>(p, 12, tid);  // diagnostics: the ATTN CTA's exit (every warp done)
  if (warp == kMmaWarp) {
    tc_fence_after();
    tmem_free(tmem, kTmemCols);
  }
}

// ======================================= OPROJ =======================================
// The OPROJ set (oproj_stage_cta(i): the first rows and the CTAs past the rows; cluster pair = the two K splits of a Wo
// tile): the Wo item's blocks into the ring and its scale atoms before the wait (weights), the issue thread's tensor-core
// copies of the Wo blocks into tensor memory, then after the wait (the ATTN stage's o_out, o_sf_out, kOPairSf) every
// request pair's O image (queued in pair order), the per-pair (or batched) products, the DSMEM split exchange and the
// multimem publish (generation = this call's count of the CTA's mailbox word, advanced by the NORM stage).
template <bool kDiag>
__global__ __launch_bounds__(kBlock, 1) void stage_oproj(const __grid_constant__ Params p) {
  extern __shared__ uint8_t dyn_smem[];
  __shared__ __align__(16) SharedControl ctl;
  uint8_t *ring_mem = aligned_smem(dyn_smem);
  uint8_t *scratch = ring_mem + kRingBytes;
  const uint32_t scratch_u32 = smem_u32(scratch);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int cta = oproj_stage_cta(int(blockIdx.x));
  const bool run_oproj = !kDiag || (p.phase_mask & kPhOproj) != 0;
  const ProjItem oit = oproj_item(cta);
  set_trace_row<kDiag>(cta, tid);
  Deadline<kDiag> dl;
  dl.start(p);
  const Ring ring = make_ring(ring_mem, ctl.bars);
  if (warp == kMmaWarp2) {
    // The item's weights (Wo blocks into the ring, their scale atoms) at the CTA's entry, before the setup barrier and the
    // stage's wait: this thread initializes the barriers its copies complete on (the ring's, o_sfa_full; read by the
    // other threads only after the setup barrier) and issues the copies at once. (No stage of the call writes the
    // weights; a thread other than the producer lane, whose proxy fence after the wait then orders no weight copy.)
    if (elect_one()) {
      ring_init(ctl.bars, true);
      mbar_init(smem_u32(&ctl.o_sfa_full), 1);
      mbar_fence_init();
      prefetch_tensormap(&p.tm_wo);
      if (run_oproj) oproj::produce_oproj_weights<kDiag>(p, dl, ring, scratch_u32, oit, 0u, smem_u32(&ctl.o_sfa_full));
    }
    __syncwarp();
  }
  if (tid == kProducerWarp * 32) {
    for (int k = 0; k < kRingSlots; ++k) mbar_init(smem_u32(&ctl.o_wo_moved[k]), 1);
    mbar_init(smem_u32(&ctl.o_merge_done), kWorkerWarps);
    mbar_init(smem_u32(&ctl.o_sfb_rot), 1);
    mbar_init(smem_u32(&ctl.o_sfb_full), 1);
    for (int n = 0; n < 8; ++n) {
      mbar_init(smem_u32(&ctl.o_pair_full[n]), 1);
      mbar_init(smem_u32(&ctl.o_pair_mma[n]), 1);
      // The partner's 4096 bytes of pair n complete the phase (st.async complete_tx; this arrival expects them).
      mbar_init(smem_u32(&ctl.x_full[n]), 1);
      mbar_arrive_expect_tx(smem_u32(&ctl.x_full[n]), oproj::kXBufPair);
    }
    mbar_init(smem_u32(&ctl.x_ready), 1);
    mbar_fence_init();
    // The merge ran in the ATTN stage: the split columns' tensor memory is free for the issue thread at once.
    mbar_arrive_count(smem_u32(&ctl.o_merge_done), kWorkerWarps);
    prefetch_tensormap(&p.tm_o);
  }
  if (warp == kMmaWarp) tmem_alloc(smem_u32(&ctl.tmem_base), kTmemCols);
  if (tid == 0) prefetch_line(oproj::mt_epoch_word(p, cta));  // (its mailbox word's line into L2; read after the wait)
  tc_fence_before();
  cta_sync();
  tc_fence_after();
  // Every thread's cluster arrival (the barrier initialization above is released at cluster scope); the workers wait for
  // the partner's arrivals before their first distributed shared-memory access (reduce_publish_pairs), the others at
  // the end.
  asm volatile("barrier.cluster.arrive.relaxed;" ::: "memory");
  bool cluster_waited = false;
  const uint32_t tmem = ctl.tmem_base;
  trace<kDiag>(p, 1, tid);  // diagnostics: the OPROJ CTA's setup done (its SM was free)
  if (warp == kProducerWarp) {
    // The pairs' O image boxes and B-scale atoms after the wait.
    if (elect_one()) {
      if (run_oproj)
        oproj::produce_oproj<kDiag>(p, dl, ring, scratch_u32, oit, smem_u32(&ctl.o_sfb_full), smem_u32(&ctl.o_pair_full[0]), ctl.o_pair_id,
                                    smem_u32(&ctl.o_wo_moved[0]));
      else
        pdl_wait();
    }
    __syncwarp();
  } else if (warp == kMmaWarp2) {
    // (The item's weights were issued at the entry, above.) The full-token B-scale atoms rotated for chains B1 and B2
    // (once the producer's first boxes landed).
    if (run_oproj)
      oproj::rotate_pair_atoms<kDiag>(p, dl, scratch_u32, smem_u32(&ctl.o_sfb_full), smem_u32(&ctl.o_sfb_rot), lane);
    __syncwarp();
  } else if (warp == kMmaWarp) {
    // The Wo blocks from the ring into tensor memory (no ATTN products in this kernel), then the two product chains.
    if (run_oproj && elect_one()) {
      oproj::copy_wo_tmem<kDiag>(p, dl, ring, tmem, 0u, smem_u32(&ctl.o_wo_moved[0]));
      oproj::issue_oproj_pairs<kDiag>(p, dl, tmem, scratch_u32, ring.base, smem_u32(&ctl.o_sfa_full),
                                      smem_u32(&ctl.o_merge_done), smem_u32(&ctl.o_sfb_full), smem_u32(&ctl.o_pair_full[0]),
                                      smem_u32(&ctl.o_pair_mma[0]), smem_u32(&ctl.o_sfb_rot));
    }
    __syncwarp();
  } else if (warp < kWorkerWarps) {
    pdl_wait();  // (and the mailbox generation word, advanced by the NORM stage of this call)
    if (tid == 0) pdl_trigger();
    trace<kDiag>(p, stage::kTraceOprojWait, tid);
    // This call's mailbox generation (every thread's own load: used only at the publish, after the products).
    const uint32_t calls = ld_relaxed_u32(oproj::mt_epoch_word(p, cta));
    if (run_oproj) {
      oproj::reduce_publish_pairs<kDiag>(p, dl, scratch, tmem, oit, int(calls % uint32_t(mailbox::kGenerations)),
                                         smem_u32(&ctl.x_full[0]), smem_u32(&ctl.x_ready),
                                         smem_u32(&ctl.o_pair_full[0]), smem_u32(&ctl.o_pair_mma[0]), ctl.o_pair_id,
                                         warp, lane);
      cluster_waited = true;
    }
  }
  if (!cluster_waited) asm volatile("barrier.cluster.wait.acquire;" ::: "memory");
  // Every tensor-memory access of the CTA is complete before the allocating warp frees it.
  tc_fence_before();
  cta_sync();
  trace<kDiag>(p, 4, tid);  // diagnostics: the OPROJ CTA's exit (every warp done, its last publish issued)
  if (warp == kMmaWarp) {
    tc_fence_after();
    tmem_free(tmem, kTmemCols);
  }
}

// ======================================= FINAL =======================================
// One token per CTA (mega CTAs final_stage_cta(token), 12 warps): the token's inputs (residual vectors, post-norm gammas)
// before the wait, then the four ranks' mailbox units of the token (the only cross-kernel poll: the other ranks' OPROJ
// publishes, cross-GPU), the rank-ordered FP32 sum + residual, the post RMSNorm, BF16 outputs, then the local copies
// re-poisoned.
template <bool kDiag>
__global__ __launch_bounds__(oproj::kFinalThreads, 1) void stage_final(const __grid_constant__ Params p) {
  extern __shared__ uint8_t dyn_smem[];
  uint8_t *scratch = dyn_smem + ((16u - (smem_u32(dyn_smem) & 15u)) & 15u);  // (warp sums and gammas; 16-byte aligned)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int token = int(blockIdx.x), cta = final_stage_cta(token);
  const bool run_final = !kDiag || (p.phase_mask & kPhFinal) != 0;
  Deadline<kDiag> dl;
  dl.start(p);
  set_trace_row<kDiag>(cta, tid);
  if (tid == 0) prefetch_line(oproj::mt_epoch_word(p, cta));  // (its mailbox word's line into L2; read after the wait)
  // The token's inputs (layer input, gammas: no stage of the call writes them) while the OPROJ stage runs.
  uint4 res[oproj::kFinalPer];
  if (run_final) oproj::final_inputs(p, scratch, token, tid, res);
  __syncthreads();  // (the trace row; before the wait, off the call's critical path)
  pdl_wait();  // (the local OPROJ publish and the mailbox generation word of this call)
  if (tid == 0) pdl_trigger();
  trace_add<kDiag>(p, 8, tid, 0ull);  // diagnostics: the FINAL CTA's entry (resident)
  trace<kDiag>(p, stage::kTraceFinalWait, tid);
  const int stage = int(ld_relaxed_u32(oproj::mt_epoch_word(p, cta)) % uint32_t(mailbox::kGenerations));
  if (run_final) {
    oproj::final_token<kDiag>(p, dl, scratch, token, stage, tid, warp, lane, res);
    trace<kDiag>(p, 14, tid);
  }
}

}  // namespace attention_b13_16::ATTENTION_NS
