/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// The non-mega Attention call (nine to sixteen requests per call): the OPs of the persistent tensor-core mega kernel
// split into eight stage kernels chained with programmatic dependent launch (PDL), one per OP stage:
//   NORM -> PROJ -> FIN -> SCORE -> TOPK -> ATTN (+ COMBINE) -> OPROJ (+ TP4 mailbox publish) -> FINAL.
// Every dependency of the mega kernel that crossed CTAs through global memory between two OPs (XqReady, PartReady,
// the QI / Q / score records, KiReady, KvReady, OGroup) is a kernel boundary: the consumer reads after its
// griddepcontrol.wait, without counters or polls. Each stage runs the mega OP code on the CTAs of its role (blockIdx
// mapped to the mega CTA id), with the mega's warp roles (16 worker warps, the MMA / issue warp, the producer warp),
// ring pipeline, tensor-memory layout and numerics. Work that reads no predecessor output (barrier init, TMEM
// allocation, weight and history-page copies, page-table loads, L2 hints) runs before the wait; every CTA executes
// griddepcontrol.launch_dependents right after its first wait, and every CTA waits before it exits (so a stage
// completes only after its predecessor did, transitively for the whole call). The only cross-kernel poll left is
// FINAL's poll of the four ranks' TP4 mailbox units (cross-GPU).
#pragma once

#include "../collective/tc_proj.cuh"
#include "../collective/tc_oproj.cuh"

namespace attention_b9_12::ATTENTION_NS {

// The mega kernel's control block (static shared memory; each stage initializes and uses only its own barriers).
struct SharedControl {
  uint64_t bars[2 * kRingSlots];
  uint64_t sfa_full;  // the PROJ item's weight scale atoms landed (one transaction count)
  uint64_t act_full[3];  // the PROJ item's activation: [0] box 0 (4 K blocks) + its scale atoms; 8-block items: [1 + h]
                         // half h of box 1 (blocks 4 + 2 h, 5 + 2 h) + its atoms, over box 0's image blocks 2 h, 2 h + 1
  uint64_t half_free[2];  // 8-block items: the MMAs of box 0's image blocks 2 h, 2 h + 1 (and every scale copy) are done
  uint64_t acc_part[kMaxProjParts];  // the PROJ item's tile accumulators are complete (tensor-core commits)
  uint64_t wts_ready[kMaxItemTiles * kMaxItemBlocks / kBlocksPerSlot];  // PROJ: slot s's weights in tensor memory (4 warps)
  uint64_t dq_ready[kGroups * kScoreStages];  // SCORE: the group's four warps decoded a page into operand stage s
  uint64_t mma_done[kGroups * kScoreStages];  // SCORE: the group's page product is in accumulator stage s
  uint64_t work_ready;         // SCORE: the range's physical pages are in shared memory
  uint64_t qi_staged;          // the issue warp staged the SCORE range's QI tiles (proxy-fenced)
  uint64_t ki_full[kKiBufs];  // SCORE's KI page buffers (one full barrier per buffer)
  uint64_t side_free;              // SCORE: the side KI buffers may be written (non-mega: at once)
  uint64_t o_sfa_full;              // OPROJ: as sfa_full for the Wo item
  uint64_t o_acc_part[kOGroups];  // OPROJ: token group j's accumulator columns are complete (tensor-core commit)
  uint64_t o_act_full[kOParts * kOGroups];  // OPROJ: token group j's O image (8 K blocks) and its scale atoms landed
  uint64_t o_wo_moved;               // OPROJ: the Wo blocks are in tensor memory (the ring may take the O image)
  uint64_t attn_done;   // OPROJ: ATTN left tensor memory (non-mega: a separate kernel, arrived at the setup)
  uint64_t merge_done;  // ATTN: one arrival per worker warp once its split loads completed; OPROJ: arrived at the setup
  uint64_t o_xchg[kOGroups];  // OPROJ: the other K split's warps wrote this CTA's chunks of token group j
  uint64_t o_peer_free;       // OPROJ: the other CTA of the cluster released its receive buffer
  uint64_t topk_done;  // TOPK: the row's 16 selected pages are in topk_logical / topk_phys (16 arrivals); ATTN: the
                       // CTA's selection is in topk_logical / topk_phys / attn_count (one arrival)
  uint64_t epoch;
  uint32_t tmem_base;
  int topk_logical[kTopK];  // the row's selected logical pages, ascending (-1 padded: the valid slots are a prefix)
  int topk_phys[kTopK];
  int kv[kBatch];
  ScoreWork score;
  uint64_t attn_gqk[kGroups];  // ATTN: the group's QK product of a slot is in tensor memory
  uint64_t attn_gpv[kGroups];  // ATTN: the group's PV product of a slot is in tensor memory
  int mt_stage;                      // multi-token mailbox generation of this call (OPROJ publish, FINAL)
  int attn_count;  // ring items of this CTA's ATTN (its own valid slots)
  uint64_t kv_first;  // ATTN: the producer issued the copies of the first ring round of ATTN pages
  uint64_t kv_round1;  // ATTN: every worker group's first ATTN page landed (or it has none): 4 arrivals
  uint64_t attn_vfull[kRingSlots];  // ATTN: the values of the ATTN item in ring slot s landed (keys: full)
  uint64_t pair_recv;      // pair mode: the peer's partials of this CTA's heads landed (own arming + peer transactions)
  uint64_t pair_free;      // pair mode: the peer's receive buffer is armed and free (one remote arrival)
  uint64_t table_full;     // TOPK CTAs with a long row table: its bulk copy into the scratch landed
  uint64_t pair_stat;      // pair mode: the peer's (m, l) records of this CTA's heads landed (own arming + peer bytes)
  float2 pair_stat_recv[kPairSlots * kPairHeads];  // pair mode: the peer's (m, l) [peer slot][head]
  int early_logical[kTopK];  // ATTN rows seeing at most kTopK pages: the producer's own copy of the CTA's slots
  int early_phys[kTopK];
  attn::KvSrc kv_src;  // the producer lane's K / V copy sources (stashed at its start; see attn::KvSrc)
  uint64_t q_staged;  // ATTN: the issue warp staged the row's Q tile (attn::kQTileRow, proxy-fenced)
  uint64_t topk_peer_full;  // pair rows: the peer's TopK result landed in topk_peer (armed with its bytes at the setup)
  int2 topk_peer[kTopK];    // pair rows: the peer's {logical, physical} per slot (score::topk_row)
  int topk_use_peer;        // pair rows: the peer's result had landed when this CTA's TOPK started (tid 0's test)
  uint64_t o_sf_full[kOGroups];  // OPROJ: token group j's O scale atoms landed
  uint64_t act_sf_full;          // PROJ: activation box 0's scale atoms landed
  uint64_t attn_vfull2[kRingSlots];  // ATTN: the values of the ATTN item in value region 1 of ring slot s landed
  uint64_t o_wo_slot0;  // OPROJ: ring slot 0's Wo blocks are in tensor memory (token group 0's O image may take the slot)
  uint64_t ki_written;  // SCORE: every worker warp's KI rows of a ki_owned request are stored and proxy-fenced (16 arrivals)
};

// ---- per-stage shared memory (dynamic: the 1024-aligned ring, then the scratch; a stage without a ring starts its
// scratch at the aligned base) ----
namespace stage {
constexpr uint32_t kAlignSlack = 1024;
constexpr uint32_t kProjScratchEnd =
    kBox1Early ? kActScale2 + uint32_t(kXqBoxBlocks) * kSfAtomBytes : kProjScratchBytes;  // (B = 9: box 1's own image)
constexpr uint32_t kProjSmem = kAlignSlack + kRingBytes + kProjScratchEnd;
constexpr uint32_t kScoreSmem = kAlignSlack + kRingBytes + kScoreScratchEnd;
constexpr uint32_t kAttnScratchEnd = attn::kGScratchEnd > attn::kPairStageO + attn::kPairRecvOBytes
                                         ? attn::kGScratchEnd
                                         : attn::kPairStageO + attn::kPairRecvOBytes;
// TOPK + ATTN: the ring, then the whole scratch (the long TopK table sits at the scratch's tail, after ATTN's images).
constexpr uint32_t kRowSmem = kAlignSlack + kRingBytes + kScratchBytes;
static_assert(kAttnScratchEnd <= kScratchBytes && score::kTopkTableBig + kMaxPages * 4 + 16 <= kScratchBytes,
              "the row stage's scratch holds ATTN's images and the long TopK table");
constexpr uint32_t kOprojSmem = kAlignSlack + kRingBytes + oproj::kOScratchEnd;
constexpr uint32_t kFinalSmem = 0;  // (final_token's warp sums: static shared memory)
static_assert(kProjScratchEnd <= kScratchBytes && kScoreScratchEnd <= kScratchBytes && kAttnScratchEnd <= kScratchBytes &&
                  oproj::kOWeightScale + kOprojBlocks * kSfAtomBytes <= kScratchBytes,
              "every stage's scratch lies inside the mega layout");
// Grids (mega CTA ids): NORM kNormCtaBase + i, PROJ i, FIN fin_cta(i), SCORE i, TOPK / ATTN i (row CTAs), OPROJ i,
// FINAL kFinalCtaBase + i.
constexpr int kNormGrid = kNormCtas;
constexpr int kProjGrid = kProjItems;
constexpr int kScoreGrid = kGrid;
constexpr int kRowGrid = kRowCtas;
constexpr int kOprojGrid = 2 * kWoTiles;
constexpr int kFinalGrid = kTokens;
// Diagnostic trace ids of the stages' dependency points (thread 0's griddepcontrol.wait returned; ids 0..21 keep the
// mega's OP stamps, 0 = the NORM CTAs' entry; the row stage stamps 25 (workers) and 26 (issue warp)).
constexpr int kTraceProjWait = 22, kTraceFinWait = 23, kTraceScoreWait = 24, kTraceTopkWait = 25, kTraceAttnWait = 26,
              kTraceOprojWait = 27, kTraceFinalWait = 28;
}  // namespace stage

__device__ __forceinline__ uint8_t *aligned_smem(uint8_t *dyn) {
  return dyn + ((1024u - (smem_u32(dyn) & 1023u)) & 1023u);
}
// The call epoch word (arena::kCallEpoch): advanced by the NORM stage, read by the later stages after their wait.
__device__ __forceinline__ uint64_t *call_epoch_word(const Params &p) {
  return reinterpret_cast<uint64_t *>(p.arena + arena::kCallEpoch);
}

// ---- PROJ producer (the producer lane): the item's weight scale atoms (one bulk copy per tile) and its weight blocks,
// two K128 blocks per ring slot, all before griddepcontrol.wait (weights: no stage of the call writes them); then,
// after the wait (the NORM stage's activation), the activation image of the item's first 4 K blocks (one TMA box, 128B
// swizzle) and their scale atoms; an 8-block item's second box as in the mega (B = 9: its own image at once; else half by
// half into the box-0 weight slots once their weights are in tensor memory). ----
template <bool kDiag>
__device__ __forceinline__ void produce_proj_weights(const Params &p, const Deadline<kDiag> &dl, const Ring &ring,
                                                     SharedControl &ctl, uint32_t scratch_u32, const ProjItem &it) {
  const uint64_t policy = l2_evict_first();
  const uint32_t tile_sf_bytes = uint32_t(it.blocks) * kSfAtomBytes;
  const int slots = it.blocks / kBlocksPerSlot;  // ring slots per tile
  mbar_arrive_expect_tx(smem_u32(&ctl.sfa_full), uint32_t(it.tiles) * tile_sf_bytes);
  for (int t = 0; t < it.tiles; ++t)
    bulk_g2s(scratch_u32 + kWeightScale + uint32_t(t) * uint32_t(kMaxItemBlocks) * kSfAtomBytes,
             p.proj_sf + (size_t(it.head + t) * kHiddenBlocks + it.block0) * kSfAtomBytes, tile_sf_bytes,
             smem_u32(&ctl.sfa_full), policy);
  const int items = it.tiles * slots;
  for (int i = 0; i < items; ++i) {
    const int t = i / slots, b = (i % slots) * kBlocksPerSlot;
    const uint32_t slot = ring_reserve<kDiag>(p, dl, ring, uint32_t(i));
    ring_expect(ring, uint32_t(i), kSlotBytes);
    tma_load_3d(slot, &p.tm_proj, 0, (it.head + t) * kTileM, it.block0 + b, ring.full_bar(uint32_t(i)), policy);
  }
}
template <bool kDiag>
__device__ __forceinline__ void produce_proj(const Params &p, const Deadline<kDiag> &dl, const Ring &ring,
                                             SharedControl &ctl, uint32_t scratch_u32, const ProjItem &it, int cta) {
  // (the item's weight copies were issued by this thread at the CTA start: produce_proj_weights)
  // The NORM stage's MXFP8 activation (arena kXq, kXqAtoms).
  pdl_wait();
  pdl_trigger();
  trace<kDiag>(p, 5, 0, cta);  // DIAGMAP: PROJ wait -> 5
  fence_proxy_async_global();
  const uint64_t keep = l2_evict_last();  // every head tile reads the same activation blocks
  const int box_blocks = it.blocks < kXqBoxBlocks ? it.blocks : kXqBoxBlocks;
  const uint32_t act = smem_u32(&ctl.act_full[0]), act_sf = smem_u32(&ctl.act_sf_full);
  // Box 0's scale atoms first, on their own barrier (2 KB: they land ahead of the 4-block image, and the issue thread
  // copies them into tensor memory while the image is in flight), then the image.
  mbar_arrive_expect_tx(act_sf, uint32_t(box_blocks) * kSfAtomBytes);
  bulk_g2s(scratch_u32 + kActScale, p.arena + arena::kXqAtoms + size_t(it.block0) * kSfAtomBytes,
           uint32_t(box_blocks) * kSfAtomBytes, act_sf, keep);
  mbar_arrive_expect_tx(act, uint32_t(kXqBoxBlocks * kTokens * 128));
  tma_load_3d(scratch_u32 + kActImage, &p.tm_xq, 0, 0, it.block0, act, keep);
  if constexpr (kBox1Early) {
    // Box 1 (blocks 4..7) and its scale atoms into their own image, right behind box 0 (see kBox1Early).
    if (it.blocks > kXqBoxBlocks) {
      const uint32_t bar = smem_u32(&ctl.act_full[1]);
      mbar_arrive_expect_tx(bar, uint32_t(kXqBoxBlocks * kTokens * 128) + uint32_t(kXqBoxBlocks) * kSfAtomBytes);
      tma_load_3d(scratch_u32 + kActImage2, &p.tm_xq, 0, 0, it.block0 + kXqBoxBlocks, bar, keep);
      bulk_g2s(scratch_u32 + kActScale2, p.arena + arena::kXqAtoms + size_t(it.block0 + kXqBoxBlocks) * kSfAtomBytes,
               uint32_t(kXqBoxBlocks) * kSfAtomBytes, bar, keep);
    }
  }
  if (!kBox1Early && it.blocks > kXqBoxBlocks) {
    // Box 1 in two halves of 2 blocks, each into ring slot h (box 0's weights) once the worker warps copied that slot's
    // weights into tensor memory (wts_ready[h]): half h (blocks 4 + 2 h, 5 + 2 h) as its K-major image at the slot's
    // start and its two scale atoms after it (proj::kBox1SlotAtoms).
    constexpr int kHalf = kXqBoxBlocks / 2;
    for (int h = 0; h < 2; ++h) {
      const uint32_t s = uint32_t(h);
      mbar_wait<kDiag>(p, dl, 0x31cu + uint32_t(h), smem_u32(&ctl.wts_ready[s]), 0u);
      const uint32_t bar = smem_u32(&ctl.act_full[1 + h]), dst = ring.slot(s);
      mbar_arrive_expect_tx(bar, uint32_t(kHalf * kTokens * 128) + uint32_t(kHalf) * kSfAtomBytes);
      tma_load_3d(dst, &p.tm_xq2, 0, 0, it.block0 + kXqBoxBlocks + h * kHalf, bar, keep);
      bulk_g2s(dst + proj::kBox1SlotAtoms, p.arena + arena::kXqAtoms + size_t(it.block0 + kXqBoxBlocks + h * kHalf) * kSfAtomBytes,
               uint32_t(kHalf) * kSfAtomBytes, bar, keep);
    }
  }
}

// (L2 warming, see kWarmL2) The PROJ stage's MMA warp has no role: it brings the cold inputs of the next stages'
// prologues into L2 while the weights stream (inputs only: no stage of the call writes them). The FIN stage's CTAs mostly
// start when the PROJ CTAs leave their SMs, and their per-token inputs are two dependent loads (the position, then its
// RoPE row): CTAs 0 .. 2 warm every token's position / slot lines and RoPE row, CTA 3 the four head-norm gamma vectors,
// CTAs 4 .. 3 + B the request's page-table rows (the row stage's page lookups and SCORE's page lists).
__device__ __forceinline__ void warm_span(const void *ptr, int64_t bytes) {
  const uintptr_t first = reinterpret_cast<uintptr_t>(ptr);
  const uintptr_t lo = (first + 15) & ~uintptr_t(15), hi = (first + uintptr_t(bytes)) & ~uintptr_t(15);
  if (hi > lo) prefetch_l2(reinterpret_cast<const void *>(lo), uint32_t(hi - lo));
  prefetch_line(ptr);  // (the unaligned head line)
}
__device__ __forceinline__ void warm_later_inputs(const Params &p, int cta, int lane) {
  constexpr int kTokenCtas = (kTokens + 31) / 32;
  if (cta < kTokenCtas) {
    const int t = cta * 32 + lane;
    if (t < kTokens) {
      const int64_t pos = __ldg(p.positions + t);
      prefetch_line(p.slot_mapping + t);
      prefetch_line(p.cos_sin + pos * kRotaryDim);
    }
  } else if (cta == kTokenCtas) {
    if (lane < 8) prefetch_line(p.head_norm[lane / 2] + (lane % 2) * (kHeadDim / 2));
  } else if (cta < kTokenCtas + 1 + kBatch && lane < 2) {
    const int b = cta - kTokenCtas - 1, kv = __ldg(p.kv_len + b);
    if (lane == 0) warm_span(p.kv_indices + p.kv_table_stride * b, int64_t(visible_pages(kv, kRows - 1)) * 4);
    if (lane == 1 && history_pages(kv) > 0)
      warm_span(p.indexer_table + p.indexer_table_stride * b, int64_t(history_pages(kv)) * 4);
  }
}

// ======================================= NORM (first stage) =======================================
// One (token, slice) task per CTA (mega CTAs kNormCtaBase ..): RMS + MXFP8 activation into the arena. It also advances the
// kGrid multi-token mailbox generation words (each once per call: the mega and non-mega modules may alternate on one TP
// context), which the OPROJ and FINAL stages of the call read. Launched without the PDL attribute: it starts once the
// stream's previous work (the previous call) is complete.
template <bool kDiag>
__global__ __launch_bounds__(kWorkerThreads, 1) void stage_norm(const __grid_constant__ Params p) {
  __shared__ __align__(16) uint8_t scratch[64];
  __shared__ volatile uint32_t loads_done;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int cta = kNormCtaBase + int(blockIdx.x), c = cta - kNormCtaBase;
  const bool run_proj = !kDiag || (p.phase_mask & kPhProj) != 0;
  const bool mt_calls = !kDiag || (p.phase_mask & (kPhOproj | kPhFinal)) != 0;
  trace<kDiag>(p, 0, tid, cta);
  proj::NormLoads norm_in;
  if (run_proj) proj::norm_load(p, c % kTokens, c / kTokens, tid, norm_in);
  // (L2 warming, see kWarmL2) The 48 lines of the token's activation scale bytes (one per K128 block's 128x4 atom).
  if (kWarmL2 && run_proj && tid >= kWorkerThreads - kHiddenBlocks) {
    const int b = tid - (kWorkerThreads - kHiddenBlocks);
    prefetch_line(p.arena + arena::kXqAtoms + size_t(b) * kSfAtomBytes + sf_atom_offset(c % kTokens, 0));
  }
  if (tid == 0) loads_done = 0u;
  pdl_wait();  // (no programmatic predecessor: returns at once)
  if (tid == 0) pdl_trigger();
  // Mailbox generations: CTA i advances words i, i + kNormCtas, .. (each word once per call); CTA 0 the call epoch. The
  // words' loads are issued here, their stores follow the slice (the loads' latency overlaps NORM).
  constexpr int kWordsPerCta = (kGrid + kNormCtas - 1) / kNormCtas;
  const int w = int(blockIdx.x) + tid * kNormCtas;
  const bool mt_word = mt_calls && tid < kWordsPerCta && w < kGrid;
  uint32_t calls = 0u;
  if (mt_word) calls = ld_relaxed_u32(oproj::mt_epoch_word(p, w));
  const bool epoch_thread = blockIdx.x == 0 && tid == kWorkerThreads - 1;
  uint64_t prev_epoch = 0ull;
  if (epoch_thread) prev_epoch = ld_relaxed_u64(call_epoch_word(p));
  __syncthreads();  // (loads_done)
  if (run_proj) {
    proj::norm_slice(p, scratch, c % kTokens, c / kTokens, tid, warp, lane, norm_in, &loads_done);
    trace<kDiag>(p, 1, tid, cta);
  }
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
  Deadline<kDiag> dl;
  dl.start(p);
  if (tid == kProducerWarp * 32) {
    ring_init(ctl.bars, true);
    mbar_init(smem_u32(&ctl.sfa_full), 1);
    mbar_init(smem_u32(&ctl.act_full[0]), 1);
    mbar_init(smem_u32(&ctl.act_sf_full), 1);
    mbar_init(smem_u32(&ctl.act_full[1]), 1);
    mbar_init(smem_u32(&ctl.act_full[2]), 1);
    mbar_init(smem_u32(&ctl.half_free[0]), 1);
    mbar_init(smem_u32(&ctl.half_free[1]), 1);
    for (int j = 0; j < kMaxProjParts; ++j) mbar_init(smem_u32(&ctl.acc_part[j]), 1);
    for (int s = 0; s < kMaxItemTiles * kMaxItemBlocks / kBlocksPerSlot; ++s) mbar_init(smem_u32(&ctl.wts_ready[s]), kGroupWarps);
    mbar_fence_init();
    prefetch_tensormap(&p.tm_proj);
    prefetch_tensormap(&p.tm_xq);
    prefetch_tensormap(&p.tm_xq2);
    // The item's weights (and their scale atoms) at once, ahead of the CTA barrier and the TMEM allocation: the ring's
    // barriers are this thread's own (initialized and fenced above) and no other thread touches the ring before them.
    if (run_proj) produce_proj_weights<kDiag>(p, dl, make_ring(ring_mem, ctl.bars), ctl, scratch_u32, it);
  }
  if (warp == kMmaWarp) tmem_alloc(smem_u32(&ctl.tmem_base), kTmemCols);
  tc_fence_before();
  cta_sync();
  tc_fence_after();
  const uint32_t tmem = ctl.tmem_base;
  const Ring ring = make_ring(ring_mem, ctl.bars);
  if (warp == kProducerWarp) {
    if (lane == 0) {
      if (run_proj) {
        produce_proj<kDiag>(p, dl, ring, ctl, scratch_u32, it, cta);
      } else {
        pdl_wait();
        pdl_trigger();
      }
    }
    __syncwarp();
  } else if (warp < kWorkerWarps && run_proj) {
    proj::run_proj_parts<kDiag>(p, dl, ring, tmem, scratch_u32, it, smem_u32(&ctl.act_full[0]),
                                smem_u32(&ctl.act_sf_full), smem_u32(&ctl.sfa_full), smem_u32(&ctl.acc_part[0]), 0u,
                                kWeightScale, smem_u32(&ctl.half_free[0]), smem_u32(&ctl.wts_ready[0]), warp, lane);
    proj::store_partials(p, tmem, it, warp, lane);
    trace<kDiag>(p, 4, tid);  // diagnostics: PROJ partials stored
  } else if (warp == kMmaWarp && kWarmL2 && run_proj) {
    warm_later_inputs(p, cta, lane);
  }
  // Every tensor-memory access of the CTA is complete before the allocating warp frees it.
  tc_fence_before();
  cta_sync();
  if (warp == kMmaWarp) {
    tc_fence_after();
    tmem_free(tmem, kTmemCols);
    trace<kDiag>(p, 21, lane);  // DIAGMAP: CTA exit
  }
}

// ======================================= head finisher tasks =======================================
// One head-finisher task (a Q / K / V head of a request pair, or the QI / KI head of one request; one token per worker
// warp) inside the SCORE kernel, after its griddepcontrol.wait on the PROJ stage: the head's K-split partials summed in
// split order, head RMSNorm + NeoX RoPE, the E4M3 Q / QI outputs with their records or the NVFP4 cache rows, then (Q / K / V:
// their single reader) the partials' L2 discard (proj::drop_partials). The QI / KI partials are also read by the SCORE CTAs
// that finish their own QI tiles (and KI rows): never dropped.
template <bool kDiag>
__device__ __forceinline__ void fin_task_run(const Params &p, const Deadline<kDiag> &dl, const FinishTask &task,
                                             const proj::FinInputs &fin, int tid, int trace_row, bool drop) {
  // This call's epoch (the records' tag; its load overlaps the partial loads, the value is used at the record stores).
  const uint64_t epoch = ld_relaxed_u64(call_epoch_word(p));
  const uint32_t tag = uint32_t(epoch);
  proj::qkfin_records<kDiag>(p, dl, task, fin, nullptr, epoch, tag, tid);
  worker_sync();  // every lane's partial loads precede the discards
    // diagnostics: Q (5) / K, V, QI, KI (6) finished
  if (drop) proj::drop_partials(p, task, tid);
}

// ======================================= SCORE =======================================
// Every CTA with a SCORE range (score_work(kv, cta), a function of the request lengths only; the others run their
// finisher task, if any, after the wait and exit): the range's KI pages streamed through the KI buffers (history pages
// from the CTA start, a ki_owned request's straddled page after this CTA's own KI rows of it), the range's QI tiles
// finished by this CTA's worker warps from the PROJ stage's partials (after the wait: no FIN stage, no QI records), the
// products on the tensor cores and the untagged score records (arena kScoreRec, read by the row stage's TOPK).
// The same kernel runs the head-finisher tasks (no SCORE CTA reads their outputs): the Q / K / V tasks on the mega's
// head-finisher CTAs kQFinishBase .., the QI / KI output tasks (fin_idx_score_task) on the last kFinIdxCtas CTAs; the
// worker warps load a task's inputs at the CTA start and finish it after the wait, before their SCORE pages (the range's
// first KI fill is in flight meanwhile).
template <bool kDiag>
__global__ __launch_bounds__(kBlock, 1) void stage_score(const __grid_constant__ Params p) {
  extern __shared__ uint8_t dyn_smem[];
  __shared__ __align__(16) SharedControl ctl;
  // Every token's position (an input), loaded at the entry next to the request lengths: the QI tile warps' RoPE rows
  // then follow the CTA's first barrier without the position's own round trip (their token is known only from the range).
  __shared__ int64_t tok_pos[kTokens];
  uint8_t *ring_mem = aligned_smem(dyn_smem);
  uint8_t *scratch = ring_mem + kRingBytes;
  const uint32_t scratch_u32 = smem_u32(scratch);
  const int cta = score_stage_cta(int(blockIdx.x)), tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const bool run_score = !kDiag || (p.phase_mask & kPhScore) != 0;
  const int64_t my_pos = tid < kTokens ? p.positions[tid] : 0;  // (stored at the first barrier: no stall ahead of it)
  const bool run_oproj = !kDiag || (p.phase_mask & kPhOproj) != 0;
  const bool run_fin = !kDiag || (p.phase_mask & kPhProj) != 0;
  int *score_pages = reinterpret_cast<int *>(scratch + kScorePages);
  Deadline<kDiag> dl;
  dl.start(p);
  // The CTA's head-finisher task (at most one: Q / K / V on kQFinishBase .., QI / KI on kIdxTaskBase ..): its per-token
  // inputs into the worker warps' registers before the wait (the gamma / slot / position loads issued here, unconsumed:
  // the setup barriers below do not wait for them; the RoPE row, whose address needs the position, right before the task).
  const FinishTask qkv_task = fin_qkv_task(cta);
  const FinishTask idx_task = fin_idx_score_task(cta);
  const bool idx = idx_task.nh != 0;
  const FinishTask task = idx ? idx_task : qkv_task;
  const bool fin_cta_task = run_fin && task.nh != 0;
  const bool fin_warp = fin_cta_task && warp < kWorkerWarps && proj::fin_active(task, warp);
  proj::FinInputs fin;
  if (fin_warp) proj::fin_prefetch(p, task.heads[0], proj::fin_token(task, warp), lane, fin);
  if (warp == kMmaWarp) {
    // The products' tensor memory at once (its allocation overlaps the request lengths' load; a CTA without a SCORE range
    // frees it right after the barrier below).
    if (run_score) tmem_alloc(smem_u32(&ctl.tmem_base), kTmemCols);
    // The request lengths and this CTA's SCORE range (the mega MMA warp's entry work), on the whole warp.
    const int kvl = lane < kBatch ? __ldg(p.kv_len + lane) : 0;
    if (lane < kBatch) ctl.kv[lane] = kvl;
    const ScoreWork w = score_work_warp(kvl, cta, lane);
    if (lane == 0) {
      ctl.score.segs = w.segs;
      ctl.score.pages = w.pages;
      ctl.score.items = w.items;
      ctl.score.seg[0] = w.seg[0];
      ctl.score.seg[1] = w.seg[1];
    }
    // The range's physical KI pages (page table: an input) by asynchronous 4-byte copies, every entry in flight at once,
    // issued before the CTA barrier (their wait and the work_ready arrival follow it).
    if (run_score) {
      const uint32_t pages_u32 = smem_u32(score_pages);
      if (w.segs > 0)
        for (int j = lane; j < w.seg[0].count; j += 32)
          cp_async_4(pages_u32 + 4u * uint32_t(w.seg[0].local + j),
                     p.indexer_table + p.indexer_table_stride * w.seg[0].request + w.seg[0].first + j);
      if (w.segs > 1)
        for (int j = lane; j < w.seg[1].count; j += 32)
          cp_async_4(pages_u32 + 4u * uint32_t(w.seg[1].local + j),
                     p.indexer_table + p.indexer_table_stride * w.seg[1].request + w.seg[1].first + j);
    }
  }
  if (tid == kProducerWarp * 32) {
    ring_init(ctl.bars, true);
    mbar_init(smem_u32(&ctl.work_ready), 1);
    mbar_init(smem_u32(&ctl.qi_staged), kWorkerWarps);  // (one arrival per worker warp, see below)
    mbar_init(smem_u32(&ctl.ki_written), kWorkerWarps);
    for (int s = 0; s < kKiBufs; ++s) mbar_init(smem_u32(&ctl.ki_full[s]), 1);
    mbar_init(smem_u32(&ctl.side_free), 1);
    for (int g = 0; g < kGroups * kScoreStages; ++g) {
      mbar_init(smem_u32(&ctl.dq_ready[g]), kGroupWarps);
      mbar_init(smem_u32(&ctl.mma_done[g]), 1);
    }
    mbar_fence_init();
    // No PROJ item in this kernel: the side KI buffers' region of the scratch is free from the start.
    mbar_arrive(smem_u32(&ctl.side_free));
    prefetch_tensormap(&p.tm_ki);
  }
  if (tid < kTokens) tok_pos[tid] = my_pos;
  tc_fence_before();
  cta_sync();
  tc_fence_after();
  // A KI output task writes nothing for a ki_owned request (the CTA scoring its straddled page writes those rows).
  const bool run_task =
      fin_cta_task && !(run_score && idx && task.heads[0] == kHeadKi && ki_owned(ctl.kv[task.tok0 / kRows]));
  if (!run_score || ctl.score.items == 0) {
    // No SCORE range: nothing of this CTA delays the next stage's launch (its trigger at once); it only completes after
    // the PROJ stage (the chain's order) and its finisher task, then exits. (Its tensor memory, unused, is freed at once.)
    if (warp == kMmaWarp && run_score) tmem_free(ctl.tmem_base, kTmemCols);
    if (tid == 0) pdl_trigger();
    if (fin_warp && run_task) proj::fin_rope(p, task.heads[0], proj::fin_token(task, warp), lane, fin);
    pdl_wait();
    if (run_task && warp < kWorkerWarps) fin_task_run<kDiag>(p, dl, task, fin, tid, cta, !idx);
    return;
  }
  const uint32_t tmem = ctl.tmem_base;  // (allocated before the barrier above)
  const Ring ring = make_ring(ring_mem, ctl.bars);
  const score::KiRing ki{smem_u32(ring_mem), scratch_u32 + kKiSide, smem_u32(&ctl.ki_full[0])};
  if (warp == kProducerWarp) {
    if (lane == 0) {
      mbar_wait<kDiag>(p, dl, 0x740u, smem_u32(&ctl.work_ready), 0u);
      // A short range's first KI pages into L2 (see score::kKiHintPages; no PROJ weights of this CTA in flight here).
      if (ctl.score.pages <= score::kKiHintPages) score::prefetch_range(p, ctl.score, ctl.kv, score_pages);
      score::produce_score<kDiag>(p, dl, ring, ki, ctl.score, ctl.kv, score_pages, 0u, smem_u32(&ctl.side_free),
                                  smem_u32(&ctl.ki_written));
    }
    __syncwarp();
    // The products of worker groups 2 and 3 (the issue warp serves groups 0 and 1), from one elected lane.
    if (elect_one()) {
      mbar_wait<kDiag>(p, dl, 0x749u, smem_u32(&ctl.qi_staged), 0u);
      score::issue_score<kDiag>(p, dl, tmem, scratch_u32, ctl.score, smem_u32(&ctl.dq_ready[0]),
                                smem_u32(&ctl.mma_done[0]), 2);
    }
    __syncwarp();
  } else if (warp == kMmaWarp) {
    // The range's physical KI pages (their copies issued before the CTA barrier).
    cp_async_wait_all();
    __syncwarp();
    if (lane == 0) mbar_arrive(smem_u32(&ctl.work_ready));
    pdl_wait();  // (this CTA completes after the PROJ stage; the worker warps read its partials)
    if (lane == 0) pdl_trigger();
    trace<kDiag>(p, 17, lane);  // diagnostics: the SCORE stage's wait returned (MMA warp)
    // The worker warps' QI tiles (proxy-fenced).
    mbar_wait<kDiag>(p, dl, 0x748u, smem_u32(&ctl.qi_staged), 0u);
    if (elect_one())
      score::issue_score<kDiag>(p, dl, tmem, scratch_u32, ctl.score, smem_u32(&ctl.dq_ready[0]),
                                smem_u32(&ctl.mma_done[0]), 0);
    __syncwarp();
    // OPROJ CTAs with a long SCORE range: the Wo item's blocks and scale atoms into L2 as this CTA's SCORE products end
    // (the OPROJ stage's Wo copies then read L2). Only with solo rows (B >= 10): their later ATTN rounds would otherwise
    // stream their K / V pages next to the row stage's Wo hints; at B = 9 (pair rows only) a bulk prefetch still in
    // flight here only holds this CTA's exit, and with it the stage's completion (the row stage hints Wo after its first
    // ATTN round).
    if (kSoloRows > 0 && run_oproj && has_oproj_item(cta) && ctl.score.pages >= kWoHintRange && elect_one()) {
      const ProjItem oit = oproj_item(cta);
      for (int b = 0; b < oit.blocks; b += kBlocksPerSlot) tma_prefetch_3d(&p.tm_wo, 0, oit.head * kTileM, oit.block0 + b);
      prefetch_l2(p.wo_sf + (size_t(oit.head) * kAttnBlocks + oit.block0) * kSfAtomBytes,
                  uint32_t(oit.blocks) * kSfAtomBytes);
    }
    __syncwarp();
  } else {
    // The range's QI tiles, finished by the worker warps themselves (no FIN stage): warp w takes token w % 8 of segment
    // w / 8 (its row of the segment's tile) and zeroes row 8 + w % 8 of that tile. A warp whose segment's request is
    // ki_owned and ends in this range (the CTA scoring its straddled page) also finishes and writes that token's KI
    // cache row. The tokens' inputs (gammas, slot, position, RoPE row) before the wait.
    const ScoreWork &w = ctl.score;
    const int qs = warp / kRows, qr = warp % kRows;
    const bool qi_warp = qs < w.segs;
    const int qreq = qi_warp ? w.seg[qs].request : 0;
    const int qtok = kRows * qreq + qr;
    const bool ki_warp = qi_warp && ki_owned(ctl.kv[qreq]) && w.seg[qs].first + w.seg[qs].count == history_pages(ctl.kv[qreq]);
    proj::FinInputs qin;
    uint2 kgraw = make_uint2(0u, 0u);
    if (qi_warp) {
      proj::fin_prefetch_pos(p, kHeadQi, qtok, lane, tok_pos[qtok], qin);
      if (ki_warp) kgraw = *reinterpret_cast<const uint2 *>(p.head_norm[proj::norm_index(kHeadKi)] + lane * 4);
    }
    if (fin_warp && run_task) proj::fin_rope(p, task.heads[0], proj::fin_token(task, warp), lane, fin);
    if (qi_warp) proj::fin_rope(p, kHeadQi, qtok, lane, qin, false);
    pdl_wait();  // the PROJ stage's partials
    // The finisher task's partials and this call's epoch (its records' tag) in flight together with the QI tile's.
    uint4 tr[kMaxSplits];
    uint64_t epoch = 0ull;
    if (run_task) {
      epoch = ld_relaxed_u64(call_epoch_word(p));
      proj::task_load(p, task, warp, lane, tr);
    }
    {
      uint8_t *tile = scratch + kQiTile + qs * kQiTileBytes;
      if (qi_warp) {
        float v[4];
        proj::load_sum_head(p, kHeadQi, qtok, lane, v);
        proj::norm_rope(p, qin.gamma, qin, lane, v);
        *reinterpret_cast<uint32_t *>(tile + sw128_offset(qr, 4 * lane)) = f32x4_to_e4m3x4(v[0], v[1], v[2], v[3]);
      }
      *reinterpret_cast<uint32_t *>(tile + sw128_offset(kRows + qr, 4 * lane)) = 0u;  // (rows 8..15: the N padding)
      fence_proxy_async_shared();
      __syncwarp();
      if (lane == 0) mbar_arrive(smem_u32(&ctl.qi_staged));
    }
    if (ki_warp) {
      float v[4];
      proj::load_sum_head(p, kHeadKi, qtok, lane, v);
      qin.gamma[0] = bf16_lo(kgraw.x);
      qin.gamma[1] = bf16_hi(kgraw.x);
      qin.gamma[2] = bf16_lo(kgraw.y);
      qin.gamma[3] = bf16_hi(kgraw.y);
      proj::finish_head(p, kHeadKi, qin.gamma, qin, qtok, lane, v, 0u);  // (the NVFP4 row at its slot, proxy-fenced)
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(smem_u32(&ctl.ki_written));
    // The CTA's finisher task, if any (its partials loaded above; the range's first KI fill is in flight meanwhile).
    if (run_task) {
      proj::task_finish(p, task, fin, tr, uint32_t(epoch), warp, lane);
      worker_sync();  // every lane's partial loads precede the discards

      if (!idx) proj::drop_partials(p, task, tid);
    }
    mbar_wait<kDiag>(p, dl, 0x741u, smem_u32(&ctl.work_ready), 0u);
    score::score_predecode<kDiag>(p, dl, ki, tmem, ctl.score, smem_u32(&ctl.dq_ready[0]), warp / kGroupWarps,
                                  warp % kGroupWarps, lane);
    mbar_wait<kDiag>(p, dl, 0x748u, smem_u32(&ctl.qi_staged), 0u);  // (every worker warp's QI tile rows)
    score::score_group<kDiag>(p, dl, ki, scratch, tmem, ctl.score, ctl.kv, score_pages, smem_u32(&ctl.dq_ready[0]),
                              smem_u32(&ctl.mma_done[0]), smem_u32(&ctl.ki_written), 0u, warp / kGroupWarps,
                              warp % kGroupWarps, lane, true);
    trace<kDiag>(p, 8, tid);  // diagnostics: SCORE done (8: a CTA with a finisher task, 9: without)
  }
  tc_fence_before();
  cta_sync();
  if (warp == kMmaWarp) {
    tc_fence_after();
    tmem_free(tmem, kTmemCols);
    trace<kDiag>(p, 6, lane);  // DIAGMAP: CTA exit
  }
}

// ======================================= TOPK + ATTN + COMBINE =======================================
// Row CTAs 0 .. kRowCtas - 1 (2-CTA clusters; pair rows on cluster pairs): the row's exact TopK over the SCORE stage's
// records (read after the wait) with kv_block_indexes, then, on the same CTA, the row's selected K / V pages through the
// ring (pair halves: 8 slots each, solo rows: 16), QK / softmax / PV per slot on the four worker groups (O^T in tensor
// memory) and the merge in split order (pair rows: the DSMEM exchange of merge_pair; solo rows: merge_solo) into o_out /
// o_sf_out and the token groups' scale atoms (arena kOGroupSf, read by the OPROJ stage). The selection stays in this CTA's
// shared memory (pair rows: shared with the cluster peer by st.async, as in the mega): every CTA's ATTN consumes only
// selections made on that CTA or inside its cluster. ATTN and COMBINE are one stage: the split partials live in this
// CTA's tensor memory (and the pair peer's, through DSMEM), which does not survive a kernel.
// Before the wait (inputs only): barrier init, TMEM allocation, the row's page-table lines into L2 or the long table into
// the scratch's tail, the K / V pages of short requests into L2, the score records' and the O scale atoms' lines into
// L2; a row that sees at most kTopK pages selects all of them (known before any stage: its producer copies the history
// pages from the page table). Pages that may hold this call's rows are copied after the producer's wait (FIN).
// launch_dependents: once a worker group starts its last ATTN item (the OPROJ stage's Wo prologue then does not compete
// with this stage's K / V streams), else after the CTA's ATTN items.
template <bool kDiag>
__global__ __launch_bounds__(kBlock, 1) void stage_row(const __grid_constant__ Params p) {
  extern __shared__ uint8_t dyn_smem[];
  __shared__ __align__(16) SharedControl ctl;
  uint8_t *ring_mem = aligned_smem(dyn_smem);
  uint8_t *scratch = ring_mem + kRingBytes;
  const uint32_t scratch_u32 = smem_u32(scratch);
  const int cta = row_stage_cta(int(blockIdx.x)), tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const bool run_topk = !kDiag || (p.phase_mask & kPhTopk) != 0;
  const bool run_attn = !kDiag || ((p.phase_mask & kPhAttn) != 0 && (p.phase_mask & kPhTopk) != 0);
  const bool run_oproj = !kDiag || (p.phase_mask & kPhOproj) != 0;
  const int row = cta_row(cta), b = row / kRows, r = row % kRows;
  const bool pair = is_pair_cta(cta);
  if (tid == kProducerWarp * 32) {
    ring_init(ctl.bars, true);
    for (int g = 0; g < kGroups; ++g) {
      mbar_init(smem_u32(&ctl.attn_gqk[g]), 1);
      mbar_init(smem_u32(&ctl.attn_gpv[g]), 1);
    }
    mbar_init(smem_u32(&ctl.topk_done), kTopK);  // (topk_row: one arrival per slot lane of warp 0)
    mbar_init(smem_u32(&ctl.table_full), 1);
    mbar_init(smem_u32(&ctl.topk_peer_full), 1);
    mbar_init(smem_u32(&ctl.kv_first), 1);
    mbar_init(smem_u32(&ctl.kv_round1), kGroups);
    for (int s = 0; s < kRingSlots; ++s) {
      mbar_init(smem_u32(&ctl.attn_vfull[s]), 1);
      mbar_init(smem_u32(&ctl.attn_vfull2[s]), 1);
    }
    mbar_init(smem_u32(&ctl.q_staged), 1);
    mbar_init(smem_u32(&ctl.merge_done), kWorkerWarps);
    mbar_init(smem_u32(&ctl.pair_recv), 1);
    mbar_init(smem_u32(&ctl.pair_free), 1);
    mbar_init(smem_u32(&ctl.pair_stat), 1);
    mbar_fence_init();
    // Pair rows: the peer's TopK result is the barrier's only transaction (its arming precedes the cluster arrival below,
    // which the peer's send follows: see score::topk_row).
    if (pair) mbar_arrive_expect_tx(smem_u32(&ctl.topk_peer_full), score::kPeerTopkBytes);
    prefetch_tensormap(&p.tm_k);
  }
  if (warp == kMmaWarp) {
    tmem_alloc(smem_u32(&ctl.tmem_base), kTmemCols);
    if (lane < kBatch) ctl.kv[lane] = __ldg(p.kv_len + lane);
  }
  // (L2 warming, see kWarmL2) The row's lines of the token group's O scale atoms (one per head), stored by the merge.
  if (kWarmL2 && run_attn && tid >= kWorkerThreads - kHiddenBlocks - kHeads && tid < kWorkerThreads - kHiddenBlocks) {
    const int h = tid - (kWorkerThreads - kHiddenBlocks - kHeads);
    prefetch_line(p.arena + arena::kOGroupSf + (size_t(row / kOGroupTokens) * kHeads + h) * kSfAtomBytes +
                  sf_atom_offset(row % kOGroupTokens, 0));
  }
  tc_fence_before();
  cta_sync();
  tc_fence_after();
  // The cluster's barrier initializations become visible to the other CTA at its cluster wait.
  cluster_arrive_relaxed();
  const uint32_t tmem = ctl.tmem_base;
  Deadline<kDiag> dl;
  dl.start(p);
  const Ring ring = make_ring(ring_mem, ctl.bars);
  const int kvb = ctl.kv[b], avis = visible_pages(kvb, r);
  const bool known = avis <= kTopK;
  const bool pair_topk = run_topk && pair;
  bool clustered = false;
  if (warp == kProducerWarp) {
    // Row CTAs of a short request (at most kKvPrefetchPages pages): this row's share of the request's K / V pages (pages
    // r, r + 8, .. of row r % 8; pair mode: the two CTAs of the row take alternate rounds of its share) into L2, one page
    // per lane 1.., for the ring rounds after the first (lane 0 issues this CTA's copies meanwhile).
    if (run_topk && run_attn && lane > 0) {
      const int rv = visible_pages(kvb, kRows - 1);
      const int stride = pair ? 2 * kRows : kRows;
      static_assert(kKvPrefetchPages <= 31 * kRows, "one page per lane 1..");
      const int sp = r + kRows * pair_half(cta) + stride * (lane - 1);
      if (rv <= kKvPrefetchPages && sp < rv) score::prefetch_kv_page(p, __ldg(p.kv_indices + p.kv_table_stride * b + sp));
    }
    if (lane == 0) {
      if (run_attn) {
        attn::kv_src_stash(p, ctl.kv_src);  // (read back by this lane only, at its K / V page copies)
        const int s0 = cta_slot0(cta);
        int slots;
        if (known) {
          // (the count TOPK derives for this CTA: a solo row's valid slots, or the pair half's)
          slots = min(max(avis - s0, 0), cta_slots(cta));
          // (every page-table load in flight before the stores)
          const int *etable = p.kv_indices + p.kv_table_stride * b + s0;
          int ephys[kTopK];
#pragma unroll
          for (int i = 0; i < kTopK; ++i) ephys[i] = i < slots ? __ldg(etable + i) : -1;
#pragma unroll
          for (int i = 0; i < kTopK; ++i) {
            if (i < slots) {
              ctl.early_logical[i] = s0 + i;
              ctl.early_phys[i] = ephys[i];
            }
          }
        } else {
          // The CTA's selection (this CTA's TOPK below, after the stage's wait: the workers' topk_row).
          mbar_wait<kDiag>(p, dl, 0x742u, smem_u32(&ctl.topk_done), 0u);
          slots = ctl.attn_count;
        }
        attn::produce_row_pages<kDiag>(p, ctl.kv_src, dl, ring, kvb, known ? ctl.early_logical : ctl.topk_logical + s0,
                                       known ? ctl.early_phys : ctl.topk_phys + s0, slots, 0u, 0ull,
                                       smem_u32(&ctl.kv_first), smem_u32(&ctl.attn_vfull[0]),
                                       smem_u32(&ctl.attn_vfull2[0]), 0u);
      }
      pdl_wait();  // (this CTA completes after its predecessor; at once when waited before)
    }
    __syncwarp();
    cluster_wait();
    cluster_arrive_release();
  } else if (warp == kMmaWarp) {
    // The row's page-table entries into L2 (a short table: lane 1), or a long table's 16-byte-aligned span into the
    // scratch's tail (lane 0; the lookups after the selection read it; the region is free until ATTN's V images, which
    // follow the selection's worker barrier): inputs, before the wait.
    if (lane == 1 && run_topk && avis <= score::kTopkCopyPages) {
      const uintptr_t first = reinterpret_cast<uintptr_t>(p.kv_indices + p.kv_table_stride * b);
      const uintptr_t lo = (first + 15) & ~uintptr_t(15);
      const uintptr_t hi = (first + uintptr_t(avis) * 4) & ~uintptr_t(15);
      if (hi > lo) prefetch_l2(reinterpret_cast<const void *>(lo), uint32_t(hi - lo));
      // (the unaligned head and tail lines too: the local page, always selected, is the table's last entry)
      const int *row_table = reinterpret_cast<const int *>(first);
      asm volatile("prefetch.global.L2 [%0];" ::"l"(row_table));
      asm volatile("prefetch.global.L2 [%0];" ::"l"(row_table + avis - 1));
    }
    if (lane == 0 && run_topk && avis > score::kTopkCopyPages) {
      const uintptr_t first = reinterpret_cast<uintptr_t>(p.kv_indices + p.kv_table_stride * b);
      const uintptr_t lo = score::topk_table_src(p, b);
      const uintptr_t hi = (first + uintptr_t(avis) * 4 + 15) & ~uintptr_t(15);
      mbar_arrive_expect_tx(smem_u32(&ctl.table_full), uint32_t(hi - lo));
      bulk_g2s(scratch_u32 + score::kTopkTableBig, reinterpret_cast<const void *>(lo), uint32_t(hi - lo),
               smem_u32(&ctl.table_full), l2_evict_first());
    }
    __syncwarp();
    pdl_wait();  // the FIN stage's Q records (completed before the SCORE stage, this stage's predecessor)
    trace<kDiag>(p, stage::kTraceAttnWait, lane);
    if (run_attn) {
      // The row's Q tile, staged by this warp while the workers run TOPK; each group's first QK product waits for
      // q_staged.
      attn::stage_row_q_warp<kDiag>(p, dl, scratch, row, 0u, lane);
      __syncwarp();
      if (lane == 0) mbar_arrive(smem_u32(&ctl.q_staged));
      __syncwarp();
      // The row's selected K / V pages beyond the first ring round into L2 ahead of the producer's copies (a request of
      // at most kKvPrefetchPages pages had its pages hinted at the CTA start).
      if (elect_one() && visible_pages(kvb, kRows - 1) > kKvPrefetchPages) {
        const int s0 = cta_slot0(cta), s1 = s0 + cta_slots(cta);
        if (known) {
          for (int s = s0 + kRingSlots; s < min(avis, s1); ++s)
            score::prefetch_kv_page(p, __ldg(p.kv_indices + p.kv_table_stride * b + s));
        } else {
          // Once the first ring round landed (its copies are on the critical path; implies the selection).
          mbar_wait<kDiag>(p, dl, 0x743u, smem_u32(&ctl.kv_round1), 0u);
          for (int s = s0 + kRingSlots; s < s1; ++s)
            if (ctl.topk_phys[s] >= 0) score::prefetch_kv_page(p, ctl.topk_phys[s]);
        }
      }
      __syncwarp();
      // OPROJ CTAs: the Wo item's blocks and scale atoms into L2 once the first ATTN round landed (after the later
      // rounds' K / V hints above), whatever the request lengths: the OPROJ stage's producer copies Wo into tensor memory
      // before it takes the O image, so its Wo copies read L2 (lines the SCORE stage's long ranges hinted already are
      // found there). With solo rows (B >= 10; the OPROJ items sit on pair-row CTAs), only once this CTA's ATTN items are
      // complete (merge_done: every worker warp read its split partials): the solo rows' later rounds, which end the row
      // stage, then stream their K / V pages without these hints next to them, and the pair CTA's merge, its exit and the
      // OPROJ CTA's Wo copies on its SM still precede the solo rows' end.
      if (run_oproj && has_oproj_item(cta) && elect_one()) {
        const ProjItem oit = oproj_item(cta);
        if constexpr (kSoloRows > 0)
          mbar_wait<kDiag>(p, dl, 0x74fu, smem_u32(&ctl.merge_done), 0u);
        else
          mbar_wait<kDiag>(p, dl, 0x74eu, smem_u32(&ctl.kv_round1), 0u);
        // (evict_last: the hint lands several microseconds ahead of the OPROJ CTA's copies, which read it with evict_first)
        const uint64_t keep_wo = l2_evict_last();
        for (int bb = 0; bb < oit.blocks; bb += kBlocksPerSlot)
          tma_prefetch_3d_hint(&p.tm_wo, 0, oit.head * kTileM, oit.block0 + bb, keep_wo);
        prefetch_l2_hint(p.wo_sf + (size_t(oit.head) * kAttnBlocks + oit.block0) * kSfAtomBytes,
                         uint32_t(oit.blocks) * kSfAtomBytes, keep_wo);
      }
      __syncwarp();
    }
    cluster_wait();
    cluster_arrive_release();
  } else {
    // (L2 warming, see kWarmL2) A row with at most kWarmScorePages visible pages (pair rows: half 0): the lines of the
    // row's score records, one per thread (written by the SCORE stage, read by the selection below).
    if (kWarmL2 && run_topk && pair_half(cta) == 0 && avis > kTopK && avis <= kWarmScorePages &&
        tid < ((avis - 1) * int(score::kScoreRecBytesPerPage) + 127) / 128)
      prefetch_line(p.arena + arena::kScoreRec + size_t(row) * kMaxPages * score::kScoreRecBytesPerPage +
                    size_t(tid) * 128);
    pdl_wait();  // the SCORE stage's records (and its finishers' outputs)
    trace<kDiag>(p, 16, tid);  // diagnostics: the row stage's workers' wait returned
    // Pair rows: the peer's barrier initializations are visible from here on; whether the peer's TopK result has already
    // landed (then this CTA takes it instead of selecting, see topk_row).
    if (pair_topk) {
      cluster_wait();
      clustered = true;
      if (tid == 0) ctl.topk_use_peer = mbar_test_cluster(smem_u32(&ctl.topk_peer_full), 0u) ? 1 : 0;
    }
    worker_sync();
    if (run_topk) {
      score::topk_row<kDiag>(p, scratch, row, kvb, 0u, tid, pair_half(cta), pair, ctl.topk_logical, ctl.topk_phys,
                             &ctl.attn_count, smem_u32(&ctl.topk_done), smem_u32(&ctl.table_full),
                             p.kv_block_indexes, pair_topk && ctl.topk_use_peer != 0, ctl.topk_peer,
                             smem_u32(&ctl.topk_peer[0]), smem_u32(&ctl.topk_peer_full));
      trace<kDiag>(p, 10, tid);
    }
    worker_sync();  // warp 0's selection outputs in shared memory; the TopK scratch may be reused
    if (run_attn) {
      int slots = 0;  // the row's valid slots (a prefix of the 16)
      for (int s = 0; s < kTopK; ++s) slots += ctl.topk_logical[s] >= 0 ? 1 : 0;
      const int g = warp / kGroupWarps;
      const int s0 = cta_slot0(cta);  // the CTA's first slot (local slot j = s0 + j)
      attn::run_row_items<kDiag>(p, dl, ring, scratch, tmem, ctl.topk_logical + s0, ctl.attn_count, kvb, r, 0u,
                                 smem_u32(&ctl.attn_gqk[g]), smem_u32(&ctl.attn_gpv[g]), g, warp % kGroupWarps, lane,
                                 smem_u32(&ctl.kv_round1), smem_u32(&ctl.attn_vfull[0]), smem_u32(&ctl.attn_vfull2[0]),
                                 smem_u32(&ctl.q_staged));
      tc_fence_before();
      worker_sync();  // every PV product is complete (each group waited its own) and the (m, l) are written
      tc_fence_after();
      if (tid == 0) pdl_trigger();  // (a CTA none of whose groups had an item: its ATTN is over)
      if (kPairAttn || pair) {  // (B = 9: every row CTA is a pair CTA; the solo merge is not compiled)
        // The peer's barrier initializations are visible from here on (the exchange's remote arrivals and stores).
        if (!clustered) {
          cluster_wait();
          clustered = true;
        }
        attn::merge_pair<kDiag>(p, dl, scratch, tmem, row, pair_half(cta), slots, smem_u32(&ctl.merge_done),
                                smem_u32(&ctl.pair_recv), smem_u32(&ctl.pair_free), smem_u32(&ctl.pair_stat),
                                smem_u32(&ctl.pair_stat_recv[0]), ctl.pair_stat_recv, tid, warp, lane);
      } else {
        attn::merge_solo<kDiag>(p, dl, scratch, tmem, row, slots, smem_u32(&ctl.merge_done), tid, warp, lane);
      }
      worker_sync();
      trace<kDiag>(p, 12, tid);
    }
    // Exit guard: this thread's arrival after its last cluster access (the pair merge's receive waits passed, so the
    // peer's asynchronous copies / stores into this CTA are complete).
    if (!clustered) cluster_wait();
    // Pair rows: the peer's TopK result (sent once by every pair CTA) has landed before this CTA's exit-guard arrival.
    if (pair_topk && tid == 0) mbar_wait_cluster<kDiag>(p, dl, 0x463u, smem_u32(&ctl.topk_peer_full), 0u);
    // (relaxed: every DSMEM transfer between the pair's CTAs (the TopK result, the merge's partials and (m, l)) completed
    // on the receiver's barrier, which the receiver waited before arriving here; the merge's global outputs are read only
    // by the next stage, ordered by the kernel boundary. The arrival need not wait for those stores to perform.)
    cluster_arrive_relaxed();
  }
  // Exit guard (phase 2): the other CTA of the cluster passed its receive waits.
  cluster_wait();
  tc_fence_before();
  cta_sync();
  if (warp == kMmaWarp) {
    tc_fence_after();
    tmem_free(tmem, kTmemCols);
    trace<kDiag>(p, 18, lane);  // DIAGMAP: CTA exit
  }
}

// ======================================= OPROJ =======================================
// CTAs 0 .. 2 kWoTiles - 1 (cluster pair 2 t, 2 t + 1 = the two K splits of Wo tile t): the Wo item's blocks into the
// ring and its scale atoms before the wait (weights), the issue thread's tensor-core copies of the Wo blocks into tensor
// memory, then after the wait (the ATTN stage's o_out / o_sf_out / kOGroupSf) the O image token group by token group, the
// MMAs, the split exchange through DSMEM and the multimem publish into the TP4 mailbox (generation = this call's count of
// the CTA's mailbox word, advanced by the NORM stage).
template <bool kDiag>
__global__ __launch_bounds__(kBlock, 1) void stage_oproj(const __grid_constant__ Params p) {
  extern __shared__ uint8_t dyn_smem[];
  __shared__ __align__(16) SharedControl ctl;
  uint8_t *ring_mem = aligned_smem(dyn_smem);
  uint8_t *scratch = ring_mem + kRingBytes;
  const uint32_t scratch_u32 = smem_u32(scratch);
  const int cta = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const bool run_oproj = !kDiag || (p.phase_mask & kPhOproj) != 0;
  const ProjItem oit = oproj_item(cta);
  Deadline<kDiag> dl;
  dl.start(p);
  trace<kDiag>(p, 15, tid);  // DIAGMAP: OPROJ CTA entry -> 15
  if (tid == kProducerWarp * 32) {
    ring_init(ctl.bars, true);
    for (int j = 0; j < kOGroups; ++j) {
      mbar_init(smem_u32(&ctl.o_acc_part[j]), 1);
      for (int h = 0; h < kOParts; ++h) mbar_init(smem_u32(&ctl.o_act_full[kOParts * j + h]), 1);
      mbar_init(smem_u32(&ctl.o_sf_full[j]), 1);
      // One arrival (this CTA's arming with the group's bytes) plus the other split's asynchronous stores' transaction
      // bytes; a group without chunks of this CTA is never armed nor waited.
      mbar_init(smem_u32(&ctl.o_xchg[j]), 1u);
    }
    mbar_init(smem_u32(&ctl.o_peer_free), 1);
    mbar_init(smem_u32(&ctl.o_sfa_full), 1);
    mbar_init(smem_u32(&ctl.o_wo_moved), 1);
    mbar_init(smem_u32(&ctl.o_wo_slot0), 1);
    mbar_init(smem_u32(&ctl.attn_done), 1);
    mbar_init(smem_u32(&ctl.merge_done), kWorkerWarps);
    mbar_fence_init();
    // ATTN and its merge ran in the previous kernel: this CTA's tensor memory is free for the Wo copies at once.
    mbar_arrive(smem_u32(&ctl.attn_done));
    mbar_arrive_count(smem_u32(&ctl.merge_done), kWorkerWarps);
    prefetch_tensormap(&p.tm_wo);
    prefetch_tensormap(&p.tm_o);
    // The Wo item's blocks and scale atoms at once, ahead of the CTA barrier and the TMEM allocation (the ring's barriers
    // are this thread's own, initialized and fenced above).
    if (run_oproj)
      oproj::produce_oproj_wo<kDiag>(p, dl, make_ring(ring_mem, ctl.bars), scratch_u32, oit, 0u,
                                     smem_u32(&ctl.o_sfa_full));
  }
  if (warp == kMmaWarp) tmem_alloc(smem_u32(&ctl.tmem_base), kTmemCols);
  if (tid == 0) {
    ctl.attn_count = 0;  // (no ATTN ring items before the Wo items in this kernel)
    prefetch_line(oproj::mt_epoch_word(p, cta));  // (its mailbox word's line into L2; read after the wait)
  }
  tc_fence_before();
  cta_sync();
  tc_fence_after();
  cluster_arrive_relaxed();
  const uint32_t tmem = ctl.tmem_base;
  const Ring ring = make_ring(ring_mem, ctl.bars);
  bool clustered = false;
  if (warp == kProducerWarp) {
    if (lane == 0) {
      if (run_oproj)
        oproj::produce_oproj<kDiag>(p, dl, ring, scratch_u32, oit, 0u, smem_u32(&ctl.o_sfa_full),
                                    smem_u32(&ctl.o_act_full[0]), smem_u32(&ctl.o_sf_full[0]),
                                    smem_u32(&ctl.o_wo_moved), smem_u32(&ctl.o_wo_slot0),
                                    0ull);  // (its griddepcontrol.wait precedes the O image)
      else
        pdl_wait();
    }
    __syncwarp();
    cluster_wait();
    cluster_arrive_release();
  } else if (warp == kMmaWarp) {
    // The Wo item's MMAs token group by token group (once the issue thread moved the Wo blocks to tensor memory).
    if (run_oproj && elect_one())
      oproj::issue_oproj<kDiag>(p, dl, ring, tmem, scratch_u32, 0u, &ctl.attn_count, smem_u32(&ctl.o_act_full[0]),
                                smem_u32(&ctl.o_sf_full[0]), smem_u32(&ctl.o_sfa_full), smem_u32(&ctl.o_acc_part[0]),
                                smem_u32(&ctl.o_wo_moved), smem_u32(&ctl.o_wo_slot0), smem_u32(&ctl.attn_done),
                                smem_u32(&ctl.merge_done));
    __syncwarp();
    cluster_wait();
    cluster_arrive_release();
  } else {
    pdl_wait();  // (and the mailbox generation word, advanced by the NORM stage of this call)
    if (tid == 0) pdl_trigger();
    trace<kDiag>(p, 20, tid);  // DIAGMAP: OPROJ wait -> 20
    // This call's mailbox generation (every thread's own load: used only at the publish, after the products).
    const uint32_t calls = ld_relaxed_u32(oproj::mt_epoch_word(p, cta));
    if (run_oproj) {
      // The other CTA's barrier initializations are visible from here on (the exchange's arming and remote arrivals).
      cluster_wait();
      clustered = true;
      if (tid == 0) {
        // Arm the exchange barriers with the bytes the other split will store into this CTA's receive buffer (before it
        // may store: it waits for the peer_free arrival below), then release the buffer to it.
        for (int j = 0; j < kOGroups; ++j) {
          const int chunks = oproj::xchg_chunks(oit.split, j);
          if (chunks > 0) mbar_arrive_expect_tx(smem_u32(&ctl.o_xchg[j]), uint32_t(chunks) * oproj::kXchgChunkBytes);
        }
        mbar_arrive_remote(cluster_map(smem_u32(&ctl.o_peer_free), uint32_t(1 - oit.split)));
      }
      oproj::reduce_publish<kDiag>(p, dl, scratch, tmem, oit, int(calls % uint32_t(mailbox::kGenerations)),
                                   smem_u32(&ctl.o_acc_part[0]),
                                   smem_u32(&ctl.o_xchg[0]), smem_u32(&ctl.o_peer_free), tid, warp, lane);
      trace<kDiag>(p, 13, tid);
    }
    // Exit guard: this thread's arrival after its last cluster access (the receive waits passed). (relaxed: the split
    // exchange's stores and remote arrivals completed on the receivers' barriers, which they waited before arriving here;
    // the mailbox publish is read only by FINAL, after this kernel completed.)
    if (!clustered) cluster_wait();
    cluster_arrive_relaxed();
  }
  // Exit guard (phase 2): the other CTA of the cluster passed its receive waits.
  cluster_wait();
  tc_fence_before();
  cta_sync();
  if (warp == kMmaWarp) {
    tc_fence_after();
    tmem_free(tmem, kTmemCols);
    trace<kDiag>(p, 19, lane);  // DIAGMAP: CTA exit
  }
}

// ======================================= FINAL =======================================
// One token per CTA (mega CTAs kFinalCtaBase + token): the four ranks' mailbox units of the token polled (the only
// cross-kernel poll: the other ranks' OPROJ publishes, cross-GPU), the rank-ordered FP32 sum + residual, the post
// RMSNorm, BF16 outputs, then the local copies re-poisoned. No dynamic shared memory and at most 64 registers per
// thread: a FINAL CTA fits next to an OPROJ CTA on its SM, so every FINAL CTA is resident (its residual / gamma loads
// done, waiting) while OPROJ runs.
template <bool kDiag>
__global__ __launch_bounds__(kWorkerThreads, 2) void stage_final(const __grid_constant__ Params p) {
  __shared__ float warp_sq[oproj::kFinalWarps];  // (final_token's norm warp sums)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int token = int(blockIdx.x), cta = kFinalCtaBase + token;
  const bool run_final = !kDiag || (p.phase_mask & kPhFinal) != 0;
  Deadline<kDiag> dl;
  dl.start(p);
  if (tid == 0) prefetch_line(oproj::mt_epoch_word(p, cta));  // (its mailbox word's line into L2; read after the wait)
  // The token's residual row and the post-norm gammas (inputs of the call) into registers before the wait.
  oproj::FinalInputs in;
  if (run_final) oproj::final_load(p, token, tid, in);
  pdl_wait();  // (the local OPROJ publish and the mailbox generation word of this call)
  if (tid == 0) pdl_trigger();
  trace<kDiag>(p, 9, tid, cta);  // DIAGMAP: FINAL wait -> 9
  const int stage = int(ld_relaxed_u32(oproj::mt_epoch_word(p, cta)) % uint32_t(mailbox::kGenerations));
  if (run_final) {
    oproj::final_token<kDiag>(p, dl, warp_sq, token, stage, tid, warp, lane, in);
    trace<kDiag>(p, 14, tid, cta);
  }
}

}  // namespace attention_b9_12::ATTENTION_NS
