/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// The non-mega form of the tensor-core Attention (three to eight requests per call): the OPs of the persistent
// kernel's chain as separate stage kernels chained with programmatic dependent launch (PDL). A call is a fixed sequence
//   NORM -> PROJ -> FIN -> SCORE -> TOPK_ATTN (B3/4: + COMBINE; B6..8: row pairs incl. the pair merge) -> OPROJ -> FINAL
//   (B5: ... SCORE -> TOPK -> ATTN -> COMBINE -> OPROJ -> FINAL)
// Every cross-CTA dependency of the persistent kernel between two OPs (arrival counters, polled records) is a kernel
// boundary: a stage kernel reads its predecessors' outputs after griddepcontrol.wait (pdl_sync), and every block calls it,
// so each stage completes after all earlier stages of the call. Before the wait a stage kernel only does
// predecessor-independent work: barrier init, TMEM allocation, tensor-map prefetch, weight / cache-page copies of pages
// this call does not write, page-table and L2 prefetches. Dependencies inside one CTA (TOPK -> ATTN of the row-aligned
// groups and row pairs) or inside one cluster through DSMEM (row-pair merge, OPROJ split exchange, FINAL halves) stay
// inside a stage kernel. Block b of a stage kernel runs the role of CTA Params::cta_map[b] of the persistent kernel's role
// table (config.cuh) with the same OP device code (collective/*), so the outputs are bitwise those of the
// persistent kernel.
#pragma once

#include "../collective/tc_proj.cuh"
#include "../collective/tc_oproj.cuh"

namespace attention_b3_8::ATTENTION_NS {

struct SharedControl {
  uint64_t bars[2 * kRingSlots];
  uint64_t kv_bars[2 * attn::kKvRingSlots];  // TOPK_ATTN: the K / V ring's full / empty barriers (attn::KvRing)
  uint64_t sfa_full;  // the PROJ item's weight scale atoms landed (one transaction count)
  uint64_t act_full[2];  // the PROJ item's activation: [0] box 0 + scale atoms, [1] box 1 (K blocks 4..7)
  uint64_t acc_part[kMaxProjParts];  // the PROJ accumulator parts are complete (tensor-core commits)
  uint64_t dq_ready[kGroups * kScoreStages];  // SCORE: the group's four warps decoded a page into operand stage s
  uint64_t mma_done[kGroups * kScoreStages];  // SCORE: the group's page product is in accumulator stage s
  uint64_t work_ready;         // kv (+ SCORE: the range and its physical pages; OPROJ: mt_stage) are in shared memory
  uint64_t qi_staged;          // SCORE: the QI tile is in shared memory (the issue threads' first products wait)
  uint64_t ki_full[kKiBufs];  // SCORE's KI page buffers (one full barrier per buffer)
  uint64_t side_free;              // SCORE: the side KI buffers may be written (arrived at the entry)
  uint64_t o_sfa_full;              // OPROJ: as sfa_full for the Wo item
  uint64_t o_acc_part[kMaxProjParts];  // OPROJ: as acc_part
  uint64_t o_act_full[2];            // OPROJ: as act_full
  uint64_t topk_done;  // TOPK CTAs: the row's 16 selected physical pages are in topk_phys (16 arrivals)
  uint64_t epoch;      // this call's epoch (record tags)
  uint32_t tmem_base;
  int topk_phys[kTopK];
  int topk_ids[kTopK];  // TOPK CTAs: the row's 16 selected logical pages (-1: none), with topk_phys
  int kv[kBatch];
  ScoreWork score;
  uint64_t attn_list;  // ATTN: this CTA's item list is in shared memory (the workers built it)
  uint64_t attn_qk;    // ATTN: an item's QK product is in tensor memory (one commit per item)
  uint64_t attn_pv;    // ATTN: an item's PV product is in tensor memory (one commit per item)
  uint64_t attn_gqk[kGroups];  // ATTN group items: the group's QK products are in tensor memory
  uint64_t attn_gpv[kGroups];  // ATTN group items: the group's PV product of a row is in tensor memory
  int attn_count;
  int attn_joint;  // ATTN: the leading items of the list that run on all four groups
  attn::AttnItem attn_items[kMaxAttnItems];
  int mt_stage;                      // multi-token mailbox generation of this call (OPROJ publish, FINAL)
  uint64_t o_recv;  // OPROJ: the peer split's partial of this CTA's reduced half landed (kORecvBytes of st.async)
  uint64_t pair_free;    // row clusters: the peers' receive regions are free (one remote arrival per peer after its items)
  uint64_t pair_full;    // row clusters: the peers' words of this CTA's heads landed (kPairRecvBytes of bulk copies)
  uint64_t stats_full;   // row clusters: the peers' statistics of this CTA's heads landed in peer_stats (st.async)
  // row clusters: (m, l) of the other ranks' slots, this CTA's heads [peer_index][local slot][head of the rank]
  alignas(16) uint2 peer_stats[(kRowCtas - 1) * kPairSlots * kRankHeads];
  uint64_t final_recv;  // FINAL: the peer half's sum of squares landed (4 bytes of st.async)
  uint32_t final_peer_sq;  // FINAL: the peer half's sum of squares (FP32 bits)
};

// The PROJ stage kernel's control block (its fields of SharedControl only): a small static footprint lets a FIN block
// (next stage, 512 threads, 24 KB) be resident beside a PROJ block also at six to eight requests, so FIN's prologue
// overlaps PROJ and its blocks need no launch after PROJ.
struct ProjControl {
  uint64_t bars[2 * kRingSlots];
  uint64_t sfa_full;
  uint64_t act_full[2];
  uint64_t acc_part[kMaxProjParts];
  uint32_t tmem_base;
};

namespace stage {

// ---- the stage table of this request count ------------------------------------------------
enum Kind : int { kNorm = 0, kProj, kFin, kScore, kTopk, kAttn, kTopkAttn, kCombine, kOproj, kFinal };
constexpr int kCount = kRowPair ? 7 : kRowAligned ? 8 : 9;
static_assert(kCount <= kMaxStages, "the stage list fits the plan's parameter copies");
// Stage i of a call.
__host__ __device__ constexpr int kind(int i) {
  return kRowPair      ? (i < 4 ? i : i == 4 ? kTopkAttn : i == 5 ? kOproj : kFinal)
         : kRowAligned ? (i < 4 ? i : i == 4 ? kTopkAttn : i == 5 ? kCombine : i == 6 ? kOproj : kFinal)
                       : (i < 6 ? i : i == 6 ? kCombine : i == 7 ? kOproj : kFinal);
}
constexpr int kCombineWarps = (attn::kCombineTasks + kGrid - 1) / kGrid;  // COMBINE: task t = cta + kGrid warp
// OPROJ blocks that find an SM left idle by the row-pair TOPK_ATTN stage (cluster pairs); all of them at three requests.
constexpr int kOprojEarlyFit = kRowPair ? ((kGrid - kRowPairCtas) & ~1) : 0;
constexpr int kOprojEarly = kOprojEarlyFit < kOprojItems ? kOprojEarlyFit : kOprojItems;
// OPROJ blocks issue their Wo copies before the CTA setup barrier with at most 32 tokens (three or four requests).
constexpr bool kOprojEarlyWeights = kTokens <= 32;
constexpr int kFinalBlock = oproj::kFinalThreads + 32;                    // FINAL threads + the state warp
static_assert(oproj::kFinalWarps * 32 + 32 == kFinalBlock, "the state warp is FINAL's last warp");
// Blocks of each stage kernel (= the persistent kernel's CTAs with that role).
__host__ __device__ constexpr int grid(int k) {
  return k == kNorm      ? kNormCtas
         : k == kProj    ? kProjItems
         : k == kFin     ? 12 * kBatch
         : k == kScore   ? kGrid
         : k == kTopk    ? kRows * kBatch
         : k == kAttn    ? kAttnGroup * kBatch
         : k == kTopkAttn ? (kRowPair ? kRowPairCtas : kAttnGroup * kBatch)
         : k == kCombine ? kGrid
         : k == kOproj   ? kOprojItems
                         : 2 * kTokens;
}
// The persistent kernel's CTA of block i (FIN: the QI / KI finishers first, then Q heads and K / V).
__host__ __device__ constexpr int cta(int k, int i) {
  return k == kNorm    ? kNormCtaBase + i
         : k == kFin   ? (i < 2 * kBatch ? kIdxFinishBase + i : kQFinishBase + (i - 2 * kBatch))
         : k == kTopk  ? (i / kRows) * kAttnGroup + kTopkGroupBase + i % kRows
         : k == kFinal ? kFinalCtaBase + i
                       : i;
}
__host__ __device__ constexpr int block(int k) {
  return k == kNorm ? kWorkerThreads
         : k == kFin ? kWorkerThreads + 32  // the 16 finisher warps + the KI prefetch warp
         : k == kCombine ? 32 * kCombineWarps : k == kFinal ? kFinalBlock : kBlock;
}
__host__ __device__ constexpr bool cluster(int k) { return k == kOproj || k == kFinal || (k == kTopkAttn && kRowPair); }
// Dynamic shared memory: the ring (stages that stream through it) + the stage's scratch + 1024 B alignment slack.
constexpr uint32_t kFinScratch = proj::kFinExchange + kConsumerWarps * 32 * proj::kHalfSplits * 4 * 4;
static_assert(proj::kFinExchange == 0u, "FIN's scratch is the split exchange alone");
constexpr uint32_t kTopkScratch = score::kTopkTable + kMaxPages * 4 + 16;  // (+ the table's alignment shift)
constexpr uint32_t kAttnScratch = kAttnScratchBytes > kTopkScratch ? kAttnScratchBytes : kTopkScratch;
constexpr uint32_t kOprojScratch = oproj::kOWeightScale + kOprojBlocks * kSfAtomBytes;
__host__ __device__ constexpr uint32_t smem(int k) {
  return k == kNorm      ? 1024u + 1024u
         : k == kProj    ? kRingBytes + kProjScratchBytes + 1024u
         : k == kFin     ? kFinScratch + 16u  // 16-byte alignment slack (float4 exchange)
         : k == kScore   ? kRingBytes + kScoreScratchEnd + 1024u
         : k == kTopk    ? kTopkScratch + 1024u
         : k == kAttn || k == kTopkAttn ? kRingBytes + kAttnScratch + 1024u
         : k == kCombine ? 0u
         : k == kOproj   ? kRingBytes + kOprojScratch + 1024u
                         : 0u;  // FINAL: static shared memory only (oproj::FinalSmem)
}
constexpr bool smem_ok() {
  for (int k = kNorm; k <= kFinal; ++k)
    if (smem(k) > kDynamicSmemAlloc) return false;
  return true;
}
static_assert(smem_ok(), "every stage's shared memory fits the persistent kernel's");
static_assert(kAttnScratch <= kScratchBytes && attn::kGScratchEnd <= kAttnScratch, "ATTN's scratch fits");
static_assert(proj::kSumsq + kConsumerWarps * 4 <= 1024u, "NORM's statistic fits its scratch");
constexpr bool map_ok() {
  // FIN covers every finisher task once; TOPK (B5) covers every TOPK CTA once.
  for (int i = 0; i < 12 * kBatch; ++i)
    if (finish_task(cta(kFin, i)).nh == 0) return false;
  int topk = 0;
  for (int c = 0; c < kGrid; ++c) topk += is_topk_cta(c) ? 1 : 0;
  if (!kRowPair && !kRowAligned) {
    if (topk != kRows * kBatch) return false;
    for (int i = 0; i < kRows * kBatch; ++i)
      if (!is_topk_cta(cta(kTopk, i)) || topk_cta_row(cta(kTopk, i)) != i) return false;
  }
  return kFinalCtaBase % 2 == 0 && kOprojItems % 2 == 0 && kRowPairCtas % 2 == 0;
}
static_assert(map_ok(), "the stage CTA maps cover the persistent kernel's roles");
// Diagnostics: stage kind k stamps its start at trace id kTraceStage0 + k (after the OP ids 0 .. 21).
constexpr int kTraceStage0 = 22;
static_assert(kTraceStage0 + kFinal < 32, "the stage stamps fit a trace row");

// ---- common pieces ----------------------------------------------------------------------
__device__ __forceinline__ uint8_t *align1024(uint8_t *p) { return p + ((1024u - (smem_u32(p) & 1023u)) & 1023u); }
// The call epoch (record tags): word 0 of the arena's epoch region, advanced once per call by the FINAL stage (after
// its griddepcontrol.wait: every other stage of the call has completed and read it); read by every stage (epoch + 1)
// before its wait (the previous call, which advanced it, completed before this call's first stage kernel started).
__device__ __forceinline__ uint64_t *call_epoch_word(const Params &p) {
  return reinterpret_cast<uint64_t *>(p.arena + arena::kEpochs);
}
__device__ __forceinline__ bool phase_on(const Params &p, uint32_t bits) { return (p.phase_mask & bits) == bits; }
template <bool kDiag>
__device__ __forceinline__ void stamp_start(const Params &p, int k, int tid) {
  trace<kDiag>(p, kTraceStage0 + k, tid);
}
// Every tensor-memory access of the CTA is complete before the allocating warp frees it (576-thread stage kernels).
__device__ __forceinline__ void tmem_teardown(uint32_t tmem, int warp) {
  tc_fence_before();
  cta_sync();
  if (warp == kMmaWarp) {
    tc_fence_after();
    tmem_free(tmem, kTmemCols);
  }
}

// The PROJ producer lane: the item's weight scale atoms (one bulk copy) and its weight blocks, two K128 blocks per ring
// slot (weights: before the wait; the ring holds all of an item's blocks), then, after griddepcontrol.wait (the NORM
// stage kernel wrote the activation), the activation image of the item's K blocks (TMA, 128B swizzle) and its scale
// atoms.
template <bool kDiag>
__device__ __forceinline__ void produce_proj(const Params &p, const Deadline<kDiag> &dl, const Ring &ring,
                                             ProjControl &ctl, uint32_t scratch_u32, const ProjItem &it) {
  const uint64_t policy = l2_evict_first();
  const uint32_t sfa_bytes = uint32_t(it.blocks) * kSfAtomBytes;
  mbar_arrive_expect_tx(smem_u32(&ctl.sfa_full), sfa_bytes);
  bulk_g2s(scratch_u32 + kWeightScale,
           p.proj_sf + (size_t(it.head) * kHiddenBlocks + it.block0) * kSfAtomBytes, sfa_bytes,
           smem_u32(&ctl.sfa_full), policy);
  // The weight blocks of activation box 0 before the wait; those of box 1 after box 0's copy (its MMAs then need not
  // wait for the copy queue to drain the whole item's weights first).
  auto weights = [&](int b_lo, int b_hi) {
    for (int b = b_lo; b < b_hi; b += kBlocksPerSlot) {
      const uint32_t item = uint32_t(b / kBlocksPerSlot);
      const uint32_t slot = ring_reserve<kDiag>(p, dl, ring, item);
      ring_expect(ring, item, kSlotBytes);
      tma_load_3d(slot, &p.tm_proj, 0, it.head * kTileM, it.block0 + b, ring.full_bar(item), policy);
    }
  };
  const int box0 = it.blocks < kXqBoxBlocks ? it.blocks : kXqBoxBlocks;
  weights(0, box0);
  pdl_sync();
  trace_here<kDiag>(p, 2);  // diagnostics: the NORM stage complete (PROJ producer)
  fence_proxy_async_global();
  // (Normal priority: the activation was just written by the NORM stage and is read from L2 by every head tile;
  // an evict_last hint measured slower under cold-L2 timing.)
  const uint64_t keep = l2_evict_normal();
  // Box 0 with every scale atom on act_full[0], box 1 on act_full[1]: the MMAs of box 0 start first.
  for (int b = 0; b < it.blocks; b += kXqBoxBlocks) {
    const uint32_t act = smem_u32(&ctl.act_full[b / kXqBoxBlocks]);
    mbar_arrive_expect_tx(act, uint32_t(kXqBoxBlocks * kTokens * 128) + (b == 0 ? sfa_bytes : 0u));
    tma_load_3d(scratch_u32 + kActImage + uint32_t(b) * (kTokens * 128), &p.tm_xq, 0, 0, it.block0 + b, act, keep);
    if (b == 0) {
      bulk_g2s(scratch_u32 + kActScale, p.arena + arena::kXqAtoms + size_t(it.block0) * kSfAtomBytes, sfa_bytes, act,
               keep);
      weights(box0, it.blocks);
    }
  }
}

// The FIN stage's prefetch warp (FIN block j): the first kFinKiPages pages of every SCORE block's range (the pages its
// producer copies first) into L2, pair (SCORE block c, range page k) = j + 12 B t on lane t; and, when every request's
// visible pages fit the small K / V budget (attn::kv_prefetch_all: the TOPK_ATTN stage copies its selection from them),
// visible K / V page j + 12 B t of the concatenated requests. Inputs only (request lengths, the page tables, cache pages
// this call does not write: pages from new_row_page on are skipped; FIN's K / V finishers bring the local page after
// their wait). The FIN blocks start beside PROJ while its box-1 weights still stream from HBM: the addresses are resolved
// at once, the prefetches are issued kFinKiDelayNs after the block's start (HBM then idles until SCORE's copies, and the
// K / V pages no longer stream at the TOPK_ATTN stage's start, beside its TopK loads), and they complete long before the
// FIN stage does (its completion gates SCORE's wait).
constexpr int kFinKiPages = 4;
constexpr unsigned long long kFinKiDelayNs = 2000ull;
static_assert(attn::kKvPrefetchPages <= 12 * kBatch * 32, "one prefetch lane per K / V page of a short call");
__device__ __forceinline__ void prefetch_score_ki(const Params &p, int j, int lane, unsigned long long start) {
  const int kv_mine = lane < kBatch ? __ldg(p.kv_len + lane) : 0;
  int kv[kBatch];
  int total = 0;
#pragma unroll
  for (int b = 0; b < kBatch; ++b) {
    kv[b] = __shfl_sync(0xffffffffu, kv_mine, b);
    total += history_pages(kv[b]);
  }
  constexpr int kFinBlocks = 12 * kBatch;
  const int q = j + kFinBlocks * lane;
  int ki_physical = -1;
  {
    const int c = q / kFinKiPages, k = q % kFinKiPages;
    const int g = c < kGrid && total > 0 ? score_cum(total, c) + k : 0;  // global history page (requests concatenated)
    if (c < kGrid && total > 0 && g < score_cum(total, c + 1)) {
      int request = -1, logical = 0, fresh = 0;
#pragma unroll
      for (int b = 0, base = 0; b < kBatch; ++b) {
        const int n = history_pages(kv[b]);
        if (request < 0 && g < base + n) {
          request = b;
          logical = g - base;
          fresh = new_row_page(kv[b]);
        }
        base += n;
      }
      if (request >= 0 && logical < fresh)
        ki_physical = __ldg(p.indexer_table + p.indexer_table_stride * request + logical);
    }
  }
  int kv_physical = -1;
  if (attn::kv_prefetch_all(kv) && phase_on(p, kPhAttn)) {
    int g = q;  // visible page g of the concatenated requests
#pragma unroll 1
    for (int b = 0; b < kBatch; ++b) {
      const int vis = visible_pages(kv[b], kRows - 1);
      if (g < vis) {
        if (g < new_row_page(kv[b])) kv_physical = __ldg(p.kv_indices + p.kv_table_stride * b + g);
        break;
      }
      g -= vis;
    }
  }
  if (ki_physical < 0 && kv_physical < 0) return;
  while (globaltimer() < start + kFinKiDelayNs) __nanosleep(256);
  if (ki_physical >= 0) {
    prefetch_l2(p.ki_data + int64_t(ki_physical) * p.ki_data_stride, kPageDataBytes);
    prefetch_l2(p.ki_scale + int64_t(ki_physical) * p.ki_scale_stride, kPageScaleBytes);
  }
  if (kv_physical >= 0) score::prefetch_kv_page(p, kv_physical);
}

}  // namespace stage

// ---- NORM: (token, slice) task of CTA kNormCtaBase + b; the call's first stage kernel (plain launch) ----
template <bool kDiag>
__global__ __launch_bounds__(kWorkerThreads, 1) void k_norm(const __grid_constant__ Params p) {
  extern __shared__ uint8_t dyn_smem[];
  __shared__ volatile uint32_t loads_done;
  uint8_t *scratch = stage::align1024(dyn_smem);
  const int cta = stage_cta(p), tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  trace<kDiag>(p, 0, tid);  // diagnostics: the call's entry (its first stage kernel)
  stage::stamp_start<kDiag>(p, stage::kNorm, tid);
  if (!stage::phase_on(p, kPhProj)) {
    pdl_sync();
    return;
  }
  const int c = cta - kNormCtaBase, token = c % kTokens, slice = c / kTokens;
  proj::NormLoads in;
  proj::norm_load(p, token, slice, tid, in);
  // No predecessor (the wait returns at once); the trigger lets the PROJ blocks start their weight copies.
  pdl_sync();
  proj::norm_slice(p, scratch, token, slice, tid, warp, lane, in, &loads_done);
  trace<kDiag>(p, 1, tid);  // diagnostics: NORM end
}

// ---- PROJ: one (head tile, K split) item per CTA 0 .. kProjItems - 1: the accumulator as FP32 partials ----
template <bool kDiag>
__global__ __launch_bounds__(kBlock, 1) void k_proj(const __grid_constant__ Params p) {
  extern __shared__ uint8_t dyn_smem[];
  __shared__ __align__(16) ProjControl ctl;
  uint8_t *ring_mem = stage::align1024(dyn_smem);
  const uint32_t scratch_u32 = smem_u32(ring_mem + kRingBytes);
  const int cta = stage_cta(p), tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  stage::stamp_start<kDiag>(p, stage::kProj, tid);
  if (!stage::phase_on(p, kPhProj)) {
    pdl_sync();
    return;
  }
  const ProjItem it = proj_item(cta);
  if (tid == kProducerWarp * 32) {
    ring_init(ctl.bars, true);
    mbar_init(smem_u32(&ctl.sfa_full), 1);
    mbar_init(smem_u32(&ctl.act_full[0]), 1);
    mbar_init(smem_u32(&ctl.act_full[1]), 1);
    for (int j = 0; j < kMaxProjParts; ++j) mbar_init(smem_u32(&ctl.acc_part[j]), 1);
    mbar_fence_init();
    prefetch_tensormap(&p.tm_proj);
    prefetch_tensormap(&p.tm_xq);
  }
  if (warp == kMmaWarp) tmem_alloc(smem_u32(&ctl.tmem_base), kTmemCols);
  tc_fence_before();
  cta_sync();
  tc_fence_after();
  const uint32_t tmem = ctl.tmem_base;
  Deadline<kDiag> dl;
  dl.start(p);
  const Ring ring = make_ring(ring_mem, ctl.bars);
  if (warp == kProducerWarp) {
    if (elect_one()) stage::produce_proj<kDiag>(p, dl, ring, ctl, scratch_u32, it);
    __syncwarp();
    pdl_sync();
  } else if (warp == kMmaWarp) {
    pdl_sync();
  } else {
    proj::run_proj_parts<kDiag>(p, dl, ring, tmem, scratch_u32, it, smem_u32(&ctl.act_full[0]),
                                smem_u32(&ctl.sfa_full), smem_u32(&ctl.acc_part[0]), 0u, kWeightScale, warp, lane);
    trace<kDiag>(p, 4, tid);  // diagnostics: PROJ accumulator landed
    pdl_sync();
    proj::store_partials(p, tmem, it, warp, lane);
  }
  stage::tmem_teardown(tmem, warp);
}

// ---- FIN: the head-finisher task of a QI / KI, Q head pair or K / V CTA (all 16 worker warps) ----
template <bool kDiag>
__global__ __maxnreg__(48) void k_fin(const __grid_constant__ Params p) {
  extern __shared__ uint8_t dyn_smem[];
  __shared__ uint32_t s_tag;
  uint8_t *scratch = dyn_smem + ((16u - (smem_u32(dyn_smem) & 15u)) & 15u);
  const int cta = stage_cta(p), tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  stage::stamp_start<kDiag>(p, stage::kFin, tid);
  pdl_trigger();  // the next stage kernel may launch once every block of this one started
  if (!stage::phase_on(p, kPhProj)) {
    pdl_sync();
    return;
  }
  if (warp == kWorkerWarps) {
    // The prefetch warp (no finisher role, outside the worker barrier): SCORE's first KI pages into L2.
    if (stage::phase_on(p, kPhScore)) stage::prefetch_score_ki(p, int(blockIdx.x), lane, globaltimer());
    pdl_sync();
    return;
  }
  const FinishTask task = finish_task(cta);
  // The request's KI page table (an input, not written in this call) into L2, one twelfth per FIN block of the request
  // (j = the block's finisher index within its request): the SCORE blocks dispatched late (when the FIN blocks exit)
  // then read their page-table entries from L2 instead of HBM. One thread; before the wait (FIN blocks are resident
  // beside PROJ, so the delay of this warp's own input loads is off the critical path).
  if (tid == 32 && stage::phase_on(p, kPhScore)) {
    const int j = cta >= kIdxFinishBase ? (cta - kIdxFinishBase) % 2
                  : cta < kKvFinishBase ? 2 + (cta - kQFinishBase) % 8
                                        : 10 + (cta - kKvFinishBase) % 2;
    const int pages = history_pages(__ldg(p.kv_len + task.request)), chunk = (pages + 11) / 12;
    const int first = j * chunk, end = min(pages, first + chunk);
    const uintptr_t row = reinterpret_cast<uintptr_t>(p.indexer_table + p.indexer_table_stride * task.request);
    const uintptr_t lo = (row + uintptr_t(first) * 4 + 15) & ~uintptr_t(15), hi = (row + uintptr_t(end) * 4) & ~uintptr_t(15);
    if (end > first && hi > lo) prefetch_l2(reinterpret_cast<const void *>(lo), uint32_t(hi - lo));
  }
  // The request's attention page table (kv_indices, the pages its last row sees; an input) into L2 as well, kept there
  // (evict_last) through the SCORE stream, one twelfth per FIN block: the TOPK_ATTN blocks copy their row's table when
  // they start (as the SCORE blocks leave, while HBM may still serve the SCORE tail), and the selection waits for it.
  if (tid == 64 && stage::phase_on(p, kPhTopk)) {
    const int j = cta >= kIdxFinishBase ? (cta - kIdxFinishBase) % 2
                  : cta < kKvFinishBase ? 2 + (cta - kQFinishBase) % 8
                                        : 10 + (cta - kKvFinishBase) % 2;
    const int pages = visible_pages(__ldg(p.kv_len + task.request), kRows - 1), chunk = (pages + 11) / 12;
    const int first = j * chunk, end = min(pages, first + chunk);
    const uintptr_t row = reinterpret_cast<uintptr_t>(p.kv_indices + p.kv_table_stride * task.request);
    const uintptr_t lo = (row + uintptr_t(first) * 4 + 15) & ~uintptr_t(15), hi = (row + uintptr_t(end) * 4) & ~uintptr_t(15);
    if (end > first && hi > lo) prefetch_l2(reinterpret_cast<const void *>(lo), uint32_t(hi - lo));
  }
  // The finisher's per-token inputs (gammas, slot, RoPE row) and the call epoch depend on no stage.
  proj::FinInputs fin;
  proj::fin_prefetch(p, proj::fin_head(task, warp >> 3), (warp & 7) + kRows * task.request, lane, fin);
  if (tid == 0) s_tag = uint32_t(*stage::call_epoch_word(p) + 1ull);
  worker_sync();
  const uint32_t tag = s_tag;
  Deadline<kDiag> dl;
  dl.start(p);
  pdl_sync();
  proj::qkfin_records<kDiag>(p, dl, task, fin, scratch, tag, tid);
  worker_sync();
  trace<kDiag>(p, task.heads[0] >= kHeadQi ? 7 : 8, tid);  // diagnostics: finish records (7 QI/KI, 8 Q / K / V)
}

// ---- SCORE: the CTA's range of history pages (score_work of the request lengths) on the four worker groups ----
// At most 64 registers: beside a FIN block (512 x 48) every SM sub-partition holds its warps of both (16384 registers).
template <bool kDiag>
__global__ __maxnreg__(64) void k_score(const __grid_constant__ Params p) {
  extern __shared__ uint8_t dyn_smem[];
  __shared__ __align__(16) SharedControl ctl;
  uint8_t *ring_mem = stage::align1024(dyn_smem);
  uint8_t *scratch = ring_mem + kRingBytes;
  const uint32_t scratch_u32 = smem_u32(scratch);
  const int cta = stage_cta(p), tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  stage::stamp_start<kDiag>(p, stage::kScore, tid);
  if (!stage::phase_on(p, kPhScore)) {
    pdl_sync();
    return;
  }
  int *score_pages = reinterpret_cast<int *>(scratch + kScorePages);
  if (tid == kProducerWarp * 32) {
    ring_init(ctl.bars, true);
    mbar_init(smem_u32(&ctl.work_ready), 1);
    mbar_init(smem_u32(&ctl.qi_staged), 1);
    for (int s = 0; s < kKiBufs; ++s) mbar_init(smem_u32(&ctl.ki_full[s]), 1);
    mbar_init(smem_u32(&ctl.side_free), 1);
    for (int g = 0; g < kGroups * kScoreStages; ++g) {
      mbar_init(smem_u32(&ctl.dq_ready[g]), kGroupWarps);
      mbar_init(smem_u32(&ctl.mma_done[g]), 1);
    }
    mbar_fence_init();
    mbar_arrive(smem_u32(&ctl.side_free));  // no PROJ / finisher scratch in this stage: the side KI buffers are free
    prefetch_tensormap(&p.tm_ki);
  }
  uint64_t epoch_prev = 0ull;
  int kv_lane = 0;
  if (warp == kMmaWarp) {
    // (The state loads first: their latency overlaps the allocation.)
    if (lane == 0) epoch_prev = *stage::call_epoch_word(p);
    if (lane < kBatch) kv_lane = __ldg(p.kv_len + lane);
    tmem_alloc(smem_u32(&ctl.tmem_base), kTmemCols);
  }
  tc_fence_before();
  cta_sync();
  tc_fence_after();
  const uint32_t tmem = ctl.tmem_base;
  Deadline<kDiag> dl;
  dl.start(p);
  const Ring ring = make_ring(ring_mem, ctl.bars);
  const score::KiRing ki{smem_u32(ring_mem), scratch_u32 + kKiSide, smem_u32(&ctl.ki_full[0])};
  if (warp == kProducerWarp) {
    if (elect_one()) {
      mbar_wait<kDiag>(p, dl, 0x740u, smem_u32(&ctl.work_ready), 0u);
      // The range's first pages go to L2 while this thread waits (paced), and on through the issue loop of groups 2
      // and 3 until the groups start decoding.
      score::KiPrefetch pf{score_pages, 0, min(ctl.score.pages, score::kKiPrefetchPages), 0u, 0ull};
      score::produce_score<kDiag>(p, dl, ring, ki, ctl.score, ctl.kv, score_pages, 0u, smem_u32(&ctl.side_free), pf);
      // Then the products of worker groups 2 and 3 (the issue thread serves groups 0 and 1).
      score::issue_score<kDiag>(p, dl, tmem, scratch_u32, ctl.score, ki, score_pages, ctl.kv,
                                smem_u32(&ctl.dq_ready[0]), smem_u32(&ctl.mma_done[0]), smem_u32(&ctl.qi_staged), 2,
                                &pf);
    }
    __syncwarp();
    pdl_sync();
  } else if (warp == kMmaWarp) {
    // The request lengths, this CTA's SCORE range and its physical KI pages (the whole warp; the producer's copies and
    // the workers wait for work_ready).
    if (lane == 0) ctl.epoch = epoch_prev + 1ull;
    if (lane < kBatch) ctl.kv[lane] = kv_lane;
    __syncwarp();
    if (lane == 0) {
      score_work(ctl.kv, cta, ctl.score);
      // A block without SCORE pages lets the TOPK_ATTN grid launch now (its blocks are then dispatched as the SCORE blocks
      // leave, without a launch latency); a block with pages triggers at the end of its range (pdl_sync).
      if (ctl.score.pages == 0) pdl_trigger();
    }
    __syncwarp();
    {
      // Sixteen page-table loads in flight per lane (one round trip per batch of 512 pages).
      const ScoreWork &w = ctl.score;
      for (int s = 0; s < w.segs; ++s) {
        const int count = w.seg[s].count, local = w.seg[s].local;
        const int *src = p.indexer_table + p.indexer_table_stride * w.seg[s].request + w.seg[s].first;
        for (int j0 = lane; j0 < count; j0 += 32 * 16) {
          int v[16];
#pragma unroll
          for (int u = 0; u < 16; ++u) v[u] = j0 + 32 * u < count ? __ldg(src + j0 + 32 * u) : 0;
#pragma unroll
          for (int u = 0; u < 16; ++u)
            if (j0 + 32 * u < count) score_pages[local + j0 + 32 * u] = v[u];
        }
      }
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(smem_u32(&ctl.work_ready));
    __syncwarp();
    if (elect_one())
      score::issue_score<kDiag>(p, dl, tmem, scratch_u32, ctl.score, ki, score_pages, ctl.kv,
                                smem_u32(&ctl.dq_ready[0]), smem_u32(&ctl.mma_done[0]), smem_u32(&ctl.qi_staged), 0);
    __syncwarp();
    pdl_sync();
  } else {
    mbar_wait<kDiag>(p, dl, 0x741u, smem_u32(&ctl.work_ready), 0u);
    const uint32_t tag = uint32_t(ctl.epoch);
    // (score_group's QI staging waits for the FIN stage: pdl_sync in stage_qi_tiles.)
    if (ctl.score.items > 0)
      score::score_group<kDiag>(p, dl, ki, scratch, tmem, ctl.score, smem_u32(&ctl.dq_ready[0]),
                                smem_u32(&ctl.mma_done[0]), smem_u32(&ctl.qi_staged), tag, warp / kGroupWarps,
                                warp % kGroupWarps, lane);
    pdl_sync();
    trace<kDiag>(p, 10, tid);  // diagnostics: SCORE end
  }
  stage::tmem_teardown(tmem, warp);
  if (cta < kNormCtaBase) trace<kDiag>(p, 0, tid);  // diagnostics: SCORE CTA exit (rows without a NORM role)
}

// ---- TOPK (generic request counts, B5): row topk_cta_row(cta) on the last kRows CTAs of each request's ATTN group ----
template <bool kDiag>
__global__ __launch_bounds__(kBlock, 1) void k_topk(const __grid_constant__ Params p) {
  extern __shared__ uint8_t dyn_smem[];
  __shared__ __align__(16) SharedControl ctl;
  uint8_t *scratch = stage::align1024(dyn_smem);
  const int cta = stage_cta(p), tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  stage::stamp_start<kDiag>(p, stage::kTopk, tid);
  pdl_trigger();  // the next stage kernel may launch once every block of this one started
  if (!stage::phase_on(p, kPhTopk)) {
    pdl_sync();
    return;
  }
  const int row = topk_cta_row(cta);
  if (tid == kProducerWarp * 32) {
    mbar_init(smem_u32(&ctl.topk_done), kTopK);
    mbar_init(smem_u32(&ctl.work_ready), 1);
    mbar_fence_init();
  }
  uint64_t epoch_prev = 0ull;
  int kv_lane = 0;
  if (warp == kMmaWarp) {
    if (lane == 0) epoch_prev = *stage::call_epoch_word(p);
    if (lane < kBatch) kv_lane = __ldg(p.kv_len + lane);
  }
  cta_sync();
  Deadline<kDiag> dl;
  dl.start(p);
  if (warp == kMmaWarp) {
    if (lane == 0) ctl.epoch = epoch_prev + 1ull;
    if (lane < kBatch) ctl.kv[lane] = kv_lane;
    __syncwarp();
    if (lane == 0) mbar_arrive(smem_u32(&ctl.work_ready));
    if (lane == 1) {  // the row's page-table entries into L2 (the selected pages are looked up after the selection)
      const int b = row / kRows;
      const uintptr_t first = reinterpret_cast<uintptr_t>(p.kv_indices + p.kv_table_stride * b);
      const uintptr_t lo = (first + 15) & ~uintptr_t(15);
      const uintptr_t hi = (first + uintptr_t(visible_pages(ctl.kv[b], row % kRows)) * 4) & ~uintptr_t(15);
      if (hi > lo) prefetch_l2(reinterpret_cast<const void *>(lo), uint32_t(hi - lo));
    }
    __syncwarp();
    // The K / V pages of the row's slots that other CTAs of the group serve (attn::one_row_item: slots kTopkSlots ..)
    // into L2 once the selection exists (the idle issue thread).
    if (elect_one() && stage::phase_on(p, kPhAttn) && visible_pages(ctl.kv[row / kRows], kRows - 1) > kTopK) {
      mbar_wait<kDiag>(p, dl, 0x743u, smem_u32(&ctl.topk_done), 0u);
      for (int s = attn::kTopkSlots; s < kTopK; ++s)
        if (ctl.topk_phys[s] >= 0) score::prefetch_kv_page(p, ctl.topk_phys[s]);
    }
    __syncwarp();
    pdl_sync();
  } else if (warp == kProducerWarp) {
    pdl_sync();
  } else {
    mbar_wait<kDiag>(p, dl, 0x741u, smem_u32(&ctl.work_ready), 0u);
    const uint32_t tag = uint32_t(ctl.epoch);
    score::topk_table_copy(p, scratch, row, ctl.kv, tid);  // input: before the wait
    pdl_sync();
    score::topk_row<kDiag>(p, scratch, row, ctl.kv, tag, tid, ctl.topk_phys, ctl.topk_ids, smem_u32(&ctl.topk_done),
                           true, true);
    trace<kDiag>(p, 11, tid);  // diagnostics: TOPK end
  }
  cta_sync();
}

// ---- ATTN (generic request counts, B5): this CTA's distinct pages of its request (the list from the TopK records) ----
template <bool kDiag>
__global__ __launch_bounds__(kBlock, 1) void k_attn(const __grid_constant__ Params p) {
  extern __shared__ uint8_t dyn_smem[];
  __shared__ __align__(16) SharedControl ctl;
  uint8_t *ring_mem = stage::align1024(dyn_smem);
  uint8_t *scratch = ring_mem + kRingBytes;
  const int cta = stage_cta(p), tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  stage::stamp_start<kDiag>(p, stage::kAttn, tid);
  pdl_trigger();  // the next stage kernel may launch once every block of this one started
  if (!stage::phase_on(p, kPhAttn)) {
    pdl_sync();
    return;
  }
  const int ab = attn_request(cta);
  if (tid == kProducerWarp * 32) {
    ring_init(ctl.bars, true);
    mbar_init(smem_u32(&ctl.work_ready), 1);
    mbar_init(smem_u32(&ctl.attn_list), 1);
    mbar_init(smem_u32(&ctl.attn_qk), 1);
    mbar_init(smem_u32(&ctl.attn_pv), 1);
    for (int g = 0; g < kGroups; ++g) {
      mbar_init(smem_u32(&ctl.attn_gqk[g]), 1);
      mbar_init(smem_u32(&ctl.attn_gpv[g]), 1);
    }
    mbar_fence_init();
    prefetch_tensormap(&p.tm_k);
  }
  uint64_t epoch_prev = 0ull;
  int kv_lane = 0;
  if (warp == kMmaWarp) {
    tmem_alloc(smem_u32(&ctl.tmem_base), kTmemCols);
    if (lane == 0) epoch_prev = *stage::call_epoch_word(p);
    if (lane < kBatch) kv_lane = __ldg(p.kv_len + lane);
  }
  tc_fence_before();
  cta_sync();
  tc_fence_after();
  const uint32_t tmem = ctl.tmem_base;
  Deadline<kDiag> dl;
  dl.start(p);
  const Ring ring = make_ring(ring_mem, ctl.bars);
  if (warp == kProducerWarp) {
    if (elect_one()) {
      mbar_wait<kDiag>(p, dl, 0x740u, smem_u32(&ctl.work_ready), 0u);
      // The request's K / V pages into L2 before the wait (strided over the group's CTAs) when every request's pages fit
      // a small L2 budget or every row sees at most kTopK pages (selection = all of them).
      const int kvb = ctl.kv[ab];
      const int *table = p.kv_indices + p.kv_table_stride * ab;
      if (attn::kv_prefetch_all(ctl.kv) && visible_pages(kvb, kRows - 1) > kTopK) {
        for (int s = cta - kAttnGroup * ab; s < visible_pages(kvb, kRows - 1); s += kAttnGroup)
          score::prefetch_kv_page(p, __ldg(table + s));
      } else if (visible_pages(kvb, kRows - 1) <= kTopK) {
        for (int s = cta - ab * kAttnGroup; s < visible_pages(kvb, kRows - 1); s += kAttnGroup)
          score::prefetch_kv_page(p, __ldg(table + s));
      }
      mbar_wait<kDiag>(p, dl, 0x742u, smem_u32(&ctl.attn_list), 0u);
      if (ctl.attn_count > 0) attn::produce_attn<kDiag>(p, dl, ring, kvb, ctl.attn_items, ctl.attn_count, 0u);
    }
    __syncwarp();
    pdl_sync();
  } else if (warp == kMmaWarp) {
    if (lane == 0) ctl.epoch = epoch_prev + 1ull;
    if (lane < kBatch) ctl.kv[lane] = kv_lane;
    __syncwarp();
    if (lane == 0) mbar_arrive(smem_u32(&ctl.work_ready));
    __syncwarp();
    pdl_sync();
  } else {
    mbar_wait<kDiag>(p, dl, 0x741u, smem_u32(&ctl.work_ready), 0u);
    const uint32_t tag = uint32_t(ctl.epoch);
    pdl_sync();
    // TOPK CTAs staged the Q tile after the list in the persistent kernel (their TopK records came last): kept.
    const bool q_after_list = is_topk_cta(cta) ||
                              (attn::kSingleRowFits && visible_pages(ctl.kv[ab], kRows - 1) <= kTopK);
    worker_sync();
    if (!q_after_list) attn::stage_q_tile<kDiag>(p, dl, scratch, ab, tag, tid);
    // (Every CTA reads the TopK records: the selection of a TOPK CTA lives in the TOPK stage kernel's records.)
    const int count = attn::build_items<kDiag>(p, dl, cta, ctl.kv[ab], scratch, ctl.attn_items, &ctl.attn_joint, false,
                                               ctl.topk_phys, tag, tid);
    if (tid == 0) {
      ctl.attn_count = count;
      mbar_arrive(smem_u32(&ctl.attn_list));
    }
    if (q_after_list) attn::stage_q_tile<kDiag>(p, dl, scratch, ab, tag, tid);
    trace<kDiag>(p, 12, tid);  // diagnostics: the list built and the Q tile staged
    if (count > 0) {
      // Pages of three or more rows on all four groups, then the others one per group.
      const int joint = ctl.attn_joint;
      if (joint > 0)
        attn::run_items<kDiag>(p, dl, ring, scratch, tmem, ctl.attn_items, joint, ab, ctl.kv[ab], 0u,
                               smem_u32(&ctl.attn_qk), smem_u32(&ctl.attn_pv), tag, tid, warp, lane);
      if (count > joint) {
        const int g = warp / kGroupWarps;
        attn::run_group_items<kDiag>(p, dl, ring, scratch, tmem, ctl.attn_items + joint, count - joint, ab, ctl.kv[ab],
                                     uint32_t(joint), smem_u32(&ctl.attn_gqk[g]), smem_u32(&ctl.attn_gpv[g]), tag, g,
                                     warp % kGroupWarps, lane);
      }
    }
    if constexpr (kDiag) worker_sync();  // diagnostics: the stamp is the CTA's ATTN end (every group)
    trace<kDiag>(p, 14, tid);
    worker_sync();
  }
  stage::tmem_teardown(tmem, warp);
}

// The common entry of the TOPK_ATTN stage kernels (row-aligned groups and row pairs): barriers, TMEM, the epoch and the
// request lengths (published by the MMA warp through work_ready after the setup barrier).
template <bool kDiag>
__device__ __forceinline__ void topk_attn_setup(const Params &p, SharedControl &ctl, int tid, int warp, int lane,
                                                uint64_t &epoch_prev, int &kv_lane) {
  if (tid == kProducerWarp * 32) {
    ring_init<attn::kKvRingSlots>(ctl.kv_bars, true);
    mbar_init(smem_u32(&ctl.work_ready), 1);
    mbar_init(smem_u32(&ctl.attn_list), 1);
    for (int g = 0; g < kGroups; ++g) {
      mbar_init(smem_u32(&ctl.attn_gqk[g]), 1);
      mbar_init(smem_u32(&ctl.attn_gpv[g]), 1);
    }
    mbar_init(smem_u32(&ctl.topk_done), kTopK);
    if constexpr (kRowPair) {
      mbar_init(smem_u32(&ctl.pair_free), kRowCtas - 1);
      mbar_init(smem_u32(&ctl.pair_full), 1);
      mbar_init(smem_u32(&ctl.stats_full), 1);
    }
    mbar_fence_init();
    // The peer's st.async / bulk copy complete these phases (this thread's arrival carries the expected bytes).
    if constexpr (kRowPair) {
      mbar_arrive_expect_tx(smem_u32(&ctl.pair_full), attn::kPairRecvBytes);
      mbar_arrive_expect_tx(smem_u32(&ctl.stats_full), attn::kPairStatsBytes);
    }
    prefetch_tensormap(&p.tm_k);
  }
  if (warp == kMmaWarp) {
    // (The state loads first: their latency overlaps the allocation.)
    if (lane == 0) epoch_prev = *stage::call_epoch_word(p);
    if (lane < kBatch) kv_lane = __ldg(p.kv_len + lane);
    tmem_alloc(smem_u32(&ctl.tmem_base), kTmemCols);
  }
}
// The MMA warp after the setup barrier: kv / epoch -> work_ready, then the TOPK row's page-table entries into L2.
__device__ __forceinline__ void topk_attn_publish(const Params &p, SharedControl &ctl, int row, int lane,
                                                  uint64_t epoch_prev, int kv_lane) {
  if (lane == 0) ctl.epoch = epoch_prev + 1ull;
  if (lane < kBatch) ctl.kv[lane] = kv_lane;
  __syncwarp();
  if (lane == 0) mbar_arrive(smem_u32(&ctl.work_ready));
  if (lane == 1) {
    const int b = row / kRows;
    const uintptr_t first = reinterpret_cast<uintptr_t>(p.kv_indices + p.kv_table_stride * b);
    const uintptr_t lo = (first + 15) & ~uintptr_t(15);
    const uintptr_t hi = (first + uintptr_t(visible_pages(ctl.kv[b], row % kRows)) * 4) & ~uintptr_t(15);
    if (hi > lo) prefetch_l2(reinterpret_cast<const void *>(lo), uint32_t(hi - lo));
  }
  __syncwarp();
}

// ---- TOPK_ATTN, row-aligned groups (B3/4): CTA jc of request ab's group selects row jc % 8 itself (TOPK) and runs the
// row's slots jc / 8, + n, .. of its own selection as one-row items (CTA-local hand-off, as in the persistent kernel) ----
template <bool kDiag>
__global__ __launch_bounds__(kBlock, 1) void k_topk_attn_ra(const __grid_constant__ Params p) {
  extern __shared__ uint8_t dyn_smem[];
  __shared__ __align__(16) SharedControl ctl;
  uint8_t *ring_mem = stage::align1024(dyn_smem);
  uint8_t *scratch = ring_mem + kRingBytes;
  const int cta = stage_cta(p), tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  stage::stamp_start<kDiag>(p, stage::kTopkAttn, tid);
  if (!stage::phase_on(p, kPhTopk | kPhAttn)) {
    pdl_sync();
    return;
  }
  const int ab = attn_request(cta), jc = cta - ab * kAttnGroup, rr = jc % kRows, row = topk_cta_row(cta);
  uint64_t epoch_prev = 0ull;
  int kv_lane = 0;
  topk_attn_setup<kDiag>(p, ctl, tid, warp, lane, epoch_prev, kv_lane);
  tc_fence_before();
  cta_sync();
  tc_fence_after();
  const uint32_t tmem = ctl.tmem_base;
  Deadline<kDiag> dl;
  dl.start(p);
  const attn::KvRing ring = make_ring<attn::KvRing>(ring_mem, ctl.kv_bars);
  if (warp == kProducerWarp) {
    if (elect_one()) {
      mbar_wait<kDiag>(p, dl, 0x740u, smem_u32(&ctl.work_ready), 0u);
      const int kvb = ctl.kv[ab], n = ra_row_ctas(rr), vis = visible_pages(kvb, rr);
      const int *table = p.kv_indices + p.kv_table_stride * ab;
      // L2 hints before the wait: this CTA's slots of its row when the row sees at most kTopK pages (selection = all of
      // them), else the request's visible pages strided over the group when every request's pages fit a small budget.
      if (vis <= kTopK) {
        for (int s = jc / kRows; s < vis; s += n) score::prefetch_kv_page(p, __ldg(table + s));
      } else if (attn::kv_prefetch_all(ctl.kv)) {
        for (int s = jc; s < visible_pages(kvb, kRows - 1); s += kAttnGroup) score::prefetch_kv_page(p, __ldg(table + s));
      }
      // The items' K / V pages into the ring as soon as the selection exists (topk_done), ahead of the workers' list;
      // when every row of the request sees at most kTopK pages the selection is known (all of the row's pages, in order):
      // the copies start from the page table at once (pages this call writes after the wait, inside the copy loop).
      const bool known = visible_pages(kvb, kRows - 1) <= kTopK;
      if (!known) mbar_wait<kDiag>(p, dl, 0x749u, smem_u32(&ctl.topk_done), 0u);
      attn::produce_attn_slots<kDiag>(p, dl, ring, kvb, ctl.topk_ids, ctl.topk_phys, jc / kRows, n, kMaxAttnItems, 0u,
                                      known ? table : nullptr, vis);
    }
    __syncwarp();
    pdl_sync();
  } else if (warp == kMmaWarp) {
    topk_attn_publish(p, ctl, row, lane, epoch_prev, kv_lane);
    pdl_sync();
  } else {
    mbar_wait<kDiag>(p, dl, 0x741u, smem_u32(&ctl.work_ready), 0u);
    const uint32_t tag = uint32_t(ctl.epoch);
    score::topk_table_copy(p, scratch, row, ctl.kv, tid);  // input: before the wait
    pdl_sync();
    // ---- TOPK of row `row` (one CTA of the row writes kv_block_indexes and the empty slots' split records) ----
    worker_sync();
    const bool first = jc < kRows;
    score::topk_row<kDiag>(p, scratch, row, ctl.kv, tag, tid, ctl.topk_phys, ctl.topk_ids, smem_u32(&ctl.topk_done),
                           first, first);
    trace<kDiag>(p, 11, tid);  // diagnostics: TOPK end
    // ---- ATTN: every n-th slot of the own selection, one-row items on the worker groups ----
    worker_sync();  // the selection (ids, topk_phys) is complete
    if (warp == 0) {
      const int n = attn::ra_build_items(scratch, ctl.topk_phys, jc, ctl.attn_items, lane);
      __syncwarp();
      if (lane == 0) {
        ctl.attn_count = n;
        mbar_arrive(smem_u32(&ctl.attn_list));
      }
    }
    // The row's Q columns at their place in the request's tile, after warp 0 has read the selection (score::kIds lies
    // in the tile's region).
    worker_sync();
    attn::ra_stage_q<kDiag>(p, dl, scratch, kRows * ab + rr, tag, tid, 2048u * uint32_t(rr));
    const int count = ctl.attn_count;
    trace<kDiag>(p, 12, tid);  // diagnostics: the Q row staged
    if (count > 0) {
      const int g = warp / kGroupWarps;
      attn::run_group_items<kDiag>(p, dl, ring, scratch, tmem, ctl.attn_items, count, ab, ctl.kv[ab], 0u,
                                   smem_u32(&ctl.attn_gqk[g]), smem_u32(&ctl.attn_gpv[g]), tag, g, warp % kGroupWarps,
                                   lane);
    }
    if constexpr (kDiag) worker_sync();  // diagnostics: the stamp is the CTA's ATTN end (every group)
    trace<kDiag>(p, 14, tid);
    worker_sync();
  }
  stage::tmem_teardown(tmem, warp);
}

// ---- TOPK_ATTN, row pairs (B6..8): row R on the cluster (2 R, 2 R + 1); both ranks select the row (TOPK), rank k
// serves slots 8 k .. 8 k + 7 and merges heads 8 k .. 8 k + 7 of the row's 16 splits through distributed shared memory
// (no split records, no COMBINE) -> o_out / o_sf_out ----
template <bool kDiag>
__global__ __cluster_dims__(kRowCtas, 1, 1) __launch_bounds__(kBlock, 1) void k_topk_attn_pair(const __grid_constant__ Params p) {
  extern __shared__ uint8_t dyn_smem[];
  __shared__ __align__(16) SharedControl ctl;
  uint8_t *ring_mem = stage::align1024(dyn_smem);
  uint8_t *scratch = ring_mem + kRingBytes;
  const int cta = stage_cta(p), tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  stage::stamp_start<kDiag>(p, stage::kTopkAttn, tid);
  if (!stage::phase_on(p, kPhTopk | kPhAttn)) {
    pdl_sync();
    return;
  }
  const int row = cta / kRowCtas, rank = cta % kRowCtas, ab = attn_request(cta);
  if (cta < kFinalCtaBase) trace<kDiag>(p, 20, tid);  // diagnostics: TOPK_ATTN block start (rows FINAL never stamps)
  uint64_t epoch_prev = 0ull;
  int kv_lane = 0;
  topk_attn_setup<kDiag>(p, ctl, tid, warp, lane, epoch_prev, kv_lane);
  tc_fence_before();
  cta_sync();
  tc_fence_after();
  // Publishes this CTA's barrier initialization to the peer CTA (waited before the first st.async / remote arrival).
  cluster_arrive_relaxed();
  const uint32_t tmem = ctl.tmem_base;
  Deadline<kDiag> dl;
  dl.start(p);
  const attn::KvPairRing ring = make_ring<attn::KvPairRing>(ring_mem, ctl.kv_bars);
  if (warp == kProducerWarp) {
    if (elect_one()) {
      mbar_wait<kDiag>(p, dl, 0x740u, smem_u32(&ctl.work_ready), 0u);
      const int kvb = ctl.kv[ab], r = row % kRows;
      const int *table = p.kv_indices + p.kv_table_stride * ab;
      // L2 hints before the wait (see the persistent kernel): the request's visible pages strided over its row pairs'
      // CTAs when every request's pages fit a small budget, or this CTA's slots of its row when every row sees at most
      // kTopK pages.
      if (attn::kv_prefetch_all(ctl.kv) && visible_pages(kvb, kRows - 1) > kTopK) {
        for (int s = cta - kRowCtas * kRows * ab; s < visible_pages(kvb, kRows - 1); s += kRowCtas * kRows)
          score::prefetch_kv_page(p, __ldg(table + s));
      } else if (visible_pages(kvb, kRows - 1) <= kTopK) {
        const int s0 = kPairSlots * rank;
        for (int s = s0; s < s0 + kPairSlots && s < visible_pages(kvb, r); ++s) score::prefetch_kv_page(p, __ldg(table + s));
      }
      const bool known = visible_pages(kvb, kRows - 1) <= kTopK;
      if (!known) mbar_wait<kDiag>(p, dl, 0x749u, smem_u32(&ctl.topk_done), 0u);
      attn::produce_attn_slots<kDiag>(p, dl, ring, kvb, ctl.topk_ids, ctl.topk_phys, kPairSlots * rank, 1, kPairSlots, 0u,
                                      known ? table : nullptr, visible_pages(kvb, r));
    }
    __syncwarp();
    pdl_wait();
    // (This warp never addresses a peer's shared memory: the entry phase's wait, then at once the exit arrival.)
    cluster_wait();
    cluster_arrive_relaxed();
  } else if (warp == kMmaWarp) {
    topk_attn_publish(p, ctl, row, lane, epoch_prev, kv_lane);
    // This CTA's items without a K / V slot of their own (local slots kKvRingSlots .. kPairSlots - 1: their slots free up
    // only after the first items' V decodes) into L2 once the selection exists (the idle issue thread; row quads have
    // no such item).
    if (kPairSlots > attn::kKvRingSlots && elect_one() && visible_pages(ctl.kv[ab], kRows - 1) > kTopK) {
      mbar_wait<kDiag>(p, dl, 0x743u, smem_u32(&ctl.topk_done), 0u);
      // Once the first round's copies landed (a first-round ring item: with more than kTopK visible pages every row of the
      // request selects 16 pages, so this rank has kPairSlots items), so that the hints do not share the memory system
      // with the first round's copies, which the items wait for. (The copies start after topk_done, so this thread waits
      // on the slot's first phase before it can complete.)
      // (Ring item kGroups - 2: its slot has one use per call; item kGroups - 1's slot is reused by item kPairSlots - 1,
      // so a wait on its first phase could miss it.)
      mbar_wait<kDiag>(p, dl, 0x744u, ring.full_bar(uint32_t(kGroups - 2)), attn::KvPairRing::phase(uint32_t(kGroups - 2)));
      const int s0 = kPairSlots * rank;
      for (int s = s0 + attn::kKvRingSlots; s < s0 + kPairSlots; ++s)
        if (ctl.topk_phys[s] >= 0) score::prefetch_kv_page(p, ctl.topk_phys[s]);
    }
    __syncwarp();
    pdl_wait();
    // (This warp never addresses a peer's shared memory: the entry phase's wait, then at once the exit arrival.)
    cluster_wait();
    cluster_arrive_relaxed();
  } else {
    mbar_wait<kDiag>(p, dl, 0x741u, smem_u32(&ctl.work_ready), 0u);
    const uint32_t tag = uint32_t(ctl.epoch);
    score::topk_table_copy(p, scratch, row, ctl.kv, tid);  // input: before the wait
    pdl_wait();  // (the trigger: run_group_items at the last item; CTAs without items below)
    if (cta < kFinalCtaBase) trace<kDiag>(p, 9, tid);  // diagnostics: TOPK_ATTN past its wait (rows FINAL never stamps)
    // The peer's barrier initialization (published by the entry's cluster arrival) precedes the pair's st.async and
    // remote arrivals.
    cluster_wait();
    // ---- TOPK of the row (rank 0 writes kv_block_indexes) ----
    worker_sync();
    score::topk_row<kDiag>(p, scratch, row, ctl.kv, tag, tid, ctl.topk_phys, ctl.topk_ids, smem_u32(&ctl.topk_done),
                           rank == 0, rank == 0);
    trace<kDiag>(p, 11, tid);  // diagnostics: TOPK end
    // ---- ATTN: slots 8 k .. 8 k + 7 of the row on the worker groups, then the merge of heads 8 k .. 8 k + 7 ----
    worker_sync();
    const int count = attn::build_pair_items<kDiag>(p, dl, cta, ctl.kv[ab], scratch, ctl.attn_items, &ctl.attn_count,
                                                    ctl.topk_phys, tid);
    if (tid == 0) {
      ctl.attn_count = count;
      ctl.attn_joint = 0;
      mbar_arrive(smem_u32(&ctl.attn_list));
      if (count == 0) pdl_trigger();  // no item: the OPROJ stage kernel may launch now (else at the last item's start)
    }
    attn::stage_q_row<kDiag>(p, dl, scratch, row, tag, tid);
    if (count > 0) {
      const int g = warp / kGroupWarps;
      attn::run_group_items<kDiag, true>(p, dl, ring, scratch, tmem, ctl.attn_items, count, ab, ctl.kv[ab], 0u,
                                         smem_u32(&ctl.attn_gqk[g]), smem_u32(&ctl.attn_gpv[g]), tag, g,
                                         warp % kGroupWarps, lane, kPairSlots * rank);
    }
    worker_sync();  // every item's staged words are in tensor memory (the V images, the exchange regions, are free)
    trace<kDiag>(p, 14, tid);
    // This CTA's receive region is free: the peers may push the words of this CTA's heads.
    if (tid < kRowCtas - 1)
      mbar_arrive_cluster_relaxed(mapa_shared(smem_u32(&ctl.pair_free), uint32_t((rank + 1 + tid) % kRowCtas)));
    tc_fence_after();
    attn::pair_exchange<kDiag>(p, dl, scratch, tmem, count, rank, smem_u32(&ctl.peer_stats[0]), smem_u32(&ctl.stats_full),
                               warp, lane);
    tc_fence_before();
    worker_sync();  // this CTA's own statistics and the staged words of the peers' heads
    if (tid == 0) attn::pair_push<kDiag>(p, dl, scratch, rank, smem_u32(&ctl.pair_free), smem_u32(&ctl.pair_full));
    // The merge weights while the peers' words are in flight (their statistics landed first).
    while (!mbar_try(smem_u32(&ctl.stats_full), 0u)) dl.check(p, 0x74au, 0u, 0u);
    attn::pair_merge_weights(p, scratch, reinterpret_cast<const uint8_t *>(&ctl.peer_stats[0]), rank, warp, lane);
    while (!mbar_try(smem_u32(&ctl.pair_full), 0u)) dl.check(p, 0x745u, 0u, 0u);  // the peer's words landed
    // Every peer's words and statistics landed in this CTA, and this CTA's pushes, statistics and pair_free arrivals are
    // issued (each peer arrives only after it received them): the exit arrival of the cluster barrier, whose wait
    // follows the merge.
    cluster_arrive_relaxed();
    worker_sync();  // this CTA's own words and the merge weights
    attn::pair_merge<kDiag>(p, scratch, row, rank, warp, lane, tag);
    worker_sync();
    trace<kDiag>(p, 15, tid);  // diagnostics: the merge done (o_out / o_sf_out of this rank's heads)
  }
  stage::tmem_teardown(tmem, warp);
  // No CTA leaves while its peer may still address its shared memory: every thread arrived on the exit phase once it no
  // longer addressed a peer (the workers after the last pushed words landed), so the barrier completes during the merge.
  cluster_wait();
}

// ---- COMBINE (B3..5): one (row, head, half) task t = cta + kGrid warp per warp (the persistent kernel's assignment):
// the 16 splits merged in slot order -> o_out / o_sf_out + the output records for OPROJ ----
// Register cap: a COMBINE block fits beside a resident ATTN block (576 threads x <= 96 registers), so the COMBINE blocks
// are resident before ATTN ends (their entry trigger then launches OPROJ, whose Wo prologue starts as ATTN blocks exit).
// (Request counts without a COMBINE stage, the row pairs, keep the default.)
namespace stage {
constexpr int kCombineFitRegs = ((65536 - kBlock * 96) / (32 * kCombineWarps)) / 8 * 8;
constexpr int kCombineRegs = kRowPair || kCombineFitRegs >= 48 ? 48 : kCombineFitRegs;
static_assert(kCombineRegs >= 32, "COMBINE keeps enough registers");
}  // namespace stage
template <bool kDiag>
__global__ __maxnreg__(stage::kCombineRegs) void k_combine(const __grid_constant__ Params p) {
  const int cta = stage_cta(p), tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  stage::stamp_start<kDiag>(p, stage::kCombine, tid);
  pdl_trigger();  // the next stage kernel may launch once every block of this one started
  if (!stage::phase_on(p, kPhAttn)) {
    pdl_sync();
    return;
  }
  const uint32_t tag = uint32_t(*stage::call_epoch_word(p) + 1ull);
  Deadline<kDiag> dl;
  dl.start(p);
  pdl_sync();
  const int t = cta + kGrid * warp;
  if (t < attn::kCombineTasks)
    attn::combine_warp<kDiag>(p, dl, t / (2 * kHeads), (t / 2) % kHeads, t % 2, tag, lane, warp == 0);
  if constexpr (kDiag) {
    __syncthreads();
    trace<kDiag>(p, 15, tid);  // diagnostics: COMBINE done
  }
}

// ---- OPROJ: one (Wo tile of 128 channels, K half) item per CTA 0 .. kOprojItems - 1 (cluster = the tile's two splits):
// the Wo half-tile into tensor memory before the wait, the attention output after it, the products, the split exchange
// through distributed shared memory and the TP4 mailbox publish ----
template <bool kDiag>
__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(kBlock, 1) void k_oproj(const __grid_constant__ Params p) {
  extern __shared__ uint8_t dyn_smem[];
  __shared__ __align__(16) SharedControl ctl;
  uint8_t *ring_mem = stage::align1024(dyn_smem);
  uint8_t *scratch = ring_mem + kRingBytes;
  const uint32_t scratch_u32 = smem_u32(scratch);
  const int cta = stage_cta(p), tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  stage::stamp_start<kDiag>(p, stage::kOproj, tid);
  pdl_trigger();  // the next stage kernel may launch once every block of this one started
  if (!stage::phase_on(p, kPhOproj)) {
    pdl_sync();
    return;
  }
  const ProjItem oit = oproj_item(cta);
  if (tid == kProducerWarp * 32) {
    ring_init(ctl.bars, true);
    mbar_init(smem_u32(&ctl.work_ready), 1);
    mbar_init(smem_u32(&ctl.o_sfa_full), 1);
    mbar_init(smem_u32(&ctl.o_act_full[0]), 1);
    mbar_init(smem_u32(&ctl.o_act_full[1]), 1);
    for (int j = 0; j < kMaxProjParts; ++j) mbar_init(smem_u32(&ctl.o_acc_part[j]), 1);
    mbar_init(smem_u32(&ctl.o_recv), 1);
    mbar_fence_init();
    // The peer's st.async complete the phase (this thread's arrival carries the expected bytes).
    mbar_arrive_expect_tx(smem_u32(&ctl.o_recv), oproj::recv_bytes(oit.split));
    prefetch_tensormap(&p.tm_wo);
    prefetch_tensormap(&p.tm_o);
    // At most 32 tokens: the Wo half-tile and its scale atoms stream from the block's start (the barriers above are this
    // thread's; every waiter joins the setup barrier below first), so the blocks that become resident only as the
    // TOPK_ATTN blocks exit start copying their Wo before the TMEM allocation and setup barrier. (With more tokens the
    // earlier copies measured slower: they overlap the heavier row-pair tail of the TOPK_ATTN stage.)
    if constexpr (stage::kOprojEarlyWeights) {
      Deadline<kDiag> dl0;
      dl0.start(p);
      oproj::produce_oproj<kDiag>(p, dl0, make_ring(ring_mem, ctl.bars), scratch_u32, oit, 0u,
                                  smem_u32(&ctl.o_sfa_full), smem_u32(&ctl.o_act_full[0]), 0u, true, true);
    }
  }
  if (warp == kMmaWarp) {
    tmem_alloc(smem_u32(&ctl.tmem_base), kTmemCols);
    // The row pairs leave kGrid - kRowPairCtas SMs idle during TOPK_ATTN: the first kOprojEarly OPROJ blocks become
    // resident there early and bring the whole Wo and its scale atoms into L2 (weights), so the later blocks'
    // half-tile copies read L2.
    if constexpr (stage::kOprojEarly < kOprojItems) {
      if (cta < stage::kOprojEarly) {
        constexpr int kBoxes = kWoTiles * (kAttnBlocks / kBlocksPerSlot);  // 32 KB boxes of Wo
        for (int i = kBoxes * cta / stage::kOprojEarly + lane; i < kBoxes * (cta + 1) / stage::kOprojEarly; i += 32)
          tma_prefetch_3d(&p.tm_wo, 0, (i / (kAttnBlocks / kBlocksPerSlot)) * kTileM,
                          (i % (kAttnBlocks / kBlocksPerSlot)) * kBlocksPerSlot);
        constexpr uint32_t kSfBytes = uint32_t(kHidden) * (kAttnK / 32);  // UE8M0 [6144 * 64]
        constexpr uint32_t kSfChunk = 4096;
        constexpr uint32_t kSfChunks = kSfBytes / kSfChunk;
        for (uint32_t i = kSfChunks * uint32_t(cta) / stage::kOprojEarly + uint32_t(lane);
             i < kSfChunks * uint32_t(cta + 1) / stage::kOprojEarly; i += 32u)
          prefetch_l2(p.wo_sf + size_t(i) * kSfChunk, kSfChunk);
      }
    }
  }
  tc_fence_before();
  cta_sync();
  tc_fence_after();
  // Publishes this CTA's barrier initialization to the peer CTA (waited before the first st.async).
  cluster_arrive_relaxed();
  const uint32_t tmem = ctl.tmem_base;
  Deadline<kDiag> dl;
  dl.start(p);
  const Ring ring = make_ring(ring_mem, ctl.bars);
  if (warp == kProducerWarp) {
    if constexpr (stage::kOprojEarlyWeights) {
      if (lane == 0)  // the thread of the early part: the output image after the wait
        oproj::produce_oproj<kDiag>(p, dl, ring, scratch_u32, oit, 0u, smem_u32(&ctl.o_sfa_full),
                                    smem_u32(&ctl.o_act_full[0]), 0u, false);
    } else {
      if (elect_one())
        oproj::produce_oproj<kDiag>(p, dl, ring, scratch_u32, oit, 0u, smem_u32(&ctl.o_sfa_full),
                                    smem_u32(&ctl.o_act_full[0]));
    }
    __syncwarp();
    pdl_sync();
  } else if (warp == kMmaWarp) {
    // This CTA's multi-token generation word (advanced once per call by the FINAL stage of the previous call), read
    // after the setup barrier: only the publish needs it, so its load latency stays off the producer's path to the Wo
    // copies (OPROJ blocks launched when TOPK_ATTN blocks exit).
    if (lane == 0) {
      const uint32_t mt_calls = *oproj::mt_epoch_word(p, cta);
      ctl.mt_stage = int((mt_calls + 1u) % uint32_t(mailbox::kGenerations));
      mbar_arrive(smem_u32(&ctl.work_ready));
    }
    __syncwarp();
    pdl_sync();
  } else {
    // The peer's barrier initialization precedes the split exchange's st.async (reduce_publish).
    cluster_wait();
    // The Wo half-tile (ring items 0 .. 3) into tensor memory as the A operand: weights, before the wait.
    tc_fence_after();
    oproj::stage_wo<kDiag>(p, dl, ring, tmem, 0u, warp, lane);
    // Row-aligned groups: the parts' Wo scale atoms into tensor memory before the gather, by the parts' issuing threads
    // (their products after the gather).
    if constexpr (kRowAligned && oproj::kOprojParts > 1) {
      if (warp < oproj::kOprojParts) {
        if (elect_one()) oproj::oproj_part_weight_sf<kDiag>(p, dl, tmem, scratch_u32, smem_u32(&ctl.o_sfa_full), warp);
        __syncwarp();
      }
    }
    pdl_sync();
    // The output image from the COMBINE stage's output records (B3..5; row pairs: the producer's TMA of o_out).
    const uint32_t tag = 0u;  // (the records are read once: no tag test)
    if constexpr (kOutRecords) oproj::gather_out<kDiag>(p, dl, scratch, oit, tag, tid);
    tc_fence_before();
    worker_sync();
    if (kOutRecords && tid == 0) {  // the image is complete: the issuing parts' waits
      mbar_arrive(smem_u32(&ctl.o_act_full[0]));
      mbar_arrive(smem_u32(&ctl.o_act_full[1]));
      trace_here<kDiag>(p, 16);  // diagnostics: the output image gathered
    }
    if constexpr (oproj::kOprojParts > 1) {
      // Few tokens: the parts' products issued in parallel by worker warps 0 .. kOprojParts - 1.
      if (warp < oproj::kOprojParts) {
        if (elect_one()) {
          tc_fence_after();
          oproj::issue_oproj_part<kDiag>(p, dl, tmem, scratch_u32, smem_u32(&ctl.o_act_full[0]),
                                         smem_u32(&ctl.o_sfa_full), smem_u32(&ctl.o_acc_part[0]), warp, !kRowAligned);
        }
        __syncwarp();
      }
#pragma unroll
      for (int j = 0; j < oproj::kOprojParts; ++j) mbar_wait<kDiag>(p, dl, 0x712u, smem_u32(&ctl.o_acc_part[j]), 0u);
    } else {
      if (warp == 0) {
        if (elect_one()) {
          tc_fence_after();
          oproj::issue_oproj<kDiag>(p, dl, tmem, scratch_u32, smem_u32(&ctl.o_act_full[0]), smem_u32(&ctl.o_sfa_full),
                                    smem_u32(&ctl.o_acc_part[0]));
        }
        __syncwarp();
      }
      mbar_wait<kDiag>(p, dl, 0x712u, smem_u32(&ctl.o_acc_part[0]), 0u);
    }
    trace<kDiag>(p, 18, tid);  // diagnostics: the OPROJ accumulator landed
    tc_fence_after();
    mbar_wait<kDiag>(p, dl, 0x741u, smem_u32(&ctl.work_ready), 0u);  // ctl.mt_stage
    oproj::reduce_publish<kDiag>(p, dl, scratch, tmem, oit, ctl.mt_stage, smem_u32(&ctl.o_recv), tid, warp, lane);
  }
  // (Every tensor-memory access of the CTA precedes the publish's copies: the teardown overlaps their completion.)
  stage::tmem_teardown(tmem, warp);
  // No CTA leaves while its peer may still address its shared memory (the workers waited the entry arrival above; the
  // arrival is relaxed: every st.async into this CTA was waited on its own mbarrier, and no thread addresses the peer's
  // shared memory after the split exchange). The exit arrival precedes the publish's completion wait, so the cluster
  // barrier completes while the multicast copies are acknowledged (the copies read only this CTA's shared memory, and
  // their thread leaves after their completion).
  if (warp >= kWorkerWarps) cluster_wait();
  cluster_arrive_relaxed();
  if (tid == 0) oproj::publish_complete();
  trace<kDiag>(p, 19, tid);  // diagnostics: published (the copies complete and released)
  trace<kDiag>(p, 6, tid);  // EXPERIMENT diagnostics: every warp's mailbox copies complete (after the CTA barrier)
  cluster_wait();
  trace<kDiag>(p, 12, tid);  // EXPERIMENT diagnostics: OPROJ CTA exit
}

// ---- FINAL: half cta % 2 of token (cta - kFinalCtaBase) / 2 (cluster = token): the four ranks' mailbox vectors,
// residual and post-attention norm (each FINAL thread re-poisons its consumed vectors); the state warp advances the
// call's state ----
// The multi-token generation words of CTAs 0 .. kFinalCtaBase - 1 (no FINAL role), spread over the FINAL CTAs.
constexpr int kFinalExtraWords = (kFinalCtaBase + 2 * kTokens - 1) / (2 * kTokens);
static_assert(kFinalExtraWords + 1 < 32, "one lane per advanced word");
// At most 56 registers (no spills): beside an OPROJ block (576 x 56) every SM sub-partition holds its warps of both.
template <bool kDiag>
__global__ __cluster_dims__(2, 1, 1) __maxnreg__(56) void k_final(const __grid_constant__ Params p) {
  __shared__ __align__(16) oproj::FinalSmem fs;  // (no dynamic shared memory: see oproj::FinalSmem)
  const int cta = stage_cta(p), tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  stage::stamp_start<kDiag>(p, stage::kFinal, tid);
  trace<kDiag>(p, 3, tid);  // EXPERIMENT diagnostics: FINAL block start
  const bool run = stage::phase_on(p, kPhFinal);
  const int token = (cta - kFinalCtaBase) / 2, half = cta & 1;
  if (tid == 0) {
    mbar_init(smem_u32(&fs.recv), 1);
    mbar_fence_init();
    // FINAL halves: the peer's sum of squares completes this phase.
    if (run) mbar_arrive_expect_tx(smem_u32(&fs.recv), 4u);
    // This CTA's multi-token generation word: the generation OPROJ of this call published into (read before this CTA
    // advances it below).
    fs.mt_stage = int((*oproj::mt_epoch_word(p, cta) + 1u) % uint32_t(mailbox::kGenerations));
    if constexpr (kDiag) fs.diag_own = 0ull;  // diagnostics: cleared before the FINAL threads' atomicMax
  }
  __syncthreads();
  cluster_arrive_relaxed();
  Deadline<kDiag> dl;
  dl.start(p);
  if (tid < oproj::kFinalThreads) {
    cluster_wait();  // the peer's barrier initialization precedes the sum-of-squares st.async
    if (run) {
      oproj::final_token<kDiag>(p, dl, fs, token, half, tid, warp, lane);  // (arrives on the exit barrier: see there)
    } else {
      pdl_sync();
      cluster_arrive_relaxed();  // the exit arrival (no shared-memory traffic between the halves)
    }
    trace<kDiag>(p, 21, tid);  // diagnostics: FINAL end
  } else {
    pdl_sync();
    // The call's state, advanced once per call after the wait (every other stage of the call has completed and read it):
    // each FINAL CTA's own multi-token word, the words of the CTAs without a FINAL role, and the call epoch.
    const int j = int(blockIdx.x);
    if (lane == 0) {
      uint32_t *w = oproj::mt_epoch_word(p, cta);
      *w = *w + 1u;
    } else if (lane <= kFinalExtraWords) {
      const int c = j + (lane - 1) * (2 * kTokens);
      if (c < kFinalCtaBase) {
        uint32_t *w = oproj::mt_epoch_word(p, c);
        *w = *w + 1u;
      }
    } else if (lane == 31 && j == 0) {
      uint64_t *e = stage::call_epoch_word(p);
      *e = *e + 1ull;
    }
    __syncwarp();
    // The state warp: the entry arrival's phase, then its exit arrival.
    cluster_wait();
    cluster_arrive_relaxed();
  }
  __syncthreads();
  // No CTA leaves while its peer may still address its shared memory: every thread arrived on the exit phase once it no
  // longer addresses the peer (the FINAL threads after the halves' exchange); the barrier completes during the post-norm.
  cluster_wait();
}

}  // namespace attention_b3_8::ATTENTION_NS
