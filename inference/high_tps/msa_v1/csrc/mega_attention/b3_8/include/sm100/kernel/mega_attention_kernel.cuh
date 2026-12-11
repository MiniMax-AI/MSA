/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// The persistent tensor-core mega kernel (three to eight requests per call). The producer warp
// streams the CTA's weight blocks into the shared-memory ring, the issue warp drives the tensor
// cores and the 16 worker warps run NORM, the activation staging, the accumulator epilogue and the
// head finish of the CTA's roles.
#pragma once

#include "../collective/tc_oproj.cuh"
#include "../collective/tc_proj.cuh"

namespace mega_attention_b3_8::MEGA_ATTENTION_NS {

struct SharedControl {
  uint64_t bars[2 * kRingSlots];
  uint64_t sfa_full; // the PROJ item's weight scale atoms landed (one transaction count)
  uint64_t
      act_full[2]; // the PROJ item's activation: [0] box 0 + scale atoms, [1] box 1 (K blocks 4..7)
  uint64_t acc_part[kMaxProjParts]; // the PROJ accumulator parts are complete (tensor-core commits)
  uint64_t dq_ready[kGroups * kScoreStages]; // SCORE: the group's four warps decoded a page into
                                             // operand stage s
  uint64_t
      mma_done[kGroups * kScoreStages]; // SCORE: the group's page product is in accumulator stage s
  uint64_t work_ready; // kv, the SCORE range and its physical pages are in shared memory
  uint64_t
      qi_staged; // SCORE: the QI tile is in shared memory (the issue threads' first products wait)
  uint64_t ki_full[kKiBufs];  // SCORE's KI page buffers (one full barrier per buffer)
  uint64_t ki_empty[kKiBufs]; // CP4 (the context-parallel indexer mode) ranges: the buffer's page
                              // was decoded by its group's four warps (refill_score_cp4)
  uint64_t side_free;  // the workers left the PROJ scratch (the side KI buffers may be written)
  uint64_t o_sfa_full; // OPROJ: as sfa_full for the Wo item
  uint64_t o_acc_part[kMaxProjParts]; // OPROJ: as acc_part
  uint64_t o_act_full[2];             // OPROJ: as act_full
  uint64_t
      topk_done; // TOPK CTAs: the row's 16 selected physical pages are in topk_phys (16 arrivals)
  uint64_t epoch;
  uint64_t
      px_epoch; // CP4: this call's context-wide peer-exchange call counter (0: no peer mappings)
  // CP4 TOPK CTAs (cp4_select reads them from here: a Params field read there is a generic load,
  // cold on its path): the row's score records, the peer-exchange payloads of ranks 2 (cta % 2) and
  // 2 (cta % 2) + 1 and of this rank, p.tp_rank.
  alignas(16) uint64_t cp4_ptrs[score::kCp4Ptrs];
  uint32_t
      cp4_mask; // CP4: bit b = request b is CP4 in this call (set with ctl.kv before epoch_bar)
  uint32_t late_mask; // two-pass OPROJ: bit b = request b's tokens are pass 1 (0: one pass; set
                      // before epoch_bar)
  uint32_t
      oproj_late; // this CTA's OPROJ passes (oproj_passes_late; 0: one pass; set before epoch_bar)
  int oproj_item; // this CTA's OPROJ item in this call (oproj_item_of; -1: none; set before
                  // epoch_bar)
  uint64_t epoch_bar; // ctl.epoch, ctl.kv and ctl.cp4_mask are set (the MMA warp's lane 0, after
                      // the setup barrier; ctl.px_epoch with work_ready)
  uint32_t tmem_base;
  int topk_phys[kTopK];
  int topk_ids[kTopK]; // TOPK CTAs: the row's 16 selected logical pages (-1: none), with topk_phys
  volatile uint32_t norm_loads_done; // NORM CTAs: the layer-input loads landed
  volatile uint32_t
      part_released; // PROJ CTAs: the item's partials were released (SCORE's KI stream may start)
  int kv[kBatch];
  int64_t positions[kTokens]; // the tokens' positions (MMA warp, with kv; SCORE's QI fold reads its
                              // RoPE rows from them)
  ScoreWork score;
  uint64_t attn_list; // ATTN: this CTA's item list is in shared memory (the workers built it)
  uint64_t attn_gqk[kGroups]; // ATTN group items: the group's QK products are in tensor memory
  uint64_t
      attn_gpv[kGroups]; // ATTN group items: the group's PV product of a row is in tensor memory
  int attn_count;
  attn::AttnItem attn_items[kMaxAttnItems];
  int mt_stage;     // multi-token mailbox generation of this call (OPROJ publish, FINAL)
  uint64_t o_recv;  // OPROJ: the peer split's partial of this CTA's reduced chunks of pass 0 landed
                    // (st.async bytes)
  uint64_t o_recv1; // two-pass OPROJ: the same for pass 1's chunks
  uint64_t pass0_done; // two-pass OPROJ: pass 0 is published (the workers' tid 0; the producer then
                       // loads pass 1's image)
  uint64_t pair_free;  // row pairs: the peer's receive region is free (one remote arrival after the
                       // peer's items)
  uint64_t pair_full;  // row pairs: the peer's words of this CTA's heads landed (kPairRecvBytes of
                       // st.async)
  uint64_t stats_full; // row pairs: the peer's statistics of this CTA's heads landed in peer_stats
                       // (st.async)
  alignas(16) uint2 peer_stats[kPairSlots * (kHeads / 2)]; // row pairs: (m, l) of the peer's slots,
                                                           // this CTA's heads
  uint64_t final_recv; // FINAL: the peer half's warp sums of squares landed (kFinalWarps words of
                       // st.async)
  alignas(16) float final_peer_sq[oproj::kFinalWarps]; // FINAL: the peer half's warp sums of
                                                       // squares, in warp order
  uint64_t q_free;   // row pairs: the workers left SCORE's buffers (tid 0 after TOPK's first worker
                     // barrier)
  uint64_t q_staged; // row pairs: the MMA warp staged the row's Q block at attn::kQRow
  uint64_t topk_table; // TOPK CTAs: the bulk part of the row's page table landed
                       // (score::topk_table_copy)
  // Kernel parameters first read late on the critical path (the pair merge's weights and stores,
  // the OPROJ image's scale atoms, FINAL's norm), copied here by the MMA warp before work_ready:
  // read from the parameter space there, each would be an L2 round trip behind the wait that
  // precedes it (its constant-cache line long evicted), and ptxas re-issues a parameter load at its
  // use (a register copy made earlier does not survive). [0] o_out, [1] o_sf_out, [2] the bits of
  // softmax_log2_scale, [3] the bits of post_eps (each in the low word).
  alignas(16) uint64_t late_params[4];
};

// A PROJ item's weight blocks and scale atoms into L2 (TMA / bulk prefetches; no completion,
// nothing to wait for).
__device__ __forceinline__ void prefetch_item_weights(const Params &p, const ProjItem &it) {
  for (int b = 0; b < it.blocks; b += kBlocksPerSlot)
    tma_prefetch_3d(&p.tm_proj, 0, it.head * kTileM, it.block0 + b);
  prefetch_l2(p.proj_sf + (size_t(it.head) * kHiddenBlocks + it.block0) * kSfAtomBytes,
              uint32_t(it.blocks) * kSfAtomBytes);
}
// Three and four requests (96 NORM CTAs from CTA 52 at each: 52 PROJ CTAs without a NORM task, 68
// PROJ items on NORM CTAs): the NORM CTAs' weight prefetches are issued by the CTAs without a NORM
// task (CTA c >= kIdxItems: items kNormCtaBase + c - kIdxItems, + kIssuers, ..), so no NORM CTA has
// its own prefetch in flight while its XqReady release drains (a release fence there would wait for
// it). Five to eight requests keep each NORM CTA's own prefetch: there the remote issuers' cold
// prefetch burst at the entry (28 such CTAs at five requests, 20 at eight) would delay the NORM
// loads. (Six requests, the same 96 NORM CTAs: their own prefetch, paced as at five requests.)
constexpr bool kRemoteNormPrefetch = kBatch <= 4;
static_assert(!kRemoteNormPrefetch || kNormCtaBase == 52,
              "96 NORM CTAs from 52 at three and four requests");
static_assert(!kRemoteNormPrefetch || (kNormCtaBase > 0 && kNormCtaBase <= kProjItems),
              "PROJ CTAs without a NORM task");
// (The QI / KI PROJ CTAs, 0 .. kIdxItems - 1, issue none: their own weight copies feed the
// indexer's critical path.) Five to eight requests: a NORM CTA's own prefetch, one box (two K
// blocks) per this interval (produce_proj). (Five and six requests: 200 ns - the cold front is
// bound by the weight stream, which their 92 / 68 NORM CTAs with items start late.)
constexpr unsigned long long kNormPrefetchPaceNs = kBatch == 5 || kBatch == 6 ? 200ull : 400ull;
__device__ __forceinline__ void prefetch_norm_weights(const Params &p, int cta) {
  constexpr int kIssuers = kNormCtaBase - kIdxItems;
  static_assert(!kRemoteNormPrefetch || kIssuers > 0,
                "PROJ CTAs without a NORM task beyond the QI / KI items");
  if (cta < kIdxItems)
    return;
  for (int i = kNormCtaBase + cta - kIdxItems; i < kProjItems; i += kIssuers)
    prefetch_item_weights(p, proj_item(i));
}

// The producer lane: the item's weight scale atoms (one bulk copy) and its weight blocks, two K128
// blocks per ring slot, then, once every NORM CTA has published, the activation image of the item's
// K blocks (TMA, 128B swizzle) and its scale atoms. On a NORM CTA the weights wait until the NORM
// loads have landed: HBM serves outstanding copies fairly, so 15.7 MB of weights issued at the
// entry would delay the small layer-input reads at the head of the critical path.
template <bool kDiag>
__device__ __forceinline__ void
produce_proj(const Params &p, const Deadline<kDiag> &dl, const Ring &ring, SharedControl &ctl,
             uint32_t scratch_u32, const ProjItem &it, bool norm_cta, score::KiPrefetch &pf) {
  const uint64_t policy = l2_evict_first();
  const uint32_t sfa_bytes = uint32_t(it.blocks) * kSfAtomBytes;
  // A NORM CTA prefetches its weights into L2 at the entry and copies them into the ring only once
  // it has published its slice (norm_loads_done == 2): a 128 KB stream into the SM while the
  // slice's stores drain delays the XqReady arrival's release fence.
  if (norm_cta) {
    // The prefetch once this CTA's NORM loads have landed, so that the grid's 14 MB of weight
    // prefetches do not queue ahead of the layer-input loads that start the critical path (three
    // and four requests: issued by the CTAs without a NORM task instead, prefetch_norm_weights).
    // Paced, one two-block box per kNormPrefetchPaceNs while the slice is computed and published
    // (issued at once, the grid's burst fills the memory system's queues just as the slice's stores
    // and its XqReady release drain); the boxes not yet requested when the slice is published
    // follow at once (the first half's ring copies request their own).
    if constexpr (!kRemoteNormPrefetch) {
      while (ctl.norm_loads_done < 1u) {
        __nanosleep(32);
        dl.check(p, 0x7b0u, ctl.norm_loads_done, 1u);
      }
      prefetch_l2(p.proj_sf + (size_t(it.head) * kHiddenBlocks + it.block0) * kSfAtomBytes,
                  uint32_t(it.blocks) * kSfAtomBytes);
      int b = 0;
      unsigned long long due = 0ull;
      while (ctl.norm_loads_done < 2u) {
        if (b < it.blocks) {
          const unsigned long long now = globaltimer();
          if (now >= due) {
            tma_prefetch_3d(&p.tm_proj, 0, it.head * kTileM, it.block0 + b);
            b += kBlocksPerSlot;
            due = now + kNormPrefetchPaceNs;
          }
        }
        __nanosleep(32);
        dl.check(p, 0x7b1u, ctl.norm_loads_done, 2u);
      }
      for (b = b > it.blocks / 2 ? b : it.blocks / 2; b < it.blocks; b += kBlocksPerSlot)
        tma_prefetch_3d(&p.tm_proj, 0, it.head * kTileM, it.block0 + b);
    } else {
      while (ctl.norm_loads_done < 2u) {
        __nanosleep(32);
        dl.check(p, 0x7b1u, ctl.norm_loads_done, 2u);
      }
    }
  }
  mbar_arrive_expect_tx(smem_u32(&ctl.sfa_full), sfa_bytes);
  bulk_g2s(scratch_u32 + kWeightScale,
           p.proj_sf + (size_t(it.head) * kHiddenBlocks + it.block0) * kSfAtomBytes, sfa_bytes,
           smem_u32(&ctl.sfa_full), policy);
  // A NORM CTA streams the first half of its weight slots before the activation and the rest after
  // its box 0: the activation's TMA would otherwise land behind every weight slot of the CTA (parts
  // 0 and 1 run on box 0 and the first slots while the later slots stream).
  const int early = norm_cta ? it.blocks / 2 : it.blocks;
  auto weights = [&](int b) {
    const uint32_t item = uint32_t(b / kBlocksPerSlot);
    const uint32_t slot = ring_reserve<kDiag>(p, dl, ring, item);
    ring_expect(ring, item, kSlotBytes);
    tma_load_3d(slot, &p.tm_proj, 0, it.head * kTileM, it.block0 + b, ring.full_bar(item), policy);
  };
  for (int b = 0; b < early; b += kBlocksPerSlot)
    weights(b);
  // (kRemoteNormPrefetch: a CTA without a NORM task issues its share of the NORM CTAs' weight
  // prefetches right behind its own weight copies.)
  if (kRemoteNormPrefetch && !norm_cta)
    prefetch_norm_weights(p, int(blockIdx.x));
  mbar_wait<kDiag>(p, dl, 0x74cu, smem_u32(&ctl.epoch_bar), 0u); // ctl.epoch (long set by now)
  // The NORM slices that hold the item's K blocks (one, or two when its blocks cross a slice
  // boundary): every token's NORM CTA of each published its activation and scale atoms. (pf is
  // inert here, its end 0 until work_ready: a CP4 range's KI prefetch starts after XqReady, since a
  // grid-wide prefetch burst during this wait would compete with the NORM loads and weight streams
  // that gate XqReady and the QI path; refill_score_cp4 continues it once the four-head QI is
  // staged.)
  for (int s = it.block0 / kNormSliceBlocks; s <= (it.block0 + it.blocks - 1) / kNormSliceBlocks;
       ++s) {
    const uint64_t *word = Counter::at(p.arena, arena::kCntXqReady0 + s).word;
    const uint64_t target = uint64_t(kTokens) * ctl.epoch;
    uint64_t v = ld_relaxed_u64(word);
    while (v < target) {
      pf.step(p);
      dl.check(p, 0x300u + uint32_t(s), v, target);
      v = ld_relaxed_u64(word); // no back-off: every hop is on the critical path
    }
    fence_acquire_gpu();
  }
  fence_proxy_async_global();
  const uint64_t keep = l2_evict_last(); // every head tile reads the same activation blocks
  // Box 0 with every scale atom on act_full[0], box 1 on act_full[1]: the MMAs of box 0 start
  // first.
  for (int b = 0; b < it.blocks; b += kXqBoxBlocks) {
    const uint32_t act = smem_u32(&ctl.act_full[b / kXqBoxBlocks]);
    mbar_arrive_expect_tx(act, uint32_t(kXqBoxBlocks * kTokens * 128) +
                                   (b == 0 ? uint32_t(it.blocks) * kSfAtomBytes : 0u));
    tma_load_3d(scratch_u32 + kActImage + uint32_t(b) * (kTokens * 128), &p.tm_xq, 0, 0,
                it.block0 + b, act, keep);
    if (b == 0) {
      bulk_g2s(scratch_u32 + kActScale, p.xq_atoms + size_t(it.block0) * kSfAtomBytes,
               uint32_t(it.blocks) * kSfAtomBytes, act, keep);
      for (int w = early; w < it.blocks; w += kBlocksPerSlot)
        weights(w);
    }
  }
}

// This CTA's index, read again where a late use would otherwise keep a value derived from it (the
// finisher task) live across the whole kernel: opaque to the compiler, so it recomputes.
__device__ __forceinline__ int cta_index() {
  int v;
  asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(v));
  return v;
}
// Calls with at most this many history pages over all requests may start a short head-sharded KI
// stream at once (see the producer's SCORE start): 155 .. 248 at five to eight requests of 4K
// tokens, 315 .. 504 for 8K.
constexpr int kKiAtOncePages = 256;
// The extra hold of a CP4 range's KI first fill at four and five requests (see the producer's SCORE
// start).
constexpr unsigned long long kCp4FillHoldNs = 500ull;

// Clusters of two CTAs: the two K splits of an OPROJ tile (CTAs 2 t, 2 t + 1) exchange their
// partial accumulators through distributed shared memory.
template <bool kDiag>
__global__ __cluster_dims__(2, 1, 1)
    __launch_bounds__(kBlock, 1) void mega_attention_kernel(const __grid_constant__ Params p) {
  extern __shared__ uint8_t dyn_smem[];
  __shared__ __align__(16) SharedControl ctl;
  uint8_t *ring_mem = dyn_smem + ((1024u - (smem_u32(dyn_smem) & 1023u)) & 1023u);
  uint8_t *scratch = ring_mem + kRingBytes;
  const uint32_t scratch_u32 = smem_u32(scratch);
  const int cta = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const ProjItem it = proj_item(cta);
  const bool proj = has_proj_item(cta);
  // Ring items: the PROJ weight slots, then ATTN's pages, then OPROJ's Wo blocks (SCORE streams its
  // KI pages through its own ring over the same slots and two side buffers).
  const uint32_t attn_item0 = proj ? uint32_t(it.blocks / kBlocksPerSlot) : 0u;
  int *score_pages = reinterpret_cast<int *>(scratch + kScorePages);
  // OPROJ's ring items follow ATTN's (known once the item list is built).
  auto oproj_item0 = [&]() { return attn_item0 + uint32_t(ctl.attn_count); };

  if (tid == kProducerWarp * 32) {
    ring_init(ctl.bars, true);
    mbar_init(smem_u32(&ctl.sfa_full), 1);
    mbar_init(smem_u32(&ctl.act_full[0]), 1);
    mbar_init(smem_u32(&ctl.act_full[1]), 1);
    for (int j = 0; j < kMaxProjParts; ++j) {
      mbar_init(smem_u32(&ctl.acc_part[j]), 1);
      mbar_init(smem_u32(&ctl.o_acc_part[j]), 1);
    }
    mbar_init(smem_u32(&ctl.work_ready), 1);
    mbar_init(smem_u32(&ctl.epoch_bar), 1);
    mbar_init(smem_u32(&ctl.qi_staged), 1);
    for (int s = 0; s < kKiBufs; ++s)
      mbar_init(smem_u32(&ctl.ki_full[s]), 1);
    for (int s = 0; s < kKiBufs; ++s)
      mbar_init(smem_u32(&ctl.ki_empty[s]), kGroupWarps);
    mbar_init(smem_u32(&ctl.side_free), 1);
    mbar_init(smem_u32(&ctl.attn_list), 1);
    for (int g = 0; g < kGroups; ++g) {
      mbar_init(smem_u32(&ctl.attn_gqk[g]), 1);
      mbar_init(smem_u32(&ctl.attn_gpv[g]), 1);
    }
    mbar_init(smem_u32(&ctl.topk_done), kTopK);
    mbar_init(smem_u32(&ctl.q_free), 1);
    mbar_init(smem_u32(&ctl.q_staged), 1);
    mbar_init(smem_u32(&ctl.topk_table), 1);
    mbar_init(smem_u32(&ctl.o_sfa_full), 1);
    mbar_init(smem_u32(&ctl.o_act_full[0]), 1);
    mbar_init(smem_u32(&ctl.o_act_full[1]), 1);
    mbar_init(smem_u32(&ctl.o_recv), 1);
    mbar_init(smem_u32(&ctl.o_recv1), 1);
    mbar_init(smem_u32(&ctl.pass0_done), 1);
    mbar_init(smem_u32(&ctl.pair_free), 1);
    mbar_init(smem_u32(&ctl.pair_full), 1);
    mbar_init(smem_u32(&ctl.stats_full), 1);
    mbar_init(smem_u32(&ctl.final_recv), 1);
    for (int g = 0; g < kGroups * kScoreStages; ++g) {
      mbar_init(smem_u32(&ctl.dq_ready[g]), kGroupWarps);
      mbar_init(smem_u32(&ctl.mma_done[g]), 1);
    }
    mbar_fence_init();
    // (The OPROJ receive barriers' expected bytes depend on this call's passes: armed by the MMA
    // warp once the lengths are known; a peer's st.async may complete bytes before that arrival,
    // the transaction count going negative meanwhile.)
    if (cta < kRowPairCtas) {
      mbar_arrive_expect_tx(smem_u32(&ctl.pair_full), attn::kPairRecvBytes);
      mbar_arrive_expect_tx(smem_u32(&ctl.stats_full), attn::kPairStatsBytes);
    }
    // FINAL halves: the peer's warp sums of squares complete this phase.
    if (is_final_cta(cta))
      mbar_arrive_expect_tx(smem_u32(&ctl.final_recv), 4u * oproj::kFinalWarps);
    prefetch_tensormap(&p.tm_proj);
    prefetch_tensormap(&p.tm_xq);
    prefetch_tensormap(&p.tm_ki);
    prefetch_tensormap(&p.tm_k);
    prefetch_tensormap(&p.tm_wo);
    prefetch_tensormap(&p.tm_o);
    prefetch_tensormap(&p.tm_o8);
  }
  // The MMA warp's global inputs are loaded before the setup barrier and consumed after it: this
  // CTA's call count (the epoch, cold in L2: other runners' calls stream through it in between),
  // the multi-token generation word and the request lengths. Nothing before the barrier waits for
  // them.
  uint64_t *const epoch_word = reinterpret_cast<uint64_t *>(p.arena + arena::kEpochs) + cta;
  uint64_t epoch_prev = 0ull, px_prev = 0ull;
  uint32_t mt_calls = 0u;
  int kv_lane = 0;
  uint64_t late_param = 0ull;
  static_assert(kTokens <= 64, "two positions per MMA-warp lane");
  int64_t pos_lane[2] = {0, 0};
  if (warp == kMmaWarp) {
    tmem_alloc(smem_u32(&ctl.tmem_base), kTmemCols);
    if (lane == 0)
      epoch_prev = *epoch_word;
    if (lane == 0 && cp4::available(p))
      px_prev = *cp4::epoch_word(p, cta);
    if (kBatch == 3 && lane >= 8 && lane < 8 + kWorld && lane - 8 != p.tp_rank &&
        cp4::available(p)) {
      const uint64_t *peer_word =
          reinterpret_cast<const uint64_t *>(p.tp_peer[lane - 8] + p.tp_px_offset) + cta;
      uint64_t discard;
      asm volatile("ld.relaxed.sys.global.u64 %0, [%1];"
                   : "=l"(discard)
                   : "l"(peer_word)
                   : "memory");
      (void)discard;
    }
    if (lane == 0)
      mt_calls = *oproj::mt_epoch_word(p, cta);
    if (lane < kBatch)
      kv_lane = __ldg(p.kv_len + lane);
    // The late parameters (SharedControl::late_params), read now and stored after the setup
    // barrier.
    if (lane == 20)
      late_param = reinterpret_cast<uint64_t>(p.o_out);
    if (lane == 21)
      late_param = reinterpret_cast<uint64_t>(p.o_sf_out);
    if (lane == 22)
      late_param = uint64_t(__float_as_uint(p.softmax_log2_scale));
    if (lane == 23)
      late_param = uint64_t(__float_as_uint(p.post_eps));
    // The positions with the lengths (one round trip): SCORE's QI fold then issues its RoPE-row
    // loads without waiting.
    if (kQiFold) {
      if (lane < kTokens)
        pos_lane[0] = __ldg(p.positions + lane);
      if (lane + 32 < kTokens)
        pos_lane[1] = __ldg(p.positions + lane + 32);
    }
  }
  // NORM CTAs: the layer-input loads of the (token, slice) task are issued before the setup
  // barrier.
  const bool norm_cta = cta >= kNormCtaBase;
  proj::NormLoads norm_in;
  if (norm_cta && tid < kWorkerThreads)
    proj::norm_load(p, (cta - kNormCtaBase) % kTokens, (cta - kNormCtaBase) / kTokens, tid,
                    norm_in);
  if (tid == 0) {
    ctl.norm_loads_done = 0u;
    ctl.part_released = 0u;
  }
  tc_fence_before();
  cta_sync();
  tc_fence_after();
  // Publishes this CTA's barrier initialization to the peer CTA (waited before the first st.async).
  cluster_arrive_relaxed();
  const uint32_t tmem = ctl.tmem_base;
  uint32_t tag = 0u; // uint32_t(ctl.epoch), read by each role once epoch_bar (or work_ready, which
                     // follows it) completed
  Deadline<kDiag> dl;
  dl.start(p);
  const Ring ring = make_ring(ring_mem, ctl.bars);
  const score::KiRing ki{smem_u32(ring_mem), scratch_u32 + kKiSide, smem_u32(&ctl.ki_full[0]),
                         smem_u32(&ctl.ki_empty[0])};

  if (warp == kProducerWarp) {
    if (elect_one()) { // a single-threaded region for ptxas: TMA / tcgen05 operands issued directly
      // (end = 0 until the range is known after work_ready: produce_proj's XqReady wait steps it
      // without effect.)
      score::KiPrefetch pf{score_pages, 0, 0, 0ull};
      if (proj)
        produce_proj<kDiag>(p, dl, ring, ctl, scratch_u32, it, cta >= kNormCtaBase, pf);
      mbar_wait<kDiag>(p, dl, 0x740u, smem_u32(&ctl.work_ready), 0u);
      // The range's first pages go to L2 while this thread waits below (paced; on a PROJ CTA from
      // the moment its PROJ copies are issued: HBM idles between the weight stream and SCORE),
      // and on through the issue loop of groups 2 and 3 until the groups start decoding.
      pf.end = min(ctl.score.pages, score::kKiPrefetchPages);
      if (ctl.score.cp4) {
        pf.pace = score::kKiPrefetchPaceCp4Ns;
        // A CP4 range longer than its buffers prefetches only their pages before the four-head QI
        // is staged (the refill thread's window follows the QI, score::refill_score_cp4).
        if (ctl.score.pages > kKiBufs)
          pf.end = kKiBufs;
      }
      // A NORM CTA without a PROJ item streams its KI pages only once its slice is published (as
      // the weights of produce_proj: data streamed into the SM would delay the XqReady arrival's
      // release).
      if (!proj && cta >= kNormCtaBase)
        while (ctl.norm_loads_done < 2u)
          __nanosleep(32);
      bool at_once = false;
      if constexpr (kBatch >= 5) {
        int total = 0;
#pragma unroll
        for (int b = 0; b < kBatch; ++b)
          total += history_pages(ctl.kv[b]);
        if (ctl.cp4_mask == 0u && total > kKiAtOncePages)
          pf.pace = score::kKiPrefetchPaceMediumNs;
        at_once = ctl.cp4_mask == 0u && total <= kKiAtOncePages && ctl.score.pages <= 8 &&
                  it.head != kHeadQi;
      }
      if (proj && (ctl.score.pages <= kKiBufs || (kBatch >= 6 && ctl.score.cp4 != 0)) && !at_once)
        while (ctl.part_released == 0u) {
          pf.step(p);
          __nanosleep(32);
        }
      if constexpr (kBatch == 4 || kBatch == 5) {
        if (proj && ctl.score.cp4 != 0 && ctl.score.pages <= kKiBufs) {
          const unsigned long long hold_end = globaltimer() + kCp4FillHoldNs;
          while (globaltimer() < hold_end) {
            pf.step(p);
            __nanosleep(32);
          }
        }
      }
      score::produce_score<kDiag>(p, dl, ring, ki, ctl.score, ctl.kv, score_pages, attn_item0,
                                  smem_u32(&ctl.side_free), ctl.epoch, pf);
      // Then the products of worker groups 2 and 3 (the issue thread serves groups 0 and 1); a
      // CP4 range's buffer refills instead (the issue thread then issues every group's products).
      score::issue_score<kDiag>(p, dl, tmem, scratch_u32, ctl.score, ki, score_pages, ctl.kv,
                                smem_u32(&ctl.dq_ready[0]), smem_u32(&ctl.mma_done[0]),
                                smem_u32(&ctl.qi_staged), ctl.epoch, 2, &pf);
      // When every row of the request sees at most kTopK pages, its selection (all of them) is
      // known now: this CTA's slots of its row into L2 ahead of its item copies. When every
      // request's K / V pages fit a small L2 budget (kKvPrefetchPages over all requests), the
      // request's visible pages (strided over its row pairs' CTAs) into L2 now, after this CTA's
      // SCORE: the items' copies after TOPK then read L2 instead of HBM (a TOPK selection is a
      // subset of them). (Per request: a short request's pages go to L2 in a call with long
      // requests as well, attn::kv_prefetch_request.)
      const bool small_kv =
          attn_request(cta) >= 0 && attn::kv_prefetch_request(ctl.kv, attn_request(cta));
      if (attn_request(cta) >= 0) {
        const int b = attn_request(cta), kvb = ctl.kv[b];
        if (small_kv && visible_pages(kvb, kRows - 1) > kTopK) {
          constexpr int kStride = 2 * kRows;
          for (int s = cta - kStride * b; s < visible_pages(kvb, kRows - 1); s += kStride)
            score::prefetch_kv_page(p, __ldg(p.kv_indices + p.kv_table_stride * b + s));
        } else if (visible_pages(kvb, kRows - 1) <= kTopK) {
          // this CTA's slots of its row
          const int r = (cta >> 1) % kRows, s0 = kPairSlots * (cta & 1);
          for (int s = s0; s < s0 + kPairSlots && s < visible_pages(kvb, r); ++s)
            score::prefetch_kv_page(p, __ldg(p.kv_indices + p.kv_table_stride * b + s));
        }
      }
      // (This OPROJ CTA's own Wo half-tile is not prefetched here: at 2K / 32K the prefetch
      // competes with the row pairs' K / V copies after TOPK.) Five to eight requests, calls whose
      // K / V pages all go to L2 after SCORE (attn::kv_prefetch_all; one pass): the CTAs without
      // ATTN rows (their copy engines idle through ATTN) bring the OPROJ items' Wo half-tiles into
      // L2 now, after their SCORE, so that the OPROJ CTAs' Wo copies into the ring (after their
      // items' releases) read L2 instead of HBM without any prefetch on the ATTN CTAs' own copy
      // engines (queued there, it delays their second round's copies).
      if (kBatch >= 5 && attn_request(cta) < 0 && attn::kv_prefetch_all(ctl.kv)) {
        constexpr int kIdle = kGrid - kRowPairCtas;
        for (int i = cta - kRowPairCtas; i < kOprojItems; i += kIdle)
          oproj::prefetch_wo(p, oproj_item(i));
      }
      // Every ATTN CTA selects its row itself, and its items are slots of that row's selection
      // (build_pair_items), so their K / V pages are copied as soon as the selection exists
      // (topk_done), ahead of the workers' list. Otherwise the copies follow the list.
      bool listed = true;
      if (is_topk_cta(cta) && attn_request(cta) >= 0) {
        const int b = attn_request(cta);
        // When every row of the request sees at most kTopK pages, the selection is known (all of
        // the row's pages, in order): if this CTA streams no SCORE pages (its KI buffers occupy the
        // ring's memory until its SCORE ends, which topk_done follows), the copies start now from
        // the page table (the head-finisher CTAs reach topk_done only after their finish task);
        // otherwise after the row's selection.
        const bool known = visible_pages(ctl.kv[b], kRows - 1) <= kTopK && ctl.score.pages == 0;
        const int r = (cta >> 1) % kRows;
        const int *table = known ? p.kv_indices + p.kv_table_stride * b : nullptr;
        // (The topk_done wait inside, after the first item's slot reservation: see
        // produce_attn_slots.)
        attn::produce_attn_slots<kDiag>(
            p, dl, ring, ctl.kv[b], ctl.topk_ids, ctl.topk_phys, kPairSlots * (cta & 1), 1,
            kPairSlots, attn_item0, ctl.epoch, table, visible_pages(ctl.kv[b], r),
            known ? 0 : score::kEarlyAttnItems, known ? 0u : smem_u32(&ctl.topk_done));
        listed = false;
      }
      mbar_wait<kDiag>(p, dl, 0x742u, smem_u32(&ctl.attn_list), 0u);
      if (listed && ctl.attn_count > 0)
        attn::produce_attn<kDiag>(p, dl, ring, ctl.kv[attn_request(cta)], ctl.attn_items,
                                  ctl.attn_count, attn_item0, ctl.epoch);
      // Three or four requests (at most 64 row-pair CTAs: HBM and most OPROJ CTAs' copy engines
      // idle through ATTN), calls whose K / V pages all went to L2 after SCORE
      // (attn::kv_prefetch_all: the items' copies read L2): this CTA's Wo half-tile into L2 now,
      // behind its first round's K / V copies, so that the Wo copies into the ring (after the
      // items' releases) read L2 instead of HBM. (With more rows the prefetch queues ahead of their
      // second round's copies on the same SMs.)
      if (kBatch <= 4 && ctl.oproj_item >= 0 && attn::kv_prefetch_all(ctl.kv))
        oproj::prefetch_wo(p, oproj_item(ctl.oproj_item));
      // (This call's OPROJ item: a two-pass call moves the long requests' row-pair clusters' items,
      // see oproj_item_of.)
      if (ctl.oproj_item >= 0)
        oproj::produce_oproj<kDiag>(p, dl, ring, scratch_u32, oproj_item(ctl.oproj_item),
                                    oproj_item0(), smem_u32(&ctl.o_sfa_full),
                                    smem_u32(&ctl.o_act_full[0]), ctl.epoch, ctl.oproj_late,
                                    smem_u32(&ctl.pass0_done), smem_u32(&ctl.late_params[1]));
    }
  } else if (warp == kMmaWarp) {
    // The request lengths, this CTA's SCORE range and its physical KI pages (the whole warp, while
    // the PROJ operands are still in flight; SCORE, TOPK and the producer's page copies wait for
    // work_ready). The multi-token generation word (cold in L2) is loaded first: its latency
    // overlaps the chain below.
    if (lane < kBatch)
      ctl.kv[lane] = kv_lane;
    // (The late parameters now: their registers are free before the SCORE split below; published by
    // work_ready.)
    if (lane >= 20 && lane < 24)
      ctl.late_params[lane - 20] = late_param;
    if (kQiFold && lane < kTokens)
      ctl.positions[lane] = pos_lane[0];
    if (kQiFold && lane + 32 < kTokens)
      ctl.positions[lane + 32] = pos_lane[1];
    __syncwarp();
    if (lane == 0) {
      ctl.epoch = epoch_prev + 1ull;
      *epoch_word = ctl.epoch;
      // The requests scored context-parallel follow from their own lengths (and whether the context
      // has peer mappings).
      ctl.cp4_mask = cp4::request_mask(p, ctl.kv);
      mbar_arrive(
          smem_u32(&ctl.epoch_bar)); // work_ready (arrived by this thread later) implies it as well
      // CP4: the peer-exchange call counter advances once per call on every CTA (contexts with peer
      // mappings only). Its word (in the TP4 workspace) is cold at the entry and its load can land
      // microseconds late: set after epoch_bar, so the PROJ producers' XqReady targets never wait
      // for it; its readers (the head finishers, SCORE, TOPK) wait for work_ready, which this
      // thread arrives later.
      uint64_t px_epoch = 0ull;
      if (cp4::available(p)) {
        px_epoch = px_prev + 1ull;
        *cp4::epoch_word(p, cta) = px_epoch;
      }
      ctl.px_epoch = px_epoch;
      if (is_topk_cta(cta)) {
        ctl.cp4_ptrs[0] = reinterpret_cast<uint64_t>(score::score_rec(p, topk_cta_row(cta), 0));
        ctl.cp4_ptrs[1] = reinterpret_cast<uint64_t>(cp4::payload(p, 2 * (cta & 1)));
        ctl.cp4_ptrs[2] = reinterpret_cast<uint64_t>(cp4::payload(p, 2 * (cta & 1) + 1));
        ctl.cp4_ptrs[3] = reinterpret_cast<uint64_t>(cp4::own_payload(p));
        ctl.cp4_ptrs[4] = uint64_t(uint32_t(p.tp_rank));
      }
    }
    __syncwarp();
    // (Six to eight requests, a call with CP4 requests: its split on the whole warp,
    // score_work_cp4_warp, instead of the longest division chains of score_work_cp4 on one thread;
    // with three to five requests the chain is short; otherwise lane 0. The same for the medium
    // head-sharded calls, kScoreBlockPagesPerCta .. kScoreEvenPagesPerCta pages per CTA on average:
    // score_work_cp4's proportional request blocks with no CP4 request instead of score_work's even
    // split. score_work serves the other calls.)
    bool warp_split = false;
    if constexpr (kBatch >= 6) {
      int t = lane < kBatch ? history_pages(ctl.kv[lane]) : 0;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1)
        t += __shfl_xor_sync(0xffffffffu, t, o);
      warp_split = ctl.cp4_mask != 0u ||
                   (t > kScoreOthersPagesPerCta6 * kScoreOthers &&
                    t >= kScoreBlockPagesPerCta * kGrid && t < kScoreEvenPagesPerCta * kGrid);
    }
    if (warp_split)
      score_work_cp4_warp(ctl.kv, cta, ctl.score, ctl.cp4_mask, p.tp_rank, lane);
    else if (lane == 0)
      score_work(ctl.kv, cta, ctl.score, ctl.cp4_mask, p.tp_rank);
    if (lane == 1) {
      // The OPROJ passes of this call (lane 1, beside lane 0's SCORE range; read after work_ready
      // by the producer's and the workers' OPROJ, the merge's OReady arrivals and FINAL).
      const uint32_t late = oproj_late_requests(ctl.kv);
      const uint32_t olate = oproj_passes_late(late, attn_request(cta));
      const int oi = oproj_item_of(cta, late);
      ctl.late_mask = late;
      ctl.oproj_late = olate;
      ctl.oproj_item = oi;
      // The OPROJ receive barriers: the peer split's partials of this CTA's owned chunks of each
      // pass (one arrival each).
      if (oi >= 0) {
        const int split = oproj_item(oi).split;
        mbar_arrive_expect_tx(smem_u32(&ctl.o_recv), oproj::recv_bytes_pass(split, olate, 0));
        if (olate != 0u)
          mbar_arrive_expect_tx(smem_u32(&ctl.o_recv1), oproj::recv_bytes_pass(split, olate, 1));
      }
      // Two passes: the rows of pass-1 requests owe pass 0's OReady nothing; their pair CTAs arrive
      // at once (relaxed, no data).
      if (late != 0u && attn_request(cta) >= 0 && ((late >> attn_request(cta)) & 1u) != 0u)
        red_relaxed_add(
            Counter::at(p.arena, (cta & 1) ? arena::kCntOReadyEarly1 : arena::kCntOReadyEarly0)
                .word,
            1ull);
    }
    // The arena lines that later hops poll are cold in L2 at the start of a call (other runners'
    // calls stream through it in between): into L2, so that the polls and counter atomics hit L2
    // instead of HBM. The counters (CTA 0) now (XqReady is polled early); the slices polled later
    // after work_ready (see below).
    if (lane == 2 && cta == 0)
      prefetch_l2(p.arena + arena::kCounters, uint32_t(arena::kCounterLines * arena::kLine));
    __syncwarp();
    // CP4 TOPK CTAs: whether this CTA's SCORE range is a long CP4 range (score::cp4_kv_prefetch's
    // gate).
    if constexpr (score::kCp4KvPrefetch) {
      if (lane == 4 && is_topk_cta(cta))
        ctl.cp4_ptrs[5] =
            ctl.score.cp4 != 0 && ctl.score.pages > score::kCp4SuspendPages ? 1ull : 0ull;
    }
    {
      // Sixteen page-table loads in flight per lane (the table is cold in L2: one round trip per
      // batch of 512 pages).
      const ScoreWork &w = ctl.score;
      // (A CP4 range: this rank's contiguous quarter of its request, from logical page w.cp4_base.)
      const int base = w.cp4 ? w.cp4_base : 0;
      for (int s = 0; s < w.segs; ++s) {
        const int count = w.seg[s].count, local = w.seg[s].local;
        const int *src =
            p.indexer_table + p.indexer_table_stride * w.seg[s].request + (base + w.seg[s].first);
        for (int j0 = lane; j0 < count; j0 += 32 * 16) {
          int v[16];
#pragma unroll
          for (int u = 0; u < 16; ++u)
            v[u] = j0 + 32 * u < count ? __ldg(src + (j0 + 32 * u)) : 0;
#pragma unroll
          for (int u = 0; u < 16; ++u)
            if (j0 + 32 * u < count)
              score_pages[local + j0 + 32 * u] = v[u];
        }
      }
    }
    // The multi-token mailbox generation: every CTA counts its multi-token calls once per call.
    if (lane == 0) {
      const uint32_t calls = mt_calls + 1u;
      // Kept mod 3 rather than as a raw count: a raw u32 count would repeat a generation at the
      // 2^32 wrap (2^32 is not a multiple of 3); the stage is calls % 3 either way.
      *oproj::mt_epoch_word(p, cta) = calls % uint32_t(mailbox::kGenerations);
      ctl.mt_stage = int(calls % uint32_t(mailbox::kGenerations));
    }
    __syncwarp();
    if (lane == 0)
      mbar_arrive(smem_u32(&ctl.work_ready));
    // After work_ready (the bulk prefetches stay off the path to SCORE's start): a 1/kGrid slice of
    // the QI / Q records, this TOPK CTA's score records and its row's page-table entries (the
    // selected pages are looked up after the selection). Long rows (more than kLongRowPages visible
    // pages): lines read after the KI stream (which passes through L2 evict_first) are prefetched
    // evict_last, so they stay resident through it; shorter calls keep the normal policy.
    if (lane == 1 && is_topk_cta(cta)) {
      const int row = topk_cta_row(cta), b = row / kRows;
      const int visible = visible_pages(ctl.kv[b], row % kRows);
      const uintptr_t first = reinterpret_cast<uintptr_t>(p.kv_indices + p.kv_table_stride * b);
      const uintptr_t lo = (first + 15) & ~uintptr_t(15);
      const uintptr_t hi = (first + uintptr_t(visible) * 4) & ~uintptr_t(15);
      if (hi > lo) {
        if (visible > score::kLongRowPages)
          prefetch_l2_hint(reinterpret_cast<const void *>(lo), uint32_t(hi - lo), l2_evict_last());
        else
          prefetch_l2(reinterpret_cast<const void *>(lo), uint32_t(hi - lo));
      }
    }
    if (lane == 3) {
#if MEGA_ATTENTION_BATCH == 4 || MEGA_ATTENTION_BATCH >= 6
      constexpr size_t kRecs = arena::kQiRecBytes;
#else
      constexpr size_t kRecs =
          arena::kQiRecBytes + arena::kQRecBytes; // contiguous: QI then Q records
#endif
      constexpr size_t kChunk = (kRecs / kGrid + 127) / 128 * 128;
      const size_t lo = size_t(cta) * kChunk, hi = lo + kChunk < kRecs ? lo + kChunk : kRecs;
      bool long_call = false;
#pragma unroll 1
      for (int b = 0; b < kBatch; ++b)
        long_call = long_call || visible_pages(ctl.kv[b], kRows - 1) > score::kLongRowPages;
      if (lo < hi) {
        if (long_call)
          prefetch_l2_hint(p.arena + arena::kQiRec + lo, uint32_t(hi - lo), l2_evict_last());
        else
          prefetch_l2(p.arena + arena::kQiRec + lo, uint32_t(hi - lo));
      }
    }
    if (kBatch >= 4 && lane >= 12 && lane < 12 + kWorld && lane - 12 != p.tp_rank &&
        ctl.cp4_mask != 0u && cp4::available(p)) {
      const uint64_t *peer_word =
          reinterpret_cast<const uint64_t *>(p.tp_peer[lane - 12] + p.tp_px_offset) + cta;
      uint64_t discard;
      asm volatile("ld.relaxed.sys.global.u64 %0, [%1];"
                   : "=l"(discard)
                   : "l"(peer_word)
                   : "memory");
      (void)discard;
    }
    // Address translations of the late hops' first accesses on this SM (one per-line L2 prefetch
    // each, off every path): the attention output image and its scale atoms that the OPROJ producer
    // loads right after OReady, and the FINAL token's residual input row and output rows.
    if (lane == 6 && ctl.oproj_item >= 0) {
      asm volatile("prefetch.global.L2 [%0];" ::"l"(p.o_out));
      asm volatile("prefetch.global.L2 [%0];" ::"l"(p.o_sf_out));
    }
    if (lane == 7 && is_final_cta(cta)) {
      const size_t at =
          size_t((cta - kFinalCtaBase) / 2) * kHidden + size_t(cta & 1) * (kHidden / 2);
      asm volatile("prefetch.global.L2 [%0];" ::"l"(p.layer_input + at));
      asm volatile("prefetch.global.L2 [%0];" ::"l"(p.attention_residual + at));
      asm volatile("prefetch.global.L2 [%0];" ::"l"(p.post_attention_norm + at));
    }
    // This TOPK CTA's score records: short rows as one normal prefetch; long rows (row pairs: each
    // rank one half of the row) resident through the KI stream, so that SCORE's 8-byte record
    // stores land in valid lines (no partial-sector fill from HBM behind the stream) and the polls
    // hit L2.
    if (lane == 5 && is_topk_cta(cta)) {
      const int row = topk_cta_row(cta), visible = visible_pages(ctl.kv[row / kRows], row % kRows);
      const uint32_t bytes = (uint32_t(visible) * 8u + 15u) & ~15u;
      if (((ctl.cp4_mask >> (row / kRows)) & 1u)) {
        // A CP4 row: the local records of the two heads this CTA selects ([head][local page], kept
        // resident). (The row's local pages as cp4_select counts them: the request's quarter,
        // clipped to the row's history pages.)
        const int cp4_nq = history_pages(ctl.kv[row / kRows]),
                  cp4_lb0 = cp4_local_base(cp4_nq, p.tp_rank);
        const int cp4_m = max(0, min(cp4_local_pages(cp4_nq, p.tp_rank), visible - 1 - cp4_lb0));
        const uint32_t lb = (uint32_t(cp4_m) * 8u + 15u) & ~15u;
        const uint8_t *rec = p.arena + arena::kScoreRec + size_t(row) * kMaxPages * 8;
        for (int hh = 0; hh < 2; ++hh)
          prefetch_l2_hint(rec + size_t(2 * (cta & 1) + hh) * kCp4HeadPages * 8, lb,
                           l2_evict_last());
      } else if (visible <= score::kLongRowPages) {
        prefetch_l2(p.arena + arena::kScoreRec + size_t(row) * kMaxPages * 8, bytes);
      } else {
        uint32_t lo = 0u, hi = bytes;
        const uint32_t half = min(bytes, (bytes / 2u + 127u) & ~127u);
        lo = (cta & 1) ? half : 0u;
        hi = (cta & 1) ? bytes : half;
        const uint64_t keep = l2_evict_last();
        const uint8_t *rec = p.arena + arena::kScoreRec + size_t(row) * kMaxPages * 8;
        for (uint32_t o = lo; o < hi; o += 16384u)
          prefetch_l2_hint(rec + o, min(16384u, hi - o), keep);
      }
    }
    __syncwarp();
    if (elect_one()) {
      // KI / K / V finishers: the cache rows' counter (later page copies of other CTAs wait for
      // it), released here once the workers' rows are stored (side_free: tid 0's arrival after the
      // finisher's worker barrier), so that the release fence holds this otherwise idle thread
      // rather than a worker of the CTA's SCORE. Before this thread's SCORE products: its refills
      // of pages that hold this call's KI rows wait for every KI finisher.
      const FinishTask task = finish_task(cta);
      // (kKvOnIdx: a QI / KI CTA's task also finishes K or V on its part 1: KvReady, and KiReady on
      // a KI CTA.)
      const bool rel0 = task.nh != 0 && task.heads[0] >= kHeads && task.heads[0] != kHeadQi;
      const bool rel1 = kKvOnIdx && task.nh == 2 && task.heads[1] >= kHeads;
      if (rel0 || rel1) {
        mbar_wait<kDiag>(p, dl, 0x748u, smem_u32(&ctl.side_free), 0u);
        uint64_t *w[2] = {
            Counter::at(p.arena, proj::ready_counter(rel0 ? task.heads[0] : task.heads[1])).word,
            Counter::at(p.arena, proj::ready_counter(task.heads[1])).word};
        release_counters(w, rel0 && rel1 ? 2 : 1);
      }
#if MEGA_ATTENTION_BATCH == 4 || MEGA_ATTENTION_BATCH >= 6
      if (task.nh == 2 && task.heads[0] < kHeads) {
        mbar_wait<kDiag>(p, dl, 0x75au, smem_u32(&ctl.side_free), 0u);
        uint64_t *w[1] = {Counter::at(p.arena, arena::kCntQReadyReq0 + task.request).word};
        release_counters(w, 1);
      }
#endif
      score::issue_score<kDiag>(p, dl, tmem, scratch_u32, ctl.score, ki, score_pages, ctl.kv,
                                smem_u32(&ctl.dq_ready[0]), smem_u32(&ctl.mma_done[0]),
                                smem_u32(&ctl.qi_staged), ctl.epoch, 0);
    }
    __syncwarp();
    // Row pairs: the row's Q block into attn::kQRow while the workers select (the Q records are
    // complete long before the selection; the items' QK products wait for q_staged), once the
    // workers have left SCORE's buffers (q_free).
    if (is_topk_cta(cta) && attn_request(cta) >= 0) {
      // The K / V copies' tensor map back into the TMA unit's descriptor cache ahead of the first
      // ATTN copies (prefetched at the entry, but the PROJ, KI and Wo maps pass through the cache
      // before its first use, about ten microseconds later).
      if (lane == 0)
        prefetch_tensormap(&p.tm_k);
      mbar_wait<kDiag>(p, dl, 0x74fu, smem_u32(&ctl.q_free), 0u);
      attn::stage_q_row_warp<kDiag>(p, dl, scratch, cta >> 1, uint32_t(ctl.epoch), ctl.epoch, lane);
      __syncwarp();
      if (lane == 0)
        mbar_arrive(smem_u32(&ctl.q_staged));
      // Rows whose items follow the selection (the producer's `known` rule): the CTA's first items
      // (score::kEarlyAttnItems) as soon as the selection exists, beside the producer's later ones.
      const int ab = attn_request(cta);
      if (!(visible_pages(ctl.kv[ab], kRows - 1) <= kTopK && ctl.score.pages == 0)) {
        if (elect_one()) {
          // The items' ring slots (their PROJ uses were released long ago) and the copies' operands
          // before the selection exists: only the copy instructions follow the topk_done wait (code
          // first run right after a wait costs an instruction-fetch round trip on the critical
          // path).
          static_assert(score::kEarlyAttnItems == 2, "two early items");
          const int s0 = kPairSlots * (cta & 1), nrp = new_row_page(ctl.kv[ab]);
          const uint64_t policy = l2_evict_first();
          const uint32_t slot0 = ring_reserve<kDiag>(p, dl, ring, attn_item0);
          const uint32_t slot1 = ring_reserve<kDiag>(p, dl, ring, attn_item0 + 1u);
          mbar_wait<kDiag>(p, dl, 0x7f2u, smem_u32(&ctl.topk_done), 0u);
          const int logical0 = ctl.topk_ids[s0], logical1 = ctl.topk_ids[s0 + 1];
          if (logical0 >= 0) { // (the valid slots are a prefix)
            score::copy_kv_reserved<kDiag>(p, dl, ring, attn_item0, slot0, ctl.topk_phys[s0],
                                           logical0 >= nrp, ctl.epoch, policy);
            if (logical1 >= 0)
              score::copy_kv_reserved<kDiag>(p, dl, ring, attn_item0 + 1u, slot1,
                                             ctl.topk_phys[s0 + 1], logical1 >= nrp, ctl.epoch,
                                             policy);
          }
        }
        __syncwarp();
      }
    }
    // (No K / V prefetch of the row's other slots at topk_done: the second round's copies, issued
    // as the first round's slots free up, land from HBM before the groups finish their first items,
    // while a prefetch here would queue 72 KB of bulk requests on this SM's copy engine ahead of
    // the first round's copies.)
    __syncwarp();
  } else {
    // This CTA's head-finisher task (none: nh = 0).
    const FinishTask task = finish_task(cta);
    const bool finish = task.nh != 0; // all 16 worker warps (see proj::fin_head)
    // ---- NORM ((token, slice) tasks on the last kNormCtas CTAs; independent of every other CTA)
    // ----
    if (norm_cta) {
      const int c = cta - kNormCtaBase;
      proj::norm_slice(p, scratch, c % kTokens, c / kTokens, tid, warp, lane, norm_in,
                       &ctl.norm_loads_done);
    }
    // The finisher's per-token inputs (gammas, slot, RoPE row) depend on no CTA: loaded after NORM
    // (the RoPE row's address depends on a position load; waited before NORM it would hold up the
    // XqReady arrival).
    proj::FinInputs fin;
    if (finish)
      proj::fin_prefetch(p, proj::fin_head(task, warp >> 3), (warp & 7) + kRows * task.request,
                         lane, fin);
    // ---- PROJ: the accumulator as partial records ----
    if (proj) {
      proj::run_proj_parts<kDiag>(p, dl, ring, tmem, scratch_u32, it, smem_u32(&ctl.act_full[0]),
                                  smem_u32(&ctl.sfa_full), smem_u32(&ctl.acc_part[0]), 0u,
                                  kWeightScale, warp, lane);
      proj::store_partials(p, tmem, it, warp, lane);
      // The head finishers acquire this counter, then read the partials: one release per K split.
      worker_sync();
      if (tid == 0) {
        uint64_t *w[1] = {Counter::at(p.arena, arena::kCntPartReady0 + it.head).word};
        release_counters(w, 1);
        ctl.part_released = 1u;
      }
    }
    // This call's epoch, CP4 mask and peer-exchange call counter (set by the MMA warp before
    // work_ready; long complete once NORM / PROJ are done).
    mbar_wait<kDiag>(p, dl, 0x74du, smem_u32(&ctl.work_ready), 0u);
    tag = uint32_t(ctl.epoch);
    // ---- head finishers ----
    if (finish) {
      proj::qkfin_records<kDiag>(p, dl, finish_task(cta_index()), fin, ctl.epoch, tag, tid,
                                 ctl.cp4_mask, ctl.px_epoch);
      worker_sync();
      // (QI records carry their own tag: SCORE polls them without a release. The KI / K / V cache
      // rows' counters are released by the MMA warp after side_free below: a fence on a worker
      // thread would hold the CTA's SCORE.)
    }
    // The side KI buffers (the PROJ / finisher scratch) are free: every worker passed the last
    // barrier of NORM, PROJ and the head finish, so SCORE's producer streams all kKiBufs pages
    // ahead of the QI tile.
    if (tid == 0)
      mbar_arrive(smem_u32(&ctl.side_free));
    mbar_wait<kDiag>(p, dl, 0x741u, smem_u32(&ctl.work_ready), 0u);
    // TOPK CTAs: the row's page table into shared memory while this CTA's SCORE runs (topk_row
    // reads it).
    if (is_topk_cta(cta))
      score::topk_table_copy(p, scratch, topk_cta_row(cta), ctl.kv, smem_u32(&ctl.topk_table), tid,
                             ((ctl.cp4_mask >> (topk_cta_row(cta) / kRows)) & 1u) == 0u);
    // ---- SCORE: the range's pages on the four worker groups ----
    if (ctl.score.items > 0)
      score::score_group<kDiag>(p, dl, ki, scratch, tmem, ctl.score, smem_u32(&ctl.dq_ready[0]),
                                smem_u32(&ctl.mma_done[0]), smem_u32(&ctl.qi_staged), tag,
                                ctl.px_epoch, ctl.epoch, ctl.positions, warp / kGroupWarps,
                                warp % kGroupWarps, lane);
    // Row pairs: the peer's barrier initialization (published by the entry's cluster arrival)
    // precedes the pair's st.async and remote arrivals (and OPROJ's).
    cluster_wait();
    // ---- TOPK: row topk_cta_row(cta), after every group has left the ring ----
    if (is_topk_cta(cta)) {
      worker_sync();
      if (tid == 0)
        mbar_arrive(smem_u32(&ctl.q_free)); // SCORE's buffers (and kQRow) are free
      const int row = topk_cta_row(cta);
      // Both CTAs of the pair select the row: one writes kv_block_indexes.
      const bool first = (cta & 1) == 0;
      score::topk_row<kDiag>(p, dl, scratch, row, ctl.kv, tag, tid, ctl.topk_phys, ctl.topk_ids,
                             smem_u32(&ctl.topk_done), smem_u32(&ctl.topk_table), first,
                             ((ctl.cp4_mask >> (row / kRows)) & 1u) != 0u, ctl.px_epoch,
                             ((ctl.cp4_mask >> (row / kRows)) & 1u) == 0u,
                             smem_u32(&ctl.cp4_ptrs[0]));
      // (A CP4 row's selection ends without a worker barrier, score::cp4_select: ATTN's list
      // barrier below follows.)
    }
    // ---- ATTN: this CTA's slots of its row (every group has left SCORE's ring items and tensor
    // memory), then the row pair's merge ---- The item list (an empty one on a CTA without ATTN
    // rows: the producer and the issue thread wait for it).
    int count = 0;
    const int ab = attn_request(cta);
    // Row pair: slots 8 k .. 8 k + 7 of row cta / 2 (k = cta % 2) on the worker groups, then the
    // merge of heads 8 k .. 8 k + 7 of the row's 16 splits (this CTA's staged ones and the peer's)
    // instead of COMBINE.
    const int row = cta >> 1, rank = cta & 1;
    // Both ranks have their own selection (without TopK the list is known): the Q row is staged by
    // the MMA warp.
    worker_sync();
    if (ab >= 0)
      count = attn::build_pair_items(p, cta, ctl.kv[ab], scratch, ctl.attn_items, &ctl.attn_count,
                                     ctl.topk_phys, tid);
    if (tid == 0) {
      ctl.attn_count = count;
      mbar_arrive(smem_u32(&ctl.attn_list));
    }
    // (The row's Q block is staged at attn::kQRow by the MMA warp: q_staged.)
    if (count > 0) {
      const int g = warp / kGroupWarps;
      attn::run_group_items<kDiag>(p, dl, ring, scratch, tmem, ctl.attn_items, count, ctl.kv[ab],
                                   attn_item0, smem_u32(&ctl.attn_gqk[g]),
                                   smem_u32(&ctl.attn_gpv[g]), g, warp % kGroupWarps, lane,
                                   kPairSlots * rank, smem_u32(&ctl.q_staged));
    } else if (is_topk_cta(cta) && ab >= 0) {
      // A row-pair CTA without items (its row sees at most 8 pages) still waits for the MMA
      // warp's Q-row staging before it leaves ATTN: kQRow lies in the scratch that OPROJ's image
      // and FINAL reuse (the items' QK waits cover the others).
      if (tid == 0)
        mbar_wait<kDiag>(p, dl, 0x747u, smem_u32(&ctl.q_staged), 0u);
    }
    worker_sync(); // every item's staged words are in tensor memory (the V images, the exchange
                   // regions, are free)
    if (ab >= 0) {
      // This CTA's receive region is free: the peer may push the words of this CTA's heads.
      if (tid == 0)
        mbar_arrive_cluster_relaxed(mapa_shared(smem_u32(&ctl.pair_free), uint32_t(rank ^ 1)));
      tc_fence_after();
      attn::pair_exchange(scratch, tmem, count, rank,
                          mapa_shared(smem_u32(&ctl.peer_stats[0]), uint32_t(rank ^ 1)),
                          mapa_shared(smem_u32(&ctl.stats_full), uint32_t(rank ^ 1)), warp, lane);
      tc_fence_before();
      worker_sync(); // this CTA's own statistics and the staged words of the peer's heads
      if (tid == 0)
        attn::pair_push<kDiag>(p, dl, scratch, rank, smem_u32(&ctl.pair_free),
                               mapa_shared(smem_u32(&ctl.pair_full), uint32_t(rank ^ 1)));
      // The merge weights while the peer's words are in flight (its statistics landed first).
      while (!mbar_try(smem_u32(&ctl.stats_full), 0u))
        dl.check(p, 0x74au, 0u, 0u);
      attn::pair_merge_weights(scratch, reinterpret_cast<const uint8_t *>(&ctl.peer_stats[0]), rank,
                               warp, lane, __uint_as_float(uint32_t(ctl.late_params[2])));
      while (!mbar_try(smem_u32(&ctl.pair_full), 0u))
        dl.check(p, 0x745u, 0u, 0u); // the peer's words landed
      worker_sync();                 // this CTA's own words and the merge weights
      attn::pair_merge(p, scratch, row, rank, warp, lane, tag,
                       kLateOutRecords && ((ctl.late_mask >> ab) & 1u) != 0u &&
                           late_out_records(ctl.late_mask),
                       reinterpret_cast<uint8_t *>(ctl.late_params[0]),
                       reinterpret_cast<uint8_t *>(ctl.late_params[1]));
    }
    // o_out / o_sf_out of this rank's heads are read back by the OPROJ CTAs of K split `rank`
    // after this counter (their proxy fence); a pass-0 row (every row of a one-pass call) also
    // completes pass 0's counter (one release for both).
    worker_sync();
    if (tid == 0 && ab >= 0) {
      fence_acq_rel_gpu(); // (release_counters: one release for both counters)
      red_relaxed_add(Counter::at(p.arena, rank ? arena::kCntOReady1 : arena::kCntOReady).word,
                      1ull);
      if (((ctl.late_mask >> ab) & 1u) == 0u)
        red_relaxed_add(
            Counter::at(p.arena, rank ? arena::kCntOReadyEarly1 : arena::kCntOReadyEarly0).word,
            1ull);
    }
    // ---- OPROJ: the Wo item's accumulator reduced / published by the 16 worker warps ----
    // (This call's item, oproj_item_of: a two-pass call moves the long requests' row-pair clusters'
    // items.)
    const bool oproj_now = ctl.oproj_item >= 0;
    const ProjItem oit_now = oproj_item(ctl.oproj_item >= 0 ? ctl.oproj_item : 0);
    if (oproj_now) {
      const ProjItem &oit = oit_now;
      // The Wo half-tile into tensor memory (this CTA's ATTN is complete: every worker passed the
      // last worker barrier after its tensor-memory accesses), then the products, one accumulator
      // per part (oproj::kOprojParts).
      // (Every worker passed the barrier after its ATTN / merge.)
      tc_fence_after();
      oproj::stage_wo<kDiag>(p, dl, ring, tmem, oproj_item0(), warp, lane);
      const uint32_t late = ctl.oproj_late;
      tc_fence_before();
      worker_sync();
      // One pass, or two (oproj_late_requests): the short requests' chunks once their rows are
      // merged, then the long ones'. Each pass: the products over every token column (the
      // producer's image of that pass), the pass's chunks reduced and published, then FINAL's start
      // signal of the pass (OprojDone0 after pass 0, OprojDone after the last pass; a one-pass call
      // arrives on both).
      static_assert(oproj::kOprojParts > 1, "the OPROJ products run as parts");
#if MEGA_ATTENTION_BATCH <= 4 || MEGA_ATTENTION_BATCH >= 7
      if (late == 0u) {
        // One pass (straight-line: the single-pass calls run exactly this code).
        if (warp < oproj::kOprojParts) {
          if (elect_one()) {
            tc_fence_after();
            oproj::issue_oproj_part<kDiag>(p, dl, tmem, scratch_u32, smem_u32(&ctl.o_act_full[0]),
                                           smem_u32(&ctl.o_sfa_full), smem_u32(&ctl.o_acc_part[0]),
                                           warp, true);
          }
          __syncwarp();
        }
        // Three, four and seven requests: the epilogue's instructions once on synthetic values
        // first (warmup, worker warps kOprojParts .. 15, which wait for the accumulator anyway: an
        // instruction-cache warm-up of code that otherwise runs cold right after that wait on every
        // call; see reduce_publish), then the real epilogue: one call site, so the same instruction
        // addresses. Eight requests (oproj::kOprojWarmup): reduce_publish's racing warmup run
        // instead (oproj::reduce_publish_dry, worker warps kOprojParts .. 15 while warps 0 ..
        // kOprojParts - 1 issue the products; its own named barrier, ring slots and tensor-memory
        // columns), then the real epilogue on every worker warp: one call site, so the same
        // instruction addresses.
        if constexpr (oproj::kOprojWarmup) {
#pragma unroll 1
          for (int pass = warp >= oproj::kOprojParts ? 0 : 1; pass < 2; ++pass) {
            uint32_t warmup; // (opaque: the warmup run runs the publish's instructions)
            asm volatile("mov.u32 %0, %1;" : "=r"(warmup) : "r"(uint32_t(pass == 0)));
            if (warmup == 0u) {
#pragma unroll
              for (int j = 0; j < oproj::kOprojParts; ++j)
                mbar_wait<kDiag>(p, dl, 0x712u, smem_u32(&ctl.o_acc_part[j]), 0u);
            }
            tc_fence_after();
            oproj::reduce_publish_dry<kDiag>(p, dl, scratch, tmem, oit, ctl.mt_stage,
                                             smem_u32(&ctl.o_recv), oproj::pass_chunks(0u, 0), tid,
                                             warp, lane, warmup, smem_u32(ring_mem));
            tc_fence_before();
          }
        } else {
#pragma unroll 1
          for (int warmup = warp >= oproj::kOprojParts ? 1 : 0; warmup >= 0; --warmup) {
            if (warmup == 0) {
#pragma unroll
              for (int j = 0; j < oproj::kOprojParts; ++j)
                mbar_wait<kDiag>(p, dl, 0x712u, smem_u32(&ctl.o_acc_part[j]), 0u);
              tc_fence_after();
            }
            oproj::reduce_publish<kDiag>(p, dl, scratch, tmem, oit, ctl.mt_stage,
                                         smem_u32(&ctl.o_recv), oproj::pass_chunks(0u, 0), tid,
                                         warp, lane, warmup != 0);
          }
        }
        // FINAL's start signals (kOprojItems relaxed arrivals per call on each counter).
        if (tid == 0) {
          red_relaxed_add(Counter::at(p.arena, arena::kCntOprojDone0).word, 1ull);
          red_relaxed_add(Counter::at(p.arena, arena::kCntOprojDone).word, 1ull);
        }
      } else {
        constexpr int passes = 2;
#pragma unroll 1
        for (int pass = 0; pass < passes; ++pass) {
          if constexpr (kLateOutRecords) {
            if ((late_out_records(late)) && pass > 0) {
              // The second pass's rows (the long request's) from their merge's output records into
              // the image (the first pass's products have read it and its staged rows, which share
              // the region, are published: the worker barrier at the end of that pass), then its
              // phase of o_act_full (the producer loads no second image).
              oproj::gather_out<kDiag>(p, dl, scratch, oit, tag, tid,
                                       oproj::pass_chunks(late, pass));
              tc_fence_before();
              worker_sync();
              if (tid == 0) {
                mbar_arrive(smem_u32(&ctl.o_act_full[0]));
                mbar_arrive(smem_u32(&ctl.o_act_full[1]));
              }
            }
          }
          // Few tokens: the parts' products issued in parallel by worker warps 0 .. kOprojParts
          // - 1.
          if (warp < oproj::kOprojParts) {
            if (elect_one()) {
              tc_fence_after();
              oproj::issue_oproj_part<kDiag, true>(
                  p, dl, tmem, scratch_u32, smem_u32(&ctl.o_act_full[0]), smem_u32(&ctl.o_sfa_full),
                  smem_u32(&ctl.o_acc_part[0]), warp, pass == 0, uint32_t(pass),
                  oproj::pass_cols(late, pass));
            }
            __syncwarp();
          }
#pragma unroll
          for (int j = 0; j < oproj::kOprojParts; ++j)
            mbar_wait<kDiag>(p, dl, 0x712u, smem_u32(&ctl.o_acc_part[j]), uint32_t(pass));
          tc_fence_after();
          oproj::reduce_publish<kDiag>(p, dl, scratch, tmem, oit, ctl.mt_stage,
                                       smem_u32(pass == 0 ? &ctl.o_recv : &ctl.o_recv1),
                                       oproj::pass_chunks(late, pass), tid, warp, lane);
          // FINAL's start signals: this CTA's publishes of the pass are issued (kOprojItems relaxed
          // arrivals per call on each counter; every mailbox vector carries its own completeness).
          if (tid == 0) {
            if (pass == 0)
              red_relaxed_add(Counter::at(p.arena, arena::kCntOprojDone0).word, 1ull);
            if (pass == passes - 1)
              red_relaxed_add(Counter::at(p.arena, arena::kCntOprojDone).word, 1ull);
          }
          if (pass + 1 < passes) {
            // Pass 0's accumulator columns are read and its staged rows published (each thread
            // loaded the vectors of its multicast stores from shared memory before this barrier):
            // the producer may load pass 1's image over them, and pass 1's products may rewrite the
            // accumulators.
            tc_fence_before();
            worker_sync();
            if (tid == 0)
              mbar_arrive(smem_u32(&ctl.pass0_done));
            tc_fence_after();
          }
        }
      }
    }
    // The finisher task's consumed PROJ partials out of L2 (the worker warps past the re-poison
    // warp, none of them a FINAL thread: off the FINAL path; at seven and eight requests they run
    // FINAL's warm-up after this).
    if (finish && warp > oproj::kFinalWarps)
      proj::drop_partials(p, finish_task(cta_index()), tid - (oproj::kFinalWarps + 1) * 32,
                          kWorkerThreads - (oproj::kFinalWarps + 1) * 32,
                          kQiFold || cp4::available(p));
    // ---- FINAL: half cta % 2 of token (cta - kFinalCtaBase) / 2 ----
    // (FINAL threads and, at seven and eight requests (oproj::kFinalWarmup), the worker warps after
    // the re-poison warp as FINAL's instruction-cache warmup run, see final_token.)
    if (is_final_cta(cta) &&
        (tid < oproj::kFinalThreads || (oproj::kFinalWarmup && warp >= oproj::kFinalWarmupWarp0))) {
#else
      if (late == 0u) {
        // One pass (straight-line: the single-pass calls run exactly this code).
        if (warp < oproj::kOprojParts) {
          if (elect_one()) {
            tc_fence_after();
            oproj::issue_oproj_part<kDiag>(p, dl, tmem, scratch_u32, smem_u32(&ctl.o_act_full[0]),
                                           smem_u32(&ctl.o_sfa_full), smem_u32(&ctl.o_acc_part[0]),
                                           warp, true);
          }
          __syncwarp();
        }
#pragma unroll
        for (int j = 0; j < oproj::kOprojParts; ++j)
          mbar_wait<kDiag>(p, dl, 0x712u, smem_u32(&ctl.o_acc_part[j]), 0u);
        tc_fence_after();
        oproj::reduce_publish<kDiag>(p, dl, scratch, tmem, oit, ctl.mt_stage, smem_u32(&ctl.o_recv),
                                     oproj::pass_chunks(0u, 0), tid, warp, lane);
        // FINAL's start signals (kOprojItems relaxed arrivals per call on each counter).
        if (tid == 0) {
          red_relaxed_add(Counter::at(p.arena, arena::kCntOprojDone0).word, 1ull);
          red_relaxed_add(Counter::at(p.arena, arena::kCntOprojDone).word, 1ull);
        }
      } else {
        constexpr int passes = 2;
#pragma unroll 1
        for (int pass = 0; pass < passes; ++pass) {
          // Few tokens: the parts' products issued in parallel by worker warps 0 .. kOprojParts
          // - 1.
          if (warp < oproj::kOprojParts) {
            if (elect_one()) {
              tc_fence_after();
              oproj::issue_oproj_part<kDiag, true>(
                  p, dl, tmem, scratch_u32, smem_u32(&ctl.o_act_full[0]), smem_u32(&ctl.o_sfa_full),
                  smem_u32(&ctl.o_acc_part[0]), warp, pass == 0, uint32_t(pass),
                  oproj::pass_cols(late, pass));
            }
            __syncwarp();
          }
#pragma unroll
          for (int j = 0; j < oproj::kOprojParts; ++j)
            mbar_wait<kDiag>(p, dl, 0x712u, smem_u32(&ctl.o_acc_part[j]), uint32_t(pass));
          tc_fence_after();
          oproj::reduce_publish<kDiag>(p, dl, scratch, tmem, oit, ctl.mt_stage,
                                       smem_u32(pass == 0 ? &ctl.o_recv : &ctl.o_recv1),
                                       oproj::pass_chunks(late, pass), tid, warp, lane);
          // FINAL's start signals: this CTA's publishes of the pass are issued (kOprojItems relaxed
          // arrivals per call on each counter; every mailbox vector carries its own completeness).
          if (tid == 0) {
            if (pass == 0)
              red_relaxed_add(Counter::at(p.arena, arena::kCntOprojDone0).word, 1ull);
            if (pass == passes - 1)
              red_relaxed_add(Counter::at(p.arena, arena::kCntOprojDone).word, 1ull);
          }
          if (pass + 1 < passes) {
            // Pass 0's accumulator columns are read and its staged rows published (each thread
            // loaded the vectors of its multicast stores from shared memory before this barrier):
            // the producer may load pass 1's image over them, and pass 1's products may rewrite the
            // accumulators.
            tc_fence_before();
            worker_sync();
            if (tid == 0)
              mbar_arrive(smem_u32(&ctl.pass0_done));
            tc_fence_after();
          }
        }
      }
    }
    // The finisher task's consumed PROJ partials out of L2 (worker warps without a FINAL role: off
    // the FINAL path).
    if (finish && warp > oproj::kFinalWarps)
      proj::drop_partials(p, finish_task(cta_index()), tid - (oproj::kFinalWarps + 1) * 32,
                          kWorkerThreads - (oproj::kFinalWarps + 1) * 32, kQiFold);
    // ---- FINAL: half cta % 2 of token (cta - kFinalCtaBase) / 2 ----
    if (is_final_cta(cta) && tid < oproj::kFinalThreads) {
#endif
      const int token = (cta - kFinalCtaBase) / 2;
      const uint32_t late = ctl.late_mask;
      oproj::final_token<kDiag>(p, dl, scratch, token, cta & 1, ctl.mt_stage, ctl.epoch,
                                smem_u32(&ctl.final_recv), ctl.final_peer_sq, tid, warp, lane,
                                late != 0u && ((late >> (token / kRows)) & 1u) == 0u
                                    ? arena::kCntOprojDone0
                                    : arena::kCntOprojDone,
                                smem_u32(&ctl.late_params[3]));
    } else if (is_final_cta(cta) && warp == oproj::kFinalWarps) {
      oproj::final_repoison(p, scratch, (cta - kFinalCtaBase) / 2, cta & 1, ctl.mt_stage, lane);
    }
  }

  // Every tensor-memory access of the CTA is complete before the allocating warp frees it.
  tc_fence_before();
  cta_sync();
  if (warp == kMmaWarp) {
    tc_fence_after();
    tmem_free(tmem, kTmemCols);
  }
  // The cluster barrier pairs: the worker warps waited the entry arrival (before TOPK);
  // the others wait it here. No CTA leaves while its peer may still address its shared memory. The
  // arrival is relaxed: the peer only pushes into this CTA's shared memory (st.async, remote
  // arrivals), and this CTA has waited for every such transfer on its own mbarriers before it got
  // here, so the barrier orders no data (a release arrival would make every thread first wait for
  // its global stores, FINAL's outputs, to drain).
  if (warp >= kWorkerWarps)
    cluster_wait();
  cluster_arrive_relaxed();
  cluster_wait();
}

} // namespace mega_attention_b3_8::MEGA_ATTENTION_NS
