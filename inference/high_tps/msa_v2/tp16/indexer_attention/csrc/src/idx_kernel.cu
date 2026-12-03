// Rank-0 Indexer persistent mega-kernel: kGrid (152) CTAs x 384 threads, 8 consumer + 4 producer
// warps, setmaxnreg 216/72 (200/104 in the multi-wave image), one shared-memory page ring,
// monotonic arena counters, LL records to the attention ranks.
//
// The kernel is compiled for the inline/extended score capacities and the multi-wave, single-wave,
// half-wave and quarter-wave SCORE tilings; m3_launch_indexer selects the image from the launch
// arguments. Every image runs the full static phase schedule in exactly one persistent kGrid (152)
// CTA launch per call; CTAs 148..151 are SCORE CTAs (tile map and the kCntScoreDone target follow
// kGrid) that also run a GATHER quarter.
#include "idx_ops.cuh"

namespace m3 {

// Register split of the multi-wave SCORE image: 200 per consumer thread, 104 per producer thread,
// the same CTA register pool as the 216/72 default (kConsumerRegs / kProducerRegs) used by the
// single-wave, half-wave and quarter-wave images and by the Attention kernel.
constexpr int kIdxMultiConsumerRegs = 200;
constexpr int kIdxMultiProducerRegs = 104;
static_assert(kIdxMultiConsumerRegs % 8 == 0 && kIdxMultiProducerRegs % 8 == 0 &&
                  kConsumerWarps * kIdxMultiConsumerRegs + kProducerWarps * kIdxMultiProducerRegs ==
                      kConsumerWarps * kConsumerRegs + kProducerWarps * kProducerRegs,
              "multi-wave Indexer register split is legal and CTA-pool neutral");
namespace idx {

// ---- producer warps (8..11): weight pages (+ xq stage into op scratch), then centroid tile items.
// Warp 8 keeps the ring copy stream; warps 9..11 take no part in SCORE and proceed to the OWNER /
// GATHER roles.
// -------------------------------------------------------
template <bool kSingleWave, bool kHalfWave = false, bool kQuarterWave = false>
__device__ __forceinline__ void producer_main(const MegaArgs &args, uint8_t *arena,
                                              const RingI &ring, uint8_t *scratch, int cta,
                                              uint32_t epoch, const uint32_t *epoch_w, int P) {
  static_assert(!(kHalfWave && kQuarterWave), "SCORE tile specializations are exclusive");
  ProducerI prod = make_producer_idx(ring);
  if (cta < kProjCtas)
    produce_idx_proj_pages(args, arena, scratch, prod, epoch, epoch_w, cta);
  if (cta < 128)
    score_clear_hist_producer(arena, cta, prod.ptid);
  if (prod.ptid < 32)
    produce_score_tiles<kSingleWave, kHalfWave, kQuarterWave>(args, arena, prod, cta, epoch,
                                                              epoch_w, P);
}

// ---- consumer warps (0..7)
// ---------------------------------------------------------------------------------------------
template <bool kExtended, bool kSingleWave, bool kHalfWave = false, bool kQuarterWave = false>
__device__ __forceinline__ void
consumer_main(const MegaArgs &args, uint8_t *arena, const RingI &ring, uint8_t *scratch, int cta,
              uint32_t epoch, const uint32_t *epoch_w, int P, uint32_t idx_norm_barA,
              uint32_t idx_norm_barB, int tid, int lane, int warp) {
  static_assert(!(kHalfWave && kQuarterWave), "SCORE tile specializations are exclusive");
  ConsumerI cons{ring, 0u};
  // SCORE builds the radix histograms: the 128 producer-side zeroers release kCntHistReady and
  // SCORE acquires it before every RED.
  // ---- phase 0: sliced NORM on the first 64 Q-head PROJ CTAs (8 tok x 8 slices,
  //      the attention kernel's sliced topology and byte-identical math): residual_out[t]
  //      segment, n = Norm(x+res), xq = Qmx(n) (the shared image); 64 release-arrivals of
  //      kCntXqReady. The index projections consume the arena operand:
  //        idx_lookahead == 0: the shared image (xq, xq_scales and the identical public xq_idx copy
  //        are written from it); idx_lookahead != 0: the indexer image Qmx(Norm(FP32(x_idx),
  //        input_gamma)) formed by the same CTA from the staged
  //                            x_idx row (second image, published as xq_idx / xq_idx_scales); the
  //                            shared image then writes residual_out and the public xq pair only.
  //      The CTA's own PROJ work below starts only after the producer's xq stage (gated on all 64
  //      arrivals), so co-residency adds no wait; the staged rows at scratch [0, 44800) are dead
  //      before the xq stage lands there. ----
  if (cta < kQ * proj::kNormSlices) {
    const int tok = cta & (kQ - 1), slice = cta >> 3;
    if (args.idx_lookahead != 0) {
      proj::norm_quant_image_attn_staged<true>(
          kRmsNormEps, tok, slice, nullptr, args.attn_residual_out, args.xq_out, args.xq_scales_out,
          nullptr, nullptr, scratch, proj::kNormXOff, idx_norm_barA, idx_norm_barB, tid, lane,
          warp);
      proj::norm_quant_image_attn_staged<false>(
          kRmsNormEps, tok, slice, arena, nullptr, args.xq_idx_out, args.xq_idx_scales_out, nullptr,
          nullptr, scratch, proj::kNormXIdxOff, idx_norm_barA, idx_norm_barB, tid, lane, warp);
    } else {
      proj::norm_quant_image_attn_staged<true>(
          kRmsNormEps, tok, slice, arena, args.attn_residual_out, args.xq_out, args.xq_scales_out,
          args.xq_idx_out, args.xq_idx_scales_out, scratch, proj::kNormXOff, idx_norm_barA,
          idx_norm_barB, tid, lane, warp);
    }
    Counter::at(arena, kCntXqReady).arrive(tid, true);
    named_sync(10, kBlock);
  }
  epoch = epoch_get(epoch_w); // consumers: first epoch use is inside PROJ/QKFIN
  // Empty SCORE roles publish no scores or histograms. Non-owner CTAs may
  // retire that role before PROJ/QKFIN, allowing selection to overlap K-head
  // compression when no scorer needs the completed block. Owner CTAs keep
  // their late arrival because their producer scratch aliases PROJ operands.
  const int score_ntiles =
      kQuarterWave ? ntiles_quarter_of(P) : (kHalfWave ? ntiles_half_of(P) : ntiles_of(P));
  const bool early_score_done = cta >= kQ * kOwnerGroups && first_tile_of(cta) >= score_ntiles;
  if (early_score_done)
    Counter::at(arena, kCntScoreDone).arrive(tid, true);
  // ---- phase 1: PROJ (+ folded QKFIN) ----
  if (cta < kProjCtas) {
    proj_qkfin_16rows(args, arena, cons, scratch, cta, epoch, P, tid, lane, warp);
  }
  // The xq-stage mbarrier (initialised in every CTA) is dead: TOPK reuses its bytes for the key
  // row.
  if (tid == 0)
    mbar_inval(smem_u32(scratch + kXqStageBarOff));
  // ---- SCORE: every CTA, fixed kGrid (152) arrivals. One block-scaled tcgen05 128xNx128 NVFP4
  //      GEMM per ROUND = per ring tile item of this CTA (tiles c + kGrid*r). Two 8 KiB B buffers,
  //      two 128-column TMEM D buffers and two TMEM tile-scale buffers double-buffer the rounds;
  //      the 256 consumer threads stage each tile (chunk rearrangement + scale words) and read the
  //      results out with a lag of two rounds, so the MMA of round r-1 overlaps the staging of
  //      round r. ----
  const int ntiles =
      kQuarterWave ? ntiles_quarter_of(P) : (kHalfWave ? ntiles_half_of(P) : ntiles_of(P));
  const int nblocks = nblocks_of(P);
  int tile = first_tile_of(cta);
  const bool has_tiles = tile < ntiles;
  if (has_tiles) {
    const uint32_t scratch_s = smem_u32(scratch);
    const uint32_t a_s = (scratch_s + kAStage0 + 1023u) & ~1023u; // 1 KiB-aligned operand images
    if (warp == 0)
      tmem_alloc_512(scratch_s + kTmemAddrOff); // D round buffers and scale columns (kTmem*)
    ScoreCta sc; // no index-Q dependency: prepared before the qk_ready wait
    score_cta_prep<kExtended, kSingleWave, true>(sc, args, arena, scratch, a_s, lane, warp, P);
    if (tid == 0) {
      mbar_init(sc.bar_s, 1);
      mbar_init(sc.bar_s + 8u, 1);
      mbar_init(scratch_s + kAStageBarOff, 1);
      mbar_fence_init();
    }
    // The TMEM address and the mbarrier setup are visible before any consumer uses them: this
    // consumer barrier orders them, the fence orders every consumer's tcgen05 accesses after warp
    // 0's allocation.
    consumer_sync();
    tcgen05_fence_after_sync();
    // The multi-wave image pairs both consumer quads to zero disjoint halves of each
    // private row while Q-head publication is in flight. Round 0's consumer barrier later orders
    // every zero before the first readout RED. Other images clear the row in place.
    if constexpr (!kSingleWave) {
      score_clear_coarse_local_paired(sc, lane, warp);
    } else {
      score_clear_coarse_local(sc, lane);
    }
    // Only the MMA issuer acquires Q readiness, orders QKFIN's generic global stores into the
    // async proxy and starts the one copy of the index-Q image; round 0 waits for it.
    if (tid == 0) {
      Counter::at(arena, kCntQkReady).spin(16u * epoch);
      fence_proxy_async_global();
      mbar_arrive_expect_tx(scratch_s + kAStageBarOff, kQImgBytes);
      bulk_g2s(a_s, arena + arena::kQ8, kQImgBytes, scratch_s + kAStageBarOff);
    }
    // Producer CTAs clear the coarse/exact rows after issuing projection pages.  Only tid 0
    // acquires the clear counter; round 0's consumer barrier publishes that acquire and every
    // generic B/coarse store. A arrives through its own async-copy mbarrier.
    if (tid == 0)
      Counter::at(arena, kCntHistReady).spin(128u * epoch);
    const uint32_t tmem = lds_u32(scratch_s + kTmemAddrOff);
    constexpr int kTK = kQuarterWave ? kQuarterTileKeys : (kHalfWave ? kHalfTileKeys : kTileKeys);
    int r = 0, pt = 0, ppt = 0;
#pragma unroll 1
    for (; tile < ntiles; tile += kGrid, ++r) {
      // LAG-2 readout: wait mma-done(r-2) (two rounds of slack make it instant), then emit
      // readout-data(r-2) -- it reads only TMEM D[r&1] and is independent of this round's raw
      // item and buffers, so it overlaps warp 8's raw-item stream. B[r&1] and the tile-scale
      // columns of r&1 stay WAR-safe because every consumer waits mma-done(r-2) before writing
      // them; D[r&1] is drained by readout-data(r-2) before tid 0's issue(r) rewrites it (program
      // order + the round's consumer barrier).
      if (r > 1) {
        score_readout_wait(sc, r - 2);
        score_readout_data<kHalfWave, kQuarterWave>(sc, tmem, r - 2, ppt, nblocks, lane, warp);
      }
      // raw tile bytes visible through the full mbarrier (parity: same arithmetic as
      // ConsumerI::acquire)
      mbar_wait(ring.full_s + (cons.item & (kIdxRingSlots - 1)) * 8u, (cons.item >> 3) & 1u);
      const uint32_t slot_s = ring.ring_s + (cons.item & (kIdxRingSlots - 1)) * kIdxRingSlotBytes;
      score_stage_tile<kTK>(slot_s, (r & 1) ? sc.b1_s : sc.b0_s, tid);
      score_stage_scales<kTK / 32>(slot_s + kTileScaleOff,
                                   tmem + kTmemSfbCol + uint32_t(r & 1) * kTmemSfbStride, lane,
                                   warp);
      if (r == 0) {
        mbar_wait(scratch_s + kAStageBarOff, 0u);
        score_stage_scales<4>(a_s + kQImgScaleOff, tmem + kTmemSfaCol, lane, warp);
      }
      consumer_sync();    // all generic shared writers and TMEM scale stores visible to the issuer
      cons.release(lane); // raw item consumed; producer warp 8 may prefetch further tiles
      if (tid == 0) {
        // This issuer-side generic->async proxy fence follows the CTA barrier and complements
        // (never replaces) every writer's pre-barrier fence before the tcgen05 async consumer.
        fence_proxy_async();
        score_issue_round<kHalfWave, kQuarterWave>(sc, tmem, r);
      }
      __syncwarp(); // warp 0 reconverges behind the issuing thread before the next collective op
      ppt = pt;
      pt = tile;
      if constexpr (kSingleWave) {
        ++r;
        break;
      }
    }
    if (r > 1)
      score_readout_round<kHalfWave, kQuarterWave>(sc, tmem, r - 2, ppt, nblocks, lane, warp);
    score_readout_round<kHalfWave, kQuarterWave>(sc, tmem, r - 1, pt, nblocks, lane, warp);
    // The multi-wave image first retires paired upper/lower shared REDs, then those
    // same paired warps merge disjoint halves of each CTA-private coarse row. The
    // following consumer rendezvous orders every global merge before ScoreDone.
    if constexpr (!kSingleWave) {
      // Paired lower/upper warps RED into the same token row. Retire every shared RED before
      // both warps split and merge that row; the following rendezvous orders the global merges
      // before ScoreDone and TMEM deallocation.
      consumer_sync();
      score_flush_coarse_local_paired(sc, lane, warp);
    } else {
      score_flush_coarse_local(sc, lane);
    }
    // The single rendezvous below both retires every warp's TMEM loads and orders
    // all readout REDs/score stores before tid 0's release RED (Counter::arrive presynced
    // precondition), so the score-done arrival of the last-finishing CTA does not wait behind
    // warp 0's local TMEM dealloc or the second barrier trip Counter::arrive(tid, false) would
    // add. The dealloc still executes on warp 0 after every TMEM load retired and before this
    // CTA's exit, keeping the per-epoch alloc/dealloc balance; no cross-CTA reader observes it.
    consumer_sync();
    // Every SCORE waiter has retired (the barrier above joins every consumer's final mma-done
    // wait and A-stage wait): the mbarriers are dead, TOPK reuses their bytes for the key row.
    if (tid == 0) {
      mbar_inval(sc.bar_s);
      mbar_inval(sc.bar_s + 8u);
      mbar_inval(scratch_s + kAStageBarOff);
    }
    Counter::at(arena, kCntScoreDone).arrive(tid, true);
    if (warp == 0)
      tmem_dealloc_512(tmem);
  }
  if (!has_tiles && !early_score_done)
    Counter::at(arena, kCntScoreDone).arrive(tid, false);
  // ---- TOPK + publish (token t: quarter 0 on CTA kTopkCta0 + t; quarters 1..3 on kTopkQCta0 + 3t
  // + (q-1),
  //      cooperating only on long sparse rows -- see topk_publish) ----
  // Upper bound: CTAs 148..151 own no TOPK token (t = 8..11 would alias kIdxIds/kIdxLengths and the
  // token-0 fine-histogram workspace).
  if (cta >= kTopkQCta0 && cta < kTopkCta0 + kQ) {
    const int t = cta >= kTopkCta0 ? cta - kTopkCta0 : (cta - kTopkQCta0) / (kTopkSplit - 1);
    const int qq = cta >= kTopkCta0 ? 0 : 1 + (cta - kTopkQCta0) % (kTopkSplit - 1);
    const int C = (P + t + 1 + kBlockTokens - 1) / kBlockTokens;
    bool active = true;
    bool warp_acquire = false;
    bool split = C >= kTopkSplitMinC;
    if constexpr (kExtended)
      split = split && C <= kMaxBlocks;
    active = qq == 0 || split;
    // Inline sparse selectors use warp 0's direct acquire inside topk_select{,_quarter};
    // dense-prefix and extended-capacity paths retain the block-wide caller wait.
    if constexpr (!kExtended)
      warp_acquire = C > kTopK;
    if (active) {
      if (!warp_acquire)
        Counter::at(arena, kCntScoreDone).wait(tid, uint32_t(kGrid) * epoch);
      topk_publish<kExtended>(args, arena, epoch, t, P, scratch, cta, qq, tid, lane, warp);
    }
  }
  if (cta < kQ * kOwnerGroups)
    named_sync(12, kBlock); // retire consumer scratch before producer OWNER reuse
  // The current call's SCORE/TOPK publications on this consumer path are
  // complete; owner/gather work remains covered by the MoE's full grid wait.
  if (tid == 0)
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  // ---- OWNER (slice 0 of the attention output) ----
  // Group owners run on this CTA's producer warps after producer-side SCORE, overlapping their
  // epoch-record flight with the consumers' remaining SCORE/tail.
  // ---- GATHER ----
  const bool gather0 = cta >= kGatherCta0 && cta < kGatherCta0 + kQ;
  const bool gather1 = cta >= kGather2Cta0 && cta < kGather2Cta0 + kQ;
  const bool gather2 = cta >= kGather3Cta0 && cta < kGather3Cta0 + kQ;
  const bool gather3 = cta >= kGather4Cta0 && cta < kGather4Cta0 + kQ;
  if (gather0 || gather1 || gather2 || gather3) {
    const int tok = gather0   ? cta - kGatherCta0
                    : gather1 ? cta - kGather2Cta0
                    : gather2 ? cta - kGather3Cta0
                              : cta - kGather4Cta0;
    asm volatile("barrier.cta.arrive 9, %0;" ::"n"(kBlock) : "memory");
    const int split = gather0 ? 0 : gather1 ? 1 : gather2 ? 2 : 3;
    coll::gather_token<kBlock, 4>(arena, epoch, tok, args.rank, args.attn_out, scratch, tid, split);
  }
}

} // namespace idx

template <bool kExtended, bool kSingleWave = false, bool kHalfWave = false,
          bool kQuarterWave = false>
__global__ __launch_bounds__(kBlock,
                             1) void indexer_persistent(const __grid_constant__ MegaArgs args) {
  static_assert(!kHalfWave || kSingleWave, "half-wave is a single-wave specialization");
  static_assert(!kQuarterWave || (kSingleWave && !kHalfWave),
                "quarter-wave is a single-wave specialization");
  extern __shared__ __align__(128)
      uint8_t dyn[]; // [0, kOpScratchBytes) op scratch, then the 8-slot idx ring
  __shared__ __align__(8) uint64_t bars[2 * idx::kIdxRingSlots];
  __shared__ __align__(8) uint64_t idx_norm_bars[2]; // staged NORM input chunks (NORM CTAs only)
  __shared__ uint32_t s_epoch;
  const int cta = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int P = past_of(args); // one device-readable-past snapshot per thread/launch
  uint8_t *arena = args.peers[args.rank];
  const bool is_norm = cta < kQ * proj::kNormSlices;
  if (is_norm && tid == 0) {
    mbar_init(smem_u32(&idx_norm_bars[0]), 1);
    mbar_init(smem_u32(&idx_norm_bars[1]), 1);
    mbar_fence_init();
    // With idx_lookahead != 0 the NORM CTA also stages the indexer carrier x_idx (its second image,
    // consumed by the index projections); otherwise only the shared image's operands x / residual /
    // gamma slice.
    if (args.idx_lookahead != 0)
      proj::norm_stage_issue_lookahead(args.x, args.residual, args.x_idx, args.input_gamma,
                                       cta & (kQ - 1), cta >> 3, dyn, smem_u32(&idx_norm_bars[0]),
                                       smem_u32(&idx_norm_bars[1]));
    else
      proj::norm_stage_issue(args.x, args.residual, args.input_gamma, cta & (kQ - 1), cta >> 3, dyn,
                             smem_u32(&idx_norm_bars[0]), smem_u32(&idx_norm_bars[1]));
  }
  if (tid == 0) {
    s_epoch = 0u; // published after the entry barrier (see epoch_publish in m3_sync.cuh)
  }
  idx::ring_init_barriers_idx(bars);
  if (tid == kConsumerThreads +
                 40) { // producer warp 9 lane 8 (idle in ring init): the PROJ xq-stage barrier
    mbar_init(smem_u32(dyn + idx::kXqStageBarOff), 1);
    mbar_fence_init();
  }
  __syncthreads(); // the only block-wide barrier
  // The cold epoch-counter RMW completes behind the entry barrier so producer warps issue their
  // first PROJ page and centroid tile TMAs without a cold round trip; every epoch consumer
  // acquires the value with epoch_get at its first use (xq-ready/K-ready spin targets, record
  // epochs), each of which sits behind a longer real dependency.
  if (tid == 0) {
    uint32_t *ctr = reinterpret_cast<uint32_t *>(arena + arena::kEpochAttn) + cta;
    const uint32_t e = *ctr + 1u;
    *ctr = e; // natural (>= 1) call epochs: 0 stays the unpublished sentinel of epoch_publish
    epoch_publish(&s_epoch, e);
  }
  uint32_t epoch = 0u;
  const idx::RingI ring = idx::make_ring_idx(dyn + kOpScratchBytes, bars);
  if (warp >= kConsumerWarps) {
    if constexpr (!kSingleWave)
      asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(kIdxMultiProducerRegs));
    else
      setmaxnreg_producer();
    idx::producer_main<kSingleWave, kHalfWave, kQuarterWave>(args, arena, ring, dyn, cta, epoch,
                                                             &s_epoch, P);
    if (cta < kQ * kOwnerGroups) {
      named_sync(12, kBlock);
      epoch = epoch_get(&s_epoch);
      if constexpr (!kSingleWave) {
        // A runtime length below the launch bound may leave this CTA with
        // no SCORE tile and thus no SCORE consumer barrier. Its low OWNER slab
        // aliases PROJ's XQ staging. ScoreDone retires every old reader and
        // async writer; the OWNER producer_sync shares this acquire.
        if (args.past_dev != nullptr && idx::first_tile_of(cta) >= idx::ntiles_of(P) &&
            threadIdx.x == kConsumerThreads)
          Counter::at(arena, kCntScoreDone).spin(uint32_t(kGrid) * epoch);
      }
      const int tok = cta / kOwnerGroups, group = cta - tok * kOwnerGroups;
      coll::owner_group_index_producer<kSingleWave>(args.peers, args.rank, epoch, tok, group,
                                                    args.attn_out, dyn,
                                                    threadIdx.x - kConsumerThreads);
    }
    const bool gather0 = cta >= idx::kGatherCta0 && cta < idx::kGatherCta0 + kQ;
    const bool gather1 = cta >= idx::kGather2Cta0 && cta < idx::kGather2Cta0 + kQ;
    const bool gather2 = cta >= idx::kGather3Cta0 && cta < idx::kGather3Cta0 + kQ;
    const bool gather3 = cta >= idx::kGather4Cta0 && cta < idx::kGather4Cta0 + kQ;
    if (gather0 || gather1 || gather2 || gather3) {
      if (epoch == 0u)
        epoch = epoch_get(&s_epoch);
      const int ptid = int(threadIdx.x) - kConsumerThreads;
      asm volatile("barrier.cta.sync 9, %0;" ::"n"(kBlock) : "memory");
      const int tok = gather0   ? cta - idx::kGatherCta0
                      : gather1 ? cta - idx::kGather2Cta0
                      : gather2 ? cta - idx::kGather3Cta0
                                : cta - idx::kGather4Cta0;
      const int split = gather0 ? 0 : gather1 ? 1 : gather2 ? 2 : 3;
      coll::gather_token<kBlock, 4>(arena, epoch, tok, args.rank, args.attn_out, dyn,
                                    kConsumerThreads + ptid, split);
    }
    return;
  }
  if constexpr (!kSingleWave)
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(kIdxMultiConsumerRegs));
  else
    setmaxnreg_consumer();
  idx::consumer_main<kExtended, kSingleWave, kHalfWave, kQuarterWave>(
      args, arena, ring, dyn, cta, epoch, &s_epoch, P, smem_u32(&idx_norm_bars[0]),
      smem_u32(&idx_norm_bars[1]), tid, lane, warp);
}

} // namespace m3

extern "C" {
int m3_indexer_init(int device) {
  if (cudaSetDevice(device) != cudaSuccess)
    return -3;
  if (cudaFuncSetAttribute(m3::indexer_persistent<false>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                           int(m3::kDynamicSmemBytes)) != cudaSuccess)
    return -2;
  if (cudaFuncSetAttribute(m3::indexer_persistent<true>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                           int(m3::kDynamicSmemBytes)) != cudaSuccess)
    return -2;
  if (cudaFuncSetAttribute(m3::indexer_persistent<false, true>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                           int(m3::kDynamicSmemBytes)) != cudaSuccess)
    return -2;
  if (cudaFuncSetAttribute(m3::indexer_persistent<true, true>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                           int(m3::kDynamicSmemBytes)) != cudaSuccess)
    return -2;
  if (cudaFuncSetAttribute(m3::indexer_persistent<false, true, true>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                           int(m3::kDynamicSmemBytes)) != cudaSuccess)
    return -2;
  if (cudaFuncSetAttribute(m3::indexer_persistent<true, true, true>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                           int(m3::kDynamicSmemBytes)) != cudaSuccess)
    return -2;
  if (cudaFuncSetAttribute(m3::indexer_persistent<false, true, false, true>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                           int(m3::kDynamicSmemBytes)) != cudaSuccess)
    return -2;
  if (cudaFuncSetAttribute(m3::indexer_persistent<true, true, false, true>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                           int(m3::kDynamicSmemBytes)) != cudaSuccess)
    return -2;
  int b_prod_inline = 0, b_prod_extended = 0;
  int b_single_inline = 0, b_single_extended = 0, b_half_inline = 0, b_half_extended = 0;
  int b_quarter_inline = 0, b_quarter_extended = 0, sms = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b_prod_inline, m3::indexer_persistent<false>,
                                                    m3::kBlock,
                                                    m3::kDynamicSmemBytes) != cudaSuccess)
    return -2;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b_prod_extended, m3::indexer_persistent<true>,
                                                    m3::kBlock,
                                                    m3::kDynamicSmemBytes) != cudaSuccess)
    return -2;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b_single_inline,
                                                    m3::indexer_persistent<false, true>, m3::kBlock,
                                                    m3::kDynamicSmemBytes) != cudaSuccess)
    return -2;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b_single_extended,
                                                    m3::indexer_persistent<true, true>, m3::kBlock,
                                                    m3::kDynamicSmemBytes) != cudaSuccess)
    return -2;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &b_half_inline, m3::indexer_persistent<false, true, true>, m3::kBlock,
          m3::kDynamicSmemBytes) != cudaSuccess)
    return -2;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &b_half_extended, m3::indexer_persistent<true, true, true>, m3::kBlock,
          m3::kDynamicSmemBytes) != cudaSuccess)
    return -2;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &b_quarter_inline, m3::indexer_persistent<false, true, false, true>, m3::kBlock,
          m3::kDynamicSmemBytes) != cudaSuccess)
    return -2;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &b_quarter_extended, m3::indexer_persistent<true, true, false, true>, m3::kBlock,
          m3::kDynamicSmemBytes) != cudaSuccess)
    return -2;
  if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess)
    return -2;
  return (b_prod_inline * sms >= m3::kGrid && b_prod_extended * sms >= m3::kGrid &&
          b_single_inline * sms >= m3::kGrid && b_single_extended * sms >= m3::kGrid &&
          b_half_inline * sms >= m3::kGrid && b_half_extended * sms >= m3::kGrid &&
          b_quarter_inline * sms >= m3::kGrid && b_quarter_extended * sms >= m3::kGrid)
             ? 0
             : -1;
}
int m3_launch_indexer(const m3::MegaArgs *args, cudaStream_t stream) {
  // In the device-`past` form args->past is the upper bound past_max: the band predicates below are
  // monotone in P, so the selected image is valid for every P <= past_max the kernel reads. The
  // tile counts are those of the compact cache (4 centroid rows per visible block, idx_ops.cuh
  // score_rows_of).
  const bool extended = args->idx_score_stride > m3::kIdxInlineScoreBlocks;
  const bool single_wave = m3::idx::ntiles_of(args->past) <= m3::kGrid;
  // General public-length dispatch: when even the 64-row half tiles fit one wave, the launch
  // takes the half-wave image (identical selection math on up-to-twice-as-many CTAs).
  const bool half_wave = m3::idx::ntiles_half_of(args->past) <= m3::kGrid;
  // The general 32-row image is selected only when every tile fits the fixed physical grid.
  const bool quarter_wave = m3::idx::ntiles_quarter_of(args->past) <= m3::kGrid;
  if (extended && quarter_wave)
    m3::indexer_persistent<true, true, false, true>
        <<<m3::kGrid, m3::kBlock, m3::kDynamicSmemBytes, stream>>>(*args);
  else if (quarter_wave)
    m3::indexer_persistent<false, true, false, true>
        <<<m3::kGrid, m3::kBlock, m3::kDynamicSmemBytes, stream>>>(*args);
  else if (extended && half_wave)
    m3::indexer_persistent<true, true, true>
        <<<m3::kGrid, m3::kBlock, m3::kDynamicSmemBytes, stream>>>(*args);
  else if (half_wave)
    m3::indexer_persistent<false, true, true>
        <<<m3::kGrid, m3::kBlock, m3::kDynamicSmemBytes, stream>>>(*args);
  else if (extended && single_wave)
    m3::indexer_persistent<true, true>
        <<<m3::kGrid, m3::kBlock, m3::kDynamicSmemBytes, stream>>>(*args);
  else if (extended)
    m3::indexer_persistent<true><<<m3::kGrid, m3::kBlock, m3::kDynamicSmemBytes, stream>>>(*args);
  else if (single_wave)
    m3::indexer_persistent<false, true>
        <<<m3::kGrid, m3::kBlock, m3::kDynamicSmemBytes, stream>>>(*args);
  else
    m3::indexer_persistent<false><<<m3::kGrid, m3::kBlock, m3::kDynamicSmemBytes, stream>>>(*args);
  return int(cudaGetLastError());
}
size_t m3_indexer_pages_bytes() {
  return size_t(m3::idx::kProjCtas) * m3::kProjPages * m3::kIdxProjPageBytes;
}
size_t m3_indexer_args_bytes() { return sizeof(m3::MegaArgs); }
}
