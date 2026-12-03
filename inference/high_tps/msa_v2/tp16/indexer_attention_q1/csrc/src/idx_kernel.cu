// Rank-0 Indexer persistent mega-kernel: kGrid (152) CTAs x 384 threads, 8 consumer + 4 producer
// warps, setmaxnreg 216/72, one shared-memory page ring, monotonic arena counters, LL records to
// the attention ranks.
//
// The kernel is compiled for the inline/extended score capacities and the multi-wave, single-wave,
// half-wave and quarter-wave SCORE tilings; every image runs the full static phase schedule, and
// m3_launch_indexer selects the image from the launch arguments. One draft step on rank 0 is
// indexer_persistent (one of the eight images, kGrid = 152 x 384, kDynamicSmemBytes) followed by
// indexer_exchange (kOprojCtas = 112 x 192, kExchStandaloneSmemBytes), launched on the same stream
// as its programmatic dependent; CTAs 148..151 are ordinary SCORE CTAs (completion is
// histogram-sealed) and hold no other role.
#include "idx_ops.cuh"

namespace m3 {

// The generic multi-wave SCORE image gets a pool-neutral producer-biased register split.
// Single-wave/half-wave/quarter-wave Indexer images and the entire Attention kernel retain 216/72.
constexpr int kIdxMultiConsumerRegs = 200;
constexpr int kIdxMultiProducerRegs = 104;
static_assert(kIdxMultiConsumerRegs % 8 == 0 && kIdxMultiProducerRegs % 8 == 0 &&
                  kConsumerWarps * kIdxMultiConsumerRegs + kProducerWarps * kIdxMultiProducerRegs ==
                      kConsumerWarps * kConsumerRegs + kProducerWarps * kProducerRegs,
              "multi-wave Indexer register split is legal and CTA-pool neutral");
namespace idx {

// ---- producer warps (8..11): weight pages (+ xq stage into op scratch), then centroid tile items.
// Warp 8 keeps the ring copy stream; warps 9..11 only contribute their arrival to every tile
// item's full mbarrier (the consumers stage the MMA operands themselves).
// -------------------------------------------------------
template <bool kSingleWave, bool kHalfWave = false, bool kQuarterWave = false>
__device__ __forceinline__ void producer_main(const MegaArgs &args, uint8_t *arena,
                                              const RingI &ring, uint8_t *scratch, int cta,
                                              uint32_t epoch, const uint32_t *epoch_w, int P) {
  static_assert(!(kHalfWave && kQuarterWave), "SCORE tile specializations are exclusive");
  ProducerI prod = make_producer_idx(ring);
  // Cold-arena warm-up: value-free L2 prefetch hints (this call only, default priority) over
  // lines this call's handoffs first touch with partial-line records or RMWs: counter lines,
  // projection records, TopK quarter/exchange records, the key row [0, C) (its last vector
  // straddles C) and the exchange helper plane polled by indexer_exchange. No byte, tag or
  // counter changes.
  if (cta == kGrid - 1 && prod.ptid == 96) {
    prefetch_l2_bulk(arena + arena::kCounters, 64u * uint32_t(arena::kCounterLine));
    prefetch_l2_bulk(arena + kProjRecArenaOff, uint32_t(kProjRecArenaBytes));
    prefetch_l2_bulk(arena + kTopkQOff, uint32_t(kQ * kTopkSplit) * 16u);
    prefetch_l2_bulk(arena + kTopkXchgOff, 2u * kTopkXchgPassBytes);
    prefetch_l2_bulk(arena + arena::kIdxScores,
                     uint32_t(min((nblocks_of(P) + 3) & ~3, kIdxInlineScoreBlocks)) *
                         (kSingleWave ? 4u : 8u)); // tagged rows are 8 B per block
#pragma unroll 1
    for (int i = 0; i < 3; ++i)
      prefetch_l2_bulk(arena + arena::kExchTail + size_t(i) * 65536u, i < 2 ? 65536u : 40960u);
  }
  if (cta < kProjCtas)
    produce_idx_proj_pages<true>(args, arena, scratch, prod, epoch, epoch_w, cta);
  if (cta < 128)
    score_clear_hist_producer(arena, cta, prod.ptid);
  // Dense selection is the complete visible prefix. Keep the per-call histogram-clear arrivals
  // above, but do not issue centroid tile items with no SCORE consumer.
  if (nblocks_of(P) > kTopK) {
    // Every tile reads rows of blocks completed by earlier calls: the stream starts at entry in
    // every image.
    if (prod.ptid < 32)
      produce_score_tiles<!kSingleWave, kSingleWave, kHalfWave, kQuarterWave, true>(args, prod, cta,
                                                                                    P);
    else
      produce_score_arrivals<!kSingleWave, kSingleWave, kHalfWave, kQuarterWave>(prod, cta, P);
  }
}

// ---- consumer warps (0..7)
// ---------------------------------------------------------------------------------------------
template <bool kExtended, bool kSingleWave, bool kHalfWave = false, bool kQuarterWave = false>
__device__ __forceinline__ void
consumer_main(const MegaArgs &args, uint8_t *arena, const RingI &ring, uint8_t *scratch, int cta,
              uint32_t epoch, const uint32_t *epoch_w, int P, uint32_t idx_norm_barA,
              uint32_t idx_norm_barB, int tid, int lane, int warp) {
  static_assert(!(kHalfWave && kQuarterWave), "SCORE tile specializations are exclusive");
  // the multi-wave inline image stores epoch-tagged 8-byte score keys (SCORE) and
  // its TopK stages them concurrently with the seal poll; every other image keeps the u32 key row.
  constexpr bool kTagKeys = !kExtended && !kSingleWave;
  ConsumerI cons{ring, 0u};
  // positions[0] for the private Q RoPE row, read at entry so SCORE's operand prefetch issues the
  // rope loads without a dependent positions round trip (same input word, same row).
  const int score_pos = int(args.positions[0]);
  // ---- phase 0: replicated NORM. Every PROJ CTA forms the same bit-identical
  // index-projection
  //      operand directly in its private shared image while its seven weight pages stream:
  //        idx_lookahead == 0: the shared image Qmx(Norm(x + residual, input_gamma)); CTA 0 is the
  //        sole
  //                            residual/public/arena writer (xq, xq_scales and the identical xq_idx
  //                            copy);
  //        idx_lookahead != 0: the indexer image Qmx(Norm(FP32(x_idx), input_gamma)) staged from
  //        x_idx alone;
  //                            CTA 0 publishes it as xq_idx / xq_idx_scales, and CTA kPubNormCta
  //                            (no PROJ role) forms the shared image and writes residual_out / xq /
  //                            xq_scales / arena. ----
  const bool lookahead = args.idx_lookahead != 0;
  if (cta < kProjCtas) {
    if (lookahead) {
      proj::norm_quant_image_full<kSingleWave, false>(
          kRmsNormEps, 0, nullptr, nullptr, cta == 0 ? args.xq_idx_out : nullptr,
          cta == 0 ? args.xq_idx_scales_out : nullptr, nullptr, nullptr, scratch + kIdxActOff,
          scratch + kIdxActScaleOff, scratch, idx_norm_barA, idx_norm_barB, tid, lane, warp);
    } else {
      proj::norm_quant_image_full<kSingleWave, true>(
          kRmsNormEps, 0, cta == 0 ? arena : nullptr, cta == 0 ? args.attn_residual_out : nullptr,
          cta == 0 ? args.xq_out : nullptr, cta == 0 ? args.xq_scales_out : nullptr,
          cta == 0 ? args.xq_idx_out : nullptr, cta == 0 ? args.xq_idx_scales_out : nullptr,
          scratch + kIdxActOff, scratch + kIdxActScaleOff, scratch, idx_norm_barA, idx_norm_barB,
          tid, lane, warp);
    }
  } else if (lookahead && cta == kPubNormCta) {
    proj::norm_quant_image_full<false, true>(
        kRmsNormEps, 0, arena, args.attn_residual_out, args.xq_out, args.xq_scales_out, nullptr,
        nullptr, nullptr, nullptr, scratch, idx_norm_barA, idx_norm_barB, tid, lane, warp);
  }
  epoch = epoch_get(epoch_w); // consumers: first epoch use is inside PROJ/QKFIN
  // ---- phase 1: PROJ: the 16-row segment, published as records ----
  if (cta < kProjCtas) {
    proj_segment_16rows<(!kSingleWave || kHalfWave || kQuarterWave), kSingleWave>(
        arena, cons, scratch, cta, epoch, tid, lane, warp);
  }
  // ---- SCORE: every CTA, fixed kGrid (152) arrivals. Per ROUND up to TWO consecutive ring tile
  //      items of this CTA (tiles c + kGrid*2r, c + kGrid*(2r+1)) are staged into the round's two
  //      tile buffers and TMEM scale-factor columns by the consumers themselves, then scored by one
  //      block-scaled NVFP4 GEMM each into the round's D columns. Two rounds are in flight (the
  //      readout of round r-2 precedes the staging of round r), so the per-tile fixed costs
  //      (barriers, mma-done wait, issue, readout latency) are paid once per round. ----
  // For C <= 128 there is no score-dependent selection. PROJ, the K head and the
  // histogram-clear arrivals still run; sparse calls retain their epoch targets.
  if (nblocks_of(P) > kTopK) {
    constexpr int kTK = kQuarterWave ? kQuarterTileKeys : (kHalfWave ? kHalfTileKeys : kTileKeys);
    const int ntiles =
        kQuarterWave ? ntiles_quarter_of(P) : (kHalfWave ? ntiles_half_of(P) : ntiles_of(P));
    const int nblocks = nblocks_of(P);
    int tile = first_score_tile<!kSingleWave>(cta, ntiles);
    const bool has_tiles = tile < ntiles;
    if (has_tiles) {
      const uint32_t scratch_s = smem_u32(scratch);
      const uint32_t buf_s = (scratch_s + kScoreBufOff + 1023u) & ~1023u;
      // Every image forms its Q image in-CTA from the projection records (score_private_q) during
      // round 0: the operands that do not depend on the projection are fetched before the setup.
      QkfinPre qpre;   // private-Q operands (input-only loads)
      PrivQSnap qsnap; // first projection-record snapshot (tag-validated in score_private_q)
      score_private_q_issue(arena, lane, warp, qsnap);
      qkfin_prefetch(args, 2 * warp, lane, 0, qpre, score_pos);
      if (warp == 0)
        tmem_alloc_512(scratch_s + kTmemAddrOff);
      ScoreCta sc;
      score_cta_prep<kExtended, kSingleWave, true>(sc, args, arena, scratch, buf_s, lane, warp, P);
      if constexpr (kTagKeys) { // epoch-tagged 8-byte keys (TopK stages them during its seal
                                // poll)
        sc.key_tagged = true;
        sc.key_tag = epoch;
      }
      sc.seal_b = score_seal_block(sc, tile, ntiles, kTK / kRowsPerBlock, nblocks);
      uint32_t chist_pub = 0u;
      if constexpr (!kSingleWave) {
        // Match score_cta_prep: the multi-wave image clears and flushes
        // this row at every sparse device-past. Single-wave images stay direct.
        chist_pub = smem_u32(scratch + kScoreCoarseHistOff);
      }
      if (tid == 0) {
        mbar_init(sc.bar_s, 1);
        mbar_init(sc.bar_s + 8u, 1);
        mbar_fence_init();
      }
      // Every consumer's setup (TMEM address, mbarriers) is visible before round 0; the fence
      // orders every consumer's tcgen05 accesses after warp 0's allocation.
      consumer_sync();
      tcgen05_fence_after_sync();
      if constexpr (!kSingleWave) {
        if (sc.fine_local != nullptr)
          sc.fine_local[tid] = 0u;
        // The multi-wave image pairs both consumer quads to zero disjoint halves of each
        // private row while the first tile item streams; round 0's staged barrier orders every
        // zero before the first readout RED. Other images clear the row in place.
        score_clear_coarse_local_paired(sc, lane, warp);
      } else {
        score_clear_coarse_local(sc, lane);
      }
      // The histogram clear (128 producer-side release arrivals) precedes every readout RED:
      // acquired here, published to all consumers by round 0's staged barrier.
      if (tid == 0)
        hist_spin_acquire(arena, kProdHistReadyArrivals * epoch);
      const uint32_t tmem = lds_u32(scratch_s + kTmemAddrOff);
      int r = 0, pt0 = 0, pt1 = -1, ppt0 = 0, ppt1 = -1;
      bool first = true;
#pragma unroll 1
      for (; tile < ntiles; tile += 2 * kGrid, ++r) {
        const int t1 = !kSingleWave && tile + kGrid < ntiles ? tile + kGrid : -1;
        const int q = r & 1;
        // LAG-2 readout: wait mma-done(r-2) (two full rounds of slack make it instant), then emit
        // readout-data(r-2) -- it reads only D[q] and is independent of this round's raw items.
        // The same wait is the WAR gate of this round's rewrite of the tile buffers and scale
        // columns of q (MMA r-2 was their last reader); D[q] is drained before tid 0's issue(r)
        // rewrites it (program order + the staged barrier).
        if (r > 1) {
          score_readout_wait(sc, r - 2);
          score_readout_data<kTK>(sc, chist_pub, tmem, r - 2, ppt0, ppt1, nblocks, lane, warp);
        }
        // Raw tile bytes visible through the full mbarriers (parity: same arithmetic as
        // ConsumerI::acquire). Pair rounds 0..1 wait the second raw tile only after the first tile
        // is staged (its copy issues when a PROJ page slot is released, so it usually lands later);
        // round 0 forms the Q image in between, overlapping that copy.
        const uint32_t it0 = cons.item, it1 = cons.item + 1u;
        const uint32_t slot0_s = ring.ring_s + (it0 & (kIdxRingSlots - 1)) * kIdxRingSlotBytes;
        const uint32_t slot1_s = ring.ring_s + (it1 & (kIdxRingSlots - 1)) * kIdxRingSlotBytes;
        const bool late1 = r <= 1;
        mbar_wait(ring.full_s + (it0 & (kIdxRingSlots - 1)) * 8u, (it0 >> 3) & 1u);
        if (t1 >= 0 && !late1)
          mbar_wait(ring.full_s + (it1 & (kIdxRingSlots - 1)) * 8u, (it1 >> 3) & 1u);
        score_stage_tile<kTK>(slot0_s, sc.tile_s(q, 0), tid);
        if (warp < 4)
          score_stage_tile_scales(slot0_s, tmem + tmem_sfa_col(q, 0), lane, warp);
        if (r == 0) {
          // The Q image: all eight warps form two heads each from the projection records; one
          // barrier publishes its scale rows, then warps 0..3 write the SFB columns.
          score_private_q(arena, scratch, sc.q_s, epoch, lane, warp, qpre, qsnap);
          consumer_sync();
          if (warp < 4)
            score_stage_q_scales(lds_64(sc.q_s + kQImageScaleOff + 8u * uint32_t(lane & 15)), tmem,
                                 lane, warp);
        }
        if (t1 >= 0) {
          if (late1)
            mbar_wait(ring.full_s + (it1 & (kIdxRingSlots - 1)) * 8u, (it1 >> 3) & 1u);
          score_stage_tile<kTK>(slot1_s, sc.tile_s(q, 1), tid);
          if (warp >= 4)
            score_stage_tile_scales(slot1_s, tmem + tmem_sfa_col(q, 1), lane, warp);
        }
        // Every writer retires its TMEM stores and orders its generic shared stores before the
        // staged barrier; the issuing thread fences again after it (never instead).
        tmem_st_wait();
        fence_proxy_async();
        tcgen05_fence_before_sync();
        consumer_sync();    // staged: both operands of the round visible to the issuing thread
        cons.release(lane); // raw items consumed; producer warp 8 may prefetch further tiles
        if (t1 >= 0)
          cons.release(lane);
        if (tid == 0) {
          fence_proxy_async();
          score_issue_round(sc, tmem, r, t1 >= 0);
        }
        if (first) {
          __syncwarp();
          first = false;
        }
        ppt0 = pt0;
        ppt1 = pt1;
        pt0 = tile;
        pt1 = t1;
        if constexpr (kSingleWave) {
          ++r;
          break;
        }
      }
      if (r > 1)
        score_readout_round<kTK>(sc, chist_pub, tmem, r - 2, ppt0, ppt1, nblocks, lane, warp);
      score_readout_round<kTK>(sc, chist_pub, tmem, r - 1, pt0, pt1, nblocks, lane, warp);
      // Retire all shared histogram REDs, then spread the 256-bin flush over
      // all consumers. The following rendezvous still orders every global
      // merge before the withheld-count release that seals this CTA.
      consumer_sync();
      if constexpr (kTagKeys) {
        // the relaxed seal needs no ordering against this CTA's flush REDs below -- TopK
        // consumes the coarse row only when its exact total equals the population (every count of
        // every CTA, in any order), fine rows by population and keys by tag -- so tid 0 issues it
        // as soon as the barrier above has ordered seal_bin_s, not behind the flush and a second
        // barrier.
        if (tid == 0 && sc.seal_b >= 0)
          red_relaxed_gpu_add(sc.ghist + lds_u32(sc.seal_bin_s), 1u);
      }
      if (tid == 0) {
        // Every SCORE waiter has retired: the last mma-done wait precedes the final readout and
        // the barrier above joins every consumer's final drain. TopK later reuses these bytes as
        // generic key storage.
        asm volatile("mbarrier.inval.shared::cta.b64 [%0];\n"
                     "mbarrier.inval.shared::cta.b64 [%1];" ::"r"(sc.bar_s),
                     "r"(sc.bar_s + 8u)
                     : "memory");
      }
      if constexpr (!kSingleWave) {
        if (sc.fine_local != nullptr) {
          const uint32_t entry = sc.fine_local[tid];
          if (entry != 0u)
            red_relaxed_gpu_add(sc.gfine + ((entry >> 8) - 1u), entry & 255u);
        }
        score_flush_coarse_wide(sc, chist_pub, lane, warp);
      } else {
        score_flush_coarse_local(sc, lane);
      }
      // Histogram seal: every ordinary key/fine/coarse write and every private-coarse
      // flush precedes this rendezvous. The one withheld coarse count is then a release RED, so
      // the exact histogram population proves completion of every candidate-producing CTA. TopK
      // folds its acquire into radix pass 1 instead of crossing the dedicated ScoreDone edge.
      consumer_sync();
      if (tid == 0 && sc.seal_b >= 0) {
        if constexpr (!kTagKeys) // tagged image: the relaxed seal was issued above
          red_release_gpu_add(sc.ghist + lds_u32(sc.seal_bin_s), 1u);
      }
      if (warp == 0)
        tmem_dealloc_512(tmem);
    }
  }
  // The K owner finishes the K head (ring row, block compress) behind its SCORE tiles: nothing of
  // this call waits for it, so it releases the programmatic dependent first (the dependent reads
  // neither the ring nor the index cache).
  if (cta == kKQkfinOwnerCta) {
    if (tid == 0)
      cudaTriggerProgrammaticLaunchCompletion();
    deferred_qkfin_k(args, arena, scratch, epoch, P, tid, lane, warp);
  }
  // ---- TOPK + publish (token t: quarter 0 on CTA kTopkCta0 + t; quarters 1..3 on kTopkQCta0 + 3t
  // + (q-1),
  //      cooperating only on long sparse rows -- see topk_publish). Q=1: CTAs 137..139 (quarters)
  //      and 140 (main). ----
  // Upper bound: CTAs beyond kTopkCta0 + kQ own no TOPK token.
  if (cta >= kTopkQCta0 && cta < kTopkCta0 + kQ) {
    const int t = cta >= kTopkCta0 ? cta - kTopkCta0 : (cta - kTopkQCta0) / (kTopkSplit - 1);
    const int qq = cta >= kTopkCta0 ? 0 : 1 + (cta - kTopkQCta0) % (kTopkSplit - 1);
    const int score_tiles =
        kQuarterWave ? ntiles_quarter_of(P) : (kHalfWave ? ntiles_half_of(P) : ntiles_of(P));
    if (nblocks_of(P) > kTopK && first_score_tile<!kSingleWave>(cta, score_tiles) >= score_tiles) {
      // A selector with no SCORE tile has not acquired this epoch's histogram clear. Carry that
      // acquire to all 256 consumers before population polling.
      if (tid == 0)
        hist_spin_acquire(arena, kProdHistReadyArrivals * epoch);
      consumer_sync();
    }
    topk_publish<kExtended, kSingleWave, kTagKeys>(args, arena, epoch, t, P, scratch, cta, qq, tid,
                                                   lane, warp);
  }
  // ---- Exchange: rank 0's receive runs in indexer_exchange (below), the programmatic dependent of
  // this kernel; neither warp role carries an epilogue here.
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
  uint8_t *arena = args.peers[args.rank];
  const bool lookahead = args.idx_lookahead != 0;
  const bool is_norm = (cta < idx::kProjCtas);
  const bool is_pub_norm = lookahead && cta == idx::kPubNormCta;
  if ((is_norm || is_pub_norm) && tid == 0) {
    mbar_init(smem_u32(&idx_norm_bars[0]), 1);
    mbar_init(smem_u32(&idx_norm_bars[1]), 1);
    mbar_fence_init();
    // PROJ CTAs with idx_lookahead != 0 stage the indexer carrier x_idx alone (no
    // residual: the index projections consume Norm(FP32(x_idx), input_gamma)); every other NORM CTA
    // stages the shared image's operands x / residual / gamma.
    if (lookahead && !is_pub_norm)
      proj::norm_stage_issue_x_only(args.x_idx, args.input_gamma, 0, dyn,
                                    smem_u32(&idx_norm_bars[0]), smem_u32(&idx_norm_bars[1]));
    else
      proj::norm_stage_issue_full(args.x, args.residual, args.input_gamma, 0, dyn,
                                  smem_u32(&idx_norm_bars[0]), smem_u32(&idx_norm_bars[1]));
  }
  if (tid == 0) {
    s_epoch = 0u; // published after the entry barrier (see epoch_publish in m3_sync.cuh)
  }
  idx::ring_init_barriers_idx(bars);
  __syncthreads(); // the only block-wide barrier
  // The cold epoch-counter RMW completes behind the entry barrier so producer warps issue their
  // first PROJ page and KV4 tile TMAs without waiting a cold round trip; every epoch consumer
  // acquires the value with epoch_get at its first use (xq-ready/K-ready spin targets, record
  // epochs), each of which sits behind a longer real dependency.
  if (tid == 0) {
    uint32_t *ctr = reinterpret_cast<uint32_t *>(arena + arena::kEpochAttn) + cta;
    const uint32_t e = *ctr + 1u;
    *ctr = e; // the per-CTA call epoch advances by one per launch
    epoch_publish(&s_epoch, e);
    // Entry receipt: CTA 0's epoch thread publishes {epoch} to every peer BEFORE any indexer
    // work. The completion preceding it is rank 0's exchange kernel of call epoch-1 (the 112 CTAs
    // whose validated loads consumed every source's records of that call), which this kernel
    // follows on the same stream. Consumers are the exch_receipt_check gates of the 15 ranks'
    // pushing threads on dense / all-forced rows; sparse rows take
    // the same guarantee from the current-epoch LL records stamped below (attn_ops.cuh op_oproj).
    if (cta == 0)
      coll::exch_receipt_publish(args.peers, e);
  }
  uint32_t epoch = 0u;
  const idx::RingI ring = idx::make_ring_idx(dyn + kOpScratchBytes, bars);
  if (warp >= kConsumerWarps) {
    if constexpr (!kSingleWave)
      asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(kIdxMultiProducerRegs));
    else
      setmaxnreg_producer();
    idx::producer_main<kSingleWave, kHalfWave, kQuarterWave>(args, arena, ring, dyn, cta, epoch,
                                                             &s_epoch, past_of(args));
    return;
  }
  if constexpr (!kSingleWave)
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(kIdxMultiConsumerRegs));
  else
    setmaxnreg_consumer();
  idx::consumer_main<kExtended, kSingleWave, kHalfWave, kQuarterWave>(
      args, arena, ring, dyn, cta, epoch, &s_epoch, past_of(args), smem_u32(&idx_norm_bars[0]),
      smem_u32(&idx_norm_bars[1]), tid, lane, warp);
  if (tid == 0)
    cudaTriggerProgrammaticLaunchCompletion();
}

__global__ __launch_bounds__(6 * 32,
                             1) void indexer_exchange(const __grid_constant__ MegaArgs args) {
  cudaGridDependencySynchronize();
  extern __shared__ __align__(128) uint8_t dyn[];
  const int cta = blockIdx.x, tid = threadIdx.x;
  uint8_t *arena = args.peers[args.rank];
  const uint32_t epoch =
      ld_relaxed_gpu(reinterpret_cast<const uint32_t *>(arena + arena::kEpochAttn) + cta);
  if (cta < kOprojCtas) {
    coll::exch_recv_chunk_early6<false>(arena, epoch, cta, 0, args.attn_out, dyn, 0, tid);
  }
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
  const bool single_wave = m3::idx::ntiles_of(args->past) <= m3::kGrid &&
                           m3::idx::nblocks_of(args->past) < m3::idx::kTopkSplitMinC;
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

  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(m3::kOprojCtas, 1, 1);
  cfg.blockDim = dim3(6 * 32, 1, 1);
  cfg.dynamicSmemBytes = m3::coll::kExchStandaloneSmemBytes;
  cfg.stream = stream;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, m3::indexer_exchange, *args);
  return int(cudaGetLastError());
}
size_t m3_indexer_pages_bytes() {
  return size_t(m3::idx::kProjCtas) * m3::kProjPages * m3::kIdxProjPageBytes;
}
size_t m3_indexer_args_bytes() { return sizeof(m3::MegaArgs); }
}
