#include "ia_idx_ops.cuh"

namespace m3ia {

// Register split of the generic multi-wave SCORE image (consumer / producer warps), pool-neutral
// against the 216/72 default that the single-wave, half-wave and quarter-wave images and the
// attention kernel keep.
constexpr int kIdxMultiConsumerRegs = 200;
constexpr int kIdxMultiProducerRegs = 104;
static_assert(kIdxMultiConsumerRegs % 8 == 0 && kIdxMultiProducerRegs % 8 == 0 &&
                  kConsumerWarps * kIdxMultiConsumerRegs + kProducerWarps * kIdxMultiProducerRegs ==
                      kConsumerWarps * kConsumerRegs + kProducerWarps * kProducerRegs,
              "multi-wave Indexer register split is legal and CTA-pool neutral");
namespace idx {

// The rest layer's attention residual is stored (consumer threads of its writing CTA): its kCntMoeIn arrival.
__device__ __forceinline__ void moe_in_residual_arrive(const MegaArgs &args, int tid) {
  moe_in_fence();
  consumer_sync();
  if (tid == 0)
    moe_in_arrive(args.rest_arena);
}

template <bool kSingleWave, bool kHalfWave = false, bool kQuarterWave = false>
__device__ __forceinline__ void producer_main(const MegaArgs &args, uint8_t *arena,
                                              const RingI &ring, uint8_t *scratch, int cta,
                                              uint32_t epoch, const uint32_t *epoch_w, int P) {
  static_assert(!(kHalfWave && kQuarterWave), "SCORE tile specializations are exclusive");
  if (args.ia_flags & kIaNoIdx)
    return;
  ProducerI prod = make_producer_idx(ring);
  {
    // CTA 0 lands first when the kernel is released early by the previous MoE (the highest block indices land last).
    if (cta == 0 && prod.ptid == 96) {
      prefetch_l2_bulk(arena + arena::kCounters, 64u * uint32_t(arena::kCounterLine));
      prefetch_l2_bulk(arena + kProjRecArenaOff, uint32_t(kProjRecArenaBytes));
      prefetch_l2_bulk(arena + kTopkQOff, uint32_t(kQ * kTopkSplit) * 16u);
      prefetch_l2_bulk(arena + kTopkXchgOff, 2u * kTopkXchgPassBytes);
      prefetch_l2_bulk(arena + arena::kIdxScores,
                       uint32_t(min((nblocks_of(P) + 3) & ~3, kIdxInlineScoreBlocks)) * (kSingleWave ? 4u : 8u));
    }
    // Spread over early-landing CTAs, one bulk warm each, so no PROJ CTA's page queue carries several hundred KB:
    // the exchange helper plane (CTAs 16..18) and the late CTAs' SCORE tiles (CTA 2 + j: late CTA kLateCta0 + j).
    if (cta >= 16 && cta < 19 && prod.ptid == 96)
      prefetch_l2_bulk(arena + arena::kExchTail + size_t(cta - 16) * 65536u, cta < 18 ? 65536u : 40960u);
  }
  // Translation warm of this layer's compact index cache / scales (16 B per 2 MiB, value-free).
  if (cta == 1 && prod.ptid == 96 && nblocks_of(P) > kTopK) {
    const size_t rows = size_t(score_rows_of(P));
#pragma unroll 1
    for (size_t off = 0; off < rows * 64; off += size_t(2) << 20)
      prefetch_l2_bulk(args.idx_cache + off, 16u);
#pragma unroll 1
    for (size_t off = 0; off < rows * 8; off += size_t(2) << 20)
      prefetch_l2_bulk(args.idx_cache_scales + off, 16u);
  }
  if constexpr (!kSingleWave) {
    if (cta >= 2 && cta < 2 + kGrid - kLateCta0 && prod.ptid == 96 && nblocks_of(P) > kTopK) {
      const int ntiles = ntiles_of(P), nrows_data = data_rows_of(P), c = kLateCta0 + cta - 2;
#pragma unroll 1
      for (int t = first_score_tile<true>(c, ntiles); t < ntiles; t += kGrid) {
        const int pn = max(0, min(kTileKeys, nrows_data - t * kTileKeys));
        if (pn > 0) {
          prefetch_l2_bulk(args.idx_cache + size_t(t) * kTileKeys * 64, uint32_t(pn) * 64u);
          prefetch_l2_bulk(args.idx_cache_scales + size_t(t) * kTileKeys * 8, uint32_t(pn) * 8u);
        }
      }
    }
  }
  if (cta < kProjCtas)
    produce_idx_proj_pages<true>(args, arena, scratch, prod, epoch, epoch_w, cta);
  if (cta < 128)
    score_clear_hist_producer(arena, cta, prod.ptid);

  if (nblocks_of(P) > kTopK) {

    if (prod.ptid < 32)
      produce_score_tiles<!kSingleWave, kSingleWave, kHalfWave, kQuarterWave, true>(args, prod, cta,
                                                                                    P);
    else
      produce_score_arrivals<!kSingleWave, kSingleWave, kHalfWave, kQuarterWave>(prod, cta, P);
  }
}

template <bool kExtended, bool kSingleWave, bool kHalfWave = false, bool kQuarterWave = false>
__device__ __forceinline__ void
consumer_main(const MegaArgs &args, uint8_t *arena, const RingI &ring, uint8_t *scratch, int cta,
              uint32_t epoch, const uint32_t *epoch_w, int P, uint32_t idx_norm_barA,
              uint32_t idx_norm_barB, int tid, int lane, int warp, bool defer_wait) {
  static_assert(!(kHalfWave && kQuarterWave), "SCORE tile specializations are exclusive");

  constexpr bool kTagKeys = !kExtended && !kSingleWave;
  ConsumerI cons{ring, 0u};

  const int score_pos = int(args.positions[0]);


  const bool lookahead = args.idx_lookahead != 0;
  const bool has_idx = !(args.ia_flags & kIaNoIdx);
  {
    if (has_idx && cta < kProjCtas) {
      if (lookahead) {
        proj::norm_quant_image_full<kSingleWave, false>(kRmsNormEps, 0, nullptr, nullptr, scratch + kIdxActOff,
                                                        scratch + kIdxActScaleOff, scratch, idx_norm_barA,
                                                        idx_norm_barB, tid, lane, warp);
      } else {
        proj::norm_quant_image_full<kSingleWave, true>(
            kRmsNormEps, 0, cta == 0 ? arena : nullptr, cta == 0 ? args.attn_residual_out : nullptr,
            scratch + kIdxActOff, scratch + kIdxActScaleOff, scratch, idx_norm_barA, idx_norm_barB, tid, lane, warp);
        if (cta == 0)
          moe_in_residual_arrive(args, tid);
      }
    } else if (!defer_wait && lookahead && !(args.ia_flags & kIaNoRest) && cta == kPubNormCta) {
      // x_rec: the previous MoE skipped its TAIL; x = own slice + all-gather records (LSU staging, no mbarriers).
      const bool xr_on = args.x_rec != nullptr;
      if (xr_on) {
        proj::A0Lsu s;
        proj::XRec xr;
        proj::x_rec_load(xr, s, args.rest_x, args.rest_residual, args.rest_gamma, args.x_rec, args.rank, tid);
        proj::x_rec_store(xr, s, args.x_rec, args.rank, scratch, tid);
        consumer_sync();
      }
      proj::norm_quant_image_full<false, true>(kRmsNormEps, 0, args.rest_arena, args.rest_res_out, nullptr, nullptr,
                                               scratch, xr_on ? 0u : idx_norm_barA, xr_on ? 0u : idx_norm_barB, tid,
                                               lane, warp);
      moe_in_residual_arrive(args, tid);
    }
  }
  if (!has_idx)
    return;
  epoch = epoch_get(epoch_w);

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
  // this call waits for it, so it releases the programmatic dependent first (after its own wait on
  // a deferred launch; the dependent reads neither the ring nor the index cache).
  if (cta == kKQkfinOwnerCta) {
    if (tid == 0) {
      if (defer_wait)
        cudaGridDependencySynchronize();
      cudaTriggerProgrammaticLaunchCompletion();
    }
    deferred_qkfin_k(args, arena, scratch, epoch, P, tid, lane, warp);
  }

  if (cta >= kTopkQCta0 && cta < kTopkCta0 + kQ) {
    const int t = cta >= kTopkCta0 ? cta - kTopkCta0 : (cta - kTopkQCta0) / (kTopkSplit - 1);
    const int qq = cta >= kTopkCta0 ? 0 : 1 + (cta - kTopkQCta0) % (kTopkSplit - 1);
    {
      const int score_tiles = kQuarterWave ? ntiles_quarter_of(P) : (kHalfWave ? ntiles_half_of(P) : ntiles_of(P));
      if (nblocks_of(P) > kTopK && first_score_tile<!kSingleWave>(cta, score_tiles) >= score_tiles) {

        if (tid == 0)
          hist_spin_acquire(arena, kProdHistReadyArrivals * epoch);
        consumer_sync();
      }
    }
    // At large histories the TOPK tail ends the grid: release the MoE (kIaExchRest: the next kernel) before it, after
    // this CTA's own wait, so the MoE's router CTAs stage their prologue on the SMs the SCORE CTAs freed.
    if (tid == 0 && (args.ia_flags & kIaExchRest)) {
      if (defer_wait)
        cudaGridDependencySynchronize();
      cudaTriggerProgrammaticLaunchCompletion();
    }
    topk_publish<kExtended, kSingleWave, kTagKeys>(args, arena, epoch, t, P, scratch, cta, qq, tid,
                                                   lane, warp);
  }

  // Deferred kernel: the publish NORM runs after this CTA's index work (no reader in this grid; staging region idle).
  if (defer_wait && lookahead && !(args.ia_flags & kIaNoRest) && cta == kPubNormCta) {
    consumer_sync();
    const bool xr_on = args.x_rec != nullptr;
    if (xr_on) {
      // x = own slice + all-gather records of the previous MoE (no TAIL), staged by every consumer thread.
      cudaGridDependencySynchronize();
      proj::A0Lsu s;
      proj::XRec xr;
      proj::x_rec_load(xr, s, args.rest_x, args.rest_residual, args.rest_gamma, args.x_rec, args.rank, tid);
      proj::x_rec_store(xr, s, args.x_rec, args.rank, scratch, tid);
      consumer_sync();
    } else if (tid == 0) {
      cudaGridDependencySynchronize();
      fence_proxy_async_global();
      fence_proxy_async();
      proj::norm_stage_issue_full(args.rest_x, args.rest_residual, args.rest_gamma, 0, scratch,
                                  idx_norm_barA, idx_norm_barB);
    }
    proj::norm_quant_image_full<false, true>(kRmsNormEps, 0, args.rest_arena, args.rest_res_out, nullptr, nullptr,
                                             scratch, xr_on ? 0u : idx_norm_barA, xr_on ? 0u : idx_norm_barB, tid,
                                             lane, warp);
    moe_in_residual_arrive(args, tid);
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
  extern __shared__ __align__(128) uint8_t dyn[];
  __shared__ __align__(8) uint64_t bars[2 * idx::kIdxRingSlots];
  __shared__ __align__(8) uint64_t idx_norm_bars[2];
  __shared__ uint32_t s_epoch;
  const int cta = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  uint8_t *arena = args.peers[args.rank];

  const bool lookahead = args.idx_lookahead != 0;
  const bool has_idx = !(args.ia_flags & kIaNoIdx);
  // A lookahead index reads only final data (x_idx, plan constants, its own caches / arena): run it pre-wait; the
  // publish NORM, the exchange and every CTA's end trigger wait.
  const bool defer_wait = has_idx && lookahead && (args.launch_flags & kLaunchPdlWait);
  if ((args.launch_flags & kLaunchPdlWait) && !defer_wait)
    cudaGridDependencySynchronize();
  // kLaunchPdlTrigger: the dependent runs the NEXT layer's lookahead index pre-wait: release it here.
  if ((args.launch_flags & kLaunchPdlTrigger) && tid == 0)
    cudaTriggerProgrammaticLaunchCompletion();
  const bool is_norm = has_idx && (cta < idx::kProjCtas);
  const bool is_pub_norm = lookahead && !(args.ia_flags & kIaNoRest) && cta == idx::kPubNormCta;
  if ((is_norm || is_pub_norm) && tid == 0) {
    mbar_init(smem_u32(&idx_norm_bars[0]), 1);
    mbar_init(smem_u32(&idx_norm_bars[1]), 1);
    mbar_fence_init();

    if (lookahead && !is_pub_norm) {
      if (args.ia_flags & kIaIdxAfterY) {
        // x_idx = Y of the predecessor MoE (ffn), which may still run: stage it only after that MoE's NORM stamp
        // (st.release.gpu after the Y store); the stamp of this call = this CTA's epoch word + 1 (advanced below).
        const uint32_t *ew = reinterpret_cast<const uint32_t *>(arena + arena::kEpochAttn) + cta;
        const uint32_t *stamp = reinterpret_cast<const uint32_t *>(args.x_rec + moe_ag::kNormStamp);
        const uint32_t want = ld_relaxed_gpu(ew) + 1u;
        while (ld_acquire_gpu(stamp) != want)
          __nanosleep(32);
        idx::fence_proxy_async_global();
      }
      proj::norm_stage_issue_x_only(args.x_idx, args.input_gamma, 0, dyn,
                                    smem_u32(&idx_norm_bars[0]), smem_u32(&idx_norm_bars[1]));
    } else if (is_pub_norm) {
      if (!defer_wait && args.x_rec == nullptr)
        proj::norm_stage_issue_full(args.rest_x, args.rest_residual, args.rest_gamma, 0, dyn,
                                    smem_u32(&idx_norm_bars[0]), smem_u32(&idx_norm_bars[1]));
    } else
      proj::norm_stage_issue_full(args.x, args.residual, args.input_gamma, 0, dyn,
                                  smem_u32(&idx_norm_bars[0]), smem_u32(&idx_norm_bars[1]));
  }
  if (tid == 0) {
    {
      s_epoch = 0u;
    }
  }
  idx::ring_init_barriers_idx(bars);
  // Warm the lines this CTA's rest-layer receive polls (chunk = cta, both parities; helper plane). Value-free.
  if ((args.ia_flags & kIaExchRest) && cta < kOprojCtas && tid == kConsumerThreads + 64) {
#pragma unroll
    for (uint32_t par = 0; par < 2u; ++par)
      prefetch_l2_bulk(args.rest_arena + arena::exch_off(par, 0, cta, 0, 0), uint32_t(kWorld * kExchMainRecs * 16));
    if (cta >= 19 && cta < 22)
      prefetch_l2_bulk(args.rest_arena + arena::kExchTail + size_t(cta - 19) * 65536u, cta < 21 ? 65536u : 40960u);
  }

  __syncthreads();
  uint32_t epoch = 0u;

  const idx::RingI ring = idx::make_ring_idx(dyn + kOpScratchBytes, bars);
  if (warp >= kConsumerWarps) {
    if constexpr (!kSingleWave)
      asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(kIdxMultiProducerRegs));
    else
      setmaxnreg_producer();
    // The CTA epoch word advances on producer thread 96; readers take it through epoch_get (waits for the publish).
    if (has_idx && tid == kConsumerThreads + 96) {
      uint32_t *ctr = reinterpret_cast<uint32_t *>(arena + arena::kEpochAttn) + cta;
      const uint32_t e = ld_relaxed_gpu(ctr) + 1u;
      *ctr = e;
      epoch_publish(&s_epoch, e);
      if (cta == 0)
        coll::exch_receipt_publish(args.peers, e);
    }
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
      smem_u32(&idx_norm_bars[1]), tid, lane, warp, defer_wait);
  // The next MoE's router image, then its shared-expert GU / DOWN slots (pf_sh[0] / pf_sh[1]), L2-warmed (value-free)
  // by the 96 CTAs that do not receive and leave the grid at the end trigger (56..151, consumer warp 7: 64 KiB chunk j
  // by part j mod 3072, part = lane x 96 + cta - 56), so the receive CTAs' TMA / L2 request path carries none of these
  // bulk prefetches; CTA 56 lane 0 adds the small cold lines (pf_vec: norm weight, bias, MoE arena control region).
  constexpr int kRecvCtas = kOprojCtas / 2, kWarmCtas = kGrid - kRecvCtas; // 56 receive CTAs, then 96 warm CTAs
  static_assert(2 * kRecvCtas == kOprojCtas && kConsumerThreads == 2 * 4 * 32, "two 4-warp receive groups per CTA");
  if (args.pf_next != nullptr && cta >= kRecvCtas && tid >= kConsumerThreads - 32) {
    const int g = (tid - (kConsumerThreads - 32)) * kWarmCtas + (cta - kRecvCtas);
    const int g2 = g - int((args.pf_next_bytes + 65535u) >> 16);
    prefetch_l2_pages(args.pf_next, args.pf_next_bytes, g, 32 * kWarmCtas);
#pragma unroll
    for (int k = 0; k < 2; ++k)
      if (args.pf_sh[k] != nullptr && g2 >= 0)
        prefetch_l2_pages(args.pf_sh[k], args.pf_sh_bytes[k], g2, 32 * kWarmCtas);
  }
  if (cta == kRecvCtas && tid == kConsumerThreads - 32) {
#pragma unroll
    for (int k = 0; k < 3; ++k)
      if (args.pf_vec[k] != nullptr)
        prefetch_l2_bulk(args.pf_vec[k], args.pf_vec_bytes[k]);
  }
  // ... and the index PROJ pages of the next indexer kernel (after the MoE), while HBM idles in the exchange wait.
  if (args.pf_next2 != nullptr && tid >= kConsumerThreads - 32)
    prefetch_l2_pages(args.pf_next2, args.pf_next2_bytes, (tid - (kConsumerThreads - 32)) * kGrid + cta, 32 * kGrid);
  // The rest layer's attn_out exchange after the index work, on CTAs 0..55 with two 4-warp groups each (chunks c,
  // c + 56). Every CTA triggers before it, so the MoE's router CTAs stage their prologue while the receive finishes.
  const bool recv = (args.ia_flags & kIaExchRest) && cta < kRecvCtas;
  if (defer_wait && (recv || tid == 0))
    cudaGridDependencySynchronize();
  if (tid == 0)
    cudaTriggerProgrammaticLaunchCompletion();
  if (recv) {
    consumer_sync();
    // Own index layer: the word this kernel advanced (published in s_epoch); else the previous kernel's (complete).
    const uint32_t ex = has_idx && args.rest_arena == arena
                            ? epoch_get(&s_epoch)
                            : ld_relaxed_gpu(reinterpret_cast<const uint32_t *>(args.rest_arena + arena::kEpochAttn) + cta);
    const int g = tid >> 7;
    // The sums also leave as this call's epoch-tagged attn_out records in the rest layer's arena (arena::kMoeInRec).
    coll::exch_recv_chunk_w4(args.rest_arena, ex, cta + g * kRecvCtas, args.attn_out, dyn + g * 4096, tid & 127, 3 + g);
  }
}

} // namespace m3ia

namespace {
using IndexerKernel = void (*)(m3ia::MegaArgs);

const IndexerKernel kIndexerImages[] = {
    m3ia::indexer_persistent<false>,
    m3ia::indexer_persistent<true>,
    m3ia::indexer_persistent<false, true>,
    m3ia::indexer_persistent<true, true>,
    m3ia::indexer_persistent<false, true, true>,
    m3ia::indexer_persistent<true, true, true>,
    m3ia::indexer_persistent<false, true, false, true>,
    m3ia::indexer_persistent<true, true, false, true>,
};
} // namespace

extern "C" {
int m3_indexer_init(int device) {
  if (cudaSetDevice(device) != cudaSuccess)
    return -3;
  int sms = 0;
  if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess)
    return -2;
  for (IndexerKernel k : kIndexerImages) {
    int blocks = 0;
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, int(m3ia::kDynamicSmemBytes)) !=
            cudaSuccess ||
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, k, m3ia::kBlock, m3ia::kDynamicSmemBytes) != cudaSuccess)
      return -2;
    if (blocks * sms < m3ia::kGrid)
      return -1;
  }
  return 0;
}

int m3_launch_indexer(const m3ia::MegaArgs *args, cudaStream_t stream) {
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  const bool extended = args->idx_score_stride > m3ia::kIdxInlineScoreBlocks;
  const bool single_wave =
      m3ia::idx::ntiles_of(args->past) <= m3ia::kGrid && m3ia::idx::nblocks_of(args->past) < m3ia::idx::kTopkSplitMinC;

  const bool half_wave = m3ia::idx::ntiles_half_of(args->past) <= m3ia::kGrid;
  const bool quarter_wave = m3ia::idx::ntiles_quarter_of(args->past) <= m3ia::kGrid;
  const int image = quarter_wave ? 6 : half_wave ? 4 : single_wave ? 2 : 0;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(m3ia::kGrid, 1, 1);
  cfg.blockDim = dim3(m3ia::kBlock, 1, 1);
  cfg.dynamicSmemBytes = m3ia::kDynamicSmemBytes;
  cfg.stream = stream;
  cfg.attrs = &attr;
  cfg.numAttrs = (args->launch_flags & m3ia::kLaunchPdlWait) ? 1 : 0;
  return int(cudaLaunchKernelEx(&cfg, kIndexerImages[image + (extended ? 1 : 0)], *args));
}
size_t m3_indexer_pages_bytes() { return size_t(m3ia::idx::kProjCtas) * m3ia::kProjPages * m3ia::kIdxProjPageBytes; }
size_t m3_indexer_args_bytes() { return sizeof(m3ia::MegaArgs); }
}
