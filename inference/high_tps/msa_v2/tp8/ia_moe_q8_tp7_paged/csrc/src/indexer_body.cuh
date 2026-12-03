#include "indexer_fused.cuh"
#include "indexer_ia_idx_ops.cuh"
#include "indexer_moe_m3_abi.h"
#include "moe_packet_input.cuh"

namespace m3idx {

static_assert(kH == m3moe::kH && kQ == m3moe::kQ,
              "indexer input rows match the unchanged TP8 MoE packet rows");

// Bridge flag (above the ABI's kIa* bits): trigger the dependent grid once the CTA's SCORE is done.
constexpr int kIaEarlyTrigger = 1 << 10;

constexpr int kIdxMultiConsumerRegs = 200;
constexpr int kIdxMultiProducerRegs = 104;
static_assert(kIdxMultiConsumerRegs % 8 == 0 && kIdxMultiProducerRegs % 8 == 0 &&
                  kConsumerWarps * kIdxMultiConsumerRegs + kProducerWarps * kIdxMultiProducerRegs ==
                      kConsumerWarps * kConsumerRegs + kProducerWarps * kProducerRegs,
              "multi-wave Indexer register split is legal and CTA-pool neutral");
namespace idx {

template <bool kSingleWave, bool kHalfWave = false, bool kQuarterWave = false,
          bool kCompactFine = false>
__device__ __forceinline__ void
producer_main(const MegaArgs &args, uint8_t *arena, const RingI &ring, uint8_t *scratch, int cta,
              uint32_t epoch, const uint32_t *epoch_w, int P, bool rt_quarter = false,
              bool wait_pred = true, bool split = false) {
  static_assert(!(kHalfWave && kQuarterWave), "SCORE tile specializations are exclusive");
  ProducerI prod = make_producer_idx(ring);
  // the request id (a request-table word, written before the call like past), read at entry: each
  // SCORE tile's pool row is then one block-table load
  const int rid = request_id(args);
  // Extended multi-wave rows: the SCORE tiles stream through the ring only (no early L2 request
  // of the CTA's tiles): the ring's TMA loads keep ahead of the tcgen05 SCORE, and the index
  // cache does not compete with the NORM / PROJ / QKFIN chain that gates the SCORE.
  constexpr bool kMultiTiles = !kCompactFine && !kSingleWave && !kHalfWave && !kQuarterWave;
  if (cta < kProjCtas)
    produce_idx_proj_pages(args, arena, scratch, prod, epoch, epoch_w, cta, wait_pred);

  if (wait_pred)
    idx1_pdl_wait();
  if (cta < 128) {
    if constexpr (!kCompactFine && !kSingleWave) {
      // Extended multi-wave rows: the key-major SCORE's group-maximum rows are cleared here.
      uint4 *sum4 = reinterpret_cast<uint4 *>(arena + args.idx_scores_off +
                                              size_t(kQ) * size_t(args.idx_score_stride) * 4u);
      score_clear_hist_producer<kCompactFine>(arena, cta, prod.ptid, !idx_long_rows(P), sum4,
                                              int(2 * idx_sum_stride(args.idx_score_stride)));
    } else {
      score_clear_hist_producer<kCompactFine>(arena, cta, prod.ptid, !idx_long_rows(P));
    }
  }
  if (prod.ptid >= 32)
    return;
  if constexpr (!kSingleWave) {
    if (rt_quarter) {
      produce_score_tiles<true, false, true>(args, arena, prod, cta, epoch, epoch_w, P, rid);
      return;
    }
  }
  produce_score_tiles<kSingleWave, kHalfWave, kQuarterWave, kMultiTiles>(
      args, arena, prod, cta, epoch, epoch_w, P, rid, split);
}

template <bool kExtended, bool kSingleWave, bool kHalfWave = false, bool kQuarterWave = false,
          bool kPrivateSingleWave = false>
__device__ __forceinline__ void
consumer_score(const MegaArgs &args, uint8_t *arena, const RingI &ring, ConsumerI &cons,
               uint8_t *scratch, int cta, uint32_t epoch, int P, bool early_score_done, int tid,
               int lane, int warp, bool split = false) {
  static_assert(!(kHalfWave && kQuarterWave), "SCORE tile specializations are exclusive");
  static_assert(!kPrivateSingleWave || kSingleWave,
                "private single-wave rows are a production single-wave option");

  constexpr bool kPairedCoarse = (!kSingleWave || kPrivateSingleWave);
  const int ntiles =
      kQuarterWave ? ntiles_quarter_of(P) : (kHalfWave ? ntiles_half_of(P) : ntiles_of(P));
  const int nblocks = nblocks_of(P);
  int tile = first_tile_of(cta);
  // Extended multi-wave rows: the tiles of score_tiles_ext (first + kt * step, kt < count).
  constexpr bool kExtMulti = kExtended && !kSingleWave && !kHalfWave && !kQuarterWave;
  ScoreTiles st{tile, kGrid, tile < ntiles ? (ntiles - tile + kGrid - 1) / kGrid : 0};
  if constexpr (kExtMulti)
    st = score_tiles_ext(cta, ntiles, split);
  const bool has_tiles = kExtMulti ? st.count > 0 : tile < ntiles;
  if (has_tiles) {
    const uint32_t scratch_s = smem_u32(scratch);
    const uint32_t a_s = (scratch_s + kAStage0 + 1023u) & ~1023u;
    if (warp == 0)
      tmem_alloc_512(scratch_s + kTmemAddrOff);
    ScoreCta sc;
    score_cta_prep<kExtended, kSingleWave, true, kPrivateSingleWave>(sc, args, arena, scratch, a_s,
                                                                     lane, warp, P);
    if (tid == 0) {
      mbar_init(sc.bar_s, 1);
      mbar_init(sc.bar_s + 8u, 1);
      mbar_init(scratch_s + kAStageBarOff, 1);
      mbar_fence_init();
    }
    consumer_sync();
    tcgen05_fence_after_sync();

    if constexpr (kPairedCoarse) {
      score_clear_coarse_local_paired(sc, lane, warp);
    } else {
      score_clear_coarse_local(sc, lane);
    }
    if (tid == 0) {
      Counter::at(arena, kCntHistReady).spin(128u * epoch);
      rep_counter(arena, kCntQkReady, cta).spin(16u * epoch);
      fence_proxy_async_global();
      mbar_arrive_expect_tx(scratch_s + kAStageBarOff, kQImgBytes);
      bulk_g2s(a_s, arena + arena::kQ8, kQImgBytes, scratch_s + kAStageBarOff);
    }

    const uint32_t tmem = lds_u32(scratch_s + kTmemAddrOff);
    constexpr int kTK = kQuarterWave ? kQuarterTileKeys : (kHalfWave ? kHalfTileKeys : kTileKeys);
    // Extended multi-wave rows run the key-major SCORE (score_issue_round_swap): its readout lanes
    // serve token score_swap_token(lane, warp); sc keeps the token-major binding for the paired
    // coarse clear and flush.
    constexpr bool kSwap = kExtended && !kSingleWave && !kHalfWave && !kQuarterWave;
    ScoreCta sw = sc;
    if constexpr (kSwap)
      score_cta_rebind_ext(sw, args, arena, scratch, score_swap_token(lane, warp), P);
    int r = 0, pt = 0, ppt = 0;
    // Full tiles: round r - 2's TMEM loads are issued before round r's operands are staged and
    // retired after (its MMA completed behind score_readout_wait; MMA r overwrites its D columns
    // only after the CTA barrier below).
    constexpr bool kOverlap = !kHalfWave && !kQuarterWave;
    // Extended multi-wave rows: two independent key-major pipelines of four warps (warps 0..3 and
    // 4..7, one per TMEM lane quarter each) take the CTA's tiles alternately. Group g owns B buffer
    // g, tile-scale columns g, D columns g and MMA barrier g: it stages its tile, reads out its
    // previous tile (all 128 token x head columns, two halves of four tokens) behind that tile's
    // MMA commit, then issues its MMA behind the group's named barrier. The groups only share the
    // ring (each slot freed by its own group) and the group-maximum words (red.max), so one group's
    // barrier, staging and readout latencies overlap the other group's work.
    constexpr bool kGroups = kSwap;
    if constexpr (kGroups) {
      constexpr int kGroupThreads = kConsumerThreads / 2;
      constexpr uint32_t kIdesc = idesc_nvf4(kTileKeys);
      const int g = warp >> 2, gtid = tid & (kGroupThreads - 1);
      const uint32_t b_s = g ? sc.b1_s : sc.b0_s;
      const uint64_t tdesc = g ? sc.bdesc1 : sc.bdesc0;
      const uint32_t dcol = tmem + uint32_t(g) * kTmemDStride;
      const uint32_t sf_q = tmem + kTmemSfaCol;
      const uint32_t sf_tile = tmem + kTmemSfbCol + uint32_t(g) * kTmemSfbStride;
      const uint32_t taddr = dcol + ((uint32_t(warp & 3) * 32u) << 16);
      const uint32_t mbar = sc.bar_s + uint32_t(g) * 8u;
      // Readout halves: D columns 0..63 are tokens 0..3, 64..127 tokens 4..7 (lane l: token
      // 4 h + (l & 3) after the centroid reduce-scatter).
      ScoreCta sw0 = sc, sw1 = sc;
      score_cta_rebind_ext(sw0, args, arena, scratch, lane & 3, P);
      score_cta_rebind_ext(sw1, args, arena, scratch, 4 + (lane & 3), P);
      const uint32_t item0 = cons.item;
      const int tiles_cta = st.count;
      // Light CTAs leave SCORE a pipeline step early: the MoE grid may launch now (its CTAs take
      // the SMs as IA CTAs exit; its TOPK roles wait for this grid's completion).
      if (tid == 0 && split && score_light_tiles(ntiles) != 0)
        idx1_pdl_launch_dependents();
      // Each group stages its first tile while the index-Q image is still on its way (the CTA
      // barrier below retires both groups' first operands and the image's scales).
      if (g < tiles_cta) {
        const uint32_t it = item0 + uint32_t(g);
        const uint32_t slot = it & (kIdxRingSlots - 1);
        mbar_wait(ring.full_s + slot * 8u, (it >> 3) & 1u);
        const uint32_t slot_s = ring.ring_s + slot * kIdxRingSlotBytes;
        score_stage_tile_group<kTileKeys>(slot_s, b_s, gtid);
        score_stage_scales_group(slot_s + kTileScaleOff, sf_tile, lane, warp);
      }
      mbar_wait(scratch_s + kAStageBarOff, 0u);
      score_stage_scales<4>(a_s + kQImgScaleOff, tmem + kTmemSfaCol, lane, warp);
      consumer_sync();
      int j = 0, gpt = 0;
#pragma unroll 1
      for (int kt = g; kt < tiles_cta; kt += 2, ++j) {
        const uint32_t it = item0 + uint32_t(kt);
        const uint32_t slot = it & (kIdxRingSlots - 1);
        // Head maxima of tile gpt (both readout halves), taken by the TMEM loads themselves.
        float hm0[4], hm1[4];
        if (j > 0) {
          // MMA j - 1 of the group completed: its B / scale buffers are free, D holds tile gpt.
          mbar_wait(mbar, uint32_t(j - 1) & 1u);
          tcgen05_fence_after_sync();
          float rd[4][16];
          score_readout_issue4_max(taddr, rd, hm0);
          mbar_wait(ring.full_s + slot * 8u, (it >> 3) & 1u);
          const uint32_t slot_s = ring.ring_s + slot * kIdxRingSlotBytes;
          score_stage_tile_group<kTileKeys>(slot_s, b_s, gtid);
          score_stage_scales_group(slot_s + kTileScaleOff, sf_tile, lane, warp);
          score_readout_wait4_max(rd);
          score_readout_issue4_max(taddr + 64u, rd, hm1);
          score_readout_wait4_max(rd);
          tcgen05_fence_before_sync();
        }
        // The group barrier retires the group's reads of the slot and of D g and its operand
        // stores: one counted arrival frees the slot, then MMA j overwrites D g. Tile gpt's
        // centroid reductions, key stores and group maxima (registers only) run after the issue,
        // under MMA j.
        named_sync(4 + g, kGroupThreads);
        if (gtid == 0) {
          mbar_arrive_count(ring.empty_s + slot * 8u, uint32_t(kConsumerThreads));
          fence_proxy_async();
          tcgen05_fence_after_sync();
#pragma unroll
          for (int ks = 0; ks < 2; ++ks)
            umma_nvf4(dcol, tdesc + kDescKStep * ks, sc.adesc + kDescKStep * ks, kIdesc,
                      sf_tile + kTmemSfStepCols * ks, sf_q + kTmemSfStepCols * ks, ks != 0);
          umma_commit(mbar);
        }
        __syncwarp();
        if (j > 0)
          score_readout_emit_swap2(sw0, sw1, hm0, hm1, gpt, nblocks, lane, warp);
        gpt = st.first + kt * st.step;
      }
      if (j > 0) {
        mbar_wait(mbar, uint32_t(j - 1) & 1u);
        tcgen05_fence_after_sync();
        float rd[4][16];
        float hm0[4], hm1[4];
        score_readout_issue4_max(taddr, rd, hm0);
        score_readout_wait4_max(rd);
        score_readout_issue4_max(taddr + 64u, rd, hm1);
        score_readout_wait4_max(rd);
        tcgen05_fence_before_sync();
        score_readout_emit_swap2(sw0, sw1, hm0, hm1, gpt, nblocks, lane, warp);
      }
      cons.item = item0 + uint32_t(tiles_cta);
    }
#pragma unroll 1
    for (; !kGroups && tile < ntiles; tile += kGrid, ++r) {
      float rd[4][16];
      if (r > 1) {
        score_readout_wait(sc, r - 2);
        if constexpr (kOverlap)
          score_readout_issue4(score_readout_taddr_full(tmem, r - 2, warp), rd);
        else
          score_readout_data<kHalfWave, kQuarterWave>(sc, tmem, r - 2, ppt, nblocks, lane, warp);
      }
      mbar_wait(ring.full_s + (cons.item & (kIdxRingSlots - 1)) * 8u, (cons.item >> 3) & 1u);
      const uint32_t slot_s = ring.ring_s + (cons.item & (kIdxRingSlots - 1)) * kIdxRingSlotBytes;
      score_stage_tile<kTK>(slot_s, (r & 1) ? sc.b1_s : sc.b0_s, tid);
      // Full tiles retire the scale store after the readout below (tmem_st_wait).
      score_stage_scales<kTK / 32, !kOverlap>(slot_s + kTileScaleOff,
                                              tmem + kTmemSfbCol + uint32_t(r & 1) * kTmemSfbStride,
                                              lane, warp);
      if (r == 0) {
        mbar_wait(scratch_s + kAStageBarOff, 0u);
        score_stage_scales<4>(a_s + kQImgScaleOff, tmem + kTmemSfaCol, lane, warp);
      }
      if constexpr (kOverlap) {
        if (r > 1) {
          tmem_ld_wait();
          if constexpr (kSwap)
            score_readout_finish4_swap(sw, rd, ppt, nblocks, lane, warp);
          else
            score_readout_finish4(sc, rd, ppt * kTileKeys + (warp >> 2) * 64, nblocks, lane);
        }
        tmem_st_wait();
        tcgen05_fence_before_sync();
      }
      consumer_sync();
      // The CTA barrier retires every consumer's reads of the slot: one counted arrival (all
      // kConsumerThreads) frees it instead of one arrival per thread.
      if (tid == 0)
        mbar_arrive_count(ring.empty_s + (cons.item & (kIdxRingSlots - 1)) * 8u,
                          uint32_t(kConsumerThreads));
      cons.skip_release();
      if (tid == 0) {
        fence_proxy_async();
        if constexpr (kSwap)
          score_issue_round_swap(sc, tmem, r);
        else
          score_issue_round<kHalfWave, kQuarterWave>(sc, tmem, r);
      }
      __syncwarp();
      ppt = pt;
      pt = tile;
      if constexpr (kSingleWave) {
        ++r;
        break;
      }
    }
    if constexpr (kGroups) {
    } else if constexpr (kSwap) {
      if (r > 1)
        score_readout_round_swap(sw, tmem, r - 2, ppt, nblocks, lane, warp);
      score_readout_round_swap(sw, tmem, r - 1, pt, nblocks, lane, warp);
    } else {
      if (r > 1)
        score_readout_round<kHalfWave, kQuarterWave>(sc, tmem, r - 2, ppt, nblocks, lane, warp);
      score_readout_round<kHalfWave, kQuarterWave>(sc, tmem, r - 1, pt, nblocks, lane, warp);
    }

    if constexpr (kPairedCoarse) {

      if (sc.chist_s != 0u)
        consumer_sync();
      score_flush_coarse_local_paired(sc, lane, warp);
    } else {
      score_flush_coarse_local(sc, lane);
    }
    consumer_sync();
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
}

template <bool kExtended, bool kSingleWave, bool kHalfWave = false, bool kQuarterWave = false>
__device__ __forceinline__ void
consumer_main(const MegaArgs &args, const MegaArgs &argr, uint8_t *arena, uint8_t *arena_r,
              const RingI &ring, uint8_t *scratch, int cta, uint32_t epoch, const uint32_t *epoch_w,
              const uint32_t *epoch_rw, int P, uint32_t input_epoch, uint32_t idx_norm_barA,
              uint32_t idx_norm_barB, uint32_t idx_norm_barC, uint32_t idx_norm_barD, int tid,
              int lane, int warp, bool rt_quarter, int ia_flags) {
  static_assert(!(kHalfWave && kQuarterWave), "SCORE tile specializations are exclusive");
  ConsumerI cons{ring, 0u};
  const bool has_x = (ia_flags & kIaHasIdx) != 0, has_r = (ia_flags & kIaHasRest) != 0;
  const bool same = (ia_flags & kIaSame) != 0;
  const bool pre_x = (ia_flags & kIaPreWait) != 0;
  const bool rest_norm_cta =
      has_r && !same && (ia_flags & kIaRestNorm) && cta < kQ * proj::kNormSlices;

  if (cta < kQ * proj::kNormSlices) {
    const int tok = cta & (kQ - 1), slice = cta >> 3;
    if (has_x && args.idx_lookahead == 0 && args.moe_ag != nullptr) {
      // The BF16 hidden_states row of the token, decoded from the MoE records
      // into this NORM CTA's shared row without writing a global copy.
      m3ia::moe_input::norm_row(args.moe_ag, input_epoch, tok, scratch + proj::kNormXOff, tid,
                                kConsumerThreads);
      fence_proxy_async();
      consumer_sync();
    }
    if (!same) {
      if (has_x) {
        if (args.idx_lookahead != 0)
          proj::norm_quant_image_attn_staged<false, proj::kNormGIdxOff>(
              kRmsNormEps, tok, slice, arena, nullptr, scratch, proj::kNormXIdxOff, idx_norm_barC,
              idx_norm_barD, tid, lane, warp);
        else
          proj::norm_quant_image_attn_staged<true>(kRmsNormEps, tok, slice, arena,
                                                   args.attn_residual_out, scratch, proj::kNormXOff,
                                                   idx_norm_barA, idx_norm_barB, tid, lane, warp);
        Counter::at(arena, kCntXqReady).arrive(tid, true);
      }
      if (!pre_x && has_r && (ia_flags & kIaRestNorm))
        proj::norm_quant_image_attn_staged<true>(kRmsNormEps, tok, slice, nullptr,
                                                 argr.attn_residual_out, scratch, proj::kNormXOff,
                                                 idx_norm_barA, idx_norm_barB, tid, lane, warp);
    } else if (args.idx_lookahead != 0) {

      proj::norm_quant_lookahead_a0_phase1(kRmsNormEps, tok, slice, arena, scratch, idx_norm_barA,
                                           idx_norm_barB, tid, lane, warp);
      Counter::at(arena, kCntXqReady).arrive(tid, true);
      proj::norm_quant_lookahead_a0_phase2(tok, slice, args.attn_residual_out, scratch, tid);
    } else {
      proj::norm_quant_image_attn_staged<true>(kRmsNormEps, tok, slice, arena,
                                               args.attn_residual_out, scratch, proj::kNormXOff,
                                               idx_norm_barA, idx_norm_barB, tid, lane, warp);
    }
    if (same && (args.idx_lookahead == 0))
      Counter::at(arena, kCntXqReady).arrive(tid, true);
    // This CTA's slice of the X rows (attn_residual_out of the layer argr names) is stored: release
    // it to that layer's MoE heads (same kernels, a non-lookahead index-only kernel, a rest kernel
    // with its NORM row; the pipelined form below).
    if (same || (!pre_x && (has_r ? (ia_flags & kIaRestNorm) != 0 : args.idx_lookahead == 0)))
      Counter::at(arena_r, kCntRestX).arrive(tid, true);
    if (has_x)
      named_sync(10, kBlock);
  }
  if (has_x)
    epoch = epoch_get(epoch_w);
  if (has_x) {

    const int score_ntiles = (kQuarterWave || rt_quarter)
                                 ? ntiles_quarter_of(P)
                                 : (kHalfWave ? ntiles_half_of(P) : ntiles_of(P));
    const bool early_score_done = cta >= kQ * kOwnerGroups && first_tile_of(cta) >= score_ntiles;
    if (early_score_done)
      Counter::at(arena, kCntScoreDone).arrive(tid, true);

    bool defer_k = false;
    if (cta < kProjCtas) {
      defer_k = proj_qkfin_16rows(args, arena, cons, scratch, cta, epoch, P, tid, lane, warp);
    }
    if (tid == 0)
      mbar_inval(smem_u32(scratch + kXqStageBarOff));

    if (pre_x && rest_norm_cta) {
      const int tok = cta & (kQ - 1), slice = cta >> 3;
      idx1_pdl_wait();
      consumer_sync();
      if (tid == 32) {
        fence_proxy_async();
        proj::norm_stage_issue(argr.x, argr.residual, argr.input_gamma, tok, slice, scratch,
                               idx_norm_barA, idx_norm_barB);
      }
      proj::norm_quant_image_attn_staged<true>(kRmsNormEps, tok, slice, nullptr,
                                               argr.attn_residual_out, scratch, proj::kNormXOff,
                                               idx_norm_barA, idx_norm_barB, tid, lane, warp);
      fence_proxy_async();
      consumer_sync();
      Counter::at(arena_r, kCntRestX).arrive(tid, true);
    }

    if constexpr (!kSingleWave) {

      if (rt_quarter) {
        consumer_score<kExtended, true, false, true, false>(
            args, arena, ring, cons, scratch, cta, epoch, P, early_score_done, tid, lane, warp);
      } else {
        consumer_score<kExtended, kSingleWave, kHalfWave, kQuarterWave>(
            args, arena, ring, cons, scratch, cta, epoch, P, early_score_done, tid, lane, warp,
            (ia_flags & kIaTopkInMoe) != 0);
      }
    } else {
      consumer_score<kExtended, kSingleWave, kHalfWave, kQuarterWave>(
          args, arena, ring, cons, scratch, cta, epoch, P, early_score_done, tid, lane, warp);
    }

    // Early launch trigger (bridge launches that store the attention residual themselves): every
    // read of the step's hand-over rows precedes it, and the MoE grid reads this kernel's outputs
    // only through epoch-tagged records and the XqAttnReady counter before its own grid wait, so
    // its CTAs may take the SMs this grid's CTAs release while TOPK, publication and OWNER finish.
    if (tid == 0 && (ia_flags & kIaEarlyTrigger))
      asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    if (tid == 0)
      idx1_pdl_launch_dependents();
    if (!(ia_flags & kIaTopkInMoe) && cta >= kTopkQCta0 && cta < kTopkCta0 + kQ) {
      const int t = cta >= kTopkCta0 ? cta - kTopkCta0 : (cta - kTopkQCta0) / (kTopkSplit - 1);
      const int qq = cta >= kTopkCta0 ? 0 : 1 + (cta - kTopkQCta0) % (kTopkSplit - 1);
      const int C = (P + t + 1 + kBlockTokens - 1) / kBlockTokens;
      bool active = true;
      bool warp_acquire = false;
      bool split = C >= kTopkSplitMinC;
      if constexpr (kExtended)
        split = split && C <= kIdxLongMinBlocks;
      active = qq == 0 || split;

      if constexpr (!kExtended)
        warp_acquire = C > kTopK;
      if (active) {
        if (!warp_acquire)
          Counter::at(arena, kCntScoreDone).wait(tid, uint32_t(kGrid) * epoch);
        topk_publish<kExtended>(args, arena, epoch, t, P, scratch, cta, qq, tid, lane, warp);
      }
    }

    if (defer_k) {
      consumer_sync();
      deferred_k_head(args, arena, scratch, P, tid, lane, warp);
    }
  }
  if (pre_x)
    idx1_pdl_wait();

  if (tid == 0)
    idx1_pdl_launch_dependents();
}

} // namespace idx

template <bool kExtended, bool kSingleWave = false, bool kHalfWave = false,
          bool kQuarterWave = false>
__device__ __forceinline__ void indexer_body(const MegaArgs &args, const MegaArgs &argr,
                                             int ia_flags, uint8_t *dyn) {
  static_assert(!kHalfWave || kSingleWave, "half-wave is a production single-wave specialization");
  static_assert(!kQuarterWave || (kSingleWave && !kHalfWave),
                "quarter-wave is a production single-wave specialization");

  __shared__ __align__(8) uint64_t bars[2 * idx::kIdxRingSlots];
  __shared__ __align__(8) uint64_t idx_norm_bars[4];
  __shared__ uint32_t s_epoch;
  __shared__ uint32_t s_epoch_r;
  __shared__ uint32_t s_input_epoch;
  __shared__ __align__(16) uint8_t s_owner[coll::kIdxOwnerSlabBytes];
  const int cta = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int P = past_of(args);
  const bool has_x = (ia_flags & kIaHasIdx) != 0, has_r = (ia_flags & kIaHasRest) != 0;
  const bool same = (ia_flags & kIaSame) != 0;
  const bool rest_norm = !same && has_r && (ia_flags & kIaRestNorm) != 0;
  const bool pre_x = !same && has_x && args.idx_lookahead != 0;

  const bool rt_quarter = !kSingleWave && idx::ntiles_quarter_of(P) <= kGrid;
  uint8_t *arena = args.peers[args.rank];
  uint8_t *arena_r = argr.peers[argr.rank];
  const bool is_norm = cta < kQ * proj::kNormSlices && (same || has_x || rest_norm);

  if (is_norm && tid == 0) {
    mbar_init(smem_u32(&idx_norm_bars[0]), 1);
    mbar_init(smem_u32(&idx_norm_bars[1]), 1);
    mbar_init(smem_u32(&idx_norm_bars[2]), 1);
    mbar_init(smem_u32(&idx_norm_bars[3]), 1);
    mbar_fence_init();
  }
  if (tid == 0) {
    s_epoch = 0u;
    s_epoch_r = 0u;
    s_input_epoch = args.moe_ag != nullptr ? m3ia::moe_input::epoch(args.moe_ag, cta) : 0u;
  }
  idx::ring_init_barriers_idx(bars);
  if (tid == kConsumerThreads + 40) {
    mbar_init(smem_u32(dyn + idx::kXqStageBarOff), 1);
    mbar_fence_init();
  }
  __syncthreads();
  if (tid == 0 && has_x) {
    uint32_t *ctr = reinterpret_cast<uint32_t *>(arena + arena::kEpochAttn) + cta;
    const uint32_t e = atomicAdd(ctr, 1u) + 1u;
    epoch_publish(&s_epoch, e);
  }
  if (cta < 6 && tid == kConsumerThreads + 1) {
    if (cta == 0)
      coll::arena_warm(arena, 0);
    else if (has_r)
      coll::arena_warm(arena_r, cta == 1 ? 0 : cta);
  }
  const uint32_t *epoch_rw = same ? &s_epoch : &s_epoch_r;
  uint32_t epoch = 0u;
  const idx::RingI ring = idx::make_ring_idx(dyn + kOpScratchBytes, bars);
  if (warp >= kConsumerWarps) {
    if constexpr (!kSingleWave)
      asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(kIdxMultiProducerRegs));
    else
      setmaxnreg_producer();
    if (has_x)
      idx::producer_main<kSingleWave, kHalfWave, kQuarterWave, !kExtended>(
          args, arena, ring, dyn, cta, epoch, &s_epoch, P, rt_quarter, !pre_x,
          (ia_flags & kIaTopkInMoe) != 0);
    idx1_pdl_wait();
    if (has_r && cta < kQ * kOwnerGroups) {
      const uint32_t epoch_r =
          same || has_x
              ? epoch_get(&s_epoch)
              : ld_relaxed_gpu(reinterpret_cast<const uint32_t *>(arena_r + arena::kEpochAttn) +
                               cta);
      const int tok = cta / kOwnerGroups, group = cta - tok * kOwnerGroups;
      if constexpr (!kSingleWave) {
        if (rt_quarter) {

          coll::owner_group_index_producer<true>(argr.peers, argr.rank, epoch_r, tok, group,
                                                 argr.attn_out, s_owner,
                                                 threadIdx.x - kConsumerThreads);
        } else {

          if (has_x && args.past_dev != nullptr && idx::first_tile_of(cta) >= idx::ntiles_of(P) &&
              threadIdx.x == kConsumerThreads)
            Counter::at(arena, kCntScoreDone).spin(uint32_t(kGrid) * epoch_get(&s_epoch));
          coll::owner_group_index_producer<false>(argr.peers, argr.rank, epoch_r, tok, group,
                                                  argr.attn_out, s_owner,
                                                  threadIdx.x - kConsumerThreads);
        }
      } else {
        coll::owner_group_index_producer<kSingleWave>(argr.peers, argr.rank, epoch_r, tok, group,
                                                      argr.attn_out, s_owner,
                                                      threadIdx.x - kConsumerThreads);
      }
    }
    return;
  }
  if constexpr (!kSingleWave)
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(kIdxMultiConsumerRegs));
  else
    setmaxnreg_consumer();

  if (!pre_x)
    idx1_pdl_wait();
  if (is_norm && tid == 32) {
    // The lookahead carrier at distance 1/2 can be the preceding MoE's
    // residual row. The NORM stamp publishes that row before the MoE ends.
    // Older carriers are also safe after this gate; first-layer inputs have
    // no predecessor and are read from the full input tensors.
    if (args.moe_ag != nullptr)
      m3ia::moe_input::wait_residual(args.moe_ag, cta & (kQ - 1), s_input_epoch);
    if (same) {
      if (args.idx_lookahead != 0)
        proj::norm_stage_issue_lookahead(args.x, args.residual, args.x_idx, args.input_gamma,
                                         cta & (kQ - 1), cta >> 3, dyn, smem_u32(&idx_norm_bars[0]),
                                         smem_u32(&idx_norm_bars[1]));
      else
        proj::norm_stage_issue(args.x, args.residual, args.input_gamma, cta & (kQ - 1), cta >> 3,
                               dyn, smem_u32(&idx_norm_bars[0]), smem_u32(&idx_norm_bars[1]));
    } else if (pre_x) {
      // The standalone path launches after the predecessor MoE completes.
      proj::norm_stage_issue_idx(args.x_idx, args.input_gamma, cta & (kQ - 1), cta >> 3, dyn,
                                 smem_u32(&idx_norm_bars[2]), smem_u32(&idx_norm_bars[3]));
    } else {
      if (has_x) {
        if (args.moe_ag != nullptr) {
          proj::norm_gamma_issue(args.input_gamma, cta >> 3, dyn, smem_u32(&idx_norm_bars[1]));
          proj::norm_rows_issue(args.x, args.residual, cta & (kQ - 1), dyn,
                                smem_u32(&idx_norm_bars[0]), smem_u32(&idx_norm_bars[1]), false);
        } else {
          proj::norm_stage_issue(args.x, args.residual, args.input_gamma, cta & (kQ - 1), cta >> 3,
                                 dyn, smem_u32(&idx_norm_bars[0]), smem_u32(&idx_norm_bars[1]));
        }
      }
      if (rest_norm)
        proj::norm_stage_issue(argr.x, argr.residual, argr.input_gamma, cta & (kQ - 1), cta >> 3,
                               dyn, smem_u32(&idx_norm_bars[0]), smem_u32(&idx_norm_bars[1]));
    }
  }
  idx::consumer_main<kExtended, kSingleWave, kHalfWave, kQuarterWave>(
      args, argr, arena, arena_r, ring, dyn, cta, epoch, &s_epoch, epoch_rw, P, s_input_epoch,
      smem_u32(&idx_norm_bars[0]), smem_u32(&idx_norm_bars[1]), smem_u32(&idx_norm_bars[2]),
      smem_u32(&idx_norm_bars[3]), tid, lane, warp, rt_quarter,
      (ia_flags | (pre_x ? kIaPreWait : 0)));
}

} // namespace m3idx
