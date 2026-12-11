/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// The persistent mega kernel. Producer thread 256 fills the per-CTA item sequence
// [PROJ tiles][KI page groups][Wo tiles (terminal)][K/V page (terminal)]; the consumer
// warps run the OP chain of their CTA role. kDiag compiles the wait deadline
// (Params::wait_timeout_ns); both instances run the full static schedule.
#pragma once

#include "../collective/op_attn.cuh"
#include "../collective/op_oproj.cuh"

namespace mega_attention_b1_2::MEGA_ATTENTION_NS {

struct SharedControl {
  uint64_t bars[2 * kRingSlots];
  uint64_t epoch;
  int kv[kBatch];              // per-request KV lengths of this call
  int stage[2];                // mailbox generations: publish (first/last Wo tile group) or consume
  volatile uint32_t proj_done; // consumer -> producer: PROJ tiles consumed
  volatile uint32_t score_done; // consumer -> producer: PROJ tiles and SCORE items consumed (short
                                // ranges: Wo may stream)
  uint32_t xq_staged; // consumer warps whose activation slice is staged (gates the copies of the
                      // later PROJ tiles)
  attn::KvInfo kv_info[kBatch];
  ScoreWork
      score; // this CTA's SCORE segments (kept in shared memory: the producer has few registers)
  uint64_t oproj_bar;        // OPROJ: the O payload / scales landed in shared memory
  uint64_t xq_bar;           // TOPK: the row's page table landed in ring slot 0
  uint32_t norm_tag;         // NORM: this call's epoch tag for the activation records
  uint32_t item_wo, item_kv; // first Wo tile item, first K/V item (re-read where used, see i_wo())
  ItemCounts counts;         // this CTA's ring items per OP (read from shared memory where used)
  int ki_pages[kMaxScorePagesPerCta]; // physical KI pages of this CTA's SCORE range
  // SCORE tensor-core path:
  uint64_t a_full[3]; // every consumer warp dequantized its slice of buffer b's item
  uint64_t d_full[3]; // the MMAs of buffer b's item completed
  uint32_t tmem_base; // tensor memory of this CTA
  // ATTN (two requests): half h's S^T MMAs completed; the halves' tensor memory.
  uint64_t attn_bar[2];
  uint32_t attn_tmem;
  uint32_t item0_done; // PROJ item 0 folded and its partials stored (gates the issuer warp's QI
                       // pre-poll)
  // CP4, the context-parallel indexer mode: this call's exchange epoch (0 until producer warp 11
  // publishes it) and whether the call scores CP4.
  uint64_t px_epoch;
  uint32_t cp4;
};

// CP4 calls: this call's exchange epoch, published in ctl.px_epoch by producer warp 11 (thread 0
// zeroes it before the CTA barrier).
template <bool kDiag>
__device__ __forceinline__ uint64_t cp4_epoch(const Params &p, const Deadline<kDiag> &dl,
                                              const SharedControl &ctl) {
  uint64_t e;
  while ((e = *reinterpret_cast<const volatile uint64_t *>(&ctl.px_epoch)) == 0ull)
    dl.check(p, 0xC50u, 0ull, 1ull);
  return e;
}

constexpr int kQiLateGateItems =
    8; // SCORE items from which the QI pre-poll waits for the whole PROJ
constexpr uint32_t kDupTable =
    32768; // duplicate selection: the row's page table in the scratch (above SCORE's)
constexpr int kDupMaxPages =
    2 * kScoreCtas * kKiPagesPerItem; // duplicates while the call ranks at most this many

// SCORE on the tensor-core path (CTAs with at least score::kTcMinItems items): item it is
// dequantized into tensor memory buffer it % 3 by every consumer warp, which then arrives on
// a_full[it % 3]; warp 9 issues its MMAs (score_issuer) and commits them to d_full[it % 3]; the
// warps read item it back after dequantizing item it + 2. Every segment's QI is polled ahead by
// warp 9 (during PROJ), which stages the segments' B tiles once the consumers are past PROJ (named
// barrier 14) and before it issues any MMA: the consumers never wait for QI themselves.
template <bool kDiag>
__device__ __forceinline__ void score_tc(const Params &p, const Deadline<kDiag> &dl,
                                         const Ring &ring, SharedControl &ctl, uint8_t *scratch,
                                         uint64_t epoch, int tid, int warp, int lane) {
  const ScoreWork &sw = ctl.score;
  score::qi_tiles_free_arrive(); // past PROJ: warp 9 may stage the QI tiles it polled ahead
  score::score_start_sync(); // with warp 9, which initialized the item barriers and allocated the
                             // tensor memory
  score::tc::fence_after();
  const uint32_t tmem = ctl.tmem_base;
  // This warp's tensor memory lane quarter (tokens 32 (warp % 4) .. + 31 of every page).
  const uint32_t tmem_lanes = tmem + (uint32_t(32 * (warp & 3)) << 16);
  const int h = warp >> 2;
  // Ring slot / phase of the current item and the item buffer / its d_full parity, advanced per
  // item (no division). The first SCORE item's index is re-read from shared memory here (a register
  // copy from entry would live through PROJ and spill).
  const uint32_t i_first = uint32_t(*reinterpret_cast<volatile const int *>(&ctl.counts.proj));
  uint32_t rs = i_first % uint32_t(kRingSlots), rph = (i_first / uint32_t(kRingSlots)) & 1u;
  int it = 0, buf = 0;
  uint32_t bph = 0u;
  score::ScoreItem prev1{0, 0, 0, 0, 0, 0u}, prev2{0, 0, 0, 0, 0, 0u}; // items it - 1, it - 2
  const int segs = score_segs(sw);
#pragma unroll 1
  for (int sg = 0; sg < segs; ++sg) {
    const ScoreSeg g = sw.seg[sg]; // registers: the loop below writes shared memory
    const int items = (g.end - g.begin + kKiPagesPerItem - 1) / kKiPagesPerItem;
    const int kv_g = ctl.kv[g.request];
#pragma unroll 1
    for (int k = 0; k < items; ++k, ++it) {
      const int first = g.begin + k * kKiPagesPerItem, pages = min(kKiPagesPerItem, g.end - first);
      mbar_wait<kDiag>(p, dl, 0x100u | ((i_first + uint32_t(it)) & 0xffu), ring.full + rs * 8u,
                       rph);
      score::ItemRegs regs;
      score::dequant_load(ring.base + rs * kSlotBytes, regs, warp, lane);
      __syncwarp(); // the item is in registers: the producer may refill the slot
      if (lane == 0)
        mbar_arrive(ring.empty + rs * 8u);
      if (++rs == uint32_t(kRingSlots)) {
        rs = 0u;
        rph ^= 1u;
      }
      score::dequant_store_all(regs, tmem_lanes + score::a_col(buf) + uint32_t(16 * h));
      // Item it - 2 is read back while this item's tensor-memory stores drain; this item goes to
      // the MMA issuer after (its MMAs are read back two items later).
      if (it >= 2)
        score::readout_item<kDiag>(p, dl, scratch, tmem_lanes, prev2,
                                   smem_u32(&ctl.d_full[prev2.buf]), warp, lane);
      score::tc::wait_st();
      score::tc::fence_before();
      __syncwarp();
      if (lane == 0)
        mbar_arrive(smem_u32(&ctl.a_full[buf]));
      prev2 = prev1;
      prev1 = score::ScoreItem{first, g.local + k * kKiPagesPerItem, pages, kv_g, buf, bph};
      if (++buf == score::kScoreBufs) {
        buf = 0;
        bph ^= 1u;
      }
    }
  }
  // The last two items (it - 2 when it exists, then it - 1) through one rolled readout site: one
  // copy of its code.
#pragma unroll 1
  for (int d = it >= 2 ? 0 : 1; d < 2; ++d) {
    const score::ScoreItem x = d ? prev1 : prev2;
    score::readout_item<kDiag>(p, dl, scratch, tmem_lanes, x, smem_u32(&ctl.d_full[x.buf]), warp,
                               lane);
  }
  // Every item is read back: warp 9 frees the tensor memory.
  score::tc::fence_before();
  score::score_end_arrive();
  consumer_sync();
  for (int sg = 0; sg < segs; ++sg) {
    const ScoreSeg g = sw.seg[sg];
    score::tc_score_fold(p, scratch, seg_request(g), g.begin, g.local, g.end - g.begin,
                         uint32_t(epoch), tid);
  }
  consumer_sync();
}

// Producer warp 9 on the tensor-core path (every lane calls): the item barriers and the tensor
// memory, then lane 0 issues the MMAs of every item once all consumer warps dequantized it
// (a_full[it % 3]) and commits them to d_full[it % 3]; the tensor memory is freed after the
// consumers read back the last item.
template <bool kDiag>
__device__ __forceinline__ void score_issuer(const Params &p, const Deadline<kDiag> &dl,
                                             SharedControl &ctl, uint8_t *scratch, int lane,
                                             bool own_alloc, const volatile uint32_t *gate_qi) {
  const ScoreWork &sw = ctl.score;
  if (lane == 0) {
    for (int b = 0; b < score::kScoreBufs; ++b) {
      mbar_init(smem_u32(&ctl.a_full[b]), kConsumerWarps);
      mbar_init(smem_u32(&ctl.d_full[b]), 1);
    }
    mbar_fence_init();
  }
  __syncwarp();
  // This warp allocates (and frees) SCORE's tensor memory; attention CTAs allocate again for ATTN
  // afterwards (from this warp too), so only the others relinquish the permit.
  score::tc::alloc(smem_u32(&ctl.tmem_base), score::kTmemCols);
  if (own_alloc)
    score::tc::relinquish();
  score::tc::fence_before();
  __syncwarp();
  // The barriers and the tensor memory are ready: the consumers may start SCORE whenever they reach
  // it.
  score::score_start_arrive();
  // Every segment's QI polled ahead (during PROJ, off the consumers' path), then staged as the
  // segment's B tile once the consumers are past PROJ (the tiles' scratch overlaps PROJ's
  // activation staging), before any MMA is issued.
  const int segs = __shfl_sync(0xffffffffu, score_segs(sw), 0);
  // The QI records exist only after the QI tiles' item 0 of 24 CTAs and the QI finishers: on a PROJ
  // CTA the pre-poll starts once this CTA's own item 0 is folded, keeping ~128 warps' polls of the
  // same QI records off L2 and off the SM during the activation hand-off and the item-0 GEMV. Long
  // SCORE ranges (SCORE streams KI pages at the HBM limit right after) start it only once all of
  // this CTA's PROJ items are folded: their SCORE cannot start earlier, and QI lands after it.
  if (gate_qi != nullptr) {
    while (*gate_qi == 0u) {
      dl.check(p, 0x707u, *gate_qi, ctl.epoch);
      __nanosleep(128);
    }
  }
  uint2 qf[kBatch][4];
#pragma unroll
  for (int s = 0; s < kBatch; ++s) {
    if (s < segs) {
      const int request = __shfl_sync(0xffffffffu, seg_request(sw.seg[s]), 0);
      score::poll_query_frag_ahead<kDiag>(
          p, dl, p.arena + arena::kQiRec + size_t(request) * kRows * (kHeadDim / 8) * 16,
          uint32_t(ctl.epoch), lane, qf[s]);
    }
  }
  score::qi_tiles_free_sync();
#pragma unroll
  for (int s = 0; s < kBatch; ++s)
    if (s < segs)
      score::stage_query_tile(smem_u32(scratch + score::kQiTile + s * score::kQiTileBytes), qf[s],
                              lane);
  __syncwarp();
  score::tc::fence_after();
  // The whole warp runs the issue loop on warp-uniform values (broadcast from lane 0); one elected
  // lane issues each item's MMAs and commit (score::issue_item).
  const uint32_t tmem = __shfl_sync(0xffffffffu, ctl.tmem_base, 0);
  int it = 0;
  for (int s = 0; s < segs; ++s) {
    const int span = __shfl_sync(0xffffffffu, sw.seg[s].end - sw.seg[s].begin, 0);
    const uint32_t tile = smem_u32(scratch + score::kQiTile + s * score::kQiTileBytes);
    const int items = (span + kKiPagesPerItem - 1) / kKiPagesPerItem;
    for (int k = 0; k < items; ++k, ++it) {
      const int buf = it % score::kScoreBufs;
      mbar_wait<kDiag>(p, dl, 0x980u, smem_u32(&ctl.a_full[buf]),
                       uint32_t((it / score::kScoreBufs) & 1));
      __syncwarp();
      score::issue_item(tmem, buf, min(kKiPagesPerItem, span - k * kKiPagesPerItem), tile,
                        smem_u32(&ctl.d_full[buf]));
    }
  }
  __syncwarp();
  score::score_end_sync();
  score::tc::fence_after();
  score::tc::dealloc(tmem, score::kTmemCols);
}

// CP4 SCORE (calls with ctl.cp4): score_tc over this rank's local pages with the 32-row B tiles of
// the four index heads (score::readout_item_cp4 / cp4_score_fold); the same ring, item buffers,
// barriers and order as score_tc.
template <bool kDiag>
__device__ __forceinline__ void score_tc_cp4(const Params &p, const Deadline<kDiag> dl,
                                             const Ring ring, SharedControl &ctl, uint8_t *scratch,
                                             uint64_t epoch, int tid, int warp, int lane,
                                             uint8_t *arena, int rank) {
  // (arena and rank as values: through the generic reference they are global-latency loads)
  const ScoreWork &sw = ctl.score;
  score::qi_tiles_free_arrive(); // (barrier 14 as score_tc: warp 9 waits there in both modes)
  score::score_start_sync();
  score::tc::fence_after();
  const uint32_t tmem = ctl.tmem_base;
  const uint32_t tmem_lanes = tmem + (uint32_t(32 * (warp & 3)) << 16);
  const int h = warp >> 2;
  const uint32_t i_first = uint32_t(*reinterpret_cast<volatile const int *>(&ctl.counts.proj));
  uint32_t rs = i_first % uint32_t(kRingSlots), rph = (i_first / uint32_t(kRingSlots)) & 1u;
  int it = 0, buf = 0;
  uint32_t bph = 0u;
  score::CpItem prev1{0, 0, 0, 0, 0, 0u, 0u}, prev2{0, 0, 0, 0, 0, 0u, 0u}; // items it - 1, it - 2
  const int segs = score_segs(sw);
#pragma unroll 1
  for (int sg = 0; sg < segs; ++sg) {
    const ScoreSeg g = sw.seg[sg];
    const int items = (g.end - g.begin + kKiPagesPerItem - 1) / kKiPagesPerItem;
    const int kv_g = ctl.kv[seg_request(g)];
#pragma unroll 1
    for (int k = 0; k < items; ++k, ++it) {
      const int first = g.begin + k * kKiPagesPerItem, pages = min(kKiPagesPerItem, g.end - first);
      mbar_wait<kDiag>(p, dl, 0x100u | ((i_first + uint32_t(it)) & 0xffu), ring.full + rs * 8u,
                       rph);
      score::ItemRegs regs;
      score::dequant_load(ring.base + rs * kSlotBytes, regs, warp, lane);
      __syncwarp(); // the item is in registers: the producer may refill the slot
      if (lane == 0)
        mbar_arrive(ring.empty + rs * 8u);
      if (++rs == uint32_t(kRingSlots)) {
        rs = 0u;
        rph ^= 1u;
      }
      score::dequant_store_all(regs, tmem_lanes + score::a_col(buf) + uint32_t(16 * h));
      // Item it - 2 is read back before this warp arrives on a_full[it % 3]: item it's MMAs reuse
      // its D columns.
      if (it >= 2)
        score::readout_item_cp4<kDiag>(p, dl, scratch, tmem_lanes, prev2,
                                       smem_u32(&ctl.d_full[prev2.buf]), rank, warp, lane);
      score::tc::wait_st();
      score::tc::fence_before();
      __syncwarp();
      if (lane == 0)
        mbar_arrive(smem_u32(&ctl.a_full[buf]));
      prev2 = prev1;
      prev1 = score::CpItem{
          first, g.local + k * kKiPagesPerItem, pages, kv_g, buf, bph, score::cp_d_col(it)};
      if (++buf == score::kScoreBufs) {
        buf = 0;
        bph ^= 1u;
      }
    }
  }
  // The last two items (those that exist of it - 2, it - 1) through one rolled readout site: one
  // copy of its code.
#pragma unroll 1
  for (int d = it >= 2 ? 0 : 1; d < (it >= 1 ? 2 : 1); ++d) {
    const score::CpItem x = d ? prev1 : prev2;
    score::readout_item_cp4<kDiag>(p, dl, scratch, tmem_lanes, x, smem_u32(&ctl.d_full[x.buf]),
                                   rank, warp, lane);
  }
  // Every item is read back: warp 9 frees the tensor memory.
  score::tc::fence_before();
  score::score_end_arrive();
  consumer_sync();
  if (cp4_direct(ctl.kv)) {
    const uint64_t e = cp4_epoch<kDiag>(p, dl, ctl);
    for (int sg = 0; sg < segs; ++sg) {
      const ScoreSeg g = sw.seg[sg];
      score::cp4_score_fold_direct(p, scratch, seg_request(g), g.begin, g.local, g.end - g.begin, e,
                                   rank, tid);
    }
  } else {
    for (int sg = 0; sg < segs; ++sg) {
      const ScoreSeg g = sw.seg[sg];
      score::cp4_score_fold(arena, scratch, seg_request(g), g.begin, g.local, g.end - g.begin,
                            uint32_t(epoch), tid);
    }
  }
  consumer_sync();
}

// CP4 QI hand-off of producer warps 10 / 11 (parts 1 / 2 of the units, part 0 is warp 9's): their
// staged B-tile rows, then an arrival on named barrier 9, where warp 9 waits before issuing any
// MMA.
template <bool kDiag>
__device__ __forceinline__ void cp4_qi_helper(const Params &p, const Deadline<kDiag> &dl,
                                              SharedControl &ctl, uint8_t *scratch, int part,
                                              int lane, const volatile uint32_t *gate_qi) {
  if (gate_qi != nullptr) {
    while (*gate_qi == 0u) {
      dl.check(p, 0x708u, *gate_qi, ctl.epoch);
      __nanosleep(128);
    }
  }
  score::cp4_stage_qi<kDiag>(p, dl, ctl.score, cp4_epoch<kDiag>(p, dl, ctl), scratch, part, lane);
  asm volatile("bar.arrive 9, %0;" ::"n"(3 * 32) : "memory");
}

// Producer warp 9 on the CP4 path (as score_issuer): the item barriers and the tensor memory, its
// part of the QI staging, the other parts (named barrier 9), then the MMAs of every item (N = 32,
// two D buffers).
template <bool kDiag>
__device__ __forceinline__ void score_issuer_cp4(const Params &p, const Deadline<kDiag> &dl,
                                                 SharedControl &ctl, uint8_t *scratch, int lane,
                                                 bool own_alloc, const volatile uint32_t *gate_qi) {
  const ScoreWork &sw = ctl.score;
  if (lane == 0) {
    for (int b = 0; b < score::kScoreBufs; ++b) {
      mbar_init(smem_u32(&ctl.a_full[b]), kConsumerWarps);
      mbar_init(smem_u32(&ctl.d_full[b]), 1);
    }
    mbar_fence_init();
  }
  __syncwarp();
  score::tc::alloc(smem_u32(&ctl.tmem_base), score::kTmemCols);
  if (own_alloc)
    score::tc::relinquish();
  score::tc::fence_before();
  __syncwarp();
  score::score_start_arrive();
  if (gate_qi != nullptr) {
    while (*gate_qi == 0u) {
      dl.check(p, 0x707u, *gate_qi, ctl.epoch);
      __nanosleep(128);
    }
  }
  score::cp4_stage_qi<kDiag>(p, dl, sw, cp4_epoch<kDiag>(p, dl, ctl), scratch, 0, lane);
  score::qi_tiles_free_sync();
  asm volatile("bar.sync 9, %0;" ::"n"(3 * 32) : "memory"); // warps 10 / 11 staged their units
  score::tc::fence_after();
  const uint32_t tmem = __shfl_sync(0xffffffffu, ctl.tmem_base, 0);
  const int segs = __shfl_sync(0xffffffffu, score_segs(sw), 0);
  int it = 0;
  for (int s = 0; s < segs; ++s) {
    const int span = __shfl_sync(0xffffffffu, sw.seg[s].end - sw.seg[s].begin, 0);
    const uint32_t tile = smem_u32(scratch + score::kCpTile + s * score::kCpTileBytes);
    const int items = (span + kKiPagesPerItem - 1) / kKiPagesPerItem;
    for (int k = 0; k < items; ++k, ++it) {
      const int buf = it % score::kScoreBufs;
      mbar_wait<kDiag>(p, dl, 0x980u, smem_u32(&ctl.a_full[buf]),
                       uint32_t((it / score::kScoreBufs) & 1));
      __syncwarp();
      score::issue_item_cp4(tmem, buf, score::cp_d_col(it),
                            min(kKiPagesPerItem, span - k * kKiPagesPerItem), tile,
                            smem_u32(&ctl.d_full[buf]));
    }
  }
  __syncwarp();
  score::score_end_sync();
  score::tc::fence_after();
  score::tc::dealloc(tmem, score::kTmemCols);
}

// Producer prologue: reserve every PROJ slot and issue item 0 (the QI/KI tiles of the indexer
// critical path come first in the priority order) before anything else touches memory.
template <bool kDiag>
__device__ __forceinline__ void produce_first(const Params &p, const Deadline<kDiag> &dl,
                                              const Ring &ring, int n_proj, int cta, bool issue0) {
  const uint64_t policy = l2_evict_first();
  for (int i = 0; i < n_proj; ++i) {
    ring_reserve<kDiag>(p, dl, ring, uint32_t(i));
    ring_expect(ring, uint32_t(i), kSlotBytes);
  }
  // NORM CTAs: item 0 into L2 only; its ring copy follows their NORM (its inbound bytes would share
  // the window of the NORM's input-row loads, which every CTA's activation waits for), from L2.
  if (n_proj && issue0)
    tma_load_3d(ring.slot(0), &p.tm_proj, 0, proj_tile(cta, 0) * kTileRows,
                proj_seg(cta) * (kTileK / 128), ring.full_bar(0), policy);
  else if (n_proj)
    tma_prefetch_3d(&p.tm_proj, 0, proj_tile(cta, 0) * kTileRows, proj_seg(cta) * (kTileK / 128),
                    policy);
  // Every CTA prefetches its 1/kGrid share of the projection's UE8M0 scales (all of them: 491520 B)
  // into L2. The consumers' scale loads are issued next to the activation-record poll (and may
  // share its scoreboard): from HBM, behind the weight stream, they would hold the poll's checks
  // and the first GEMV back.
  {
    constexpr uint32_t kSfBytes = uint32_t(kProjRows) * uint32_t(kHidden / 32);
    constexpr uint32_t kShare = (kSfBytes / kGrid + 15u) & ~15u;
    const uint32_t lo = uint32_t(cta) * kShare;
    if (lo < kSfBytes)
      prefetch_l2(p.proj_sf + lo, min(kShare, kSfBytes - lo));
  }
}

template <bool kDiag>
__device__ __forceinline__ void produce(const Params &p, const Deadline<kDiag> &dl,
                                        const Ring &ring, SharedControl &ctl, const ItemCounts &n,
                                        const ScoreWork &sw, const int (&kv)[kBatch],
                                        uint64_t epoch, int cta) {
  const uint64_t policy = l2_evict_first();
  const int seg = proj_seg(cta);
  // K/V pages of an attention CTA: a static page (no TopK) resolves its physical page now.
  int kv_logical[kBatch], kv_physical[kBatch];
  bool kv_static[kBatch];
#pragma unroll
  for (int b = 0; b < kBatch; ++b) {
    kv_logical[b] = -1;
    kv_physical[b] = -1;
    kv_static[b] = false;
    if (n.kv) {
      kv_static[b] = attn::static_page(kv[b], cta / kTopK, cta % kTopK, kv_logical[b]);
      if (kv_static[b] && kv_logical[b] >= 0)
        kv_physical[b] = __ldg(p.kv_indices + b * p.kv_table_stride + kv_logical[b]);
    }
  }
  uint32_t item = uint32_t(n.proj);
  bool ki_ready = false;
  // CP4: local page i is the request's page ps i + po (head-sharded: ps = 1, po = 0).
  const int ps = ctl.cp4 ? kWorld : 1, po = ctl.cp4 ? p.tp_rank : 0;
  // One SCORE item: pages first .. first + pages - 1 of `request`, local index `local` in this
  // CTA's range.
  auto issue_ki = [&](int gate, int first, int pages, int local) {
    const uint32_t slot = ring_reserve<kDiag>(p, dl, ring, item);
    // Rows written by this call: wait for the KI head (all earlier items are issued).
    if (!ki_ready && ps * (first + pages - 1) + po >= gate) {
      Counter::at(p.arena, arena::kCntKiReady).spin<kDiag>(p, dl, 0x300u, epoch);
      fence_proxy_async_global();
      ki_ready = true;
    }
    ring_expect(ring, item, pages * kKiPageStride);
    for (int j = 0; j < pages; ++j) {
      const int physical = ctl.ki_pages[local + j];
      const uint32_t dst = slot + j * kKiPageStride;
      tma_load_3d(dst, &p.tm_ki, 0, 0, physical, ring.full_bar(item), policy);
      bulk_g2s(dst + kPageDataBytes, p.ki_scale + int64_t(physical) * p.ki_scale_stride,
               kPageScaleBytes, ring.full_bar(item), policy);
    }
    ++item;
  };
  // The memory system serves outstanding copies fairly, so a lower issue order alone does not
  // prioritize: with indexer work, keep only item 0 in flight until it lands so the QI / KI tiles
  // of the critical path come first. Without it, everything at once. Only the indexer-tile CTAs
  // (item 0 = a QI / KI tile) hold their later tiles: the K / V / Q tiles of the other CTAs (the K
  // / V heads gate the new-row pages, the Q heads ATTN) are issued with their item 0. (Long
  // head-sharded ranges excepted: SCORE then dominates and QI is off the critical path. CP4 calls
  // hold: a CTA scores a quarter of the pages, and the four heads' QI gates its first MMA.)
  const bool cp4 = ctl.cp4 != 0u;
  if (n.proj && total_score_pages(kv) > 0 && (total_score_pages(kv) <= 24 * kScoreCtas || cp4) &&
      proj_tile(cta, 0) >= kProjTiles - 16)
    mbar_wait<kDiag>(p, dl, 0x700u, ring.full_bar(0), 0u);
  // The remaining projection tiles (SCORE cannot start before this CTA's PROJ ends), then the KI
  // pages in order (segment by segment; the gated ones wait for KiReady when they come). The later
  // tiles go to L2 now and into the ring once this CTA's activation slice is staged (a CTA's own
  // ~100 KB of outstanding tile copies would land in the window of its activation-record polls and
  // hold them back); from L2 they land during item 0's GEMV.
  for (int i = 1; i < n.proj; ++i)
    tma_prefetch_3d(&p.tm_proj, 0, proj_tile(cta, i) * kTileRows, seg * (kTileK / 128), policy);
  if (n.proj > 1) {
    while (*reinterpret_cast<volatile uint32_t *>(&ctl.xq_staged) < uint32_t(kConsumerWarps)) {
      dl.check(p, 0x706u, ctl.xq_staged, epoch);
      __nanosleep(32);
    }
  }
  for (int i = 1; i < n.proj; ++i)
    tma_load_3d(ring.slot(uint32_t(i)), &p.tm_proj, 0, proj_tile(cta, i) * kTileRows,
                seg * (kTileK / 128), ring.full_bar(uint32_t(i)), policy);
  // Short SCORE ranges (at most two KI items) issue their KI pages once this CTA's projection tiles
  // have landed: they then land in the HBM gap before QI instead of sharing HBM with the projection
  // weights PROJ (and so QI) waits for. CP4 calls as well (their SCORE starts only after PROJ and
  // the QI all-gather).
  if (n.score > 0 && (n.score <= 2 || cp4) && n.proj > 1)
    mbar_wait<kDiag>(p, dl, 0x703u, ring.full_bar(uint32_t(n.proj - 1)), 0u);
  if (n.score) {
    // A CTA without projection tiles (the indexer / K / V head finishers) holds its KI pages until
    // the KI head is done: they are needed after its head work, and earlier copies would compete
    // with PROJ item 0.
    if (!n.proj) {
      Counter::at(p.arena, arena::kCntKiReady).spin<kDiag>(p, dl, 0x300u, epoch);
      fence_proxy_async_global();
      ki_ready = true;
    }
    for (int s = 0; s < score_segs(sw); ++s) {
      const ScoreSeg g = sw.seg[s];
      const int gate = new_row_page(ctl.kv[g.request]); // first page with this call's rows
      for (int first = g.begin; first < g.end; first += kKiPagesPerItem)
        issue_ki(gate, first, min(kKiPagesPerItem, g.end - first), g.local + (first - g.begin));
    }
  }
  // Wo is needed last. Without indexer work (rows of <= 16 pages: no SCORE / TOPK hand-offs to
  // disturb) it streams as soon as this CTA's projection tiles have landed (HBM idles during the
  // PROJ GEMVs; no KI item exists, so the last PROJ full barrier is still in phase 0). With a short
  // SCORE range (at most two KI items) the 12.6 MB stream goes after this CTA's K/V pages have
  // landed (ATTN computes then): issued at the end of PROJ it held back the QI / SCORE / Q-finisher
  // polls, issued at the end of SCORE the TOPK polls and the K/V page loads. The terminal items are
  // then issued out of order (K/V before Wo): every slot they take was released by a consumed PROJ
  // / KI item, and the consumers take the Wo tiles only after ATTN. Longer SCORE ranges issue tile
  // 0 behind PROJ and their last KI item, and tiles 1 and 2 (the same out-of-order suffix) once the
  // K/V pages have landed.
  const uint32_t i_wo = item, i_kv = item + uint32_t(n.wo);
  const bool wo_late = n.wo && n.kv && total_score_pages(kv) > 0 && n.score <= 2;
  // Longer ranges: only tile 0 (staged at ATTN's end) streams behind the last KI item; tiles 1 and
  // 2 (first read by OPROJ) go once the K/V pages have landed, off the other CTAs' SCORE tails, the
  // TopK hand-off and the page loads.
  const bool wo_split = n.wo && n.kv && total_score_pages(kv) > 0 && n.score > 2;
  auto issue_wo = [&](int t0, int t1) {
    // The UE8M0 scales of this CTA's Wo rows into L2 now; OPROJ loads them before its O-record
    // poll.
    const int block_bytes = (kAttnK / 128) * 512;
    const int b0 = (cta * kWoTilesPerCta * kTileRows) >> 7,
              b1 = ((cta + 1) * kWoTilesPerCta * kTileRows - 1) >> 7;
    if (t0 == 0) {
      prefetch_l2(p.wo_sf + size_t(b0) * block_bytes, block_bytes);
      if (b1 != b0)
        prefetch_l2(p.wo_sf + size_t(b1) * block_bytes, block_bytes);
    }
    for (int t = t0; t < t1; ++t) {
      const int tile = cta * kWoTilesPerCta + t;
      const uint32_t it = i_wo + uint32_t(t);
      const uint32_t slot = ring_reserve<kDiag>(p, dl, ring, it);
      ring_expect(ring, it, kSlotBytes);
      tma_load_3d(slot, &p.tm_wo, 0, tile * kTileRows, 0, ring.full_bar(it), policy);
    }
  };
  if (n.wo && !wo_late) {
    if (n.proj && total_score_pages(kv) == 0)
      mbar_wait<kDiag>(p, dl, 0x701u, ring.full_bar(uint32_t(n.proj - 1)), 0u);
    else
      while (ctl.proj_done == 0u)
        __nanosleep(64);
    // Longer SCORE ranges: not before this CTA's last KI item has landed (issued earlier, the Wo
    // tiles share HBM with the last KI items of SCORE, the long-kv critical path; they are needed
    // only after COMBINE).
    if (n.score > 2)
      mbar_wait<kDiag>(p, dl, 0x702u, ring.full_bar(i_wo - 1u),
                       ((i_wo - 1u) / uint32_t(kRingSlots)) & 1u);
    issue_wo(0, wo_split ? 1 : n.wo);
  }
  // Short ranges: Wo tile 0 (staged at ATTN's end) once SCORE is consumed, ahead of the K/V items;
  // tiles 1 and 2 below.
  if (wo_late) {
    while (ctl.score_done == 0u)
      __nanosleep(64);
    issue_wo(0, 1);
  }
  // One terminal K/V item per request (items i_kv + b). Every request's TopK record (it carries the
  // physical page: no dependent page-table load here) is polled at once, and each request's item is
  // issued as soon as its page is known, whatever the order: the consumers' halves wait on their
  // own item, so an early request starts its split while the other's selection is still running.
  if (n.kv) {
    const int r = cta / kTopK, split = cta % kTopK;
    uint32_t todo = (1u << kBatch) - 1u;
    uint4 v[kBatch];
#pragma unroll
    for (int b = 0; b < kBatch; ++b)
      v[b] = make_uint4(0u, 0u, 0u, 0u);
    while (todo) {
#pragma unroll
      for (int b = 0; b < kBatch; ++b)
        if ((todo & (1u << b)) && !kv_static[b])
          v[b] = ld_rec(score::topk_record(p, b * kRows + r, split));
#pragma unroll
      for (int b = 0; b < kBatch; ++b) {
        if (!(todo & (1u << b)) || (!kv_static[b] && v[b].w != uint32_t(epoch)))
          continue;
        todo &= ~(1u << b);
        const int logical = kv_static[b] ? kv_logical[b] : int(v[b].x);
        const int physical = kv_static[b] ? kv_physical[b] : int(v[b].y);
        const uint32_t it = i_kv + uint32_t(b);
        const uint32_t slot = ring_reserve<kDiag>(p, dl, ring, it);
        ctl.kv_info[b].logical = logical;
        ctl.kv_info[b].valid = logical >= 0 ? score::valid_tokens(kv[b], r, logical) : 0;
        if (logical < 0) {
          ring_fill_empty(ring, it);
        } else {
          if (logical >= new_row_page(kv[b])) {
            Counter::at(p.arena, arena::kCntKvReady).spin<kDiag>(p, dl, 0x500u, 2ull * epoch);
            fence_proxy_async_global();
          }
          ring_expect(ring, it, kKvBytes);
          tma_load_3d(slot + kKvKData, &p.tm_k, 0, 0, physical, ring.full_bar(it), policy);
          bulk_g2s(slot + kKvKScale, p.k_scale + int64_t(physical) * p.k_scale_stride,
                   kPageScaleBytes, ring.full_bar(it), policy);
          bulk_g2s(slot + kKvVData, p.v_data + int64_t(physical) * p.v_data_stride, kPageDataBytes,
                   ring.full_bar(it), policy);
          bulk_g2s(slot + kKvVScale, p.v_scale + int64_t(physical) * p.v_scale_stride,
                   kPageScaleBytes, ring.full_bar(it), policy);
        }
      }
      if (todo)
        dl.check(p, 0x400u + uint32_t(cta), todo, epoch);
    }
  }
  if (wo_late || wo_split) {
    // Every K/V page of this CTA landed: the Wo stream no longer competes with the TopK hand-off
    // and page loads.
#pragma unroll
    for (int b = 0; b < kBatch; ++b)
      mbar_wait<kDiag>(p, dl, 0x703u, ring.full_bar(i_kv + uint32_t(b)),
                       Ring::phase(i_kv + uint32_t(b)));
    issue_wo(1, n.wo);
  }
}

// Head finishers (20 of the 148 CTAs), out of line: the attention CTAs' PROJ -> SCORE code path
// then runs straight through, without this block's code between them. The same body as inline.
template <bool kDiag>
__device__ __noinline__ void head_finish(const Params &pg, const Deadline<kDiag> dl,
                                         uint8_t *fin_stage_mem, int cta, uint32_t epoch32, int tid,
                                         uint64_t px) {
  // The used parameters as register values (loaded once): through the generic reference every
  // access would be a global-latency load, reloaded after each store.
  const Params p = pg;
  const int lane = tid & 31;
  int heads[2] = {0, 0}, nh = 1, k0 = 0, kc = kBatch; // requests k0 .. k0 + kc - 1
  if (cta < kFinishCtaBase + kQFinishers) {
    heads[0] = (cta - kFinishCtaBase) % 8;
    heads[1] = heads[0] + 8;
    nh = 2;
    k0 = (cta - kFinishCtaBase) / 8;
    kc = 1;
  } else {
    heads[0] = cta == kQiFinisher   ? kHeadQi
               : cta == kKiFinisher ? kHeadKi
               : cta == kKFinisher  ? kHeadK
                                    : kHeadV;
  }
  // Two requests: the QI head is finished by two CTAs, one token per warp each (it heads the
  // indexer critical path): the QI finisher takes request 0, the KI finisher request 1 before its
  // own KI head.
  if (cta == kQiFinisher)
    kc = 1;
  uint2 qi_gamma = make_uint2(0u, 0u);
  if (cta == kKiFinisher)
    qi_gamma = *reinterpret_cast<const uint2 *>(p.head_norm[proj::norm_index(kHeadQi)] + lane * 4);
  proj::FinInputs fin[kBatch]; // tokens warp + 8 k
  release_sync(false);         // the inputs staged by producer warp 9 at entry
#pragma unroll
  for (int k = 0; k < kBatch; ++k)
    if (k >= k0 && k < k0 + kc)
      proj::fin_load_staged(fin_stage_mem, heads, nh, (int(thread_index()) >> 5) + kRows * k,
                            int(thread_index()) & 31, fin[k]);
  if (cta == kKiFinisher) {
    // QI of request 1: the staged RoPE row and slot of token warp + 8 with the QI gamma; the same
    // partials, finish and records as on the QI finisher.
    proj::FinInputs fq[kBatch];
    fq[kBatch - 1] = fin[kBatch - 1];
    fq[kBatch - 1].gamma[0][0] = bf16_lo(qi_gamma.x);
    fq[kBatch - 1].gamma[0][1] = bf16_hi(qi_gamma.x);
    fq[kBatch - 1].gamma[0][2] = bf16_lo(qi_gamma.y);
    fq[kBatch - 1].gamma[0][3] = bf16_hi(qi_gamma.y);
    const int qh[2] = {kHeadQi, kHeadQi};
    proj::qkfin_records<kDiag>(p, dl, qh, 1, fq, kBatch - 1, 1, epoch32, tid, true, px);
    consumer_sync();
    if (tid == 0)
      fence_acq_rel_gpu(); // the QI records out at once (SCORE polls them)
  }
  // Every head straight from its tagged partial records (no counter or partial reload); the KI / K
  // / V finishers poll both tokens of a warp at once.
  if (nh == 1 && cta != kQiFinisher)
    proj::qkfin_records_tokens<kDiag>(p, dl, heads[0], fin, epoch32, tid);
  else // the QI finisher warms its finish code while the QI tiles' partials are in flight
    proj::qkfin_records<kDiag>(p, dl, heads, nh, fin, k0, kc, epoch32, tid, cta == kQiFinisher,
                               cta == kQiFinisher ? px : 0ull);
  consumer_sync();
  if (cta == kQiFinisher) {
    // The fence after the CTA barrier pushes the QI records out at once (SCORE polls them).
    if (tid == 0)
      fence_acq_rel_gpu();
  } else if (nh == 2) {
    // Q heads: ATTN polls their tagged records; nothing waits on QReady, so no release (and no
    // fence in front of this CTA's TOPK row).
  } else if (tid == 0) {
    uint64_t *w[2] = {Counter::at(p.arena, proj::ready_counter(heads[0])).word,
                      Counter::at(p.arena, proj::ready_counter(heads[1])).word};
    release_counters(w, nh);
  }
}

template <bool kDiag>
__global__ __launch_bounds__(kBlock,
                             1) void mega_attention_kernel(const __grid_constant__ Params p) {
  extern __shared__ uint8_t dyn_smem[];
  __shared__ __align__(16) SharedControl ctl;
  // 1024-aligned ring base derived by pointer arithmetic on the shared array, so the compiler keeps
  // the shared state space for every scratch access (LDS/STS rather than generic LD/ST).
  uint8_t *ring_mem = dyn_smem + ((1024u - (smem_u32(dyn_smem) & 1023u)) & 1023u);
  uint8_t *scratch = ring_mem + kRingBytes;
  // Head finishers' staged inputs: the top of the scratch (no OP of a finisher CTA uses it).
  uint8_t *fin_stage_mem = scratch + kScratchBytes - 4096;
  const int cta = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  // NORM CTAs: the input loads first, so their latency overlaps the entry code that precedes the
  // NORM.
  proj::NormIn norm_in;
  if (cta >= kNormCtaBase && tid < kConsumerThreads) {
    const int c = cta - kNormCtaBase;
    proj::norm_load(p, c % kTokens, c / kTokens, tid, norm_in);
  }

  // The producer thread owns the ring barriers and issues PROJ item 0 right away: neither depends
  // on the epoch or on kv, so the first weight tile is in flight before the CTA-wide barrier.
  if (tid == kConsumerThreads) {
    mbar_init(smem_u32(&ctl.oproj_bar), 1);
    mbar_init(smem_u32(&ctl.xq_bar), 1);
    mbar_init(smem_u32(&ctl.attn_bar[0]), 1);
    mbar_init(smem_u32(&ctl.attn_bar[1]), 1);
    ring_init(ctl.bars, true); // fences every barrier initialized above
    prefetch_tensormap(&p.tm_proj);
    prefetch_tensormap(&p.tm_wo);
    prefetch_tensormap(&p.tm_ki);
    prefetch_tensormap(&p.tm_k);
    Deadline<kDiag> d0;
    d0.start(p);
    // NORM CTAs issue their item 0 after the NORM (see the producer warp): an earlier 32 KB copy
    // would queue in front of the input-row loads and activation-record stores every PROJ CTA waits
    // for.
    produce_first<kDiag>(p, d0, make_ring(ring_mem, ctl.bars), proj_items(cta), cta,
                         cta < kNormCtaBase);
  }
  uint64_t *epoch_word = nullptr;
  uint64_t epoch_next = 0ull;
  uint32_t mt_next = 0u; // multi-token mailbox: this CTA's call count after this call
  int kv_in[kBatch];
  if (tid == 0) {
    epoch_word = reinterpret_cast<uint64_t *>(p.arena + arena::kEpochs) + cta;
    epoch_next = *epoch_word + 1ull;
#pragma unroll
    for (int b = 0; b < kBatch; ++b)
      kv_in[b] = __ldg(p.kv_len + b);
    mt_next = *oproj::mt_epoch_word(p, cta) + 1u;
  }
  // ---- NORM (96 CTAs; independent of the epoch and of kv, overlaps their loads) ----
  if (cta >= kNormCtaBase && tid < kConsumerThreads) {
    const int c = cta - kNormCtaBase;
    proj::norm_slice(p, scratch, c % kTokens, c / kTokens, norm_in, tid, warp, lane, &ctl.norm_tag,
                     uint32_t(epoch_next));
  }
  if (tid == 0) {
    *epoch_word = epoch_next;
    // The word is kept mod 3, not as a raw count: a raw u32 count would repeat generation 0 at the
    // 2^32 wrap (2^32 is not a multiple of 3). The stage below, mt_next % 3, is unaffected.
    *oproj::mt_epoch_word(p, cta) = mt_next % uint32_t(mailbox::kGenerations);
    // The multi-token mailbox generation of this call (OPROJ and FINAL read it from here: a
    // register copy would live through every OP and spill).
    ctl.stage[0] = ctl.stage[1] = int(mt_next % uint32_t(mailbox::kGenerations));
    ctl.epoch = epoch_next;
#pragma unroll
    for (int b = 0; b < kBatch; ++b)
      ctl.kv[b] = kv_in[b];
    // Only CP4 calls touch the peer-exchange region, and every one of them counts itself there
    // (producer warp 11 below; head-sharded calls leave the counters alone): no exchange-region
    // access on the entry path.
    const bool cp4 = cp4::available(p) && cp4_mode(kv_in);
    ctl.px_epoch = 0ull;
    ctl.cp4 = cp4 ? 1u : 0u;
    // score_work twice rather than once with runtime flags: the head-sharded call folds cp4 = false
    // / rank = 0 (every warp's barrier below waits for this entry path); the CP4 call follows it.
    if (!cp4)
      ctl.score = score_work(kv_in, cta);
    else
      ctl.score = score_work(kv_in, cta, true, p.tp_rank);
    const ItemCounts n0 = item_counts(ctl.score, cta);
    ctl.counts = n0;
    ctl.item_wo = uint32_t(n0.proj + n0.score);
    ctl.item_kv = uint32_t(n0.proj + n0.score + n0.wo);
    ctl.proj_done = 0u;
    ctl.score_done = 0u;
    ctl.xq_staged = 0u;
    ctl.item0_done = 0u;
  }
  __syncthreads();
  const uint64_t epoch = ctl.epoch;
  int kv[kBatch];
#pragma unroll
  for (int b = 0; b < kBatch; ++b)
    kv[b] = ctl.kv[b];
  Deadline<kDiag> dl;
  dl.start(p);
  const Ring ring = make_ring(ring_mem, ctl.bars);
  const ScoreWork &sw = ctl.score;
  // The item counts stay in shared memory (a register copy would live through every OP and spill).
  const ItemCounts &n = ctl.counts;
  // A CTA without SCORE pages publishes nothing for TOPK, which polls the rows' tagged score
  // records directly (no counter).

  // The terminal items' indices are re-read from shared memory where they are used: register copies
  // would live through every OP and spill (local-memory reloads on the ATTN / OPROJ path).
  auto i_wo = [&]() { return *reinterpret_cast<volatile const uint32_t *>(&ctl.item_wo); };
  auto i_kv = [&]() { return *reinterpret_cast<volatile const uint32_t *>(&ctl.item_kv); };

  if (warp >= kConsumerWarps) {
    setmaxnreg_producer();
    if (warp == kConsumerWarps) {
      // NORM CTAs: PROJ item 0 now that this CTA's activation records are stored (reserved and
      // expected by produce_first, prefetched into L2 there).
      if (cta >= kNormCtaBase && n.proj && lane == 0)
        tma_load_3d(ring.slot(0), &p.tm_proj, 0, proj_tile(cta, 0) * kTileRows,
                    proj_seg(cta) * (kTileK / 128), ring.full_bar(0), l2_evict_first());
      // The physical KI pages of this CTA's SCORE range, loaded at once by the whole warp so
      // the issuing thread never waits on a page-table load between two page copies.
      if (n.score) {
        // CP4: local page i is page ps i + po of the request.
        const int ps = ctl.cp4 ? kWorld : 1, po = ctl.cp4 ? p.tp_rank : 0;
        for (int s = 0; s < score_segs(sw); ++s) {
          const ScoreSeg &g = sw.seg[s];
          const int *table = p.indexer_table + seg_request(g) * p.indexer_table_stride + po;
          for (int j = lane; j < g.end - g.begin; j += 32)
            ctl.ki_pages[g.local + j] = __ldg(table + ps * (g.begin + j));
        }
      }
      __syncwarp();
      if (lane == 0)
        produce<kDiag>(p, dl, ring, ctl, n, sw, kv, epoch, cta);
    } else if (warp == kConsumerWarps + 1) {
      // Every PROJ partial is a tagged record polled by its head finisher (nothing to release).
      // Head finisher CTAs: their projection-independent inputs into shared memory now (released to
      // the consumers through named barrier 4).
      if (is_finish_cta(cta)) {
        const int head = cta < kFinishCtaBase + kQFinishers ? 0
                         : cta == kQiFinisher               ? kHeadQi
                         : cta == kKiFinisher               ? kHeadKi
                         : cta == kKFinisher                ? kHeadK
                                                            : kHeadV;
        proj::fin_stage(p, fin_stage_mem, head, lane);
        release_arrive(false);
      }
      // SCORE on the tensor-core path: the MMA issuer of this CTA (after its finisher inputs
      // above). This warp performs every allocation management instruction of the CTA: SCORE's
      // tensor memory (score_issuer), then on attention CTAs the two ATTN halves', reused by OPROJ
      // (published to the consumers through named barrier 13, freed once they arrive on named
      // barrier 12 after their last use: OPROJ's read-back).
      const bool attn_tmem = is_attn_cta(cta);
      if (n.score && score::use_tc(sw)) {
        const volatile uint32_t *gate_qi = n.proj == 0                   ? nullptr
                                           : n.score >= kQiLateGateItems ? &ctl.proj_done
                                                                         : &ctl.item0_done;
        if (!ctl.cp4)
          score_issuer<kDiag>(p, dl, ctl, scratch, lane, !attn_tmem, gate_qi);
        else
          score_issuer_cp4<kDiag>(p, dl, ctl, scratch, lane, !attn_tmem, gate_qi);
      }
      if (attn_tmem) {
        score::tc::alloc(smem_u32(&ctl.attn_tmem), oproj::otc::kCols);
        score::tc::relinquish();
        score::tc::fence_before();
        asm volatile("bar.arrive 13, %0;" ::"n"(kConsumerThreads + 32) : "memory");
        asm volatile("bar.sync 12, %0;" ::"n"(kConsumerThreads + 32) : "memory");
        score::tc::fence_after();
        score::tc::dealloc(ctl.attn_tmem, oproj::otc::kCols);
      }
    } else {
      // CP4: this CTA's call counter in the peer-exchange region (one increment per CP4 call),
      // published as the epoch.
      if (warp == kConsumerWarps + 3 && lane == 0 && ctl.cp4) {
        uint64_t *word = cp4::call_word(p, cta);
        const uint64_t e = *word + 1ull;
        *word = e;
        *reinterpret_cast<volatile uint64_t *>(&ctl.px_epoch) = e;
      }
      // CP4: the exchange-region pages this CTA will store to (the QI finishers: every rank's; list
      // senders: their head owner's) or poll (the owners' TOPK CTAs: its own) are touched now (a
      // control word; its value is not used), so their translations are warm by then.
      if (warp == kConsumerWarps + 2 && ctl.cp4) {
        if (lane < kWorld && (cta == kQiFinisher || cta == kKiFinisher))
          cp4::touch(p.tp_peer[lane] + p.tp_px_offset);
        else if (lane == 0 && (cta < kCp4Selectors || is_topk_cta(cta)))
          cp4::touch(p.tp_peer[cta < kCp4Selectors ? (cta & 3) : p.tp_rank] + p.tp_px_offset);
        // (direct calls: every SCORE CTA stores page scores into every rank's region)
        if (lane >= 4 && lane < 4 + kWorld && n.score && cp4_direct(ctl.kv))
          cp4::touch(cp4::payload(p, lane - 4) + cp4::kScores);
      }
      if (warp == kConsumerWarps + 3) {
        // FINAL CTAs: the post-attention norm gamma into L2 early (read after the mailbox poll).
        if (cta >= kFinalCtaBase && cta < kFinalCtaBase + kTokens && lane == 0)
          prefetch_l2(p.post_norm, kHidden * 2);
        // TOPK CTAs: the row's page table into L2 (staged after this CTA's SCORE, before the
        // selection).
        if (is_topk_cta(cta) && lane == 0) {
          // (bulk prefetches take 16 B aligned ranges: the table row's start rounded down)
          const int row = topk_row_of(cta), b = row / kRows;
          const uintptr_t a = reinterpret_cast<uintptr_t>(p.kv_indices + b * p.kv_table_stride);
          const uint32_t bytes =
              (uint32_t(visible_pages(ctl.kv[b], row % kRows)) * 4u + uint32_t(a & 15u)) & ~15u;
          if (bytes)
            prefetch_l2(reinterpret_cast<const void *>(a & ~uintptr_t(15)), bytes);
        }
      }
      // CP4: parts 1 (warp 10) and 2 (warp 11) of the QI staging (warp 9 waits for both before its
      // first MMA).
      if (ctl.cp4 && n.score && score::use_tc(sw))
        cp4_qi_helper<kDiag>(p, dl, ctl, scratch, warp - (kConsumerWarps + 1), lane,
                             n.proj == 0                   ? nullptr
                             : n.score >= kQiLateGateItems ? &ctl.proj_done
                                                           : &ctl.item0_done);
    }
    return;
  }
  setmaxnreg_consumer();
  // (The mailbox generation of this call is in ctl.stage since entry.)

  // ---- PROJ + QKFIN ----
  if (n.proj) {
    const int seg = proj_seg(cta);
    uint32_t sfw[4][2][2];
    // This CTA's K segment of the activation image (kTokens x 2 KB + scales), after the two fold
    // buffers.
    constexpr uint32_t kXqStage = 17408, kSegGroups = kTileK / 32; // 64 K32 groups per segment
    // Token rows of the staged payload are padded by 32 bytes: the eight tokens of a warp's
    // B-fragment load then start in different bank groups (a 2048-byte stride would put them all on
    // the same eight banks).
    constexpr uint32_t kXqRow = kSegGroups * 32 + 32, kXqScales = kXqStage + kTokens * kXqRow;
    static_assert(kXqStage >= proj::kFold + 2 * kConsumerWarps * kTileRows * kTokens * 4 &&
                      kXqScales + kTokens * kSegGroups <= kScratchBytes,
                  "activation staging fits the scratch after the fold buffers");
    // The activation segment straight from the NORM CTAs' tagged records: each warp polls only the
    // 2 blocks (8 K32 groups) x kTokens tokens x 11 records of its own K slice into its own part of
    // the staging and starts its GEMV at once (the first cross-warp dependency is the split-K
    // fold).
    {
      constexpr int kRecs = kTokens * 2 * arena::kORecsPerBlock; // 176 per warp and request
      constexpr int kPer = (kRecs + 31) / 32;                    // 6 per request
      uint32_t pending = 0u;
#pragma unroll
      for (int k = 0; k < kPer; ++k)
        if (lane + k * 32 < kRecs)
          pending |= 1u << k;
      uint4 r[kPer];
      auto issue = [&]() {
#pragma unroll
        for (int k = 0; k < kPer; ++k)
          if (pending & (1u << k)) {
            const int i = lane + k * 32;
            const int blk = i / arena::kORecsPerBlock, j = i % arena::kORecsPerBlock;
            const int t = blk >> 1, sb = 2 * warp + (blk & 1);
            r[k] = ld_rec(
                p.arena + arena::kXqRec +
                ((size_t(t) * arena::kXqBlocks + seg * 16 + sb) * arena::kORecsPerBlock + j) * 16);
          }
      };
      // (No back-off before the first poll round: it would delay the earliest activation hand-offs,
      // which short calls wait on.)
      issue();
      // The weight scales right behind the first poll round (issued in front of it, their round
      // trips held the poll's back; issued after it, they would wait behind the GEMV start).
#pragma unroll
      for (int i = 0; i < 4; ++i)
        if (i < n.proj)
          proj::load_weight_scales(p.proj_sf, kHidden, proj_tile(cta, i),
                                   seg * (kTileK / 128) + 2 * warp, lane, sfw[i]);
      while (true) {
#pragma unroll
        for (int k = 0; k < kPer; ++k) {
          if (!(pending & (1u << k)) || r[k].w != uint32_t(epoch))
            continue;
          pending &= ~(1u << k);
          const int i = lane + k * 32;
          const int blk = i / arena::kORecsPerBlock, j = i % arena::kORecsPerBlock;
          const int t = blk >> 1, sb = 2 * warp + (blk & 1);
          const uint32_t words[3] = {r[k].x, r[k].y, r[k].z};
#pragma unroll
          for (int q = 0; q < 3; ++q) {
            const int wd = 3 * j + q;
            uint32_t *dst =
                wd < 32
                    ? reinterpret_cast<uint32_t *>(scratch + kXqStage + t * kXqRow + sb * 128 +
                                                   4 * wd)
                    : reinterpret_cast<uint32_t *>(scratch + kXqScales + t * kSegGroups + 4 * sb);
            *dst = words[q];
          }
        }
        if (!__any_sync(0xffffffffu, pending != 0u))
          break; // warp-uniform rounds (no divergent spin)
        dl.check(p, 0x08u, pending, epoch);
        issue();
      }
      __syncwarp();
      if (lane == 0)
        atomicAdd(&ctl.xq_staged, 1u);
    }
    proj::BFragH frag[kBatch]; // token block b = request b
#pragma unroll
    for (int b = 0; b < kBatch; ++b) {
      proj::BFrag raw;
      proj::smem_bfrag(scratch + kXqStage, scratch + kXqScales, kSegGroups, kXqRow,
                       warp * kGroupsPerWarp, lane, raw, kRows * b);
      proj::unpack_bfrag(raw, frag[b]);
    }
    float *fold = reinterpret_cast<float *>(scratch + proj::kFold);
    // Item i's fold and its partials as tagged records (polled by the head finishers).
    auto finish_item = [&](int i, const float(&run)[kBatch][4]) {
      const int tile = proj_tile(cta, i);
      // Two fold buffers: item i+1 may start writing before every reader of item i is done.
      const float v = proj::fold_tile(fold + (i & 1) * (kConsumerWarps * kTileRows * kTokens), run,
                                      tid, warp, lane);
      if (tid < kTileRows * kTokens) {
        const int idx = (tid % kTokens) * kTileRows + tid / kTokens;
        st_rec64(proj::part_rec(p, tile, seg) + size_t(idx) * 8, __float_as_uint(v),
                 uint32_t(epoch));
      }
      if (i == 0 && tid == 0) // (after fold_tile's barrier)
        *reinterpret_cast<volatile uint32_t *>(&ctl.item0_done) = 1u;
    };
    auto scales_of = [&](int i, uint32_t(&w)[2][2]) {
#pragma unroll
      for (int k = 0; k < 4; ++k)
        if (k == i) {
          w[0][0] = sfw[k][0][0];
          w[0][1] = sfw[k][0][1];
          w[1][0] = sfw[k][1][0];
          w[1][1] = sfw[k][1][1];
        }
    };
    // One item per pass, item 0 (the indexer tiles) first. A pass per item keeps PROJ to the
    // single-tile GEMV code: the two-tile interleave hid HMMA latency but its extra copy of the
    // unrolled GEMV cost more in cold instruction fetch (PROJ runs once per call) than it saved.
    // Without SCORE pages (no indexer critical path) a four-item CTA, whose item 0 is an indexer
    // tile, takes it last: its last Q tile (heads 14 / 15, the latest Q heads) lands one item
    // earlier. Item k of the processing order is item_at(k); fold buffers still alternate.
    const bool late0 = n.proj == 4 && total_score_pages(kv) == 0;
    auto item_at = [&](int k) { return late0 ? (k + 1) & 3 : k; };
#pragma unroll 1
    for (int k = 0; k < n.proj; ++k) {
      const int i = item_at(k);
      const uint32_t slot = ring_acquire<kDiag>(p, dl, ring, uint32_t(i));
      uint32_t w[2][2];
      scales_of(i, w);
      float run[kBatch][4];
      proj::tile_gemv_h<kBatch>(slot, w, frag, warp, lane, run);
      ring_release(ring, uint32_t(i), lane);
      finish_item(i, run);
    }
  }
  if (tid == 0)
    ctl.proj_done = 1u;

  // ---- head finishers: Q heads (h, h + 8) of request b on CTA 128 + 8 b + h; QI / KI / K / V
  // (every request) on the next four CTAs; before SCORE (these CTAs score their late pages
  // afterwards) ----
  if (is_finish_cta(cta))
    head_finish<kDiag>(p, dl, fin_stage_mem, cta, uint32_t(epoch), tid,
                       ctl.cp4 ? cp4_epoch<kDiag>(p, dl, ctl) : 0ull);

  // ---- SCORE ----
  // Every CTA with SCORE items scores on the tensor core (kTcMinItems = 1): the HMMA SCORE paths
  // are not compiled into this instance (dead code there only enlarged the kernel).
  static_assert(score::kTcMinItems == 1, "every SCORE range takes the tensor-core path");
  if (n.score) {
    // CP4 first: its SCORE code directly follows PROJ's in the binary.
    if (ctl.cp4)
      score_tc_cp4<kDiag>(p, dl, ring, ctl, scratch, epoch, tid, warp, lane, p.arena, p.tp_rank);
    else
      score_tc<kDiag>(p, dl, ring, ctl, scratch, epoch, tid, warp, lane);
  }
  if (tid == 0)
    ctl.score_done = 1u; // (score_tc ends with a consumer barrier: every item was consumed)
  // ---- TOPK ----
  // The row's page table is staged in ring slot 0 while SCORE finishes elsewhere: every ring item
  // of a TOPK CTA (PROJ tiles, KI pages) has been consumed by the time it selects. Short SCORE
  // ranges (at most two KI items per SCORE CTA on average): row R's selection also runs on
  // attention CTA 16 (R % 8) + 8 + R / 8 right after its own SCORE, while the dedicated TOPK CTA (a
  // head finisher) may still finish its heads. Both store the identical TopK records and
  // kv_block_indexes (an exact, deterministic selection of the same records), so the earlier copy
  // releases the row's K/V loads. The duplicate stages the page table in the scratch above the
  // selection's (the attention CTA's ring slots still hold its terminal items); nothing counts
  // these records. CP4: CTA c < kCp4Selectors sends the local top-15 of (row c / 4, index head c %
  // 4) to the head's owner rank (topk_row's CP4 form); the owner's TOPK CTA of the row merges the
  // four ranks' lists (score::cp4_merge_row).
  const bool cp4 = ctl.cp4 != 0u;
  // (direct CP4 calls, cp4_direct: no local lists; the SCORE CTAs stored every page score for its
  // head's owner)
  const bool cp4_local = cp4 && cta < kCp4Selectors && !cp4_direct(ctl.kv);
  const bool topk_main = is_topk_cta(cta);
  const bool topk_dup = is_attn_cta(cta) && (cta & 14) == 8 && total_score_pages(kv) > 0 &&
                        total_score_pages(kv) <= kDupMaxPages && !cp4;
  if (topk_main || topk_dup || cp4_local) {
    const int row = cp4_local   ? cta >> 2
                    : topk_main ? topk_row_of(cta)
                                : (cta >> 4) + kRows * (cta & 1),
              b = row / kRows, r = row % kRows;
    static_assert(kMaxPages * 4 <= kSlotBytes, "one row's page table fits a ring slot");
    static_assert(
        score::kQiTile + kBatch * score::kQiTileBytes <= kDupTable &&
            kDupTable + (kDupMaxPages + 2) * 4 + 16 <= kScratchBytes,
        "the duplicate's page table fits the scratch above SCORE's partials and query tiles");
    // The row's page table into ring slot 0 (one bulk copy, landing while the selection polls the
    // score records; topk_row waits for it only before the physical-page lookups). CP4 lists need
    // none.
    const int *kv_table =
        cp4_local
            ? nullptr
            : score::stage_table_bulk(topk_main ? ring_mem : scratch + kDupTable,
                                      p.kv_indices + b * p.kv_table_stride,
                                      visible_pages(ctl.kv[b], r), smem_u32(&ctl.xq_bar), tid);
    // The selection polls the row's tagged score records directly (no counter); the
    // barrier orders every earlier read of the scratch the selection reuses.
    consumer_sync();
    if (!cp4) {
      score::topk_row(p, scratch, kv_table, smem_u32(&ctl.xq_bar), row, r, ctl.kv[b],
                      uint32_t(epoch), tid);
    } else if (!cp4_local) {
      // (the parameters the merge needs as values: a generic reference reads them at global
      // latency)
      if (cp4_direct(ctl.kv)) {
        // (the owner CTAs score no pages in CP4 calls: the selection's code is warmed while the
        // page scores stream in)
        score::cp4_owner_warm<kDiag>(p, dl, scratch, r, ctl.kv[b], cp4_epoch<kDiag>(p, dl, ctl));
        score::cp4_owner_row<kDiag>(p, dl, scratch, kv_table, smem_u32(&ctl.xq_bar), row, r,
                                    ctl.kv[b], uint32_t(epoch), cp4_epoch<kDiag>(p, dl, ctl),
                                    cp4::payload(p, p.tp_rank), p.arena, p.kv_block_indexes);
      } else
        score::cp4_merge_row<kDiag>(p, dl, scratch, kv_table, smem_u32(&ctl.xq_bar), row, r,
                                    ctl.kv[b], uint32_t(epoch), cp4_epoch<kDiag>(p, dl, ctl),
                                    cp4::payload(p, p.tp_rank), p.arena, p.kv_block_indexes);
    } else {
      score::topk_row_cp4<kDiag>(p, dl, scratch, kv_table, smem_u32(&ctl.xq_bar), row, r, ctl.kv[b],
                                 uint32_t(epoch), tid, cta & 3, cp4_epoch<kDiag>(p, dl, ctl));
    }
  }

  // ---- ATTN + COMBINE ----
  uint32_t sfa_pre[kWoTilesPerCta][8]; // OPROJ's Wo scales of warps 0..3 (loaded ahead of COMBINE)
  if (n.kv) {
    const int r = cta / kTopK, split = cta % kTopK;
    // Split (r, slot) of request h on warps 4 h .. 4 h + 3, both requests at once (the terminal K/V
    // items i_kv + h). The barrier orders every earlier scratch read (PROJ fold, SCORE, TOPK page
    // table) before the halves' staging; warp 0 allocates the halves' tensor memory in front of it
    // (S^T on the tensor core; it waits for the SCORE allocation to be freed).
    consumer_sync();
    // Warp 9's ATTN allocation is published.
    asm volatile("bar.sync 13, %0;" ::"n"(kConsumerThreads + 32) : "memory");
    score::tc::fence_after();
    const uint32_t tmem = ctl.attn_tmem;
    const int h = warp >> 2, hw = warp & 3, ht = tid & (4 * 32 - 1), row = h * kRows + r;
    uint8_t *hs = scratch + h * attn::kHalfBytes;
    // Q of this row as the half's B tile (warp 0 of the half; the split's barrier publishes it).
    if (hw == 0) {
      uint2 q0[4], q1[4];
      const uint8_t *recs = p.arena + arena::kQRec + size_t(row) * kHeads * (kHeadDim / 8) * 16;
      score::poll_query_frag2<kDiag>(p, dl, recs, recs + 8 * (kHeadDim / 8) * 16, uint32_t(epoch),
                                     lane, q0, q1);
      attn::stage_q_tile(smem_u32(hs + attn::kHalfQ), q0, q1, lane);
    }
    const uint32_t slot = ring_acquire<kDiag>(p, dl, ring, i_kv() + uint32_t(h));
    const attn::KvInfo info = ctl.kv_info[h];
    if (info.logical >= 0)
      attn::split_compute_half_tc<kDiag>(p, dl, hs, slot, info, row, split, tmem,
                                         smem_u32(&ctl.attn_bar[h]), ht, hw, lane, h,
                                         uint32_t(epoch));
    else
      attn::split_empty_half(p, row, split, ht, uint32_t(epoch));
    score::tc::fence_before();
    // (OPROJ reuses the tensor memory and arrives on named barrier 12 after its read-back.)
    consumer_sync(); // both splits done: COMBINE reuses the staging, the K/V slots are free
    // OPROJ's Wo scales (warps 0..3) issued now: their L2 round trip runs under COMBINE instead of
    // in front of the O-record poll.
    if (warp < 4)
      oproj::otc::load_sfa(p.wo_sf, cta, lane, sfa_pre);
    // COMBINE: split CTA s merges head s of row r of both requests at once.
    attn::combine_pair<kDiag>(p, dl, scratch, r, split, uint32_t(epoch), tid);
  }

  // ---- OPROJ ----
  // On the tensor core (oproj::otc): the three Wo tiles go from their ring slots into tensor memory
  // (the A operand, both K halves of a row side by side) while the COMBINE CTAs' tagged O records
  // are polled into the B image in the first consumed K/V slot (the O scales into the scratch); the
  // UE8M0 scales of both go to tensor memory too (the ATTN allocation, freed by warp 9 after the
  // read-back).
  if (n.wo) {
    consumer_sync(); // COMBINE's scratch is free again (and ATTN's tensor-memory reads are done)
    score::tc::fence_after();
    const uint32_t tmem = ctl.attn_tmem;
    const uint32_t lanes = tmem + (uint32_t(32 * (warp & 3)) << 16); // this warp's lane quarter
    // The O image goes to the slot of the first K/V item (consumed by ATTN): a terminal slot
    // nothing refills.
    const uint32_t image = ring.slot(i_kv());
    uint8_t *oscale = scratch + oproj::kScale; // u8 [kTokens][64]: the O scales, token-major
    // Each warp polls only the kTokens rows x 2 heads x 11 O records of heads 2w, 2w + 1 and stages
    // them at once.
    {
      constexpr int kRecs = kTokens * 2 * arena::kORecsPerBlock;
      constexpr int kPer = (kRecs + 31) / 32;
      uint32_t pending = 0u;
#pragma unroll
      for (int k = 0; k < kPer; ++k)
        if (lane + k * 32 < kRecs)
          pending |= 1u << k;
      uint4 r[kPer];
      auto issue = [&]() {
#pragma unroll
        for (int k = 0; k < kPer; ++k)
          if (pending & (1u << k)) {
            const int i = lane + k * 32;
            const int blk = i / arena::kORecsPerBlock, j = i % arena::kORecsPerBlock;
            const int t = blk >> 1, h = 2 * warp + (blk & 1);
            r[k] = ld_rec(p.arena + arena::kORec +
                          ((size_t(t) * kHeads + h) * arena::kORecsPerBlock + j) * 16);
          }
      };
      // Ahead of the poll (the O records land well after this CTA's own COMBINE): the Wo scales
      // (warps 0..3, every lane quarter) and the A operand (warps of lane quarters 0..2: tile warp
      // % 4, K chunks of half warp / 4) into tensor memory, with no poll registers live.
      {
        if ((warp & 3) < kWoTilesPerCta)
          oproj::otc::st_a(lanes, ring_acquire<kDiag>(p, dl, ring, i_wo() + uint32_t(warp & 3)),
                           warp >> 2, lane);
        if (warp < 4)
          oproj::otc::st_sfa(lanes, sfa_pre);
      }
      issue();
      while (true) {
#pragma unroll
        for (int k = 0; k < kPer; ++k) {
          if (!(pending & (1u << k)) || r[k].w != uint32_t(epoch))
            continue;
          pending &= ~(1u << k);
          const int i = lane + k * 32;
          const int blk = i / arena::kORecsPerBlock, j = i % arena::kORecsPerBlock;
          const int t = blk >> 1, h = 2 * warp + (blk & 1);
          const uint32_t words[3] = {r[k].x, r[k].y, r[k].z};
#pragma unroll
          for (int q = 0; q < 3; ++q) {
            const int wd = 3 * j + q;
            if (wd < 32)
              asm volatile("st.shared.u32 [%0], %1;" ::"r"(oproj::otc::image_word(image, t, h, wd)),
                           "r"(words[q])
                           : "memory");
            else
              *reinterpret_cast<uint32_t *>(oscale + t * (kAttnK / 32) + 4 * h) = words[q];
          }
        }
        if (!__any_sync(0xffffffffu, pending != 0u))
          break; // warp-uniform rounds
        dl.check(p, 0x40u, pending, epoch);
        issue();
      }
      fence_proxy_async_shared(); // the image words are read by tcgen05.mma (async proxy) after the
                                  // barriers below
      score::tc::wait_st();       // this warp's A / scale columns are written
      score::tc::fence_before();
    }
    consumer_sync(); // the O image, the O scales and the A operand are complete
    if (warp < 4) {
      oproj::otc::st_sfb(lanes, oscale, lane);
      score::tc::wait_st();
      score::tc::fence_before();
      asm volatile("bar.sync 15, 128;" ::: "memory"); // warps 0..3: every operand is in place
      score::tc::fence_after();
      const uint32_t bar = smem_u32(&ctl.oproj_bar);
      if (warp == 0)
        oproj::otc::issue(tmem, image, bar);
      if (warp < kWoTilesPerCta) {
        mbar_wait<kDiag>(p, dl, 0xa10u, bar, 0u);
        score::tc::fence_after();
        oproj::otc::read_back(tmem, scratch + oproj::kOut, warp, lane);
      }
      score::tc::fence_before();
    }
    asm volatile("bar.arrive 12, %0;" ::"n"(kConsumerThreads + 32)
                 : "memory"); // warp 9 frees the tensor memory
    consumer_sync();          // the staged outputs are complete
    oproj::publish_staged(p, scratch, cta, ctl.stage, tid);
    consumer_sync();
  }

  // ---- FINAL ----
  if (cta >= kFinalCtaBase && cta < kFinalCtaBase + kTokens) {
    consumer_sync();
    // warp / lane re-read from %tid.x here: a register copy kept from kernel entry would be spilled
    // across the OPs.
    const int fwarp = int(thread_index()) >> 5, flane = int(thread_index()) & 31;
    oproj::final_token<kDiag>(p, dl, scratch, cta - kFinalCtaBase, ctl.stage[0], tid, fwarp, flane);
  }
}

} // namespace mega_attention_b1_2::MEGA_ATTENTION_NS
