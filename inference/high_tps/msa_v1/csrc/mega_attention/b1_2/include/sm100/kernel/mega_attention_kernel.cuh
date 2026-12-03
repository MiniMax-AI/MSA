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
  volatile uint32_t score_done; // consumer -> producer: PROJ tiles and SCORE items consumed (very
                                // short ranges: Wo may stream)
  uint32_t xq_staged; // consumer warps whose activation slice is staged (gates the copies of the
                      // later PROJ tiles)
  attn::KvInfo kv_info[kBatch];
  ScoreWork
      score; // this CTA's SCORE segments (kept in shared memory: the producer has few registers)
  uint64_t xq_bar;                    // TOPK: the row's page table landed in ring slot 0
  uint32_t norm_tag;                  // NORM: this call's epoch tag for the activation records
  int ki_pages[kMaxScorePagesPerCta]; // physical KI pages of this CTA's SCORE range
  uint32_t item0_done; // PROJ item 0 folded and its partials stored (gates the QI pre-poll)
  // CP4, the context-parallel indexer mode: this call's exchange epoch (0 until producer warp 11
  // publishes it) and whether the call scores CP4.
  uint64_t px_epoch;
  uint32_t cp4;
  // CP4 SCORE on the tensor cores: item buffers complete (consumers -> MMA issuer warp 9) and item
  // MMAs complete (issuer -> consumers); the tensor-memory base address written by tcgen05.alloc.
  uint64_t cp_a_full[3];
  uint64_t cp_d_full[3];
  uint32_t tmem_base;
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
// QI prefetch hand-off (256 consumers + producer warp 9): the consumer warps arrive on named
// barrier 7 at the start of SCORE (every warp is past PROJ: the QI staging of the scratch is free),
// warp 9 (QI polled ahead, in registers) waits there, stages the fragments and arrives on named
// barrier 8, where the consumers wait before reading them. The QI prefetch serves every SCORE range
// (long ranges too: their first items wait for QI as well).
constexpr int kQiLateGateItems =
    8; // SCORE items from which the QI pre-poll waits for the whole PROJ
__device__ __forceinline__ void qi_start_arrive() {
  asm volatile("bar.arrive 7, %0;" ::"n"(kConsumerThreads + 32) : "memory");
}
__device__ __forceinline__ void qi_start_sync() {
  asm volatile("bar.sync 7, %0;" ::"n"(kConsumerThreads + 32) : "memory");
}
__device__ __forceinline__ void qi_ready_arrive() {
  asm volatile("bar.arrive 8, %0;" ::"n"(kConsumerThreads + 32) : "memory");
}
__device__ __forceinline__ void qi_ready_sync() {
  asm volatile("bar.sync 8, %0;" ::"n"(kConsumerThreads + 32) : "memory");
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
  // CP4: local page i is page ps i + po of the request (head-sharded: ps = 1, po = 0).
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
  // prioritize: with indexer work, keep only item 0 in flight until it lands (all CTAs together:
  // 4.7 MB) so the QI / KI tiles of the critical path come first. Without it, everything at once.
  // Only the indexer-tile CTAs (item 0 = a QI / KI tile) hold their later tiles: the Q / K / V
  // tiles of the other CTAs (the Q heads ATTN waits for) are issued with their item 0.
  if (n.proj && total_score_pages(kv) > 0 && proj_tile(cta, 0) >= kProjTiles - 16)
    mbar_wait<kDiag>(p, dl, 0x700u, ring.full_bar(0), 0u);
  // The remaining projection tiles (SCORE cannot start before this CTA's PROJ ends), then the KI
  // pages of its one segment in order (the gated ones wait for KiReady when they come). The later
  // tiles go to L2 now and into the ring once this CTA's activation slice is staged: a CTA's own
  // outstanding tile copies would delay the responses to its record polls (the activation, item 0's
  // GEMV, the QI / KI partials, the head finishers); from L2 they land during item 0's GEMV.
  for (int i = 1; i < n.proj; ++i)
    tma_prefetch_3d(&p.tm_proj, 0, proj_tile(cta, i) * kTileRows, seg * (kTileK / 128), policy);
  if (n.proj > 1) {
    while (*reinterpret_cast<volatile uint32_t *>(&ctl.xq_staged) < uint32_t(kConsumerWarps)) {
      dl.check(p, 0x702u, ctl.xq_staged, epoch);
      __nanosleep(32);
    }
  }
  for (int i = 1; i < n.proj; ++i)
    tma_load_3d(ring.slot(uint32_t(i)), &p.tm_proj, 0, proj_tile(cta, i) * kTileRows,
                seg * (kTileK / 128), ring.full_bar(uint32_t(i)), policy);
  // A CTA with SCORE items issues its KI pages once its own projection tiles have landed (its own
  // copies: no cross-CTA wait). The KI pages then land in the HBM gap before QI instead of sharing
  // HBM with the projection weights every CTA's PROJ (and so QI) waits for; SCORE reads them only
  // after QI.
  if (n.score > 0 && n.proj > 1)
    mbar_wait<kDiag>(p, dl, 0x703u, ring.full_bar(uint32_t(n.proj - 1)), 0u);
  if (n.score) {
    const ScoreSeg g = sw.seg[0];         // (one request: one segment)
    const int gate = new_row_page(kv[0]); // first page with this call's rows
    for (int first = g.begin; first < g.end; first += kKiPagesPerItem)
      issue_ki(gate, first, min(kKiPagesPerItem, g.end - first), g.local + (first - g.begin));
  }
  if (n.wo) {
    // Wo is needed last. Without indexer work (rows of <= 16 pages: no SCORE / TOPK hand-offs to
    // disturb) it streams as soon as this CTA's projection tiles have landed (HBM idles during the
    // PROJ GEMVs; no KI item exists, so the last PROJ full barrier is still in phase 0). Otherwise
    // it waits until the projection tiles are consumed, keeping 12.6 MB off HBM while the
    // latency-bound QI / SCORE hand-offs start.
    if (n.proj && total_score_pages(kv) == 0)
      mbar_wait<kDiag>(p, dl, 0x701u, ring.full_bar(uint32_t(n.proj - 1)), 0u);
    else
      // When the call ranks at most one history page per SCORE CTA, the 12.6 MB stream waits until
      // this CTA's SCORE items are consumed too (it would hold back the QI / SCORE / Q-finisher
      // record polls); otherwise it streams after PROJ (with more pages, ATTN's pre-converted Wo
      // tile 0 needs it earlier). Every KI item is issued above.
      while ((n.score <= 2 && total_score_pages(kv) <= kScoreCtas ? ctl.score_done
                                                                  : ctl.proj_done) == 0u)
        __nanosleep(64);
  }
  if (n.wo) {
    // The UE8M0 scales of this CTA's Wo rows into L2 now; OPROJ loads them before its O-record
    // poll.
    const int block_bytes = (kAttnK / 128) * 512;
    const int b0 = (cta * kWoTilesPerCta * kTileRows) >> 7,
              b1 = ((cta + 1) * kWoTilesPerCta * kTileRows - 1) >> 7;
    prefetch_l2(p.wo_sf + size_t(b0) * block_bytes, block_bytes);
    if (b1 != b0)
      prefetch_l2(p.wo_sf + size_t(b1) * block_bytes, block_bytes);
  }
  // When the stream goes behind PROJ (more than one history page per SCORE CTA), only Wo tile 0
  // (staged before ATTN) streams here; tiles 1 and 2 (first read by OPROJ) go once the K/V page has
  // landed: two thirds of the stream off the SCORE items, the TopK hand-off and the page load. The
  // K/V item is then issued ahead of them (its slot was released by a consumed PROJ / KI item).
  const bool wo_split = n.wo && n.kv && total_score_pages(kv) > 0 &&
                        !(n.score <= 2 && total_score_pages(kv) <= kScoreCtas);
  const uint32_t i_wo = item, i_kv = item + uint32_t(n.wo);
  auto issue_wo = [&](int t0, int t1) {
    for (int t = t0; t < t1; ++t) {
      const int tile = cta * kWoTilesPerCta + t;
      const uint32_t it = i_wo + uint32_t(t);
      const uint32_t slot = ring_reserve<kDiag>(p, dl, ring, it);
      ring_expect(ring, it, kSlotBytes);
      tma_load_3d(slot, &p.tm_wo, 0, tile * kTileRows, 0, ring.full_bar(it), policy);
    }
  };
  // Longer SCORE ranges: Wo tile 0 not before this CTA's last KI item has landed (issued earlier:
  // the Wo tile would share HBM with the KI pages SCORE reads; it is needed only for ATTN's f16
  // image after TOPK).
  if (n.wo && n.score > 2)
    mbar_wait<kDiag>(p, dl, 0x705u, ring.full_bar(i_wo - 1u), Ring::phase(i_wo - 1u));
  issue_wo(0, wo_split ? 1 : n.wo);
  item = i_kv;
  // One terminal K/V item per request, in request order (the consumers take them in that order).
  for (int b = 0; b < (n.kv ? kBatch : 0); ++b, ++item) {
    const int r = cta / kTopK, split = cta % kTopK, row = b * kRows + r;
    int logical = kv_logical[b], physical = kv_physical[b];
    if (!kv_static[b]) {
      // The TopK record carries the physical page: no dependent page-table load here.
      const uint8_t *rec = score::topk_record(p, row, split);
      uint4 v = ld_rec(rec);
      while (v.w != uint32_t(epoch)) {
        dl.check(p, 0x400u + uint32_t(cta), v.w, epoch);
        v = ld_rec(rec);
      }
      logical = int(v.x);
      physical = int(v.y);
    }
    const uint32_t slot = ring_reserve<kDiag>(p, dl, ring, item);
    ctl.kv_info[b].logical = logical;
    ctl.kv_info[b].valid = logical >= 0 ? score::valid_tokens(kv[b], r, logical) : 0;
    if (logical < 0) {
      ring_fill_empty(ring, item);
    } else {
      if (logical >= new_row_page(kv[b])) {
        Counter::at(p.arena, arena::kCntKvReady).spin<kDiag>(p, dl, 0x500u, 2ull * epoch);
        fence_proxy_async_global();
      }
      ring_expect(ring, item, kKvBytes);
      tma_load_3d(slot + kKvKData, &p.tm_k, 0, 0, physical, ring.full_bar(item), policy);
      bulk_g2s(slot + kKvKScale, p.k_scale + int64_t(physical) * p.k_scale_stride, kPageScaleBytes,
               ring.full_bar(item), policy);
      bulk_g2s(slot + kKvVData, p.v_data + int64_t(physical) * p.v_data_stride, kPageDataBytes,
               ring.full_bar(item), policy);
      bulk_g2s(slot + kKvVScale, p.v_scale + int64_t(physical) * p.v_scale_stride, kPageScaleBytes,
               ring.full_bar(item), policy);
    }
  }
  if (wo_split) {
    // The K/V page landed: Wo tiles 1 and 2 no longer compete with the TopK hand-off and the page
    // load.
    mbar_wait<kDiag>(p, dl, 0x704u, ring.full_bar(i_kv), Ring::phase(i_kv));
    issue_wo(1, n.wo);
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
  const int cta = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

  // The producer thread owns the ring barriers and issues PROJ item 0 right away: neither depends
  // on the epoch or on kv, so the first weight tile is in flight before the CTA-wide barrier.
  if (tid == kConsumerThreads) {
    mbar_init(smem_u32(&ctl.xq_bar), 1);
    ring_init(ctl.bars, true); // fences every barrier initialized above
    prefetch_tensormap(&p.tm_proj);
    prefetch_tensormap(&p.tm_wo);
    prefetch_tensormap(&p.tm_ki);
    prefetch_tensormap(&p.tm_k);
    Deadline<kDiag> d0;
    d0.start(p);
    produce_first<kDiag>(p, d0, make_ring(ring_mem, ctl.bars), proj_items(cta), cta,
                         norm_ordinal(cta) < 0);
  }
  uint64_t *epoch_word = nullptr;
  uint64_t epoch_next = 0ull;
  int kv_in[kBatch];
  if (tid == 0) {
    epoch_word = reinterpret_cast<uint64_t *>(p.arena + arena::kEpochs) + cta;
    epoch_next = *epoch_word + 1ull;
#pragma unroll
    for (int b = 0; b < kBatch; ++b)
      kv_in[b] = __ldg(p.kv_len + b);
  }
  // ---- NORM (48 CTAs; independent of the epoch and of kv, overlaps their loads) ----
  if (norm_ordinal(cta) >= 0 && tid < kConsumerThreads) {
    const int c = norm_ordinal(cta);
    proj::norm_slice(p, scratch, c % kTokens, c / kTokens, tid, warp, lane, &ctl.norm_tag,
                     uint32_t(epoch_next));
  }
  if (tid == 0) {
    *epoch_word = epoch_next;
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
  const ItemCounts n = item_counts(sw, cta);
  // A CTA without SCORE pages publishes nothing for TOPK, which polls the rows' tagged score
  // records directly (no counter).

  const uint32_t i_score = n.proj, i_wo = n.proj + n.score, i_kv = i_wo + n.wo;

  if (warp >= kConsumerWarps) {
    setmaxnreg_producer();
    if (warp == kConsumerWarps) {
      // NORM CTAs: PROJ item 0 now that this CTA's activation records are stored (reserved and
      // expected by produce_first, prefetched into L2 there).
      if (norm_ordinal(cta) >= 0 && n.proj && lane == 0)
        tma_load_3d(ring.slot(0), &p.tm_proj, 0, proj_tile(cta, 0) * kTileRows,
                    proj_seg(cta) * (kTileK / 128), ring.full_bar(0), l2_evict_first());
      // The physical KI pages of this CTA's SCORE range, loaded at once by the whole warp so
      // the issuing thread never waits on a page-table load between two page copies.
      if (n.score) {
        // CP4: local page i is page ps i + po of the request.
        const int ps = ctl.cp4 ? kWorld : 1, po = ctl.cp4 ? p.tp_rank : 0;
        const ScoreSeg &g = sw.seg[0]; // (one request: one segment, request 0's table row)
        const int *table = p.indexer_table + po;
        for (int j = lane; j < g.end - g.begin; j += 32)
          ctl.ki_pages[g.local + j] = __ldg(table + ps * (g.begin + j));
      }
      __syncwarp();
      if (lane == 0)
        produce<kDiag>(p, dl, ring, ctl, n, sw, kv, epoch, cta);
    } else if (warp == kConsumerWarps + 1) {
      // Every PROJ partial is a tagged record polled by its head finisher (nothing to release).
      // SCORE CTAs: the QI B fragments polled ahead (during PROJ) and staged at score::kQiStage
      // once the consumers reach SCORE, so SCORE starts without the QI round trip.
      // CP4 calls: this warp issues the SCORE MMAs (the consumers poll the four heads' QI from the
      // exchange region).
      if (__builtin_expect(ctl.cp4 != 0u, 0) && n.score)
        score::score_issuer_cp4<kDiag>(p, dl, sw, scratch, smem_u32(&ctl.tmem_base),
                                       smem_u32(&ctl.cp_a_full[0]), smem_u32(&ctl.cp_d_full[0]),
                                       lane);
      if (n.score && !ctl.cp4) {
        // The QI records exist only after the QI tiles' item 0 of 24 CTAs and the QI finisher: on a
        // PROJ CTA the pre-poll starts once this CTA's own item 0 is folded, keeping ~136 warps'
        // polls of the same 2 KB off L2 and off the SM during the activation hand-off and the
        // item-0 GEMV. Long SCORE ranges (SCORE streams KI pages at the HBM limit right after)
        // start it only once all of this CTA's PROJ items are folded: their SCORE cannot start
        // before that, and QI lands after it.
        if (n.proj) {
          const volatile uint32_t *gate =
              n.score >= kQiLateGateItems ? &ctl.proj_done : &ctl.item0_done;
          while (*gate == 0u) {
            dl.check(p, 0x707u, *gate, epoch);
            __nanosleep(128);
          }
        }
        uint2 q[4];
        score::poll_query_frag_ahead<kDiag>(p, dl, p.arena + arena::kQiRec, uint32_t(epoch), lane,
                                            q);
        qi_start_sync();
        uint2 *qs = reinterpret_cast<uint2 *>(scratch + score::kQiStage);
#pragma unroll
        for (int kc = 0; kc < 4; ++kc)
          qs[kc * 32 + lane] = q[kc];
        qi_ready_arrive();
      }
    } else if (warp == kConsumerWarps + 3) {
      // CP4: this CTA's call counter in the peer-exchange region (one increment per CP4 call),
      // published as the epoch.
      if (lane == 0 && __builtin_expect(ctl.cp4 != 0u, 0)) {
        uint64_t *word = cp4::call_word(p, cta);
        const uint64_t e = *word + 1ull;
        *word = e;
        *reinterpret_cast<volatile uint64_t *>(&ctl.px_epoch) = e;
      }
      // FINAL CTAs: the post-attention norm gamma into L2 early (read after the mailbox poll).
      if (cta >= kFinalCtaBase && cta < kFinalCtaBase + kTokens && lane == 0)
        prefetch_l2(p.post_norm, kHidden * 2);
      // TOPK CTAs: the row's page table into L2 (staged after this CTA's SCORE, before the
      // selection).
      if (cta >= kTopkCtaBase && cta < kTopkCtaBase + kTokens && lane == 0) {
        // (bulk prefetches take 16 B aligned ranges: the table row's start rounded down)
        const int row = cta - kTopkCtaBase, b = row / kRows;
        const uintptr_t a = reinterpret_cast<uintptr_t>(p.kv_indices + b * p.kv_table_stride);
        const uint32_t bytes =
            (uint32_t(visible_pages(kv[b], row % kRows)) * 4u + uint32_t(a & 15u)) & ~15u;
        if (bytes)
          prefetch_l2(reinterpret_cast<const void *>(a & ~uintptr_t(15)), bytes);
      }
    } else if (warp == kConsumerWarps + 2) {
      // CP4: the exchange-region pages this CTA will store to (the QI finisher: every rank's) or
      // poll (its own: QI records, page scores) are touched here (a control word; its value is not
      // used), so their translations are warm by then.
      if (__builtin_expect(ctl.cp4 != 0u, 0)) {
        if (cta == kQiFinisher ? lane < kWorld : lane == 0)
          cp4::touch(p.tp_peer[cta == kQiFinisher ? lane : p.tp_rank] + p.tp_px_offset);
        // (every SCORE CTA stores page scores into every rank's region)
        if (lane >= 4 && lane < 4 + kWorld && n.score)
          cp4::touch(cp4::payload(p, lane - 4) + cp4::kScores);
      }
    }
    return;
  }
  setmaxnreg_consumer();
  // Mailbox generations advance only between launches. Thread 0 issues the loads now and
  // publishes the values to the CTA right before OPROJ / FINAL, hiding their latency.
  int stage_a = 0, stage_b = 0;
  if (tid == 0) {
    if (is_attn_cta(cta)) {
      const int first = cta * kWoTilesPerCta * kTileRows;
      const int last = first + kWoTilesPerCta * kTileRows - 1;
      stage_a = int(oproj::publish_words(p)[first / mailbox::kOutputTileChannels]);
      stage_b = int(oproj::publish_words(p)[last / mailbox::kOutputTileChannels]);
    } else if (cta >= kFinalCtaBase && cta < kFinalCtaBase + kTokens) {
      stage_a = int(oproj::consume_words(p)[(cta - kFinalCtaBase) * mailbox::kOwnersPerToken]);
    }
  }

  // ---- PROJ + QKFIN ----
  if (n.proj) {
    const int seg = proj_seg(cta);
    uint32_t sfw[4][2][2];
#pragma unroll
    for (int i = 0; i < 4; ++i)
      if (i < n.proj)
        proj::load_weight_scales(p.proj_sf, kHidden, proj_tile(cta, i),
                                 seg * (kTileK / 128) + 2 * warp, lane, sfw[i]);
    // This CTA's K segment of the activation image (kTokens x 2 KB + scales), after the two fold
    // buffers.
    constexpr uint32_t kXqStage = 16384, kSegGroups = kTileK / 32; // 64 K32 groups per segment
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
      while (pending) {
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
        if (pending)
          dl.check(p, 0x08u, pending, epoch);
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
    // One item per pass, item 0 (the indexer tiles) first: PROJ keeps to the single-tile GEMV code
    // (it runs once per call, so a second, two-tile copy of the unrolled GEMV costs more in cold
    // instruction fetch than its interleave hides). Without SCORE pages (no indexer critical path)
    // a four-item CTA whose item 0 is an indexer tile takes it last: its last Q tile lands one item
    // earlier. Item k of the processing order is item_at(k); fold buffers still alternate.
    const bool late0 =
        n.proj == 4 && total_score_pages(kv) == 0 && proj_tile(cta, 0) >= kProjTiles - 16;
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

  // ---- SCORE ----
  if (__builtin_expect(ctl.cp4 != 0u, 0) && n.score) {
    // CP4: this rank's local pages for the four index heads (out of line, off the head-sharded
    // SCORE path).
    score::score_cp4<kDiag>(p, dl, ring, sw, scratch, smem_u32(&ctl.tmem_base),
                            smem_u32(&ctl.cp_a_full[0]), smem_u32(&ctl.cp_d_full[0]), kv[0],
                            i_score, cp4_epoch<kDiag>(p, dl, ctl), tid);
  } else if (n.score) {
    // The first item's KI pages are dequantized (QMUL4) and unpacked to f16 while the QI is still
    // in flight; its slot is released at once, so the producer refills it early.
    const int pages0 = min(kKiPagesPerItem, sw.seg[0].end - sw.seg[0].begin);
    score::PageA pa[kKiPagesPerItem];
    qi_start_arrive(); // the QI staging is free: producer warp 9 may stage its fragments
    {
      const uint32_t slot0 = ring_acquire<kDiag>(p, dl, ring, i_score);
#pragma unroll
      for (int j = 0; j < kKiPagesPerItem; ++j)
        if (j < pages0) {
          score::PageFrag f;
          score::load_page_frag(slot0 + j * kKiPageStride, warp * 16, lane, f);
          score::page_a_half(f, lane, pa[j]);
        }
      ring_release(ring, i_score, lane);
    }
    int it = 1;
    // Long ranges (at least two pages per warp after the pre-converted first item): the later items
    // take the pipelined form below, each ring slot released as soon as its fragments are in
    // registers; shorter ranges keep the per-item form.
    const bool whole = sw.pages - pages0 >= 2 * kConsumerWarps;
    // The range's one segment (one request): its QI, polled ahead by producer warp 9 and handed
    // over through shared memory (fragment-major [kc][lane], so the 8-byte accesses are
    // bank-conflict free), then its items, the first one pre-converted above.
    auto segment = [&]() {
      const ScoreSeg g = sw.seg[0]; // registers: the loop below writes shared memory
      uint2 q[4];
      {
        static_assert(kBatch == 1, "the QI prefetch serves the single segment of one request");
        qi_ready_sync();
        const uint2 *qs = reinterpret_cast<const uint2 *>(scratch + score::kQiStage);
#pragma unroll
        for (int kc = 0; kc < 4; ++kc)
          q[kc] = qs[kc * 32 + lane];
      }
      HalfB qh[4];
#pragma unroll
      for (int kc = 0; kc < 4; ++kc)
        qh[kc] = half_b(q[kc].x, q[kc].y);
      const int items = (g.end - g.begin + kKiPagesPerItem - 1) / kKiPagesPerItem;
      const int kv_g = kv[0];
      score::score_item_pre(scratch, pa, g.begin, g.local, pages0, kv_g, qh, warp, lane);
      int k = 1;
      if (whole) {
        // Long ranges: the leading full items without this call's rows pipelined by one stage (the
        // previous item's cross-lane maxima and partial stores interleave with this item's QMUL4 /
        // HMMA), each slot released as soon as its fragments are in registers; the rest released
        // after their fragment loads too.
        const int kp = min((g.end - g.begin) / kKiPagesPerItem,
                           max(0, new_row_page(kv_g) - g.begin) / kKiPagesPerItem);
        if (k < kp) {
          float mp[kKiPagesPerItem][2] = {};
          int local_p = 0;
          bool have_p = false;
#pragma unroll 1
          for (; k < kp; ++k, ++it) {
            const uint32_t slot = ring_acquire<kDiag>(p, dl, ring, i_score + it);
            score::PageFrag f[kKiPagesPerItem];
            score::load_item(slot, warp, lane, f);
            ring_release(ring, i_score + it, lane); // the fragments are in registers
            float mc[kKiPagesPerItem][2];
            score::item_max(f, qh, lane, mc);
            score::item_store(scratch, mp, local_p, have_p, warp, lane);
#pragma unroll
            for (int j = 0; j < kKiPagesPerItem; ++j) {
              mp[j][0] = mc[j][0];
              mp[j][1] = mc[j][1];
            }
            local_p = g.local + k * kKiPagesPerItem;
            have_p = true;
          }
          score::item_store(scratch, mp, local_p, true, warp, lane);
        }
        for (; k < items; ++k, ++it) {
          const int first = g.begin + k * kKiPagesPerItem;
          const int pages = min(kKiPagesPerItem, g.end - first);
          const uint32_t slot = ring_acquire<kDiag>(p, dl, ring, i_score + it);
          score::score_pages_rel(scratch, ring, i_score + it, slot, first,
                                 g.local + k * kKiPagesPerItem, pages, kv_g, qh, warp, lane);
        }
        return;
      }
      for (; k < items; ++k, ++it) {
        const int first = g.begin + k * kKiPagesPerItem;
        const int pages = min(kKiPagesPerItem, g.end - first);
        const uint32_t slot = ring_acquire<kDiag>(p, dl, ring, i_score + it);
        const int local = g.local + k * kKiPagesPerItem;
        score::score_pages(scratch, slot, first, local, pages, kv_g, qh, warp, lane);
        ring_release(ring, i_score + it, lane);
      }
    };
    segment();
    consumer_sync();
    {
      const ScoreSeg g = sw.seg[0];
      score::score_fold(p, scratch, 0, g.begin, g.local, g.end - g.begin, uint32_t(epoch), tid);
    }
    consumer_sync();
  }
  if (tid == 0)
    ctl.score_done = 1u; // (SCORE ends with a consumer barrier: every item was consumed)
  // ---- head finishers: Q heads (h, h + 8) of request b on CTA 128 + 8 b + h; QI / KI / K / V
  // (every request) on the next four CTAs ----
  if (is_finish_cta(cta)) {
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
    proj::FinInputs fin[kBatch]; // tokens warp + 8 k
#pragma unroll
    for (int k = 0; k < kBatch; ++k)
      if (k >= k0 && k < k0 + kc)
        proj::fin_prefetch(p, heads, nh, warp + kRows * k, lane, fin[k]);
    // Every head straight from its tagged partial records (no counter or partial reload).
    proj::qkfin_records<kDiag>(p, dl, heads, nh, fin, k0, kc, uint32_t(epoch), tid,
                               cta == kQiFinisher && ctl.cp4 ? cp4_epoch<kDiag>(p, dl, ctl) : 0ull);
    consumer_sync();
    if (cta == kQiFinisher) {
      // The fence after the CTA barrier pushes the QI records out at once (SCORE polls them).
      if (tid == 0)
        fence_acq_rel_gpu();
    } else if (tid == 0) {
      uint64_t *w[2] = {Counter::at(p.arena, proj::ready_counter(heads[0])).word,
                        Counter::at(p.arena, proj::ready_counter(heads[1])).word};
      release_counters(w, nh);
    }
  }

  // ---- TOPK ----
  if (cta >= kTopkCtaBase && cta < kTopkCtaBase + kTokens) {
    const int row = cta - kTopkCtaBase, b = row / kRows, r = row % kRows;
    // The row's page table, staged in ring slot 0 while SCORE finishes elsewhere: every ring
    // item of a TOPK CTA (PROJ tiles, KI pages) has been consumed by now.
    static_assert(kMaxPages * 4 <= kSlotBytes, "one row's page table fits a ring slot");
    // The row's page table into ring slot 0 (one bulk copy, landing while the selection polls the
    // score records; topk_row waits for it only before the physical-page lookups).
    const int *kv_table =
        score::stage_table_bulk(ring_mem, p.kv_indices + b * p.kv_table_stride,
                                visible_pages(kv[b], r), smem_u32(&ctl.xq_bar), tid);
    // The selection polls the row's tagged score records directly (no counter); the
    // barrier orders every earlier read of the scratch the selection reuses.
    consumer_sync();
    if (__builtin_expect(ctl.cp4 != 0u, 0)) {
      // CP4: the owner's selection over the four ranks' page scores of this row (this rank's index
      // head).
      // (the parameters the selection needs as values: a generic reference reads them at global
      // latency)
      score::cp4_owner_row<kDiag>(p, dl, scratch, kv_table, smem_u32(&ctl.xq_bar), row, r, kv[b],
                                  uint32_t(epoch), cp4_epoch<kDiag>(p, dl, ctl),
                                  cp4::payload(p, p.tp_rank), p.arena, p.kv_block_indexes);
    } else {
      score::topk_row(p, scratch, kv_table, smem_u32(&ctl.xq_bar), row, r, kv[b], uint32_t(epoch),
                      tid);
    }
  }

  // ---- ATTN + COMBINE ----
  if (n.kv) {
    const int r = cta / kTopK, split = cta % kTopK;
    // Two passes of one rolled body (one copy of the merge's code): pass 0 runs the COMBINE merge
    // as a warm-up (one round on the split records as they are, no global stores; its staging is
    // overwritten) while this CTA waits for its Q and K/V page, so the real merge after ATTN (pass
    // 1) runs on warm instruction-cache lines.
#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
      if (pass == 0) {
        consumer_sync(); // every earlier scratch read (SCORE) before the warm-up's staging
      } else {
        // Split (r, slot) of every request in request order: the terminal K/V items i_kv + b.
#pragma unroll 1
        for (int b = 0; b < kBatch; ++b) {
          const int row = b * kRows + r;
          if (b > 0)
            consumer_sync(); // the previous split's scratch (Q staging, P / V images) is free
          // Q of this row: warp 0 polls the finishers' tagged records (heads 0..7 and 8..15) and
          // hands the B fragments to the other warps through shared memory.
          uint2 q0[4], q1[4];
          uint2 *qs = reinterpret_cast<uint2 *>(scratch + attn::kQStage);
          if (warp == 0) {
            const uint8_t *recs =
                p.arena + arena::kQRec + size_t(row) * kHeads * (kHeadDim / 8) * 16;
            score::poll_query_frag<kDiag>(p, dl, recs, uint32_t(epoch), lane, q0);
            score::poll_query_frag<kDiag>(p, dl, recs + 8 * (kHeadDim / 8) * 16, uint32_t(epoch),
                                          lane, q1);
#pragma unroll
            for (int kc = 0; kc < 4; ++kc) {
              qs[kc * 32 + lane] = q0[kc];
              qs[(4 + kc) * 32 + lane] = q1[kc];
            }
          }
          consumer_sync();
          if (warp != 0) {
#pragma unroll
            for (int kc = 0; kc < 4; ++kc) {
              q0[kc] = qs[kc * 32 + lane];
              q1[kc] = qs[(4 + kc) * 32 + lane];
            }
          }
          const uint32_t slot = ring_acquire<kDiag>(p, dl, ring, i_kv + uint32_t(b));
          const attn::KvInfo info = ctl.kv_info[b];
          if (info.logical >= 0)
            attn::split_compute(p, scratch, slot, info, row, split, q0, q1, tid, warp, lane,
                                uint32_t(epoch));
          else
            attn::split_empty(p, row, split, tid, uint32_t(epoch));
        }
        // Wo tile 0 of this warp unpacked to f16 now, while the other splits of this row are still
        // in flight (off the Q / K/V path into ATTN and off the O-image hand-off after COMBINE).
        // Its image goes to the two ring slots after the terminal K/V item (items i_wo - 2 and
        // i_wo - 1: consumed by now and never refilled).
        proj::stage_tile_a_f16(
            ring_acquire<kDiag>(p, dl, ring, i_wo),
            ring.slot(i_kv + 1u + uint32_t(warp >> 2)) + uint32_t(warp & 3) * 8192u, warp, lane);
      }
      // COMBINE: split CTA s merges head s of row r of every request, polling the 16 splits'
      // records.
#pragma unroll 1
      for (int b = 0; b < kBatch; ++b) {
        if (b > 0)
          consumer_sync(); // the previous merge's staging is free
        attn::combine_head<kDiag>(p, dl, scratch, b * kRows + r, split, uint32_t(epoch), tid,
                                  pass != 0);
      }
    }
  }

  // ---- OPROJ ----
  if (n.wo) {
    uint32_t sfw[kWoTilesPerCta][2][2];
#pragma unroll
    for (int t = 0; t < kWoTilesPerCta; ++t)
      proj::load_weight_scales(p.wo_sf, kAttnK, cta * kWoTilesPerCta + t, 2 * warp, lane, sfw[t]);
    if (tid == 0) {
      ctl.stage[0] = stage_a;
      ctl.stage[1] = stage_b;
    }
    // The O image straight from the COMBINE CTAs' tagged records into shared memory (thread i polls
    // records i, i + 256, ...): no OReady counter, fence or bulk copy on this hand-off.
    consumer_sync(); // warp 0's COMBINE scratch is free again
    // Wo tile 0 of this warp, unpacked to f16 in ATTN, in the two ring slots after the terminal K/V
    // item (never refilled; their last items were consumed and released).
    const uint32_t image0 = ring.slot(i_kv + 1u + uint32_t(warp >> 2)) + uint32_t(warp & 3) * 8192u;
    // Tiles 1 and 2 of this warp unpacked to f16 in registers while the O records are in flight:
    // after the hand-off the GEMV unpacks only the activation fragments.
    proj::TileAH ah[kWoTilesPerCta - 1];
#pragma unroll
    for (int t = 1; t < kWoTilesPerCta; ++t)
      proj::tile_a_f16_regs(ring_acquire<kDiag>(p, dl, ring, i_wo + uint32_t(t)), warp, lane,
                            ah[t - 1]);
    // Each warp polls only the kTokens rows x 2 heads x 11 O records of its own K slice (heads 2w,
    // 2w + 1) and starts its GEMV at once; no CTA barrier before the split-K fold.
    {
      constexpr int kRecs = kTokens * 2 * arena::kORecsPerBlock; // 176 per warp and request
      constexpr int kPer = (kRecs + 31) / 32;                    // 6 per request
      uint32_t pending = 0u;
#pragma unroll
      for (int k = 0; k < kPer; ++k)
        if (lane + k * 32 < kRecs)
          pending |= 1u << k;
      uint4 r[kPer];
      while (true) { // warp-uniform rounds
#pragma unroll
        for (int k = 0; k < kPer; ++k)
          if (pending & (1u << k)) {
            const int i = lane + k * 32;
            const int blk = i / arena::kORecsPerBlock, j = i % arena::kORecsPerBlock;
            const int t = blk >> 1, h = 2 * warp + (blk & 1);
            r[k] = ld_rec(p.arena + arena::kORec +
                          ((size_t(t) * kHeads + h) * arena::kORecsPerBlock + j) * 16);
          }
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
            uint32_t *dst =
                wd < 32 ? reinterpret_cast<uint32_t *>(scratch + oproj::kPayload +
                                                       t * oproj::kPayStride + h * 128 + 4 * wd)
                        : reinterpret_cast<uint32_t *>(scratch + oproj::kScale + t * (kAttnK / 32) +
                                                       4 * h);
            *dst = words[q];
          }
        }
        if (!__any_sync(0xffffffffu, pending != 0u))
          break;
        dl.check(p, 0x40u, pending, epoch);
      }
      __syncwarp();
    }
    // The three tiles (all landed long before) in one interleaved pass: three independent HMMA
    // chains per warp instead of one, which hides their latency. The O image's B fragments are
    // unpacked per K32 group inside the pass (this warp's own image part: no barrier).
    {
      float run[kWoTilesPerCta][kBatch][4];
      proj::tiles_gemv_hb_prer<kWoTilesPerCta, kBatch>(image0, ah, sfw, scratch + oproj::kPayload,
                                                       scratch + oproj::kScale, kAttnK / 32,
                                                       oproj::kPayStride, warp, lane, run);
#pragma unroll
      for (int t = 0; t < kWoTilesPerCta; ++t)
        oproj::stage_tile(scratch, t, run[t], warp, lane);
    }
    oproj::publish_tiles(p, scratch, cta, ctl.stage, tid);
    consumer_sync();
    // The shared mailbox: the last OPROJ CTA advances the publish generations.
    if (tid == 0) {
      const uint64_t old = atom_acq_rel_add(Counter::at(p.arena, arena::kCntOprojDone).word, 1ull);
      if (old + 1ull == uint64_t(kAttnCtas) * epoch) {
        uint32_t *words = oproj::publish_words(p);
        for (int t = 0; t < mailbox::kOutputTiles; ++t)
          words[t] = (words[t] + 1u) % uint32_t(mailbox::kGenerations);
      }
    }
  }

  // ---- FINAL ----
  if (cta >= kFinalCtaBase && cta < kFinalCtaBase + kTokens) {
    if (tid == 0)
      ctl.stage[0] = stage_a;
    consumer_sync();
    oproj::final_token<kDiag>(p, dl, scratch, cta - kFinalCtaBase, ctl.stage[0], tid, warp, lane);
  }
}

} // namespace mega_attention_b1_2::MEGA_ATTENTION_NS
