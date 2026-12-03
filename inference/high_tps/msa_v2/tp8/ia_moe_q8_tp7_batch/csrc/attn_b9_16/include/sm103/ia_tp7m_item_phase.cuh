#pragma once
// ITEM phase of the layer kernel (ranks 1..7): the transposed token attention items
// (ia_tp7m_item.cuh, CfgTLayer): items (token, segment g < G), G = item_segments(N)
// (ia_tp7m_policy.h); the first kGrid items on CTA = item index, the rest claimed on kCntItemTicket
// (none in this instance: N G <= kGrid); the token's selection records, Q8 records of its ta tail
// heads (the main heads' Q^T rows come from the CTA's own QKFIN local tasks, at G = 1 and G = 2)
// and the request's K8 records are polled for their tags. G > 1: every non-merging item's result
// is a segment record in kPvIn, the last of the token's G arrivals on kCntPvIn merges them into its
// O image (G = 2: arrival by producer thread 32 after the last gather, an empty segment's by
// producer thread 0 with its empty record; record (non-merger) and merge from the staged last-tile
// state by all 12 warps after the roles, seg_record_deferred); G = 1: the item writes its O image
// directly from its staged last-tile state (merge_direct, no segment record; an item without
// tiles: its empty record and its merge by the producer group) and makes the token's one kCntPvIn
// arrival; either way the O image's writer then adds one to kCntOImage word tok /
// kOprojGroupTokens. Every CTA's failed claim arrives on the panel barrier
// (the last one writes the selection ACK). Panels in five slots (the four ring slots and the op
// scratch slot at kExtraPanelOff); the op scratch holds Q^T, P^T, the coefficients, the barriers
// and the plan. TMEM [0, C::kTmEnd) = [0, 448) (four S^T and O^T buffers, the reserved accumulator
// columns). The phase ends with every item barrier invalidated and phase_drain (no item copy in
// flight; an item-less CTA's first OPROJ A pages, issued into the ring at the end, and at G = 1 an
// item CTA's, issued during the merge are tracked by the ring's full barriers).
#include "ia_tp7m_body.cuh"
#include "ia_tp7m_item.cuh"
#include "ia_tp7m_oproj.cuh"

namespace m3ia {
namespace tp7m {

namespace item {
using C = attn::tp7m::CfgTLayer;
static_assert(C::kTmEnd == 448u && C::kTmEnd <= kTmemCols && C::kScratchEnd <= kOpScratchBytes &&
                  kRingSlotBytes >= attn::tp7m::kPanelBytes && kRingSlots >= C::kRingPanels &&
                  tp7m_policy::kOprojGroupTokens % kTokensPerRequest == 0,
              "the layer item fits the CTA's TMEM, op scratch and ring");

// The shared-memory address of Q8 record l (8 dims) of head h in the CTA's first item's Q^T buffer
// (qt_s(0)): the slot producer_loop's Q stage stores record l of head h into; at G <= 2 QKFIN's
// local main-head tasks (ia_tp7m_qkfin.cuh) store the main heads' rows there themselves.
template <class Ctx_> __device__ __forceinline__ uint32_t item_qt_rec(const Ctx_ &c, int h, int l) {
  const attn::tp7m::Smem<C> sm{c.smem, c.ring};
  return sm.qt_s(0) + attn::tp7m::qt_off(h, C::kNCol, l >> 1) + 8u * uint32_t(l & 1);
}

template <class Ctx_> __device__ __forceinline__ attn::tp7m::ItemArgs item_args(const Ctx_ &c) {
  const MegaArgs &am = *c.ix;
  const int n = c.shape.n_tokens, b = c.shape.n_requests;
  attn::tp7m::ItemArgs a{};
  a.n_tokens = n;
  a.heads = kMaxHeads + c.ir->active_heads;
  a.G = c.shape.item_segments();
  a.use = c.use;
  a.c = __fmul_rn(am.softmax_scale, 1.4426950408889634f);
  a.past = c.shape.table->past;
  a.btab = c.shape.block_tables;
  a.bt_pitch = c.shape.table_pitch;
  a.kpool = am.cache;
  a.zero16 = c.arena + arena::kZeroPanel;
  a.seg_cnt = Counter::at(c.arena, b, kCntPvIn).word; // word tok of the kCntPvIn lines
  a.ticket = Counter::at(c.arena, b, kCntItemTicket).word;
  a.req_id = c.shape.table->req_id;
  a.arena_main = c.arena;
  static_assert(tp7m_policy::kNMax <= unit_geom::kPassTokens,
                "one PROJ pass per call in this instance");
  a.proj_main_words = Counter::at(c.arena, b, kCntProjUnit).word;
  a.proj_tail_words = Counter::at(c.tail_arena, b, kCntProjUnit).word;
  a.proj_main_target = counter_target(proj_unit_arrivals(unit_geom::kQkMainKSplits), c.use);
  a.proj_tail_target = counter_target(proj_unit_arrivals(unit_geom::kQkTailKSplits), c.tail_use);
  a.tail_heads = c.ir->active_heads;
  a.arena_tail = c.tail_arena;
  a.pv_main = c.arena;
  a.pv_tail = c.tail_arena;
  a.oimg_cnt = Counter::at(c.arena, b, kCntOImage).word;
  a.panel_barrier = am.panel_barrier;
  a.selection_ack = am.selection_ack;
  a.epoch = c.epoch;
  a.tail_epoch = c.tail_epoch;
  a.head_base = head_base_of_rank(am.rank);
  // K-panel gather by TMA (map 1 of the K pool: box 128 B x 16 rows, 128-B swizzle = the layer's
  // 128-B panel, when encoded for this call's pool; otherwise every entry by the block-wise
  // copies): the parameter's address
  a.ktmap = &am.k_tmap[1];
  a.k_pool_rows = am.k_pool_rows < int64_t(0x7fffffef) ? int(am.k_pool_rows) : 0x7fffffef;
  a.use_tma = (am.k_tmap_valid & 2u) != 0u ? 1 : 0;
  return a;
}
static_assert(kCntPvInLines * kCounterLineWords == kNCap &&
                  pv_in_line(kCounterLineWords) == kCntPvIn + 1 &&
                  arena::kCounterLine == size_t(kCounterLineWords) * 4,
              "the kCntPvIn words of the tokens are consecutive: word tok of line kCntPvIn's base");
static_assert(tp7m_policy::kNMax <= kGrid, "at most one item per CTA: N G <= kGrid for every N of "
                                           "the instance (G > 1 only when N G <= kGrid)");
} // namespace item

// The producer group (warps 8..10) after its PROJ pages: the plan of the CTA's first item
// (ia_tp7m_item.cuh item_preplan); at the start of QKFIN: its first tiles' gathers (item_preissue).
// Other warps: nothing.
template <class Ctx_> __device__ void phase_item_preplan(const Ctx_ &c) {
  using C = item::C;
  if (c.warp < 8 || c.warp >= 11)
    return;
  const attn::tp7m::ItemArgs a = item::item_args(c);
  attn::tp7m::item_preplan<C>(a, attn::tp7m::Smem<C>{c.smem, c.ring}, c.cta, c.tid - 256);
}
template <class Ctx_> __device__ void phase_item_preissue(const Ctx_ &c) {
  using C = item::C;
  if (c.warp < 8 || c.warp >= 11)
    return;
  const attn::tp7m::ItemArgs a = item::item_args(c);
  attn::tp7m::item_preissue<C>(a, attn::tp7m::Smem<C>{c.smem, c.ring}, c.cta, c.tid - 256);
}

// The item's setup at the PROJ -> QKFIN boundary (QKFIN's only shared memory: at G <= 2 the item's
// Q^T rows, q_full), split by role: the consumer threads' part (flag word, Q^T padding rows) and
// the producer threads' part (the item barriers, before named barrier 6, right after the item
// plan, the barriers lying above the plan in op scratch no PROJ unit uses)
template <class Ctx_> __device__ void phase_item_setup_cons(const Ctx_ &c) {
  using C = item::C;
  attn::tp7m::item_setup_cons<C>(c.smem, c.tid);
}
// A consumer warp of an item CTA at G <= 2 (item k on CTA k < N G), after named barrier 7 (the item
// barriers were initialized before the producers' arrival on it) and after its QKFIN local task
// (its token's main-head Q^T rows stored and fenced to the async proxy by every lane,
// ia_tp7m_qkfin.cuh): one arrival of the warp on q_full of the first item's Q^T buffer (count
// kProdThreads + kConsumerWarps at G <= 2, item_bar_count), which the issuer waits before the
// item's first QK.
template <class Ctx_> __device__ void phase_item_qfull_arrive(const Ctx_ &c) {
  using C = item::C;
  if (c.shape.item_segments() > 2 || c.cta >= c.shape.n_tokens * c.shape.item_segments())
    return;
  const attn::tp7m::Smem<C> sm{c.smem, c.ring};
  __syncwarp();
  if (c.lane == 0)
    mbar_arrive(sm.bar(attn::tp7m::kBQFull + 0));
}
template <class Ctx_> __device__ void phase_item_setup_bars(const Ctx_ &c) {
  using C = item::C;
  const attn::tp7m::ItemArgs a = item::item_args(c);
  attn::tp7m::item_setup_bars<C>(a, c.smem, c.tid - kConsumerThreads);
}
// ITEM: every role starts when its warps finished their QKFIN tasks (no CTA barrier between the
// phases: QKFIN uses no TMEM, and no shared memory except at G <= 2 the item's own Q^T rows,
// ordered by the consumer warps' q_full arrivals; the item barriers were initialized before QKFIN;
// the pre-issued gathers are waited by the producer's own cp.async group accounting before their
// signal). Returns, on the producer warps of an item-less CTA (and, at G = 1, of an item CTA:
// issued during the O-image merge), the A pages of its first OPROJ unit issued into the ring at the
// end of the phase (0 on a CTA with an item at G = 2, which issues them in phase_oproj ahead of the
// gate): the OPROJ phase continues from them. The item-less CTAs' OPROJ L2 stream needs at least
// this many of them (phase_item's kOprojL2MinIdle).
constexpr int kOprojL2MinIdleItem = 8;
// Pages of its own first OPROJ unit an item CTA puts into L2 when there is no L2 stream (B = 9):
// the ring's depth, the pages its first ring copies take, plus the page of the unit's first in-pass
// A refill (kRingSlots + 1 = 5: that refill reads L2 instead of HBM) (weights only; a function of N
// only, numerics-neutral).
constexpr int kOprojOwnL2Pages = kRingSlots + 1;
// the G = 1 item CTA's first OPROJ A pages issued at the end of ITEM: 2 (the unit's remaining
// first-ring pages are issued by produce_unit ahead of the gate, its path for prefetched <
// unit_prefetch)
constexpr int kItemOprojPfG1 = 2;
static_assert(kItemOprojPfG1 <= kRingSlots, "at most the ring's slots");
template <class Ctx_> __device__ int phase_item(const Ctx_ &c, UnitState &u) {
  using C = item::C;
  const attn::tp7m::ItemArgs a = item::item_args(c);
  // The first kOprojL2Issuers CTAs without an item (cta >= N G): the A pages of the OPROJ units
  // placed on item CTAs into L2 (DefaultPlacement: units u < u_end below), round-robin over the
  // issuers, page-major (every unit's first pages before the later ones). Few issuers keep the
  // prefetch a trickle beside the items' K gathers (weights only; a prefetch has no effect on any
  // value). The second part also covers the units on the item-less CTAs (kh = 0, tiles 0 .. k1 - 1)
  // past their first kRingSlots pages, which those CTAs' rings take during ITEM
  // (oproj_prefetch_first).
  if (c.tid == kBlock - 1) {
    // 12 issuers (about 1.7 - 2.1 MB of weights per issuer at B10 .. B16)
    constexpr int kOprojL2Issuers = 12;
    const int n_items = c.shape.n_tokens * a.G;
    // the units on item CTAs (ia_tp7m_oproj_plan.h DefaultPlacement): the kh = 0 tiles k1 .. 55 and
    // the 56 kh = 1 tiles; streamed the kh = 1 units first (whose per-tile ready flag each kh = 0
    // unit waits), then the kh = 0 ones
    const int n_idle = kGrid - n_items, k1 = tp7m_oproj::DefaultPlacement::k1_of(c.shape.n_tokens);
    const int u_end = 2 * tp7m_oproj::kTiles - k1;
    const int n_iss = n_idle < kOprojL2Issuers ? n_idle : kOprojL2Issuers;
    // (only with at least kOprojL2MinIdle item-less CTAs: with fewer (B = 9: N G = 144) the items
    // cover the grid; numerics-neutral, a function of N only)
    constexpr int kOprojL2MinIdle = kOprojL2MinIdleItem;
    if (n_idle >= kOprojL2MinIdle && n_iss > 0 && c.cta >= n_items && c.cta < n_items + n_iss) {
      const tp7m_oproj::OprojArgs oa =
          tp7m_oproj::oproj_args(*c.ix, c.shape.n_tokens, c.shape.n_requests, c.epoch, c.use);
      // the first kRingSlots pages of every unit first (they enter the unit's ring at the start of
      // OPROJ), each unit's as one bulk prefetch (a unit's pages are contiguous), then the rest of
      // every unit, also one prefetch per unit; in the second part also the pages past the ring's
      // first kRingSlots of the kh = 0 units on the item-less CTAs (tiles 0 .. k1 - 1: their
      // first pages enter their own rings during ITEM, the later ones are otherwise read from HBM
      // after the O-image gate)
      const int u_all = u_end + k1;
#pragma unroll 1
      for (int part = 0; part < 2; ++part)
#pragma unroll 1
        for (int un = c.cta - n_items; un < (part == 0 ? u_end : u_all); un += n_iss) {
          const tp7m_oproj::OprojUnit ou =
              un < tp7m_oproj::kTiles ? tp7m_oproj::OprojUnit{0, un, 1}
              // (the 56 kh = 1 units first)
              : un < u_end ? tp7m_oproj::OprojUnit{0, k1 + (un - tp7m_oproj::kTiles), 0}
                           : tp7m_oproj::OprojUnit{0, un - u_end, 0};
          const int np = tp7m_oproj::unit_pages(ou, oa.rank).npages,
                    p0 = part == 0 ? 0 : kRingSlots,
                    p1 = part == 0 ? (np < kRingSlots ? np : kRingSlots) : np;
          if (p1 > p0)
            prefetch_l2_bulk(tp7m_oproj::unit_a_pages(oa, ou) + size_t(p0) * unit_geom::kPageBytes,
                             uint32_t(p1 - p0) * unit_geom::kPageBytes);
        }
    }
  }
  attn::tp7m::item_cta<C>(a, c.smem, c.ring, c.tmem, c.cta, c.tid);
  // Without the item-less CTAs' L2 stream (fewer than kOprojL2MinIdle of them, B = 9), each item
  // CTA puts the A pages of its own first OPROJ unit into L2, so that the ring copies after the
  // O-image gate read L2. Only the unit's first kOprojOwnL2Pages = 5 pages (the ones its ring takes
  // at the start of OPROJ and its first in-pass refill's page), except a kh = 0 unit of long-split
  // tiles, which prefetches all its 11 pages (7 CTAs); the whole unit is not streamed from HBM
  // during the G = 2 hand-off that follows (records, poll, merge, O-image stores and release), and
  // the unit's later pages arrive in time from HBM through the ring refills. Issued by producer
  // thread 0 (warp 8) once the producer group's item loop returned (every panel gather of the item
  // issued; the last tiles' QK / softmax / PV / merge still run), not by the issuer warp after the
  // item's last PV: the weight reads then overlap the item's compute tail rather than the deferred
  // segment merge and its record loads. Weights of this call only (no value depends on it); a
  // function of N, the CTA's unit and the rank only.
  if (c.tid == 256 && c.cta < a.n_tokens * a.G && kGrid - a.n_tokens * a.G < kOprojL2MinIdleItem) {
    const tp7m_oproj::OprojArgs oa =
        tp7m_oproj::oproj_args(*c.ix, c.shape.n_tokens, c.shape.n_requests, c.epoch, c.use);
    const auto units =
        tp7m_oproj::cta_units(c.shape.n_tokens, c.cta, tp7m_oproj::DefaultPlacement{});
    const int p = units.first();
    if (units.valid(p)) {
      const tp7m_oproj::OprojUnit ou = tp7m_oproj::unit_at_position(p);
      const int np = tp7m_oproj::unit_pages(ou, oa.rank).npages;
      // a kh = 0 unit of long-split tiles (11 pages, the longest): every page
      const bool own0 = ou.kh == 0 && tp7m_oproj::oproj_kh0_long(ou.tile, oa.rank);
      prefetch_l2_bulk(tp7m_oproj::unit_a_pages(oa, ou),
                       uint32_t(own0 || np < kOprojOwnL2Pages ? np : kOprojOwnL2Pages) *
                           unit_geom::kPageBytes);
    }
  }
  int oproj_pf = 0;
  // G = 1 item CTA: the epilogue split by role (below)
  const bool g1_item = a.G == 1 && c.cta < a.n_tokens * a.G;
  if (c.warp >= kConsumerWarps) {
    // the issuer warp returns once the last PV's commit completed (no MMA reads a panel any more),
    // the producer group once its copies landed and were signaled; the ring slots are then free for
    // the unit engine's A pages (ring protocol: the empty barriers of the earlier unit phase);
    // nothing else is issued into the ring before OPROJ
    producer_sync();
    // a CTA without an item issues its first OPROJ unit's A pages now (it is idle until the O-image
    // gate); a CTA with an item issues them during its O-image merge below at G = 1, otherwise in
    // phase_oproj (ahead of the gate there), so that no weight stream competes with its own still
    // running gathers
    if (c.cta >= a.n_tokens * a.G) {
      const tp7m_oproj::OprojArgs oa =
          tp7m_oproj::oproj_args(*c.ix, c.shape.n_tokens, c.shape.n_requests, c.epoch, c.use);
      oproj_pf = tp7m_oproj::oproj_prefetch_first(oa, u.prod, c.cta, kRingSlots);
    }
  }
  if (g1_item) {
    // G = 1 item CTA, the epilogue split by role, with no CTA barrier before the O-image release:
    //   producer warps (8..11): right after producer_sync (the issuer's drain: every MMA that read
    //     a panel completed; every generic panel write was fenced by its writer before its
    //     panel_full arrival) the A pages of the CTA's first OPROJ unit into the ring
    //     (kItemOprojPfG1 above; neither WG0 nor WG1 touches the ring), not after a CTA
    //     barrier with the consumer warps;
    //   consumer warps (0..7): bar.sync 1 (every consumer warp's role ended: WG1's staging and flag
    //     words), then merge_direct with its O-image release after a consumer-thread barrier
    //     (item_merge_direct_cons).
    // The CTA barrier below (before the item barriers' invalidation) then joins both roles.
    if (c.warp >= kConsumerWarps) {
      const tp7m_oproj::OprojArgs oa =
          tp7m_oproj::oproj_args(*c.ix, c.shape.n_tokens, c.shape.n_requests, c.epoch, c.use);
      oproj_pf = tp7m_oproj::oproj_prefetch_first(oa, u.prod, c.cta, kItemOprojPfG1);
    } else {
      consumer_sync();
      attn::tp7m::item_merge_direct_cons<C>(a, c.smem, c.tid);
    }
    __syncthreads();
    if (c.tid < attn::tp7m::kBCount &&
        attn::tp7m::item_bar_count<C>(c.tid, true) != 0u) // thread i: barrier i
      mbar_inval(smem_u32(c.smem + C::kItemBarOff) + 8u * uint32_t(c.tid));
    phase_drain();
    return oproj_pf;
  }
  // every role ended (WG1 recorded the item's pending O-image merge): the merge on all 12 warps (a
  // G = 1 item CTA returned above; here G = 2 item CTAs and the item-less CTAs)
  __syncthreads();
  attn::tp7m::item_merge_deferred<C>(a, c.smem, c.tid);
  // every thread passed its last operation on the item barriers: invalidate them before the op
  // scratch is repurposed
  __syncthreads();
  if (c.tid < attn::tp7m::kBCount &&
      attn::tp7m::item_bar_count<C>(c.tid, true) != 0u) // thread i: barrier i
    mbar_inval(smem_u32(c.smem + C::kItemBarOff) + 8u * uint32_t(c.tid));
  phase_drain();
  return oproj_pf;
}

} // namespace tp7m
} // namespace m3ia
