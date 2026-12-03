#pragma once
// ITEM phase of the layer kernel (ranks 1..7): the transposed token attention items
// (ia_tp7m_item.cuh, CfgTLayer): items (token, segment g < G), G = item_segments(N)
// (ia_tp7m_policy.h); item k < kGrid on CTA kGrid - 1 - item_shift(N) - item_offset(G, k)
// (ia_tp7m_policy.h static_item_cta / static_item_of_cta: all N G items of every call of the
// instance), any further item claimed on kCntItemTicket; the token's selection records, Q8 records
// of its 16 + ta heads and the request's K8 records are polled for their tags; every item's result
// is a segment record in kPvIn (self-validating 16-B records: the BF16 values in one slot, the lse
// in a separate slot; segment 0 keeps its BF16 result in a shared memory stash instead) and one
// relaxed arrival on kCntPvIn; the item of the token's segment 0 polls the other segments' records
// (every item is static, tp7m_policy::static_items_fit: the item it waits for runs on another CTA
// from ITEM's start), writes the token's O image and adds one to kCntOImage word tok /
// kOprojGroupTokens; every CTA fails one claim; its selection ACK arrival on the panel barrier
// follows ITEM (OPROJ's start, ia_tp7m_oproj_phase.cuh selection_ack_arrive; the last arrival
// writes the selection ACK). Panels in six slots (C::kPanelSlots: the four ring slots and two 32 KB
// panels in the op scratch, Smem::panel_s); the op scratch also holds Q^T, P^T, the coefficients
// and the barriers; the static item's plan lies above the unit engine's scratch (C::kPlanOff). TMEM
// [0, 256). The phase ends with every item barrier invalidated, after every tcgen05.commit of the
// phase was observed (the last panel_empty / q_empty phases: producer_loop's end); the drain of its
// cp.async copies is the caller's (the ITEM -> OPROJ phase_boundary).
#include "ia_tp7m_body.cuh"
#include "ia_tp7m_item.cuh"
#include "ia_tp7m_oproj.cuh"

namespace m3ia {
namespace tp7m {

namespace item {
using C = attn::tp7m::CfgTLayer;
static_assert(C::kPanelSlots == 6 && C::kNQ == 1 && C::kNB == 2 && attn::tp7m::kBCount == 30 &&
                  attn::tp7m::item_bar_count(attn::tp7m::kBCoefFull + 1) == 1 &&
                  attn::tp7m::item_bar_count(attn::tp7m::kBPanelFull) == 3 &&
                  attn::tp7m::item_bar_count(attn::tp7m::kBPanelEmpty + 4) ==
                      attn::tp7m::kPanelEmptyLayerArrivals &&
                  attn::tp7m::kPanelEmptyLayerArrivals == 8 &&
                  attn::tp7m::item_bar_count(attn::tp7m::kBQFull) == 96 &&
                  attn::tp7m::item_bar_count(attn::tp7m::kBQFullWg1) == 256 &&
                  attn::tp7m::item_bar_count(attn::tp7m::kBSFree + 1) == 4 &&
                  attn::tp7m::item_bar_count(attn::tp7m::kBPFull) == 4 &&
                  attn::tp7m::item_bar_count(attn::tp7m::kBOFull + 1) == 2 &&
                  attn::tp7m::item_bar_count(attn::tp7m::kBOFree) == 4 &&
                  attn::tp7m::item_bar_count(attn::tp7m::kBLFull + 1) == 4 &&
                  attn::tp7m::item_bar_count(attn::tp7m::kBSFull + 1) ==
                      attn::tp7m::kSFullLayerArrivals,
              "the layer's per-thread item barrier counts (item_bar_count; panel_empty 8 arrivals, "
              "o_full 2)");
static_assert(attn::tp7m::live_cols_path<C>(),
              "the layer item runs the live-column path (kPanelEmptyLayerArrivals)");
static_assert(tp7m_policy::static_items_fit(), "the segment-0 merger polls the records of items "
                                               "that every call places statically on other CTAs");
static_assert(C::kTmEnd <= kTmemCols && C::kScratchEnd <= kOpScratchBytes &&
                  kRingSlotBytes >= attn::tp7m::kPanelBytes && kRingSlots == C::kRingPanels &&
                  C::kXPanelOff % 1024u == 0 && C::kXPanelEnd <= C::kPlanOff &&
                  tp7m_policy::kOprojGroupTokens % kTokensPerRequest == 0,
              "the layer item fits the CTA's TMEM, op scratch and ring");

template <class Ctx_> __device__ __forceinline__ attn::tp7m::ItemArgs item_args(const Ctx_ &c) {
  const MegaArgs &am = *c.ix;
  const int n = c.shape.n_tokens, b = c.shape.n_requests;
  attn::tp7m::ItemArgs a{};
  a.n_tokens = n;
  a.n_req = b;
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
  a.arena_tail = c.tail_arena;
  a.pv_main = c.arena;
  a.pv_tail = c.tail_arena;
  a.oimg_cnt = Counter::at(c.arena, b, kCntOImage).word;
  a.panel_barrier = am.panel_barrier;
  a.selection_ack = am.selection_ack;
  a.epoch = c.epoch;
  a.tail_epoch = c.tail_epoch;
  a.head_base = head_base_of_rank(am.rank);
  return a;
}
static_assert(kCntPvInLines * kCounterLineWords == kNCap &&
                  pv_in_line(kCounterLineWords) == kCntPvIn + 1 &&
                  arena::kCounterLine == size_t(kCounterLineWords) * 4,
              "the kCntPvIn words of the tokens are consecutive: word tok of line kCntPvIn's base");
} // namespace item

// QKFIN, warps 8..10 (the ITEM producer group, pt = tid - 256): ITEM's setup (barriers, Q^T rows:
// phase_item_plan below; ITEM's producer gathers every tile of the static item); the static item's
// selection plan (flags, block ids, block row addresses: plan_selection) was made by the same warps
// at the end of PROJ (phase_item_preplan). The split QKFIN -> ITEM boundary (ia_tp7m_body.cuh
// phase_boundary_item_split: these warps fence and bar.arrive on named barrier kBarQkfinItem, every
// other warp bar.syncs there) orders the setup before every ITEM role.
static_assert(item::C::kQtOff + uint32_t(item::C::kNQ) * item::C::kQtBytes <=
                      attn::unit::kCBarOff &&
                  item::C::kBarOff + item::C::kBarBytes <= attn::unit::kCBarOff,
              "ITEM's Q^T and barriers (set up in QKFIN) lie below PROJ's compact barriers "
              "(invalidated before the PROJ -> QKFIN arrival)");
static_assert(item::C::kXPanelOff + attn::tp7m::kSegStashBytes <= attn::unit::kCBarOff,
              "the merger's FP32 stash (panel slot 4) lies below OPROJ's compact barriers, which "
              "are initialized after ITEM's end");
static_assert(item::C::kScratchEnd <= attn::unit::kCBarOff,
              "ITEM's op scratch lies below the compact barriers (OPROJ's set is initialized at "
              "ITEM's end, phase_item)");
static_assert(item::C::kPlanOff >= unit_geom::kScratchEnd && item::C::kPlanOff >= 28928u &&
                  item::C::kPlanEnd <= kOpScratchBytes && item::C::kXPanelEnd <= item::C::kPlanOff,
              "the layer item's plan lies above the unit engine's op scratch (PROJ), NORM's and "
              "the item's op scratch panel, "
              "inside the op scratch: made at the end of PROJ, read in QKFIN and ITEM; OWNER's "
              "producer slab reuses it after ITEM");
// The end of PROJ, warps 8..10 (the ITEM producer group, pt = tid - 256), once their PROJ pages and
// B stages are issued and before their side of the split PROJ -> QKFIN boundary: the selection plan
// of the CTA's static item into the item's plan region above the unit engine's op scratch
// (plan_selection). The other warps do not wait for it.
template <class Ctx_> __device__ void phase_item_preplan(const Ctx_ &c) {
  using C = item::C;
  const attn::tp7m::ItemArgs a = item::item_args(c);
  const int item =
      tp7m_policy::static_item_of_cta(a.n_tokens, c.cta); // the CTA's static item (producer_loop's)
  if (item < 0)
    return;
  const int unit = item / a.G, req = unit / attn::tp7m::kTokPerReq, pt = c.tid - kConsumerThreads;
  const attn::tp7m::Smem<C> sm{c.smem, c.ring};
  (void)attn::tp7m::plan_selection<C>(a, sm, unit, req, pt);
}

template <class Ctx_> __device__ void phase_item_plan(const Ctx_ &c) {
  using C = item::C;
  const attn::tp7m::ItemArgs a = item::item_args(c);
  // ITEM's setup on the producer group of every CTA: the item barriers one per thread (fenced by
  // each initializer), the Q^T padding rows zero (the valid rows are written by the item's Q8
  // record stores alone), the async proxy fence. ITEM's op scratch is free in QKFIN (the plan
  // bytes are not touched), and the split QKFIN -> ITEM boundary (named barrier kBarQkfinItem:
  // this group's bar.arrive releases these stores, every other warp's bar.sync acquires them)
  // orders all of it before every ITEM role.
  const int pt = c.tid - kConsumerThreads;
  const attn::tp7m::Smem<C> sm{c.smem, c.ring};
  if (pt < attn::tp7m::kBCount) {
    mbar_init(sm.bar(pt), attn::tp7m::item_bar_count(pt));
    mbar_fence_init();
  }
  // the layer item's rows of its heads at most (kLayerHeadsMax = 20: the ABI's four tail heads
  // included)
  const int nvalid = attn::tp7m::kLayerHeadsMax;
  for (int q = 0; q < C::kNQ; ++q) {
    uint8_t *qt = c.smem + C::kQtOff + uint32_t(q) * C::kQtBytes;
    for (int idx = pt; idx < C::kNCol * 16; idx += attn::tp7m::kProdThreads) {
      const int row = idx >> 4, c16 = idx & 15;
      const bool pad = row >= nvalid || row >= a.heads;
      // only the padding rows: the valid rows (h < heads) are written by ITEM's Q8 record stores
      // alone (every record of every valid head), so each Q^T byte has one writer and ITEM's
      // producer needs no barrier between this setup and its record stores
      if (!pad)
        continue;
      *reinterpret_cast<uint4 *>(qt + attn::tp7m::qt_off(row, C::kNCol, c16)) =
          make_uint4(0u, 0u, 0u, 0u);
    }
  }
  attn::fence_proxy_async_smem();
}

template <class Ctx_> __device__ void phase_item(const Ctx_ &c) {
  using C = item::C;
  const attn::tp7m::ItemArgs a = item::item_args(c);
  // the item barriers and the Q^T rows were set up in QKFIN (phase_item_plan, ordered by the QKFIN
  // -> ITEM boundary)
  attn::tp7m::item_cta<C>(a, c.smem, c.ring, c.tmem, c.cta, kGrid, c.tid);
  // On a CTA whose static item is a token's merger (segment 0) and that holds a group-0 OPROJ unit,
  // the QK issuer warp, done once it saw the item's end marker (after the item's last QK) while
  // WG0 / WG1 end the last tile and merge, bulk-prefetches the unit's kRingSlots = 4 ring pages
  // into L2 (lanes 0 .. 3: one cp.async.bulk.prefetch.L2 each, no cache hint): pages
  // kh0 .. kh0 + 3 of its tile for a K-half-1 unit (CTAs 56 .. 111, item CTAs at every N: 28 of
  // them hold mergers), pages 0 .. 3 of its tile for a K-half-0 unit (CTAs 0 .. 55 that hold a
  // merger: B 6 .. 8). Such a unit issues these pages into its ring only after the merge and the
  // O-image release, so on the call's last mergers right at the O-image gate, and then finds them
  // in L2 (its later pages are the item-free CTAs' prefetch, oproj_prefetch_item_kh1). A segment-1
  // item's unit issues the same pages itself right after the item (its records), during the
  // mergers' last tiles and well before the gate, so its CTA prefetches nothing (a prefetch there
  // would only move the same bytes a few hundred ns earlier into the mergers' tail). The same rule
  // at every N of the instance; this call's weight pages only (the pages the unit loads in this
  // call), no store, no wait, no arrival; nothing waits for a prefetch.
  if (c.warp == kBlock / 32 - 1 && c.lane < int(kRingSlots)) {
    const int n = c.shape.n_tokens;
    const int sitem = tp7m_policy::static_item_of_cta(n, c.cta);
    const int p = tp7m_oproj::DefaultPlacement::group0_position(n, c.cta);
    if (sitem >= 0 && sitem % tp7m_policy::item_segments(n) == 0 && p >= 0) {
      // group0_position: K-half-1 unit of tile p (p < kTiles, pages kh0 ..), K-half-0 unit of tile
      // p - kTiles (pages 0 ..)
      const bool kh1 = p < tp7m_oproj::kTiles;
      const int tile = kh1 ? p : p - tp7m_oproj::kTiles;
      const int pg0 = kh1 ? tp7m_oproj::kOprojKh0Pages : 0;
      prefetch_l2_bulk(c.ix->wo_unit_pages +
                           unit_geom::table_page_off(tile, pg0 + c.lane, unit_geom::kWoPages),
                       unit_geom::kPageBytes);
    }
  }
  static_assert(int(kRingSlots) == 4 && tp7m_oproj::kOprojKh0Pages >= int(kRingSlots) &&
                    unit_geom::kWoPages - tp7m_oproj::kOprojKh0Pages >= int(kRingSlots),
                "both K halves of a unit have at least kRingSlots ring pages");
  // every thread passed its last operation on the item barriers: invalidate them before the op
  // scratch is repurposed
  __syncthreads();
  if (c.tid < attn::tp7m::kBCount) // one barrier per thread
    mbar_inval(smem_u32(c.smem + C::kBarOff) + 8u * uint32_t(c.tid));
  // OPROJ's compact barriers (attn::unit::kCBarOff, inside the second op scratch panel,
  // C::kXPanelOff + 32 KB ..): their initialization at ITEM's end, by threads 0 .. 11 (the PROJ set
  // was invalidated by threads 0 .. 11 before their PROJ -> QKFIN arrival, ia_tp7m_body.cuh); every
  // tcgen05 operation of the item on that panel completed before the CTA barrier above
  // (producer_loop's end waits every slot's last panel_empty commit), its copies landed before
  // their panel_full (cp.async.wait_group), and the ITEM -> OPROJ phase boundary (CTA barrier)
  // orders the initialization before OPROJ's first use
  if (c.tid < int(3u * attn::unit::kCStages))
    compact_bar_init_one(smem_u32(c.smem) + attn::unit::kBStageOff, c.tid);
  // no phase_drain here: the caller's ITEM -> OPROJ phase_boundary starts with the same drain
  // (cp.async wait and the async-proxy fence) before its CTA barrier, the next operation of every
  // thread (ia_tp7m_body.cuh)
}

} // namespace tp7m
} // namespace m3ia
