#pragma once
// OPROJ and OWNER phases of the layer kernel: the role split of ia_tp7m_oproj.cuh /
// ia_tp7m_owner.cuh over the CTA.
//   producer warps (8..11): the CTA's OPROJ units (A pages, the O-image gate, the B stages), then
//     the wait on named barrier kBarOprojOwner for the consumers' end of OPROJ, then the producer
//     OWNER worker (slab above the unit staging: op scratch [kScratchEnd, kScratchEnd +
//     kOwnerProdSlabBytes));
//   consumer warps (0..7): first the CTA's selection ACK arrival (thread kLateReleaseTid,
//     selection_ack_arrive below) and, on a CTA below the static items, the L2 prefetch of Wo
//     pages (oproj_prefetch_item_kh1 below), then the CTA's OPROJ units, a consumer barrier, the
//     arrival on kBarOprojOwner, then (thread 0, when the CTA's last unit is a K-half-1 unit) that
//     unit's pair line arrival, then the consumer OWNER worker (slab = the B stages at op scratch
//     offset 0).
// No CTA barrier lies between the two phases: the producers wait for the consumers' arrival
// (phase_oproj), the consumers wait for no producer. What keeps the shared memory of the two
// workers safe:
//   1. consumer slab, op scratch [0, 6,880) (the B stages; 5 tasks at every N): written only after
//      the CTA's last OPROJ unit; every unit ends with a consumer barrier after its TMEM loads and
//      staging reads, and its MMAs completed (acc_full), so program order suffices;
//   2. a CTA without OPROJ units (e.g. CTAs 112..147 when N <= 128): its consumers reach OWNER
//      straight from ITEM. The boundary after ITEM is a CTA barrier at which every thread drained
//      its cp.async copies (phase_drain), so no ITEM write into [0, 6,880) is in flight when OWNER
//      starts;
//   3. producer slab, op scratch [kScratchEnd, kScratchEnd + 2,752): the producers enter OWNER
//      after the consumers' end of OPROJ (kBarOprojOwner); no role touches these bytes in OPROJ
//      either (B stages, compact barriers and staging lie below kScratchEnd, the ring above the op
//      scratch).
// The phase before OPROJ ends with that CTA barrier, so the op scratch and TMEM [0, 304) are free
// at the CTA's first B stage and first MMA (no gate0 condition).
#include "ia_tp7m_body.cuh"
#include "ia_tp7m_oproj.cuh"
#include "ia_tp7m_owner.cuh"

namespace m3ia {
namespace tp7m {

// A CTA without an item reaches OPROJ while the items still run and its consumers wait for the
// O-image gate: they prefetch into L2 (one cp.async.bulk.prefetch.L2 per whole page) the post-ring
// Wo pages of the K-half-1 units placed on item CTAs (group 0: tile t on CTA kTiles + t), i.e. the
// pages kh0 + kRingSlots .. 14 that such a unit can put into its ring only after the O-image gate,
// as its MMAs free the slots (3 pages per tile, kh0 = 8). Its first kRingSlots pages are not
// prefetched: the unit issues them into its ring right after its item, before the gate, and they
// arrive from HBM while the call's last items end, so prefetching them would only add HBM traffic
// beside the items' K gathers (a merger unit's ring pages: its own CTA's prefetch, below).
// Weights of this call only; no store. Start event: the landing of the CTA's own OPROJ unit's
// pre-gate page 1 (its ring full barrier, the phase of consumer ring item cons.item + 1). Every CTA
// that runs this prefetch holds no static item, so its unit is a K-half-0 unit paced by
// produce_unit: page 0 leaves at OPROJ's start, page 1 once page 0 landed (producer warps 8, 10, 11
// wait for page 0's full barrier, warp 9 arrives on page 1 at once), and page 1's phase completes
// once its bytes landed. So the prefetch follows the first wave of ITEM-start HBM traffic (the
// items' first K gathers and these pages) instead of joining it. The wait observes a phase that no
// thread of the CTA can pass before it completes (the slot's next use, page 5, needs the
// consumers' release of page 1); liveness: page 1's copy and its four arrivals depend only on page
// 0's landing (its copy and arrivals are made at OPROJ's start), never on the consumers, which
// wait here.
template <class Ctx_>
__device__ __forceinline__ void oproj_prefetch_item_kh1(const Ctx_ &c, const Consumer &cons) {
  namespace ug = unit_geom;
  const int n = c.shape.n_tokens;
  // static items on CTAs first_item_cta .. kGrid - 1 - item_shift (tp7m_policy::static_item_cta);
  // the idle CTAs used here are the ones below them
  const int first_item_cta = kGrid - tp7m_policy::item_shift(n) - n * tp7m_policy::item_segments(n);
  if (first_item_cta <= 0 || c.cta >= first_item_cta)
    return;
  // the start event: the CTA's own unit's page 1 landed (a CTA below the items holds a group-0
  // K-half-0 unit of at least two pages: CTAs 0 .. kTiles - 1, kh0 >= 2; static_assert below)
  if (tp7m_oproj::DefaultPlacement::group0_position(n, c.cta) >= 0) {
    const uint32_t item = cons.item + 1u;
    mbar_wait(cons.ring.full_s + (item & (kRingSlots - 1)) * 8u, (item >> 2) & 1u);
  }
  // group 0's K-half-1 unit of tile t sits on CTA kTiles + t (DefaultPlacement): an item CTA from
  // tile t0 on
  const int t0 = first_item_cta - tp7m_oproj::kTiles < 0 ? 0 : first_item_cta - tp7m_oproj::kTiles;
  const int pg0 = tp7m_oproj::kOprojKh0Pages + int(kRingSlots); // the unit's first post-ring page
  const int npg = ug::kWoPages - pg0;                   // 3 (kh0 = 8)
  // one cp.async.bulk.prefetch.L2 per whole page (at most kTiles x 3 = 168 per call): page q =
  // (tile t0 + q / npg, page pg0 + q % npg) on CTA q mod first_item_cta, consumer thread q /
  // first_item_cta (after the start event this CTA's bulk-copy engine carries at most its unit's
  // ring pages 2, 3; its B stages wait for the O-image gate)
  const int total = (tp7m_oproj::kTiles - t0) * npg;
  const uint8_t *wo = c.ix->wo_unit_pages;
  const int l0 = c.cta + first_item_cta * c.tid, step = first_item_cta * kConsumerThreads;
#pragma unroll 1
  for (int q = l0; q < total; q += step)
    prefetch_l2_bulk(wo + ug::table_page_off(t0 + q / npg, pg0 + q % npg, ug::kWoPages),
                     ug::kPageBytes);
  // then pages kRingSlots, kRingSlots + 1 of each K-half-0 unit on an item CTA (tile t on CTA
  // t >= first_item_cta; none at B 5), which issues its pages only after its item; the same start
  // event, weights of this call only, no store, nothing waits for a prefetch
  static_assert(tp7m_oproj::kOprojKh0Pages >= int(kRingSlots) + 2,
                "every K-half-0 unit of the instance has pages kRingSlots, kRingSlots + 1");
  const int k0 = first_item_cta < tp7m_oproj::kTiles ? first_item_cta : tp7m_oproj::kTiles;
  const int total0 = (tp7m_oproj::kTiles - k0) * 2;
#pragma unroll 1
  for (int q = l0; q < total0; q += step)
    prefetch_l2_bulk(wo + ug::table_page_off(k0 + q / 2, int(kRingSlots) + q % 2, ug::kWoPages),
                     ug::kPageBytes);
  // the CTA's own K-half-0 unit has no page past its ring's second wave, so none of its pages is
  // prefetched here
  static_assert(tp7m_oproj::kOprojKh0Pages <= 2 * int(kRingSlots),
                "K half 0 has no pages past its second ring wave");
  // The idle CTAs prefetch no ring page of a K-half-1 unit at any N: the merger units issue their
  // ring pages after their item, as every K-half-1 unit does, and a merger CTA's own QK issuer warp
  // bulk-prefetches its unit's kRingSlots ring pages at its item's end, the same rule at every N
  // (ia_tp7m_item_phase.cuh phase_item)
}
static_assert(tp7m_policy::kNMax <= tp7m_policy::kOprojGroupTokens &&
                  tp7m_oproj::DefaultPlacement{}(64, 0, 0, 0) == 0 &&
                  tp7m_oproj::kOprojKh0Pages >= 2 &&
                  unit_geom::kWoPages - tp7m_oproj::kOprojKh0Pages > int(kRingSlots),
              "the CTAs below the items hold group 0's K-half-0 units, whose first two pages "
              "precede the gate; every "
              "K-half-1 unit has post-ring pages");

// The producer OWNER worker starts once the CTA's consumers ended their OPROJ units (named barrier
// kBarOprojOwner: the consumers arrive after their last unit, the producers wait after issuing
// their last page): its record polls (the worker's 2 x 77 RS records, re-polled every round trip)
// then do not share the SM's memory pipeline with the CTA's K-half-0 epilogue (partner record
// polls, bf16 staging, RS record stores) or K-half-1 epilogue (pair records). The worker's records
// come from the seven ranks' K-half-0 units, which end with this CTA's own unit at the earliest
// (CTAs with a K-half-0 unit) or later (the K-half-1 CTAs; a CTA without a unit passes at once and
// then waits for the rank's pair line, every K-half-1 unit's arrival, phase_owner). Liveness: the
// consumers' units need nothing from the producers after their last page and B stage issue (both
// precede this wait), so every consumer arrives.
constexpr int kBarOprojOwner = 9;
// The selection ACK of the CTA (ABI "Selection records, ACK and publication"): one arrival on the
// rank's panel barrier per CTA and call, made by consumer thread kLateReleaseTid at OPROJ's start.
// Every selection read of the CTA precedes it: the reads are ITEM's (the static item's plan at the
// end of PROJ, plan_selection; a claimed item's plan in the producer loop), and the CTA barrier
// after ITEM (phase_boundary) orders them before this thread's fence (cumulativity), which precedes
// the arrival. The arrival that finds kGrid e - 1 releases ACK = e to rank0 (system scope). The
// thread has no role in an OPROJ unit pass before the unit's epilogue (ia_tp7m_body.cuh
// kLateReleaseTid), so the fences' wait for the SM's outstanding memory operations overlaps the
// CTA's OPROJ main loop (or its OWNER gate wait) instead of holding ITEM's end marker. Nothing in
// the call waits for the ACK (rank0's publisher waits for it before the slot's next use, pool >= 3
// layers later), so the later arrival adds no wait.
template <class Ctx_> __device__ __forceinline__ void selection_ack_arrive(const Ctx_ &c) {
  const MegaArgs &am = *c.ix;
  __threadfence();
  const uint32_t before = atomicAdd(am.panel_barrier, 1u);
  if (panel_barrier_last(before, c.epoch) && am.selection_ack != nullptr) {
    fence_acq_rel_gpu(); // every CTA's fenced arrival (their selection reads precede it)
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(am.selection_ack), "r"(c.epoch)
                 : "memory");
  }
}
template <class Ctx_> __device__ void phase_oproj(const Ctx_ &c, UnitState &u) {
  // the compact barriers were initialized at ITEM's end (phase_item)
  compact_phase_begin_preinit(u.bs, u.cs);
  const tp7m_oproj::OprojArgs a =
      tp7m_oproj::oproj_args(*c.ix, c.shape.n_tokens, c.shape.n_requests, c.epoch, c.use);
  const uint32_t s = smem_u32(c.smem);
  if (c.warp >= kConsumerWarps) {
    tp7m_oproj::oproj_produce(a, u.prod, u.bs, s + attn::unit::kBStageOff, c.cta);
    named_sync(kBarOprojOwner, kBlock);
    // OPROJ's compact barriers invalidated by producer warp 9, the only producer warp that
    // operates on them (issue_b's bempty waits, bfull arms), lanes 0 .. 11 one barrier each,
    // after this barrier: it completes only once every consumer thread arrived, which each does
    // after its last operation on them (its pass's waits and arrivals; every B stage's copy landed
    // before the consumers' bfull wait for it), and warp 9's own operations precede its arrival
    // here. OWNER uses none of them.
    if (c.warp == kConsumerWarps + 1 && c.lane < int(3u * attn::unit::kCStages))
      mbar_inval(s + attn::unit::kBStageOff + attn::unit::kCBarOff + 8u * uint32_t(c.lane));
  } else {
    if (c.tid == kLateReleaseTid)
      selection_ack_arrive(c);
    oproj_prefetch_item_kh1(c, u.cons);
    uint32_t *const pair_rel =
        tp7m_oproj::oproj_consume(a, u.cons, u.cs, u.bars, s + attn::unit::kBStageOff,
                                  s + unit_geom::kStagingOff, c.tmem, c.cta, c.tid, c.lane, c.warp);
    // TMEM is released at OPROJ's end (below; OWNER does not use it): all of OPROJ's tcgen05 work
    // is the consumers' (retired by their waits; fenced around this barrier)
    attn::tc_fence_before();
    consumer_sync();
    asm volatile("bar.arrive %0, %1;" ::"n"(kBarOprojOwner), "n"(kBlock) : "memory");
    // the K-half-1 unit's pair line arrival after the OWNER hand-off (oproj_consume), a relaxed
    // reduction: it follows every consumer thread's pair record stores (the unit's consumer
    // barrier) and precedes this thread's OWNER work. Its only waiter is the OWNER start gate of
    // every CTA (phase_owner), a scheduling gate: every K-half-0 unit polls its own partner's
    // self-validating pair records and every OWNER task its self-validating RS records, so no data
    // is ordered by this arrival (no release needed). Its final count is the protocol's (56 per
    // group and call).
    if (pair_rel != nullptr && c.tid == 0)
      red_relaxed_gpu_add(pair_rel, 1u);
    // consumer warp 0 frees TMEM after its OWNER hand-off arrivals (kBarOprojOwner, the pair
    // line), so the producers' OWNER worker does not wait behind the dealloc; every consumer
    // thread's tcgen05 work precedes the consumer barrier above (tcgen05 fences around it)
    if (c.warp == 0) {
      __syncwarp();
      attn::tc_fence_after();
      attn::tc_tmem_dealloc(c.tmem);
    }
  }
}

static_assert(tp7m_owner::kOwnerConsSlabBytes <= attn::unit::kBStageEnd &&
                  unit_geom::kScratchEnd + tp7m_owner::kOwnerProdSlabBytes <= kOpScratchBytes &&
                  attn::unit::kCBarOff + attn::unit::kCBarBytes <= unit_geom::kStagingOff,
              "OWNER slabs: consumers inside the B stages, producers above the unit staging inside "
              "the op scratch");

// The OWNER start gate (tp7m_owner::OwnerArgs::gate_word, on every CTA): this rank's pair line of
// the call's one token group (N <= kOprojGroupTokens), word 0 >= 56 x use, i.e. every K-half-1 unit
// of the rank stored its pair records and arrived (thread 0 of its CTA after the CTA's consumers
// ended OPROJ, phase_oproj; no K-half-1 unit waits for OWNER work, so the target is always
// reached). No RS record of the call exists before its K-half-0 unit had its partner's records, so
// the polls start about when the first records can come, and the OPROJ units' B-stage and A-page
// loads after the O-image gate do not share the L2 with them.
static_assert(tp7m_policy::kNMax <= tp7m_policy::kOprojGroupTokens,
              "one OPROJ token group per call of the instance");
template <class Ctx_> __device__ void phase_owner(const Ctx_ &c) {
  const int n = c.shape.n_tokens;
  // the gate on every CTA; a CTA's own K-half-1 unit makes its deferred arrival (consumer thread 0,
  // phase_oproj) before that thread's worker starts, so no worker waits for an arrival behind
  // itself
  const tp7m_owner::OwnerArgs w = tp7m_owner::owner_args(
      *c.ix, n, c.epoch, tp7m_oproj::pair_word(c.arena, c.shape.n_requests, 0),
      counter_target(tp7m_oproj::pair_group_arrivals(), c.use));
  if (c.warp >= kConsumerWarps)
    tp7m_owner::owner_run_producers(w, c.cta, c.smem + unit_geom::kScratchEnd,
                                    c.tid - kConsumerThreads);
  else
    tp7m_owner::owner_run_consumers(w, c.cta, c.smem + attn::unit::kBStageOff, c.tid);
}

} // namespace tp7m
} // namespace m3ia
