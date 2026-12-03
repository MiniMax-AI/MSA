#pragma once
// OPROJ and OWNER phases of the layer kernel: the role split of ia_tp7m_oproj.cuh /
// ia_tp7m_owner.cuh over the CTA.
//   producer warps (8..11): the CTA's OPROJ units (A pages, the O-image gate, the B stages), then
//     OWNER round 0 (the producer worker, slab above the unit staging: op scratch [kScratchEnd,
//     kScratchEnd + kOwnerProdSlabBytes));
//   consumer warps (0..7): the CTA's OPROJ units and a consumer barrier;
//   then every thread: OWNER's later rounds (owner_run_joint, 384 threads, slab = the B stages at
//     op scratch offset 0).
// No CTA barrier lies between the two phases (the producer worker overlaps the consumers' OPROJ
// passes). What keeps the shared memory of the two workers safe:
//   1. joint slab, op scratch [0, 5,760) (kOwnerConsSlabBytes, the B stages): written only after
//      the CTA's last OPROJ unit; every unit ends with a consumer barrier after its TMEM loads and
//      staging reads, and its MMAs completed (acc_full), so program order suffices;
//   2. a CTA without OPROJ units (none in this instance: at N = 264..512 every CTA has 1..3 units):
//      its consumers would reach OWNER straight from ITEM. The boundary after ITEM is a CTA barrier
//      at which every thread drained its cp.async copies (phase_drain), ITEM waited its bulk / TMA
//      copies and the producer roles waited every outstanding tcgen05.commit arrival on the item
//      barriers (tile_loop's panel_empty and planner_loop's q_empty drains) before they were
//      invalidated, so no ITEM write into the op scratch is in flight when OPROJ / OWNER starts;
//   3. producer slab, op scratch [kScratchEnd, kScratchEnd + 1,728): the consumers may still run
//      OPROJ when the producers enter OWNER; no role touches these bytes in OPROJ (B stages and
//      staging lie below kScratchEnd, the ring above the op scratch).
// The phase before OPROJ ends with that CTA barrier (after ITEM's commit drain and barrier
// invalidation, item 2), so the op scratch -- the item barriers at its kBarOff included, which the
// B stages' TMA overwrite -- and TMEM [0, 368) and [384, 512) (the two accumulators and the scale
// preload's banks) are free at the CTA's first B stage, first scale store and first MMA (no
// further condition).
#include "ia_tp7m_body.cuh"
#include "ia_tp7m_oproj.cuh"
#include "ia_tp7m_owner.cuh"

namespace m3ia {
namespace tp7m {

// All 128 producer threads, at the end of ITEM (phase_qkfin_item): pages 0 .. pf - 1 of the CTA's
// first OPROJ unit (the first position of its finish rank's order, unit_prefetch of it: never more
// pages than the unit has) into the ring, the pages oproj_produce_solo then takes as
// first_prefetched. Weights only (no gate), their codes only (the OPROJ scale preload writes the
// unit's scale banks from global memory); each slot's previous page (PROJ's) has its MMAs' commit
// on mma[slot], which the producers wait (Producer::mma_s: the MMA commit releases the slot).
template <class Ctx_>
__device__ int oproj_first_pages(const Ctx_ &c, UnitState &u, uint32_t order) {
  const tp7m_oproj::OprojArgs a = tp7m_oproj::oproj_args(
      *c.ix, c.shape.n_tokens, c.shape.n_requests, c.epoch, c.use, c.ir->active_heads);
  const auto units = tp7m_oproj::cta_order_of(a.n_tokens, order);
  const int p = units.pos(0);
  if (!units.valid(p))
    return 0;
  const tp7m_oproj::OprojUnit un = tp7m_oproj::unit_at_order(a.n_tokens, p);
  const int pf = tp7m_oproj::unit_prefetch(un);
  // the pages' codes only (the scales come from the OPROJ scale preload; never the unit's last
  // page: unit_kspan's static_assert)
  const uint8_t *pages = tp7m_oproj::unit_a_pages(a, un);
#pragma unroll 1
  for (int j = 0; j < pf; ++j)
    u.prod.page(pages + size_t(j) * attn::unit::kPageBytes, attn::unit::kPageCodes);
  return pf;
}

template <class Ctx_> __device__ void phase_oproj(const Ctx_ &c, UnitState &u, int first_pf) {
  const tp7m_oproj::OprojArgs a = tp7m_oproj::oproj_args(
      *c.ix, c.shape.n_tokens, c.shape.n_requests, c.epoch, c.use, c.ir->active_heads);
  const uint32_t s = smem_u32(c.smem);
  // the consumer branch first: its code (the units' scale banks, MMAs, staged epilogue and RS
  // records) is laid out ahead of the producers' copy loops (code placement only); the producers'
  // loops, which mostly wait on barriers, follow it
  if (c.warp < kConsumerWarps) {
    tp7m_oproj::oproj_consume(a, u.cons, u.cs, u.bars, s + attn::unit::kBStageOff,
                              s + unit_geom::kStagingOff, c.tmem, c.oorder, c.tid, c.lane, c.warp,
                              smem_u32(&g_tp7m_osp[0]));
    consumer_sync();
  } else {
    // the split producer: producer warp 8 the A pages, warp 9 lane 0 the gates and B stages; warps
    // 10, 11 only advance the counts and go on to phase_owner's producer barrier. The first unit's
    // first first_pf A pages entered the ring at the end of ITEM (oproj_first_pages)
    tp7m_oproj::oproj_produce_solo(a, u.prod, u.bs, u.bars, s + attn::unit::kBStageOff, c.oorder,
                                   first_pf);
  }
}

static_assert(tp7m_owner::kOwnerConsSlabBytes <= attn::unit::kBStageEnd &&
                  unit_geom::kScratchEnd + tp7m_owner::kOwnerProdSlabBytes <= kOpScratchBytes,
              "OWNER slabs: consumers inside the B stages, producers above the unit staging inside "
              "the op scratch");

template <class Ctx_> __device__ void phase_owner(const Ctx_ &c) {
  const tp7m_owner::OwnerArgs w = tp7m_owner::owner_args(*c.ix, c.shape.n_tokens, c.epoch);
  if (c.warp >= kConsumerWarps) { // then the producer threads join the later rounds
    // the four producer warps start round 0 together, once warps 8 and 9 issued the CTA's last
    // OPROJ page and B stage (warps 10 and 11 reach this barrier straight from phase_oproj): round
    // 0's record loads and all-gather stores stay behind the CTA's OPROJ copies. __syncwarp first:
    // warp 9's lane 0 leaves the B-stage loop after the warp's other lanes, and bar.sync is an
    // aligned barrier (the whole warp executes it converged)
    __syncwarp();
    producer_sync();
    tp7m_owner::owner_run_producers(w, c.cta, c.smem + unit_geom::kScratchEnd,
                                    c.tid - kConsumerThreads);
  }
  // the later rounds by the CTA's ITEM finish rank (the planner's store, ordered before this read
  // by the ITEM phase boundary's CTA barrier)
  tp7m_owner::owner_run_joint(w, *reinterpret_cast<volatile int *>(&g_tp7m_orank),
                              c.smem + attn::unit::kBStageOff, c.tid);
}

} // namespace tp7m
} // namespace m3ia
