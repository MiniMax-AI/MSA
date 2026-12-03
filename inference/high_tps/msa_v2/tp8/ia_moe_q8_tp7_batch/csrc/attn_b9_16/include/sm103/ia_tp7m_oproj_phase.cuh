#pragma once
// OPROJ and OWNER phases of the layer kernel: the role split of ia_tp7m_oproj.cuh /
// ia_tp7m_owner.cuh over the CTA.
//   producer warps (8..11): the CTA's OPROJ units (A pages, the O-image gate, the B stages);
//   consumer warps (0..7): the CTA's OPROJ units, a consumer barrier;
//   then every warp: the CTA's OWNER worker (one worker of all 384 threads; slab = the B stages at
//     op scratch offset 0).
// attention_body puts a CTA barrier between the two phases: the worker starts once the
// CTA's OPROJ units ended. What keeps the worker's shared memory safe:
//   1. the slab, op scratch [0, 11,008) (a half-token run; [0, 13,760) / [0, 19,264) for a balanced
//      run of <= 10 / 14 tasks: the B stages): written only after the CTA's last OPROJ unit; every
//      unit ends with a consumer barrier after its TMEM loads and staging reads, and its MMAs
//      completed (acc_full), so program order suffices;
//   2. a CTA without OPROJ units (DefaultPlacement, ia_tp7m_oproj_plan.h, one-group form at every N
//      of the instance: CTAs [112 - k1, N G) and [N G + k1, 148), e.g. 60..95 at N = 96, 92..127 at
//      N = 128, 108..143 at N = 72, 56..79 and 136..147 at N = 80): its consumers reach OWNER
//      straight from ITEM. The boundary after ITEM is a CTA barrier at which every thread drained
//      its cp.async copies (phase_drain) and ITEM waited its bulk / TMA copies, so no ITEM write
//      into the slab is in flight when OWNER starts.
// The phase before OPROJ ends with that CTA barrier, so the op scratch, TMEM [0, 320) and the
// second chain's accumulator kTmemAccX [384, 512) (OPROJ kh = 0 units) are free at the CTA's first
// B stage and first MMA (no extra gate).
#include "ia_tp7m_body.cuh"
#include "ia_tp7m_item_phase.cuh"
#include "ia_tp7m_oproj.cuh"
#include "ia_tp7m_owner.cuh"

namespace m3ia {
namespace tp7m {

// prefetched: A pages of the CTA's first unit the producer warps issued at the end of ITEM
// (phase_item).
template <class Ctx_> __device__ void phase_oproj(const Ctx_ &c, UnitState &u, int prefetched) {
  const tp7m_oproj::OprojArgs a =
      tp7m_oproj::oproj_args(*c.ix, c.shape.n_tokens, c.shape.n_requests, c.epoch, c.use);
  const uint32_t s = smem_u32(c.smem);
  // the CTA's failed ITEM claim and its selection ACK (ia_tp7m_item.cuh item_claim_ack): consumer
  // warp 6, which has no role in a unit's main loop, so the two L2 atomics delay neither the
  // producers' first B stages nor the MMAs
  if (c.warp == 6 && c.lane == 0)
    attn::tp7m::item_claim_ack(item::item_args(c));
  if (c.warp >= kConsumerWarps) {
    tp7m_oproj::oproj_produce(a, u.prod, u.bs, u.bars, s + attn::unit::kBStageOff, c.cta,
                              prefetched);
  } else {
    tp7m_oproj::oproj_consume(a, u.cons, u.cs, u.bars, s + attn::unit::kBStageOff,
                              s + unit_geom::kStagingOff, c.tmem, c.cta, c.tid, c.lane, c.warp,
                              smem_u32(&g_tp7m_pair_bars[0]));
    consumer_sync();
  }
}

static_assert(tp7m_owner::kOwnerConsSlabBytes <= attn::unit::kBStageEnd,
              "the OWNER slab inside the B stages");

// every thread: the CTA's one worker (CTA barriers inside).
template <class Ctx_> __device__ void phase_owner(const Ctx_ &c) {
  const tp7m_owner::OwnerArgs w = tp7m_owner::owner_args(*c.ix, c.shape.n_tokens, c.epoch, c.cta);
  tp7m_owner::owner_run_cta(w, c.cta, c.smem + attn::unit::kBStageOff, c.tid);
}

} // namespace tp7m
} // namespace m3ia
