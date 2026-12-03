#pragma once
// OPROJ and OWNER phases of the layer kernel: the role split of ia_tp7m_oproj.cuh /
// ia_tp7m_owner.cuh over the CTA.
//   producer warps (8..11): the CTA's OPROJ units (A pages, the O-image gate, the B stages), then
//     at once the producer OWNER worker (slab above the unit staging: op scratch [kScratchEnd,
//     kScratchEnd + kOwnerProdSlabBytes));
//   consumer warps (0..7): the CTA's OPROJ units, a consumer barrier, then the consumer OWNER
//     worker (slab = the B stages at op scratch offset 0).
// No CTA barrier lies between the two phases (the producer worker overlaps the consumers' OPROJ
// passes). What keeps the shared memory of the two workers safe:
//   1. consumer slab, op scratch [0, 5,504) (the B stages): written only after the CTA's last OPROJ
//      unit; every unit ends with a consumer barrier after its TMEM loads and staging reads, and
//      its MMAs completed (acc_full), so program order suffices;
//   2. a CTA without OPROJ units (e.g. CTAs 112..147 when N <= 128): its consumers reach OWNER
//      straight from ITEM. The boundary after ITEM is a CTA barrier at which every thread drained
//      its cp.async copies (phase_drain) and ITEM waited its bulk / TMA copies, so no ITEM write
//      into [0, 5,504) is in flight when OWNER starts;
//   3. producer slab, op scratch [kScratchEnd, kScratchEnd + 2,752): the consumers may still run
//      OPROJ when the producers enter OWNER; no role touches these bytes in OPROJ (B stages and
//      staging lie below kScratchEnd, the ring above the op scratch).
// The phase before OPROJ ends with that CTA barrier, so the op scratch and TMEM [0, 304) are free
// at the CTA's first B stage and first MMA (no gate0 condition).
#include "ia_tp7m_body.cuh"
#include "ia_tp7m_oproj.cuh"
#include "ia_tp7m_owner.cuh"

namespace m3ia {
namespace tp7m {

template <class Ctx_> __device__ void phase_oproj(const Ctx_ &c, UnitState &u) {
  const tp7m_oproj::OprojArgs a =
      tp7m_oproj::oproj_args(*c.ix, c.shape.n_tokens, c.shape.n_requests, c.epoch, c.use);
  const uint32_t s = smem_u32(c.smem);
  if (c.warp >= kConsumerWarps) {
    tp7m_oproj::oproj_produce(a, u.prod, u.bs, u.bars, s + attn::unit::kBStageOff, c.cta);
  } else {
    tp7m_oproj::oproj_consume(a, u.cons, u.cs, u.bars, s + attn::unit::kBStageOff,
                              s + unit_geom::kStagingOff, c.tmem, c.cta, c.tid, c.lane, c.warp);
    consumer_sync();
  }
}

static_assert(tp7m_owner::kOwnerConsSlabBytes <= attn::unit::kBStageEnd &&
                  unit_geom::kScratchEnd + tp7m_owner::kOwnerProdSlabBytes <= kOpScratchBytes,
              "OWNER slabs: consumers inside the B stages, producers above the unit staging inside "
              "the op scratch");

template <class Ctx_> __device__ void phase_owner(const Ctx_ &c) {
  const tp7m_owner::OwnerArgs w = tp7m_owner::owner_args(*c.ix, c.shape.n_tokens, c.epoch);
  if (c.warp >= kConsumerWarps)
    tp7m_owner::owner_run_producers(w, c.cta, c.smem + unit_geom::kScratchEnd,
                                    c.tid - kConsumerThreads);
  else
    tp7m_owner::owner_run_consumers(w, c.cta, c.smem + attn::unit::kBStageOff, c.tid);
}

} // namespace tp7m
} // namespace m3ia
