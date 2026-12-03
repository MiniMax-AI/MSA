#pragma once
// OPROJ and OWNER phases of the layer kernel: the role split of ia_tp7m_oproj.cuh /
// ia_tp7m_owner.cuh over the CTA.
//   producer warps (8..11): the CTA's OPROJ units (A pages, the O-image gate, the B stages), then,
//     after the CTA barrier, the producer OWNER worker (slab above the unit staging: op scratch
//     [kScratchEnd, kScratchEnd + kOwnerProdSlabBytes));
//   consumer warps (0..7): the CTA's OPROJ units, a consumer barrier (warp 3 frees TMEM), then,
//     after the CTA barrier, the consumer OWNER worker (slab = the B stages at offset 0); producer
//     warp 11 retires the compact B stage barriers (their last bempty phases waited, then
//     invalidated) once the producer warps' OPROJ copies are issued and they met at the producer
//     barrier.
// A CTA barrier lies between the two phases (attention_body: the producer worker's RS record polls
// stay off L2 during the CTA's OPROJ passes). What keeps the shared memory of the two workers safe
// (also without it):
//   1. consumer slab, op scratch [0, 5,376) (the B stages): written only after the CTA's last OPROJ
//      unit; every unit ends with a consumer barrier after its TMEM loads and staging reads, and
//      its MMAs completed (acc_full), so program order suffices;
//   2. a CTA without OPROJ units (CTAs 0..35 of a one-group call): its consumers reach OWNER
//      straight from ITEM. The boundary after ITEM is a CTA barrier at which every thread drained
//      its cp.async copies (phase_drain) and ITEM waited its bulk / TMA copies, so no ITEM write
//      into [0, 5,376) is in flight when OWNER starts;
//   3. producer slab, op scratch [kScratchEnd, kScratchEnd + 2,688): without the CTA barrier the
//      consumers could still run OPROJ when the producers enter OWNER; no role touches these bytes
//      in OPROJ (B stages, compact barriers and staging lie below kScratchEnd, the ring above the
//      op scratch).
// The phase before OPROJ ends with that CTA barrier, so the op scratch and TMEM [0, 304) are free
// at the CTA's first B stage and first MMA (no gate0 condition).
#include "ia_tp7m_body.cuh"
#include "ia_tp7m_oproj.cuh"
#include "ia_tp7m_owner.cuh"

namespace m3ia {
namespace tp7m {

template <class Ctx_> __device__ void phase_oproj(const Ctx_ &c, UnitState &u) {
  const tp7m_oproj::OprojArgs a = tp7m_oproj::oproj_args(
      *c.ix, c.shape.n_tokens, c.shape.n_requests, c.epoch, c.use, c.ir->active_heads);
  const uint32_t s = smem_u32(c.smem);
  if (c.warp >= kConsumerWarps) {
    tp7m_oproj::oproj_produce(a, u.prod, u.bs, u.bars, s + attn::unit::kBStageOff, c.cta,
                              smem_u32(&g_tp7m_gate_flag[1])); // the O-image gate's flag
    // each producer warp's lanes meet once its copying lane issued the CTA's last OPROJ page (only
    // the copying lanes wait ring slots, Producer::page), so the warp is converged at its next
    // barriers
    __syncwarp();
    // The compact B stage barriers' end, by producer warp 11 once its OPROJ copies are issued (it
    // has no other role before the OPROJ -> OWNER CTA barrier). With no retire lane a page's bempty
    // phase is completed by the asynchronous arrival of the tcgen05.commit that the MMA lane issues
    // right after the page's MMAs, together with the four scale-feed warps' arrivals, and no thread
    // waited a stage's last phase. Lane 8 + st waits it: uses = the stage's B items, (u.bs.bitem +
    // kCStages - 1 - st) / kCStages (u.bs.bitem = the CTA's B stage count after PROJ and OPROJ, the
    // consumers' count as well), parity (uses - 1) & 1; no wait for a stage never used. The
    // producer barrier first: the parity names the last phase only if phase uses - 2 completed
    // before the wait, and warp 11's own OPROJ waits do not order it (they depend on MMA lane 0's
    // pages only, while a stage's second-to-last use can be a page of MMA lane 1, whose commit
    // could still be pending: the wait would then pass on phase uses - 3's parity). So the four
    // producer warps first meet at the producer barrier (named barrier 2, 128 threads; unused in
    // OPROJ, the producer OWNER worker's after the OPROJ -> OWNER CTA barrier): every stage's
    // last-use issue_b (a gate lane or the refill lane ptid 34; in PROJ before the producer warps'
    // wait at the split PROJ -> ITEM boundary, named barrier 14) waited phase uses - 2 before its
    // copy, and the barrier orders those waits before this one, so the barrier is in phase uses - 1
    // or uses here. Liveness: every producer warp reaches the barrier once its OPROJ copies are
    // issued, which needs only the consumers' progress and the O-image gate, never warp 11's waits
    // below. Once every stage's last bempty phase completed, every operation of the CTA on the
    // compact barriers is done: the scale feed's bsf / bempty waits precede its arrivals, the MMA
    // lane's bfull wait precedes its MMAs and their commit, every producer operation (issue_b's
    // bempty wait, bsf / bfull arrivals, the copies' complete_tx) precedes a bsf / bfull completion
    // a consumer waited, and sfb carries no operation. A __syncwarp, then lane l invalidates
    // compact barrier l (the 4 x kCStages = 32 barriers: bfull, bempty, sfb, bsf). Liveness: the
    // waited arrivals come from the consumer warps' scale feed and the MMA lanes' commits, which
    // need nothing from this warp (its copies are issued).
    if constexpr (tp7m_policy::kUnitCompact) {
      static_assert(4u * attn::unit::kCStages == 32u &&
                        (1u << attn::unit::BGeo<true>::kShift) == attn::unit::kCStages,
                    "compact barrier l of producer warp 11's lane l; bempty[st] is barrier "
                    "kCStages + st, use k of stage "
                    "st is B item st + kCStages k");
      producer_sync(); // every producer's last issue_b bempty wait precedes warp 11's waits below
      if (c.warp == kConsumerWarps + 3) {
        constexpr uint32_t kSt = attn::unit::kCStages;
        const uint32_t i = uint32_t(c.lane),
                       bar = s + attn::unit::kBStageOff + attn::unit::kCBarOff + 8u * i;
        if (i >= kSt && i < 2u * kSt) {
          const uint32_t uses = (u.bs.bitem + kSt - 1u - (i - kSt)) / kSt;
          if (uses > 0u)
            mbar_wait(bar, (uses - 1u) & 1u);
        }
        __syncwarp();
        mbar_inval(bar);
      }
    }
  } else {
    tp7m_oproj::oproj_consume(a, u.cons, u.cs, u.bars, s + attn::unit::kBStageOff,
                              s + unit_geom::kStagingOff, c.tmem, c.cta, c.tid, c.lane, c.warp);
    // the CTA's last TMEM use: every consumer warp ended its OPROJ units (their epilogues'
    // tcgen05.ld waited, each unit ended with the warp's tcgen05 before-sync fence and its acc_full
    // wait, so every MMA and scale copy of the kernel completed; the producers and OWNER never
    // touch TMEM): warp 3, the allocating warp, frees the CTA's columns here, after the consumer
    // barrier and its after-sync fence, instead of at the exit after OWNER
    consumer_sync();
    if (c.warp == 3) {
      attn::tc_fence_after();
      attn::tc_tmem_dealloc(c.tmem);
    }
    // (the compact B stage barriers are retired by producer warp 11 above, after their last bempty
    // phases completed)
  }
}

static_assert(tp7m_owner::kOwnerConsSlabBytes <= attn::unit::kBStageEnd &&
                  unit_geom::kScratchEnd + tp7m_owner::kOwnerProdSlabBytes <= kOpScratchBytes &&
                  attn::unit::kCBarOff + attn::unit::kCBarBytes <= unit_geom::kStagingOff,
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
