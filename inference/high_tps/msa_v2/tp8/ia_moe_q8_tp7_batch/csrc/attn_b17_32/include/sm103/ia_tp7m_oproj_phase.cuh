#pragma once
// OPROJ and OWNER phases of the layer kernel: the role split of ia_tp7m_oproj.cuh /
// ia_tp7m_owner.cuh over the CTA.
//   producer warps (8..11): the CTA's OPROJ units (A pages, the O-image gate, the B stages), then
//     at once the producer OWNER worker (slab above the unit staging: op scratch [kScratchEnd,
//     kScratchEnd + kOwnerProdSlabBytes));
//   consumer warps (0..7): the CTA's OPROJ units, a consumer barrier, then the consumer OWNER
//     worker (slab = the B stages at op scratch offset 0).
// For N > kWRows no CTA barrier lies between the two phases (the producer worker overlaps the
// consumers' OPROJ passes); the wide calls (N = 136 / 144) end OPROJ with one (phase_oproj:
// oproj_opb_w's staging overlaps the producer slab). What keeps the shared memory of the two
// workers safe:
//   1. consumer slab, op scratch [0, kOwnerConsSlabBytes = 11,008) ([0, kOwnerConsBigSlabBytes =
//      22,016) for N > 208, owner_big_split) (the B stages): written only after the CTA's last
//      OPROJ unit; every unit ends with a consumer barrier after its TMEM loads and staging reads,
//      and its MMAs completed (acc_full), so program order suffices;
//   2. a CTA without OPROJ units (e.g. CTAs 112..147 in the wide calls): its consumers reach OWNER
//      straight from ITEM. The boundary after ITEM is a CTA barrier at which every thread drained
//      its cp.async copies (phase_drain) and ITEM waited its bulk / TMA copies, so no ITEM write
//      into [0, 11,008) is in flight when OWNER starts;
//   3. producer slab, op scratch [kScratchEnd, kScratchEnd + kOwnerProdSlabBytes = 5,504): the
//      consumers may still run OPROJ when the producers enter OWNER (N > kWRows); no role touches
//      these bytes in OPROJ there (the B stages and the staging lie below kScratchEnd, the ring
//      above the op scratch; the wide calls: the CTA barrier above).
// The phase before OPROJ ends with that CTA barrier, so the op scratch and TMEM [0, 336) are free
// at the CTA's first B stage and first MMA (no gate0 condition). Calls with N > kWRows run the
// units on the own pipeline opb (below): its B stages 0, 1 are op scratch [0, 64 KiB) (so 1.
// holds), its A slots and B stage 2 the ring's bytes, and it touches neither the staging window's
// neighbours above kScratchEnd nor the producer slab (3.).
#include "ia_tp7m_body.cuh"
#include "ia_tp7m_oproj.cuh"
#include "ia_tp7m_owner.cuh"

namespace m3ia {
namespace tp7m {

// The own-pipeline OPROJ pass (opb) of the calls N > kWRows: three A slots of a Wo page's codes and
// three B stages of 128 token rows' codes ([kblk 2][row 128][128 B]), 32 KiB each, 1 KiB aligned;
// the scale factors come from global memory (the page's row scales; the O image's token scales
// after the feed's acquire of the group's O-image word). B stages 0, 1 lie at op scratch [0, 64
// KiB) (the unit engine's B stage bytes), A slots 0..2 and B stage 2 at kOpScratchBytes + [0, 128
// KiB) (the ring's bytes, free after ITEM). The staging window and the OWNER producer slab keep
// their op scratch bytes; the consumer OWNER slab (op scratch [0, 11,008); [0, 22,016) for N > 208)
// is written only after the CTA's last unit (every page of which completed before its epilogue).
static_assert(tp7m_policy::kNMax < kNCap - 1,
              "the opb pair slices (FP32 rows of the call's tokens) lie below the pair buffer's "
              "tag row");
namespace opb {
constexpr uint32_t kSlot = attn::unit::kPageCodes; // 32,768
__device__ __forceinline__ uint32_t a_off(uint32_t s) { return kOpScratchBytes + s * kSlot; }
__device__ __forceinline__ uint32_t b_off(uint32_t s) {
  return s < 2u ? s * kSlot : kOpScratchBytes + 3u * kSlot;
}
static_assert(
    2u * kSlot <= unit_geom::kStagingOff && kOpScratchBytes % 1024u == 0u &&
        kOpScratchBytes + 4u * kSlot <= kDynamicSmemBytes && kSlot == 2u * attn::unit::kKblkBytes,
    "opb: two B stages below the staging window, three A slots and a B stage in the ring's bytes");
// every call of the instance that is not a wide call (N > kWRows) runs the opb pass
static_assert(tp7m_policy::kNMin > attn::unit::kNPass,
              "the calls of the instance are wide calls or opb passes");
// the wide calls (N = 136 / 144, one unit per CTA over all N tokens): B stages of kWRows = 144
// rows' codes ([kblk 2][row 144][128 B], K block pitch 18,432, 36,864 B each): stages 0, 1 at op
// scratch [0, 73,728), the bf16 staging at op scratch [73,728, 90,112), A slots 0..2 at
// kOpScratchBytes + [0, 96 KiB) and stage 2 at kOpScratchBytes + 96 KiB .. the end of the dynamic
// shared memory; the phase ends with a CTA barrier (the staging overlaps the producer OWNER slab).
// The merged SFB bank of stage s at kTmemSfb + 16 s (TMEM [288, 336)).
constexpr uint32_t kWStage = 2u * attn::unit::kWKblkPitch; // 36,864
constexpr uint32_t kWStaging = 2u * kWStage;               // 73,728
__device__ __forceinline__ uint32_t bw_off(uint32_t s) {
  return s < 2u ? s * kWStage : kOpScratchBytes + 3u * kSlot;
}
static_assert(kWStaging + attn::unit::kStagingBytes <= kOpScratchBytes && kWStaging % 1024u == 0u &&
                  kOpScratchBytes + 3u * kSlot + kWStage <= kDynamicSmemBytes &&
                  attn::unit::kWKblkPitch % 1024u == 0u &&
                  attn::unit::kTmemSfb + 3u * attn::unit::kSfbMBank <= kTmemCols,
              "opb wide: two 144-row B stages and the staging in the op scratch, three A slots and "
              "a stage in the ring's bytes");
__device__ __forceinline__ bool active_w(int n) { return attn::unit::wide_call(n); }
} // namespace opb

template <class Ctx_> __device__ int oproj_first_pages(const Ctx_ &c, UnitState &u) {
  const tp7m_oproj::OprojArgs a =
      tp7m_oproj::oproj_args(*c.ix, c.shape.n_tokens, c.shape.n_requests, c.epoch, c.use);
  if (opb::active_w(c.shape.n_tokens)) {
    // the wide unit's first min(3, pages) A pages into the opb A slots (as below)
    tp7m_oproj::OprojUnit u0;
    if (!tp7m_oproj::wide_unit_of(c.shape.n_tokens, c.cta, u0))
      return 0;
    const int np = tp7m_oproj::unit_pages(u0).npages;
    const int pf = np < opb::kNS ? np : opb::kNS;
    if (u.prod.ptid == 0) {
      const uint8_t *pages = tp7m_oproj::unit_a_pages(a, u0);
      const uint64_t pol = l2_evict_first();
      for (int s = 0; s < pf; ++s) {
        const uint32_t full = smem_u32(&g_tp7m_opb_bars[opb::kAFull + s]);
        mbar_arrive_expect_tx(full, opb::kSlot);
        bulk_g2s_hint(smem_u32(c.smem) + opb::a_off(uint32_t(s)),
                      pages + size_t(s) * attn::unit::kPageBytes, opb::kSlot, full, pol);
      }
    }
    return pf;
  }
  // every other call of the instance runs the opb pass (N > kWRows)
  // the first min(3, pages) A pages of the CTA's first unit into the opb A slots 0.. (first use: no
  // empty wait; the item phase's panels in the ring's bytes are read out: the issuer drained, the
  // caller fenced the producers' generic panel writes to the async proxy); every producer thread
  // returns the count
  const auto units =
      tp7m_oproj::cta_units(c.shape.n_tokens, c.cta, tp7m_oproj::ItemRoundPlacement{});
  const int p = units.first();
  if (!units.valid(p))
    return 0;
  const tp7m_oproj::OprojUnit u0 = tp7m_oproj::unit_at_position(p);
  const int np = tp7m_oproj::unit_pages(u0).npages;
  const int pf = np < opb::kNS ? np : opb::kNS;
  if (u.prod.ptid == 0) {
    const uint8_t *pages = tp7m_oproj::unit_a_pages(a, u0);
    const uint64_t pol = l2_evict_first();
    for (int s = 0; s < pf; ++s) {
      const uint32_t full = smem_u32(&g_tp7m_opb_bars[opb::kAFull + s]);
      mbar_arrive_expect_tx(full, opb::kSlot);
      bulk_g2s_hint(smem_u32(c.smem) + opb::a_off(uint32_t(s)),
                    pages + size_t(s) * attn::unit::kPageBytes, opb::kSlot, full, pol);
    }
  }
  return pf;
}

// The CTA's OPROJ units (canonical order, ItemRoundPlacement) on the opb pipeline. Roles: producer
// ptid 0 the A pages (weights, no gate; the first u.oproj_pf issued at the end of ITEM; no L2
// prefetch of the unit's pages past the three A slots), ptid 32 the B stages after each group's
// O-image gate and the operand fence; consumer warps 0..3 the scale feed (both scale sets from
// global memory, after each feed lane's acquire of the group's O-image word), warp 6 the MMAs and
// commits (no retire lane: a slot and a stage are free once the page's MMAs completed, their only
// readers, which the refilling producer thread observes on the page's mma commit barrier itself),
// then all 256 consumer threads the unit's epilogue (kh = 1: FP32 pair partials and the pair
// release; kh = 0: the pipelined pair epilogue and the RS records) and the accumulator release.
// Every parity derives from the CTA's page count it (A item = B item = it: slot it % 3, phase it /
// 3) and unit index i (acc_full phase i, acc_free phase i - 1). Waits: a refill of slot / stage s
// waits the tcgen05.commit of the previous page's MMAs on mma(s) (phase it / 3 - 1; no empty
// barriers: the slots' and stages' only readers are those MMAs; unambiguous: mma(s)'s next phase
// needs the page the waiting thread issues next); the feed the mma commit of the banks' previous
// page; the first MMA of unit i the release of unit i - 1; a kh = 0 epilogue its kh = 1 partner's
// pair tag (ia_tp7m_oproj.cuh pair_tag_rec: published after the partner's slice stores; kh = 1
// units never wait for a pair; canonical order).
template <class Ctx_>
__device__ void oproj_opb(const Ctx_ &c, UnitState &u, const tp7m_oproj::OprojArgs &a) {
  namespace un = attn::unit;
  namespace to = tp7m_oproj;
  const int n = c.shape.n_tokens;
  const auto units = to::cta_units(n, c.cta, to::ItemRoundPlacement{});
  const uint32_t base = smem_u32(c.smem);
  auto bar = [&](int i) { return smem_u32(&g_tp7m_opb_bars[i]); };
  if (c.warp >= kConsumerWarps) {
    const int ptid = c.tid - kConsumerThreads;
    if (ptid == 0) {
      const uint64_t pol = l2_evict_first();
      uint32_t ia = 0;
#pragma unroll 1
      for (int p = units.first(); units.valid(p); p = units.next(p)) {
        const to::OprojUnit uu = to::unit_at_position(p);
        const uint8_t *pages = to::unit_a_pages(a, uu);
        const int np = to::unit_pages(uu).npages;
        // no L2 prefetch of the unit's pages past the three A slots: their slot copies below follow
        // the earlier pages' MMA commits and the row-scale rows of the pages that enter the A slots
        // (pages 0 .. 2: their slot copies carry the codes only, opb::kSlot), which the feed reads
        // from global memory after the O-image gate: from L2 instead of a cold HBM round trip
        // (weights of this call's own unit)
#pragma unroll 1
        for (int j = 0; j < opb::kNS && j < np; ++j)
          prefetch_l2_bulk(pages + size_t(j) * un::kPageBytes + un::kPageSfOff,
                           un::kPageBytes - un::kPageSfOff);
#pragma unroll 1
        for (int j = 0; j < np; ++j, ++ia) {
          if (int(ia) < u.oproj_pf)
            continue;
          const uint32_t s = ia % uint32_t(opb::kNS), k = ia / uint32_t(opb::kNS);
          if (k > 0u)
            mbar_wait(bar(opb::kMma + int(s)),
                      (k - 1u) & 1u); // the slot's previous page: its MMA commit
          const uint32_t full = bar(opb::kAFull + int(s));
          mbar_arrive_expect_tx(full, opb::kSlot);
          bulk_g2s_hint(base + opb::a_off(s), pages + size_t(j) * un::kPageBytes, opb::kSlot, full,
                        pol);
        }
      }
    } else if (ptid == 32) {
      uint32_t ib = 0;
      int ggrp = -1;
#pragma unroll 1
      for (int p = units.first(); units.valid(p); p = units.next(p)) {
        const to::OprojUnit uu = to::unit_at_position(p);
        const un::BImage img = to::unit_b_image(a, uu);
        const int np = to::unit_pages(uu).npages;
        if (uu.grp !=
            ggrp) { // the group's O image: other CTAs' generic stores, then the bulk copies
          const uint32_t *word = to::o_image_word(a.arena, a.n_requests, uu.grp);
          const uint32_t target =
              counter_target(to::o_image_group_arrivals(a.n_tokens, uu.grp), a.use);
          while (!counter_reached(ld_relaxed_gpu(word), target))
            __nanosleep(32);
          un::operand_fence();
          ggrp = uu.grp;
        }
#pragma unroll 1
        for (int j = 0; j < np; ++j, ++ib) {
          const uint32_t s = ib % uint32_t(opb::kNS), k = ib / uint32_t(opb::kNS);
          if (k > 0u)
            mbar_wait(bar(opb::kMma + int(s)),
                      (k - 1u) & 1u); // the stage's previous page: its MMA commit
          const uint32_t full = bar(opb::kBFull + int(s)), dst = base + opb::b_off(s);
          mbar_arrive_expect_tx(full, uint32_t(img.ntok) * 256u);
          const int page = img.kpage0 + j;
#pragma unroll
          for (int q = 0; q < 2; ++q)
            bulk_g2s(dst + uint32_t(q) * un::kKblkBytes,
                     img.codes + (size_t(2 * page + q) * size_t(img.ncap) + size_t(img.tok0)) * 128,
                     uint32_t(img.ntok) * 128u, full);
        }
      }
    }
    __syncwarp();
    return;
  }
  const int warp = c.warp, lane = c.lane, tid = c.tid;
  const uint32_t tmem = c.tmem;
  const uint32_t staging_s = base + unit_geom::kStagingOff;
  uint32_t ca = 0;
  int i = 0, agrp = -1;
  // the feed warp fed this unit's page 0 before the previous unit's epilogue (pre_fed), and this
  // lane's acquire of this unit's group O-image word already observed its target there (gate_seen);
  // see the pre-feed below
  bool pre_fed = false, gate_seen = false;
#pragma unroll 1
  for (int p = units.first(); units.valid(p); p = units.next(p), ++i) {
    const to::OprojUnit uu = to::unit_at_position(p);
    const un::BImage img = to::unit_b_image(a, uu);
    const int np = to::unit_pages(uu).npages, ntok = img.ntok;
    if (warp < 4) {
      // the scale feed (lane quarter = warp)
      if (uu.grp != agrp) { // the O image's token scales: other CTAs' generic stores (each lane's
                            // own acquire)
        if (!gate_seen) { // else this lane's own acquire at the pre-feed below observed the target
          const uint32_t *word = to::o_image_word(a.arena, a.n_requests, uu.grp);
          const uint32_t target =
              counter_target(to::o_image_group_arrivals(a.n_tokens, uu.grp), a.use);
          while (!counter_reached(ld_acquire_gpu(word), target))
            __nanosleep(32);
        }
        agrp = uu.grp;
      }
      gate_seen = false;
      const uint32_t quarter = uint32_t(warp * 32) << 16;
      const uint8_t *pages = to::unit_a_pages(a, uu);
#pragma unroll 1
      for (int j = pre_fed ? 1 : 0; j < np; ++j) {
        const uint32_t it = ca + uint32_t(j), s = it % uint32_t(opb::kNS),
                       k = it / uint32_t(opb::kNS);
        const uint8_t *ga = pages + size_t(j) * un::kPageBytes + un::kPageSfOff;
        const uint8_t *gb =
            img.sf + (size_t(img.kpage0 + j) * size_t(img.ncap) + size_t(img.tok0)) * 8u;
        uint2 xa[4], xb[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          xa[q] = __ldg(reinterpret_cast<const uint2 *>(ga) + 32 * q + lane);
          xb[q] = 32 * q + lane < ntok ? __ldcg(reinterpret_cast<const uint2 *>(gb) + 32 * q + lane)
                                       : make_uint2(0u, 0u);
        }
        if (k > 0u) // the banks' previous page (it - 3) completed its MMAs
          mbar_wait(bar(opb::kMma + int(s)), (k - 1u) & 1u);
        attn::tc_fence_after();
        uint32_t va[8], vb[8];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          va[q] = xa[q].x;
          va[4 + q] = xa[q].y;
          vb[q] = xb[q].x;
          vb[4 + q] = xb[q].y;
        }
        attn::tmem_st_x8(tmem + quarter + un::kTmemSfa + s * un::kTmemSfBank, va);
        attn::tmem_st_x8(tmem + quarter + un::kTmemSfb + s * un::kTmemSfBank, vb);
        attn::tc_st_wait();
        attn::tc_fence_before();
        __syncwarp();
        if (lane == 0)
          mbar_arrive(bar(opb::kSf + int(s)));
      }
      // Pre-feed: the next unit's page 0 (page item it2 = ca + np, scale banks of stage it2 % 3)
      // here, before this unit's epilogue (after it, its scale loads would put an L2 round trip
      // before the next unit's first MMA). The same loads, the same wait (the banks' previous page
      // it2 - 3, a page of this unit or earlier: its MMA commit), stores and sf arrival as the next
      // unit's j = 0 feed step, which is then skipped (pre_fed). Only when every lane of the warp
      // may read that page's O-image token scales: the next unit's group is this unit's (acquired
      // above) or each lane's own acquire load of its O-image word observes the target at this
      // point (one load, no wait; gate_seen: that lane skips the gate wait at the next unit). Else
      // the warp feeds page 0 after the epilogue. sf(stage) completes when all four feed warps
      // arrived, pre-fed or not; the MMA warp waits it after the epilogue (acc_free). The pre-feed
      // waits on no other CTA; its mma wait is on this CTA's own earlier MMAs.
      pre_fed = false;
      const int pnx = units.next(p);
      if (units.valid(pnx)) {
        const to::OprojUnit un2 = to::unit_at_position(pnx);
        bool ok = un2.grp == agrp;
        if (!ok) {
          const uint32_t *word = to::o_image_word(a.arena, a.n_requests, un2.grp);
          const uint32_t target =
              counter_target(to::o_image_group_arrivals(a.n_tokens, un2.grp), a.use);
          ok = counter_reached(ld_acquire_gpu(word), target);
          gate_seen = ok;
        }
        if (__all_sync(0xffffffffu, ok)) {
          const un::BImage img2 = to::unit_b_image(a, un2);
          const uint32_t it2 = ca + uint32_t(np), s2 = it2 % uint32_t(opb::kNS),
                         k2 = it2 / uint32_t(opb::kNS);
          const uint8_t *ga2 = to::unit_a_pages(a, un2) + un::kPageSfOff;
          const uint8_t *gb2 =
              img2.sf + (size_t(img2.kpage0) * size_t(img2.ncap) + size_t(img2.tok0)) * 8u;
          uint2 xa[4], xb[4];
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            xa[q] = __ldg(reinterpret_cast<const uint2 *>(ga2) + 32 * q + lane);
            xb[q] = 32 * q + lane < img2.ntok
                        ? __ldcg(reinterpret_cast<const uint2 *>(gb2) + 32 * q + lane)
                        : make_uint2(0u, 0u);
          }
          if (k2 > 0u) // the banks' previous page (it2 - 3) completed its MMAs
            mbar_wait(bar(opb::kMma + int(s2)), (k2 - 1u) & 1u);
          attn::tc_fence_after();
          uint32_t va[8], vb[8];
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            va[q] = xa[q].x;
            va[4 + q] = xa[q].y;
            vb[q] = xb[q].x;
            vb[4 + q] = xb[q].y;
          }
          attn::tmem_st_x8(tmem + quarter + un::kTmemSfa + s2 * un::kTmemSfBank, va);
          attn::tmem_st_x8(tmem + quarter + un::kTmemSfb + s2 * un::kTmemSfBank, vb);
          attn::tc_st_wait();
          attn::tc_fence_before();
          __syncwarp();
          if (lane == 0)
            mbar_arrive(bar(opb::kSf + int(s2)));
          pre_fed = true;
        }
      }
    } else if (warp == 6) {
      { // all 32 lanes of the MMA warp (consumer warp 6, SM sub-partition 2), converged: each MMA
        // / commit issued once by an elected lane
        if (i > 0) // the accumulator: every consumer warp read the previous unit out of it
          mbar_wait(bar(opb::kAccFree), uint32_t(i - 1) & 1u);
        attn::tc_fence_after();
        const int nm = un::mma_n(ntok);
#pragma unroll 1
        for (int j = 0; j < np; ++j) {
          const uint32_t it = ca + uint32_t(j), s = it % uint32_t(opb::kNS),
                         k = it / uint32_t(opb::kNS);
          mbar_wait(bar(opb::kAFull + int(s)), k & 1u);
          mbar_wait(bar(opb::kBFull + int(s)), k & 1u);
          mbar_wait(bar(opb::kSf + int(s)), k & 1u);
          attn::tc_fence_after();
          un::issue_page(tmem, base + opb::a_off(s), base + opb::b_off(s),
                         tmem + un::kTmemSfa + s * un::kTmemSfBank,
                         tmem + un::kTmemSfb + s * un::kTmemSfBank, j == 0, nm);
          attn::tc_commit_elect(bar(opb::kMma + int(s)));
        }
        attn::tc_commit_elect(bar(opb::kAccFull));
      }
      __syncwarp();
    } // no retire lane: the A / B refills wait the pages' MMA commits themselves
    ca += uint32_t(np);
    const int tok0g = to::group_tok0(uu.grp);
    const int row = 32 * (warp & 3) + lane;
    // the per-tile pair tag (kh = 1 -> kh = 0): the kh = 0 unit waits its own partner's tag, not
    // the group's pair word at all 56 kh = 1 arrivals; the kh = 1 unit makes its pair-word arrival
    // as well (the counter model)
    uint8_t *ptag = to::pair_tag_rec(a.panel, uu.grp, uu.tile);
    const uint32_t tagw = uint32_t(uu.tile) + 256u * uint32_t(uu.grp);
    // kh = 0: its partner's pair tag and the warp's first chunk of the partner's FP32 partial,
    // before the acc_full wait (staged_epilogue_pair_pre: every thread's own acquire of the tag,
    // then its loads), so the tag poll and the chunk's L2 round trip overlap this unit's last MMAs.
    // The MMA warp (6) issued every MMA of the unit and the feed warps (0..3) fed every page before
    // they get here; a kh = 1 unit waits for no pair (canonical order invariant,
    // ia_tp7m_oproj_plan.h), so the earlier wait adds no dependence (live). The pair slice of
    // (group, tile): the FP32 slots (token, 128 tile + row) of the group's tokens in the pair
    // buffer (rows below its tag row); written by the kh = 1 unit, read by its kh = 0 partner after
    // the tag
    float *slice = a.panel + size_t(tok0g) * size_t(kH) + size_t(uu.tile) * un::kTile;
    float pn[32];
    if (uu.kh == 0)
      un::staged_epilogue_pair_pre(
          row, ntok, [&]() { to::pair_rec_wait(ptag, tagw, to::kPairTagMagic, a.epoch); }, slice,
          kH, warp, pn);
    attn::tc_bar_wait(bar(opb::kAccFull), uint32_t(i) & 1u);
    attn::tc_fence_after();
    // the unit's epilogue on the accumulator columns [0, ntok)
    uint32_t *word = to::pair_word(a.arena, a.n_requests, uu.grp);
    const uint32_t acc_s = tmem + (uint32_t(warp & 3) * 32u << 16) + un::kTmemAcc;
    if (uu.kh == 1) {
      const un::EpiStoreF32 st{slice, kH}; // the FP32 partial
      const int t0 = 64 * (warp >> 2), t1 = t0 + 32;
      if (t0 < ntok) { // warp-uniform
        float v0[32], v1[32];
        attn::tmem_ld_x32(acc_s + uint32_t(t0), v0);
        if (t1 < ntok)
          attn::tmem_ld_x32(acc_s + uint32_t(t1), v1);
        attn::tc_ld_wait();
        st(row, t0, min(32, ntok - t0), v0);
        if (t1 < ntok)
          st(row, t1, min(32, ntok - t1), v1);
      }
      attn::tc_fence_before();
      __syncwarp();
      if (lane == 0)
        mbar_arrive(bar(opb::kAccFree));
      // every consumer thread's slice stores precede the releases (the tile's pair tag, then the
      // group's pair word)
      consumer_sync();
      if (tid == 7 * 32) {
        to::pair_rec_publish(ptag, tagw, to::kPairTagMagic, a.epoch);
        // the publish's fence.release.gpu is this arrival's release fence too (a relaxed add after
        // it: a release pattern), so the arrival needs no second fence (which would wait for the
        // tag store's completion)
        red_relaxed_gpu_add(word, 1u);
      }
    } else {
      const to::RsRecords rec{a.owners[to::tile_owner(uu.tile)], a.rank, a.epoch, tok0g,
                              to::tile_chunk0(uu.tile)};
      // the tag wait and the first chunk's loads ran before the acc_full wait
      // (staged_epilogue_pair_pre above)
      un::staged_epilogue_pair_post(acc_s, row, ntok, staging_s, slice, kH, rec, tid, warp, pn);
      attn::tc_fence_before();
      __syncwarp();
      if (lane == 0)
        mbar_arrive(bar(opb::kAccFree));
    }
  }
}

// The wide unit (tile, kh) of the CTA (N = 136 / 144; CTAs 0..111) on the opb pipeline: the roles,
// waits and parities of oproj_opb for one unit of all N tokens (MMA N = mma_n(N) = 144, accumulator
// [0, 144)), its B stages of 144 rows, the gate on both groups' O-image words (the wide unit spans
// the call's two token groups), the merged SFB bank (tokens 0..127 at columns 0..3 / 8..11, 128..
// at 4 / 12: pass_mainloop_w's layout), and the split wide epilogues: kh = 1 the FP32 pair partials
// of tokens 0 .. kWideSplit - 1, one release on each group's pair word, then (after its partner's
// split record) the RS records of tokens kWideSplit .. N - 1; kh = 0 its FP32 accumulator of tokens
// kWideSplit .. N - 1 and the tile's split record, then (after its partner's pair tag, the staged
// pair epilogue) the RS records of tokens 0 .. kWideSplit - 1.
template <class Ctx_>
__device__ void oproj_opb_w(const Ctx_ &c, UnitState &u, const tp7m_oproj::OprojArgs &a) {
  namespace un = attn::unit;
  namespace to = tp7m_oproj;
  const int n = c.shape.n_tokens;
  to::OprojUnit uu;
  if (!to::wide_unit_of(n, c.cta, uu))
    return;
  const uint32_t base = smem_u32(c.smem);
  auto bar = [&](int i) { return smem_u32(&g_tp7m_opb_bars[i]); };
  const uint8_t *pages = to::unit_a_pages(a, uu);
  const int np = to::unit_pages(uu).npages, kpage0 = to::unit_pages(uu).page0;
  const uint32_t *gw0 = to::o_image_word(a.arena, a.n_requests, 0),
                 *gw1 = to::o_image_word(a.arena, a.n_requests, 1);
  const uint32_t gt0 = counter_target(to::o_image_group_arrivals(n, 0), a.use);
  const uint32_t gt1 = counter_target(to::o_image_group_arrivals(n, 1), a.use);
  const uint8_t *imc = a.arena + arena::kOImg, *ims = a.arena + arena::kOImgSf;
  if (c.warp >= kConsumerWarps) {
    const int ptid = c.tid - kConsumerThreads;
    if (ptid == 0) {
      // the row-scale rows of the pages in the A slots (pages 0 .. 2: their slot copies, issued at
      // the end of ITEM, carry the codes only, opb::kSlot; the item-less CTAs' prefetch,
      // oproj_rest_l2_prefetch_w, starts at page 3), which the feed loads right after the O-image
      // gate: from L2 instead of a cold HBM round trip (weights of this call's own unit)
#pragma unroll 1
      for (int j = 0; j < opb::kNS && j < np; ++j)
        prefetch_l2_bulk(pages + size_t(j) * un::kPageBytes + un::kPageSfOff,
                         un::kPageBytes - un::kPageSfOff);
      const uint64_t pol = l2_evict_first();
#pragma unroll 1
      for (int j = u.oproj_pf; j < np; ++j) {
        const uint32_t s = uint32_t(j) % uint32_t(opb::kNS), k = uint32_t(j) / uint32_t(opb::kNS);
        if (k > 0u)
          mbar_wait(bar(opb::kMma + int(s)),
                    (k - 1u) & 1u); // the slot's previous page: its MMA commit
        const uint32_t full = bar(opb::kAFull + int(s));
        mbar_arrive_expect_tx(full, opb::kSlot);
        bulk_g2s_hint(base + opb::a_off(s), pages + size_t(j) * un::kPageBytes, opb::kSlot, full,
                      pol);
      }
    } else if (ptid == 32) {
      // both group words polled together (two relaxed loads in flight per poll, one L2 round trip),
      // then the operand fence (fence.acquire.gpu: the acquire pattern of the relaxed reads that
      // observed both targets, and the async-proxy fence)
      while (true) {
        const uint32_t v0 = ld_relaxed_gpu(gw0), v1 = ld_relaxed_gpu(gw1);
        if (counter_reached(v0, gt0) && counter_reached(v1, gt1))
          break;
        __nanosleep(32);
      }
      un::operand_fence();
#pragma unroll 1
      for (int j = 0; j < np; ++j) {
        const uint32_t s = uint32_t(j) % uint32_t(opb::kNS), k = uint32_t(j) / uint32_t(opb::kNS);
        if (k > 0u)
          mbar_wait(bar(opb::kMma + int(s)),
                    (k - 1u) & 1u); // the stage's previous page: its MMA commit
        const uint32_t full = bar(opb::kBFull + int(s)), dst = base + opb::bw_off(s);
        mbar_arrive_expect_tx(full, uint32_t(n) * 256u);
        const int page = kpage0 + j;
#pragma unroll
        for (int q = 0; q < 2; ++q)
          bulk_g2s(dst + uint32_t(q) * un::kWKblkPitch,
                   imc + size_t(2 * page + q) * size_t(kNCap) * 128, uint32_t(n) * 128u, full);
      }
    }
    __syncwarp();
    return;
  }
  const int warp = c.warp, lane = c.lane, tid = c.tid;
  const uint32_t tmem = c.tmem;
  const int n1 = n - un::kNPass;
  if (warp < 4) {
    // every feed lane polls both group words together (two relaxed loads in flight), then its
    // fence.acquire.gpu (the acquire pattern of the relaxed reads that observed both targets): the
    // image's token scales below are loaded after it
    while (true) {
      const uint32_t v0 = ld_relaxed_gpu(gw0), v1 = ld_relaxed_gpu(gw1);
      if (counter_reached(v0, gt0) && counter_reached(v1, gt1))
        break;
      __nanosleep(32);
    }
    fence_acquire_gpu();
    const uint32_t quarter = uint32_t(warp * 32) << 16;
    // the scale loads of a page are issued one page ahead (the big PROJ pass's feed pattern): the
    // row scales of the unit's Wo page (weights: the end-of-ITEM slot copies of pages 0 .. 2 carry
    // their codes only, their row scales are L2-prefetched by producer thread 0 at this phase's
    // start; pages 3.. whole by the item-less CTAs' L2 prefetch) and the image's token scales (this
    // call's O image, after every feed lane's acquire of both O-image words above), so a page's
    // bank stores do not wait for a load round trip issued after the previous page's arrival (no
    // serial chain of one L2 round trip per page)
    uint2 xa[4], xb[4], xc;
    const auto sf_load = [&](int jj, uint2(&ya)[4], uint2(&yb)[4], uint2 &yc) {
      const uint8_t *ga = pages + size_t(jj) * un::kPageBytes + un::kPageSfOff;
      const uint8_t *gb = ims + size_t(kpage0 + jj) * size_t(kNCap) * 8u;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        ya[q] = __ldg(reinterpret_cast<const uint2 *>(ga) + 32 * q + lane);
        yb[q] = __ldcg(reinterpret_cast<const uint2 *>(gb) + 32 * q + lane);
      }
      yc = lane < n1 ? __ldcg(reinterpret_cast<const uint2 *>(gb) + un::kNPass + lane)
                     : make_uint2(0u, 0u);
    };
    sf_load(0, xa, xb, xc);
#pragma unroll 1
    for (int j = 0; j < np; ++j) {
      const uint32_t s = uint32_t(j) % uint32_t(opb::kNS), k = uint32_t(j) / uint32_t(opb::kNS);
      uint2 ya[4], yb[4], yc;
      if (j + 1 < np)
        sf_load(j + 1, ya, yb, yc);
      if (k > 0u)
        mbar_wait(bar(opb::kMma + int(s)), (k - 1u) & 1u);
      attn::tc_fence_after();
      uint32_t va[8];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        va[q] = xa[q].x;
        va[4 + q] = xa[q].y;
      }
      attn::tmem_st_x8(tmem + quarter + un::kTmemSfa + s * un::kTmemSfBank, va);
      const uint32_t wb[16] = {xb[0].x, xb[1].x, xb[2].x, xb[3].x, xc.x, 0u, 0u, 0u,
                               xb[0].y, xb[1].y, xb[2].y, xb[3].y, xc.y, 0u, 0u, 0u};
      attn::tmem_st_x16u(tmem + quarter + un::kTmemSfb + s * un::kSfbMBank, wb);
      attn::tc_st_wait();
      attn::tc_fence_before();
      __syncwarp();
      if (lane == 0)
        mbar_arrive(bar(opb::kSf + int(s)));
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        xa[q] = ya[q];
        xb[q] = yb[q];
      }
      xc = yc;
    }
  } else if (warp == 6) {
    { // all 32 lanes of the MMA warp (consumer warp 6, as oproj_opb), converged: each MMA / commit
      // issued once by an elected lane (issue_page_w)
      attn::tc_fence_after();
      const int nm = un::mma_n(n);
#pragma unroll 1
      for (int j = 0; j < np; ++j) {
        const uint32_t s = uint32_t(j) % uint32_t(opb::kNS), k = uint32_t(j) / uint32_t(opb::kNS);
        mbar_wait(bar(opb::kAFull + int(s)), k & 1u);
        mbar_wait(bar(opb::kBFull + int(s)), k & 1u);
        mbar_wait(bar(opb::kSf + int(s)), k & 1u);
        attn::tc_fence_after();
        un::issue_page_w(tmem, base + opb::a_off(s), base + opb::bw_off(s),
                         tmem + un::kTmemSfa + s * un::kTmemSfBank,
                         tmem + un::kTmemSfb + s * un::kSfbMBank, j == 0, nm);
        attn::tc_commit_elect(bar(opb::kMma + int(s)));
      }
      attn::tc_commit_elect(bar(opb::kAccFull));
    }
    __syncwarp();
  } // no retire lane (as oproj_opb)
  attn::tc_bar_wait(bar(opb::kAccFull), 0u); // the CTA's only wide unit: phase 0
  attn::tc_fence_after();
  uint32_t *w0 = to::pair_word(a.arena, a.n_requests, 0),
           *w1 = to::pair_word(a.arena, a.n_requests, 1);
  const uint32_t acc_s = tmem + (uint32_t(warp & 3) * 32u << 16) + un::kTmemAcc;
  const int row = 32 * (warp & 3) + lane;
  // Split pair epilogue: the tile's RS records of tokens 0 .. kWideSplit - 1 come from the kh = 0
  // unit, those of tokens kWideSplit .. N - 1 from the kh = 1 unit, so the call's RS stores run on
  // all 112 wide CTAs, not on the 56 kh = 0 ones alone. Hand-offs (both units arrive before they
  // wait, one unit per CTA: live):
  //   kh = 1 -> kh = 0: its FP32 accumulator of tokens < kWideSplit at the FP32 slot (token, 128
  //     tile + row) of the pair buffer (bytes [0, 4 kH kWideSplit)), then the tile's pair tag and
  //     pair words 0 and 1 with their per-call counts;
  //   kh = 0 -> kh = 1: its FP32 accumulator of tokens >= kWideSplit at the same slots (bytes [4 kH
  //     kWideSplit, 4 kH N), disjoint from the kh = 1 partials), then the tile's epoch-tagged split
  //     record (to::wide_split_rec; no counter arrival).
  // Both sides form RN(kh0 FP32 accumulator + kh1 FP32 accumulator), the same formula for every
  // token, over the K halves of unit_pages (pages 0..7 / 8..14: the K ranges of the calls N > 144
  // and of the whole-range kernel).
  float *fslice = a.panel + size_t(uu.tile) * un::kTile;
  uint8_t *srec = to::wide_split_rec(a.panel, uu.tile);
  // the kh = 1 -> kh = 0 FP32 partial of tokens < kWideSplit at fslice[token kH + row] (the tile's
  // FP32 slots of tokens 0 .. kWideSplit - 1, below the kh = 0 hand-off of tokens >= kWideSplit)
  if (uu.kh == 1) {
    const un::EpiStoreF32 st{fslice, kH};
    // tokens 0 .. kWideSplit - 1 (96); 48 per warp group: group h = warp >> 2 stores tokens 32 h ..
    // 32 h + 31, then 64 + 16 h .. + 15, so the pair tag (after the consumer barrier below) waits
    // for 1.5 chunks of stores instead of 2 (each token of 0 .. 95 stored once, by the same rows)
    static_assert(to::kWideSplit == 96,
                  "the kh = 1 FP32 partial: a 32-token and a 16-token chunk per warp group");
    {
      const int h = warp >> 2;
      float v0[32];
      attn::tmem_ld_x32(acc_s + uint32_t(32 * h), v0);
      attn::tc_ld_wait();
      st(row, 32 * h, 32, v0);
      float v1[16];
      attn::tmem_ld_x16(acc_s + uint32_t(64 + 16 * h), v1);
      attn::tc_ld_wait();
#pragma unroll
      for (int i = 0; i < 16; ++i) // tokens 64 + 16 h .. + 15
        fslice[size_t(64 + 16 * h + i) * size_t(kH) + size_t(row)] = v1[i];
    }
    consumer_sync(); // every consumer thread's slice stores precede the releases
    if (tid == 7 * 32) {
      // the tile's pair tag first (its kh = 0 partner waits it), then the counter model's pair-word
      // arrivals
      to::pair_rec_publish(to::pair_tag_rec(a.panel, 0, uu.tile), uint32_t(uu.tile),
                           to::kPairTagMagic, a.epoch);
      // the publish's fence.release.gpu is the release fence of both arrivals (relaxed adds after
      // it: release patterns; a red.release on each word would put a fence per word behind the tag
      // store and the first add)
      red_relaxed_gpu_add(w0, 1u);
      red_relaxed_gpu_add(w1, 1u);
    }
    // the partner kh = 0 unit's FP32 accumulator of tokens >= kWideSplit (another CTA's generic
    // stores): every lane polls the tile's split record until it carries this call's epoch (and its
    // check words), then its fence.acquire.gpu
    {
      uint64_t lo, hi;
      ld_rec_gpu(srec, lo, hi);
      while (uint32_t(hi >> 32) != a.epoch || uint32_t(lo) != uint32_t(uu.tile) ||
             uint32_t(lo >> 32) != to::rec_tag_nan(a.epoch) ||
             uint32_t(hi) != to::kWideSplitMagic) {
        __nanosleep(32);
        ld_rec_gpu(srec, lo, hi);
      }
      asm volatile("fence.acquire.gpu;" ::: "memory");
    }
    const to::RsRecords rec{a.owners[to::tile_owner(uu.tile)], a.rank, a.epoch, 0,
                            to::tile_chunk0(uu.tile)};
    un::staged_epilogue_pair_hi(acc_s, row, to::kWideSplit, n, base + opb::kWStaging, fslice, kH,
                                rec, tid, warp);
    attn::tc_fence_before();
    __syncwarp();
    if (lane == 0)
      mbar_arrive(bar(opb::kAccFree));
  } else {
    // the first poll of the partner's pair tag goes out here, ahead of the FP32 hand-off below (its
    // result is read only by the wait after the split record, pair_rec_wait_pre): the kh = 1
    // partner, one page shorter, may have published the tag by then, so the wait adds no round
    // trip after the split record; a tag not yet there is polled on. The split record is published
    // before the wait (the unit's only wait).
    const uint8_t *ptag = to::pair_tag_rec(a.panel, 0, uu.tile);
    uint64_t tlo, thi;
    ld_rec_gpu(ptag, tlo, thi);
    {
      // the FP32 accumulator of tokens kWideSplit .. N - 1 for the kh = 1 unit: warps 0..3 tokens
      // kWideSplit + 64 m .., warps 4..7 kWideSplit + 32 + 64 m ..
#pragma unroll 1
      for (int t0 = to::kWideSplit + 32 * (warp >> 2); t0 < n; t0 += 64) { // warp-uniform
        float v0[32];
        attn::tmem_ld_x32(acc_s + uint32_t(t0), v0);
        attn::tc_ld_wait();
#pragma unroll
        for (int i = 0; i < 32; ++i)
          if (t0 + i < n)
            fslice[size_t(t0 + i) * size_t(kH) + size_t(row)] = v0[i];
      }
      consumer_sync(); // every consumer thread's FP32 stores precede the record (release pattern:
                       // fence, then the store)
      if (tid == 7 * 32) {
        fence_release_gpu();
        st_rec_gpu(srec, uint32_t(uu.tile), to::rec_tag_nan(a.epoch), to::kWideSplitMagic, a.epoch);
      }
    }
    const to::RsRecords rec{a.owners[to::tile_owner(uu.tile)], a.rank, a.epoch, 0,
                            to::tile_chunk0(uu.tile)};
    // the partner kh = 1 unit's pair tag only (it follows that unit's slice stores and consumer
    // barrier), not pair word 0 at all 56 kh = 1 arrivals of the call; both pair words get their
    // arrivals as well (the counter model)
    const auto wait = [&]() { // its first poll issued above
      to::pair_rec_wait_pre(ptag, uint32_t(uu.tile), to::kPairTagMagic, a.epoch, tlo, thi);
    };
    // the kh = 1 partner's FP32 partial of tokens < kWideSplit (fslice): the tag wait, loads one
    // 64-token group ahead, adds, staging and records
    float pn[32];
    un::staged_epilogue_pair_pre(row, to::kWideSplit, wait, fslice, kH, warp, pn);
    un::staged_epilogue_pair_post(acc_s, row, to::kWideSplit, base + opb::kWStaging, fslice, kH,
                                  rec, tid, warp, pn);
    attn::tc_fence_before();
    __syncwarp();
    if (lane == 0)
      mbar_arrive(bar(opb::kAccFree));
  }
}

template <class Ctx_> __device__ void phase_oproj(const Ctx_ &c, UnitState &u) {
  const tp7m_oproj::OprojArgs a =
      tp7m_oproj::oproj_args(*c.ix, c.shape.n_tokens, c.shape.n_requests, c.epoch, c.use);
  if (attn::unit::wide_call(c.shape.n_tokens)) {
    // N = 136 / 144: one wide unit per (tile, kh) on CTAs 0..111 (ia_tp7m_oproj.cuh), on the opb
    // pipeline (oproj_opb_w: three A slots, three 144-row B stages): its B stages and staging cover
    // op scratch [0, 90,112), which includes the producer OWNER slab, so a CTA barrier ends the
    // phase before either OWNER worker touches its slab (every role reaches it: the producers once
    // their pages and B stages are issued, the consumers once their unit completed; no wait of
    // either depends on this CTA's OWNER work)
    oproj_opb_w(c, u, a);
    __syncthreads();
    return;
  }
  // every other call of the instance: the own-pipeline pass (N > kWRows; three A slots, three B
  // stages)
  oproj_opb(c, u, a);
  if (c.warp < kConsumerWarps)
    consumer_sync();
}

static_assert(tp7m_owner::kOwnerConsSlabBytes <= attn::unit::kBStageEnd &&
                  attn::unit::kWStagingOff + attn::unit::kStagingBytes <= kOpScratchBytes &&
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
