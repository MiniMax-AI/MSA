#pragma once
// PROJ phase of the layer kernel (ranks 1..7): the Q / K projections of the call's tokens as
// tcgen05 units (ia_attn_unit.cuh) over the xq image, the FP32 accumulator's partial sum per K
// split into the PROJ partial blocks (ia_tp7m_regions.h: each block's FP32 slot; EpiStoreF32), one
// release arrival per (unit, pass) on the pass's kCntProjUnit line, word = head. Units
// (ia_tp7m_policy.h placement):
//   main  u < 136: tile u / 4 of the main table (MegaArgs::qk_unit_pages of the main arguments:
//         tiles 2 h, 2 h + 1 = Q head h < 16, tiles 32, 33 = the K head), K split u % 4 = pages 7
//         (u % 4) .. + 6; partial at the main arena qk_part_unit_off(tok, tile / 2, u % 4, tile %
//         2), arrival on the main arena (8 per head and pass);
//   tail  tu < 28 ta (ta = the tail arguments' active_heads): tile tu / 14 of the tail table (tiles
//         2 t, 2 t + 1 = tail head t), K split tu % 14 = pages 2 (tu % 14), + 1; partial at the
//         tail arena qk_part_tail_off(tok, tile / 2, tu % 14, tile % 2), arrival on the tail arena
//         (28 per head and pass).
// Every unit runs one pass per 128 tokens (the pass's tokens are the MMA N, rounded up to 16:
// mma_n; columns beyond the tokens are not stored). A CTA runs, per pass, its tail unit and then
// its main unit when it has both (CTAs 0 .. 47, unit_at), else its one main unit or its tail units;
// producers and consumers walk the same list. The B gate of every pass: the X-ready line (one of
// the replicas, by CTA) >= 2 N x use, then the operand fence (the image was stored by other CTAs'
// generic stores; polled and fenced once per call by ptid 32, the thread that issues every B
// stage). The first min(2, pages) A pages of a unit are issued ahead of its pass (weights only,
// kPfGate below); the pass then issues the unit's next pages into free ring slots at once (only the
// B stages wait for the gate), so up to the ring's four slots of weights are in flight before the
// gate on a CTA whose ring is free (the NORM CTAs issue theirs after their task, every other CTA at
// the PROJ start, a single-unit CTA its second pair once its first page landed; no timed hold). On
// a CTA with two or more units (CTAs 0 .. 47: the tail unit, then the main unit; the tail CTAs 136
// .. 147: three tail units) the second unit's first two pages enter the ring together with the
// first unit's, i.e. also before the gate (the ring's four slots, in the consumers' page order).
// Single accumulator, register epilogue: each consumer thread stores its rows of the pass, a
// consumer barrier, then the gpu-scope release arrival of consumer warp 7's lane 0
// (kLateReleaseTid, ia_tp7m_body.cuh), which has no role in a pass before its epilogue:
// red.async.release.gpu (ia_m3_sync.cuh: the same release semantics, the thread not blocked on
// MEMBAR.ALL.GPU).
#include "ia_tp7m_body.cuh"

namespace m3ia {
namespace tp7m {
namespace proj {

namespace un = attn::unit;
namespace ug = unit_geom;
namespace pol = tp7m_policy;

static_assert(
    pol::kProjTailKSplits == ug::kQkTailKSplits && pol::kProjMainUnits == ug::kQkMainUnits &&
        ug::kQkMainTiles == 2 * (kMaxHeads + 1) && ug::kQkTailTiles == 2 * kTailMaxHeads &&
        arena::kQkPartTok % 4 == 0 && kCntProjUnitLines * ug::kPassTokens == kNCap,
    "PROJ tables: two tiles per head (main: 16 Q heads + the K head), one counter line per pass");

// The CTA's units of every pass: its main unit (-1: none), then the tail units tail0 .. tail0 +
// tail_n - 1.
struct CtaUnits {
  int main;
  int tail0, tail_n;
  __device__ __forceinline__ int count() const { return (main >= 0 ? 1 : 0) + tail_n; }
};
__device__ __forceinline__ CtaUnits cta_units(int cta, int ta) {
  const int tail_units = ug::qk_tail_units(ta);
  CtaUnits u{-1, 0, 0};
  if (cta < pol::kProjMainUnits) {
    u.main = cta;
    const int tu = pol::kProjTailOnTailCtas + cta;
    if (tu < tail_units) {
      u.tail0 = tu;
      u.tail_n = 1;
    }
  } else {
    const int t0 = (cta - pol::kProjTailCta0) * pol::kProjTailPerCta;
    const int n = tail_units - t0;
    u.tail0 = t0;
    u.tail_n = n < 0 ? 0 : (n > pol::kProjTailPerCta ? pol::kProjTailPerCta : n);
  }
  return u;
}

// Unit i of the CTA's list in pass `pass`: its pages, the partial block of the pass's first token
// and its counter word.
struct Unit {
  const uint8_t *pages;
  int page0, npages;
  float *out;     // (pass token 0, head, K split, half, row 0) of the unit's arena
  uint32_t *word; // the (pass, head) word of the unit's arena
};
// A CTA with a main and a tail unit (CTAs 0 .. 47) runs its 2-page tail unit first, then its 7-page
// main unit: the tail heads' 14 K splits (which gate the tail heads' QKFIN jobs and through them
// every item's Q^T) then end after 2 pages on those CTAs, not after 9; numerics-neutral (a unit's
// partial depends on its own pages only).
template <class Ctx_>
__device__ __forceinline__ Unit unit_at(const Ctx_ &c, const CtaUnits &cu, int i, int pass) {
  const int tok0 = pass * ug::kPassTokens, b = c.shape.n_requests;
  const bool tail_first = cu.main >= 0 && cu.tail_n > 0;
  if (cu.main >= 0 && i == (tail_first ? cu.tail_n : 0)) {
    const ug::UnitPages up = ug::qk_main_unit(cu.main);
    const int head = up.tile / 2, half = up.tile % 2, ks = cu.main % ug::kQkMainKSplits;
    return Unit{c.ix->qk_unit_pages + ug::table_page_off(up.tile, up.page0, ug::kQkPages), up.page0,
                up.npages,
                reinterpret_cast<float *>(c.arena + arena::qk_part_unit_off(tok0, head, ks, half)),
                Counter::at(c.arena, b, kCntProjUnit + pass).word + head};
  }
  const int tu = cu.tail0 + (tail_first ? i : i - (cu.main >= 0 ? 1 : 0));
  const ug::UnitPages up = ug::qk_tail_unit(tu);
  const int head = up.tile / 2, half = up.tile % 2, ks = tu % ug::kQkTailKSplits;
  return Unit{
      c.ir->qk_unit_pages + ug::table_page_off(up.tile, up.page0, ug::kQkPages), up.page0,
      up.npages,
      reinterpret_cast<float *>(c.tail_arena + arena::qk_part_tail_off(tok0, head, ks, half)),
      Counter::at(c.tail_arena, b, kCntProjUnit + pass).word + head};
}

} // namespace proj

// The entry's early page (ia_tp7m_body.cuh, all four producer warps of a
// tp7m_policy::proj_early_cta CTA, before the grid wait): page 0 of the CTA's first unit (pass 0),
// the same ring item and copy phase_proj's produce_a would issue first; returns the pages issued
// (0: no unit). Reads only the kernel parameters and the packed weight pages.
static_assert(unit_geom::kQkPages / unit_geom::kQkMainKSplits >= 2 &&
                  unit_geom::kQkPages / unit_geom::kQkTailKSplits >= 2,
              "every PROJ unit has two pre-gate pages (pf = 2), so the early page 0 is followed by "
              "page 1 at the PROJ start");
template <class Ctx_> __device__ int proj_issue_early(const Ctx_ &c, Producer &p) {
  const proj::CtaUnits cu = proj::cta_units(c.cta, c.ir->active_heads);
  if (cu.count() == 0)
    return 0;
  const proj::Unit w = proj::unit_at(c, cu, 0, 0);
  if (w.npages < 1)
    return 0;
  attn::unit::produce_a(p, w.pages, 0, 1);
  // A CTA with a tail unit and a main unit (CTAs 0 .. 47 at ta = 3: the late heads 0 .. 5, whose
  // QKFIN jobs every item's Q^T waits for) holds the tail unit's two pages and the main unit's
  // first two in its ring before the X-ready gate; the main unit's pages 2 .. 6 enter the ring only
  // after the gate, as the MMAs free the slots. One producer thread (ptid 96: lane 0 of producer
  // warp 11) bulk-prefetches those five pages (contiguous in the main table) into L2 here, at the
  // CTA's entry: these CTAs land first (the lowest CTA indices take the first SMs the predecessor
  // frees), ahead of the NORM CTAs' row reads. Weights only (the layer's packed pages: no kernel
  // writes them), no store, no wait; nothing waits for the prefetch, and the ring copies of the
  // pages are unchanged.
  if (cu.main >= 0 && cu.tail_n > 0 && p.ptid == 96) {
    const proj::Unit m = proj::unit_at(c, cu, cu.tail_n, 0);
    constexpr int kPre = 2; // the main unit's pre-gate pages (pre_next in phase_proj)
    if (m.npages > kPre)
      prefetch_l2_bulk(m.pages + size_t(kPre) * attn::unit::kPageBytes,
                       uint32_t(m.npages - kPre) * attn::unit::kPageBytes);
  }
  return 1;
}
template <class Ctx_> __device__ void phase_proj(const Ctx_ &c, UnitState &u) {
  namespace un = attn::unit;
  compact_phase_begin_preinit(u.bs, u.cs); // the compact barriers were initialized at the entry
  const int n = c.shape.n_tokens;
  const proj::CtaUnits cu = proj::cta_units(c.cta, c.ir->active_heads);
  const int units = cu.count();
  if (units == 0)
    return;
  const int passes = (n + unit_geom::kPassTokens - 1) / unit_geom::kPassTokens;
  const uint32_t bstage_s = smem_u32(c.smem) + un::kBStageOff;
  if (c.warp >= kConsumerWarps) {
    const Counter ready = rep_counter(c.arena, c.shape.n_requests, c.cta);
    const uint32_t target = counter_target(x_ready_arrivals(n), c.use);
    // the gate's poll (producer warp 9 as a whole, ptid 32 .. 63, in produce_pass; ptid 32 issues
    // every unit's B stages), no sleep; once per call: after the first unit's acquire and operand
    // fence the X-ready target of the call stays reached and those fences order every later bulk
    // copy of the same thread (the next unit's B stages) behind the image's arrivals. A single-unit
    // CTA without a NORM task (a main unit of the heads that QKFIN's order takes before the late
    // heads 0 .. 5) issues its first pre-gate page pair at the PROJ start and its second pair once
    // the first pair's first page landed (its ring full barrier: an event, not a duration), so
    // fewer of its pages compete with the NORM rows' reads (x, residual, gamma: on the X-ready
    // critical path) in the HBM queues at the call's start; the held pages still enter the ring
    // before the X-ready gate. A CTA with two or more units (CTAs 0 .. 47: a tail unit, then the
    // main unit of a late head; the tail CTAs 136 ..: three tail units) is not held: its units gate
    // the tail heads' and the late heads' QKFIN jobs, which every item's Q^T waits for, so holding
    // them as well lengthens the critical path at B = 5..8. The wait observes the phase of a
    // page this CTA's producers issued themselves (copy and all four warps' arrivals, produce_a)
    // before it, and the slot's next phase needs the consumers' release of that page, which follows
    // the wait's phase: no thread can pass the phase it waits for.
    const int ntok_cta = tp7m_policy::norm_token_of_cta(c.cta);
    const bool hold = ntok_cta < 0 || ntok_cta >= n;
    auto wait_landed = [&](uint32_t item) {
      mbar_wait(u.prod.ring.full_s + (item & (kRingSlots - 1)) * 8u, (item >> 2) & 1u);
    };
    bool gated = false;
    auto gate = [&]() {
      if (gated)
        return;
      while (!counter_reached(ld_relaxed_gpu(ready.word), target)) {
      }
      un::operand_fence();
      gated = true;
    };
#pragma unroll 1
    for (int pass = 0; pass < passes; ++pass) {
      int pre_next = 0; // A pages of unit i + 1 already in the ring (issued with unit i's, before
                        // unit i's gate)
#pragma unroll 1
      for (int i = 0; i < units; ++i) {
        const proj::Unit w = proj::unit_at(c, cu, i, pass);
        // two pages ahead of the pass (the scale feed's minimum); the pass issues the next ones
        // into free ring slots without waiting for the gate (up to four in flight before it)
        constexpr int kPfGate = 2;
        int pf = w.npages < kPfGate ? w.npages : kPfGate;
        const int early = (pass == 0 && i == 0) ? u.proj_early
                                                : 0; // pages issued at the entry (proj_issue_early)
        const uint32_t first_item =
            u.prod.item - uint32_t(early); // ring item of this unit's first page
        if (pre_next > 0) {
          pf = pre_next; // this unit's first pages entered the ring with the previous unit's
          pre_next = 0;
        } else {
          un::produce_a(u.prod, w.pages, early, pf);
        }
        // a CTA with a tail and a main unit (CTAs 0 .. 47, tail unit first): the main unit's first
        // pages enter the ring with the tail unit's, before the gate (the ring's slots: the tail
        // unit's pf pages + these), so its pages after the gate are 5 instead of 7 (ring order =
        // the consumers' page order: tail pages, then the main unit's)
        if (i == 0 && i + 1 < units) {
          const proj::Unit w1 = proj::unit_at(c, cu, i + 1, pass);
          const int room = kRingSlots - pf;
          pre_next = w1.npages < kPfGate ? w1.npages : kPfGate;
          pre_next = pre_next < room ? pre_next : room;
          if (pre_next >=
              2) { // the pass needs prefetched >= 2 (produce_pass), else the normal order
            un::produce_a(u.prod, w1.pages, 0, pre_next);
          } else {
            pre_next = 0;
          }
        }
        const int tok0 = pass * unit_geom::kPassTokens;
        const un::BImage img{c.arena + arena::kXqTc,
                             c.arena + arena::kXqTcSf,
                             kNCap,
                             w.page0,
                             tok0,
                             n - tok0 < unit_geom::kPassTokens ? n - tok0 : unit_geom::kPassTokens};
        // a single-unit CTA without a NORM task: its next pre-gate pages (the pass's first in-loop
        // pages, issued by ptid 0 of warp 8) once its first page landed, by a wait of producer
        // warps 8, 10, 11 before the pass; warp 9 (ptid 32 .. 63: the gate poll, the B stages)
        // enters the pass at once. Whole warps only (a thread of a warp held alone inside the pass
        // can fall two ring phases behind)
        if (hold && pass == 0 && i == 0 && units == 1 && u.prod.ptid / 32 != 1)
          wait_landed(
              first_item +
              uint32_t(
                  early)); // the first page issued at the PROJ start (page 1 after an early page)
        un::produce_pass(u.prod, u.bs, bstage_s, w.pages, w.npages, pf, img, gate);
      }
    }
  } else {
#pragma unroll 1
    for (int pass = 0; pass < passes; ++pass)
#pragma unroll 1
      for (int i = 0; i < units; ++i) {
        const proj::Unit w = proj::unit_at(c, cu, i, pass);
        const int tok0 = pass * unit_geom::kPassTokens;
        const int ntok = n - tok0 < unit_geom::kPassTokens ? n - tok0 : unit_geom::kPassTokens;
        un::consume_pass(u.cons, u.cs, u.bars, bstage_s, c.tmem, w.npages, ntok,
                         un::EpiStoreF32{w.out, int(arena::kQkPartTok / 4)}, c.lane, c.warp);
        // every consumer thread's partial stores precede the release (the consumer barrier, then
        // the gpu-scope release reduction, which does not block this thread)
        consumer_sync();
        if (c.tid == kLateReleaseTid)
          red_async_release_gpu_add(w.word, 1u);
      }
  }
}

} // namespace tp7m
} // namespace m3ia
