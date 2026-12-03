#pragma once
// PROJ phase of the layer kernel (ranks 1..7): the Q / K projections of the call's tokens as
// tcgen05 units (ia_attn_unit.cuh) over the xq image, FP32 partial sums per K split into the PROJ
// partial blocks (ia_tp7m_regions.h), one release arrival per (unit, pass) on the pass's
// kCntProjUnit line, word = head. Units (ia_tp7m_policy.h placement):
//   main  u < 136: tile u / 4 of the main table (MegaArgs::qk_unit_pages of the main arguments:
//         tiles 2 h, 2 h + 1 = Q head h < 16, tiles 32, 33 = the K head), K split u % 4 = pages 7
//         (u % 4) .. + 6; partial at the main arena qk_part_unit_off(tok, tile / 2, u % 4, tile %
//         2), arrival on the main arena (8 per head and pass);
//   tail  tu < 28 ta (ta = the tail arguments' active_heads): tile tu / 14 of the tail table (tiles
//         2 t, 2 t + 1 = tail head t), K split tu % 14 = pages 2 (tu % 14), + 1; partial at the
//         tail arena qk_part_tail_off(tok, tile / 2, tu % 14, tile % 2), arrival on the tail arena
//         (28 per head and pass).
// K chains, the same at every N = 16 / 24 / 32 (G = 8 / 4) of this instance (8 K32 steps per page;
// dual passes, below): a main unit's 7 pages as two sub-accumulator chains of 4 and 3 pages (32 and
// 24 K32 steps), a tail unit's 2 pages as 1 + 1 (8 + 8 K32 steps), each pair summed with
// round-to-nearest in FP32; QKFIN sums the 4 main / 14 tail K-split partials in FP32 in split order
// (ia_tp7m_qkfin.cuh) and rounds once to BF16.
// Every unit runs one pass per 128 tokens (the pass's tokens are the MMA N: on the compact B stages
// of this instance mma_n of the pass width (16, 24 or 32 tokens: N = 16 / 24 / 32), else 128;
// columns beyond the tokens are not stored). A CTA runs, per pass, its tail units and then its main
// unit; producers and consumers walk the same list. The B gate of every pass: the X-ready line (one
// of the replicas, by CTA) >= 2 N x use, polled and fenced once per call by each gate lane (or left
// on the CTA's X-ready gate flag, set by a gate lane that saw the line at target: ia_attn_unit.cuh
// gate_wait), then the operand fence (the image was stored by other CTAs' generic stores). The
// first min(4, pages) A pages of a unit enter the ring before its gate (3 for the CTA's first unit
// of more than 4 pages, except on the K head's CTAs 128 .. 135; a 2-page first unit lets the second
// unit's first pages in with it; weights only). Two accumulators (TMEM [0, 128) / [128, 256),
// alternating per unit pass; every pass a dual pass, its even and odd pages in two sub-accumulators
// of its accumulator from two MMA lanes, summed with round-to-nearest in the epilogue), register
// epilogue (kSplitEpi): each storing thread stores its rows of the pass; a unit before the CTA's
// last (rel_by_w11: every such unit of this instance): the epilogue on consumer warps 4..7, their
// bar.arrive on kBarRel0 + i (160 threads), then producer warp 11 lane 1's red.release.gpu after
// its bar.sync (lane 1: lane 0 issues the ring copies of slot 3); the CTA's last unit: the epilogue
// on all eight consumer warps (half-pass chunks), named barrier 9 (kBarProjEpi, 256 threads), then
// consumer warp 7 lane 0 (thread 224) makes its release as its PROJ role ends, before its QKFIN
// task (attention_body; at the split PROJ -> ITEM boundary only the producer warps meet, at named
// barrier 14, kBarProjItem).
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

// The CTA's units of every pass: the tail units tail0 .. tail0 + tail_n - 1, then its main unit
// (-1: none).
struct CtaUnits {
  int main;
  int tail0, tail_n;
  __device__ __forceinline__ int count() const { return (main >= 0 ? 1 : 0) + tail_n; }
};
__device__ __forceinline__ CtaUnits cta_units(int cta, int ta, int n_tokens) {
  const int tail_units = ug::qk_tail_units(ta);
  CtaUnits u{-1, 0, 0};
  if (cta < pol::kProjMainUnits) {
    u.main = cta;
    const int tu = pol::proj_main_cta_tail(cta, n_tokens);
    if (tu < tail_units) {
      u.tail0 = tu;
      u.tail_n = 1;
    }
  } else {
    const int per = pol::proj_tail_per_cta(n_tokens);
    const int t0 = (cta - pol::kProjTailCta0) * per;
    const int n = tail_units - t0;
    u.tail0 = t0;
    u.tail_n = n < 0 ? 0 : (n > per ? per : n);
  }
  return u;
}

// Unit i of the CTA's list in pass `pass`: its pages, the partial block of the pass's first token
// and its counter word. The list holds the tail units first, then the main unit (tail-first: on a
// CTA with a main and a tail unit the tail head's 2-page unit, whose head waits for 28 units and
// sums 14 K-split partials in QKFIN, leaves first). Producers and consumers walk the same list.
struct Unit {
  const uint8_t *pages;
  int page0, npages;
  float *out;     // (pass token 0, head, K split, half, row 0) of the unit's arena
  uint32_t *word; // the (pass, head) word of the unit's arena
};
template <class Ctx_>
__device__ __forceinline__ Unit unit_at(const Ctx_ &c, const CtaUnits &cu, int i, int pass) {
  const int tok0 = pass * ug::kPassTokens, b = c.shape.n_requests;
  if (cu.main >= 0 && i == cu.tail_n) {
    const ug::UnitPages up = ug::qk_main_unit(cu.main);
    const int head = up.tile / 2, half = up.tile % 2, ks = cu.main % ug::kQkMainKSplits;
    return Unit{c.ix->qk_unit_pages + ug::table_page_off(up.tile, up.page0, ug::kQkPages), up.page0,
                up.npages,
                reinterpret_cast<float *>(c.arena + arena::qk_part_unit_off(tok0, head, ks, half)),
                Counter::at(c.arena, b, kCntProjUnit + pass).word + head};
  }
  const int tu = cu.tail0 + i;
  const ug::UnitPages up = ug::qk_tail_unit(tu);
  const int head = up.tile / 2, half = up.tile % 2, ks = tu % ug::kQkTailKSplits;
  return Unit{
      c.ir->qk_unit_pages + ug::table_page_off(up.tile, up.page0, ug::kQkPages), up.page0,
      up.npages,
      reinterpret_cast<float *>(c.tail_arena + arena::qk_part_tail_off(tok0, head, ks, half)),
      Counter::at(c.tail_arena, b, kCntProjUnit + pass).word + head};
}

// Every pass of the instance has at most 32 tokens (one compact pass): the epilogue of a unit
// before the CTA's last runs on consumer warps 4..7 alone (ia_attn_unit.cuh consume_pass kSplit)
// and the units alternate the two accumulators (TMEM [0, 128) and [128, 256)), so a CTA's next
// unit's scale feed and MMAs overlap the previous unit's epilogue and release; the CTA's last
// unit's epilogue runs on all eight consumer warps (split_all, no next unit to feed).
constexpr bool kSplitEpi = tp7m_policy::kUnitCompact && tp7m_policy::kNMax <= 32;
// The PROJ and OPROJ passes of this instance are dual passes (ia_attn_unit.cuh pass_mainloop: the
// pages rotate over the kMmaLanes MMA lanes and as many sub-accumulators of kSubAccStride columns):
// every pass has at most kSubAccStride tokens.
static_assert(tp7m_policy::kNMax <= int(un::kSubAccStride) && tp7m_policy::kUnitCompact,
              "dual unit passes: at most kSubAccStride tokens per pass");
constexpr int kBarProjEpi =
    9; // the split epilogue's barrier: all eight consumer warps, the CTA's last unit only
// The thread issuing the L2 prefetch of the CTA's second-round pages: consumer warp 5 lane 1 (tid
// 161), at the start of its PROJ role: no MMA issue, gate, fence or release of its own in PROJ
// (warp 5 waits each pass's acc_full and loads its epilogue share; with two MMA lanes, warps 4 and
// 6, it issues no MMA). Not a producer warp: their gate lanes' fence.acquire.gpu and
// fence.proxy.async.global right before their gate-time B-stage copies would wait for the
// prefetch's bulk requests still in flight.
constexpr int kL2PfConsumerThread = 5 * 32 + 1;
// A CTA with more than one unit (the tail-only CTAs: four 2-page tail units back to back at every N
// of the instance (tp7m_policy::proj_tail_per_cta); the main + tail CTAs: a 2-page tail unit, then
// the main unit): the release arrivals of its units before the last are made by producer warp 11
// (no role left once its ring copies are issued), each after the epilogue warps 4..7 arrived
// (bar.arrive, non-blocking) on that unit's named barrier kBarRel0 + i (128 + 32 threads: the
// epilogue warps' partial stores precede their arrival, warp 11's bar.sync orders them before its
// lane 1's red.release.gpu, a cumulative release), so that the releases' gpu-scope fences do not
// sit between the back-to-back epilogues on warp 7 (the tail-only CTAs' units and the main + tail
// CTAs' tail unit). Liveness: warps 4..7 only arrive; warp 11 waits for those arrivals after it
// issued every ring copy of the CTA, and the epilogues need nothing more from it. The counter words
// and the single arrival per (unit, pass) do not depend on which thread makes it.
constexpr int kBarRel0 = 11, kRelBars = 3, kBarRelThreads = kConsumerThreads / 2 + 32;
// The staggered prefill's hand-off from warp 8 to the warps copying pages 1 .. pf - 1 (PROJ only;
// every call of the instance, tp7m_policy::proj_staggered_prefill).
constexpr int kBarStagger = 15;
static_assert(kBarStagger != kBarProjEpi &&
                  (kBarStagger < kBarRel0 || kBarStagger >= kBarRel0 + kRelBars) &&
                  kRingSlots - 1 <= kProducerThreads / 32,
              "named barrier 15 for the stagger; the pre-gate pages fit the producer warps");
static_assert(kBarRel0 + kRelBars <= 16 && kBarRel0 > kBarProjEpi,
              "named barriers 11..13 (PROJ phase only)");
__device__ __forceinline__ bool rel_by_w11(const CtaUnits &cu, int passes, int i) {
  return kSplitEpi && passes == 1 && i + 1 < cu.count() && i < kRelBars;
}
// With the split epilogue every unit but a CTA's last is rel_by_w11's (one pass per call, at most
// kRelBars + 1 units per CTA: a main unit and one tail unit, or up to four tail units), so
// kBarProjEpi has one use per call, the last unit's, with all eight consumer warps.
static_assert(!kSplitEpi || (tp7m_policy::proj_tail_per_cta(tp7m_policy::kNMin) <= kRelBars + 1 &&
                             tp7m_policy::proj_tail_per_cta(tp7m_policy::kNMax) <= kRelBars + 1 &&
                             2 <= kRelBars + 1 && tp7m_policy::kNMax <= unit_geom::kPassTokens),
              "every PROJ unit before a CTA's last hands its release to warp 11");

} // namespace proj

// The CTA's PROJ unit passes (units x passes per unit, one acc_full phase each), for the producers'
// wait at the split PROJ -> ITEM boundary (attention_body). Every unit before the CTA's last is
// released by producer warp 11 after its epilogue (rel_by_w11 below), so when that warp's release
// loop ended every pass before the last one had completed.
static_assert(
    proj::kSplitEpi,
    "one PROJ pass per unit, every unit before a CTA's last released by producer warp 11");
template <class Ctx_> __device__ int phase_proj_passes(const Ctx_ &c) {
  const int n = c.shape.n_tokens;
  return proj::cta_units(c.cta, c.ir->active_heads, n).count() *
         ((n + unit_geom::kPassTokens - 1) / unit_geom::kPassTokens);
}

// Returns the counter word of the CTA's last unit, whose single release arrival the caller makes as
// its PROJ role ends, before its QKFIN task (attention_body; thread kConsumerThreads - 32 only;
// nullptr elsewhere).
template <class Ctx_> __device__ uint32_t *phase_proj(const Ctx_ &c, UnitState &u) {
  namespace un = attn::unit;
  const int n = c.shape.n_tokens;
  const proj::CtaUnits cu = proj::cta_units(c.cta, c.ir->active_heads, n);
  const int units = cu.count();
  uint32_t *deferred = nullptr;
  if (units == 0)
    return deferred;
  const int passes = (n + unit_geom::kPassTokens - 1) / unit_geom::kPassTokens;
  const uint32_t bstage_s = smem_u32(c.smem) + un::kBStageOff;
  if (c.warp >= kConsumerWarps) {
    const Counter ready = rep_counter(c.arena, c.shape.n_requests, c.cta);
    const uint32_t target = counter_target(x_ready_arrivals(n), c.use);
    // each gate lane polls X-ready and fences once per call (its later units' gates skip the poll
    // round trip and the fence)
    bool gated = false;
    // the wait itself is ia_attn_unit.cuh gate_wait with the CTA's X-ready gate flag (static shared
    // g_tp7m_gate_flag[0]): a gate lane leaves at its own detection or at its first flag read after
    // another gate lane's
    const uint32_t flag_s = smem_u32(&g_tp7m_gate_flag[0]);
    auto gate = [&]() {
      if (gated)
        return;
      // a pause between two polls of the X-ready replica word (20 ns, as the O-image and pair
      // polls): fewer loads on the replica lines while the NORM tasks' stores and releases arrive
      // (gate_wait, the flag read before each poll)
      un::gate_wait(flag_s, ready.word, target);
      gated = true;
    };
    // A CTA whose first unit leaves ring slots free (a 2-page tail unit first: the tail-only CTAs
    // and the main + tail CTAs): the second unit's first pages enter the ring ahead of the first
    // unit's gate with the first unit's, so that their copies do not wait for the first unit's
    // gate (produce_pass issues its pages behind the warp's gate lanes; the ring order is the
    // consumers' unit order). (The L2 prefetch of the CTA's second-round pages is issued by
    // consumer warp 5 lane 1: the consumer branch below.)
    int ahead = 0;
    // A CTA without a NORM task and with a single unit (its main unit) staggers its pre-gate ring
    // prefill (its NORM-less entry reaches the PROJ start while the NORM tasks' row loads are in
    // flight); the multi-unit CTAs (tail units first) issue their whole pre-gate prefill at once
    const bool k_head =
        tp7m_policy::proj_k_head_cta(c.cta); // the K head's units, no stagger, full prefill
    // The prefill stagger (policy proj_staggered_prefill: every N of the instance), on the CTAs
    // without a NORM task at this N whose only unit is their main unit, not the K head's CTAs: page
    // 0 alone, its landing (warp 8), then pages 1 .. pf - 1 (pf = 3: the first unit of more than
    // four pages keeps one slot for the gate, below)
    const bool stagger = tp7m_policy::proj_staggered_prefill(n) && !k_head && units == 1 &&
                         tp7m_policy::norm_position(c.cta) >= tp7m_policy::kNormSlices * n;
#pragma unroll 1
    for (int pass = 0; pass < passes; ++pass)
#pragma unroll 1
      for (int i = 0; i < units; ++i) {
        const proj::Unit w = proj::unit_at(c, cu, i, pass);
        // the CTA's first unit of a long list keeps one ring slot for the gate: its page kRingSlots
        // - 1 is issued by its copying lane (producer warp 11 lane 0) right after its warp's gate
        // lane passed the X-ready gate (less HBM traffic ahead of the NORM tasks' release); the
        // other units fill the whole ring
        const int pf_max =
            (pass == 0 && i == 0 && w.npages > kRingSlots && !k_head) ? kRingSlots - 1 : kRingSlots;
        const int pf = w.npages < pf_max ? w.npages : pf_max;
        if (stagger && pass == 0 && i == 0 && pf > 1) {
          // the first page alone, then warp 8 waits for its landing and the warps copying pages 1
          // .. pf - 1 follow it at kBarStagger (below; the full barrier of that ring item, the
          // phase its item index gives: the copying lane made the barrier's one arrival, with the
          // expected bytes, in produce_a before this wait, and the page's bulk copy is in flight,
          // so the phase completes without any other work of the CTA or of the grid), then the
          // other pre-gate pages: the same pages, copies, barriers and arrivals as without the
          // stagger. Only the warp that copies ring slot it0 (page 0, and the slot's next item it0
          // + kRingSlots, whose copy it issues later in program order) waits the full barrier; the
          // warps that copy pages 1 .. pf - 1 follow it through named barrier kBarStagger (whole
          // warps 8 .. 8 + pf - 1), and the other producer warp does not wait. So no thread waits
          // that one-parity phase when it could already be the slot's next one. it0 is 0 here (the
          // call's first ring item: the CTA's first PROJ unit), so page j is copied by warp 8 + j.
          const uint32_t it0 = u.prod.item;
          un::produce_a(u.prod, w.pages, 0, 1);
          if ((it0 & uint32_t(kRingSlots - 1)) == 0u) {
            if (c.warp < kConsumerWarps + pf) {
              if (c.warp == kConsumerWarps)
                mbar_wait(u.prod.ring.full_s + (it0 & uint32_t(kRingSlots - 1)) * 8u,
                          (it0 >> 2) & 1u);
              named_sync(proj::kBarStagger, 32 * pf);
            }
          } else {
            mbar_wait(u.prod.ring.full_s + (it0 & uint32_t(kRingSlots - 1)) * 8u, (it0 >> 2) & 1u);
          }
          un::produce_a(u.prod, w.pages, 1, pf);
        } else if (pass == 0 && i == 0) {
          un::produce_a(u.prod, w.pages, ahead, pf);
        }
        // A later unit's pages from `ahead` on (the pages its predecessor did not already put into
        // the ring) leave from produce_pass's page loop, after the unit's gate-time B stages, not
        // from produce_a before them: those pages wait for ring slots that the previous units'
        // MMAs free (Producer::page, the copying lane 0 of the slot's warp), and issued first they
        // would queue the gate-time B stages of the same warps' lanes 2 / 3 (already gated) behind
        // those waits. Either way the same pages go out in the same ring order (produce_pass
        // issues page j + prefetched at its step j), with the same B stages; produce_pass is
        // deadlock-free for every prefetched >= 0 (its comment). The CTA's first unit issues its
        // pre-gate pages by produce_a.
        const int pre = (pass == 0 && i == 0) ? pf : ahead;
        ahead = 0;
        if (passes == 1 && i == 0 && units > 1 && pf == w.npages) {
          const proj::Unit w1 = proj::unit_at(c, cu, 1, 0);
          const int free_slots = kRingSlots - pf,
                    pf1 = w1.npages < kRingSlots ? w1.npages : kRingSlots;
          ahead = pf1 < free_slots ? pf1 : free_slots;
          un::produce_a(u.prod, w1.pages, 0, ahead);
        }
        const int tok0 = pass * unit_geom::kPassTokens;
        const un::BImage img{c.arena + arena::kXqTc,
                             c.arena + arena::kXqTcSf,
                             kNCap,
                             w.page0,
                             tok0,
                             n - tok0 < unit_geom::kPassTokens ? n - tok0 : unit_geom::kPassTokens};
        un::produce_pass<tp7m_policy::kUnitCompact>(u.prod, u.bs, u.bars, bstage_s, w.pages,
                                                    w.npages, pre, img, gate);
      }
    // A producer warp none of whose lanes passed the X-ready gate (no gate-time B stage in any of
    // the CTA's passes: warps 10 and 11 of a CTA of 2-page tail units) polls X-ready before it
    // leaves the PROJ producer role, so that its next role (warps 8 .. 10: the item's early
    // selection plan, whose record polls are unbounded) does not start ahead
    // of the gate (only the copying lanes wait ring slots, and the warps' lanes do not meet at the
    // pass end). Relaxed polls of the monotonic X-ready replica word (no data is read behind it);
    // liveness: X-ready is released by the NORM tasks, which wait on nothing of PROJ. The CTA's
    // X-ready gate flag is read first (set by a gate lane that saw X-ready at target: gate_wait),
    // so a gateless warp (warps 10 / 11 of the tail-only CTAs: warp 11 then makes the releases of
    // the CTA's units 0 .. 2) leaves without a poll round trip once a gate lane of the CTA passed.
    if (!__any_sync(0xffffffffu, gated)) {
      while (lds_acquire_cta(flag_s) == 0u && !counter_reached(ld_relaxed_gpu(ready.word), target))
        __nanosleep(20); // 20 ns
    }
    // a CTA with more than one unit (tail-only, or main + tail): producer warp 11 makes the
    // arrivals of the units before the last, in unit order
    if (c.warp == kConsumerWarps + 3) {
#pragma unroll 1
      for (int i = 0; proj::rel_by_w11(cu, passes, i); ++i) {
        named_sync(proj::kBarRel0 + i, proj::kBarRelThreads);
        // After the last of these waits every PROJ pass but the CTA's last completed (each unit's
        // epilogue followed its acc_full), so this warp's arrival at the producers' split-boundary
        // barrier (named barrier 14, 128 threads, attention_body) goes out here, ahead of this
        // release's gpu-scope fence
        if (!proj::rel_by_w11(cu, passes, i + 1))
          named_arrive_n(kBarProjItem, kProducerThreads);
        // lane 1, not lane 0 (warp 11's lane 0 issues the ring copies of slot 3: its release fence
        // would also wait for its own page copies in flight)
        if (c.lane == 1)
          red_release_gpu_add(proj::unit_at(c, cu, i, 0).word, 1u);
      }
    }
  } else {
    // the L2 prefetch of the CTA's second-round pages, issued by consumer warp 5 lane 1 (no MMA
    // issue, gate, fence or release of its own in PROJ): the pages that enter the ring only in a
    // second round after the gate (sequence index >= 2 kRingSlots, a tail-only CTA's >= kRingSlots:
    // page j + kRingSlots waits for the MMAs of page j, which wait for the gate and page j's
    // landing) go to L2 now (the ring copies' evict_first policy), so that their ring copies hit L2
    // instead of starting another HBM round trip after the gate. Weights only (no data dependence),
    // no completion mechanism, no shared memory; the ring copies and their barriers do not depend
    // on it.
    if (c.tid == proj::kL2PfConsumerThread) {
      int idx = 0;
#pragma unroll 1
      for (int pass = 0; pass < passes; ++pass)
#pragma unroll 1
        for (int i = 0; i < units; ++i) {
          const proj::Unit w = proj::unit_at(c, cu, i, pass);
#pragma unroll 1
          for (int j = 0; j < w.npages; ++j, ++idx)
            // a tail-only CTA's pages from sequence index kRingSlots on (its later units' pages,
            // which enter the ring after the gate), the K head's CTAs 128 .. 135 from kRingSlots
            // on as well, the other CTAs' from 2 kRingSlots
            if (idx >= (c.cta >= tp7m_policy::kProjTailCta0 || tp7m_policy::proj_k_head_cta(c.cta)
                            ? kRingSlots
                            : 2 * kRingSlots))
              asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], %1, %2;" ::"l"(
                               w.pages + size_t(j) * unit_geom::kPageBytes),
                           "r"(uint32_t(unit_geom::kPageBytes)), "l"(l2_evict_first())
                           : "memory");
        }
    }
#pragma unroll 1
    for (int pass = 0; pass < passes; ++pass)
#pragma unroll 1
      for (int i = 0; i < units; ++i) {
        const proj::Unit w = proj::unit_at(c, cu, i, pass);
        const int tok0 = pass * unit_geom::kPassTokens;
        const int ntok = n - tok0 < unit_geom::kPassTokens ? n - tok0 : unit_geom::kPassTokens;
        // the CTA's last unit's epilogue on all eight consumer warps (half-pass chunks; warps 0..3
        // have no next unit to feed), so that its stores, and the release behind them, are spread
        // over twice the warps; the stores are the same
        const bool last_unit = pass == passes - 1 && i == units - 1;
        un::consume_pass<tp7m_policy::kUnitCompact, proj::kSplitEpi>(
            u.cons, u.cs, u.bars, bstage_s, c.tmem, w.npages, ntok,
            un::EpiStoreF32{w.out, int(arena::kQkPartTok / 4)}, c.lane, c.warp, un::kNPass,
            last_unit);
        // every storing thread's partial stores precede the release (their barrier, then the
        // arriving thread's release); the arriving thread is consumer warp 7's lane 0 (no main loop
        // role), or producer warp 11's lane 1 for a unit handed to it (rel_by_w11, above). Split
        // epilogue: a unit before the CTA's last is stored by warps 4..7 (their bar.arrive on
        // kBarRel0 + i; warps 0..3 go on to the next unit's scale feed at once), the CTA's last
        // unit by all eight consumer warps (named barrier kBarProjEpi, 256 threads). The CTA's last
        // unit: its release is made by the same thread in attention_body as its PROJ role ends, so
        // that no barrier waits for the release's fence; its stores still precede it (the named
        // barrier below, then the thread's own cumulative release). The thread makes it before its
        // own QKFIN task, which may wait for this very line.
        const bool last = pass == passes - 1 && i == units - 1;
        if constexpr (proj::kSplitEpi) {
          if (c.warp >= 4 && proj::rel_by_w11(cu, passes, i)) {
            // a unit before the CTA's last (tail-only or main + tail CTA): the epilogue warps hand
            // its arrival to producer warp 11
            asm volatile("bar.arrive %0, %1;" ::"r"(proj::kBarRel0 + i), "n"(proj::kBarRelThreads)
                         : "memory");
          } else if (last) {
            // the last unit: every consumer warp stored a half-pass chunk, so all eight meet at
            // kBarProjEpi (its only use in the phase: every earlier unit of the CTA is
            // rel_by_w11's)
            named_sync(proj::kBarProjEpi, kConsumerThreads);
            if (c.tid == kConsumerThreads - 32)
              deferred = w.word;
          }
        }
      }
  }
  return deferred;
}

} // namespace tp7m
} // namespace m3ia
