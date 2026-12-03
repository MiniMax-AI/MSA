#pragma once
// PROJ phase of the layer kernel (ranks 1..7): the Q / K projections of the call's tokens as
// tcgen05 units (ia_attn_unit.cuh) over the xq image, partial sums per K split (the FP32
// accumulator) into the PROJ partial blocks (ia_tp7m_regions.h), one release arrival per (unit,
// pass) on the pass's kCntProjUnit line, word = head. Units (ia_tp7m_policy.h placement):
//   main  u < 136: tile u / 4 of the main table (MegaArgs::qk_unit_pages of the main arguments:
//         tiles 2 h, 2 h + 1 = Q head h < 16, tiles 32, 33 = the K head), K split u % 4 = pages 7
//         (u % 4) .. + 6 at every N (ug::qk_main_unit, the whole-range kernel's splits); partial at
//         the main arena qk_part_unit_off(tok, tile / 2, u % 4, tile % 2), arrival on the main
//         arena (8 per head and pass);
//   tail  tu < 28 ta (ta = the tail arguments' active_heads): tile tu / 14 of the tail table (tiles
//         2 t, 2 t + 1 = tail head t), K split tu % 14 = pages 2 (tu % 14), + 1; partial at the
//         tail arena qk_part_tail_off(tok, tile / 2, tu % 14, tile % 2), arrival on the tail arena
//         (28 per head and pass).
// Every unit runs one pass per 128 tokens (the MMA N is the pass's tokens rounded up to 8 (mma_n);
// the columns beyond the tokens are not stored). A CTA runs, per pass, its tail unit(s) (if any)
// and then its main unit (unit_at below); producers and consumers walk the same list. The B gate,
// once per CTA before its first unit's B stages: the X-ready line (one of the replicas, by CTA) >=
// 2 N x use, then the operand fence (the image was stored by other CTAs' generic stores); the later
// units' B stages are issued by the same lanes after it. The first min(4, pages) A pages of a unit
// enter the ring ahead of its pass (weights only; every unit issues min(2, pages) of them through
// produce_a and the next two at the start of its pass, phase_proj); only the CTA's first unit's
// precede the gate. Two alternating accumulators (pass p in acc_col(p & 1): a CTA's main unit's
// MMAs start while its tail unit's epilogue reads the other one), register epilogue: each consumer
// thread stores its rows of the pass, a consumer barrier, then the red.release.gpu of consumer warp
// 6's lane 0 (thread 192: no role in a pass's main loop).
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

// The CTA's units of every pass: its main unit (-1: none) and its tail units tail0 .. tail0 +
// tail_n - 1 (run in unit_at's order: the tail units first).
struct CtaUnits {
  int main;
  int tail0, tail_n, tail_step; // tail units tail0, tail0 + tail_step, .. (tail_n of them)
  __device__ __forceinline__ int count() const { return (main >= 0 ? 1 : 0) + tail_n; }
};
// Tail units: tu on CTA 147 - tu; tail units first, then the main unit. The K head's main units
// (units = CTAs kKUnit0 .. kProjMainUnits - 1, whose CTAs at G = 1 also run the K tasks and the
// tail tasks beyond the one round of QKFIN's pool T, ia_tp7m_qkfin.cuh phase_qkfin) take no tail
// unit; the tail units tu = kGrid - 1 - cta of those
// CTAs (12 .. 19) run as second tail units on the main-less CTAs kGrid - 8 .. kGrid - 1 (tail units
// 7 .. 0 first), so the K CTAs end PROJ after their 7 main pages (no tail unit first) and reach
// their QKFIN tasks two pages earlier. Every tail unit exactly once (tu 0 .. 11: CTAs 147 .. 136,
// tu 12 .. 19: second units of CTAs 147 .. 140, tu >= 20: CTA 147 - tu); a function of the CTA and
// ta only, the same at every N; numerics-neutral (the same units and partials).
constexpr int kKUnit0 =
    pol::kProjMainUnits - 2 * ug::kQkMainKSplits; // 128: the K head's two tiles x 4 K splits
constexpr int kTailOnly = pol::kGrid - pol::kProjMainUnits; // 12 main-less CTAs
constexpr int kKUnits = pol::kProjMainUnits - kKUnit0;      // 8
static_assert(kKUnit0 == 128 && kTailOnly == 12 && kKUnits == 8 && kKUnits <= kTailOnly &&
                  ug::qk_tail_units(1) >= kTailOnly + kKUnits,
              "the K head's units on CTAs 128 .. 135, their tail units as second units of "
              "CTAs 140 .. 147");
__device__ __forceinline__ CtaUnits cta_units(int cta, int ta) {
  const int tail_units = ug::qk_tail_units(ta);
  CtaUnits u{cta < pol::kProjMainUnits ? cta : -1, 0, 0, 1};
  if (cta >= kKUnit0 && cta < pol::kProjMainUnits)
    return u; // the K head's main unit only
  const int tu = pol::kGrid - 1 - cta;
  if (tu < tail_units) {
    u.tail0 = tu;
    u.tail_n = 1;
    if (cta >= pol::kProjMainUnits &&
        tu < kKUnits) { // a main-less CTA 140 .. 147: the K CTAs' tail unit 12 + tu too
      u.tail_step = kTailOnly;
      u.tail_n = 2;
    }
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
// The CTA's list per pass: its tail units first, then its main unit (the tail heads' partials,
// whose QKFIN tasks load 14 splits each, are then ready first; numerics-neutral: a unit's result
// depends on its operands only).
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
  const int tu = cu.tail0 + i * cu.tail_step;
  const ug::UnitPages up = ug::qk_tail_unit(tu);
  const int head = up.tile / 2, half = up.tile % 2, ks = tu % ug::kQkTailKSplits;
  return Unit{
      c.ir->qk_unit_pages + ug::table_page_off(up.tile, up.page0, ug::kQkPages), up.page0,
      up.npages,
      reinterpret_cast<float *>(c.tail_arena + arena::qk_part_tail_off(tok0, head, ks, half)),
      Counter::at(c.tail_arena, b, kCntProjUnit + pass).word + head};
}

// A pages a CTA issues through produce_a ahead of each unit pass (phase_proj), for every unit (also
// the main unit of a tail + main CTA): 2.
constexpr int kProjPreGatePages = 2;
static_assert(kProjPreGatePages >= 1 && kProjPreGatePages <= kRingSlots,
              "produce_pass: B stage first needs a prefetched page; at most the ring's depth");
} // namespace proj

// The A pages of the CTA's first unit of pass 0, issued by the producer threads during NORM before
// the wait for the CTA's rows (ia_tp7m_norm.cuh); phase_proj issues the rest of that unit's
// prefetch. Only CTAs with a main unit and a NORM token (cta < N: phase_norm makes this call): the
// first kProjNormPages = 1 page of the CTA's first unit, i.e. a main-only CTA its main unit's first
// page and a CTA that also holds a tail unit (its first unit) the tail unit's first page; that
// unit's second page follows at the start of phase_proj, ahead of the gate (produce_a from the
// returned count). NORM's critical path (rows, stores, X-ready) is sensitive to the HBM stream it
// shares with these pages, while PROJ is bound by the HBM stream of the weights; NORM's rows go out
// first in the CTA's copy stream (phase_norm_issue), the page follows them. Weights only (no gate);
// phase_proj's produce_a / produce_pass continue from the returned count (prefetched =
// kProjPreGatePages = 2 >= it); the same pages in the same ring order.
constexpr int kProjNormPages = 1;
static_assert(
    kProjNormPages >= 0 && kProjNormPages <= proj::kProjPreGatePages,
    "phase_proj's pre-gate produce_a continues from the NORM-time pages of the CTA's first unit");
template <class Ctx_> __device__ int phase_proj_issue_first(const Ctx_ &c, UnitState &u) {
  const proj::CtaUnits cu = proj::cta_units(c.cta, c.ir->active_heads);
  if (cu.main < 0)
    return 0;
  const proj::Unit w = proj::unit_at(c, cu, 0, 0);
  const int pf = w.npages < kProjNormPages ? w.npages : kProjNormPages;
  attn::unit::produce_a(u.prod, w.pages, 0, pf);
  return pf;
}

template <class Ctx_> __device__ void phase_proj(const Ctx_ &c, UnitState &u) {
  namespace un = attn::unit;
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
    // The gate once per CTA: the X-ready line and target are the same for every unit and pass of
    // the call, so after the first unit's gate (every lane of producer warp 0: the poll that
    // observed the target, the acquire fence, the proxy fence) the later units' B-stage copies,
    // issued by the same lanes later in program order, are already ordered behind it. A CTA with a
    // tail unit and a main unit (the last PROJ words of the call) does not poll and fence again for
    // its second unit.
    bool gated = false;
    auto gate = [&]() {
      if (gated)
        return;
      while (!counter_reached(ld_relaxed_gpu(ready.word), target)) {
      }
      un::operand_fence();
      gated = true;
    };
    // A pages the producers issue through produce_a before a unit's pass: kProjPreGatePages for
    // every unit (a tail + main CTA's main unit too, whose pages 0, 1 then enter the two ring slots
    // its 2-page tail unit left free and pages 2, 3 the tail pages' slots once those retired,
    // Producer::page after the slot's ring-empty phase on every producer warp). The pass then runs
    // the engine's general path (prefetched < kRingSlots), not the commit-driven refills: producer
    // warps 1..3 enter the pass's loop without the gate (only the B lane, warp 0, polls it), so
    // pages 2 and 3 are copied at once into their free slots, and every later page j + 2 as soon as
    // the slot's ring-empty phase completed (Producer::page, the retire lane's arrival); the B lane
    // passes the gate, issues B_0 and B_1, then per page j B_{j + 2} after page j's sfa and mma
    // phases (waited by the B lane itself), then its arrival on A page j + 2's full barrier (so
    // page j + 2 is full once page j retired).
    const int pre_max = proj::kProjPreGatePages;
#pragma unroll 1
    for (int pass = 0; pass < passes; ++pass)
#pragma unroll 1
      for (int i = 0; i < units; ++i) {
        const proj::Unit w = proj::unit_at(c, cu, i, pass);
        const int pf = w.npages < pre_max ? w.npages : pre_max;
        un::produce_a(u.prod, w.pages, pass == 0 && i == 0 ? u.proj_pf : 0, pf);
        const int tok0 = pass * unit_geom::kPassTokens;
        const un::BImage img{c.arena + arena::kXqTc,
                             c.arena + arena::kXqTcSf,
                             kNCap,
                             w.page0,
                             tok0,
                             n - tok0 < unit_geom::kPassTokens ? n - tok0 : unit_geom::kPassTokens};
        un::produce_pass(u.prod, u.bs, u.bars, bstage_s, w.pages, w.npages, pf, img, gate);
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
                         un::EpiStoreF32{w.out, int(arena::kQkPartTok / 4)}, c.lane, c.warp,
                         un::mma_n(ntok));
        // every consumer thread's partial stores precede the release (consumer barrier); made by
        // consumer warp 6 lane 0, a warp without a role in a pass's main loop: the release's wait
        // for the stores' L2 acknowledgement then holds no scale-feed warp (warps 0..3), so the
        // CTA's next unit (a tail unit's CTA: its main unit) starts its scale feed and MMAs at once
        consumer_sync();
        if (c.tid == 6 * 32)
          red_release_gpu_add(w.word, 1u);
      }
  }
}

} // namespace tp7m
} // namespace m3ia
