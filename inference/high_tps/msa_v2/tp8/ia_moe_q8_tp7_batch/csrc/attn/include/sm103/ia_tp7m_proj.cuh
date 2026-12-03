#pragma once
// PROJ phase of the layer kernel (ranks 1..7): the Q / K projections of the call's tokens as
// tcgen05 units (ia_attn_unit.cuh) over the xq image, FP32 partial sums per K split into the PROJ
// partial blocks (ia_tp7m_regions.h), one release arrival per (unit, pass) on the pass's
// kCntProjUnit line, word = head. Units (ia_tp7m_policy.h placement):
//   main  u < 136: tile u / 4 of the main table (MegaArgs::qk_unit_pages of the main arguments:
//         tiles 2 h, 2 h + 1 = Q head h < 16, tiles 32, 33 = the K head), K split u % 4 = pages 7
//         (u % 4) .. + 6 (7 pages = 56 K32 steps per split, at every N); partial at the main arena
//         qk_part_unit_off(tok, tile / 2, u % 4, tile % 2), arrival on the main arena (8 per head
//         and pass);
//   tail  tu < 28 ta (ta = the tail arguments' active_heads): tile tu / 14 of the tail table (tiles
//         2 t, 2 t + 1 = tail head t), K split tu % 14 = pages 2 (tu % 14), + 1 (2 pages = 16 K32
//         steps per split, at every N); partial at the tail arena qk_part_tail_off(tok, tile / 2,
//         tu % 14, tile % 2), arrival on the tail arena (28 per head and pass).
// Every unit runs one pass per 128 tokens (the pass's tokens are the MMA N; a short last pass keeps
// N = 128, its columns beyond the tokens are not stored). A CTA runs, per pass, its main unit and
// then its tail units; producers and consumers walk the same list. The B gate of every pass: the
// X-ready line (one of the replicas, by CTA) >= 2 N x use, then the operand fence (the image was
// stored by other CTAs' generic stores). The first min(4, pages) A pages of a unit enter the ring
// before its gate (weights only). Single accumulator, register epilogue: each consumer thread
// stores its rows of the pass, a consumer barrier, then thread 0's red.release.gpu.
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
template <class Ctx_>
__device__ __forceinline__ Unit unit_at(const Ctx_ &c, const CtaUnits &cu, int i, int pass) {
  const int tok0 = pass * ug::kPassTokens, b = c.shape.n_requests;
  if (cu.main >= 0 && i == 0) {
    const ug::UnitPages up = ug::qk_main_unit(cu.main);
    const int head = up.tile / 2, half = up.tile % 2, ks = cu.main % ug::kQkMainKSplits;
    return Unit{c.ix->qk_unit_pages + ug::table_page_off(up.tile, up.page0, ug::kQkPages), up.page0,
                up.npages,
                reinterpret_cast<float *>(c.arena + arena::qk_part_unit_off(tok0, head, ks, half)),
                Counter::at(c.arena, b, kCntProjUnit + pass).word + head};
  }
  const int tu = cu.tail0 + i - (cu.main >= 0 ? 1 : 0);
  const ug::UnitPages up = ug::qk_tail_unit(tu);
  const int head = up.tile / 2, half = up.tile % 2, ks = tu % ug::kQkTailKSplits;
  return Unit{
      c.ir->qk_unit_pages + ug::table_page_off(up.tile, up.page0, ug::kQkPages), up.page0,
      up.npages,
      reinterpret_cast<float *>(c.tail_arena + arena::qk_part_tail_off(tok0, head, ks, half)),
      Counter::at(c.tail_arena, b, kCntProjUnit + pass).word + head};
}

} // namespace proj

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
    auto gate = [&]() {
      while (!counter_reached(ld_relaxed_gpu(ready.word), target))
        __nanosleep(64);
      un::operand_fence();
    };
#pragma unroll 1
    for (int pass = 0; pass < passes; ++pass)
#pragma unroll 1
      for (int i = 0; i < units; ++i) {
        const proj::Unit w = proj::unit_at(c, cu, i, pass);
        const int pf = w.npages < kRingSlots ? w.npages : kRingSlots;
        un::produce_a(u.prod, w.pages, 0, pf);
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
                         un::EpiStoreF32{w.out, int(arena::kQkPartTok / 4)}, c.lane, c.warp);
        // every consumer thread's partial stores precede the release
        consumer_sync();
        if (c.tid == 0)
          red_release_gpu_add(w.word, 1u);
      }
  }
}

} // namespace tp7m
} // namespace m3ia
