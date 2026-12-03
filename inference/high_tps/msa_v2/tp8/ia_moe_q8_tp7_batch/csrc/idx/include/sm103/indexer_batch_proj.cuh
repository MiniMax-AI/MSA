#pragma once
// Rank-0 multi-request index PROJ on tcgen05: qk[t][r] = BF16(sum_k x[t][k] W[r][k]) for the 2176
// rows of [Wq; Wk] and the call's N tokens; E4M3 x E4M3 block-scaled MMAs (one UE8M0 scale per row
// / token and K32 block) on the projection unit engine (indexer_tc_unit.cuh), promoted
// accumulation.
//
// Unit = (128-row tile, K split); the tile is one index head (tiles 0..15 the Q heads, 16 the K
// head). A unit streams its pages for every 128-token pass of the call and stores the pass's FP32
// partial. The (tile, pass) ticket collects the splits; its last arrival publishes
// stamp_tp[tile][pass] = epoch and goes on with its next pass. The split sum (in split order, FP32,
// from +0) and QKFIN of each (request, head) are items of their own (indexer_batch_qkfin.cuh), so
// the result does not depend on which CTA ran a unit or in which order the splits finished, and
// no unit waits for the rows of another. Workers 0 .. 17 S - 1 own one unit each (the policy keeps
// 17 S <= the worker count); the other CTAs start with the QKFIN items.
//
// Roles: the four producer warps stream the unit's weight pages through the ring and fill the B
// stages from the call's token image; the eight consumer warps run the MMAs, the epilogue and the
// ticket.
#include <cuda_bf16.h>

#include "indexer_batch_shape.cuh"
#include "indexer_tc_unit.cuh"

namespace m3idxb {
namespace proj {

namespace un = m3idxtc::attn::unit;
namespace ug = m3idxtc::unit_geom;
static_assert(un::kTile == kTcTileRows && un::kNPass == kTcPassTokens && un::kPageK == kTcPageK,
              "PROJ geometry = unit engine geometry");

struct ProjParams {
  const uint8_t *pages;      // [kTcTiles][kTcPagesK][un::kPageBytes] index weight unit pages
  const uint8_t *img_codes;  // the call's token image (ncap = kNCap): codes
  const uint8_t *img_scales; //   and UE8M0 scales
  float *part;               // [splits][kNCap][kIdxRows] FP32 partials
  uint32_t *ticket;          // [kTcTiles][kTcMaxPasses], reset by the last arrival
  uint32_t *stamp_tp;        // [kTcTiles][kTcMaxPasses] = epoch: every split's partial is stored
  uint32_t epoch;
  int n_tokens;
  int splits;
};

// Per-CTA engine state of the PROJ phase (barriers in static shared memory and the op scratch,
// the CTA's tensor memory allocation).
struct ProjCta {
  un::BarAddrs bars;
  uint32_t bstage_s, pbar_s, tmem;
};

__host__ __device__ constexpr bool proj_compact(int n_tokens) {
  return n_tokens <= un::kCompactTokens;
}

// One thread, before the roles split: the engine's barriers of the phase.
__device__ __forceinline__ void proj_init_barriers(un::Bars *unit_bars, uint32_t pbar_s,
                                                   uint32_t bstage_s, int n_tokens) {
  un::init_bars(unit_bars);
  un::init_promote_bars(pbar_s);
  if (proj_compact(n_tokens))
    un::init_compact_bars(bstage_s);
}

// Producer warps (all four): the passes of unit u. gate(pass) runs before the pass's B stages are
// filled (the token image rows of the pass are complete).
template <bool kC, class Gate>
__device__ __forceinline__ void proj_produce_unit(const ProjParams &p, m3idxtc::Producer &prod,
                                                  un::UnitBState &bs, const ProjCta &c, int u,
                                                  Gate &&gate) {
  const ProjUnit pu = proj_unit_decode(u, p.splits);
  const uint8_t *pages = p.pages + (size_t(pu.tile) * kTcPagesK + pu.page0) * un::kPageBytes;
  const int passes = proj_passes(p.n_tokens);
#pragma unroll 1
  for (int pass = 0; pass < passes; ++pass) {
    const un::BImage img{
        p.img_codes, p.img_scales,         kNCap,
        pu.page0,    kTcPassTokens * pass, imin(kTcPassTokens, p.n_tokens - kTcPassTokens * pass)};
    const int pf = imin(m3idxtc::kRingSlots, pu.npages);
    un::produce_a(prod, pages, 0, pf);
    un::produce_pass<kC>(prod, bs, c.bars, c.bstage_s, pages, pu.npages, pf, img,
                         [&] { gate(pass); });
  }
}

// Consumer warps (all 256 threads): the passes of unit u; after each pass the split ticket, whose
// last arrival publishes the (tile, pass) stamp.
template <bool kC>
__device__ __forceinline__ void proj_consume_unit(const ProjParams &p, m3idxtc::Consumer &cons,
                                                  un::UnitCState &cs, uint32_t &chunk,
                                                  const ProjCta &c, int u, int tid) {
  const int lane = tid & 31, warp = tid >> 5;
  const ProjUnit pu = proj_unit_decode(u, p.splits);
  const int passes = proj_passes(p.n_tokens);
#pragma unroll 1
  for (int pass = 0; pass < passes; ++pass) {
    const int tok0 = kTcPassTokens * pass;
    const int ntok = imin(kTcPassTokens, p.n_tokens - tok0);
    float *out = p.part + (size_t(pu.split) * kNCap + size_t(tok0)) * kIdxRows +
                 size_t(pu.tile) * kTcTileRows;
    un::consume_pass_promote<8, kC>(cons, cs, c.bars, c.pbar_s, chunk, c.bstage_s, c.tmem,
                                    pu.npages, ntok, un::EpiStoreF32{out, kIdxRows}, tid, lane,
                                    warp);
    // all of the CTA's partial stores of the pass precede the ticket's release
    m3idxtc::consumer_sync();
    if (tid == 0) {
      const size_t k = size_t(pu.tile) * kTcMaxPasses + pass;
      const uint32_t old = m3idxtc::atom_add_release_gpu(p.ticket + k, 1u);
      if (old + 1u == uint32_t(p.splits)) {
        m3idxtc::fence_acquire_gpu();
        m3idxtc::st_relaxed_gpu(p.ticket + k, 0u);
        m3idxtc::st_release_gpu(p.stamp_tp + k, p.epoch);
      }
    }
  }
}

} // namespace proj
} // namespace m3idxb
