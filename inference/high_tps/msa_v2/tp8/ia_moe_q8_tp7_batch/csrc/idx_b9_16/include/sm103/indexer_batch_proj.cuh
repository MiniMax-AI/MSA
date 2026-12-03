#pragma once
// Rank-0 multi-request index PROJ on tcgen05: qk[t][r] = BF16(sum_k x[t][k] W[r][k]) for the 2176
// rows of [Wq; Wk] and the call's N tokens; E4M3 x E4M3 block-scaled MMAs (one UE8M0 scale per row
// / token and K32 block) on the projection unit engine (indexer_tc_unit.cuh). Accumulation: the
// promoted form of the whole-range root (un::consume_pass_promote<8>): per page one truncated chain
// of its 8 K32 steps, added with round-to-nearest into the unit's FP32 running sum in page order;
// the S = 7 FP32 split partials (4 pages each) are added by QKFIN with round-to-nearest in split
// order from +0, then rounded once to BF16.
//
// Unit = (128-row tile, K split); the tile is one index head (tiles 0..15 the Q heads, 16 the K
// head). A unit streams its pages for every 128-token pass of the call and stores the pass's FP32
// partial. The (tile, pass) ticket collects the splits (one atom.add.release per split); its last
// arrival publishes stamp_tp[tile][pass] = epoch (then resets the ticket) and goes on with its next
// pass. QKFIN's readiness poll accepts either the ticket at S (every split's release read) or the
// stamp at the call's epoch (after the reset), qkfin_group. The split sum (in split order, FP32,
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

// Producer warps (all four), after the entry's CTA barrier (in a CTA with a NORM token producer
// warp 0 once the token's row has landed, kNormLandBar; warp 1 after the token's xq arrival,
// kNormRowBar): the ring pages 0 .. proj_first_pages(npages, pre) - 1 of unit u's first pass (the
// weight pages are plan constants). pre = kRingSlots: the whole ring; pre = kDeferredPre: pages 0,
// 1 here (a CTA with a lookahead token: behind the token's xq arrival), the others in the pass
// behind the gate's B stages (proj_produce_unit with defer: produce_pass, kDeferBar).
constexpr int kDeferredPre = 2;
static_assert(
    kDeferredPre >= 2 && kDeferredPre <= m3idxtc::kRingSlots,
    "produce_pass needs >= 2 prefetched pages (the scale feed of page j + prefetched never "
    "waits for page j) and at most the ring");
__host__ __device__ constexpr int proj_first_pages(int npages, int pre) {
  return imin(pre, imin(m3idxtc::kRingSlots, npages));
}
__device__ __forceinline__ void proj_prefetch_first(const uint8_t *all_pages,
                                                    m3idxtc::Producer &prod, int u, int splits,
                                                    int pre = m3idxtc::kRingSlots) {
  const ProjUnit pu = proj_unit_decode(u, splits);
  const uint8_t *pages = all_pages + (size_t(pu.tile) * kTcPagesK + pu.page0) * un::kPageBytes;
  un::produce_a(prod, pages, 0, proj_first_pages(pu.npages, pre));
}

// One thread (the page issuer of a PROJ CTA with a lookahead NORM token, when its token's row has
// landed and it sends pages 0, 1): L2 prefetch hints of unit u's pages j0 .. j1 - 1 (plan
// constants: the weights; cp.async.bulk.prefetch.L2 moves no byte into the CTA and orders nothing),
// whose bulk copies follow behind the gate's B stages (produce_pass with defer) and then read L2.
__device__ __forceinline__ void proj_prefetch_l2(const uint8_t *all_pages, int u, int splits,
                                                 int j0, int j1) {
  const ProjUnit pu = proj_unit_decode(u, splits);
  const uint8_t *pages = all_pages + (size_t(pu.tile) * kTcPagesK + pu.page0) * un::kPageBytes;
  static_assert(un::kPageBytes % 16u == 0, "bulk prefetch granules");
#pragma unroll 1
  for (int j = j0; j < imin(j1, pu.npages); ++j)
    m3idx::prefetch_l2_bulk(pages + size_t(j) * un::kPageBytes, un::kPageBytes);
}

// Producer warps (all four): the passes of unit u. gate(pass) runs before the pass's B stages are
// filled (the token image rows of the pass are complete). first_issued: pass 0's ring pages
// 0 .. proj_first_pages(npages, pre) - 1 were issued before (proj_prefetch_first); defer: pass 0's
// other pages wait for the gate's B stages (produce_pass; the index kernel of this segment defers
// in the PROJ CTAs with a lookahead NORM token, pre = kDeferredPre: pages 2, 3 behind the B
// stages; the other PROJ CTAs issue all four pages at the entry barrier, run_producer_unit).
template <bool kC, class Gate>
__device__ __forceinline__ void
proj_produce_unit(const ProjParams &p, m3idxtc::Producer &prod, un::UnitBState &bs,
                  const ProjCta &c, int u, bool first_issued, Gate &&gate,
                  int pre = m3idxtc::kRingSlots, bool defer = false) {
  const ProjUnit pu = proj_unit_decode(u, policy::kProjSplits);
  const uint8_t *pages = p.pages + (size_t(pu.tile) * kTcPagesK + pu.page0) * un::kPageBytes;
  const int passes = proj_call_passes(p.n_tokens);
#pragma unroll 1
  for (int pass = 0; pass < passes; ++pass) {
    const un::BImage img{
        p.img_codes, p.img_scales,         kNCap,
        pu.page0,    kTcPassTokens * pass, imin(kTcPassTokens, p.n_tokens - kTcPassTokens * pass)};
    const bool first = pass == 0 && first_issued;
    const int pf = first ? proj_first_pages(pu.npages, pre) : imin(m3idxtc::kRingSlots, pu.npages);
    if (!first)
      un::produce_a(prod, pages, 0, pf);
    un::produce_pass<kC>(
        prod, bs, c.bars, c.bstage_s, pages, pu.npages, pf, img, [&] { gate(pass); },
        first && defer);
  }
}

// Consumer warps (all 256 threads): the passes of unit u; after each pass the split ticket, whose
// last arrival publishes the (tile, pass) stamp.
template <bool kC>
__device__ __forceinline__ void proj_consume_unit(const ProjParams &p, m3idxtc::Consumer &cons,
                                                  un::UnitCState &cs, uint32_t &chunk,
                                                  const ProjCta &c, int u, int tid) {
  const int lane = tid & 31, warp = tid >> 5;
  const ProjUnit pu = proj_unit_decode(u, policy::kProjSplits);
  const int passes = proj_call_passes(p.n_tokens);
#pragma unroll 1
  for (int pass = 0; pass < passes; ++pass) {
    const int tok0 = kTcPassTokens * pass;
    const int ntok = imin(kTcPassTokens, p.n_tokens - tok0);
    float *out = p.part + (size_t(pu.split) * kNCap + size_t(tok0)) * kIdxRows +
                 size_t(pu.tile) * kTcTileRows;
    un::consume_pass_promote<8, kC>(cons, cs, c.bars, c.pbar_s, chunk, c.bstage_s, c.tmem,
                                    pu.npages, ntok, un::EpiStoreF32{out, kIdxRows}, tid, lane,
                                    warp);
    // all of the CTA's partial stores of the pass precede the ticket's release, and (the
    // tensor-memory fence before the barrier) every thread's tensor-memory reads of the unit
    // precede what follows the barrier (SCORE's writes to the same columns come later). The
    // arrival runs on thread 32, so that thread 0 (QKFIN's poller) goes on at once.
    m3idxtc::attn::tc_fence_before();
    m3idxtc::consumer_sync();
    // ticket_tp's reset (a counting ticket without an epoch, touched only by this kernel): every
    // (tile, pass) gets exactly kProjSplits arrivals per call (one PROJ unit per (tile, split) on
    // its own worker, each unit runs every pass of the call), so its S-th arrival - and the reset
    // right behind it in the same thread - happens in every call, before the kernel's exit; the
    // next call reads the word only after that (stream order: index(L + 1) launches after index(L)
    // completed), and only with ld.relaxed.gpu polls and atomics
    static_assert(
        policy::kProjSplits >= 1 && kTcTiles * policy::kProjSplits <= kGrid,
        "ticket_tp: kProjSplits arrivals per (tile, pass) in every call, the last resets");
    if (tid == 32) {
      const size_t k = size_t(pu.tile) * kTcMaxPasses + pass;
      const uint32_t old = m3idxtc::atom_add_release_gpu(p.ticket + k, 1u);
      if (old + 1u == uint32_t(p.splits)) {
        // the stamp first: its release then waits for no store of this thread (the partials were
        // performed before the arrival's release); the reset follows (read by no one in the call)
        m3idxtc::fence_acquire_gpu();
        m3idxtc::st_release_gpu(p.stamp_tp + k, p.epoch);
        m3idxtc::st_relaxed_gpu(p.ticket + k, 0u);
      }
    }
  }
}

} // namespace proj
} // namespace m3idxb
