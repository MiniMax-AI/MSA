#pragma once
// Rank-0 multi-request index PROJ on tcgen05: qk[t][r] = BF16(sum_k x[t][k] W[r][k]) for the 2176
// rows of [Wq; Wk] and the call's N tokens; E4M3 x E4M3 block-scaled MMAs (one UE8M0 scale per row
// / token and K32 block) on the projection unit engine (indexer_tc_unit.cuh). Accumulation: every
// pass runs the promoted accumulation on the plain pass's protocol
// (un::consume_pass_promote_plain): each page of a unit's split one truncated FP32 tensor-memory
// chain of its eight K32 steps, the pages' chains added with round-to-nearest into the unit's FP32
// running sum in page order (14 pages for the S = 2 splits of N = 264..512, policy::proj_splits),
// one epilogue per unit, which stores the pass's FP32 partial; QKFIN adds the S partials with
// round-to-nearest in split order from +0, then rounds once to BF16.
//
// Unit u = (128-row tile, K split, 128-token pass), u = (pass S + split) x 17 + tile; the tile is
// one index head (tiles 0..15 the Q heads, 16 the K head). A unit streams its split's weight pages
// once, for its pass (balanced passes: pass_requests whole requests each), and stores the pass's
// FP32 partial; the MMAs take N = the pass's tokens rounded up to 8. The (tile, pass) ticket
// collects the splits; its last arrival publishes stamp_tp[tile][pass] = epoch. The split sum (in
// split order, FP32, from +0) and QKFIN of each (request, head group) are items of their own
// (indexer_batch_qkfin.cuh), so the result does not depend on which CTA ran a unit or in which
// order the splits finished, and no unit waits for the rows of another. Workers 0 .. 17 S
// passes(N) - 1 own one unit each (the policy keeps 17 S passes(N) <= the worker count); the other
// CTAs start with the QKFIN items.
//
// Roles: producer warp 0 (the ring warp) feeds the unit: its lane 0 issues the first three weight
// pages into the three-slot ring at the CTA's entry (and one L2 prefetch of the (tile, split)'s
// pages on the pass-0 units' CTAs), its lane 1 fills the three B stages from the call's token
// image; the eight consumer warps run the scale feed, the MMAs, the retirement (whose lane issues
// each later weight page into the slot it has just retired: un::AFeed), the epilogue and the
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

// Every call of the segment runs the promoted pass on the plain protocol
// (consume_pass_promote_plain): the CTA's one PROJ unit is one pass; its two accumulators are
// guarded by the promotion barriers (PromoteBars at pbar_s: initialized after the CTA's NORM items,
// invalidated after the pass), its chunk count starts at 0 every call. It is the only PROJ pass of
// this instance: its protocol is the one ring_init_barriers and init_bars set up -- the ring's
// second barrier array holds the slots' scale barriers (count 1 + tx), Bars::sfb the B stages'
// scale barriers (count 1 + tx), Bars::sfa the scale feed's one arrival per page for both banks
// (count 4). No call is compact: every call is wider than one compact pass of the whole-range
// engine, and the entry's range check (SegRange::check_call) traps any other call before its work.
static_assert(policy::SegRange::kNMin > un::kCompactTokens,
              "PROJ: every call is wider than one compact pass");

// One thread, before the roles split: the engine's barriers of the phase. The promotion barriers
// (dynamic shared memory above the B stages, pbar_s) are not initialized here: the lookahead NORM
// items' staging rows cover their bytes until the CTA's NORM items end, so proj_init_promote
// initializes them after NORM, and proj_consume_unit invalidates them after the pass, before the
// CTA-width TOPK scratch covers their bytes (PTX: an mbarrier is invalidated before its memory is
// repurposed).
__device__ __forceinline__ void proj_init_barriers(un::Bars *unit_bars) {
  un::init_bars(unit_bars);
}
// One thread of a CTA with a PROJ unit, after the CTA's NORM items (whose last consumer barrier
// ordered every NORM access of the promotion barriers' bytes before it) and before the consumer
// barrier that precedes the unit's pass (which publishes the initialization to the consumer warps,
// the barriers' only users; no asynchronous arrival targets them): the promotion barriers.
__device__ __forceinline__ void proj_init_promote(const ProjCta &c) {
  un::init_promote_bars(c.pbar_s);
  m3idxtc::mbar_fence_init();
}

// The ring warp (producer warp 0; lane 0 the weight pages, lane kBFillPtid the B stages): unit u's
// one pass. gate(pass) runs before the pass's B stages are filled (the token image rows of the pass
// are complete).
// The ring warp at the CTA's entry (before the NORM-done wait): the unit's first ring pages (the
// weight pages are layer constants that no grid writes; the ring region is unused before PROJ).
// The consumers' retire lane issues the later pages (un::AFeed, proj_consume_unit).
__device__ __forceinline__ void proj_produce_unit_first(const ProjParams &p,
                                                        m3idxtc::Producer &prod, int u) {
  const int per_pass = kTcTiles * p.splits;
  const ProjUnit pu = proj_unit_decode(u % per_pass, p.splits);
  const uint8_t *pages = p.pages + (size_t(pu.tile) * kTcPagesK + pu.page0) * un::kPageBytes;
  const int pf = imin(m3idxtc::kRingSlots, pu.npages);
  // each page's scale rows ahead of its codes, on the slot's scale barrier (the plain pass's
  // protocol: the scale feed waits for the scale rows only)
  un::produce_a_split(prod, pages, 0, pf);
}
template <class Gate>
__device__ __forceinline__ void proj_produce_unit(const ProjParams &p, m3idxtc::Producer &prod,
                                                  un::UnitBState &bs, const ProjCta &c, int u,
                                                  Gate &&gate) {
  const int per_pass = kTcTiles * p.splits, pass = u / per_pass;
  const ProjUnit pu = proj_unit_decode(u % per_pass, p.splits);
  // the pass's requests (balanced passes: pass_requests per pass, the last holds the rest)
  const int B = p.n_tokens / kTokensPerRequest, rp = pass_requests(B);
  const int tok0 = kTokensPerRequest * rp * pass;
  const un::BImage img{p.img_codes, p.img_scales, kNCap,
                       pu.page0,    tok0,         kTokensPerRequest * imin(rp, B - rp * pass)};
  // the first ring pages were issued at the CTA's entry (proj_produce_unit_first), the later ones
  // by the consumers' retire lane (un::AFeed, proj_consume_unit): this warp issues the B stages
  un::produce_pass(prod, bs, c.bars, c.bstage_s, pu.npages, img, [&] { gate(pass); });
}

// The weight pages' L2 prefetch is issued in two parts by the ring warp's lane 0 of each pass-0
// unit's CTA: pages kRingSlots .. kPfEntryEnd - 1 of the unit at the CTA's entry (pages
// 0 .. kRingSlots - 1 are the ring's first pages, bulk copied at the entry by every unit of the
// (tile, split)), the rest once the CTA's NORM items are over, so that at the call's start the HBM
// reads of the NORM rows (in calls of the four-warp NORM form prefetched at the entry as well) are
// not queued behind the whole weight stream, while the pages the ring needs first are requested at
// once.
constexpr int kPfEntryEnd = 12;
static_assert(m3idxtc::kRingSlots < kPfEntryEnd && kPfEntryEnd <= kTcPagesK / 2,
              "the entry part of the prefetch: pages after the ring's first ones, within a split");
// One thread of a pass-0 unit's CTA: the L2 prefetch (value-free cp.async.bulk.prefetch.L2, no
// cache hint) of the weight pages j0 .. j1 - 1 of the unit's (tile, split), which the units of
// every pass then stream through their rings: one copy of the call's weight pages is requested, the
// ring copies of the later pages hit L2. The weight pages are layer constants (no grid of the stack
// writes them).
__device__ __forceinline__ void proj_prefetch_unit_l2(const ProjParams &p, int u, int j0, int j1) {
  const int per_pass = kTcTiles * p.splits;
  if (u >= per_pass)
    return; // the pass-0 units cover every (tile, split) once
  const ProjUnit pu = proj_unit_decode(u, p.splits);
  const uint8_t *pages = p.pages + (size_t(pu.tile) * kTcPagesK + pu.page0) * un::kPageBytes;
#pragma unroll 1
  for (int j = j0; j < imin(j1, pu.npages); ++j)
    m3idx::prefetch_l2_bulk(pages + size_t(j) * un::kPageBytes, uint32_t(un::kPageBytes));
}

// Consumer warps (all 256 threads): unit u's one pass; after it the split ticket, whose
// last arrival publishes the (tile, pass) stamp.
template <class Idle>
__device__ __forceinline__ void
proj_consume_unit(const ProjParams &p, m3idxtc::Consumer &cons, un::UnitCState &cs, uint32_t &chunk,
                  const ProjCta &c, int u, int tid, const Idle &idle) {
  const int lane = tid & 31, warp = tid >> 5;
  const int per_pass = kTcTiles * p.splits, pass = u / per_pass;
  const ProjUnit pu = proj_unit_decode(u % per_pass, p.splits);
  const int B = p.n_tokens / kTokensPerRequest, rp = pass_requests(B);
  const int tok0 = kTokensPerRequest * rp * pass;
  const int ntok = kTokensPerRequest * imin(rp, B - rp * pass);
  float *out =
      p.part + (size_t(pu.split) * kNCap + size_t(tok0)) * kIdxRows + size_t(pu.tile) * kTcTileRows;
  // the unit's weight pages: pages kRingSlots .. are issued by the retire lane (un::AFeed)
  const uint8_t *pages = p.pages + (size_t(pu.tile) * kTcPagesK + pu.page0) * un::kPageBytes;
  // MMA N = the pass's tokens rounded up to 8 (88 for an 88-token pass): the epilogue reads only
  // the 32-token chunks below ntok, and every stored column's accumulation is the same per token.
  // kPoll = 2: the scale feed's waits (page landed, bank retired, B stage landed / retired) are
  // mbarrier try_wait loops without the 64-ns back-off, as the retire lane's: once the retire
  // lane issues the weight pages (AFeed) the scale feed sits on the page cycle's chain
  un::consume_pass_promote_plain<2>(
      cons, cs, c.bars, c.pbar_s, chunk, c.bstage_s, c.tmem, pu.npages, ntok,
      un::EpiStoreF32{out, kIdxRows}, tid, lane, warp, un::mma_n(ntok), idle,
      un::AFeed{pages, warp == un::kRetireWarp ? m3idxtc::l2_evict_first() : 0ull});
  // all of the CTA's partial stores of the pass precede the ticket's release (by the last thread);
  // every consumer thread has passed its last access of the promotion barriers (the issue lane's
  // read[] waits, the scale-feed warps' read[] arrivals, all generic; no commit targets them), so
  // thread 0 invalidates them behind this barrier, ahead of the later phases' consumer barriers
  // that order it before the TOPK scratch's writes to their bytes
  m3idxtc::consumer_sync();
  if (tid == 0)
    un::inval_promote_bars(c.pbar_s);
  if (tid == kConsumerThreads - 1) {
    const size_t k = size_t(pu.tile) * kTcMaxPasses + pass;
    const uint32_t old = m3idxtc::atom_add_release_gpu(p.ticket + k, 1u);
    if (old + 1u == uint32_t(p.splits)) {
      // the stamp first: its release does not wait for the reset store (done by the call's end;
      // no thread of the call reads the ticket after its last arrival)
      m3idxtc::fence_acquire_gpu();
      m3idxtc::st_release_gpu(p.stamp_tp + k, p.epoch);
      m3idxtc::st_relaxed_gpu(p.ticket + k, 0u);
    }
  }
}

} // namespace proj
} // namespace m3idxb
