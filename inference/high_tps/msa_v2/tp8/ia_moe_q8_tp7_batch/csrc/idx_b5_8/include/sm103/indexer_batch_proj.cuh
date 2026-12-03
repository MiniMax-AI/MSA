#pragma once
// Rank-0 multi-request index PROJ on tcgen05: qk[t][r] = BF16(sum_k x[t][k] W[r][k]) for the 2176
// rows of [Wq; Wk] and the call's N tokens; E4M3 x E4M3 block-scaled MMAs (one UE8M0 scale per row
// / token and K32 block) on the projection unit engine (indexer_tc_unit.cuh). Accumulation: a unit
// (tile, one of S = 8 page ranges of 3 or 4 pages) runs the promoted accumulation: one truncated
// FP32 tensor-memory chain of 8 K32 steps per page, each added with round-to-nearest into the
// unit's FP32 running sum in page order, and stores the pass's FP32 partial; QKFIN adds the S
// partials with round-to-nearest in split order from +0, then rounds once to BF16.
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
  bool dry; // a dry unit (no split ticket)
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

// Weight pages of a unit issued ahead of each pass's main loop (the ring's slots, at most): the
// same count for the kernel-start copies of pass 0 (indexer_batch_body.cuh, produce_a_early: items
// 0 .. pf - 1 into slots 0 .. pf - 1 of the ring's first use, every slot free) and for the producer
// warps' arrivals on them (Producer::page_rest) and produce_pass's `prefetched`.
__host__ __device__ constexpr int proj_ahead_pages(int npages) {
  return npages < m3idxtc::kRingSlots ? npages : m3idxtc::kRingSlots;
}
static_assert(kTcPagesK / kProjSplitsMax >= 1 && proj_ahead_pages(kTcPagesK) <= m3idxtc::kRingSlots,
              "every PROJ unit has a page; the pages issued ahead fit the ring's free slots");

static_assert(un::kCompactTokens <= kTcPassTokens, "a compact call is one PROJ pass");
// a compact unit's pages all enter the ring at the kernel's start and need no in-pass B stage
// (produce_pass_c_gate): every unit has at most kRingSlots = kCStages pages at the policy's splits
static_assert((kTcPagesK + policy::kProjSplits - 1) / policy::kProjSplits <= m3idxtc::kRingSlots &&
                  (kTcPagesK + policy::kProjSplits - 1) / policy::kProjSplits <=
                      int(un::kCStages) &&
                  proj_ahead_pages((kTcPagesK + policy::kProjSplits - 1) / policy::kProjSplits) ==
                      (kTcPagesK + policy::kProjSplits - 1) / policy::kProjSplits,
              "every PROJ unit's pages are issued at the kernel's start and fit the compact B "
              "stages issued at the gate");
// Producer warps (all four): the passes of unit u. gate(pass) runs before the pass's B stages are
// filled (the token image rows of the pass are complete).
template <bool kC, class Gate>
__device__ __forceinline__ void proj_produce_unit(const ProjParams &p, m3idxtc::Producer &prod,
                                                  un::UnitBState &bs, const ProjCta &c, int u,
                                                  Gate &&gate, bool early_a = false) {
  const ProjUnit pu = proj_unit_decode(u, p.splits);
  const uint8_t *pages = p.pages + (size_t(pu.tile) * kTcPagesK + pu.page0) * un::kPageBytes;
  // a compact call (every call of the segment) is one pass whose pages the caller issued at the
  // kernel's start (early_a: run_producer_unit passes true): the later passes and the in-pass page
  // issue are not compiled for it
  const int passes = kC ? 1 : proj_passes(p.n_tokens);
#pragma unroll 1
  for (int pass = 0; pass < passes; ++pass) {
    const un::BImage img{
        p.img_codes, p.img_scales,         kNCap,
        pu.page0,    kTcPassTokens * pass, imin(kTcPassTokens, p.n_tokens - kTcPassTokens * pass)};
    const int pf = proj_ahead_pages(pu.npages);
    if (kC || (pass == 0 && early_a))
      prod.page_rest(pf); // ptid 0 issued them at the kernel's start (produce_a_early)
    else
      un::produce_a(prod, pages, 0, pf);
    if constexpr (kC) {
      // every page of a compact unit entered the ring at the kernel's start (pf == npages): the
      // gate-time B stages are the pass's only producer work left (produce_pass_c_gate: producer
      // warps 2 and 3 return at once)
      un::produce_pass_c_gate(prod, bs, c.bars, c.bstage_s, pu.npages, img, [&] { gate(pass); });
    } else {
      un::produce_pass<kC>(prod, bs, c.bars, c.bstage_s, pages, pu.npages, pf, img,
                           [&] { gate(pass); });
    }
  }
}

// Consumer warps (all 256 threads): the passes of unit u (the split ticket's arrival follows the
// caller's consumer barrier, proj_ticket_arrive).
template <bool kC>
__device__ __forceinline__ void proj_consume_unit(const ProjParams &p, m3idxtc::Consumer &cons,
                                                  un::UnitCState &cs, uint32_t &chunk,
                                                  const ProjCta &c, int u, int tid) {
  const int lane = tid & 31, warp = tid >> 5;
  const ProjUnit pu = proj_unit_decode(u, p.splits);
  const int passes = kC ? 1 : proj_passes(p.n_tokens); // a compact call is one pass
#pragma unroll 1
  for (int pass = 0; pass < passes; ++pass) {
    const int tok0 = kTcPassTokens * pass;
    const int ntok = imin(kTcPassTokens, p.n_tokens - tok0);
    float *out = p.part + (size_t(pu.split) * kNCap + size_t(tok0)) * kIdxRows +
                 size_t(pu.tile) * kTcTileRows;
    un::consume_pass_promote<8, kC>(cons, cs, c.bars, c.pbar_s, chunk, c.bstage_s, c.tmem,
                                    pu.npages, ntok, un::EpiStoreF32{out, kIdxRows}, tid, lane,
                                    warp);
    // no barrier or arrival here: the split ticket's arrival is made after the caller's consumer
    // barrier by thread kProjArrivalTid (proj_ticket_arrive), so no consumer waits for its release
    // and round trip
  }
}

// thread kProjArrivalTid of a PROJ CTA (not the dry unit), after the consumer barrier that follows
// the unit (indexer_batch_body.cuh): its arrival on the (tile, pass 0) ticket, a release atomic
// (every consumer's partial stores precede that barrier, so they precede the release); the last of
// the S arrivals publishes stamp_tp = epoch (the stamp first, then the ticket's reset)
constexpr int kProjArrivalTid = 32;
static_assert(kProjArrivalTid % 32 == 0 && kProjArrivalTid != 0 &&
                  kProjArrivalTid < kConsumerThreads,
              "a consumer warp's lane 0 other than thread 0, past the unit's consumer barrier");
// stores the arrival's rank among the tile's S splits (the ticket's old value) into *rank_s
// (s_qk_item), the CTA's QKFIN item claim (indexer_batch_qkfin.cuh qkfin_items)
__device__ __forceinline__ void proj_ticket_arrive(const ProjParams &p, int u, int *rank_s) {
  const ProjUnit pu = proj_unit_decode(u, p.splits);
  const size_t k = size_t(pu.tile) * kTcMaxPasses;
  const uint32_t old = m3idxtc::atom_add_release_gpu(p.ticket + k, 1u);
  *rank_s = int(old); // the arrival's rank, the CTA's QKFIN item claim
  if (old + 1u == uint32_t(p.splits)) {
    m3idxtc::fence_acquire_gpu();
    // the stamp first (its release orders the splits' partials, acquired through the ticket),
    // then the ticket's reset (read by no one before the next call)
    m3idxtc::st_release_gpu(p.stamp_tp + k, p.epoch);
    m3idxtc::st_relaxed_gpu(p.ticket + k, 0u);
  }
}

} // namespace proj
} // namespace m3idxb
