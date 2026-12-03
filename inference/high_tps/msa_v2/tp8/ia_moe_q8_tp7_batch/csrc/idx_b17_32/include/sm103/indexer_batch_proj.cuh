#pragma once
// Rank-0 multi-request index PROJ on tcgen05: qk[t][r] = BF16(sum_k x[t][k] W[r][k]) for the 2176
// rows of [Wq; Wk] and the call's N tokens; E4M3 x E4M3 block-scaled MMAs (one UE8M0 scale per row
// / token and K32 block) on the projection unit engine (indexer_tc_unit.cuh). Accumulation: every
// pass of a unit runs the promoted accumulation of the whole-range root (consume_pass_promote<8>):
// each page's eight K32 steps form one truncated FP32 tensor-memory chain, added with
// round-to-nearest into the pass's FP32 running sum in page order; the unit stores the pass's FP32
// partial (S = 4 splits of 7 pages for a Q tile, S = 7 splits of 4 pages for the K tile and for
// every tile of a one-pass call), and QKFIN adds the S partials with round-to-nearest in split
// order from +0, then rounds once to BF16.
//
// Unit = (128-row tile, K split, pass): the tile is one index head (tiles 0..15 the Q heads, 16
// the K head). A call of two 128-token passes (every call of this segment) runs units of one pass
// each (indexer_batch_shape.cuh proj_per_pass / proj_unit_decode: per pass the 16 Q tiles in S =
// policy::proj_splits(N) = 4 splits of 7 pages, then the K tile in policy::kProjSplitsK = 7 splits
// of 4 pages: 2 x 71 = 142 units); a call of one pass runs units (tile, split) with S = 7. A unit
// streams its pages for its pass and stores the pass's FP32 partial. The (tile, pass) ticket
// collects the splits: consumer warp 7 lane 0 of each unit adds 1 with red.release.gpu.add (a
// reduction, no returned value) after the pass's epilogue barrier; the QKFIN items of (tile, pass)
// poll it until it holds S_t, and the QKFIN item of the pass's first request covering the tile
// stores stamp_tp[tile][pass] = epoch (the call's protocol word; relaxed) once its group leader
// observed the full count (indexer_batch_qkfin.cuh qkfin_item); no arrival stores it. The ticket
// keeps its count until the call's last CTA resets it at its exit (indexer_batch_body.cuh,
// cta_exit). The split sum (in split order, FP32, from +0) and QKFIN of each (request, head) are
// items of their own (indexer_batch_qkfin.cuh), so the result does not depend on which CTA ran a
// unit or in which order the splits finished, and no unit waits for the rows of another. CTAs 0 ..
// proj_call_units - 1 own one unit each; the other CTAs start with the QKFIN items.
//
// Roles: the four producer warps stream the unit's weight pages through the ring and fill the B
// stages from the call's token image; the eight consumer warps run the MMAs, the epilogue and the
// ticket.
#include <cuda_bf16.h>

#include "indexer_batch_shape.cuh"
#include "indexer_ia_m3_sync.cuh"
#include "indexer_tc_unit.cuh"

namespace m3idxb {
namespace proj {

namespace un = m3idxtc::attn::unit;
namespace ug = m3idxtc::unit_geom;
static_assert(un::kTile == kTcTileRows && un::kNPass == kTcPassTokens && un::kPageK == kTcPageK,
              "PROJ geometry = unit engine geometry");
// The promoted engine for every pass (a page's K32 steps per truncated chain, the running sum in
// tensor memory) and the register epilogue.

struct ProjParams {
  const uint8_t *pages;      // [kTcTiles][kTcPagesK][un::kPageBytes] index weight unit pages
  const uint8_t *img_codes;  // the call's token image (ncap = kNCap): codes
  const uint8_t *img_scales; //   and UE8M0 scales
  float *part;               // [splits][kNCap][kIdxRows] FP32 partials
  uint32_t *ticket;          // [kTcTiles][kTcMaxPasses], reset by the call's last CTA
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
// filled (the token image rows of the pass are complete). pf_at_once: the call is owner-early
// (indexer_batch_body.cuh owner_early_call) or deep (policy::kProjPrefetchMinContextSum).
template <bool kC, class Gate>
__device__ __forceinline__ void
proj_produce_unit(const ProjParams &p, m3idxtc::Producer &prod, un::UnitBState &bs,
                  const ProjCta &c, int u, Gate &&gate, bool pf_at_once, bool one_feeder = false) {
  const ProjUnit pu = proj_unit_decode(u, p.splits, p.n_tokens);
  const uint8_t *pages = p.pages + (size_t(pu.tile) * kTcPagesK + pu.page0) * un::kPageBytes;
#pragma unroll 1
  for (int pass = pu.pass0; pass < pu.pass0 + pu.npass; ++pass) {
    const un::BImage img{
        p.img_codes, p.img_scales,         kNCap,
        pu.page0,    kTcPassTokens * pass, imin(kTcPassTokens, p.n_tokens - kTcPassTokens * pass)};
    const int pf = imin(m3idxtc::kUnitRingSlots, pu.npages);
    un::produce_a(prod, pages, 0, pf);
    // the unit's pages beyond the ring's first fill enter the ring only once the MMAs free a slot.
    // In an owner-early call (one feed warp in a policy::owner_early call, two in a fused call;
    // indexer_batch_body.cuh one_feeder_call / owner_early_call) and a deep call ptid 0 value-free
    // L2 prefetches them at once (layer weights, written by earlier launches; no value is read), so
    // that those ring refills find them in L2. Any other call issues no such prefetch: the refills
    // copy the pages directly, so the per-SM bulk-copy queue carries only the copies the MMAs wait
    // for.
    if (pf_at_once && prod.ptid == 0)
#pragma unroll 1
      for (int j = pf; j < pu.npages; ++j)
        m3idx::prefetch_l2_bulk(pages + size_t(j) * un::kPageBytes, un::kPageBytes);
    un::produce_pass<kC>(
        prod, bs, c.bars, c.bstage_s, pages, pu.npages, pf, img, [&] { gate(pass); },
        un::NoAfterAhead{}, one_feeder ? 0 : 32);
  }
}

// Consumer warps (all 256 threads): the passes of unit u; after each pass the split ticket's
// arrival (red.release.gpu.add by consumer warp 7 lane 0; the (tile, pass) stamp is stored by a
// QKFIN item, not by an arrival). on_done() runs on every consumer thread after the last pass's
// barrier (which follows every thread's tensor-memory fence of the epilogue), before that pass's
// ticket release (the caller's go[0] arrival does not wait behind a second barrier for the
// releasing thread's GPU-scope fence).
template <bool kC, class OnDone>
__device__ __forceinline__ void
proj_consume_unit(const ProjParams &p, m3idxtc::Consumer &cons, un::UnitCState &cs, uint32_t &chunk,
                  const ProjCta &c, int u, int tid, OnDone &&on_done) {
  const int lane = tid & 31, warp = tid >> 5;
  const ProjUnit pu = proj_unit_decode(u, p.splits, p.n_tokens);
#pragma unroll 1
  for (int pass = pu.pass0; pass < pu.pass0 + pu.npass; ++pass) {
    const int tok0 = kTcPassTokens * pass;
    const int ntok = imin(kTcPassTokens, p.n_tokens - tok0);
    float *out = p.part + (size_t(pu.split) * kNCap + size_t(tok0)) * kIdxRows +
                 size_t(pu.tile) * kTcTileRows;
    // a pass of fewer than 128 tokens (the second pass of B 17..31) promotes and stores only its
    // token columns; column n of the result depends on token n alone
    un::consume_pass_promote<8, kC>(cons, cs, c.bars, c.pbar_s, chunk, c.bstage_s, c.tmem,
                                    pu.npages, ntok, un::EpiStoreF32{out, kIdxRows}, tid, lane,
                                    warp);
    // all of the CTA's partial stores of the pass precede the ticket's release (taken by warp 7,
    // which has no part in the next pass's main loop, so its fence does not hold the scale feed);
    // a reduction without a returned value; stamp_tp is stored by the pass's
    // first-request QKFIN item of the tile once it observes the full count
    // (indexer_batch_qkfin.cuh). the epilogue's tensor-memory loads are fenced before this barrier,
    // so the unit's tensor-memory reads precede SCORE's writes to the same columns behind it
    // (go[0], on_done); no barrier follows the release, so warp 7's fence holds no other consumer
    // warp (the CTA's go[0] arrival and QKFIN items start at once)
    m3idxtc::attn::tc_fence_before();
    m3idxtc::consumer_sync();
    if (pass == pu.pass0 + pu.npass - 1) {
      // The promotion barriers' bytes are op scratch of TOPK (the warp histograms) and of the fused
      // tail later in the call: every wait and arrival on them (all synchronous: one chunk per
      // page, so no tcgen05.commit targets them) precedes the barrier above, and every later write
      // of those bytes follows the consumer barrier that closes the QKFIN items; thread 0
      // invalidates them in between.
      if (tid == 0)
        un::inval_promote_bars(c.pbar_s);
      on_done();
    }
    if (tid == kConsumerThreads - 32)
      m3idxtc::red_release_gpu_add(p.ticket + size_t(pu.tile) * kTcMaxPasses + pass, 1u);
  }
}

} // namespace proj
} // namespace m3idxb
