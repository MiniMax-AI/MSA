#pragma once
// Rank-0 multi-request index PROJ on tcgen05: qk[t][r] = BF16(sum_k x[t][k] W[r][k]) for the 2176
// rows of [Wq; Wk] and the call's N tokens; E4M3 x E4M3 block-scaled MMAs (one UE8M0 scale per row
// / token and K32 block) on the projection unit engine (indexer_tc_unit.cuh). Accumulation: a unit
// (tile, one of S = 7 splits of 4 pages) accumulates each page in one truncated FP32 tensor-memory
// chain of 8 K32 steps (its own accumulator; two MMA warps issue the even and the odd pages), adds
// the page results with round-to-nearest in page order, ((p0 + p1) + p2) + p3, in the epilogue
// (the per-page promoted accumulation of the whole-range root, csrc/idx) and stores the pass's
// FP32 partial; QKFIN adds the S partials with round-to-nearest in split order from +0, then
// rounds once to BF16.
//
// Unit = (128-row tile, K split); the tile is one index head (tiles 0..15 the Q heads, 16 the K
// head). A unit streams its pages for every 128-token pass of the call and stores the pass's FP32
// partial. The (tile, pass) ticket collects the splits (producer warp 8's release reduction after
// the unit's partial stores, proj_ticket_release); the QKFIN item of the pass's first request and
// head = tile waits until it holds S (relaxed polls, fence.acquire.gpu) and stores
// stamp_tp[tile][pass] = epoch (no reader in the call). The split sum (in split order, FP32,
// from +0) and QKFIN of each (request, head) are items of their own (indexer_batch_qkfin.cuh), so
// the result does not depend on which CTA ran a unit or in which order the splits finished, and
// no unit waits for the rows of another. Workers 0 .. 17 S - 1 own one unit each (the policy keeps
// 17 S <= the worker count); the other CTAs start with the QKFIN items.
//
// Roles: one producer thread issues the unit's weight pages into the ring at the entry
// (proj_issue_first_pages: every page of a segment unit fits the ring), the B lane (producer warp
// 1) fills the B stages from the call's token image behind the NORM gate (run_b_lane,
// indexer_batch_body.cuh); the eight consumer warps run the MMAs, the epilogue and the ticket.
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
  uint32_t *ticket;          // [kTcTiles][kTcMaxPasses] (QKFIN's word), reset at cta_exit
  uint32_t *stamp_tp;        // [kTcTiles][kTcMaxPasses] = epoch: every split's partial is stored
  uint32_t epoch;
  int n_tokens;
  int splits;
};

// Per-CTA engine state of the PROJ phase (barriers in static shared memory and the op scratch,
// the CTA's tensor memory allocation).
struct ProjCta {
  un::BarAddrs bars;
  uint32_t bstage_s, tmem;
};

__host__ __device__ constexpr bool proj_compact(int n_tokens) {
  return n_tokens <= un::kCompactTokens;
}

// One thread, before the roles split: the engine's barriers of the phase.
__device__ __forceinline__ void proj_init_barriers(un::Bars *unit_bars, uint32_t bstage_s,
                                                   int n_tokens) {
  un::init_bars(unit_bars);
  if (proj_compact(n_tokens))
    un::init_compact_bars(bstage_s);
}

// One producer thread right after the entry (the ring barriers are initialized before it): pass
// 0's first min(kRingSlots, npages) pages of unit u into ring items 0 .. pf - 1 of a fresh ring,
// with the four producer warps' arrivals made by this thread (per page one arrive.expect_tx, the
// copy, kProducerWarps - 1 arrivals). The items' empty
// waits are the ring's first uses (they pass at once), so the slots are free; the weight pages are
// plan constants (no acquire).
// Pages [j0, j1) of the first pf: the caller may issue them in parts (every page exactly once).
// Structural assumptions of the skipped empty waits (items 0 .. pf - 1 of a ring that nothing used
// before in the CTA's lifetime, phase 0 of each slot's empty barrier): at most one PROJ unit per
// CTA (the ring belongs to it alone), pf <= kRingSlots (min below), and the policy's units all fit
// the ring (pf = npages: pass 0 issues no page() of its own, so no empty wait is ever skipped for a
// slot's second use). A call of the segment is one pass.
static_assert(proj_units(policy::kProjSplits) <= kGrid, "one PROJ unit per CTA: its ring is fresh");
static_assert(kTcPagesK % policy::kProjSplits == 0 &&
                  kTcPagesK / policy::kProjSplits <= m3idxtc::kRingSlots,
              "every PROJ unit's pages fit the ring: the early pages are each slot's first use");
static_assert(kTokensPerRequest * SegRange::kBMax <= kTcPassTokens,
              "one pass per call of the segment: the early pages are pass 0's");
// The compact passes' kOnePass (pass_mainloop; the B lane's run_b_lane): the unit's only pass
// (above), from the CTA's fresh ring and compact stages (one unit per CTA, item and stage counts
// from 0), with every page issued ahead (pf = npages <= kRingSlots) and npages <= the compact stage
// count.
static_assert(kTcPagesK % policy::kProjSplits == 0 &&
                  kTcPagesK / policy::kProjSplits <= int(m3idxtc::kRingSlots) &&
                  kTcPagesK / policy::kProjSplits <= int(un::kCStages),
              "compact PROJ units: one pass, every page ahead, one stage per page");
static_assert(kTcPagesK / policy::kProjSplits <= un::kPassPagesMax &&
                  kTokensPerRequest * SegRange::kBMax <= un::kCompactTokens,
              "every page of a unit has its own accumulator (consume_pass): compact passes of at "
              "most kPassPagesMax pages");
__device__ __forceinline__ void proj_issue_first_pages(const uint8_t *unit_pages,
                                                       const m3idxtc::Ring &ring, int u, int splits,
                                                       int j0, int j1) {
  const ProjUnit pu = proj_unit_decode(u, splits);
  const uint8_t *pages = unit_pages + (size_t(pu.tile) * kTcPagesK + pu.page0) * un::kPageBytes;
  const int pf = imin(m3idxtc::kRingSlots, pu.npages);
  const uint64_t policy = m3idxtc::l2_evict_first();
#pragma unroll 1
  for (int j = j0; j < imin(j1, pf); ++j) {
    const uint32_t full = ring.full_s + uint32_t(j) * 8u;
    m3idxtc::mbar_arrive_expect_tx(full, un::kPageBytes);
    m3idxtc::bulk_g2s_hint(ring.ring_s + uint32_t(j) * m3idxtc::kRingSlotBytes,
                           pages + size_t(j) * un::kPageBytes, un::kPageBytes, full, policy);
    m3idxtc::mbar_arrive_count(full, uint32_t(m3idxtc::kProducerWarps - 1));
  }
}

// Named barrier of the split ticket: the unit's 256 consumer threads arrive after the pass's
// partial stores, producer warp 8 waits and releases the ticket (proj_ticket_release); once per
// call (one pass) on every PROJ CTA. Named barriers: 0 .. 7 the kernel's (indexer_batch_body.cuh,
// indexer_tc_sync.cuh), 8 the QKFIN item publication's (kBarKStamp, indexer_batch_qkfin.cuh), 9
// this one, 10 / 11 the SCORE ticket mailbox's (kBarScoreFlush / kBarScoreDone,
// indexer_batch_score.cuh).
constexpr int kBarProjTicket = 9;
// Consumer warps (all 256 threads): the passes of unit u; after each pass every consumer thread
// arrives on kBarProjTicket after its partial stores (producer warp 8 then releases the split
// ticket: proj_ticket_release).
template <bool kC>
__device__ __forceinline__ void proj_consume_unit(const ProjParams &p, m3idxtc::Consumer &cons,
                                                  un::UnitCState &cs, const ProjCta &c, int u,
                                                  int tid) {
  const int lane = tid & 31, warp = tid >> 5;
  const ProjUnit pu = proj_unit_decode(u, p.splits);
  const int passes = proj_passes(p.n_tokens);
#pragma unroll 1
  for (int pass = 0; pass < passes; ++pass) {
    const int tok0 = kTcPassTokens * pass;
    const int ntok = imin(kTcPassTokens, p.n_tokens - tok0);
    float *out = p.part + (size_t(pu.split) * kNCap + size_t(tok0)) * kIdxRows +
                 size_t(pu.tile) * kTcTileRows;
    un::consume_pass<1, kC, kC>(cons, cs, c.bars, c.bstage_s, c.tmem, pu.npages, ntok,
                                un::EpiStoreF32{out, kIdxRows}, lane, warp);
    // all of the CTA's partial stores of the pass precede the ticket's release: every consumer
    // thread arrives on named barrier kBarProjTicket after its stores and goes on (its QKFIN item /
    // SCORE units) without waiting for the release fence; producer warp 8 of the CTA waits there
    // and issues the split ticket's release reduction (proj_ticket_release). One pass per call of
    // the segment (static_assert above): one arrival per thread and call.
    asm volatile("bar.arrive %0, %1;" ::"n"(kBarProjTicket), "n"(kConsumerThreads + 32) : "memory");
  }
}
// Producer warp 8 of a PROJ CTA (all 32 lanes), after the unit's producer roles: per pass, wait for
// the unit's consumers on kBarProjTicket (they arrive after the pass's partial stores: bar.arrive
// orders them before this warp, the release is cumulative), then lane 0 adds one to the (tile,
// pass) split ticket with a release reduction: the ticket reaching S is QKFIN's signal (release
// sequence, as the NORM tickets); the count stays until the call's last CTA resets it.
// stamp_tp[tile][pass] has no reader in the call; the QKFIN item of the pass's first request and
// head = tile publishes it after its acquire of the full count (qkfin_item_body). Liveness: the
// consumers reach their arrival after the pass's MMAs and epilogue, which wait only for the NORM
// gate and the unit's own operands.
__device__ __forceinline__ void proj_ticket_release(const ProjParams &p, int u, int lane) {
  const ProjUnit pu = proj_unit_decode(u, p.splits);
  const int passes = proj_passes(p.n_tokens);
#pragma unroll 1
  for (int pass = 0; pass < passes; ++pass) {
    asm volatile("bar.sync %0, %1;" ::"n"(kBarProjTicket), "n"(kConsumerThreads + 32) : "memory");
    if (lane == 0)
      m3idxtc::red_release_gpu_add(p.ticket + size_t(pu.tile) * kTcMaxPasses + pass, 1u);
  }
}

} // namespace proj
} // namespace m3idxb
