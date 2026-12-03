#pragma once
// The rank-0 multi-request index kernel: one launch of kGrid CTAs x 384 threads (8 consumer warps,
// 4 producer warps), one CTA per SM. Work flags: kIndexWork computes the index of the launch's
// index layer (`index`: the next layer with lookahead), kOwnerWork receives the current layer
// (`owner`: its slot words and rank0's X rows; the attention ranks own the attention output,
// indexer_batch_owner.cuh), kIndexChainIn marks a launch that depends on the preceding MoE.
//
// Entry: at the first instruction producer warp 0 lane 0 of a PROJ CTA (and of the dry PROJ CTA)
// initializes the page ring and copies its unit's first weight pages (a PROJ CTA below
// kNormPrefetchRows, which can hold a lookahead NORM item, issues these copies right behind the
// entry barrier instead), and warp 6 lane 0 of CTA c < N prefetches carrier row c into L2; warp 0
// reads the request table into the call's shape (one lane per request slot; traps on a table the
// plan cannot hold) while lanes 0 of warps 1..4 read / advance the CTA's private epoch, the
// predecessor's input epoch, the publication ticket (compute) and the slot's attention epoch
// (receive); thread 0 then advances the use count of the call's B (receive); lane 0 of warp 5
// initializes the CTA's barriers and pipe words under the shape fill, then warp 5 allocates the
// CTA's tensor memory (compute); a CTA barrier, then the launch of the dependents by thread 0
// (every entry store precedes it), the register split (producers 72, consumers 216, every CTA
// alike).
// Consumers (compute): NORM items; the CTA's PROJ unit (CTAs below 17 S; CTA kProjDryCta runs PROJ
// unit 0 once dry); QKFIN items, every one claimed (thread 0's atomicAdd on the call's QKFIN claim
// word until the table is empty; CTAs fbase and fbase + 1 (fbase = max(free0, 17 B); at B 5 CTA 144
// for the Q-head one) first run one warm item); then the index loop (index_tail): SCORE units while
// the CTA can claim them, then TOPK units (ticketed queue head, claimable test before the atomic)
// until every TOPK unit of the call is claimed. No QKFIN item, SCORE unit or TOPK unit is assigned
// to a CTA: a CTA that has not arrived holds none, the resident CTAs claim them all. Exceptions to
// SCORE first, all CTA-uniform: in a call of several SCORE rounds, CTAs fbase and fbase + 1 run the
// call's unit 0 once dry before their claims, in a one-round call CTA fbase + 2 does (at B 5 CTA
// 144 alone, in either call); CTA kTopkDryCta runs TOPK unit 0 once dry before its first SCORE step
// when that unit takes the rank select; a rank-select row of a record call (score_rec_call) carries
// key records, which its claimed TOPK unit reads; in a call of several SCORE rounds whose LPT-first
// request has at most kGrid SCORE units, CTA kTopkDryCta (a late CTA; the only one) posts no
// claim-ahead request during its first claimed SCORE unit, then waits in topk_claim as a late CTA
// for its first TOPK unit (the SCORE table may still hold unclaimed units) and runs it, then claims
// no further SCORE unit (the other CTAs take the table's rest; the TOPK claims follow). In a split
// call (lookahead index + owner) a CTA outside the k(B, context sum) late CTAs may leave once it
// finds nothing claimable (may_leave), so that the MoE kernel, launched at the entry trigger, takes
// its SM.
// Producers: the PROJ unit's operand feed (behind the pass's stamp_x; in a compact pass producer
// warps 2 and 3 return after their ring arrivals, warps 0 and 1 issue the gate-time B stages behind
// ptid 32's gate and named barrier 3), then warp 0 lane 0 the CTA's SCORE claim-ahead server (not
// in a call whose SCORE units fit one round, whose consumers post no claim-ahead request
// (no_ahead): the server lane skips its loop), in a call of several SCORE rounds warp 3 lane 0 the
// SCORE ticket arrivals of the CTA's units (in a call whose SCORE units all fit one round consumer
// thread 0 makes its unit's arrival itself), and warp 2 the owner tasks (receive; the residual half
// rows' packet pages and residual lines prefetched into L2 behind the token's NORM-stamp acquire).
// No phase waits for a later phase, every CTA is resident, so the waits (stamps, tickets, the TOPK
// queue head, records and ACKs of other ranks) always resolve.
// Exit: the CTA's tensor memory is released by warp 5 when its SCORE claims run out (index_tail's
// score_empty transition), else (a call without SCORE units) at the exit behind the CTA barrier.
// The CTA's exit count (the atomic on the call's exit word; the kGrid-th count's CTA resets the
// claim set) is made by the server lane, early once the CTA's last claim-set access is done
// (exit_count_early) or at the exit behind the CTA barrier (cta_exit). Then thread 0's panel
// barrier arrival (receive) and every thread's grid wait (kIndexChainIn).
// Shared memory: the op scratch serves PROJ (B stages), then SCORE and TOPK in turn; their
// barriers are static, and a TOPK unit invalidates SCORE's staged Q image.
#include "indexer_batch_launch.h"
#include "indexer_batch_norm.cuh"
#include "indexer_batch_owner.cuh"
#include "indexer_batch_proj.cuh"
#include "indexer_batch_qkfin.cuh"
#include "indexer_batch_score.cuh"
#include "indexer_batch_topk.cuh"
#include "segment.h"

namespace m3idxb {

namespace body {

namespace un = m3idxtc::attn::unit;
namespace ug = m3idxtc::unit_geom;
static_assert(m3idxtc::attn::kTcTmemCols >= score::kTmemCols,
              "one allocation serves PROJ and SCORE");

__shared__ __align__(8) uint64_t s_ring_bars[2 * m3idxtc::kRingSlots];
__shared__ __align__(8) un::Bars s_unit_bars;
__shared__ __align__(8) uint64_t s_score_bars[3];
__shared__ __align__(8) uint64_t s_topk_bar[2]; // the fine row's, then the key row's
__shared__ uint32_t s_tmem;
__shared__ BatchShape s_shape;
__shared__ uint32_t s_epoch, s_input_epoch, s_pub;
// The early exit count of a compute call. s_prod_done: producer warps 1..3 whose work of the call
// is done (red.release.cta by each warp's lane 0); s_claims_done: 1 when consumer thread 0 made its
// last claim-set access inside a TOPK unit (st.release.cta right after the unit's head read at or
// past the unit count, with the CTA's SCORE claims over and no pending ticket), else 2 at the end
// of its index loop (a plain store: no early count, the exit is counted behind the CTA barrier);
// s_exit_state / s_exit_old: the server lane counted the CTA's exit (1) and the count's old value.
// Each word has one writer per call (s_prod_done: atomic adds), all four zeroed at the entry before
// the CTA barrier.
__shared__ uint32_t s_prod_done, s_claims_done, s_exit_state, s_exit_old;
// SCORE ticket ring of a CTA (see score_arrival_lane): consumer thread 0 posts each finished SCORE
// unit (the ring word unit << 4 | request) in a call of several SCORE rounds, producer warp 3 lane
// 0 counts them on the request tickets. It lives at the top of the op scratch, above every phase's
// footprint (PROJ unit engine 87,040 B and its barriers up to 93,888 B, SCORE up to
// score::kBtLimit = 93,760 B with its block-table rows, TOPK 86,016 B; static_asserts below): head,
// tail, end words, then kTkRing entries.
constexpr uint32_t kTkRing = 64;
constexpr uint32_t kTkWordsOff = m3ia::kOpScratchBytes - kTkRing * 4u - 16u;
// below the ring words: the load mbarrier of SCORE's raw buffer 1 (8 B), then the unit word of the
// CTA's current SCORE step (score::unit_pack; consumer thread 0 -> consumers, beside the take word)
constexpr uint32_t kScoreBar1Off = kTkWordsOff - 16u;
constexpr uint32_t kStepUnitOff = kScoreBar1Off + 8u;
// after it, the early word (the number of the SCORE step whose take and unit words consumer thread
// 0 wrote during the step before; 0 from the entry). Its only writer in the call is
// score::score_early_take_slow, called by score::score_mid_take_post (score_early_take, the take
// after the readout, writes nothing)
constexpr uint32_t kEarlyOff = kStepUnitOff + 4u;
static_assert(kEarlyOff + 4u <= kTkWordsOff, "the early word below the ticket ring's words");
// below it: the SCORE claim-ahead words (request, response sequence, response value, the
// response's unit word)
constexpr uint32_t kAheadOff = kScoreBar1Off - 16u;
static_assert(kStepUnitOff + 4u <= kTkWordsOff && kStepUnitOff % 4u == 0u,
              "the step's unit word lies in the padding after SCORE's second load barrier");
// A image 1 and the block-table rows lie in the PROJ engine's window from kStagingOff (no PROJ pass
// writes it) and above it, below the engine's barriers (which lie above every phase's buffers)
static_assert(score::kA1Off >= ug::kStagingOff && score::kBtOff >= score::kA1Off &&
                  score::kScratchEnd <= ug::kPromoteBarOff,
              "A image 1 and the block-table rows below the PROJ engine's barriers");
static_assert(
    score::kRaw1Off + score::kRawScaleRel + 256u * 8u <= ug::kStagingOff &&
        score::kBtOff >= ug::kStagingOff,
    "SCORE's raw buffers below the PROJ engine's upper window, the block-table rows in it "
    "and above");
// the PROJ engine's mbarriers in the op scratch (promote, compact stages) lie in bytes no phase of
// the call writes: above every phase's op-scratch footprint (TOPK's select words and fine stage,
// SCORE's buffers and block-table rows, the engine's B stages and staging window) and below the
// claim-ahead words, so they are never repurposed within the launch (no mbarrier.inval needed)
static_assert(
    ug::kPromoteBarOff >= topk::kFineStageOff + topk::kFineCompactTokBytes &&
        ug::kPromoteBarOff >= topk::kScratchEnd && ug::kPromoteBarOff >= score::kScratchEnd &&
        ug::kPromoteBarOff == score::kBtLimit && ug::kPromoteBarOff >= ug::kScratchEnd &&
        ug::kUnitBarEnd <= kAheadOff,
    "TOPK's and SCORE's op-scratch ends below the PROJ engine's barriers, which end below "
    "the pipe words");
// SCORE's Q-image barrier in the 16 bytes between the PROJ engine's barriers and the claim-ahead
// words, which no phase writes
static_assert(score::kQBarOff == ug::kUnitBarEnd && score::kQBarOff % 8u == 0u &&
                  score::kQBarOff + 8u <= kAheadOff && score::kQBarOff >= score::kScratchEnd &&
                  score::kQBarOff >= topk::kFineStageOff + topk::kFineCompactTokBytes,
              "the Q-image barrier outside every phase's op scratch");
// the server lane's block-table copy barrier in the 8 bytes after it
static_assert(score::kBtBarOff == score::kQBarOff + 8u && score::kBtBarOff % 8u == 0u &&
                  score::kBtBarOff + 8u <= kAheadOff && score::kBtBarOff >= score::kScratchEnd &&
                  score::kBtBarOff >= topk::kFineStageOff + topk::kFineCompactTokBytes &&
                  score::kBtBarOff >= ug::kUnitBarEnd && qkfin::kWarmEnd <= score::kBtBarOff,
              "the block-table copy barrier outside every phase's op scratch");
static_assert(kAheadOff >= ug::kScratchEnd && kAheadOff >= score::kScratchEnd &&
                  kAheadOff >= topk::kFineStageOff + topk::kFineCompactTokBytes &&
                  kScoreBar1Off % 16u == 0u,
              "the ticket ring and the SCORE barrier are outside every phase's op scratch");
// QKFIN's code warm-up (qkfin_items): the warm item's partial reads stay inside the weight pages
// (eight rows of kIdxRows floats), its stores inside the op scratch
// below the pipe words (a CTA without a PROJ unit: its op scratch is idle until its SCORE)
static_assert(qkfin::kWarmSrcBytes <= size_t(kTcTiles) * kTcPagesK * un::kPageBytes &&
                  qkfin::kWarmEnd <= kAheadOff,
              "the QKFIN warm item reads the weight pages and writes the idle op scratch");
// a TOPK unit (and the compact select's member list / flags / select words, all below
// topk::kScratchEnd) never writes the SCORE pipe's barrier, claim-ahead words or ticket ring
static_assert(topk::kScratchEnd <= topk::kFineStageOff &&
                  topk::kFineStageOff + topk::kFineCompactTokBytes <= kAheadOff &&
                  kAheadOff + 16u <= kScoreBar1Off && kScoreBar1Off + 16u <= kTkWordsOff,
              "TOPK scratch end below the SCORE pipe barriers' offset");
// head / tail are free-running u32 counters (index head % kTkRing): the wrap at 2^32 keeps the
// slot sequence only for a power-of-two ring; the poster waits while head - tail >= kTkRing.
static_assert(kTkRing >= 2 && (kTkRing & (kTkRing - 1)) == 0, "ticket ring of a power-of-two size");
// the CTAs that run a dry SCORE unit first; its A image source lies inside the weight pages
constexpr int kScoreWarmCtas = 2;
// the SCORE warm-up CTA of a one-round call (its SCORE units fit one round of the workers): the
// first CTA without a PROJ unit after the multi-round warm-up CTAs (no QKFIN code warm-up item, no
// PROJ / TOPK warm-up role), idle from its NORM item (a code warm-up role only).
constexpr int kScoreWarmCta1 = kScoreWarmCtas;
// the CTA that runs TOPK unit 0 dry (the grid's last: no PROJ unit, beyond the SCORE and QKFIN
// warm-up CTAs, no static QKFIN item, no NORM item at B >= 5)
constexpr int kTopkDryCta = kGrid - 1;
// the CTA that runs PROJ unit 0 dry (no PROJ unit, no SCORE / QKFIN / TOPK warm-up role, no static
// QKFIN item, no NORM item at any B of the segment: idle from its entry)
constexpr int kProjDryCta = kGrid - 3;
__host__ __device__ constexpr int seg_norm_items_max() {
  int m = 0;
  for (int B = m3batch::seg::ThisRange::kBMin; B <= m3batch::seg::ThisRange::kBMax; ++B)
    m = B * policy::norm_slices(kTokensPerRequest * B) > m
            ? B * policy::norm_slices(kTokensPerRequest * B)
            : m;
  return m;
}
static_assert(kProjDryCta >= proj_units(policy::kProjSplits) + kScoreWarmCtas &&
                  kProjDryCta < kTopkDryCta - 1 &&
                  kProjDryCta >= kProjHeads * m3batch::seg::ThisRange::kBMax &&
                  kProjDryCta >= seg_norm_items_max() &&
                  ((kTokensPerRequest - 1) * kIdxRows + kTcTileRows) * 4 <=
                      int(ug::kPromoteBarOff) &&
                  proj::proj_compact(kTokensPerRequest) ==
                      proj::proj_compact(kTokensPerRequest * m3batch::seg::ThisRange::kBMin) &&
                  proj::proj_compact(kTokensPerRequest) ==
                      proj::proj_compact(kTokensPerRequest * m3batch::seg::ThisRange::kBMax),
              "the dry PROJ CTA has no PROJ unit, no other warm-up role, no Q-head QKFIN item (at "
              "B >= 7 it runs request 6's K item after its dry unit) and no NORM item; its eight "
              "partial rows (pitch kIdxRows, tile 0) fit the op scratch below the PROJ engine's "
              "barriers; it runs the same PROJ path (compact or not) as the call");
// no K-head QKFIN item is placed on a CTA (every QKFIN item is claimed, indexer_batch_qkfin.cuh
// qkfin_items)
static_assert(qkfin::kWarmIdleFirst >= seg_norm_items_max() && qkfin::kWarmIdleEnd == kProjDryCta &&
                  qkfin::kWarmIdleFirst >= proj_units(policy::kProjSplits) + kScoreWarmCtas &&
                  qkfin::kWarmIdleFirst > proj_units(policy::kProjSplits) + kScoreWarmCta1 &&
                  qkfin::kWarmIdleFirst >= kProjHeads * m3batch::seg::ThisRange::kBMax,
              "the idle warm-up CTA has no NORM item at any B, no PROJ unit, no Q-head QKFIN item, "
              "is not a K-head item CTA of the call (it follows them), not the one-round SCORE "
              "warm-up CTA and below the PROJ / TOPK warm-up CTAs");
static_assert(kTopkDryCta - 1 >= proj_units(policy::kProjSplits) + kScoreWarmCtas &&
                  policy::late_ctas(1, int64_t(1) << 19) >= 2,
              "CTA kTopkDryCta - 1 has no PROJ unit and no warm-up role, and is a late CTA of the "
              "calls of several SCORE rounds");
static_assert(kTopkDryCta >= proj_units(policy::kProjSplits) + kScoreWarmCtas &&
                  kTopkDryCta >= kProjHeads * m3batch::seg::ThisRange::kBMax &&
                  m3batch::seg::ThisRange::kBMin *
                          policy::norm_slices(kTokensPerRequest * m3batch::seg::ThisRange::kBMin) <=
                      kTopkDryCta,
              "the TOPK warm-up CTA has no PROJ unit, no warm-up role, no QKFIN item and no NORM "
              "item at the segment's smallest B");
static_assert(proj_units(policy::kProjSplits) + kScoreWarmCta1 < kProjDryCta &&
                  proj_units(policy::kProjSplits) + kScoreWarmCta1 < kTopkDryCta - 1,
              "the one-round SCORE warm-up CTA has no other warm-up role");
// the warm-up roles of the CTAs fbase = max(free0, 17 B) .. fbase + 2 (the warm items, the dry
// SCORE units) lie below kWarmIdleBase (the idle warm-up CTA kWarmIdleBase + B at B 5) at every B
__host__ __device__ constexpr bool fbase_roles_ok() {
  for (int B = m3batch::seg::ThisRange::kBMin; B <= m3batch::seg::ThisRange::kBMax; ++B) {
    const int fb = proj_units(policy::kProjSplits) > kProjHeads * B
                       ? proj_units(policy::kProjSplits)
                       : kProjHeads * B;
    if (fb + kScoreWarmCta1 >= qkfin::kWarmIdleBase || fb + kScoreWarmCtas > qkfin::kWarmIdleBase)
      return false;
  }
  return true;
}
static_assert(fbase_roles_ok(), "the warm-up CTAs fbase .. fbase + 2 lie below kWarmIdleBase");
static_assert(size_t(kTcTiles) * kTcPagesK * un::kPageBytes >= kQImageBytes &&
                  kScoreWarmCtas >= 1 && proj_units(policy::kProjSplits) + kScoreWarmCtas <= kGrid,
              "the SCORE warm-up CTAs exist and read inside the weight pages");
// unit | buffer << 28 | prefetched << 29 | Q image << 30 (the take word and the claim-ahead
// response): every unit index of the plan is below 2^28 (at most kMaxB requests of 2^20 history in
// 32-key units)
static_assert(int64_t(kMaxB) * (int64_t(1) << 20) / kBlockTokens * kIdxCentroids / 32 <
                  (int64_t(1) << 28),
              "SCORE unit indices fit 28 bits");
// L2 prefetch of the lookahead carrier rows at the kernel's start (run): the call's rows 0 .. N - 1
// (N read from the request table by the prefetching lane), at most the token capacity of the
// segment's largest call (B 5..8: N <= 64), in bounds of the kNCap-row region
constexpr int kNormPrefetchRows = 8 * kTokensPerRequest;
static_assert(kNormPrefetchRows <= kNCap && kNormPrefetchRows <= kGrid && (kH * 2) % 16 == 0,
              "one carrier row per CTA, inside the kNCap-row region");
// The request counts whose use-count words the entry loads ahead of the shape (run): the
// segment's range (segment.h: B 5..8); a call outside it (none in this segment) takes the plain
// advance after the shape.
constexpr int kUseSpecB0 = m3batch::seg::ThisRange::kBMin;
constexpr int kUseSpecB = m3batch::seg::ThisRange::kBMax - m3batch::seg::ThisRange::kBMin + 1;
static_assert(kUseSpecB0 >= 1 && kUseSpecB >= 1 && kUseSpecB <= 8 &&
                  kUseSpecB0 + kUseSpecB - 1 <= kMaxB,
              "a few use-count words of request counts the arena holds");
struct TkRing {
  uint32_t *head, *tail, *end;
  int *e;
  uint32_t *take; // the SCORE unit of the CTA's current step (consumer thread 0 -> consumers)
};
__device__ __forceinline__ TkRing tk_ring(uint8_t *dyn) {
  uint32_t *w = reinterpret_cast<uint32_t *>(dyn + kTkWordsOff);
  return TkRing{w, w + 1, w + 2, reinterpret_cast<int *>(w + 4), w + 3};
}

__device__ __forceinline__ uint32_t ld_acquire_cta_shared(const uint32_t *p) {
  uint32_t v;
  asm volatile("ld.acquire.cta.shared::cta.u32 %0, [%1];"
               : "=r"(v)
               : "r"(m3idx::smem_u32(p))
               : "memory");
  return v;
}
__device__ __forceinline__ void st_release_cta_shared(uint32_t *p, uint32_t v) {
  asm volatile("st.release.cta.shared::cta.u32 [%0], %1;" ::"r"(m3idx::smem_u32(p)), "r"(v)
               : "memory");
}

// Consumer thread 0, after the closing consumer barrier of a SCORE unit of request b: the unit into
// the CTA's ticket ring (the ring holds kTkRing entries; a full ring waits for the arrival lane).
// The release store of the head orders the entry and, through the consumer barrier before it, every
// store of the unit ahead of the arrival lane's acquire (score_arrival_lane). The entry is the ring
// word unit << 4 | b; the arrival lane reads its request bits. (request indices below kSegLanes:
// batch_shape_load_warp traps a table of more requests)
static_assert(kSegLanes <= 16, "a request index fits the ring word's low four bits");
__device__ __forceinline__ void score_ticket_post(const TkRing &r, int b, int u) {
  const uint32_t head = ld_acquire_cta_shared(r.head);
  while (head - ld_acquire_cta_shared(r.tail) >= kTkRing)
    __nanosleep(32);
  r.e[head % kTkRing] = int((uint32_t(u) << 4) | uint32_t(b));
  st_release_cta_shared(r.head, head + 1u);
}
// Consumer thread 0, after its last post of the call: the server may stop once the ring is empty.
__device__ __forceinline__ void score_ticket_close(const TkRing &r) {
  st_release_cta_shared(r.end, 1u);
}

// Producer warp 0 lane 0 of a compute call, after the CTA's PROJ unit: the claim-ahead server.
__device__ __forceinline__ void score_ahead_server(const TkRing &r, const score::ScoreArgs &sa,
                                                   const BatchShape &s, const score::ScoreCta &scv,
                                                   int cta) {
  // producer warp 0 lane 0 serves the claim-ahead requests only; it returns once the consumers
  // closed the ring (they close it only after their claims ran out, on this lane's response, so
  // every request has been answered)
  uint32_t last_seq = 0u;
  uint64_t q_seen = 0ull; // requests whose Q image this lane has seen complete (score_ahead_serve)
  // the requests' block-table rows into the CTA's shared rows (one bulk copy per request, then this
  // lane's wait), ahead of its first serve: the consumers' first SCORE unit does not load them
  // (score_unit_pipe), and every request of the call reads the shared rows
  if (score::bt_copy_call(sa, s))
    score::bt_copy_rows(sa, s, scv.base_s);
  // the lane's first claim at its start (score::score_reserve_first), read at its first serve; not
  // on the early-TOPK CTA (kTopkDryCta), which posts no request before its claims end. The
  // reservation's estimate counts every unit of the table.
  score::ScoreReserve rsv{0, 0, s.score_units, 0, 0};
  // the start claim on PROJ CTAs only (whose consumers reach SCORE right after their QKFIN items,
  // the first unit's rows prefetched); a CTA without a PROJ unit (QKFIN K-item claims, warm-up
  // roles, the early-TOPK CTA) claims at its first request
  if (s.score_units > kGrid && cta < proj_units(policy::kProjSplits))
    score::score_reserve_first(sa, rsv);
#pragma unroll 1
  for (;;) {
    const uint32_t rq = score::ld_acquire_cta_s(scv.ahead_s);
    if ((rq >> 16) != last_seq) {
      last_seq = rq >> 16;
      if (score::score_ahead_serve(sa, s, scv, last_seq, int(rq & 1u), rsv, q_seen,
                                   (rq & 2u) != 0u) != 0u) // bit 1: the bt rows from global
        score::score_reserve_ahead(sa, s, rsv);
      continue;
    }
    if (ld_acquire_cta_shared(r.end) != 0u)
      break;
    // no back-off between the polls
  }
}
// The arrival lane (producer warp kArrivalWarp lane 0 of a call of several SCORE rounds; the owner
// tasks run on producer warp 2): the SCORE ticket arrivals of the CTA's units in post order;
// a run of consecutive entries of the same request goes on its ticket with one release atomic
// (score_arrive_issue / score_arrive_complete: the arrival that completes the request's units sets
// stamp_s and resets the ticket). The lane acquires each head before reading the entries it covers,
// so the units' key, count and group-maximum stores (ordered before the head's release by the
// consumer barrier) precede its gpu-scope release; the tail advances once the arrival's value is
// read. It returns when the consumers closed the ring and every posted entry is counted. (A lane of
// its own: an arrival's release fence would hold off the server lane's claim-ahead responses.)
constexpr int kArrivalWarp = 3;
__device__ __forceinline__ void score_arrival_lane(const TkRing &r, const score::ScoreArgs &sa,
                                                   const BatchShape &s) {
  uint32_t tail = 0u;
#pragma unroll 1
  for (;;) {
    const uint32_t head = ld_acquire_cta_shared(r.head);
    if (tail == head) {
      if (ld_acquire_cta_shared(r.end) != 0u && ld_acquire_cta_shared(r.head) == tail)
        break;
      // no back-off between the polls
      continue;
    }
    const int b = int(uint32_t(r.e[tail % kTkRing]) & 15u);
    uint32_t n = 1u;
    while (tail + n != head && (uint32_t(r.e[(tail + n) % kTkRing]) & 15u) == uint32_t(b))
      ++n;
    const uint32_t old = score::score_arrive_issue(sa, b, n);
    score::score_arrive_complete(sa, s, b, n, old, [](int) {});
    tail += n;
    st_release_cta_shared(r.tail, tail);
  }
}

__device__ __forceinline__ void pdl_launch_dependents() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }

// Phase stamps of a CTA (%globaltimer ns) into row cta of the index layer's MegaArgs::trace
// [kGrid][m3ia::kTraceSlots], one thread. A diagnostic: the stack's host API passes nullptr (no
// stamps); a caller that sets the pointer gets one row per CTA.
enum TraceSlot : int {
  kTrEntry = 0, // entry words done (after the CTA barrier)
  kTrNorm = 1,  // NORM table claimed out
  kTrProj = 2,  // the CTA's PROJ unit consumed (PROJ CTAs)
  kTrQkfin = 3, // QKFIN table claimed out
  kTrIndex = 4, // the TOPK / SCORE loop left
  kTrLate = 5,  // 1: the CTA is one of the k late CTAs (value, not a time)
  kTrExit = 6,  // the CTA's exit (after the closing barrier)
};
__device__ __forceinline__ void trace(const IndexerBatchLaunch &L, int cta, int slot) {
  if (L.index.trace != nullptr) {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    L.index.trace[size_t(cta) * m3ia::kTraceSlots + slot] = t;
  }
}

template <class T> __device__ __forceinline__ T *at(uint8_t *priv, size_t off) {
  return reinterpret_cast<T *>(priv + off);
}

// The phase arguments of the call from the launch and the entry words.
struct Phases {
  norm::NormArgs na;
  proj::ProjParams pp;
  qkfin::QkfinArgs qa;
  score::ScoreArgs sa;
  topk::TopkArgs ta;
  owner::OwnerArgs oa;
};
__device__ __forceinline__ void phases_of(Phases &p, const IndexerBatchLaunch &L,
                                          const BatchShape &s) {
  uint8_t *pv = L.priv;
  const PrivLayout lay = priv_layout(L.batch);
  uint32_t *claims = at<uint32_t>(pv, claim_off(s.n_requests, 0));
  constexpr int kLineWords = int(priv::kLine / 4);
  const uint32_t epoch = s_epoch;
  const m3ia::MegaArgs &ix = L.index;
  // NORM
  p.na.x_idx = ix.x_idx;
  p.na.x = ix.x;
  p.na.residual = ix.residual;
  p.na.moe_ag = ix.moe_ag;
  p.na.input_gamma = ix.input_gamma;
  p.na.img_codes = pv + priv::kTokImgCodes;
  p.na.img_scales = pv + priv::kTokImgScales;
  p.na.ticket_x = at<uint32_t>(pv, priv::kHdrTicketXq);
  p.na.stamp_x = at<uint32_t>(pv, priv::kHdrStampX);
  p.na.claim = claims + priv::kClaimNorm * kLineWords;
  p.na.epoch = epoch;
  p.na.input_epoch = s_input_epoch;
  p.na.lookahead = ix.idx_lookahead;
  // PROJ
  p.pp.pages = L.proj_pages;
  p.pp.img_codes = p.na.img_codes;
  p.pp.img_scales = p.na.img_scales;
  p.pp.part = L.batch.proj_partial_scratch;
  p.pp.ticket = at<uint32_t>(pv, priv::kHdrTicketProj);
  p.pp.stamp_tp = at<uint32_t>(pv, priv::kHdrStampTp);
  p.pp.epoch = epoch;
  p.pp.n_tokens = s.n_tokens;
  p.pp.splits = policy::kProjSplits;
  p.pp.dry = false;
  // QKFIN
  p.qa.part = p.pp.part;
  p.qa.stamp_tp = p.pp.stamp_tp;
  p.qa.ticket_tp = p.pp.ticket;
  p.qa.splits = policy::kProjSplits;
  p.qa.claim = claims + priv::kClaimQkfin * kLineWords;
  p.qa.qk = at<__nv_bfloat16>(pv, priv::kQkRows);
  p.qa.q_gamma = ix.idx_q_gamma;
  p.qa.k_gamma = ix.idx_k_gamma;
  p.qa.compress_query = ix.idx_compress_query;
  p.qa.q_eps = ix.idx_q_eps;
  p.qa.k_eps = ix.idx_k_eps;
  p.qa.rope = ix.rope;
  p.qa.q_images = pv + priv::kQImage;
  p.qa.idx_tail = ix.idx_tail;
  p.qa.ring_src = ix.idx_tail;
  p.qa.pool_ki = L.batch.pool_ki;
  p.qa.pool_ki_scales = L.batch.pool_ki_scales;
  p.qa.block_tables = L.batch.block_tables;
  p.qa.table_pitch = L.batch.table_pitch;
  p.qa.ticket_q = at<uint32_t>(pv, priv::kHdrTicketQ);
  p.qa.stamp_q = at<uint32_t>(pv, priv::kHdrStampQ);
  p.qa.stamp_k = at<uint32_t>(pv, priv::kHdrStampK);
  p.qa.epoch = epoch;
  // SCORE
  p.sa.q_images = p.qa.q_images;
  p.sa.pool_ki = L.batch.pool_ki;
  p.sa.pool_ki_scales = L.batch.pool_ki_scales;
  p.sa.block_tables = L.batch.block_tables;
  p.sa.table_pitch = L.batch.table_pitch;
  p.sa.keys = at<uint32_t>(pv, lay.keys);
  p.sa.group_max = at<uint32_t>(pv, lay.group_max);
  p.sa.sum_stride = lay.sum_stride;
  p.sa.coarse = at<uint32_t>(pv, priv::kCoarseHist);
  p.sa.fine = at<uint32_t>(pv, priv::kFineHist);
  p.sa.stamp_q = p.qa.stamp_q;
  p.sa.ticket_q = p.qa.ticket_q;
  p.sa.stamp_k = p.qa.stamp_k;
  p.sa.ticket_s = at<uint32_t>(pv, priv::kHdrTicketScore);
  p.sa.stamp_s = at<uint32_t>(pv, priv::kHdrStampS);
  p.sa.claim = claims + priv::kClaimScore * kLineWords;
  p.sa.epoch = epoch;
  p.sa.force_begin = ix.idx_force_begin;
  p.sa.force_end = ix.idx_force_end;
  // TOPK
  p.ta.keys = p.sa.keys;
  p.sa.warm_q = L.proj_pages;
  p.ta.coarse = p.sa.coarse;
  p.ta.fine = p.sa.fine;
  p.ta.group_max = p.sa.group_max;
  p.ta.sum_stride = lay.sum_stride;
  p.ta.ids = at<int32_t>(pv, priv::kIds);
  p.ta.lengths = at<int32_t>(pv, priv::kIdLengths);
  p.ta.ticket_tok = at<uint32_t>(pv, priv::kHdrTicketTok);
  p.ta.ready = at<uint32_t>(pv, priv::kHdrReady);
  p.ta.ticket_s = p.sa.ticket_s;
  p.ta.score_claim = p.sa.claim; // TOPK readiness of a record request (relaxed reads)
  p.ta.stamp_s = p.sa.stamp_s;
  p.ta.epoch = epoch;
  p.ta.head = claims + priv::kClaimTopkHead * kLineWords;
  p.ta.tail = claims + priv::kClaimTopkTail * kLineWords;
  p.ta.sel = L.sel; // the launch's array (no per-thread copy)
  p.ta.acks = L.acks;
  p.ta.pub = s_pub;
  p.ta.force_begin = ix.idx_force_begin;
  p.ta.force_end = ix.idx_force_end;
  p.ta.dry_src = L.proj_pages;
  // owner role
  const m3ia::MegaArgs &ow = L.owner;
  p.oa.ia_main = ow.peers[0];
  p.oa.moe_ag = ow.moe_ag;
  p.oa.x = ow.x;
  p.oa.residual = ow.residual;
  p.oa.residual_out = ow.attn_residual_out;
  p.oa.ticket_owner = at<uint32_t>(pv, priv::kHdrTicketOwner);
  p.oa.stamp_owner = at<uint32_t>(pv, priv::kHdrStampOwner);
  p.oa.input_epoch = s_input_epoch;
  p.oa.epoch = epoch;
}

// Exit rule of a CTA with nothing to claim (split calls): a CTA outside the k late CTAs that holds
// no pending ready-queue ticket leaves once the owner work of the call is done and the TOPK units
// not yet claimed fit the late CTAs' window k x T_W(B) (SCORE is claimed out when this is asked);
// the late CTAs, and every CTA of the other call forms, stay until every TOPK unit is claimed. One
// thread decides, the consumers take the same answer.
__device__ __forceinline__ bool may_leave(const Phases &p, const BatchShape &s, int k_late,
                                          bool receive, int tid) {
  __shared__ int s_leave;
  if (tid == 0) {
    bool ok = !receive || m3idx::ld_acquire_gpu(p.oa.stamp_owner) == p.oa.epoch;
    if (ok) {
      const uint32_t head = imb_ld_relaxed(p.ta.head);
      const int64_t left = int64_t(s.topk_units) -
                           int64_t(head < uint32_t(s.topk_units) ? head : uint32_t(s.topk_units));
      ok = left * policy::kTopkFixedNs <= int64_t(k_late) * policy::moe_window_ns(s.n_requests);
    }
    s_leave = ok;
  }
  m3idx::consumer_sync();
  const bool leave = s_leave != 0;
  m3idx::consumer_sync();
  return leave;
}

// Whether a CTA posts its first claim-ahead request behind its PROJ unit: a PROJ CTA (has_unit) of
// a call of several SCORE rounds (the calls whose server lane serves requests) or of an early-post
// record call (below); CTA-uniform (shape words, CTA index). Its op scratch is free then: every
// consumer fenced its PROJ unit's generic shared-memory accesses (fence.proxy.async.shared::cta)
// before that barrier, the MMAs that read the B stages completed before the unit's epilogue, and a
// PROJ CTA runs no warm QKFIN item (those are on CTAs without a PROJ unit) and no dry SCORE / TOPK
// unit (CTAs at or above fbase >= free0).
// Also in a record call (one SCORE round, score_rec_call: the 4K histories at every B 5 .. 8) with
// SCORE units: every PROJ CTA's server lane, idle in other one-round calls, serves that one request
// (a single unit, score_claim_size, on the call's SCORE claim word; its rows into raw buffer 0,
// from the global block-table entries: bt_global) during the CTA's QKFIN item, then waits for the
// ring's close as in a call of several rounds; the CTA's later units are thread 0's own claims
// (no_ahead). The table's units then go to the first PROJ CTAs to finish their units, rows issued
// about when the splits arrive, instead of to the CTAs without a Q-head item (at B < 8 a tile's
// last S - B split arrivals), whose first SCORE step would come with their late arrival.
__device__ __forceinline__ bool score_early_post_one_round(const BatchShape &s) {
  return score_rec_call(s) && s.score_units > 0;
}
__device__ __forceinline__ bool score_early_post_call(const BatchShape &s, bool has_unit) {
  return has_unit && (s.score_units > kGrid || score_early_post_one_round(s));
}

// Consumers after their PROJ unit and the QKFIN table: SCORE units while the CTA can claim them,
// then TOPK units, until every TOPK unit of the call is claimed or the exit rule lets the CTA leave
// (the exceptions, all CTA-uniform: the dry TOPK unit before the first SCORE step, the early TOPK
// unit between SCORE units, the dry SCORE unit; see the loop below).
__device__ __forceinline__ bool index_tail(const Phases &p, const BatchShape &s,
                                           score::ScoreCta &sc, uint8_t *dyn, int cta, int free0,
                                           bool split, bool receive, int tid, bool &tmem_freed) {
  uint32_t topk_parity = 0u;
  bool score_empty = s.score_units == 0;
  const bool bt_copied = score::bt_copy_call(p.sa, s); // the server lane's copies
  score::ScorePipe pipe;                               // thread 0's
  score::score_pipe_init(pipe, s.score_units);
  // a PROJ CTA of a call of several SCORE rounds (or of an early-post record call,
  // score_early_post_one_round) posted its first claim-ahead request (sequence 1, buffer 1: the
  // answer's rows into raw buffer 0) right behind its PROJ unit's closing consumer barrier (run,
  // score_early_post_call), so its server lane claims that unit and issues its rows during the
  // CTA's QKFIN items; the first SCORE step takes that response (pending) instead of posting or
  // claiming (in a one-round call the later steps claim directly: no_ahead)
  if (score_early_post_call(s, cta < free0)) {
    pipe.seq = 1u;
    pipe.pending = true;
  }

  // the early take's words (thread 0's pipe) and every consumer's SCORE step count
  pipe.take_s = m3idx::smem_u32(tk_ring(dyn).take);
  pipe.unit_s = m3idx::smem_u32(dyn + kStepUnitOff);
  pipe.early_s = m3idx::smem_u32(dyn + kEarlyOff);
  uint32_t step_no = 0u;
  // no unit of the index loop is assigned to a CTA. Every SCORE unit is claimed (thread 0's
  // atomicAdd on the call's SCORE claim word, or the claim-ahead server's claims in a call of
  // several rounds), and every TOPK unit is claimed from the ticketed queue (topk_claim: a ticket
  // only for a claimable unit), so a CTA that has not arrived holds no unit and the resident CTAs
  // take every unit.
  const int n_items = kProjHeads * s.n_requests;
  const int fbase = imax(free0, n_items);
  const int k_late = split ? policy::late_ctas(s.n_requests, s.context_sum) : kGrid;
  const bool late = cta >= kGrid - k_late;
  // a record call's rank-select rows carry key records (indexer_batch_shape.cuh score_rec_call),
  // read by their TOPK units (topk_unit_run's rec)
  const bool rec_call = score_rec_call(s);
  // CTAs free0 and free0 + 1 in a call of several SCORE rounds, CTA free0 + 2 in a one-round call,
  // and at a B with an idle CTA after kWarmIdleBase (qkfin::warm_idle_cta: B 5, CTA 144) that CTA
  // in either call: before its first SCORE claim the CTA runs the call's unit 0 once dry through
  // the SCORE step's own code, so the SCORE code of the call's unit width (copies, staging, MMA
  // issue, readout) enters L2 before the other CTAs' first units need it. A dry unit copies the
  // unit's key rows (blocks of earlier calls: a non-fresh unit only) and the layer's weight pages
  // in place of the Q image (no wait for the Q or K stamps), posts no claim-ahead request and no
  // ticket, and stores no key, count or group maximum (its token rows count no block); the CTA's
  // staged Q image and scales are invalidated after it. A code warm-up only: the dry unit takes no
  // unit; the CTA then claims its units like every other CTA
  const int warm_free = qkfin::warm_idle_cta(s.n_requests);
  bool warm_score =
      cta >= fbase && // fbase (= free0 with eight splits)
      (s.score_units > kGrid ? (warm_free >= 0 ? cta == warm_free : cta < fbase + kScoreWarmCtas)
                             : cta == (warm_free >= 0 ? warm_free : fbase + kScoreWarmCta1)) &&
      s.score_units > 0 && !score::score_fresh(s, score_unit_decode(s, 0));
  // CTA kTopkDryCta (no NORM item at B >= 5, no PROJ unit, no QKFIN item and neither SCORE nor
  // QKFIN warm-up CTA: idle from its entry until the Q image of the first SCORE unit it claims is
  // published; it claims its SCORE units like every CTA) first runs TOPK unit 0 once dry through
  // the TOPK call site below (topk_unit_run, dry: the unit's path on the weight pages, no ACK, id,
  // length, record or row store, no claim), when that unit takes the rank select (a compact row of
  // at most kRankMaxBlocks blocks, e.g. every token of a 4K-history request: a fixed sequence of
  // loads, compares, scans and the publication's ordering, independent of the values): the path's
  // instructions are then in the L2 when the CTAs run their TOPK units (the kernel's code is cold
  // at the call's start; one rank-select unit lies on a one-round call's critical path). Longer
  // compact rows are not run dry (on the weight bytes their select would take the refinement
  // passes, a longer and value-dependent detour).
  bool topk_dry = false;
  if (cta == kTopkDryCta && s.topk_units > 0) {
    const TopkUnit tu0 = topk_unit_decode(s, 0);
    topk_dry = tu0.path == kPathCompact &&
               token_blocks(s.past[tu0.request], tu0.token - kTokensPerRequest * tu0.request) <=
                   kRankMaxBlocks;
  }
  // In a call of more SCORE units than workers whose LPT-first request has at most kGrid SCORE
  // units (the table's first kGrid units in LPT order, claimed first, so that request's SCORE is
  // stored after about the first round; a call led by a longer request, e.g. a 2^20-token history
  // beside 4K ones, runs no early TOPK unit: its head TOPK unit becomes claimable only late in the
  // SCORE phase), CTA kTopkDryCta (a late CTA: k >= 8 in such a call; never together with the dry
  // TOPK unit: !topk_dry) runs its first claimed SCORE unit (thread 0's own claim) without posting
  // a claim-ahead request (no copy in flight into its op scratch afterwards), then takes its first
  // TOPK unit (topk_claim as a late CTA, while the SCORE table may still hold unclaimed units: the
  // wait ends once the head unit's request, lpt[0], has its SCORE units stored): the TOPK path's
  // instructions are in the L2 when the CTAs run the call's other TOPK units at its end. One CTA:
  // one early unit brings the path into the L2, and the CTA before it stays a SCORE worker. It
  // claims no SCORE unit after that early TOPK unit, so a CTA that spent a TOPK unit's time
  // mid-SCORE does not take one of the table's last units after the CTAs that stayed on SCORE (the
  // other CTAs claim the rest: every unit is still claimed once by the disjoint atomicAdd ranges of
  // the CTAs that keep claiming).
  bool topk_early = cta == kTopkDryCta && s.score_units > kGrid && s.topk_units > 1 && late &&
                    !topk_dry && request_score_units(s.past[s.lpt[0]], s.score_width) <= kGrid;
  bool early_wait = false; // CTA-uniform: its first SCORE unit ran, the early TOPK unit not yet
  if (topk_early)
    pipe.no_ahead = true;
  int ticket = -1; // thread 0: the CTA's pending ready-queue ticket
  bool has_ticket = false;
  uint32_t head_seen = 0u; // thread 0: the ready-queue head read during the CTA's last TOPK unit
  uint32_t claim_seq = 0u; // every consumer thread: topk_claim calls so far (the result slot)
  // whether the loop closed the CTA's ticket ring (CTA-uniform: the loop's SCORE path is), so the
  // close after the loop is not repeated
  bool ring_closed = false;
  // thread 0, a one-round call: its unit's ticket arrival issued after the unit, its returned value
  // read (score_arrive_complete) before its next arrival or at the end of the CTA's index loop
  int arr_b = -1;
  uint32_t arr_old = 0u;
  // the one-round call's repeated first claim done
  bool retried = s.score_units > kGrid;
#pragma unroll 1
  for (;;) {
    // SCORE first: while the CTA can claim SCORE units it runs them without looking at the TOPK
    // queue (a TOPK unit becomes claimable only behind its request's SCORE completion, or a record
    // request's once its SCORE units are all claimed, and the SCORE units of the call's last
    // requests gate its end); then TOPK units until every one is claimed. The record requests'
    // liveness rests on this order: a CTA runs every SCORE unit it claimed before it takes a TOPK
    // ticket. The exceptions: the dry TOPK unit 0 runs before the first SCORE step (topk_dry), and
    // the early-TOPK CTA (CTA 147 only) takes one TOPK unit (claimed from the queue) after its
    // first SCORE unit, a claimed one (early_wait), then no further SCORE unit
    if (!score_empty && !topk_dry && !early_wait) {
      // thread 0: the dry unit, else the unit claimed during the previous one, else a claim now;
      // the take word unit | buffer << 28 | rows prefetched by the server << 29 | Q image copied by
      // the server << 30
      //  load-barrier arrival made early << 31 (set only by the early take, score_mid_take_post)
      // (0xffffffff: no unit) and the step's unit word (the unit decoded once: by the server lane
      // for a claim-ahead response, else here) to the consumers
      const TkRing tr = tk_ring(dyn);
      uint32_t *const step_unit = reinterpret_cast<uint32_t *>(dyn + kStepUnitOff);
      // this step's take and unit words were written by thread 0 during the previous unit
      // (score::score_mid_take_post -> score_early_take_slow, at that 256-key unit's MMA
      // completion, before its closing consumer barrier; score_early_take writes nothing):
      // CTA-uniform, every consumer reads the early word behind that barrier, and thread 0 writes
      // it again only during this step's unit, after its staging barrier
      const uint32_t sn = step_no + 1u;
      const bool pre_taken = *reinterpret_cast<volatile uint32_t *>(dyn + kEarlyOff) == sn;
      step_no = sn;
      if (tid == 0 && !pre_taken) {
        int unit = s.score_units, buf = 0, pre = 0, qpre = 0;
        uint32_t dec = 0u;
        bool decoded = false;
        if (warm_score)
          unit = 0; // unit 0, dry (the CTA's units are claimed below in its next steps)
        if (unit >= s.score_units) {
          // in a call of several SCORE rounds a step without a pending request or response (the
          // CTA's first real step) posts one and takes the server's answer, so the units the server
          // lane claimed at its start are served before any response ends the CTA's claims; thread
          // 0 claims directly only where no request can be posted (no_ahead: a one-round call, the
          // early-TOPK CTA before its early TOPK unit) or once it is claimed out
          if (!pipe.pending && pipe.nx < 0 && !pipe.claimed_out && !pipe.no_ahead &&
              s.score_units > kGrid)
            score::score_ahead_post(sc, pipe, 1); // the answer's rows go into buffer 0
          score::score_ahead_take(sc, pipe);
          if (pipe.nx >= 0) {
            unit = pipe.nx;
            pre = pipe.nx_loaded ? 1 : 0;
            buf = pre != 0 ? pipe.nx_buf : 0;
            qpre = pre != 0 && pipe.nx_q ? 1 : 0;
            dec = pipe.nx_dec;
            decoded = true;
            pipe.nx = -1;
          } else if (!pipe.claimed_out) {
            const int v = int(atomicAdd(p.sa.claim, 1u)); // every unit is claimed
            if (v < s.score_units)
              unit = v;
            else
              pipe.claimed_out = true;
          }
        }
        if (unit < s.score_units && !decoded)
          dec = score::unit_pack(score_unit_decode(s, unit));
        *step_unit = dec;
        *tr.take = unit < s.score_units ? uint32_t(unit) | (uint32_t(buf) << 28) |
                                              (uint32_t(pre) << 29) | (uint32_t(qpre) << 30)
                                        : 0xffffffffu;
      }
      // one barrier: thread 0 writes the take and unit words again only in the next step, behind
      // the consumer barriers inside this step's unit (or never, once the claims ran out: the TOPK
      // claims follow, each behind its own consumer barriers); none when thread 0 wrote them during
      // the previous unit (the early take)
      if (!pre_taken)
        m3idx::consumer_sync();
      if (tid == 0) { // this step's unit may take its successor early
        pipe.step_next = sn + 1u;
        pipe.early_ok = true;
      }
      const uint32_t tw = *reinterpret_cast<volatile uint32_t *>(tr.take);
      const uint32_t uw = *reinterpret_cast<volatile uint32_t *>(step_unit);
      const int su = tw == 0xffffffffu ? s.score_units : int(tw & 0x0fffffffu);
      if (su < s.score_units) {
        const ScoreUnit unit = score::unit_unpack(s, uw);
        score::score_unit_pipe(p.sa, s, sc, pipe, unit, int((tw >> 28) & 1u),
                               ((tw >> 29) & 1u) != 0u, tid, ((tw >> 30) & 1u) != 0u, warm_score,
                               (tw >> 31) != 0u);
        if (warm_score) {     // the dry unit (CTA-uniform): no ticket; its A image and Q scales
          warm_score = false; // are the weight bytes
          sc.cur_req = -1;
          sc.a_req1 = -1;
          sc.tq_req = -1;
          continue;
        }
        if (tid == 0) {
          const int b = unit.request;
          if (s.score_units <= kGrid) {
            // a call whose SCORE units all fit one round (no claim-ahead request for the server
            // lane, no_ahead: the claims are thread 0's own): thread 0 counts the unit's arrival
            // itself, behind the unit's closing consumer barrier (its release atomic orders every
            // consumer's stores, as the arrival lane's arrival does through the ring in a call of
            // several rounds); the ring stays empty. The atomic is issued here and its value read
            // later (the completion, stamp then reset, when it was the request's last arrival), so
            // its round trip runs under the CTA's next steps instead of ahead of them. A CTA may
            // claim more than one unit of such a call, so a pending arrival is completed before the
            // next one is issued; the last pending one at the end of the CTA's index loop. TOPK
            // readiness (topk_unit_ready) accepts the ticket at the unit count before the stamp,
            // and the completing arrival still publishes the stamp before it resets the ticket,
            // both within the call (a record request's readiness is its SCORE claims, its units
            // poll the records instead).
            if (arr_b >= 0)
              score::score_arrive_complete(p.sa, s, arr_b, 1u, arr_old, [](int) {});
            arr_old = score::score_arrive_issue(p.sa, b, 1u);
            arr_b = b;
          } else {
            score_ticket_post(tk_ring(dyn), b, su);
          }
        }
        if (topk_early) // its first unit ran (no claim-ahead posted): a TOPK unit next
          early_wait = true;
        continue;
      }
      score_empty = true;
      // the CTA posts no SCORE ticket after its claims ran out: the ring closes now, so its ticket
      // server stops once it has counted the posted entries (not at the CTA's exit)
      if (tid == 0)
        score_ticket_close(tr);
      ring_closed = true;
      // the CTA's tensor memory released now by its allocating warp (consumer warp 5) instead of at
      // the exit: no SCORE unit follows (the claims ran out; the early TOPK unit comes before this
      // point) and no TOPK unit touches tensor memory, and every consumer's last tensor-memory
      // access (its last SCORE unit's tcgen05.ld / MMA wait, then
      // tcgen05.fence::before_thread_sync; for a CTA without a SCORE unit its PROJ unit's) precedes
      // a consumer barrier that every consumer passed before this point: this step's take barrier,
      // or, when thread 0 wrote this step's take word early (the mid-unit take: the step has no
      // take barrier), the closing consumer barrier of the CTA's previous SCORE unit, behind which
      // every consumer reads the early word; warp 5 then executes tcgen05.fence::after_thread_sync
      // and the release; the exit has no release left on the last CTA's path
      if (tid >> 5 == 5) {
        m3idxtc::attn::tc_fence_after();
        m3idxtc::attn::tc_tmem_dealloc(sc.tmem);
      }
      tmem_freed = true;
    }
    int u;
    if (topk_dry) {
      u = 0;
    } else {
      // every TOPK unit from the ticketed queue (a ticket only for a claimable unit); in a record
      // call (rec_call) a record request is claimable once its SCORE units are claimed
      u = topk::topk_claim(p.ta, s, ticket, has_ticket, tid, head_seen, late, claim_seq,
                           s.topk_units, rec_call);
    }
    if (u >= 0) {
      // a TOPK unit's bulk copies (thread 0: the compact select's fine stage) overwrite shared
      // bytes of the block-table rows the server lane copied at its start (a call of bt_copy_call):
      // thread 0 waits for that copy's phase first (parity 0, the barrier's only phase in the call;
      // complete long before, so a test of the completed phase), so the server's copies precede the
      // unit's into the same bytes on every CTA, also one whose server answered no request (the
      // early-TOPK CTA)
      if (bt_copied && tid == 0)
        m3idx::mbar_wait(m3idx::smem_u32(dyn + score::kBtBarOff), 0u);
      // a record call's rank-select units read their key records (rec); no static last unit
      // (cta_last false). When the CTA's SCORE claims are over and it holds no pending ticket
      // (thread 0's state, CTA-uniform through the take and claim barriers), the unit's head read
      // at or past the unit count is thread 0's last claim-set access (its next claim takes the
      // hint: no load): it releases s_claims_done, so the server lane counts the CTA's exit during
      // the unit's publication, and the unit skips its trailing fence (no bulk copy of the CTA
      // follows: no SCORE or TOPK unit, an exit path without copies)
      topk::topk_unit_run(p.ta, s, u, dyn, m3idx::smem_u32(&s_topk_bar[0]), topk_parity, tid,
                          head_seen, topk_dry, rec_call, false,
                          score_empty && !has_ticket && !topk_dry ? &s_claims_done : nullptr);
      if (topk_dry) {
        // the dry unit's generic shared-memory stores precede the async-proxy copies of the CTA's
        // SCORE units into the same op scratch (every writer fences, then the barrier)
        topk_dry = false;
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        m3idx::consumer_sync();
        continue;
      }
      sc.cur_req = -1; // the unit wrote the op scratch (both A images, the block-table rows)
      sc.a_req1 = -1;
      sc.bt_req = -1;
      // the unit's head read ended the CTA's claims (s_claims_done 1: stored by thread 0 before the
      // publication's consumer barriers, read by every consumer behind them, so CTA-uniform): the
      // next claim would return kTopkAllClaimed from the hint without a head read, so the loop ends
      // here, without that claim's consumer barrier
      if (*reinterpret_cast<volatile uint32_t *>(&s_claims_done) == 1u)
        break;
      if (early_wait) {
        // the CTA's SCORE claims end here (thread 0's pipe claimed out: its next SCORE
        // step takes no unit, posts no claim-ahead request (none is pending: no_ahead held during
        // its first unit) and closes the ring, then the CTA's TOPK claims follow); the unit's
        // generic shared-memory stores precede the CTA's later async-proxy copies into the same op
        // scratch (every writer fences, then the barrier)
        early_wait = false;
        topk_early = false;
        pipe.no_ahead = false;
        if (tid == 0)
          pipe.claimed_out = true;
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        m3idx::consumer_sync();
      }
      continue;
    }
    if (u == topk::kTopkAllClaimed)
      break;
    // in a call whose SCORE units all fit one round, the CTA's first claim that finds nothing
    // claimable is repeated once before the exit rule (its own arrival is already counted: thread 0
    // counts it directly before the claim, so the ring has nothing to drain; the requests complete
    // right after the round)
    if (!retried) {
      retried = true;
      continue;
    }
    if (!late && !has_ticket && may_leave(p, s, k_late, receive, tid))
      break;
    __nanosleep(32); // a generic poll back-off of at most 50 ns
  }
  if (tid == 0) {
    // when no TOPK unit's head read released s_claims_done (1), the value 2 with a plain store: the
    // server lane then makes no early count and counts the exit behind the CTA barrier (cta_exit);
    // no release here, so no MEMBAR.ALL.CTA waiting for thread 0's outstanding stores of its last
    // unit lies on the exit path. Thread 0 reads its own earlier store of the word (one writer).
    if (*reinterpret_cast<volatile uint32_t *>(&s_claims_done) == 0u)
      *reinterpret_cast<volatile uint32_t *>(&s_claims_done) = 2u;
    // the close after the loop only when the loop did not close the ring (a call without SCORE
    // units, or the early TOPK step before the CTA's SCORE claims ran out): the end word is 1
    // already otherwise, and its st.release.cta (a MEMBAR.ALL.CTA waiting for thread 0's
    // outstanding stores of the CTA's last TOPK unit) is not on the exit path
    if (!ring_closed)
      score_ticket_close(tk_ring(dyn));
    if (arr_b >= 0) // the last pending arrival completed (stamp, then reset, if it was the last)
      score::score_arrive_complete(p.sa, s, arr_b, 1u, arr_old, [](int) {});
  }
  return late;
}

// The PROJ gate of a pass (norm_pass_ready: ptid 32's relaxed polls of the xq tickets / NORM
// stamps of every request of the pass, then operand_fence) precedes the producer warps' barrier,
// behind which lane 0 of producer warp w issues gate-time B stage w (produce_pass, behind its own
// fence.proxy.async.global); every such stage copies token-image rows of that pass only (rows
// 128 pass .. of the image). The chain covers every row such a lane copies, for every B: a pass is
// made of whole requests (kTcPassTokens a multiple of kTokensPerRequest, kPassRequests whole
// requests in 16-B groups of request words), so the requests the gate waits for are exactly those
// whose rows the pass's stages copy.
static_assert(kTcPassTokens % kTokensPerRequest == 0 &&
                  (kTcPassTokens / kTokensPerRequest) % 4 == 0,
              "a PROJ pass is whole requests: its gate's acquire covers its gate-time B stages");
template <bool kC>
__device__ __forceinline__ void run_producer_unit(const Phases &p, const proj::ProjParams &pp,
                                                  const BatchShape &s, proj::ProjCta &c,
                                                  uint8_t *dyn, int unit, bool dry) {
  const m3idxtc::Ring ring = m3idxtc::make_ring(dyn + m3ia::kOpScratchBytes, s_ring_bars);
  m3idxtc::Producer prod = m3idxtc::make_producer(ring);
  un::UnitBState bs{0u};
  const uint32_t *stamp_x = p.na.stamp_x, *ticket_x = p.na.ticket_x;
  const uint32_t epoch = p.na.epoch;
  const int B = s.n_requests, slices = norm::norm_request_items(p.na.lookahead, s.n_tokens);
  proj::proj_produce_unit<kC>(
      pp, prod, bs, c, unit,
      [&](int pass) {
        if (!dry) // a dry unit's image rows are the weight pages (plan constants)
          norm::norm_pass_ready(ticket_x, stamp_x, epoch, pass, B, slices);
        un::operand_fence();
      },
      true);
}
template <bool kC>
__device__ __forceinline__ void run_consumer_unit(const proj::ProjParams &pp, proj::ProjCta &c,
                                                  uint8_t *dyn, int unit, int tid) {
  const m3idxtc::Ring ring = m3idxtc::make_ring(dyn + m3ia::kOpScratchBytes, s_ring_bars);
  m3idxtc::Consumer cons{ring, 0u};
  un::UnitCState cs{0u, 0u};
  uint32_t chunk = 0;
  proj::proj_consume_unit<kC>(pp, cons, cs, chunk, c, unit, tid);
}

// Producer warp 0 lane 0 (the server lane, after its serving loop in a call of several SCORE
// rounds, at once in a one-round call) of every compute CTA counts the CTA's exit early, once
// producer warps 1..3 are done (s_prod_done: their owner tasks and the arrival lane's work precede
// their releases) and consumer thread 0 made its last claim-set access inside a TOPK unit
// (s_claims_done 1: its SCORE claims ended before its ring closed, which this lane's return
// follows; its last TOPK claim and the unit's head read precede its release); this lane claims
// nothing after its serving loop. When thread 0 ended its index loop without such a release
// (s_claims_done 2) the lane returns without a count and counts behind the CTA barrier (cta_exit,
// s_exit_state 0). The count is cta_exit's atom.add.acq_rel.gpu on the exit word (old value into
// s_exit_old, s_exit_state = 1); the exit after the CTA barrier finishes cta_exit's work (the
// kGrid-th count's CTA resets the claim set). The waits end: warps 1..3 finish their work and
// thread 0 sets s_claims_done at the end of its index loop at the latest, neither waiting for this
// lane after the ring's close.
__device__ __noinline__ void exit_count_early(uint32_t *claim_set) {
  uint32_t cd;
#pragma unroll 1
  while (ld_acquire_cta_shared(&s_prod_done) < uint32_t(kProducerWarps - 1) ||
         (cd = ld_acquire_cta_shared(&s_claims_done)) == 0u)
    __nanosleep(32); // generic poll back-off <= 50 ns
  if (cd != 1u) // 2: no TOPK unit's head read ended the claims: the count behind the CTA barrier
    return;
  s_exit_old = imb_atom_add(claim_set + size_t(priv::kClaimExit) * (priv::kLine / 4), 1u);
  s_exit_state = 1u;
}

// The calling thread's lane (%laneid), read where it is used.
__device__ __forceinline__ int lane_now() {
  int l;
  asm volatile("mov.u32 %0, %%laneid;" : "=r"(l));
  return l;
}
// All 384 threads of a CTA.
__device__ __forceinline__ void run(const IndexerBatchLaunch &L, uint8_t *dyn) {
  const int cta = blockIdx.x, tid = threadIdx.x, warp = tid >> 5;
  // the lane read from %laneid at each use (lane_now) instead of a value kept from the entry, which
  // ptxas would spill and reload across the phases; the same lane numbers
  const bool compute = (L.work & kIndexWork) != 0, receive = (L.work & kOwnerWork) != 0;
  bool tmem_freed = false; // the consumers released the tensor memory in index_tail
  proj::ProjCta c{};
  c.bstage_s = m3idxtc::smem_u32(dyn + un::kBStageOff);
  c.pbar_s = m3idxtc::smem_u32(dyn + ug::kPromoteBarOff);
  // the weight pages of the CTA's PROJ unit (layer constants, never written by the kernel) into the
  // page ring at once: ptid 0 (producer warp 0, lane 0) initializes the ring's barriers and issues
  // the bulk copies of the unit's first min(4, npages) pages (its own arrival with the expected
  // bytes on each page's full barrier) before the entry words, so the weight stream (the PROJ wall
  // after NORM) starts at the kernel's first instruction instead of after the entry; the other
  // producer warps arrive on these pages after the entry (proj_produce_unit, early_a). CTA
  // kProjDryCta runs PROJ unit 0 dry (its pages copied here like a PROJ CTA's)
  const bool dry_proj = compute && cta == kProjDryCta;
  const bool early_a = compute && (cta < proj_units(policy::kProjSplits) || dry_proj);
  // a CTA that can hold a NORM item of the lookahead form (cta < kNormPrefetchRows, item c = token
  // c) issues these copies right behind its entry barrier instead, so its NORM item does not wait
  // for them at the barrier (its ring barriers are initialized by the generic path)
  const bool early_late = early_a && !dry_proj && cta < kNormPrefetchRows;
  const bool early_now = early_a && !early_late;
  if (early_now && tid == kConsumerThreads) {
    m3idxtc::ring_init_barriers_one(s_ring_bars);
    const m3idxtc::Ring ring = m3idxtc::make_ring(dyn + m3ia::kOpScratchBytes, s_ring_bars);
    const ProjUnit pu = proj_unit_decode(dry_proj ? 0 : cta, policy::kProjSplits);
    m3idxtc::produce_a_early(
        ring, L.proj_pages + (size_t(pu.tile) * kTcPagesK + pu.page0) * un::kPageBytes,
        proj::proj_ahead_pages(pu.npages), un::kPageBytes);
  }
  // the lookahead carrier row of token `cta` into L2 at once (one bulk prefetch, warp 6: idle
  // during the entry): value-free (no architectural effect, no retention hint, no ordering role;
  // the NORM item reads the row only behind the token's NORM stamp), only the call's rows (cta < N,
  // N read from the request table as warp 0 reads it for the shape)
  // token cta's NORM stamp line of the predecessor's arena (its own 128-B line, moe_m3_abi.h
  // norm_token_stamp) into L2 at the first instruction (value-free; the NORM item polls and
  // acquires it right behind the entry barrier)
  if (warp == 6 && lane_now() == 0 && compute && L.index.idx_lookahead != 0 &&
      L.index.moe_ag != nullptr && cta < kNormPrefetchRows)
    asm volatile("prefetch.global.L2 [%0];" ::"l"(L.index.moe_ag + m3moe::arena::kStamps +
                                                  4u * uint32_t(m3moe::norm_token_stamp(cta))));
  if (warp == 6 && lane_now() == 0 && compute && L.index.idx_lookahead != 0 &&
      L.index.x_idx != nullptr && cta < kNormPrefetchRows &&
      cta < __ldcg(reinterpret_cast<const int32_t *>(L.batch.requests) + m3batch::kWordNTokens))
    m3idxtc::prefetch_l2_bulk(L.index.x_idx + size_t(cta) * kH, uint32_t(kH) * 2u);
  // token cta's coarse and fine histogram rows (kCoarseBins + kFineCompactBins words of the private
  // arena: a compact token's SCORE count rows, a record call's key records) into L2 at once, one
  // bulk prefetch each by warp 7 (idle during the entry): value-free (no architectural effect, no
  // retention hint, no ordering role: the rows' writers and readers keep their own edges), only the
  // call's rows (cta < N, N read from the request table as warp 6's prefetch reads it). The rows
  // were last written by the previous call's clears and are cold in L2 at the call's start, so the
  // SCORE units' first reductions into them (a record call's record stores and polls) do not wait
  // for HBM
  if (warp == 7 && lane_now() == 0 && compute &&
      cta < __ldcg(reinterpret_cast<const int32_t *>(L.batch.requests) + m3batch::kWordNTokens)) {
    m3idxtc::prefetch_l2_bulk(at<uint32_t>(L.priv, priv::kCoarseHist) + size_t(cta) * kCoarseBins,
                              uint32_t(kCoarseBins) * 4u);
    m3idxtc::prefetch_l2_bulk(at<uint32_t>(L.priv, priv::kFineHist) +
                                  size_t(cta) * kFineCompactBins,
                              uint32_t(kFineCompactBins) * 4u);
  }
  // thread 0 (receive calls): the CTA's use-count words of every request count of the segment's
  // range (its own grid state: this CTA is their only writer, and every B's word lies in the
  // arena), loaded now, under the request table's round trip, so the call's use count advances
  // without another round trip once the shape is known (same word, value + 1, same stores)
  uint32_t use_spec[kUseSpecB];
  if (tid == 0 && receive) {
#pragma unroll
    for (int i = 0; i < kUseSpecB; ++i)
      use_spec[i] =
          imb_ld_relaxed(reinterpret_cast<uint32_t *>(L.owner.peers[0] +
                                                      m3ia::arena::epoch_b_off(kUseSpecB0 + i)) +
                         cta);
  }
  if (warp == 0)
    batch_shape_load_warp(s_shape, L.batch, kGrid, lane_now());
  // the entry words that do not depend on the call's shape, each on lane 0 of its own warp (their
  // round trips overlap the request table's; every one of them precedes the CTA barrier below,
  // so every entry store still precedes the launch of the dependents)
  if (warp == 1 && lane_now() == 0) {
    uint32_t *ep = at<uint32_t>(L.priv, priv::kHdrEpoch) + cta;
    s_epoch = imb_ld_relaxed(ep) + 1u;
    imb_st_relaxed(ep, s_epoch);
  }
  if (warp == 2 && lane_now() == 0) {
    const uint8_t *ag = L.owner.moe_ag != nullptr ? L.owner.moe_ag : L.index.moe_ag;
    s_input_epoch = ag != nullptr ? m3ia::moe_input::epoch(ag, cta) : 0u;
  }
  if (warp == 3 && lane_now() == 0)
    s_pub = compute ? m3ia::publication_of_ticket(atomicAdd(L.pub_ticket, 1u)) : 0u;
  // the slot's attention epoch (the MoE epoch takes it)
  if (warp == 4 && lane_now() == 0 && receive)
    (void)advance_slot_epoch_attn(L.owner.peers[0], L.owner.moe_arena, cta);
  if (tid == 0) {
    // the use count of the call's B (its words depend on the shape)
    if (receive) {
      const int B = s_shape.n_requests;
      if (B >= kUseSpecB0 && B < kUseSpecB0 + kUseSpecB) {
        uint32_t u = 0u;
#pragma unroll
        for (int i = 0; i < kUseSpecB; ++i)
          u = kUseSpecB0 + i == B ? use_spec[i] : u;
        u += 1u;
        imb_st_relaxed(
            reinterpret_cast<uint32_t *>(L.owner.peers[0] + m3ia::arena::epoch_b_off(B)) + cta, u);
        imb_st_relaxed(
            reinterpret_cast<uint32_t *>(L.owner.moe_arena + m3moe::arena::epoch_b_off(B)) + cta,
            u);
      } else { // a request count beyond the segment's range (the host never sends one here)
        __trap();
      }
    }
  }
  if (warp == 5 && lane_now() == 0) {
    // the CTA's barriers and pipe words (none depends on the shape: every call of the segment runs
    // the compact PROJ engine, whose unit barriers are initialized for the segment's largest call),
    // on a lane idle at the entry, so they overlap warp 0's shape fill; all precede the entry
    // barrier below
    if (compute && (cta < proj_units(policy::kProjSplits) || dry_proj))
      proj::proj_init_barriers(&s_unit_bars, c.pbar_s, c.bstage_s,
                               kTokensPerRequest * m3batch::seg::ThisRange::kBMax);
    score::ScoreCta sc0{0u, 0u, m3idx::smem_u32(s_score_bars), 0u, 0u, -1, 0u, 0u, -1, 0u, 0u};
    score::score_init_barriers(sc0);
    topk::topk_cta_init(s_topk_bar);
    m3idx::mbar_init(m3idx::smem_u32(dyn + kScoreBar1Off), 1);
    m3idx::mbar_init(m3idx::smem_u32(dyn + score::kQBarOff), 1);  // the Q-image barrier
    m3idx::mbar_init(m3idx::smem_u32(dyn + score::kBtBarOff), 1); // the block-table rows'
    m3idxtc::mbar_fence_init();
    s_tmem = 0u;
    qkfin::s_qk_item = -1; // no split arrival (yet)
    s_prod_done = s_claims_done = s_exit_state = s_exit_old = 0u;
    {
      const TkRing r = tk_ring(dyn);
      *r.head = *r.tail = *r.end = 0u;
      uint32_t *aw = reinterpret_cast<uint32_t *>(dyn + kAheadOff);
      aw[0] = aw[1] = aw[2] = 0u;
      *reinterpret_cast<uint32_t *>(dyn + kEarlyOff) = 0u;
    }
  }
  if (warp == 5 && compute) {
    // the CTA's tensor memory (one allocation for PROJ and SCORE) by warp 5 before the entry
    // barrier, behind its lane 0's s_tmem = 0; the allocation's fence::before_thread_sync, the
    // entry barrier and the readers' fence::after_thread_sync order the address; warp 5 also
    // releases it at the exit
    __syncwarp();
    m3idxtc::attn::tc_tmem_alloc(m3idxtc::smem_u32(&s_tmem));
  }
  if (!early_now) // a PROJ CTA's ptid 0 initialized them before its early page copies (not
                  // on a CTA that issues them behind the barrier)
    m3idxtc::ring_init_barriers(s_ring_bars);
  __syncthreads();
  if (tid == 0)
    trace(L, cta, kTrEntry);
  if (early_late && tid == kConsumerThreads) { // the early copies behind the entry barrier
    const m3idxtc::Ring ring = m3idxtc::make_ring(dyn + m3ia::kOpScratchBytes, s_ring_bars);
    const ProjUnit pu = proj_unit_decode(cta, policy::kProjSplits);
    m3idxtc::produce_a_early(
        ring, L.proj_pages + (size_t(pu.tile) * kTcPagesK + pu.page0) * un::kPageBytes,
        proj::proj_ahead_pages(pu.npages), un::kPageBytes);
  }
  const BatchShape &s = s_shape;
  Phases p;
  phases_of(p, L, s);
  if (tid == 0) {
    pdl_launch_dependents(); // every entry store of the CTA precedes it (behind the barrier)
  }
  // lane 0 of producer warp 3 (before its arrival lane, in a call of several SCORE rounds): the
  // cold inputs of the call's QKFIN item i = cta (b, h) = (cta / 17, cta % 17) into L2 (layer
  // constants and ring rows of earlier calls, which no store of this call touches; no architectural
  // effect, no retention hint): the rope rows of its eight positions, the head's gamma and, for a K
  // item whose step completes a block, the block's sixteen ring rows (compress_block_ool reads its
  // earlier rows after the item's own stores), the compress query and the block-table entry. A
  // value-free hint for the item of the CTA's index; whichever CTA claims the item reads them
  // (qkfin_items: every item claimed)
  const int static_item = cta < kProjHeads * s.n_requests ? cta : -1; // a prefetch only
  if (compute && warp == kConsumerWarps + 3 && lane_now() == 0 && static_item >= 0) {
    const int b = static_item / kProjHeads, h = static_item % kProjHeads, past = s.past[b];
    const qkfin::QkfinArgs &qa = p.qa;
    m3idxtc::prefetch_l2_bulk(qa.rope + size_t(past) * qkfin::kRopeCols,
                              uint32_t(kTokensPerRequest * qkfin::kRopeCols * sizeof(float)));
    const __nv_bfloat16 *gamma = h == kIdxHeads ? qa.k_gamma : qa.q_gamma;
    asm volatile("prefetch.global.L2 [%0];" ::"l"(gamma));
    asm volatile("prefetch.global.L2 [%0];" ::"l"(gamma + 64));
    if (h == kIdxHeads && lnum_pool_completes_block(past, kTokensPerRequest)) {
      const int blk = lnum_pool_completed_block(past);
      m3idxtc::prefetch_l2_bulk(qa.idx_tail + (size_t(s.rid[b]) * LNUM_POOL_RING +
                                               size_t(lnum_pool_ring_slot(kBlockTokens * blk))) *
                                                  kIdxDim,
                                uint32_t(kBlockTokens * kIdxDim * sizeof(__nv_bfloat16)));
      asm volatile("prefetch.global.L2 [%0];" ::"l"(qa.compress_query));
      asm volatile("prefetch.global.L2 [%0];" ::"l"(qa.compress_query + 64));
      asm volatile("prefetch.global.L2 [%0];" ::"l"(
          qa.block_tables + int64_t(s.rid[b]) * qa.table_pitch + m3batch::page_entry(blk)));
    }
  }
  const int free0 = compute ? proj_units(policy::kProjSplits) : 0;
  const bool has_unit = cta < free0;
  // every call of the segment (B 5 .. 8: N <= 64 tokens) takes the compact PROJ engine, so it is
  // the only instantiation of the unit engine in the kernel (a call beyond the segment's range
  // traps, as the request-table check does for a table the plan cannot hold)
  static_assert(proj::proj_compact(kTokensPerRequest * m3batch::seg::ThisRange::kBMax) &&
                    proj::proj_compact(kTokensPerRequest * m3batch::seg::ThisRange::kBMin),
                "the compact PROJ engine serves every B of the segment");
  if (compute && !proj::proj_compact(s.n_tokens))
    __trap();
  c.bars = un::bar_addrs(&s_unit_bars);
  // the dry unit's parameters: one request's eight tokens, the weight pages as its token image rows
  // (plan constants, no gate), its FP32 partial rows (the plane's pitch kIdxRows, tile 0: 8 x 8,704
  // B) into its own op scratch, no split ticket
  proj::ProjParams pp = p.pp;
  if (dry_proj) {
    pp.img_codes = L.proj_pages;
    pp.img_scales = L.proj_pages;
    pp.part = reinterpret_cast<float *>(dyn);
    pp.n_tokens = kTokensPerRequest;
    pp.dry = true;
  }
  const int punit = dry_proj ? 0 : cta;
  // the consumer branch first: the consumers' NORM / PROJ / QKFIN / SCORE / TOPK code lies ahead of
  // the producers' code in the binary, so the instruction placement of the call's critical paths
  // does not follow the size of the producer code (the claim-ahead server, the owner tasks); both
  // branches are warp-uniform. The order in the binary is the CUDA 13.4 toolchain's layout of the
  // source order: a compiler change needs a performance re-check
  if (warp < kConsumerWarps) {
    m3idxtc::setmaxnreg_consumer();
    if (compute) {
      m3idxtc::attn::tc_fence_after(); // allocated by warp 5 before the entry barrier
      c.tmem = *reinterpret_cast<volatile uint32_t *>(&s_tmem);
      norm::norm_items(p.na, s, cta, tid, dyn); // the op scratch's first bytes (partials)
      if (tid == 0)
        trace(L, cta, kTrNorm);
      if (has_unit || dry_proj) {
        run_consumer_unit<true>(pp, c, dyn, punit, tid);
        // every consumer thread's generic shared-memory accesses of the unit (the scale feed's
        // loads of the B stages' scale bytes, op scratch from byte 0; the dry unit's image stores)
        // precede the async-proxy writes of the CTA's later bulk copies into the same op scratch
        // (SCORE's raw buffers and Q image, TOPK's staging; the first one follows the consumer
        // barrier below, or a claim-ahead request posted behind it): fence.proxy.async.shared::cta
        // by every reader / writer, then the barrier
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        // the unit's tensor-memory reads precede SCORE's writes to the same columns
        m3idxtc::attn::tc_fence_before();
        m3idx::consumer_sync();
        if (tid == 0)
          trace(L, cta, kTrProj);
        // the first claim-ahead request (sequence 1, buffer 1, bt_global when the server lane does
        // not copy the block-table rows: score_ahead_post's word) behind this barrier, before the
        // QKFIN items (index_tail takes its response)
        if (tid == 0 && score_early_post_call(s, has_unit))
          score::st_release_cta_s(m3idx::smem_u32(dyn + kAheadOff),
                                  (1u << 16) | (score::bt_copy_call(p.sa, s) ? 0u : 2u) | 1u);
        // the unit's split-ticket arrival, behind this barrier (every partial store precedes it),
        // on thread kProjArrivalTid: no consumer waits for it here. Its rank among the tile's
        // splits is the CTA's QKFIN item claim (s_qk_item, read by every consumer behind the
        // consumer barrier in qkfin_items)
        if (has_unit && tid == proj::kProjArrivalTid)
          proj::proj_ticket_arrive(pp, punit, &qkfin::s_qk_item);
      }
      qkfin::qkfin_items(p.qa, s, cta, free0, tid, dyn,
                         reinterpret_cast<const float *>(L.proj_pages));
      if (tid == 0)
        trace(L, cta, kTrQkfin);
      m3idxtc::attn::tc_fence_after();
      // bt_req 1 when the server lane copies the block-table rows at its start
      // (score::bt_copy_call), else -1 (every claim-ahead request carries bt_global)
      score::ScoreCta sc{c.tmem,
                         m3idx::smem_u32(dyn),
                         m3idx::smem_u32(s_score_bars),
                         0u,
                         0u,
                         -1,
                         m3idx::smem_u32(dyn + kScoreBar1Off),
                         0u,
                         score::bt_copy_call(p.sa, s) ? 1 : -1,
                         m3idx::smem_u32(dyn + kAheadOff),
                         0u};
      const bool late =
          index_tail(p, s, sc, dyn, cta, free0, compute && receive && L.index.idx_lookahead != 0,
                     receive, tid, tmem_freed);
      if (tid == 0) {
        trace(L, cta, kTrIndex);
        if (L.index.trace != nullptr)
          L.index.trace[size_t(cta) * m3ia::kTraceSlots + kTrLate] = late ? 1u : 0u;
      }
    }
  } else {
    m3idxtc::setmaxnreg_producer();
    if (has_unit || dry_proj)
      run_producer_unit<true>(p, pp, s, c, dyn, punit, dry_proj);
    const int pw = warp - kConsumerWarps;
    if (compute && pw == 0 && !has_unit && cta - free0 < s.n_requests) {
      // CTA free0 + b (no PROJ unit, its producer warp 0 idle): request b's block-table row into
      // L2 for SCORE (plan constants, never written by the kernel; a hint without architectural
      // effect, within the call), one prefetch per 128-B line of the row's scored pages
      const int b = cta - free0, past = s.past[b];
      const int bytes = request_scored(past) ? 4 * score::request_pages(past) : 0;
      const char *row = reinterpret_cast<const char *>(L.batch.block_tables +
                                                       size_t(s.rid[b]) * L.batch.table_pitch);
#pragma unroll 1
      for (int off = 128 * lane_now(); off < bytes; off += 128 * 32)
        asm volatile("prefetch.global.L2 [%0];" ::"l"(row + off) : "memory");
    }
    // in a call whose SCORE units fit one round its consumers post no claim-ahead request
    // (ScorePipe::no_ahead, score_pipe_init: thread 0 claims its units itself), so the server lane
    // has nothing to serve and skips its loop
    if (compute && pw == 0) {
      // the one-round test; a PROJ CTA of an early-post record call serves its one early request
      if (lane_now() == 0 && (s.score_units > kGrid || (has_unit && score_early_post_one_round(s))))
        score_ahead_server(tk_ring(dyn), p.sa, s,
                           score::ScoreCta{0u, m3idx::smem_u32(dyn), m3idx::smem_u32(s_score_bars),
                                           0u, 0u, -1, m3idx::smem_u32(dyn + kScoreBar1Off), 0u, 1,
                                           m3idx::smem_u32(dyn + kAheadOff), 0u},
                           cta);
      __syncwarp();
    }
    // the owner tasks run on producer warp 2 (owner::kResidWarp); in a call of several SCORE
    // rounds producer warp 3 is the arrival lane's warp (a one-round call posts no ring entry)
    const bool arrival_warp = compute && s.score_units > kGrid;
    if (receive && pw == owner::kResidWarp)
      owner::owner_tasks_run(p.oa, s, cta, lane_now());
    if (arrival_warp && pw == kArrivalWarp) {
      if (lane_now() == 0)
        score_arrival_lane(tk_ring(dyn), p.sa, s);
      __syncwarp();
    }
  }
  // producer warps 1..3 signal that their work of the call (owner tasks, the arrival lane's
  // counting) is done (every lane's accesses precede the warp barrier, then lane 0's
  // red.release.cta); the server lane (producer warp 0 lane 0, after its serving loop if any) then
  // counts the CTA's exit early (exit_count_early) once consumer thread 0 released s_claims_done,
  // while the consumers may still run their last TOPK unit (the count follows the CTA's last
  // claim-set access, whichever unit that was)
  if (warp >= kConsumerWarps && compute) {
    __syncwarp();
    if (lane_now() == 0) {
      if (warp > kConsumerWarps)
        asm volatile(
            "red.release.cta.shared::cta.add.u32 [%0], 1;" ::"r"(m3idx::smem_u32(&s_prod_done))
            : "memory");
      else
        exit_count_early(at<uint32_t>(L.priv, claim_off(s.n_requests, 0)));
    }
  }
  __syncthreads();
  // the allocating warp releases the tensor memory behind the CTA barrier (every consumer's last
  // tensor-memory access precedes it: tcgen05.fence::before_thread_sync after the last
  // tcgen05.ld / MMA wait of each unit, then this fence::after_thread_sync), so the release runs
  // while thread 0's exit atomic is in flight instead of ahead of the barrier
  if (compute && warp == 5 && !tmem_freed) { // unless index_tail released it
    m3idxtc::attn::tc_fence_after();
    m3idxtc::attn::tc_tmem_dealloc(c.tmem);
  }
  // the CTA's exit count and the claim-set reset are made by producer warp 0 lane 0 (the server
  // lane): its warp has no global store outstanding here, so the count's release
  // (atom.add.acq_rel.gpu: MEMBAR, then the atomic) does not wait for the drain of consumer warp
  // 0's last TOPK unit's id, record and clear stores, which overlaps the count's round trip. Order:
  // every claim-set access of the CTA (consumer thread 0's SCORE / TOPK claims and head reads)
  // precedes the CTA barrier above, which precedes this lane's acq_rel count (the barrier orders
  // the participating threads' earlier accesses at CTA scope, the release is cumulative); the
  // kGrid-th count's CTA resets the claim set. In a compute call this lane counted the exit early
  // (s_exit_state 1, its value in s_exit_old; both written by this lane before the CTA barrier
  // above): the kGrid-th count's CTA resets the claim set (cta_exit's work); else (an owner-only
  // call) cta_exit counts it now
  if (tid == kConsumerThreads) {
    if (s_exit_state == 0u) {
      cta_exit(at<uint32_t>(L.priv, claim_off(s.n_requests, 0)), priv::kLine / 4);
    } else if (s_exit_old + 1u == uint32_t(kGrid)) {
      uint32_t *const set = at<uint32_t>(L.priv, claim_off(s.n_requests, 0));
      for (int w = 0; w < priv::kClaimWords; ++w)
        imb_st_relaxed(set + size_t(w) * (priv::kLine / 4), 0u);
    }
  }
  if (tid == 0) {
    if (receive)
      atomicAdd(L.owner.panel_barrier, 1u);
    trace(L, cta, kTrExit);
  }
  if ((L.work & kIndexChainIn) != 0)
    pdl_wait();
}

} // namespace body
} // namespace m3idxb
