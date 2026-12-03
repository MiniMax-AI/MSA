#pragma once
// Device-side policy of the rank-0 multi-request indexer for B = 17 .. 32 (segment 3 of
// segments.h); the tables are indexed at run time by the request table's N, B and context sum. The
// PROJ split counts (kProjSplits, kProjSplitsK, kProjSplitsShort) and the accumulation form fix the
// PROJ accumulation and so belong to the index arithmetic: every call of this segment (N = 136 ..
// 256, two 128-token passes) sums S = 4 FP32 split partials for the 16 Q tiles and S = 7 for the K
// tile, each split the promoted accumulation of the whole-range root (one truncated tensor-memory
// chain per page of 8 K32 steps, added with round-to-nearest into the split's FP32 running sum in
// page order), where the root sums S = 4 such partials for every tile. The index outputs therefore
// agree with the root, the tolerance reference, within the index contract (the selected blocks
// equal the exact top-k up to ties within one FP16 rounding of the score), not bitwise (the K
// tile's split count). Every other entry is a scheduling choice (which CTA does which unit and
// when) that leaves the results unchanged.
#include "indexer_batch_abi.h"
#include "segment.h"

namespace m3idxb {
namespace policy {

// PROJ workers: every CTA (the owner tasks -- residual half rows and owner pairs
// -- are run by the producer warps 1..3 of every CTA, indexer_batch_owner.cuh owner_tasks_run; the
// consumer warps run no owner task).
constexpr int kProjWorkers = kGrid;

// NORM slices per token: an item is (request, half, slice): the four tokens of a request half,
// two warps per token, each warp quantizes half of the slice (kG / s_n / 2 K32 groups, whole
// four-group warp passes) and the two reduce the token's whole row together
// (indexer_batch_norm.cuh; so the result does not depend on s_n). The 2 B s_n items of a call are
// one round of the grid: the largest s_n of 7, 4, 2, 1 with 2 B s_n <= kGrid.
constexpr int kNormHalves = 2; // items per request and slice (four tokens each)
__host__ __device__ constexpr int norm_slices(int n_tokens) {
  const int B = n_tokens / kTokensPerRequest;
  return 2 * 7 * B <= kGrid ? 7 : 2 * 4 * B <= kGrid ? 4 : 2 * 2 * B <= kGrid ? 2 : 1;
}
__host__ __device__ constexpr bool norm_slices_valid() {
  for (int B = 1; B <= kMaxB; ++B) {
    const int sn = norm_slices(kTokensPerRequest * B);
    if (sn < 1 || sn > 8 || (kH / 32) % sn != 0 || (kH / 32 / sn) % (4 * kNormHalves) != 0 ||
        (kNormHalves * B * sn > kGrid && sn != 1))
      return false;
  }
  return norm_slices(8) == 7;
}
static_assert(norm_slices_valid(), "NORM slices: whole four-group passes, one round of the grid");
// x / s_n for x >= 0 and s_n = norm_slices(...) in {7, 4, 2, 1}: shifts and a division by the
// constant 7 (no call of the runtime 16-bit division routine on the NORM item's issue path)
__host__ __device__ constexpr int norm_div_slices(int x, int sn) {
  return sn == 4 ? (x >> 2) : sn == 2 ? (x >> 1) : sn == 7 ? (x / 7) : x;
}
__host__ __device__ constexpr bool norm_div_slices_valid() {
  for (int B = 1; B <= kMaxB; ++B) {
    const int sn = norm_slices(kTokensPerRequest * B);
    if (sn != 7 && sn != 4 && sn != 2 && sn != 1)
      return false;
    for (int x = 0; x < kGrid; ++x)
      if (norm_div_slices(x, sn) != x / sn)
        return false;
  }
  return kNormHalves == 2;
}
static_assert(norm_div_slices_valid(), "norm_div_slices is x / s_n for every s_n; two halves");

// PROJ on tcgen05: unit = (128-row weight tile, K split[, pass]); S K splits of the 28 pages.
// kProjPerPass: a call of several 128-token passes runs units of one pass each, (tile, split,
// pass), one per CTA (indexer_batch_shape.cuh proj_per_pass), so the passes do not follow one
// another on a CTA; such calls (every call of this segment: N = 136..256, two passes) use S =
// kProjSplits = 4 for the 16 Q tiles (units of 7 pages) and kProjSplitsK = 7 for the K tile (units
// of 4 pages): (16 x 4 + 7) x 2 = 142 units. A call of one pass (N <= 128, below this segment) uses
// S = kProjSplitsShort = 7: 119 units of 4 pages. Every pass runs the promoted accumulation (a
// truncated chain per page, round-to-nearest into the pass's FP32 running sum).
constexpr int kProjSplits = 4; // calls of two passes (per-pass units)
// The K head's tile (tile 16) of a per-pass call runs in kProjSplitsK splits of 4 pages: its
// QKFIN items (the K row ring and the completed block's compression, the longest items, which
// gate the request's SCORE unit of that block) start once its shorter units end.
constexpr int kProjSplitsK = 7;
constexpr int kProjSplitsShort = 7; // calls of one pass: shorter units shorten the PROJ span
constexpr int kProjSplitsUsedMax = kProjSplitsShort;
constexpr bool kProjPerPass = true;
__host__ __device__ constexpr int proj_splits(int n_tokens) {
  return n_tokens > kTcPassTokens ? kProjSplits : kProjSplitsShort;
}
// (QKFIN's split sum has compile-time paths for exactly these two counts.)
static_assert(kProjSplits >= 1 && kProjSplitsShort >= kProjSplits &&
                  kProjSplitsUsedMax <= kProjSplitsMax &&
                  kTcTiles * kProjSplitsUsedMax <= kProjWorkers,
              "one PROJ unit per worker; the shared partial scratch holds kProjSplitsMax planes");

// SCORE unit width: the widest of 128 / 64 / 32 keys that still gives the workers at least half a
// unit each (units >= workers / 2: a unit's fixed costs -- loads, staging, MMA round trip, ticket
// -- outweigh the finer balance of narrower units).
constexpr int kScoreMinHalfUnitsPerWorker = 1; // units x 2 >= this x workers
// Two-page units (256 keys, two N = 128 key-major MMAs) while the workers still get at least
// kScoreWideNum / kScoreWideDen of a unit each (a two-page unit costs well under two one-page
// units), also in a call with a streaming request (its group maxima come from either width).
constexpr int kScoreMaxWidth = 256;
constexpr int kScoreWideNum = 4, kScoreWideDen = 5;
__host__ __device__ constexpr bool score_width_ok(int w, int units, int workers,
                                                  bool /*any_long*/) {
  return w > 128 ? kScoreWideDen * units >= kScoreWideNum * workers
                 : 2 * units >= kScoreMinHalfUnitsPerWorker * workers;
}
// Deep calls of at least kScoreRangedMinB requests and kScoreRangedMinUnitsPerWorker units per
// worker: the first kScoreRangedNum / kScoreRangedDen of the table in `workers` contiguous LPT
// ranges (consecutive units of one request keep its Q image), the rest in claimed chunks (the share
// is not extended over the leading requests with a streaming token; a call with a streaming request
// hands out kScoreRangedNumStream / kScoreRangedDenStream). The ranges are claimed, not assigned: a
// CTA's first claim takes the next range slot (indexer_batch_score.cuh score_produce), and a CTA
// that finds the chunks claimed out claims every slot no CTA has claimed yet, so resident CTAs
// absorb the ranges of CTAs that have not arrived.
constexpr int kScoreRangedMinB = 25;
constexpr int kScoreRangedMinUnitsPerWorker = 4;
constexpr int kScoreRangedNum = 3, kScoreRangedDen = 4; // the ranged share of a deep table
static_assert(kScoreRangedNum < kScoreRangedDen, "a deep table keeps a claimed remainder");
// a ranged call with a streaming request (two-page units: the three-page test excludes it) hands
// out 7/8 of its table as range slots, so the streaming request's units sit in the ranges and its
// SCORE completes with them
constexpr int kScoreRangedNumStream = 7, kScoreRangedDenStream = 8;
static_assert(kScoreRangedNumStream < kScoreRangedDenStream,
              "a deep table keeps a claimed remainder");
// Three-page units (384 keys: three N = 128 key-major MMAs per K step) in the calls that are deep
// at that width -- the ranged calls' test (kScoreRangedMinB requests, kScoreRangedMinUnitsPerWorker
// three-page units per worker): a unit's latency chain (stage wait, staging barrier, MMA round
// trip, readout loads and waits) is paid once per 384 keys instead of once per 256 (the chain, not
// the keys, bounds a unit: 128-key units of long contexts cost about as much per unit as 256-key
// ones), and in such calls 3/4 of the table goes out as contiguous claimed ranges, so the coarser
// units do not lengthen a claimed tail; a call of fewer requests (every unit claimed in chunks)
// keeps two-page units, whose finer claims keep its claimed tail short.
constexpr int kScore3Width = 384;
__host__ __device__ constexpr bool score_width3_ok(int B, int units3, int workers, bool any_long) {
  // not in a call with a streaming request: its two-page table's plain ranged share balances the
  // streaming request's units (indexer_batch_score.cuh score_produce)
  return B >= kScoreRangedMinB && units3 >= kScoreRangedMinUnitsPerWorker * workers && !any_long;
}
// Units per claim while at least chunk x workers remain (and per batch of a claimed range's units,
// whose block-table words are read together): 2 for one-page units, 4 for two-page units in a call
// with a ranged share, 5 (the SCORE stages less one: one claim nearly refills the CTA's ring) for
// two-page units in a call without one, 4 for two-page units in a call with a streaming request
// (its range batches, led by the streaming requests' units, read four block-table words per round
// trip).
constexpr int kScoreChunk = 2;
constexpr int kScoreChunkWide = 4;
constexpr int kScoreChunkWideClaimed = 5; // two-page units of a call without a ranged share
constexpr int kScoreChunkStream = 4;
constexpr int kScoreChunkMax = kScoreChunkWideClaimed;
static_assert(kScoreChunk <= kScoreChunkMax && kScoreChunkStream <= kScoreChunkMax &&
                  kScoreChunkWide <= kScoreChunkMax,
              "the producer's chunk arrays hold every chunk");
// three-page units: 3 per claim / range batch (one claim refills three of the four
// stages of such a call)
constexpr int kScoreChunk3 = 3;
__host__ __device__ constexpr int score_chunk(int call_width, bool any_streaming, bool ranged) {
  return call_width > 256   ? kScoreChunk3
         : call_width > 128 ? (any_streaming ? kScoreChunkStream
                               : ranged      ? kScoreChunkWide
                                             : kScoreChunkWideClaimed)
                            : kScoreChunk;
}
// Claim-ahead limit of the SCORE producer: a claim is taken only while fewer than this many issued
// units lack a done count (deeper claims lengthen the table's tail; the graduated chunks of
// indexer_batch_score.cuh score_produce shorten it again); the chunk claims of a ranged call are
// bounded by the stages alone (indexer_batch_score.cuh kStages = 6). 12 overlaps the next claim's
// round trip (and its block-table words) with the units in flight; a much smaller limit holds the
// claim until the stages have nearly drained. Units are still issued only into free stages, so the
// request bytes of the issued, unaccounted units stay far below kAcctRing.
constexpr int kScoreClaimDepth = 12;

// SCORE ticket accounting: producer warp 3 takes no owner task (owner_tasks_run static_only) and
// accounts the SCORE ticket arrivals (indexer_batch_score.cuh score_account), so the SCORE loader
// never waits on a ticket release, in calls whose SCORE phase is long enough that producer warps 1
// and 2 alone still finish the owner role (2 N residual half rows and the owner pairs) before it
// ends. The owner role's work per CTA grows with N = 8 B while the SCORE phase grows with the SCORE
// units per worker, so the threshold on the units per worker scales with B: delegated when
// units / workers >= kScoreAcctMinUnits x B / kScoreAcctRefB, i.e. 10 at B = 17 rising to 18.8 at
// B = 32. Every B keeps the B = 17 ratio of owner work per owner warp to SCORE time at the
// threshold, so no B of the segment delegates a call whose two owner warps would carry more owner
// work per unit of SCORE time than the delegated B = 17 calls do; a call below the threshold (a
// mixed call whose long request streams, a B = 32 call of medium pasts) keeps three owner warps,
// since a later owner start would lengthen it. The 4K calls (fewer than two units per worker) never
// delegate.
constexpr int kScoreAcctMinUnits = 10;
constexpr int kScoreAcctRefB = 17;
// The delegation test counts a three-page unit (kScore3Width) as 1.5 two-page units
// (score_units_eq), so a call's accounting role does not change with its unit width.
__host__ __device__ constexpr int score_units_eq(int score_units, int width) {
  return width > 256 ? score_units + score_units / 2 : score_units;
}
__host__ __device__ constexpr bool score_delegated(int B, int score_units, int workers) {
  return int64_t(score_units) * kScoreAcctRefB >=
         int64_t(kScoreAcctMinUnits) * int64_t(B) * int64_t(workers);
}
static_assert(score_delegated(17, 10 * 148, 148) && !score_delegated(17, 10 * 148 - 1, 148) &&
                  !score_delegated(32, 18 * 148, 148) && score_delegated(32, 19 * 148, 148),
              "the delegation threshold: 10 units per worker at B = 17, 18.8 at B = 32");

// Owner residual half rows: pages of `batch` steps per round trip of the packet reads in calls of
// at least kOwnerBatchMinB requests (9 N owner tasks, more than two rounds of the 3 x kGrid owner
// warps) and at most one SCORE unit per worker (short index work: the owner role then bounds the
// span); one step otherwise (a long SCORE phase runs beside the owner role, or the owner role ends
// before the index work). Every B of the segment: the short calls of B 17..24 batch their half rows
// too.
constexpr int kOwnerBatchMinB = 17;
__host__ __device__ constexpr int owner_resid_steps(int n_requests, int score_units, int workers,
                                                    int batch) {
  return n_requests >= kOwnerBatchMinB && score_units <= workers ? batch : 1;
}

// Owner role of a deep call of short contexts (at least kOwnerEarlyMinB requests, context sum below
// kOwnerEarlyMaxContextSum, the late_ctas table's first row): its 2 N residual half rows and 7 N
// owner pairs, serial chains of packet and record reads, bound the span of such calls once their
// TOPK takes one round (paired small units), so (indexer_batch_body.cuh one_feeder_call, fused
// calls included) producer warps 1..3 skip the PROJ page feed -- ptid 0 alone issues the unit's
// weight pages and B stages, the weight ring's full count 1 -- and start the owner tasks at once. A
// fused call outside owner_early also starts its owner role at once (indexer_batch_body.cuh
// owner_early_call) with a two-warp feed (ptid 0 the pages, ptid 32 the B stages, full count 2;
// warps 2..3 to the owner tasks); every other call keeps the four-warp page feed. No call holds
// its phase arguments behind its NORM item's rows.
constexpr int kOwnerEarlyMinB = 25;
constexpr int64_t kOwnerEarlyMaxContextSum = int64_t(1) << 19;
// ptid 0 L2-prefetches a PROJ unit's later pages at its start in an owner-early call and
// a call of context sum >= kProjPrefetchMinContextSum (indexer_batch_proj.cuh proj_produce_unit).
constexpr int64_t kProjPrefetchMinContextSum = int64_t(1) << 19;
// the later-page prefetch only in calls whose second 128-token pass holds at least
// kProjPrefetchPass2MinTokens tokens (B >= 24): in a call with a short second pass (B 17..23) the
// prefetches of every unit sit in the bulk-copy queue and HBM beside the copies the pass-0 MMAs
// wait for, and the short pass-1 units barely wait for their refills (a work-based rule: the second
// pass's token count, any B)
constexpr int kProjPrefetchPass2MinTokens = 64;
__host__ __device__ constexpr bool proj_prefetch_pass2(int n_tokens) {
  return n_tokens - kTcPassTokens >= kProjPrefetchPass2MinTokens;
}
static_assert(!proj_prefetch_pass2(8 * 23) && proj_prefetch_pass2(8 * 24),
              "the later-page prefetch from B 24 on in this segment");
__host__ __device__ constexpr bool owner_early(int B, int64_t context_sum) {
  return B >= kOwnerEarlyMinB && context_sum < kOwnerEarlyMaxContextSum;
}
// QKFIN: two groups of four consumer warps run items side by side from this request count on.
constexpr int kQkfinGroupsMinB = 17;
// QKFIN pair items: per request the K head and eight items of two Q heads (9 items instead of 17)
// when the single items would not fit one round of the CTAs' item groups (17 B > kG kGrid: B >= 18
// with two groups), so the call's QKFIN is one round of (longer) items.
static_assert(kIdxHeads % 2 == 0, "Q heads in pairs");
__host__ __device__ constexpr bool qkfin_pairs(int B, int groups) {
  return int64_t(kProjHeads) * B > int64_t(groups) * kGrid;
}

// TOPK: one unit per token. The quarter split of the single-request stack and of the whole-range
// root applies only to calls of at most 16 tokens; this segment's calls have N = 8 B >= 136 (the
// range the entry checks), so those rows take the compact select.
static_assert(m3batch::seg::ThisRange::kNMin > 16, "no quarter TOPK split in this segment");

// Late-phase CTAs k(B, context sum): CTAs kGrid - k .. kGrid - 1 stay until every TOPK unit of the
// call is claimed; in a split call the others may leave (indexer_batch_body.cuh may_leave) once
// they hold no pending ready-queue ticket, the owner work of the call is done (stamp_owner) and the
// call's unclaimed TOPK units, at kTopkFixedNs each, fit k x T_W(B) (a CTA asks only after its own
// SCORE loop, whose loader has claimed the SCORE table out; every PROJ unit is static and done by
// then). k >= 1 keeps the exit rule live; k <= 20 keeps >= 128 SMs free for the MoE kernel.
constexpr int kLateMax = 20;
__host__ __device__ constexpr int late_ctas(int B, int64_t context_sum) {
  const int col = B <= 8 ? 0 : B <= 16 ? 1 : B <= 32 ? 2 : 3;
  const int row = context_sum < (int64_t(1) << 19) ? 0 : context_sum < (int64_t(1) << 21) ? 1 : 2;
  // the table {{8, 8, 20, 20}, {16, 16, 20, 20}, {20, 20, 20, 20}} (rows: context sum, columns: B)
  // by selects: an indexed constant array would be placed in local memory; the column of B 17..32
  // (this segment) is kLateMax = 20 for every context row, about the share of the grid that starts
  // behind the preceding kernel
  return col >= 2 ? 20 : row == 0 ? 8 : row == 1 ? 16 : 20;
}
// Every entry of the table (each B column, each context row) lies in [1, kLateMax].
__host__ __device__ constexpr bool late_table_valid() {
  for (int B = 1; B <= kMaxB; ++B)
    for (int r = 0; r < 3; ++r) {
      const int k = late_ctas(B, r == 0   ? int64_t(0)
                                 : r == 1 ? int64_t(1) << 19
                                          : int64_t(1) << 21);
      if (k < 1 || k > kLateMax)
        return false;
    }
  return true;
}
static_assert(late_table_valid(),
              "every late_ctas entry in [1, kLateMax]: the exit rule stays live "
              "and >= 128 SMs stay free for the MoE kernel");

// Designated streaming CTAs: in a call whose only request with a streaming token streams every
// token, whose TOPK units are claimed from the ready queue and whose SCORE accounting
// (score_delegated) is the same for kGrid and kGrid - kStreamDesignatedCtas workers (BatchShape::
// stream_req), the last kStreamDesignatedCtas CTAs take no SCORE unit; after their QKFIN items each
// runs the streaming select's code once dry (indexer_batch_topk.cuh topk_stream_dry) while the
// other CTAs run SCORE, then claims queued TOPK units like every CTA (no unit is assigned to a
// designated CTA; the request's units are queued when its SCORE completes, and the idle, warm
// designated CTAs usually take them first, but any CTA that finds them queued claims them, so no
// unit waits for a CTA that has not arrived). The designated CTAs lie inside the late CTAs of every
// call (they stay until every queued unit is claimed).
constexpr int kStreamDesignatedCtas = kTokensPerRequest / 2; // half the request's tokens
__host__ __device__ constexpr bool designated_within_late() {
  for (int B = 1; B <= kMaxB; ++B)
    for (int r = 0; r < 3; ++r)
      if (late_ctas(B, r == 0   ? int64_t(0)
                       : r == 1 ? int64_t(1) << 19
                                : int64_t(1) << 21) < kStreamDesignatedCtas)
        return false;
  return true;
}
static_assert(designated_within_late() && kStreamDesignatedCtas < kGrid,
              "the designated streaming CTAs are late CTAs of every call: they stay until every "
              "queued TOPK unit is claimed, and the other CTAs run every SCORE unit");

// Exit rule (indexer_batch_body.cuh may_leave): the estimated cost of one unclaimed TOPK unit, in
// ns.
constexpr int kTopkFixedNs = 3000;

// Fused token units (indexer_batch_shape.cuh call_fused, indexer_batch_fused.cuh): a call whose
// every request has all eight tokens on the small select path scores and selects each token in one
// fused unit, with no SCORE unit, SCORE ticket or TOPK claim. The units are claimed, never
// assigned: every CTA's loader takes units with atomicAdd on the call's SCORE claim word until the
// claims pass the call's fused_units(N) units (indexer_batch_fused.cuh fused_loader), and the CTA
// runs every unit it claimed (indexer_batch_body.cuh fused_tail), so idle resident CTAs absorb the
// units of CTAs that have not arrived.
constexpr bool kFusedUnits = true;
// Fused calls run the head-major QKFIN items and the fused loader copies the Q image behind the
// request's Q ticket. Fused units of two tokens in a call of N > kGrid (B >= 19 whose every token
// takes the small select, e.g. B32 x 4K): unit f is the token pair (2 f mod 8, + 1) of request
// f / 4, N / 2 <= kGrid units (indexer_batch_fused.cuh fused_unit_run_pair); a work-based rule (the
// token count), any B.
constexpr bool kFusedPairs = true;
// T_W(B): the window of the MoE kernel in which the late CTAs may still run, in ns.
__host__ __device__ constexpr int moe_window_ns(int B) {
  return B <= 8 ? 60000 : B <= 16 ? 90000 : B <= 32 ? 140000 : 220000;
}

} // namespace policy
} // namespace m3idxb
