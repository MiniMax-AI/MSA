#pragma once
// Device-side policy of the rank-0 multi-request indexer, instance B = 33 .. 64 (segment.h). The
// tables are indexed at run time by the request table's N, B and context sum. proj_splits and the
// PROJ accumulation form fix the arithmetic: every call of this instance sums S = 2 FP32 split
// partials, each split's 14 pages promoted every 8 K32 steps (one truncated tensor-memory chain per
// page, the pages' chains added with round-to-nearest in page order), where the whole-range root
// (csrc/idx) sums S = 4 partials of 7 pages with the same promotion. The selected blocks therefore
// agree with the root, the tolerance reference, within the index contract (the exact top-k up to
// ties within one FP16 rounding of the score), not bitwise; the segmented precision check covers
// B = 33 .. 64. Every other entry is a
// scheduling choice (which CTA does which unit and when) that leaves the results unchanged.
#include "indexer_batch_abi.h"
#include "segment.h"

namespace m3idxb {
namespace policy {

// PROJ workers: every CTA (the owner / residual tasks run on the producer warps
// 1..3 of every CTA; the consumer warps and the ring warp join the owner table once their index
// work is over, unless it is claimed out).
constexpr int kProjWorkers = kGrid;

// NORM items: the lookahead forms' two- or four-warp items and the non-lookahead forms' two-warp
// items (indexer_batch_norm.cuh norm_items_per_request); no policy entry.

// PROJ on tcgen05: unit = (128-row weight tile, K split, 128-token pass); every unit of a call has
// its own worker, so the passes run side by side (a unit streams its pages for its one pass and
// stores the pass's FP32 partial). The split count S(N) is the largest of 8, 4, 2, 1 with 17 S
// passes(N) units <= the workers (N 264..512: S = 2, 102 or 136 units). Promoted: every page of a
// unit one tensor-memory chain of eight K32 steps, added into the unit's FP32 running sum, one
// epilogue per unit.
__host__ __device__ constexpr int proj_splits(int n_tokens) {
  const int passes = (n_tokens + kTcPassTokens - 1) / kTcPassTokens;
  return kTcTiles * 8 * passes <= kProjWorkers   ? 8
         : kTcTiles * 4 * passes <= kProjWorkers ? 4
         : kTcTiles * 2 * passes <= kProjWorkers ? 2
                                                 : 1;
}
__host__ __device__ constexpr bool proj_splits_valid() {
  for (int n = 0; n <= kNCap; ++n) {
    const int sp = proj_splits(n), passes = (n + kTcPassTokens - 1) / kTcPassTokens;
    if (sp < 1 || sp > kProjSplitsMax || kTcTiles * sp * passes > kProjWorkers)
      return false;
  }
  return true;
}
static_assert(proj_splits_valid(),
              "one PROJ unit per worker; the shared partial scratch holds kProjSplitsMax planes");

// SCORE unit width: the widest of 128 / 64 / 32 keys that still gives every worker one unit (each
// CTA runs two consumer groups); requests with a streaming token keep 128-key units.
constexpr int kScoreMinUnitsPerWorker = 1;
// SCORE run tickets: in a call with at least kTicketHelperMinUnitsPerWorker SCORE units per worker
// (a long SCORE phase, which outlasts the owner role) the consumer groups post their runs to a
// shared-memory mailbox and producer warp 1 adds them to the requests' tickets (the release's wait
// stalls the helper instead of a group's unit chain; the warp joins the owner table after SCORE);
// otherwise the group's lead thread adds its runs itself (producer warp 1 stays on the owner table,
// whose end the short calls wait for).
constexpr int kTicketHelperMinUnitsPerWorker = 48;
__host__ __device__ constexpr bool score_ticket_helper(int score_units, int workers) {
  return score_units >= kTicketHelperMinUnitsPerWorker * workers;
}
// The TOPK groups of a worker at group width: the two consumer groups and the producer warps'
// group (body::producer_topk_group), so one wave of the grid's groups is kTopkGroupsPerWorker
// workers units (444 for the grid of 148).
// In a call with the ticket helper whose TOPK units fit one wave of the TOPK groups of every worker
// (at most kTopkGroupsPerWorker workers units), a group's lead thread adds the group's last run to
// its request's ticket itself at the group's sentinel (no unit of the group is left for the
// release's wait to stall) instead of posting it to the helper: the requests whose SCORE ends last
// reach the TOPK queue sooner, and that one wave ends the call; the reserve groups
// (body::index_tail) take the units of those requests. With more TOPK units the second wave
// decides the call's end and the lead's add (its release and returned count, evaluated before the
// CTA's TOPK starts) would delay every CTA's first wave: those calls post the last run as every
// other run.
// (A call at CTA width has at most kGrid TOPK units, so the rule holds for it at any group count.)
constexpr int kTopkGroupsPerWorker = 3;
__host__ __device__ constexpr bool score_lead_last_add(int topk_units, int workers) {
  return topk_units <= kTopkGroupsPerWorker * workers;
}
// (the SCORE loader's claim chunks and lookahead are indexer_batch_score.cuh's start_claim)

// TOPK split: quarters only where TOPK sits on the latency path of small calls.
constexpr int kTopkSplitMaxTokens = 16;
__host__ __device__ constexpr int topk_split(int n_tokens, int blocks) {
  return (n_tokens <= kTopkSplitMaxTokens && blocks >= kTopkSplitMinBlocks &&
          blocks <= kIdxLongMinBlocks)
             ? kTopkSplit
             : 1;
}

// The call shapes of this instance: segment.h's range (B = 33 .. 64, N = 8 B; check_call traps
// any other call at the entry, before its work). Facts of every call the code may rely on: the
// split count is constant over the range (S = 2), no call is compact (N <= 64) or splits its
// TOPK rows into quarters (N <= 16).
using SegRange = m3batch::seg::ThisRange;
__host__ __device__ constexpr int seg_splits() {
  const int s0 = proj_splits(SegRange::kNMin);
  for (int n = SegRange::kNMin; n <= SegRange::kNMax; n += kTokensPerRequest)
    if (proj_splits(n) != s0)
      return 0;
  return s0;
}
constexpr int kSegSplits = seg_splits(); // 0: not constant over the range
constexpr bool kSegQuarter = SegRange::kNMin <= kTopkSplitMaxTokens;
static_assert(kSegSplits == 2 && !kSegQuarter && SegRange::kBounded,
              "segment b33_64: S = 2 for every call, no quarter TOPK rows");
// TOPK width: the two consumer groups of a CTA run TOPK units on their own (two units in flight,
// each on four warps) when the call has more than one CTA-width unit per worker (more than one
// wave: most of a long-history call's units are still queued when SCORE ends, and twice the workers
// drain the queue sooner although a four-warp unit takes longer than a CTA-width one); otherwise
// all eight consumer warps run one unit (the tail of a call with at most one unit per worker, or
// one long streaming row, is one unit's time).
constexpr int kTopkGroupMinUnitsPerWorker = 1;
__host__ __device__ constexpr bool topk_group_mode(int cta_units, int workers) {
  return cta_units > kTopkGroupMinUnitsPerWorker * workers;
}

// Late-phase CTAs k(B, context sum): in split calls CTAs kGrid - k .. kGrid - 1 stay until every
// TOPK unit is claimed; another CTA (behind its SCORE sentinel, holding no ticket, nothing
// claimable) leaves once the owner work is done and the unclaimed TOPK units x kTopkFixedNs fit
// k x T_W (body::may_leave). k >= 1 keeps the exit rule live; k <= 20 keeps >= 128 SMs for the
// MoE kernel.
constexpr int kLateMax = 20;
// The table {{8, 8, 20, 20}, {16, 16, 20, 20}, {20, 20, 20, 20}} (rows: context sum < 2^19, < 2^21,
// above; columns: B <= 8, <= 16, <= 32, above) as selects: no run-time-indexed array, which the
// kernel would keep in local memory (its stack frame) and load at index_tail's entry.
__host__ __device__ constexpr int late_ctas(int B, int64_t context_sum) {
  return B > 16                             ? 20
         : context_sum < (int64_t(1) << 19) ? 8
         : context_sum < (int64_t(1) << 21) ? 16
                                            : 20;
}
// Every entry of the table (every B of the plan, every context-sum row) lies in [1, kLateMax]:
// k >= 1 keeps the exit rule live, k <= 20 keeps >= 128 streaming SMs for the MoE kernel.
__host__ __device__ constexpr bool late_ctas_valid() {
  for (int B = 1; B <= kMaxB; ++B)
    for (int r = 0; r < 3; ++r) {
      const int64_t cs = r == 0 ? int64_t(0) : r == 1 ? (int64_t(1) << 19) : (int64_t(1) << 21);
      const int k = late_ctas(B, cs);
      if (k < 1 || k > kLateMax)
        return false;
    }
  return true;
}
static_assert(late_ctas_valid(), "late_ctas: every entry in [1, kLateMax = 20]");

// Start of the owner table on producer warps 1 .. 3 (warps 9 .. 11) of a call with index work:
// behind the CTA's PROJ unit (the SCORE pipe-ready barrier), so that the owner rows' loads do not
// compete with the PROJ operand streams of the chain, except in a short call with a large table --
// context sum below 2^19 (the late-CTA table's first row: the TOPK end follows the chain closely)
// and at least kOwnerEarlyTasksPerWarp tasks per owner warp of the grid (three per CTA) -- whose
// span the table's end decides: there they start behind the NORM-done barrier and, on a CTA with a
// PROJ unit, behind its PROJ gate (the pass's xq tickets acquired by the unit's B-stage filler: the
// owner rows' loads do not compete with the NORM items still running on other CTAs). In every call
// with the owner role warp 11 first prefetches the residual-half tasks' rows into L2 at its owner
// start (value-free; owner_prefetch_rows_l2; in an owner_early call only the first two tokens of
// the CTA: owner::kEarlyPrefetchRounds). Warp 9 runs the SCORE ticket helper first in a call that
// has one (its owner tasks follow it).
constexpr int kOwnerEarlyTasksPerWarp = 8;
__host__ __device__ constexpr bool owner_early(int owner_tasks, int64_t context_sum) {
  return context_sum < (int64_t(1) << 19) && owner_tasks >= kOwnerEarlyTasksPerWarp * 3 * kGrid;
}

// QKFIN claims ahead (qkfin_items: the CTA's next item claimed when its current item starts, the
// claim's round trip overlapping the item): during a Q item in every call (the item's coding work
// hides the round trip); during a K-head item only in a long call (context sum of at least 2^21: a
// long SCORE phase follows, so the table's end matters less than the claims' round trips; in
// shorter calls the K-head items are too short to hide a claim taken during them).

__host__ __device__ constexpr bool qkfin_claim_ahead(int64_t context_sum) {
  return context_sum >= (int64_t(1) << 21);
}

// Exit-rule cost of one unclaimed TOPK unit in ns (an approximate B300 unit time; it decides only
// when a CTA leaves, never a result).
constexpr int kTopkFixedNs = 3000;
// T_W(B): the window of the MoE kernel in which the late CTAs may still run, in ns.
__host__ __device__ constexpr int moe_window_ns(int B) {
  return B <= 8 ? 60000 : B <= 16 ? 90000 : B <= 32 ? 140000 : 220000;
}

} // namespace policy
} // namespace m3idxb
