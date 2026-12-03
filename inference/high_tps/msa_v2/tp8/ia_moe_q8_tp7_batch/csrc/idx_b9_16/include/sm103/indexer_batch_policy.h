#pragma once
// Device-side policy of the rank-0 multi-request indexer for B = 9 .. 16 (segment 2 of segments.h).
// The tables are indexed at run time by the request table's N, B and context sum. kProjSplits and
// the PROJ accumulation form fix the arithmetic: this copy sums S = 7 FP32 split partials (4 pages
// each), each the promoted accumulation of the whole-range root (per page one truncated chain of 8
// K32 steps, added with round-to-nearest into the running sum), where the root (csrc/idx) sums
// S = 4 such partials (7 pages each). The index outputs therefore agree with the root, the
// tolerance reference, within the index contract
// (the selected blocks are the exact top-k up to ties within one FP16 rounding of the score), not
// bitwise. Every other entry is a scheduling choice (which CTA does which unit and when) that
// leaves the results unchanged.
#include "indexer_batch_abi.h"

namespace m3idxb {
namespace policy {

// PROJ workers: every CTA (the owner / residual tasks run on the producer warps
// 1..3 of every CTA, next to the CTA's index work).
constexpr int kProjWorkers = kGrid;

// NORM slices per token: a token row is normalized by s_n tasks (each task reduces the whole row
// and quantizes its own slice, so the result does not depend on s_n). The B s_n items of a call
// (request, slice) should cover the grid: the smallest s_n of 1, 2, 4, 7, 8 (the slice is whole
// four-group warp passes of the 224 K32 groups) with B s_n >= kGrid, at most 8.
__host__ __device__ constexpr int norm_slices(int n_tokens) {
  const int B = n_tokens / kTokensPerRequest;
  return B >= kGrid ? 1 : 2 * B >= kGrid ? 2 : 4 * B >= kGrid ? 4 : 7 * B >= kGrid ? 7 : 8;
}
__host__ __device__ constexpr bool norm_slices_valid() {
  for (int B = 1; B <= kMaxB; ++B) {
    const int sn = norm_slices(kTokensPerRequest * B);
    if (sn < 1 || sn > 8 || (kH / 32 / sn) % 4 != 0 || (kH / 32) % sn != 0)
      return false;
  }
  return norm_slices(8) == 8 && norm_slices(kNCap) == 4;
}
static_assert(norm_slices_valid(), "NORM slices: whole four-group passes, B s_n >= kGrid up to 8");

// PROJ on tcgen05: unit = (128-row weight tile, K split); a unit runs every 128-token pass of the
// call over its pages. kProjSplits K splits of the 28 pages (17 x kProjSplits units): fewer splits
// use fewer CTAs (the others start SCORE / TOPK), more splits shorten the PROJ span. Every pass
// runs the promoted accumulation (indexer_batch_proj.cuh), here over a unit's 4 pages.
constexpr int kProjSplits = 7;
static_assert(kProjSplits >= 1 && kProjSplits <= kProjSplitsMax &&
                  kTcTiles * kProjSplits <= kProjWorkers,
              "one PROJ unit per worker; the shared partial scratch holds kProjSplitsMax planes");

// SCORE unit width: the widest of 128 / 64 / 32 keys that still gives score_min_units(workers)
// units; requests with a streaming token keep 128-key units (key-major multi-wave SCORE).
constexpr int kScoreMinUnitsPerWorker = 1;
// The units the call's width must still give: a quarter unit per worker (fewer, wider units: a
// unit's cost is mostly its fixed copy / MMA / readout latency, so one wide unit on part of the
// workers beats several narrow ones on every worker).
__host__ __device__ constexpr int score_min_units(int workers) {
  return (kScoreMinUnitsPerWorker * workers + 3) / 4;
}
constexpr int kScoreChunk =
    32; // units per claim at most (guided: this CTA's share of what is left)
// Index-loop order: SCORE chunks before TOPK claims while SCORE units are left when one request
// (the first in LPT order) holds more than half of the call's SCORE units - its SCORE then ends as
// early as possible and the streaming TOPK units behind it, the call's tail, start at once; the
// other requests' TOPK units follow SCORE on every CTA. Otherwise TOPK units first (they become
// ready request by request during SCORE and are taken between chunks).
// Long calls (context sum >= 2^19, every 128K-history and mixed call of the segment): SCORE
// chunks first as well - the guided tail's units then complete the last requests before CTAs
// turn to TOPK (whose streaming units are the call's tail).
__host__ __device__ constexpr bool score_first_long(int64_t context_sum) {
  return context_sum >= (int64_t(1) << 19);
}
// The SCORE key hints of the CTAs without a PROJ unit (indexer_batch_body.cuh): producer warps per
// CTA that issue them - kScoreHintWarpsShort (producer warp 0 and the shape-tail warp), or
// kScoreHintWarpsLong (also the owner warps, producer warps 1 and 2, ahead of their owner tasks)
// when the call's key volume is large (context sum >= 2^19, score_first_long's threshold): the
// hints' rate then decides when SCORE finds its keys in L2, while at short histories the owner
// tasks' start matters more than the few hints.
constexpr int kScoreHintWarpsShort = 2, kScoreHintWarpsLong = 4;
__host__ __device__ constexpr int score_hint_warps(int64_t context_sum) {
  return score_first_long(context_sum) ? kScoreHintWarpsLong : kScoreHintWarpsShort;
}
__host__ __device__ constexpr bool score_first(int lpt0_units, int score_units) {
  return 2 * lpt0_units > score_units;
}

// TOPK split: quarters only where TOPK sits on the latency path of small calls.
constexpr int kTopkSplitMaxTokens = 16;
__host__ __device__ constexpr int topk_split(int n_tokens, int blocks) {
  return (n_tokens <= kTopkSplitMaxTokens && blocks >= kTopkSplitMinBlocks &&
          blocks <= kIdxLongMinBlocks)
             ? kTopkSplit
             : 1;
}

// Late-phase CTAs k(B, context sum): the SCORE workers kGrid - k .. kGrid - 1 (the CTAs last in the
// static SCORE chunk order, index_tail) stay until every TOPK unit is claimed;
// the others leave once the owner work is done, PROJ is empty and the remaining SCORE / TOPK
// estimate fits k x T_W. k >= 1 keeps the exit rule live; k <= 20 keeps >= 128 streaming SMs for
// the MoE kernel.
constexpr int kLateMax = 20;
// The three values the select below can return, each pinned to the design range 1 .. kLateMax.
constexpr int kLateShort = 8; // context sum < 2^19 and B <= 16
constexpr int kLateMid = 16;  // 2^19 <= context sum < 2^21 and B <= 16
constexpr int kLateLong = 20; // context sum >= 2^21 or B > 16
static_assert(kLateShort >= 1 && kLateShort <= kLateMax, "late_ctas: 1 <= k <= 20 (short calls)");
static_assert(kLateMid >= 1 && kLateMid <= kLateMax, "late_ctas: 1 <= k <= 20 (mid calls)");
static_assert(kLateLong >= 1 && kLateLong <= kLateMax, "late_ctas: 1 <= k <= 20 (long calls)");
static_assert(kLateMax <= 20, "late_ctas stays within the design range 1 .. 20");
__host__ __device__ constexpr int late_ctas(int B, int64_t context_sum) {
  // the table {{8, 8, 20, 20}, {16, 16, 20, 20}, {20, 20, 20, 20}} (rows: context sum < 2^19,
  // < 2^21, else; columns: B <= 8, 16, 32, else) as selects: a local array indexed at run time
  // costs local memory and code on the index loop's entry
  return B > 16 || context_sum >= (int64_t(1) << 21) ? kLateLong
         : context_sum >= (int64_t(1) << 19)         ? kLateMid
                                                     : kLateShort;
}
// Every branch of the select, at both ends of the B range and of each context-sum band.
__host__ __device__ constexpr bool late_ctas_valid() {
  const int64_t sums[6] = {0,
                           (int64_t(1) << 19) - 1,
                           int64_t(1) << 19,
                           (int64_t(1) << 21) - 1,
                           int64_t(1) << 21,
                           int64_t(kMaxB) << 20};
  for (int B = 1; B <= kMaxB; ++B)
    for (int i = 0; i < 6; ++i) {
      const int k = late_ctas(B, sums[i]);
      if (k < 1 || k > kLateMax)
        return false;
    }
  return true;
}
static_assert(late_ctas_valid(), "late_ctas: 1 <= k <= 20 on every branch");

// QKFIN item placement (indexer_batch_qkfin.cuh qkfin_items): calls whose context sum reaches
// kQkfinByTilesMinContext (the late_ctas table's mid band) are SCORE-bound; their Q pairs run on a
// CTA of their own tiles' PROJ units (qkfin_cta_item), so a request's SCORE starts as soon as its
// tiles allow. Shorter calls keep the LPT rotation (K groups first on the CTAs without a PROJ unit,
// the pairs behind them in CTA order): their index tail is the short compact TOPK, and the
// rotation's request completions, staggered by the hosts' PROJ units, let the CTAs without
// claimable TOPK work leave early (with every pair at its tiles' CTAs the requests complete
// together at B = 16 and nearly every CTA takes one TOPK unit, so few SMs are released early).
constexpr int64_t kQkfinByTilesMinContext = int64_t(1) << 19;
__host__ __device__ constexpr bool qkfin_place_by_tiles(int64_t context_sum) {
  return context_sum >= kQkfinByTilesMinContext;
}

constexpr int kTopkFixedNs = 3000;
// T_W(B): the window of the MoE kernel in which the late CTAs may still run, in ns.
__host__ __device__ constexpr int moe_window_ns(int B) {
  return B <= 8 ? 60000 : B <= 16 ? 90000 : B <= 32 ? 140000 : 220000;
}

} // namespace policy
} // namespace m3idxb
