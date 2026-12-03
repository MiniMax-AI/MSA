#pragma once
// Device-side policy of the rank-0 multi-request indexer for B = 2 .. 4 (segment 0 of segments.h);
// the tables are indexed at run time by the request table's N, B and context sum. kProjSplits and
// the PROJ accumulation form fix the arithmetic: S = 7 K splits of four pages, each page one
// truncated tensor-memory chain of 8 K32 steps, the page results added with round-to-nearest in
// page order (the promotion every 8 K32 steps of the whole-range root, csrc/idx, which runs S = 4
// splits of seven pages). The index outputs therefore agree with the root, the tolerance
// reference, within the index contract (the selected blocks equal the exact top-k up to ties
// within one FP16 rounding of the score), not bitwise. Every other entry is a scheduling choice
// (which CTA does which unit and when) that leaves the results unchanged.
#include "indexer_batch_abi.h"

namespace m3idxb {
namespace policy {

// PROJ workers: every CTA (the owner / residual tasks run on producer warps 1..3
// of the CTAs indexer_batch_body.cuh picks, next to the CTA's index work; no consumer warp takes
// one).
constexpr int kProjWorkers = kGrid;

// NORM slices per token: a token row is normalized by s_n tasks (each task reduces the whole row
// and quantizes its own slice, so the result does not depend on s_n). The B s_n items of a call
// (request, slice) should cover the grid: the smallest s_n of 1, 2, 4, 7 (the slice is whole
// 256-column pages, i.e. whole steps of the register path, and whole four-group warp passes of the
// 224 K32 groups) with B s_n >= kGrid, at most 7 (four pages per slice: the register path's
// gamma words).
__host__ __device__ constexpr int norm_slices(int n_tokens) {
  const int B = n_tokens / kTokensPerRequest;
  return B >= kGrid ? 1 : 2 * B >= kGrid ? 2 : 4 * B >= kGrid ? 4 : 7;
}
__host__ __device__ constexpr bool norm_slices_valid() {
  for (int B = 1; B <= kMaxB; ++B) {
    const int sn = norm_slices(kTokensPerRequest * B);
    if (sn < 1 || sn > 8 || (kH / 32 / sn) % 4 != 0 || (kH / 32) % sn != 0 || (kH / 256) % sn != 0)
      return false;
  }
  return norm_slices(8) == 7 && norm_slices(kNCap) == 4;
}
static_assert(norm_slices_valid(), "NORM slices: whole pages, B s_n >= kGrid up to 7");

// PROJ on tcgen05: unit = (128-row weight tile, K split); a unit runs every 128-token pass of the
// call over its pages. kProjSplits K splits of the 28 pages (17 x kProjSplits units): fewer splits
// use fewer CTAs (the others start SCORE / TOPK), more splits shorten the PROJ span. A split's
// pages accumulate in the per-page promoted form of the header (indexer_tc_unit.cuh consume_pass).
constexpr int kProjSplits = 7; // four pages per unit = the ring depth: every page is in shared
                               // memory before the gate
static_assert(kProjSplits >= 1 && kProjSplits <= kProjSplitsMax &&
                  kTcTiles * kProjSplits <= kProjWorkers,
              "one PROJ unit per worker; the shared partial scratch holds kProjSplitsMax planes");

// SCORE unit width: the widest of 256 / 128 / 64 / 32 keys that still gives every worker one unit
// (a unit's cost is mostly fixed: staging, MMA and readout latencies, nearly the same for 64 and
// 128 keys, so fewer, wider units take fewer waves); requests with a streaming token keep 128-key
// units (key-major multi-wave SCORE).
constexpr int kScoreMinUnitsPerWorker = 1;
// The width of a call whose units cannot give every worker one unit even at 32 keys (fewer than
// workers x 32 keys: the short-context calls of small B): 64 keys. A unit's cost is mostly fixed
// (staging, MMA and readout latencies), so the wider units score the call on fewer CTAs and leave
// more CTAs idle (warm after their dry TOPK rehearsal) for the requests' TOPK units, which are
// claimable at static positions as soon as their request's SCORE ticket holds its unit count.
// With 4K contexts this lowers the step time against 32-key units at B = 4 (equal at B = 2) on
// B300; the 128K calls are not affected (their widths fill the workers).
constexpr int kScoreFallbackWidth = 64;
static_assert(kScoreFallbackWidth == 32 || kScoreFallbackWidth == 64 ||
                  kScoreFallbackWidth == 128 || kScoreFallbackWidth == 256,
              "a SCORE unit width of the dispatch (32 / 64 / 128 / 256 keys)");

// TOPK split: quarters only where TOPK sits on the latency path of small calls.
constexpr int kTopkSplitMaxTokens = 16;
__host__ __device__ constexpr int topk_split(int n_tokens, int blocks) {
  return (n_tokens <= kTopkSplitMaxTokens && blocks >= kTopkSplitMinBlocks &&
          blocks <= kIdxLongMinBlocks)
             ? kTopkSplit
             : 1;
}

// Late-phase CTAs k(B, context sum): CTAs kGrid - k .. kGrid - 1 stay until every table is empty;
// the others leave once the owner work is done, PROJ is empty and the remaining SCORE / TOPK
// estimate fits k x T_W. k >= 1 keeps the exit rule live; k <= 20 keeps >= 128 streaming SMs for
// the MoE kernel. B <= 16: k = 4 below 2^19 context tokens and 10 from 2^19 up to 2^21: with fewer
// late CTAs the call's last TOPK units start on CTAs coming out of SCORE instead of waiting behind
// the late CTAs (the late CTAs score nothing when the waves allow, and a late CTA that finds
// nothing claimable first runs one TOPK unit dry); more SMs leave early for the MoE kernel. Both
// values give the lowest step time on B300 at B = 2 and 4 with 4K and 128K contexts.
constexpr int kLateMax = 20;
__host__ __device__ constexpr int late_ctas(int B, int64_t context_sum) {
  const int col = B <= 8 ? 0 : B <= 16 ? 1 : B <= 32 ? 2 : 3;
  const int row = context_sum < (int64_t(1) << 19) ? 0 : context_sum < (int64_t(1) << 21) ? 1 : 2;
  constexpr int table[3][4] = {{4, 4, 20, 20}, {10, 10, 20, 20}, {20, 20, 20, 20}};
  return table[row][col];
}
// Every k of the table keeps the exit rule live (k >= 1) and at most kLateMax <= 20 CTAs late.
__host__ __device__ constexpr bool late_ctas_valid() {
  for (int B = 1; B <= 64; ++B)
    for (int r = 0; r < 3; ++r) {
      const int64_t sum = r == 0 ? 0 : r == 1 ? (int64_t(1) << 19) : (int64_t(1) << 21);
      const int k = late_ctas(B, sum);
      if (k < 1 || k > kLateMax)
        return false;
    }
  return true;
}
static_assert(kLateMax <= 20 && late_ctas_valid(), "1 <= late_ctas <= 20 for every B and context");

constexpr int kTopkFixedNs = 3000;
// T_W(B): the window of the MoE kernel in which the late CTAs may still run, in ns.
__host__ __device__ constexpr int moe_window_ns(int B) {
  return B <= 8 ? 60000 : B <= 16 ? 90000 : B <= 32 ? 140000 : 220000;
}

} // namespace policy
} // namespace m3idxb
