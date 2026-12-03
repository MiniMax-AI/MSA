#pragma once
// Device-side policy of the rank-0 multi-request indexer. One source serves every B: the tables
// are indexed at run time by the request table's N, B and context sum. kProjSplits fixes the PROJ
// accumulation (the order of the FP32 split partials; each split's chain is promoted every page,
// indexer_batch_proj.cuh) and so belongs to the index arithmetic; every other entry is a
// scheduling choice (which CTA does which unit and when) that leaves the results unchanged.
#include "indexer_batch_abi.h"

namespace m3idxb {
namespace policy {

// PROJ workers: every CTA (the owner / residual tasks run on the producer warps 1..3 of every CTA,
// next to the CTA's index work).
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
// use fewer CTAs (the others start SCORE / TOPK), more splits shorten the PROJ span. A unit's
// tensor-core chain ends every page (8 K32 steps): the page's result is added with round-to-nearest
// into the unit's FP32 running sum (the promoted accumulation of indexer_tc_unit.cuh).
constexpr int kProjSplits = 4;
static_assert(kProjSplits >= 1 && kProjSplits <= kProjSplitsMax &&
                  kTcTiles * kProjSplits <= kProjWorkers,
              "one PROJ unit per worker; the shared partial scratch holds kProjSplitsMax planes");

// SCORE unit width: the widest of 128 / 64 / 32 keys that still gives every worker two units;
// requests with a streaming token keep 128-key units (key-major multi-wave SCORE).
constexpr int kScoreMinUnitsPerWorker = 2;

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
// the MoE kernel.
constexpr int kLateMax = 20;
__host__ __device__ constexpr int late_ctas(int B, int64_t context_sum) {
  const int col = B <= 8 ? 0 : B <= 16 ? 1 : B <= 32 ? 2 : 3;
  const int row = context_sum < (int64_t(1) << 19) ? 0 : context_sum < (int64_t(1) << 21) ? 1 : 2;
  constexpr int table[3][4] = {{8, 8, 20, 20}, {16, 16, 20, 20}, {20, 20, 20, 20}};
  return table[row][col];
}

// Exit-rule cost model in ns (approximate B300 unit times; they decide only when a CTA leaves,
// never a result).
constexpr int kTopkFixedNs = 3000;
// T_W(B): the window of the MoE kernel in which the late CTAs may still run, in ns.
__host__ __device__ constexpr int moe_window_ns(int B) {
  return B <= 8 ? 60000 : B <= 16 ? 90000 : B <= 32 ? 140000 : 220000;
}

} // namespace policy
} // namespace m3idxb
