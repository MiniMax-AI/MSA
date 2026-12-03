#pragma once
// Device-side policy of the rank-0 multi-request indexer for the request counts of this segment
// (B = 5 .. 8, segment.h). The tables are indexed at run time by the request table's N, B and
// context sum. kProjSplits and the PROJ accumulation form fix the arithmetic: this copy splits the
// 28 pages of K into S = 8 ranges of 3 or 4 pages, accumulates each unit (tile, range) with the
// root's promotion (one truncated FP32 tensor-memory chain of 8 K32 steps per page, added with
// round-to-nearest into the unit's FP32 running sum) and sums the S partials in split order; the
// whole-range root (csrc/idx) runs S = 4 with the same promotion. The index outputs therefore
// agree with the root, the tolerance reference, within the index contract (the selected blocks are
// the exact top-k up to ties within one FP16 rounding of the score), not bitwise (the split
// partials differ). Every other entry is a scheduling choice (which CTA does which unit and when)
// that leaves the results unchanged.
#include "indexer_batch_abi.h"

namespace m3idxb {
namespace policy {

// PROJ workers: every CTA (the residual half rows run on producer warp 2 of CTAs
// 0 .. 2 N - 1, next to their index work, indexer_batch_owner.cuh).
constexpr int kProjWorkers = kGrid;

// NORM slices per token: a token row is normalized by s_n tasks (each task reduces the whole row
// and quantizes its own slice, so the result does not depend on s_n). The B s_n items of a call
// (request, slice) should cover the grid: the smallest s_n of 1, 2, 4, 7, 8 (the slice is whole
// four-group warp passes of the 224 K32 groups) with B s_n >= kGrid, and 14 when the B 14 items
// still fit one item per CTA (B <= 10): each item quantizes 16 groups instead of 28, so the
// chain's NORM item is shorter while every item still starts at once.
__host__ __device__ constexpr int norm_slices(int n_tokens) {
  const int B = n_tokens / kTokensPerRequest;
  return B >= kGrid        ? 1
         : 2 * B >= kGrid  ? 2
         : 4 * B >= kGrid  ? 4
         : 7 * B >= kGrid  ? 7
         : 28 * B <= kGrid ? 28
         : 14 * B <= kGrid ? 14
                           : 8;
}
__host__ __device__ constexpr bool norm_slices_valid() {
  for (int B = 1; B <= kMaxB; ++B) {
    const int sn = norm_slices(kTokensPerRequest * B);
    if (sn < 1 || sn > 28 || (kH / 32 / sn) % 4 != 0 || (kH / 32) % sn != 0)
      return false;
  }
  return norm_slices(8) == 28 && norm_slices(kTokensPerRequest * 8) == 14 &&
         norm_slices(kNCap) == 4;
}
static_assert(norm_slices_valid(),
              "NORM slices: whole four-group passes, B s_n >= kGrid or 14 / 28");

// PROJ on tcgen05: unit = (128-row weight tile, K split); a unit runs every 128-token pass of the
// call over its pages. kProjSplits K splits of the 28 pages (17 x kProjSplits units): fewer splits
// use fewer CTAs (the others start SCORE / TOPK), more splits shorten the PROJ span. Every unit
// runs the promoted accumulation (one 8-step chain per page, indexer_batch_proj.cuh).
// Eight splits (units of three or four pages, 136 PROJ CTAs, eight partials per QKFIN item): at
// these B on B300 the shorter units shorten the PROJ span by more than the eighth partial and the
// fewer PROJ-free CTAs add.
constexpr int kProjSplits = 8;
static_assert(kProjSplits >= 1 && kProjSplits <= kProjSplitsMax &&
                  kTcTiles * kProjSplits <= kProjWorkers,
              "one PROJ unit per worker; the shared partial scratch holds kProjSplitsMax planes");

// SCORE unit width (indexer_batch_shape.cuh call_score_width): 128 keys when the call's 128-key
// units fit one round of the workers, else 256 when every worker gets two 256-key units, else 128
// (a 256-key unit is two pages); requests with a streaming token keep 128-key units (key-major
// multi-wave SCORE).
constexpr int kScoreMinUnitsPerWorker = 2;
constexpr int kScoreChunk = 3; // a triple claim (indexer_batch_score.cuh score_claim_size)

// TOPK paths: a row of at most kCompactMaxBlocks visible blocks takes the compact select (SCORE
// counts its coarse / fine histograms; its keys staged in shared memory, the select's capacity
// kMaxBlocks); longer rows take the streaming select over SCORE's group maxima. The selected ids
// are the same on either path (exact radix select with the same forced windows and tie order).
constexpr int kCompactMaxBlocks = 16384;

// TOPK split: quarters only where TOPK sits on the latency path of small calls.
constexpr int kTopkSplitMaxTokens = 16;
__host__ __device__ constexpr int topk_split(int n_tokens, int blocks) {
  return (n_tokens <= kTopkSplitMaxTokens && blocks >= kTopkSplitMinBlocks &&
          blocks <= kIdxLongMinBlocks)
             ? kTopkSplit
             : 1;
}

// Late-phase CTAs k(B, context sum): CTAs kGrid - k .. kGrid - 1 stay until every TOPK unit is
// claimed; the others leave once nothing is claimable, the owner work is done, PROJ is empty and
// the unclaimed TOPK estimate fits k x T_W. k >= 1 keeps the exit rule live; k <= 20 keeps >= 128
// streaming SMs for the MoE kernel. The 8 B TOPK units of a call, one per token, are claimed by the
// late CTAs and by any CTA that finds one claimable; for B <= 8 the table holds 20 from 2^19 to
// 2^21 (the late CTAs absorb the queue's last units).
constexpr int kLateMax = 20;
// The table {{16, 8, 20, 20}, {20, 16, 20, 20}, {20, 20, 20, 20}} (rows: context sum below
// 2^19 / below 2^21 / above; columns: B <= 8 / <= 16 / <= 32 / above) as comparisons (a constexpr
// array indexed at run time would be placed in each thread's local-memory stack frame); the same
// value for every (B, context sum). k = 16 at B <= 8 below a context sum of 2^19: such a call
// (every B of the segment, 5 .. 8) has 8 B <= 64 TOPK units, all claimed from the queue; the ones a
// record call does not make claimable at their SCORE claims become claimable only once their
// request's SCORE units are all stored, and the late CTAs absorb them; four more CTAs than with 20
// may leave once nothing is claimable, which frees SMs for the MoE kernel without lengthening the
// index kernel's tail on B300 (k = 8 lengthens it). B 9 .. 16 keep 8 (the static_assert below);
// the other CTAs leave once nothing is claimable and the unclaimed estimate fits k x T_W.
__host__ __device__ constexpr int late_ctas(int B, int64_t context_sum) {
  const bool row0 = context_sum < (int64_t(1) << 19),
             row1 = !row0 && context_sum < (int64_t(1) << 21);
  return B <= 8 && row0 ? 16 : B <= 16 && row0 ? 8 : B > 8 && B <= 16 && row1 ? 16 : 20;
}
__host__ __device__ constexpr bool late_ctas_table_equal() {
  constexpr int table[3][4] = {{16, 8, 20, 20}, {20, 16, 20, 20}, {20, 20, 20, 20}};
  constexpr int bs[4] = {8, 16, 32, 64};
  constexpr int64_t cs[3] = {0, int64_t(1) << 19, int64_t(1) << 21};
  for (int c = 0; c < 4; ++c)
    for (int r = 0; r < 3; ++r)
      for (int d = 0; d < 2; ++d) {
        const int B = d == 0 ? bs[c] : (c == 0 ? 1 : bs[c - 1] + 1);
        const int64_t x = d == 0 ? cs[r] : (r == 2 ? (int64_t(1) << 40) : cs[r + 1] - 1);
        if (late_ctas(B, x) != table[r][c])
          return false;
      }
  return true;
}
static_assert(late_ctas_table_equal(), "the comparisons give the table's value everywhere");
static_assert(late_ctas(8, 0) <= kLateMax && late_ctas(64, int64_t(1) << 30) <= kLateMax &&
                  late_ctas(1, 0) >= 1 && late_ctas(16, 0) == 8 && kLateMax < kGrid,
              "late CTAs: 1 <= k <= 20 < kGrid");

constexpr int kTopkFixedNs = 3000;
// T_W(B): the window of the MoE kernel in which the late CTAs may still run, in ns.
__host__ __device__ constexpr int moe_window_ns(int B) {
  return B <= 8 ? 60000 : B <= 16 ? 90000 : B <= 32 ? 140000 : 220000;
}

} // namespace policy
} // namespace m3idxb
