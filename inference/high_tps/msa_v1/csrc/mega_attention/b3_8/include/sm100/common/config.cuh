/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// Request-count-dependent geometry, arena layout and static work schedule of the MiniMax-M3.1 TP4
// decode Attention tensor-core mega kernel (three to eight requests per call).
//
// The kernel is a persistent 148-CTA grid. Every CTA runs a fixed chain of OPs (NORM -> PROJ ->
// QKFIN -> SCORE -> TOPK -> ATTN with the row pair's merge -> OPROJ -> FINAL, each gated by its
// role). The producer warp streams weight blocks and cache pages into a shared-memory ring, the
// issue warp drives the tensor cores (tcgen05, accumulators in tensor memory) and four worker
// groups convert, stage and reduce. All sides enumerate the same item sequence through the pure
// functions below.
#pragma once

#include "params.cuh"

// Each translation unit instantiates the kernel for one request count: MEGA_ATTENTION_BATCH selects
// the role table and the arena layout; the code lives in namespace mega_attention_b3_8::batch<N>.
#ifndef MEGA_ATTENTION_BATCH
#error "define MEGA_ATTENTION_BATCH (requests per call) before including the mega kernel"
#endif
#define MEGA_ATTENTION_NS_CAT2(a, b) a##b
#define MEGA_ATTENTION_NS_CAT(a, b) MEGA_ATTENTION_NS_CAT2(a, b)
#define MEGA_ATTENTION_NS MEGA_ATTENTION_NS_CAT(batch, MEGA_ATTENTION_BATCH)

namespace mega_attention_b3_8::MEGA_ATTENTION_NS {

// ---- requests and tokens ---------------------------------------------------------
// One request has 8 physical rows (Q <= 8 valid tokens at the tail); request b owns rows 8 b .. 8 b
// + 7.
constexpr int kBatch = MEGA_ATTENTION_BATCH;
static_assert(kBatch >= 3 && kBatch <= 8,
              "the tensor-core mega kernel serves three to eight requests per call");
constexpr int kRows = 8;
constexpr int kTokens = kRows * kBatch; // 24 .. 64: the N of every projection MMA
static_assert(kTokens <= mailbox::kMtTokens, "the multi-token mailbox holds every token");

// ---- NORM: (token, slice) tasks on the last kNormCtas CTAs ---------------------------
// Four slices for three requests and three for four (96 NORM CTAs from CTA 52 either way, so that
// the QI / KI PROJ items, CTAs 0 .. 11, stream their weights from the entry instead of after a NORM
// task), three below 48 tokens, then two.
constexpr int kNormSlices = kTokens <= 24 ? 4 : kTokens < 48 ? 3 : 2;
constexpr int kNormSliceK = kHidden / kNormSlices; // 1024 .. 3072
constexpr int kNormSliceBlocks = kNormSliceK / kBlockK;
constexpr int kNormCtas = kTokens * kNormSlices; // token = c % kTokens, slice = c / kTokens
constexpr int kNormCtaBase = kGrid - kNormCtas;
static_assert(kNormCtas <= kGrid && kNormSliceK % kBlockK == 0, "NORM tasks fit the grid");
static_assert(kNormSliceK / 8 <= kWorkerThreads, "one thread per 8 values of a slice");

// ---- PROJ: one item (head tile, K split) per CTA 0 .. kProjItems - 1 ---------------------------
// The QI / KI tiles of the indexer critical path come first, then Q (heads 0..15), K, V (six to
// eight requests: K, V, then Q, kKvItemsFirst); every head in 6 splits of 8 blocks. (QI / KI in 6
// rather than 12 splits of 4 blocks: their weights land before the activation either way, and the
// QI finisher then reads half the partials, with no exchange between two halves of its warps: the
// QI records, which gate SCORE, are complete earlier.) Tile = head slot (128 rows each).
constexpr int kIdxSplits = 6, kIdxBlocks = kHiddenBlocks / kIdxSplits; // 8
constexpr int kQkvSplits = 6, kQkvBlocks = kHiddenBlocks / kQkvSplits; // 8
constexpr int kIdxItems = 2 * kIdxSplits;                              // 12
constexpr int kProjItems = kIdxItems + (kHeadSlots - 2) * kQkvSplits;  // 120
constexpr int kMaxSplits = kIdxSplits;
constexpr int kMaxItemBlocks = kQkvBlocks;
static_assert(kIdxBlocks % kXqBoxBlocks == 0 && kQkvBlocks % kXqBoxBlocks == 0,
              "whole activation boxes");
static_assert(kProjItems <= kGrid, "one PROJ item per CTA");
struct ProjItem {
  int head, split, block0,
      blocks; // weight rows 128 head .., K blocks block0 .. block0 + blocks - 1
};
__host__ __device__ constexpr bool has_proj_item(int cta) { return cta < kProjItems; }
// Six to eight requests (kKvOnIdx: K / V finish on the QI / KI finisher CTAs): K and V right after
// the QI / KI items, on CTAs whose weights stream from the entry (no NORM task; at eight requests
// V's last four splits excepted), then the 16 Q heads: the K / V partials land with the QI / KI
// ones, so the QI / KI finisher CTAs end their two-head tasks (and reach their SCORE ranges and, at
// eight requests, TOPK rows) a front's NORM / weight delay earlier; every Q pair (h, h + 8) still
// waits for its head h + 8 on NORM CTAs.
constexpr bool kKvItemsFirst = kBatch >= 6;
__host__ __device__ constexpr int
proj_qkv_head(int u) { // u: the item's head slot in PROJ order after the QI / KI items
  return kKvItemsFirst ? (u < 2 ? kHeadK + u : u - 2) : u;
}
__host__ __device__ constexpr ProjItem proj_item(int cta) {
  return cta < kIdxItems ? ProjItem{kHeadQi + cta / kIdxSplits, cta % kIdxSplits,
                                    (cta % kIdxSplits) * kIdxBlocks, kIdxBlocks}
                         : ProjItem{proj_qkv_head((cta - kIdxItems) / kQkvSplits),
                                    (cta - kIdxItems) % kQkvSplits,
                                    ((cta - kIdxItems) % kQkvSplits) * kQkvBlocks, kQkvBlocks};
}

// ---- head finishers: one (head or Q head pair, request) task per CTA ------------------------
// QI / KI of request b on CTAs kIdxFinishBase + 2 b (+ 1): no PROJ item, so they wait from the
// entry; Q heads (h, h + 8) of request b on CTA kQFinishBase + 8 b + h and K / V of request b on
// CTAs kKvFinishBase + 2 b (+ 1), each after that CTA's own PROJ item. Three and four requests
// (kFinishAfterPairs; the row pairs take CTAs 0 .. 2 kTokens - 1): the Q / K / V finishers follow
// the row pairs (PROJ CTAs from 2 kTokens), so no TOPK CTA runs a finish task ahead of its row's
// selection (a TOPK CTA with a finish task starts its row's selection only after that task). Five
// to eight requests: right after the QI / KI items (their row pairs cover the PROJ CTAs).
constexpr bool kFinishAfterPairs = kBatch <= 4;
// Five requests (kFinishersPastPairs; their 80 row-pair CTAs leave 40 PROJ CTAs before the QI / KI
// finishers): the Q finishers on those PROJ CTAs, then the QI / KI finishers, then the K / V
// finishers on CTAs without a PROJ item - every finisher in CTAs 80 .. 139, so no TOPK CTA runs a
// finish task before its row's selection (and the long request's TOPK CTAs reach their SCORE pages
// and their CP4 selection without one).
constexpr bool kFinishersPastPairs = kBatch == 5;
constexpr int kIdxFinishBase = kProjItems;
constexpr int kQFinishers = 8 * kBatch;
constexpr int kQFinishBase = kFinishersPastPairs ? kIdxFinishBase - kQFinishers
                             : kFinishAfterPairs ? 2 * kTokens
                                                 : kIdxItems;
constexpr int kKvFinishBase =
    kFinishersPastPairs ? kIdxFinishBase + 2 * kBatch : kQFinishBase + kQFinishers;
static_assert(kIdxFinishBase + 2 * kBatch <= kGrid &&
                  kKvFinishBase + 2 * kBatch <= (kFinishersPastPairs ? kGrid : kProjItems),
              "finisher CTAs fit");
static_assert(!kFinishersPastPairs || (kQFinishBase >= 2 * kTokens && kQFinishBase >= kIdxItems),
              "the relocated Q finishers lie past the row-pair CTAs, on PROJ CTAs");
// Six to eight requests (kKvOnIdx; their 96 .. 128 row-pair CTAs leave too few others for the Q / K
// / V tasks): K and V of request b run on the QI and KI finisher CTAs of request b (kIdxFinishBase
// + 2 b, + 1), on worker warps 8 .. 15, which a single-head task leaves idle (part 1, see
// proj::fin_head): those CTAs have no PROJ item, so the K / V rows are finished as soon as their
// partials are released, and the 2 B row-pair TOPK CTAs that would otherwise run the K / V tasks
// carry no finish task.
constexpr bool kKvOnIdx = kBatch >= 6;
// Six to eight requests: the first Q head pairs (pair 8 b + h: heads h, h + 8 of request b) on the
// CTAs past the QI / KI finishers (kQLo0 ..: a NORM task, no PROJ item, no row pair), one pair
// each, the others on the row-pair CTAs from kQLo1 (the first NORM CTA, or past the CTAs whose
// pairs moved out): the CTAs kIdxItems .. kQLo1 - 1 (PROJ items without a NORM task, early) are
// plain row-pair CTAs, early SCORE CTAs of short calls, and do not hold their rows' selection
// behind a finish task.
constexpr int kQLo0 = kIdxFinishBase + 2 * kBatch, kQHi0 = kGrid;
constexpr int kQLo1 = kIdxItems + (kQHi0 - kQLo0) > kNormCtaBase ? kIdxItems + (kQHi0 - kQLo0)
                                                                 : kNormCtaBase;
constexpr int kQHi1 = kQLo1 + kQFinishers - (kQHi0 - kQLo0);
static_assert(!kKvOnIdx ||
                  (kQHi0 - kQLo0 <= kQFinishers && kQHi1 <= kIdxFinishBase && kQHi1 <= 2 * kTokens),
              "the Q finisher ranges fit beside the QI / KI finishers");
// The CTA's position in the Q finishers' union (-1: none).
__host__ __device__ constexpr int q_fin_rank(int cta) {
  return cta >= kQLo0 && cta < kQHi0   ? cta - kQLo0
         : cta >= kQLo1 && cta < kQHi1 ? (kQHi0 - kQLo0) + cta - kQLo1
                                       : -1;
}
struct FinishTask {
  int heads[2], nh, request; // nh = 0: no task
};
__host__ __device__ constexpr FinishTask finish_task(int cta) {
  if constexpr (kKvOnIdx)
    return cta >= kIdxFinishBase && cta < kIdxFinishBase + 2 * kBatch
               ? FinishTask{{(cta - kIdxFinishBase) % 2 ? kHeadKi : kHeadQi,
                             (cta - kIdxFinishBase) % 2 ? kHeadV : kHeadK},
                            2,
                            (cta - kIdxFinishBase) / 2}
           : q_fin_rank(cta) >= 0
               ? FinishTask{{q_fin_rank(cta) % 8, q_fin_rank(cta) % 8 + 8}, 2, q_fin_rank(cta) / 8}
               : FinishTask{{0, 0}, 0, 0};
  return cta >= kIdxFinishBase && cta < kIdxFinishBase + 2 * kBatch
             ? FinishTask{{(cta - kIdxFinishBase) % 2 ? kHeadKi : kHeadQi, 0},
                          1,
                          (cta - kIdxFinishBase) / 2}
         : cta >= kQFinishBase && cta < kQFinishBase + kQFinishers
             ? FinishTask{{(cta - kQFinishBase) % 8, (cta - kQFinishBase) % 8 + 8},
                          2,
                          (cta - kQFinishBase) / 8}
         : cta >= kKvFinishBase && cta < kKvFinishBase + 2 * kBatch
             ? FinishTask{{(cta - kKvFinishBase) % 2 ? kHeadV : kHeadK, 0},
                          1,
                          (cta - kKvFinishBase) / 2}
             : FinishTask{{0, 0}, 0, 0};
}
// Arrivals per call on the cache-row counters: one per KI finisher, one per K and V finisher.
constexpr int kKiReadyArrivals = kBatch;
constexpr int kKvReadyArrivals = 2 * kBatch;

// ---- SCORE: history pages 0 .. P_b - 2 of every request with P_b > 16 pages. Every such request
// owns a contiguous block of CTAs (one, plus its share of the others in proportion to its pages)
// and splits its pages evenly over them, so a CTA's range lies inside one request (a range that
// crosses a request boundary streams its second segment more slowly than a range inside one
// request). The SCORE loops still read every page's request, logical page and fresh-page bound
// through a segment cursor (score_seg_of). Streamed page by page through the KI buffers.
__host__ __device__ inline int history_pages(int kv) {
  const int pages = (kv + kPage - 1) / kPage;
  return pages > kTopK ? pages - 1 : 0;
}
// First page that may hold rows written by this call, and the pages row r of a request can see.
__host__ __device__ inline int new_row_page(int kv) { return (kv - kRows) / kPage; }
__host__ __device__ inline int visible_pages(int kv, int r) { return (kv - kRows + r) / kPage + 1; }
// Context-parallel indexer: each rank scores a contiguous quarter of a request for all four index
// heads, then merges exact local top-15 lists on each head owner. Requests below the history-page
// threshold keep the head-sharded path.
constexpr int kCp4MinPages = 2048;
constexpr int kCp4HeadPages =
    kMaxPages / kWorld; // score records of a CP4 row: [head][local page], 2048 per head
__host__ __device__ inline int cp4_local_pages(int n, int rank) {
  return n > rank ? (n - rank + kWorld - 1) / kWorld : 0;
}
// The logical page of rank's local page 0: the ranks' quarters in rank order (rank r:
// cp4_local_pages(n, r) pages from here), contiguous, so that a CTA's CP4 range streams consecutive
// pages of its request (one run of the page table, not every fourth page: with an ordered page
// table the KI codes and scales of the range are one sequential read each).
__host__ __device__ inline int cp4_local_base(int n, int rank) {
  int base = 0;
#pragma unroll 1
  for (int r = 0; r < rank; ++r)
    base += cp4_local_pages(n, r);
  return base;
}
// Head-finisher CTAs start their SCORE pages after their finish task, when the other CTAs of the
// request's block have decoded their first pages: inside a block every finisher CTA takes
// finisher_deficit() pages fewer than the others (none when the block has too few pages), so the
// block's CTAs end SCORE together and the request's TOPK starts earlier. The deficit grows with the
// average pages per CTA (about two pages per worker group behind with long ranges, when the others'
// early decodes and the finish task's tail are paid at the stream's rate); short ranges keep three
// pages. Capped per request count: at 24 for four requests (their 37-CTA request blocks at 512K /
// 1M, with the compact long-row TopK pass), at 16 for six to eight requests (their even split) and
// at 8 for three and five.
constexpr int kFinisherDeficitMin = 3, kFinisherDeficitMax = kBatch == 4   ? 24
                                                             : kBatch >= 6 ? 16
                                                                           : 8;
// The largest deficit of this request count.
constexpr int kFinisherDeficitBound = kFinisherDeficitMax;
// Four and six to eight requests scale it faster (half the pages per CTA at four, two thirds at six
// to eight, instead of a sixth): their ranges of up to ~55 pages per CTA stream mostly from L2 (the
// front's KI prefetch), so the finishers' late start costs more pages there. (Eight requests scale
// it more slowly, divisor 340: the non-finisher CTAs' larger ranges are SCORE's critical path
// there.)
constexpr int kFinisherDeficitDivisor = kBatch == 8   ? 340
                                        : kBatch >= 6 ? 3 * kGrid / 2
                                        : kBatch == 4 ? 2 * kGrid
                                                      : 6 * kGrid;
__host__ __device__ inline int finisher_deficit(int total) {
  const int d = total / kFinisherDeficitDivisor;
  return d < kFinisherDeficitMin   ? kFinisherDeficitMin
         : d > kFinisherDeficitMax ? kFinisherDeficitMax
                                   : d;
}
// Finisher CTAs: the Q / K / V finishers (finishers_in: Q heads then K / V on kQFinishBase ..;
// kFinishersPastPairs: Q heads on kQFinishBase .., K / V on kKvFinishBase ..; kKvOnIdx: the two Q
// ranges, K / V on the QI / KI CTAs) and the QI / KI finishers on kIdxFinishBase ..
// (idx_finishers_in). CTAs of [lo, hi) in [a, b).
__host__ __device__ constexpr int ctas_in(int a, int b, int lo, int hi) {
  return (b < hi ? b : hi) - (a > lo ? a : lo) > 0 ? (b < hi ? b : hi) - (a > lo ? a : lo) : 0;
}
__host__ __device__ constexpr int finishers_in(int a, int b) {
  if constexpr (kKvOnIdx)
    return ctas_in(a, b, kQLo0, kQHi0) + ctas_in(a, b, kQLo1, kQHi1);
  if constexpr (kFinishersPastPairs)
    return ctas_in(a, b, kQFinishBase, kQFinishBase + kQFinishers) +
           ctas_in(a, b, kKvFinishBase, kKvFinishBase + 2 * kBatch);
  return (b < kKvFinishBase + 2 * kBatch ? b : kKvFinishBase + 2 * kBatch) -
                     (a > kQFinishBase ? a : kQFinishBase) >
                 0
             ? (b < kKvFinishBase + 2 * kBatch ? b : kKvFinishBase + 2 * kBatch) -
                   (a > kQFinishBase ? a : kQFinishBase)
             : 0;
}
__host__ __device__ constexpr int idx_finishers_in(int a, int b) {
  return (b < kIdxFinishBase + 2 * kBatch ? b : kIdxFinishBase + 2 * kBatch) -
                     (a > kIdxFinishBase ? a : kIdxFinishBase) >
                 0
             ? (b < kIdxFinishBase + 2 * kBatch ? b : kIdxFinishBase + 2 * kBatch) -
                   (a > kIdxFinishBase ? a : kIdxFinishBase)
             : 0;
}
__host__ __device__ constexpr int head_finishers_in(int a, int b) {
  return finishers_in(a, b) + idx_finishers_in(a, b);
}
static_assert(
    kFinishersPastPairs ? kQFinishBase + kQFinishers == kIdxFinishBase &&
                              kIdxFinishBase + 2 * kBatch == kKvFinishBase
                        : kQFinishBase + kQFinishers == kKvFinishBase,
    "Q and K / V finishers are one contiguous range (kFinishersPastPairs: Q, QI / KI, K / V)");
// Row pairs at every request count (three requests: the 24 rows' CTA pairs, 48 of the grid; five:
// 80; no split records and no COMBINE / output-record hops, and the CP4 indexer mode applies; see
// the ATTN section below). Calls with at most this many history pages per non-finisher CTA (three
// per worker group) put none on the finishers (three to five requests; six to eight requests from
// kScoreOthersPagesPerCta6 pages per non-finisher CTA, fewer such CTAs: longer calls there take the
// even split, see score_work).
constexpr int kScoreOthersPagesPerCta = 12;
constexpr int kScoreOthersPagesPerCta6 = 6;
// Q head pairs (8 B), K / V (2 B, unless kKvOnIdx), QI / KI (2 B).
constexpr int kScoreFinishers = kKvOnIdx ? 10 * kBatch : 12 * kBatch;
constexpr int kScoreOthers = kGrid - kScoreFinishers;
__host__ __device__ constexpr bool score_finisher(int cta) {
  return head_finishers_in(cta, cta + 1) != 0;
}
// Every head-finisher task (Q head pairs, K, V, QI, KI of every request) on exactly one CTA (a Q
// pair, a single head, or with kKvOnIdx a QI / KI head and the K / V head of the same request), and
// the finisher counts of the SCORE splits agree.
constexpr bool finish_tasks_ok() {
  int q[kBatch][8] = {}, kv[kBatch][2] = {}, idx[kBatch][2] = {};
  for (int c = 0; c < kGrid; ++c) {
    const FinishTask t = finish_task(c);
    if ((t.nh != 0) != score_finisher(c))
      return false;
    if (t.nh == 0)
      continue;
    if (t.request < 0 || t.request >= kBatch)
      return false;
    for (int j = 0; j < t.nh; ++j) {
      const int h = t.heads[j];
      if (h >= 0 && h < 8 && t.nh == 2 && j == 0 && t.heads[1] == h + 8) {
        ++q[t.request][h];
      } else if (h >= 8 && h < kHeads && t.nh == 2 && j == 1 && t.heads[0] == h - 8) {
      } else if (h == kHeadK || h == kHeadV) {
        ++kv[t.request][h == kHeadV ? 1 : 0];
      } else if (h == kHeadQi || h == kHeadKi) {
        if (j != 0)
          return false;
        ++idx[t.request][h == kHeadKi ? 1 : 0];
      } else {
        return false;
      }
    }
  }
  for (int b = 0; b < kBatch; ++b) {
    for (int h = 0; h < 8; ++h)
      if (q[b][h] != 1)
        return false;
    for (int j = 0; j < 2; ++j)
      if (kv[b][j] != 1 || idx[b][j] != 1)
        return false;
  }
  return true;
}
static_assert(finish_tasks_ok(), "every head-finisher task runs on exactly one CTA");
__host__ __device__ constexpr int score_finisher_index(int cta) {
  if constexpr (kKvOnIdx)
    return head_finishers_in(0, cta); // (the finishers in CTA order)
  if constexpr (kFinishersPastPairs)
    return cta - kQFinishBase; // (every finisher in one range from kQFinishBase)
  return cta < kIdxFinishBase ? cta - kQFinishBase : 10 * kBatch + cta - kIdxFinishBase;
}
__host__ __device__ constexpr int score_other_index(int cta) {
  if constexpr (kKvOnIdx)
    return cta - head_finishers_in(0, cta); // (the others in CTA order)
  if constexpr (kFinishersPastPairs)
    return cta < kQFinishBase ? cta : cta - 12 * kBatch;
  return cta < kQFinishBase ? cta : cta < kIdxFinishBase ? cta - 10 * kBatch : cta - 12 * kBatch;
}
static_assert(head_finishers_in(0, kGrid) == kScoreFinishers && kScoreOthers > 0,
              "the head finishers are the SCORE finishers");
// The other CTAs' SCORE positions (score_other_index) are a permutation of 0 .. kScoreOthers - 1.
// Finisher positions among the first x SCORE positions (position v holds a finisher iff this grows
// at v + 1).
__host__ __device__ constexpr int score_finishers_before(int x) {
  return x * kScoreFinishers / kGrid;
}
__host__ __device__ constexpr int score_position(int cta) {
  return score_finisher(cta)
             ? ((score_finisher_index(cta) + 1) * kGrid + kScoreFinishers - 1) / kScoreFinishers - 1
             : score_other_index(cta) * kGrid / kScoreOthers;
}
constexpr bool score_positions_ok() {
  bool seen[kGrid] = {};
  int finishers = 0;
  for (int c = 0; c < kGrid; ++c) {
    const int v = score_position(c);
    if (v < 0 || v >= kGrid || seen[v])
      return false;
    seen[v] = true;
    if ((score_finishers_before(v + 1) > score_finishers_before(v)) != score_finisher(c))
      return false;
    finishers += score_finisher(c) ? 1 : 0;
  }
  return finishers == kScoreFinishers && kScoreOthers > 0 &&
         head_finishers_in(0, kGrid) == kScoreFinishers;
}
static_assert(score_positions_ok(),
              "the SCORE positions are a permutation with the finishers at their positions");
constexpr int kScoreInterleaveDeficit = 5;
constexpr bool score_others_ok() {
  bool seen[kGrid] = {};
  for (int c = 0; c < kGrid; ++c) {
    if (score_finisher(c))
      continue;
    const int v = score_other_index(c);
    if (v < 0 || v >= kScoreOthers || seen[v])
      return false;
    seen[v] = true;
  }
  return true;
}
static_assert(score_others_ok(), "the other CTAs' SCORE positions are a permutation");
// Short calls at three to five requests (kEarlyScore): the SCORE pages go only to the non-finisher
// CTAs that are free early: those without a NORM task (the CTAs below kNormCtaBase that hold no
// finish task) and those without a PROJ item (past the QI / KI finishers). A NORM CTA with a PROJ
// item reaches SCORE only after its own projection (its weights stream once its slice is
// published), about a microsecond after the QI tile, and its request's TOPK would wait for it. At
// most kEarlyPagesPerCta pages per early CTA on average (one per worker group: a second page on the
// fold groups ends SCORE later than the others rule), else the others rule.
constexpr bool kEarlyScore = kBatch <= 5;
constexpr int kEarlyPagesPerCta = kGroups;
// Early CTAs: the non-finisher CTAs below kNormCtaBase (no NORM task), then those past the QI / KI
// finishers (no PROJ item; kFinishersPastPairs: past every finisher, the K / V ones included).
constexpr int kQkvFinishEnd =
    kKvFinishBase +
    2 * kBatch; // the Q / K / V finishers are CTAs kQFinishBase .. kQkvFinishEnd - 1
constexpr int kEarlyLow =
    kNormCtaBase -
    ((kQkvFinishEnd < kNormCtaBase ? kQkvFinishEnd : kNormCtaBase) - kQFinishBase > 0
         ? (kQkvFinishEnd < kNormCtaBase ? kQkvFinishEnd : kNormCtaBase) - kQFinishBase
         : 0);
constexpr int kEarlyHiBase =
    kFinishersPastPairs ? kKvFinishBase + 2 * kBatch : kIdxFinishBase + 2 * kBatch;
constexpr int kEarlyCtas = kEarlyLow + (kGrid - kEarlyHiBase);
__host__ __device__ constexpr int score_early_index(int cta) {
  if constexpr (kFinishersPastPairs)
    return cta < kEarlyLow ? cta : cta >= kEarlyHiBase ? kEarlyLow + cta - kEarlyHiBase : -1;
  return cta < kNormCtaBase    ? (cta < kQFinishBase     ? cta
                                  : cta >= kQkvFinishEnd ? cta - (kQkvFinishEnd - kQFinishBase)
                                                         : -1)
         : cta >= kEarlyHiBase ? kEarlyLow + cta - kEarlyHiBase
                               : -1;
}
constexpr bool score_early_ok() {
  bool seen[kGrid] = {};
  int n = 0;
  for (int c = 0; c < kGrid; ++c) {
    const int v = score_early_index(c);
    if (v < 0)
      continue;
    if (v >= kEarlyCtas || seen[v] || score_finisher(c) || (c >= kNormCtaBase && has_proj_item(c)))
      return false;
    seen[v] = true;
    ++n;
  }
  return n == kEarlyCtas;
}
static_assert(!kEarlyScore || score_early_ok(),
              "the early SCORE CTAs are a permutation of non-finishers free early");
// A request's block has more than (kGrid - kBatch) * pages / total CTAs, so its CTAs hold fewer
// than total / (kGrid - kBatch) pages each (plus the finisher deficit the others take over).
constexpr int kMaxScorePagesPerCta =
    (kBatch * (kMaxPages - 1) + kGrid - kBatch - 1) / (kGrid - kBatch) + kFinisherDeficitBound + 1;
struct ScoreSeg {
  int request, first, count,
      local; // pages first .. first + count - 1 of request; local = offset in the CTA range
};
// Six to eight requests with long histories (kScoreEvenPagesPerCta pages per CTA or more on
// average): the grid does not divide into equal whole-CTA request blocks (eight requests: 18 or 19
// CTAs, 5 % more pages on the smaller blocks), so the concatenated history pages of all requests
// split over the whole grid instead (finisher CTAs finisher_deficit() pages fewer) and a range may
// cross request boundaries (segments).
constexpr int kScoreEvenPagesPerCta = 32;
// From this many pages per CTA on average up to kScoreEvenPagesPerCta, proportional request blocks
// instead (the kernel's warp split, score_work_cp4_warp).
constexpr int kScoreBlockPagesPerCta = 8;
// Below kScoreEvenPagesPerCta (pages that fit the KI buffers, decoded after the finish task) a
// finisher takes at least this many pages fewer.
constexpr int kEvenShortDeficit = 5;
struct ScoreWork {
  int segs, pages, items;
  int fresh; // the first range page that may hold rows written by this call (INT_MAX: none)
  int cp4;   // the range is one CP4 segment (local pages: logical page cp4_base + first + k)
  uint32_t cp4_mask; // bit b: request b is CP4 in this call (every CTA of every rank derives the
                     // same mask)
  int cp4_base;      // CP4: the logical page of this rank's local page 0 of the range's request
                     // (cp4_local_base)
  ScoreSeg seg[kBatch];
};
// The logical page of segment-relative page k of segment s (CP4: local page first + k of this
// rank).
__host__ __device__ inline int score_logical(const ScoreWork &w, int s, int k) {
  return w.cp4 ? w.cp4_base + w.seg[s].first + k : w.seg[s].first + k;
}
// The segment-relative index of segment s's first page with a logical page >= nrp (may be <= 0 or
// >= the count).
__host__ __device__ inline int score_fresh_rel(const ScoreWork &w, int s, int nrp) {
  return (w.cp4 ? (nrp > w.cp4_base ? nrp - w.cp4_base : 0) : nrp) - w.seg[s].first;
}
// Written in place (the work lives in shared memory: a dynamically indexed local copy would be
// local memory). 32-bit arithmetic throughout (every product stays below (kBatch kMaxPages +
// kFinisherDeficitMax kScoreFinishers) kGrid < 2^31, see the static_assert) and rolled request
// loops: one thread runs this at the entry, from instructions that are cold at the start of a call.
static_assert(int64_t(kBatch * kMaxPages + kFinisherDeficitBound * kScoreFinishers) * kGrid <
                  (int64_t(1) << 31),
              "score_work's products fit 32 bits");
// Proportional request blocks: contiguous blocks over the whole grid in proportion to each
// request's pages (a CP4 request's local pages), split evenly inside a block, no finisher deficit;
// a range is one segment of one request (a CP4 range stages one four-head QI tile). score_work's
// split of the calls with CP4 requests, which the kernel runs at three to five requests (six to
// eight requests split those calls and the medium head-sharded calls with score_work_cp4_warp, the
// same split on the whole warp). Out of line: the other calls never fetch it.
__host__ __device__ __noinline__ void score_work_cp4(const int (&kv)[kBatch], int cta, ScoreWork &w,
                                                     uint32_t cp4_mask, int rank) {
  int total = 0, requests = 0;
#pragma unroll 1
  for (int b = 0; b < kBatch; ++b) {
    int n = history_pages(kv[b]);
    if ((cp4_mask >> b) & 1u)
      n = cp4_local_pages(n, rank);
    total += n;
    requests += n > 0 ? 1 : 0;
  }
  w.segs = 0;
  w.pages = 0;
  w.items = 0;
  w.fresh = 0x7fffffff;
  const uint32_t spare = uint32_t(kGrid - requests);
#pragma unroll 1
  for (int b = 0, base = 0, k = 0; b < kBatch; ++b) {
    const bool c4 = ((cp4_mask >> b) & 1u) != 0u;
    const int n = c4 ? cp4_local_pages(history_pages(kv[b]), rank) : history_pages(kv[b]);
    if (n == 0)
      continue;
    const int c0 = k + int(spare * uint32_t(base) / uint32_t(total)),
              c1 = k + 1 + int(spare * uint32_t(base + n) / uint32_t(total));
    if (cta >= c0 && cta < c1) {
      const int j = cta - c0, m = c1 - c0;
      const int lo = int(uint32_t(n) * uint32_t(j) / uint32_t(m)),
                hi = int(uint32_t(n) * uint32_t(j + 1) / uint32_t(m));
      if (lo < hi) {
        w.seg[0] = ScoreSeg{b, lo, hi - lo, 0};
        w.segs = 1;
        w.pages = hi - lo;
        w.items = hi - lo;
        w.cp4 = c4 ? 1 : 0;
        const int base = c4 ? cp4_local_base(history_pages(kv[b]), rank) : 0;
        w.cp4_base = base;
        // The first (local) page that may hold rows written by this call.
        const int nrp = new_row_page(kv[b]);
        const int fr = c4 ? (nrp > base ? nrp - base : 0) : nrp;
        if (hi > fr)
          w.fresh = fr > lo ? fr - lo : 0;
      }
      return;
    }
    base += n;
    ++k;
  }
}
__host__ __device__ inline void score_work(const int (&kv)[kBatch], int cta, ScoreWork &w,
                                           uint32_t cp4_mask = 0u, int rank = 0) {
  w.cp4 = 0;
  w.cp4_mask = cp4_mask;
  w.cp4_base = 0;
  if (cp4_mask != 0u) {
    score_work_cp4(kv, cta, w, cp4_mask, rank);
    return;
  }
  int total = 0, requests = 0;
#pragma unroll 1
  for (int b = 0; b < kBatch; ++b) {
    const int n = history_pages(kv[b]);
    total += n;
    requests += n > 0 ? 1 : 0;
  }
  w.segs = 0;
  w.pages = 0;
  w.items = 0;
  w.fresh = 0x7fffffff;
  int fd = finisher_deficit(total);
  // Six to eight requests: the even split, except for short calls (`others` below: every page on
  // the non-finisher CTAs). Under the even split a short call's capped deficit still leaves pages
  // on finisher CTAs, which reach SCORE after their finish task and hold their requests' TOPK. (The
  // medium calls, kScoreBlockPagesPerCta .. kScoreEvenPagesPerCta pages per CTA on average, take
  // proportional request blocks instead, split by the kernel on the whole warp:
  // score_work_cp4_warp. Shorter calls, a few pages per CTA, keep the even split: there a
  // finisher's late start costs a larger share of its range.)
  constexpr int kOthersPages = kBatch >= 6 ? kScoreOthersPagesPerCta6 : kScoreOthersPagesPerCta;
  if (kBatch >= 6 && total > kOthersPages * kScoreOthers) {
    if (total < kScoreEvenPagesPerCta * kGrid) {
      const int cap = total / kScoreOthers;
      fd = fd > kEvenShortDeficit ? fd : kEvenShortDeficit;
      fd = fd < cap ? fd : cap;
    }
    const uint32_t a = uint32_t(total) + uint32_t(fd) * kScoreFinishers;
    const int lo = int(a * uint32_t(cta) / uint32_t(kGrid)) - fd * head_finishers_in(0, cta);
    const int hi =
        int(a * uint32_t(cta + 1) / uint32_t(kGrid)) - fd * head_finishers_in(0, cta + 1);
#pragma unroll 1
    for (int b = 0, base = 0; b < kBatch; ++b) {
      const int n = history_pages(kv[b]);
      const int first = lo > base ? lo : base, end = hi < base + n ? hi : base + n;
      if (first < end) {
        w.seg[w.segs] = ScoreSeg{b, first - base, end - first, first - lo};
        // The range's first page that may hold rows written by this call (produce_score's short
        // ranges wait at it).
        const int fr = new_row_page(kv[b]) - (first - base);
        if (fr < end - first && w.fresh == 0x7fffffff)
          w.fresh = (first - lo) + (fr > 0 ? fr : 0);
        ++w.segs;
      }
      base += n;
    }
    w.pages = hi > lo ? hi - lo : 0;
    w.items = w.pages;
    return;
  }
  // Shortest calls (kEarlyScore): the request blocks over the early CTAs only (score_early_index
  // order). Five requests (kFinishersPastPairs), calls above the short-call bound (`interleave`):
  // the request blocks over the whole grid in score_position order, which spreads the finisher CTAs
  // (CTAs 80 .. 139, past the row pairs) evenly over the request blocks instead of concentrating
  // them in the blocks that cover those CTAs (the finishers' deficit: kScoreInterleaveDeficit).
  const bool interleave = kFinishersPastPairs && total > kOthersPages * kScoreOthers;
  const bool early = kEarlyScore && !interleave && total <= kEarlyPagesPerCta * kEarlyCtas;
  // Short calls: the request blocks over the other CTAs only (score_other_index order) and no page
  // on a head-finisher CTA. A finisher reaches SCORE after its finish task, without the pages the
  // others decoded during the front: its range would end about a microsecond after theirs and hold
  // its request's TOPK; the others absorb the pages at once instead.
  const bool others = !early && !interleave && total <= kOthersPages * kScoreOthers;
  if (early && score_early_index(cta) < 0)
    return;
  if (others && score_finisher(cta))
    return;
  const uint32_t spare = uint32_t((early ? kEarlyCtas : others ? kScoreOthers : kGrid) - requests);
  const int v = interleave ? score_position(cta)
                : early    ? score_early_index(cta)
                : others   ? score_other_index(cta)
                           : cta;
  const int deficit = interleave ? kScoreInterleaveDeficit : fd;
  // Finisher positions in [a, b) of the CTA order (none among the others).
  auto fin_in = [&](int a, int b) {
    return others || early ? 0
           : interleave    ? score_finishers_before(b) - score_finishers_before(a)
                           : head_finishers_in(a, b);
  };
#pragma unroll 1
  for (int b = 0, base = 0, k = 0; b < kBatch && total > 0; ++b) {
    const int n = history_pages(kv[b]);
    if (n == 0)
      continue;
    const int c0 = k + int(spare * uint32_t(base) / uint32_t(total)),
              c1 = k + 1 + int(spare * uint32_t(base + n) / uint32_t(total));
    if (v >= c0 && v < c1) {
      const int j = v - c0, m = c1 - c0;
      // Cumulative page counts at block positions j and j + 1 (f = finisher CTAs before the
      // position): with the deficit when every finisher still gets pages (n + nf D >= m D), else
      // only the other CTAs take pages.
      const int nf = fin_in(c0, c1), fj = fin_in(c0, v), mine = fin_in(v, v + 1);
      int lo, hi;
      if (nf == 0 || nf == m) {
        lo = int(uint32_t(n) * uint32_t(j) / uint32_t(m));
        hi = int(uint32_t(n) * uint32_t(j + 1) / uint32_t(m));
      } else if (n + nf * deficit >= m * deficit) {
        const uint32_t a = uint32_t(n + nf * deficit);
        lo = int(a * uint32_t(j) / uint32_t(m)) - deficit * fj;
        hi = int(a * uint32_t(j + 1) / uint32_t(m)) - deficit * (fj + mine);
      } else {
        const int others = m - nf, oj = j - fj;
        lo = int(uint32_t(n) * uint32_t(oj) / uint32_t(others));
        hi = int(uint32_t(n) * uint32_t(oj + 1 - mine) / uint32_t(others));
      }
      if (lo < hi) {
        w.seg[0] = ScoreSeg{b, lo, hi - lo, 0};
        w.segs = 1;
        w.pages = hi - lo;
        w.items = hi - lo;
        const int fr = new_row_page(kv[b]); // pages >= fr may hold rows written by this call
        if (hi > fr)
          w.fresh = fr > lo ? fr - lo : 0;
      }
      return;
    }
    base += n;
    ++k;
  }
}
// score_work_cp4's split on the whole MMA warp (every lane calls it; six to eight requests, the
// calls with CP4 requests and the medium head-sharded calls: the kernel's warp_split): lane b holds
// request b's pages, the request blocks' offsets are prefix sums over the lanes, every block's
// bounds are computed at once (one division chain instead of one per request on a single thread),
// and the lane whose block holds this CTA writes the range. The CTA's KI prefetch and first fill
// follow work_ready, which follows this, and a CP4 call's SCORE is its critical path (each division
// chain on the one cold thread adds its latency to the call's).
__device__ __forceinline__ void score_work_cp4_warp(const int (&kv)[kBatch], int cta, ScoreWork &w,
                                                    uint32_t cp4_mask, int rank, int lane) {
  const bool c4 = lane < kBatch && ((cp4_mask >> lane) & 1u) != 0u;
  int n = 0;
  if (lane < kBatch) {
    n = history_pages(kv[lane]);
    if (c4)
      n = cp4_local_pages(n, rank);
  }
  int incl = n;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, incl, d);
    if (lane >= d)
      incl += v;
  }
  const int total = __shfl_sync(0xffffffffu, incl, 31), base = incl - n;
  const uint32_t has = __ballot_sync(0xffffffffu, n > 0);
  const int k = __popc(has & ((1u << lane) - 1u));
  const uint32_t spare = uint32_t(kGrid - __popc(has));
  int c0 = 0, c1 = 0;
  if (n > 0) {
    c0 = k + int(spare * uint32_t(base) / uint32_t(total));
    c1 = k + 1 + int(spare * uint32_t(base + n) / uint32_t(total));
  }
  if (lane == 0) {
    w.cp4 = 0;
    w.cp4_mask = cp4_mask;
    w.cp4_base = 0;
    w.segs = 0;
    w.pages = 0;
    w.items = 0;
    w.fresh = 0x7fffffff;
  }
  __syncwarp();
  if (n > 0 && cta >= c0 && cta < c1) {
    const int j = cta - c0, m = c1 - c0;
    const int lo = int(uint32_t(n) * uint32_t(j) / uint32_t(m)),
              hi = int(uint32_t(n) * uint32_t(j + 1) / uint32_t(m));
    if (lo < hi) {
      w.seg[0] = ScoreSeg{lane, lo, hi - lo, 0};
      w.segs = 1;
      w.pages = hi - lo;
      w.items = hi - lo;
      w.cp4 = c4 ? 1 : 0;
      const int base = c4 ? cp4_local_base(history_pages(kv[lane]), rank) : 0;
      w.cp4_base = base;
      // The first (local) page that may hold rows written by this call.
      const int nrp = new_row_page(kv[lane]);
      const int fr = c4 ? (nrp > base ? nrp - base : 0) : nrp;
      if (hi > fr)
        w.fresh = fr > lo ? fr - lo : 0;
    }
  }
  __syncwarp();
}
// The segment of range page k, searched forward from segment s (a caller visits its pages in
// increasing order).
__host__ __device__ inline int score_seg_of(const ScoreWork &w, int k, int s) {
  while (s + 1 < w.segs && k >= w.seg[s + 1].local)
    ++s;
  return s;
}

// ---- ATTN: row pairs, one one-row item per selected page ----
// Row R = 8 b + r on the CTA pair (cluster) 2 R, 2 R + 1. Cluster rank k serves the row's slots 8 k
// .. 8 k + 7 (one one-row item per selected page) and merges heads 8 k .. 8 k + 7 of the row's 16
// splits, its own and the peer's through distributed shared memory (no split records, no separate
// COMBINE).
constexpr int kPairSlots = kTopK / 2;
constexpr int kRowPairCtas = 2 * kTokens;
static_assert(kRowPairCtas <= kGrid, "every row's CTA pair fits the grid");
constexpr int kMaxAttnItems = kPairSlots;
__host__ __device__ constexpr int attn_request(int cta) {
  return cta < kRowPairCtas ? cta / (2 * kRows) : -1;
}

// ---- TOPK: one row per CTA (after its SCORE range), on both CTAs of the row's pair (each selects
// the row itself: no hand-off between them) ----
__host__ __device__ constexpr bool is_topk_cta(int cta) { return cta < kRowPairCtas; }
__host__ __device__ constexpr int topk_cta_row(int cta) { return cta / 2; }

// ---- OPROJ: one item (Wo M tile of 128 channels, K half) per CTA 0 .. kOprojItems - 1; the CTA of
// split 1 reduces the tile (split 0's partial records + its own accumulator) and publishes it ----
constexpr int kOprojSplits = 2;
constexpr int kOprojBlocks = kAttnBlocks / kOprojSplits; // 8
constexpr int kOprojItems = kWoTiles * kOprojSplits;     // 96
static_assert(kOprojBlocks <= kMaxItemBlocks && kOprojBlocks % kXqBoxBlocks == 0,
              "OPROJ operands fit the PROJ ones");
__host__ __device__ constexpr ProjItem oproj_item(int cta) {
  return ProjItem{cta / kOprojSplits, cta % kOprojSplits, (cta % kOprojSplits) * kOprojBlocks,
                  kOprojBlocks};
}

// ---- FINAL: one token per CTA pair (cluster) on the last 2 kTokens CTAs; cluster rank h owns
// channels 3072 h .. ----
constexpr int kFinalCtaBase = kGrid - 2 * kTokens;
static_assert(kFinalCtaBase >= 0 && kFinalCtaBase % 2 == 0,
              "every token's FINAL halves form one cluster");
__host__ __device__ constexpr bool is_final_cta(int cta) { return cta >= kFinalCtaBase; }

// ---- shared-memory page ring and scratch ---------------------------------------------------
constexpr int kRingSlots = 4;
constexpr uint32_t kRingBytes = kRingSlots * kSlotBytes; // 128 KB
static_assert(kMaxItemBlocks <= kRingSlots * kBlocksPerSlot, "a PROJ item's weights fit the ring");
// Scratch: the PROJ activation image (K-major SW128, [block][token][128 B]) and its scale atoms.
constexpr uint32_t kActImage = 0;
constexpr uint32_t kActImageBytes = kMaxItemBlocks * kTokens * 128;
constexpr uint32_t kActScale = kActImageBytes;                               // [block][512 B]
constexpr uint32_t kWeightScale = kActScale + kMaxItemBlocks * kSfAtomBytes; // [block][512 B]
constexpr uint32_t kProjScratchBytes = kWeightScale + kMaxItemBlocks * kSfAtomBytes;
// SCORE streams its KI pages through kKiBufs single-page buffers, kKiBufsPerGroup per worker group
// (page k of the CTA's range -> group k % kGroups, buffer k % kKiBufs, refilled by its own group):
// kKiRingBufs in the ring's region (free once PROJ released the slots), kKiSideBufs in the PROJ
// region of the scratch (free once the workers staged the QI tiles). (Four per group: fewer copies
// in flight per SM keep the issue threads' TMA refills from stalling behind a full copy queue,
// which delays the products they also issue.)
constexpr int kKiBufsPerGroup = 4;
constexpr int kKiBufs = kGroups * kKiBufsPerGroup;           // 16
constexpr int kKiRingBufs = int(kRingBytes / kKiPageStride); // 14
constexpr int kKiSideBufs = kKiBufs - kKiRingBufs;           // 2
constexpr uint32_t kKiSide = 0;
constexpr uint32_t kKiSideEnd = kKiSide + kKiSideBufs * kKiPageStride;
static_assert(kKiPageStride % 1024 == 0, "the KI buffers keep the 128B-swizzle alignment");
// SCORE (after PROJ's region and the side KI buffers, so its page table can be staged at the
// entry): the segments' QI tiles [16 rows][128 B] K-major SW128 (rows 8..15 zero), the range's
// physical KI pages, per-warp row maxima.
constexpr uint32_t kScoreN = 16; // MMA N: 8 QI rows, zero-padded (TS form, M = 128)
// (At least where six side buffers would end: the TOPK page table and FINAL's region precede
// SCORE's scratch.)
constexpr uint32_t kScoreScratchFloor = 6 * kKiPageStride;
constexpr uint32_t kQiTile = kProjScratchBytes > kKiSideEnd
                                 ? (kProjScratchBytes > kScoreScratchFloor ? kProjScratchBytes
                                                                           : kScoreScratchFloor)
                                 : (kKiSideEnd > kScoreScratchFloor ? kKiSideEnd
                                                                    : kScoreScratchFloor);
constexpr uint32_t kQiTileBytes = kScoreN * 128;
constexpr uint32_t kScorePages = kQiTile + kBatch * kQiTileBytes; // int [kMaxScorePagesPerCta]
constexpr uint32_t kScoreMaxima =
    (kScorePages + kMaxScorePagesPerCta * 4 + 15) / 16 * 16; // f32 [2][4][4][8]
constexpr uint32_t kScoreMaximaCols = 32;                    // per-warp column maxima of one page
constexpr uint32_t kScoreScratchEnd =
    kScoreMaxima + 2 * kGroups * kGroupWarps * kScoreMaximaCols * 4;
// A CP4 range stages one four-head QI tile (32 rows) where the per-segment tiles lie.
static_assert(kBatch * kQiTileBytes >= 2 * kQiTileBytes, "the four-head QI tile fits");
// ATTN (after SCORE, from offset 0): a 16 KB base region (attn::kQTile; the TopK scratch and the
// row's Q block at attn::kQRow lie in it), then the group items' four V images (16 KB each), P
// images (2 KB each) and partials (512 B each); then OPROJ's Wo scale atoms (loaded while ATTN
// runs, after its region).
constexpr uint32_t kAttnScratchBytes =
    16384 + 4 * (16384 + 2048 + 512) + kMaxItemBlocks * kSfAtomBytes;
constexpr uint32_t kScratchBytes =
    kScoreScratchEnd > kAttnScratchBytes ? kScoreScratchEnd : kAttnScratchBytes;
constexpr uint32_t kDynamicSmem = kRingBytes + kScratchBytes;
constexpr uint32_t kDynamicSmemAlloc = kDynamicSmem + 1024; // slack to 1024-align the ring
static_assert(kDynamicSmemAlloc + 4096 <= 232448, "dynamic plus static shared memory fits");
static_assert(kActImageBytes % 1024 == 0, "every operand image keeps 1024-byte alignment");

// ---- tensor memory (one allocation of 512 columns per CTA) -------------------------------------
constexpr uint32_t kTmemCols = 512;
// PROJ / OPROJ: scale columns, then one accumulator (kTokens columns) per issuing part (one ring
// slot of weight blocks each; the epilogue adds the parts in part order).
constexpr uint32_t kTmemProjSfa = 0; // 4 columns per K128 block
constexpr uint32_t kTmemProjSfb = kTmemProjSfa + 4 * kMaxItemBlocks;
constexpr uint32_t kTmemProjAcc =
    kTmemProjSfb + 4 * kMaxItemBlocks; // part j at kTmemProjAcc + kTmemProjPart j
constexpr uint32_t kTmemProjPart = 64;
constexpr int kMaxProjParts = kMaxItemBlocks / kBlocksPerSlot; // 4
// OPROJ: part 0's accumulator (kTokens columns at kTmemProjAcc; the other parts' after the operand,
// oproj::part_col) and the Wo half-tile as the tensor-memory A operand (lane = weight row, 32
// columns of four K-consecutive E4M3 values per K128 block), staged from the ring after the CTA's
// ATTN.
constexpr uint32_t kTmemOprojA = kTmemProjAcc + kTmemProjPart;
static_assert(kTmemOprojA + 32 * kMaxItemBlocks <= kTmemCols,
              "OPROJ's tensor-memory A operand fits");
// PROJ in TS form: worker group j stages the item's weight slot j into tensor memory as it lands
// (the A operand in OPROJ's Wo layout: lane = weight row, 32 columns per K128 block) and releases
// the slot; a part's products read A from tensor memory. In SS form an M128 x N = T block-scaled
// product reads 4 KB of weights per K32 step from shared memory beside 1 KB of activation; the TS
// products of OPROJ's identical shapes complete in about half the time after their operands land
// (the QI items' products sit on the indexer's critical path: activation -> accumulator ->
// PartReady -> QI -> SCORE). The parts' accumulators are packed (kTmemProjAccStride columns each)
// below A: four parts of one slot each up to 48 tokens (three to six requests); with more tokens
// four accumulators leave no room for A, so seven and eight requests run two parts of two slots
// each (as OPROJ's products at those token counts).
constexpr int kProjTsParts = kTokens <= 48 ? 4 : 2;
constexpr uint32_t kTmemProjAccStride = uint32_t((kTokens + 15) / 16 * 16);
constexpr uint32_t kTmemProjA = 256;
static_assert(kTmemProjAcc + kProjTsParts * kTmemProjAccStride <= kTmemProjA &&
                  kTmemProjA + 32 * kMaxItemBlocks <= kTmemCols,
              "PROJ's packed accumulators and its tensor-memory A operand fit");
static_assert(kTokens <= int(kTmemProjPart) &&
                  kTmemProjAcc + kMaxProjParts * kTmemProjPart <= kTmemCols,
              "PROJ tensor memory fits");
// SCORE: per worker group two operand slots (128 keys x 128 E4M3 dims = 32 columns each: page n + 1
// is decoded during page n's product) and two accumulators (kScoreN columns), after PROJ's columns.
constexpr uint32_t kTmemAttn =
    0; // ATTN: S, then O, of one item (128 columns; after PROJ, before OPROJ)
constexpr int kScoreStages = 2; // TMEM operand / accumulator stages per worker group
constexpr uint32_t kTmemScoreA = 128;
constexpr uint32_t kTmemScoreAcc =
    kTmemScoreA + kGroups * kScoreStages * 32; // [group][stage] accumulators
// (SCORE's columns overlap PROJ's accumulators: SCORE starts after the CTA's PROJ partials were
// read.)
static_assert(kTmemScoreAcc + kGroups * kScoreStages * kScoreN <= kTmemCols,
              "SCORE tensor memory fits");
// A CP4 range (its own copy of the SCORE loops): accumulators of 32 columns (N = 32: 4 heads x 8
// rows), operands from column 0 (a CTA's range is CP4 or head-sharded: the two layouts never meet
// in one call).
constexpr uint32_t kTmemScoreACp4 = 0;
constexpr uint32_t kScoreAccColsCp4 = 32;
constexpr uint32_t kTmemScoreAccCp4 = kTmemScoreACp4 + kGroups * kScoreStages * 32;
static_assert(kTmemScoreAccCp4 + kGroups * kScoreStages * kScoreAccColsCp4 <= kTmemCols,
              "CP4 SCORE tensor memory fits");
// The SCORE operand / accumulator layout of the head-sharded (false) and the CP4 (true) loops.
template <bool kCp4> struct ScoreTmem {
  static constexpr uint32_t kA = kCp4 ? kTmemScoreACp4 : kTmemScoreA;
  static constexpr uint32_t kAcc = kCp4 ? kTmemScoreAccCp4 : kTmemScoreAcc;
  static constexpr uint32_t kCols = kCp4 ? kScoreAccColsCp4 : kScoreN;
};

// ---- OPROJ in two passes: a call whose requests split into short and long ones (a long request:
// more than kLatePages visible pages, so its SCORE and TOPK - CP4 or a long head-sharded range -
// end microseconds after the short ones') reduces and publishes the short requests' tokens (8-token
// chunk b = request b) as soon as their rows are merged (pass 0), so that their mailbox transfers
// overlap the long requests' TOPK and ATTN, and the long requests' tokens after (pass 1). Every CTA
// derives the mask from this call's lengths; 0 (one pass) when no request or every request is long.
constexpr int kLatePages = 2048; // (256K tokens: such a request's TOPK ends about two pass-0
                                 // durations after a short one's)
__host__ __device__ inline uint32_t oproj_late_requests(const int (&kv)[kBatch]) {
  uint32_t m = 0u;
#pragma unroll 1
  for (int b = 0; b < kBatch; ++b)
    m |= visible_pages(kv[b], kRows - 1) > kLatePages ? 1u << b : 0u;
  return m == (1u << kBatch) - 1u ? 0u : m;
}
// The passes of an OPROJ CTA: the call's (late), except on a long request's row-pair CTAs, which
// reach OPROJ only after their own rows' merge, when every row is merged: one pass over every chunk
// (0). The two CTAs of a cluster (one row pair, or two CTAs without ATTN rows) always agree, so the
// split partials they exchange belong to the same passes.
__host__ __device__ inline uint32_t oproj_passes_late(uint32_t late, int request) {
  return request >= 0 && ((late >> request) & 1u) != 0u ? 0u : late;
}
// Three and four requests: the second pass of a two-pass item whose call has one long request reads
// that request's rows from output records (arena::kOutRec, written by its rows' merge next to
// o_out; oproj::gather_out on the item's worker threads once its first pass is published) instead
// of the OReady hop and the O-image TMA after the long rows' merge: each record carries its own
// completeness, so the long rows' outputs reach the products one L2 round trip after their merge
// (16 KB of records per K split). One-pass items, first passes and second passes of several long
// requests (their records would be gathered in several rounds) keep the OReady counters and the
// O-image TMA.
constexpr bool kLateOutRecords = kBatch <= 4;
// SCORE's QI fold (score::stage_qi_fold) at three to seven requests, whose short calls (and the
// short requests of mixed calls) have ranges that fold. Eight requests leave the fold's code out
// and keep the QI finishers' records for every range (and, on a context without peer mappings, the
// finishers' discard of the QI partials, proj::drop_partials).
constexpr bool kQiFold = kBatch <= 7;
// (late: a two-pass call's long requests, not 0.)
__host__ __device__ inline bool late_out_records(uint32_t late) {
  return kLateOutRecords && (late & (late - 1u)) == 0u;
}
// The OPROJ item of a CTA in this call (-1: none). Item i (tile i / 2, K split i % 2) runs on CTA
// i, except in a two-pass call: the clusters of a long request's row pairs (their CTAs reach OPROJ
// late) hand their items, in order, to the clusters that have neither ATTN rows nor OPROJ items
// (clusters kSpareCluster0 .., in order), as far as there are such clusters. A long request's row
// pairs are the 8 clusters 8 b .. 8 b + 7; those with items are the requests b < kOprojItems / 16.
constexpr int kSpareCluster0 = (kRowPairCtas > kOprojItems ? kRowPairCtas : kOprojItems) / 2;
constexpr int kSpareClusters = kGrid / 2 - kSpareCluster0;
static_assert(kOprojItems % 16 == 0, "the OPROJ clusters are whole requests' row pairs");
__host__ __device__ inline int oproj_item_of(int cta, uint32_t late) {
  constexpr uint32_t kItemRequests =
      (1u << (kOprojItems / 16)) - 1u; // requests whose row pairs hold OPROJ items
  const uint32_t moved = late & kItemRequests;
  if (late == 0u || moved == 0u)
    return cta < kOprojItems ? cta : -1;
  const int cl = cta / 2;
  if (cl < kOprojItems / 2) {
    const int b = cl / kRows;
    if (((moved >> b) & 1u) == 0u)
      return cta;
    int rank = cl % kRows; // the cluster's rank among the moved ones (request order, then row)
#pragma unroll 1
    for (int r = 0; r < b; ++r)
      rank += int((moved >> r) & 1u) * kRows;
    return rank < kSpareClusters ? -1 : cta;
  }
  if (cl >= kSpareCluster0) {
    const int s = cl - kSpareCluster0, k = s / kRows; // the k-th moved request's cluster s % 8
    int n = 0;
#pragma unroll 1
    for (int b = 0; b < kOprojItems / 16; ++b) {
      if (((moved >> b) & 1u) == 0u)
        continue;
      if (n == k)
        return 2 * (kRows * b + s % kRows) + (cta & 1);
      ++n;
    }
  }
  return -1;
}

// ---- arena (rank-private, zero-initialized once) ------------------------------
namespace arena {
constexpr size_t kLine = 128;
constexpr size_t kCounters = 0; // u64 counters, one per 128-byte line
constexpr int kCntQiReady = 0;
constexpr int kCntKiReady = 1;
constexpr int kCntKvReady = 2;
constexpr int kCntQReady = 3;
constexpr int kCntOReady = 5;
constexpr int kCntOprojDone = 6;
// The activation of NORM slice s (K blocks kNormSliceBlocks s ..) is published: one release arrival
// per token's NORM CTA of the slice (kTokens per call). A PROJ item waits only for the slices that
// hold its K blocks: the slices' releases and the producers' polls spread over kNormSlices lines
// instead of one line taking every NORM CTA's red and every producer's poll.
constexpr int kCntXqReady0 = 32;
// OReady per OPROJ K split (heads 8 s .. 8 s + 7 are merged by the rank-s CTA of every row pair:
// kTokens arrivals each, on kCntOReady for split 0 and kCntOReady1 for split 1).
constexpr int kCntOReady1 = 28;
// Two-pass OPROJ (oproj_late_requests): the short requests' rows are merged (pass 0's OReady per K
// split; the long requests' rows arrive at the entry) and every OPROJ CTA has published pass 0
// (OprojDone0, kOprojItems relaxed arrivals per call).
constexpr int kCntOReadyEarly0 = 29;
constexpr int kCntOReadyEarly1 = 30;
constexpr int kCntOprojDone0 = 31;
// PROJ partials of head slot h complete: one release arrival per K split of the head (6 or 12 per
// call).
constexpr int kCntPartReady0 = 8;
constexpr int kCounterLines = 64;
static_assert(kCntPartReady0 + kHeadSlots <= kCounterLines, "one counter line per head slot");
// Request b's QReady on line kCntQReadyReq0 + b (four and six to eight requests): kRows Q-pair
// finisher releases per call, acquired by the row pairs before they read the row's Q block from
// q_out. With three and five requests the row pairs poll the Q records (kQRec) instead and these
// lines get no arrivals; the static_asserts below keep the other counters out of them.
constexpr int kCntQReadyReq0 = 48;
static_assert(kCntPartReady0 + kHeadSlots <= kCntOReady1 && kCntOReady1 < kCntQReadyReq0,
              "OReady1 has its own line");
static_assert(kCntOReady1 < kCntOReadyEarly0 && kCntOprojDone0 < kCntQReadyReq0,
              "the two-pass OPROJ counters have their own lines");
static_assert(kCntPartReady0 + kHeadSlots <= kCntQReadyReq0 &&
                  kCntQReadyReq0 + kBatch <= kCounterLines,
              "one counter line per request");
static_assert(kCntOprojDone0 < kCntXqReady0 && kCntXqReady0 + kNormSlices <= kCntQReadyReq0,
              "one counter line per NORM slice");
constexpr size_t kEpochs = kCounters + kCounterLines * kLine; // u64 per CTA
// The activation image, e4m3 [kTokens][6144]: on a context without peer mappings the host API
// places it here (KernelInstance::offsets).
constexpr size_t kXq = (kEpochs + size_t(kGrid) * 8 + 127) / 128 * 128;
// QI records: 16 B {dims 8m .. 8m + 7 of one token (E4M3), 0, epoch tag} per (token, m), written
// by the QI finisher and polled by SCORE (single-copy atomic .b128: data and tag together).
constexpr size_t kQiRec = (kXq + size_t(kTokens) * kHidden + 127) / 128 * 128;
constexpr size_t kQiRecBytes = size_t(kTokens) * (kHeadDim / 8) * 16;
// Q records: the same 16 B format per (token, head, m), written by the Q finishers, polled by ATTN.
constexpr size_t kQRec = kQiRec + kQiRecBytes;
constexpr size_t kQRecBytes = size_t(kTokens) * kHeads * (kHeadDim / 8) * 16;
// Page scores as 8 B records {fp32, epoch} [kTokens rows][8192 pages], written by SCORE, polled by
// TOPK.
constexpr size_t kScoreRec = (kQRec + kQRecBytes + 127) / 128 * 128;
constexpr size_t kScoreRecBytes = size_t(kTokens) * kMaxPages * 8;
// PROJ partials as FP32 [head slot][K split][token][row] (untagged): each split CTA releases its
// head's partial counter after storing them; the head finishers acquire it, then read every partial
// once.
constexpr size_t kPartRec = (kScoreRec + kScoreRecBytes + 127) / 128 * 128;
constexpr size_t kPartRecBytes = size_t(kHeadSlots) * kMaxSplits * kTokens * kTileM * 4;
// The activation's UE8M0 scales as one 128x4 atom per K128 block (rows = tokens), written by the
// NORM CTAs and bulk-copied by PROJ next to the activation image (arena kXq, read by TMA).
constexpr size_t kXqAtoms = (kPartRec + kPartRecBytes + 127) / 128 * 128;
constexpr size_t kXqAtomsBytes = size_t(kHiddenBlocks) * kSfAtomBytes;
// The attention output as tagged records for OPROJ: per (row, head) 16 records {E4M3 dims 8 r .. 8
// r + 7 (two words), the UE8M0 scale code of their K32 group, epoch tag}, written by the row-pair
// merge next to o_out / o_sf_out and polled by the OPROJ CTAs (each record carries its own
// completeness: no OReady release / acquire, no O-image TMA).
constexpr size_t kOutRec = (kXqAtoms + kXqAtomsBytes + 127) / 128 * 128;
constexpr size_t kOutRecBytes = size_t(kTokens) * kHeads * 16 * 16;
constexpr size_t kBytes = (kOutRec + kOutRecBytes + 4095) / 4096 * 4096;
} // namespace arena

} // namespace mega_attention_b3_8::MEGA_ATTENTION_NS
