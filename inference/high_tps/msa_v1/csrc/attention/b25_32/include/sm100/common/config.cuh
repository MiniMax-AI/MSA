/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// Request-count-dependent geometry, arena layout and static work schedule of the MiniMax-M3.1 TP4
// decode Attention tensor-core OPs (17 to 32 requests per call).
//
// The kernel is a persistent 148-CTA grid. Every CTA runs a fixed chain of OPs (NORM -> PROJ ->
// QKFIN -> SCORE -> TOPK -> ATTN -> COMBINE -> OPROJ -> FINAL, each gated by its role). The producer
// warp streams weight blocks and cache pages into a shared-memory ring, the issue warp drives the
// tensor cores (tcgen05, accumulators in tensor memory) and four worker groups convert, stage and
// reduce. All sides enumerate the same item sequence through the pure functions below.
//
// The 8 B rows exceed the grid from B = 19 on: rows 0 .. kGrid - 1 ("primary") run on CTA r as at B <= 16; row
// kGrid + o ("overflow", o < kOverflowRows) is the second row of CTA o (its owner): its Q heads, TOPK, 16 split slots
// and merge all run there, after the primary row's.
#pragma once

#include "params.cuh"

// Each translation unit instantiates the kernel for one request count: ATTENTION_BATCH selects
// the role table and the arena layout; the code lives in namespace attention_b25_32::batch<N>.
#ifndef ATTENTION_BATCH
#error "define ATTENTION_BATCH (requests per call) before including the Attention instance"
#endif
#define ATTENTION_NS_CAT2(a, b) a##b
#define ATTENTION_NS_CAT(a, b) ATTENTION_NS_CAT2(a, b)
#define ATTENTION_NS ATTENTION_NS_CAT(batch, ATTENTION_BATCH)

namespace attention_b25_32::ATTENTION_NS {

// ---- requests and tokens ---------------------------------------------------------
// One request has 8 physical rows (Q <= 8 valid tokens at the tail); request b owns rows 8 b .. 8 b + 7.
constexpr int kBatch = ATTENTION_BATCH;
static_assert(kBatch >= 17 && kBatch <= 32, "this tree serves 17 to 32 requests per call");
constexpr int kRows = 8;
constexpr int kTokens = kRows * kBatch;  // 136 .. 256: the N of every projection MMA
static_assert(kTokens <= mailbox::kMtTokens, "the multi-token mailbox holds every token");
// Primary rows (one per CTA) and overflow rows (rows kGrid .. kTokens - 1, owner CTA = row - kGrid).
constexpr int kPrimaryRows = kTokens < kGrid ? kTokens : kGrid;  // 136 .. 148
constexpr int kOverflowRows = kTokens - kPrimaryRows;          // 0 .. 108
static_assert(kOverflowRows <= kPrimaryRows, "an owner CTA holds one overflow row");

// ---- NORM: one CTA per token, on the last kNormCtas CTAs (two tokens per CTA once the tokens exceed the grid:
// CTA c takes tokens c - kNormCtaBase and c - kNormCtaBase + kNormCtas). The token's K32 groups are quantized by four
// worker threads each, in kNormPasses passes over the 512 workers.
constexpr int kNormCtas = kPrimaryRows;
constexpr int kNormCtaBase = kGrid - kNormCtas;
constexpr int kNormSliceK = kHidden;  // one slice: the whole token
constexpr int kNormGroupsPerPass = kWorkerThreads / 4;  // 128 K32 groups (4 threads x 8 values each)
constexpr int kNormPasses = (kNormSliceK / 32 + kNormGroupsPerPass - 1) / kNormGroupsPerPass;  // 2
__host__ __device__ constexpr int norm_tokens(int cta) {
  return cta < kNormCtaBase ? 0 : (cta - kNormCtaBase + kNormCtas < kTokens ? 2 : 1);
}

// ---- PROJ: one item (head tile, K split) per CTA 0 .. kProjItems - 1 ----------------------------
// The QI / KI tiles of the indexer critical path come first, then the 16 Q heads, K and V: one tile per item in 6 K
// splits of 8 K128 blocks. The weight blocks fill the ring (4 slots x 2 blocks); the activation (one K128 block of
// every token, kTokens x 128 B, up to 32 KB) streams block by block through kActBufs scratch buffers.
// The QI / KI tiles run in 12 K splits of 4 blocks: their items finish (and their partials land) well ahead of the
// 8-block items, so the QI records (which gate SCORE's start) and the KI rows are finished early and the finishers'
// second heads (K / V) start as soon as their own partials land.
constexpr int kIdxSplits = 12, kIdxBlocks = kHiddenBlocks / kIdxSplits;  // 4
constexpr int kQSplits = 6, kQBlocks = kHiddenBlocks / kQSplits;          // 8
constexpr int kKvSplits = kQSplits;                                       // K and V as the Q heads
constexpr int kIdxItems = 2 * kIdxSplits;                                 // 24
constexpr int kQItems = (kHeads + 2) * kQSplits;                          // 108: Q heads 0..15, K (16), V (17)
constexpr int kProjItems = kIdxItems + kQItems;                           // 132
constexpr int kMaxSplits = kIdxSplits;
constexpr int kItemBlocks = kQBlocks;  // K blocks of the largest item (the scratch and tensor-memory layouts)
static_assert(kIdxBlocks * kIdxSplits == kHiddenBlocks && kIdxBlocks <= kItemBlocks && kQBlocks == kItemBlocks,
              "the items cover K; the 8-block items are the largest");
static_assert(kQSplits <= kMaxSplits, "the partials hold every split");
static_assert(kHeadK == kHeads && kHeadV == kHeads + 1, "K and V follow the Q heads");
static_assert(kProjItems <= kGrid, "one PROJ item per CTA");
struct ProjItem {
  // weight rows 128 head .., K blocks block0 .. block0 + blocks - 1
  int head, split, block0, blocks;
};
__host__ __device__ constexpr bool has_proj_item(int cta) { return cta < kProjItems; }
__host__ __device__ constexpr ProjItem proj_item(int cta) {
  return cta < kIdxItems
             ? ProjItem{kHeadQi + cta / kIdxSplits, cta % kIdxSplits, (cta % kIdxSplits) * kIdxBlocks, kIdxBlocks}
             : ProjItem{(cta - kIdxItems) / kQSplits, (cta - kIdxItems) % kQSplits,
                        ((cta - kIdxItems) % kQSplits) * kQBlocks, kQBlocks};
}
// Ring items of an item: one per K128 block (the block's activation of every token; the weights stream through the
// scratch, see kWImage).
__host__ __device__ constexpr int proj_slots(const ProjItem &it) { return it.blocks; }
__host__ __device__ constexpr int head_splits(int head) { return head < kHeadQi ? kQSplits : kIdxSplits; }
// The activation's UE8M0 scale atoms: one 128x4 atom per (K128 block, 128-token tile).
constexpr int kTokenTiles = (kTokens + kTileM - 1) / kTileM;  // 2
constexpr uint32_t kActBlockAtomBytes = uint32_t(kTokenTiles) * kSfAtomBytes;  // per K128 block

// ---- head finishers -------------------------------------------------------------------------------
// The Q heads: every row CTA finishes the 16 Q heads of its own primary row's token (warp w: head w) into its Q stash,
// the Q tile its ATTN reads, and an owner CTA its overflow row's token into a second stash (after its PROJ item, while
// the QI records it stages for SCORE are on their way).
// The indexer and cache heads: two CTAs per group of kFinGroupRequests requests (the 32 tokens of requests 4 j ..
// 4 j + 3; the last group may hold fewer) on the CTAs past the PROJ items: CTA kIdxFinishBase + 2 j + h finishes the
// group's tokens 2 w + h (warp w, one token each) in three phases: QI first (SCORE waits for the QI records: one token
// per warp, its 12 split partials in one round trip), then K and V (every row's local page waits for them), then KI.
constexpr int kFinGroupRequests = 4;
constexpr int kFinGroupTokens = kFinGroupRequests * kRows;                          // 32
constexpr int kFinGroups = (kBatch + kFinGroupRequests - 1) / kFinGroupRequests;  // 5 .. 8
constexpr int kFinCtasPerGroup = 2;
constexpr int kIdxFinishBase = kProjItems;
constexpr int kIdxFinishers = kFinCtasPerGroup * kFinGroups;
static_assert(kIdxFinishBase + kIdxFinishers <= kPrimaryRows, "the finisher CTAs are row CTAs past the PROJ items");
static_assert(kFinCtasPerGroup * kWorkerWarps == kFinGroupTokens, "one token per finisher warp");
struct FinishTask {
  int half, nh, group;  // nh = 0: no task; half: the group's tokens 2 w + half
};
__host__ __device__ constexpr FinishTask finish_task(int cta) {
  return cta >= kIdxFinishBase && cta < kIdxFinishBase + kIdxFinishers
             ? FinishTask{(cta - kIdxFinishBase) % kFinCtasPerGroup, 4, (cta - kIdxFinishBase) / kFinCtasPerGroup}
             : FinishTask{0, 0, 0};
}
// Tokens of a task's group: 32, or fewer for the last group.
__host__ __device__ constexpr int group_tokens(int group) {
  return kTokens - kFinGroupTokens * group < kFinGroupTokens ? kTokens - kFinGroupTokens * group : kFinGroupTokens;
}
// Arrivals per call on the cache-row counters: one per finisher CTA after its KI rows, one after its K and V rows.
constexpr int kKiReadyArrivals = kIdxFinishers;
constexpr int kKvReadyArrivals = kIdxFinishers;

// ---- SCORE: history pages 0 .. P_b - 2 of every request with P_b > 16 pages, streamed page by page through the KI
// buffers. Request blocks: every such request owns a contiguous block of CTAs (one, plus its share of the others in
// proportion to its pages) and splits its pages evenly over them, so a CTA's range lies inside one request; with equal
// lengths the blocks differ by one CTA, and the requests of the larger blocks finish early (their TOPK and ATTN
// overlap the others' streams). Balanced ranges: the CTAs split the concatenated history pages (a range meets at
// most two requests: two segments, streamed as one sequence) in proportion to their start (the row CTAs start late,
// the finisher CTAs (also row CTAs) later still, and take correspondingly fewer pages, see score_cut). Balanced
// ranges are used when every scored request holds more than one CTA's share and either the request blocks would
// leave a long request more than kBlockSlack above the even share, or the ranges are short (start skew dominates).
__host__ __device__ inline int history_pages(int kv) {
  const int pages = (kv + kPage - 1) / kPage;
  return pages > kTopK ? pages - 1 : 0;
}
// First page that may hold rows written by this call, and the pages row r of a request can see.
__host__ __device__ inline int new_row_page(int kv) { return (kv - kRows) / kPage; }
__host__ __device__ inline int visible_pages(int kv, int r) { return (kv - kRows + r) / kPage + 1; }
// A request's block has more than (kGrid - kBatch) * pages / total CTAs, so its CTAs hold fewer than
// total / (kGrid - kBatch) pages each (the balanced ranges hold at most score_share(total) pages).
constexpr int kMaxScorePagesPerCta = (kBatch * (kMaxPages - 1) + kGrid - kBatch - 1) / (kGrid - kBatch);
struct ScoreSeg {
  int request, first, count, local;  // pages first .. first + count - 1 of request; local = offset in the CTA range
};
constexpr int kMaxScoreSegs = 2;  // a CTA's SCORE range meets at most two requests (score_work)
struct ScoreWork {
  int segs, pages, items;
  ScoreSeg seg[kMaxScoreSegs];
};
// The CTAs that start SCORE late: the row CTAs by about kRowDelayPages pages' time, the finisher CTAs (QI, K and V, KI
// of 16 tokens) by about kFinDelayPages; the CTAs past the rows start at once. Balanced ranges give CTA c the share max(0, X - d(c)) with X chosen so the shares cover every
// page: a piecewise-linear split (the finishers take none while X < kFinDelayPages, the row CTAs none while X <
// kRowDelayPages).
// (Measured with QI / KI, then K / V of 32 tokens and the own row's Q heads ahead of SCORE: the finishers started 6 ..
// 10 us after the row CTAs, about 30 .. 50 pages of a CTA's HBM-bound stream at ~0.2 us per page.)
// Non-mega: every SCORE CTA starts at the FIN stage's completion (the FIN stage finishes every head of the call), so
// no CTA starts late: no start delays (balanced ranges split the pages evenly).
constexpr int kRowDelayPages = 0;
constexpr int kFinDelayPages = 0;
constexpr int kBlockDelayPages = 0;  // request blocks (block_cut)
static_assert(kFinDelayPages >= kRowDelayPages, "the finishers start after the row CTAs");
constexpr int kQFinishBase = kIdxFinishBase, kQFinishers = kIdxFinishers;
__host__ __device__ constexpr int q_finishers_below(int cta) {
  return cta < kQFinishBase ? 0 : (cta < kQFinishBase + kQFinishers ? cta - kQFinishBase : kQFinishers);
}
// The three start classes: the finishers (a subset of the row CTAs), the other row CTAs and the CTAs past the rows.
constexpr int64_t kSplitFins = kQFinishers, kSplitRows = kPrimaryRows - kQFinishers, kSplitFree = kGrid - kPrimaryRows;
static_assert(kSplitRows > 0 && kSplitFree >= 0, "the classes partition the grid");
constexpr int64_t kDelaySum = int64_t(kRowDelayPages) * kSplitRows + int64_t(kFinDelayPages) * kSplitFins;
// X = num / den for a total of `total` history pages.
struct ScoreX {
  int64_t num, den;
};
__host__ __device__ inline ScoreX score_x(int total) {
  constexpr int64_t kDr = kRowDelayPages, kDf = kFinDelayPages;
  if (int64_t(total) >= kSplitFree * kDf + kSplitRows * (kDf - kDr)) return ScoreX{int64_t(total) + kDelaySum, kGrid};
  if (kSplitFree == 0 || int64_t(total) >= kSplitFree * kDr)
    return ScoreX{int64_t(total) + kSplitRows * kDr, kSplitFree + kSplitRows};
  return ScoreX{int64_t(total), kSplitFree};
}
// First page of CTA c's balanced range (non-decreasing in c; 0 at c = 0, total at c = kGrid).
__host__ __device__ inline int score_cut(int cta, int total) {
  const ScoreX x = score_x(total);
  const int64_t fins = q_finishers_below(cta), rows = (cta < kPrimaryRows ? cta : kPrimaryRows) - fins,
                free = cta - (cta < kPrimaryRows ? cta : kPrimaryRows);
  const int64_t row_share = x.num - int64_t(kRowDelayPages) * x.den, fin_share = x.num - int64_t(kFinDelayPages) * x.den;
  return int((free * x.num + rows * (row_share > 0 ? row_share : 0) + fins * (fin_share > 0 ? fin_share : 0)) / x.den);
}
// Request blocks: the first page of the block's j-th CTA (block of m CTAs from c0, n pages); the late CTAs of the
// block (finishers) take kBlockDelayPages pages fewer while the request's pages allow it (a block's late CTAs start
// with its other CTAs' first pages in flight: a smaller offset than the balanced split's).
__host__ __device__ inline int block_cut(int n, int m, int c0, int j) {
  constexpr int64_t kD = kBlockDelayPages;
  const int q0 = q_finishers_below(c0), qb = q_finishers_below(c0 + m) - q0, qj = q_finishers_below(c0 + j) - q0;
  if (qb > 0 && qb < m && int64_t(n) >= kD * (m - qb) &&
      (int64_t(n) + kD * qb + m - 1) / m < int64_t(kMaxScorePagesPerCta))
    return int((int64_t(j) * (int64_t(n) + kD * qb) - int64_t(m) * kD * qj) / m);
  return int(int64_t(n) * j / m);
}
// An upper bound of the balanced ranges' length.
__host__ __device__ inline int score_share(int total) {
  const ScoreX x = score_x(total);
  return int((x.num + x.den - 1) / x.den) + 1;
}
// 32-bit forms of score_x / score_cut / block_cut / score_share for score_work: every intermediate stays below 2^31
// (at most kGrid times the pages plus the delay sum), so they give the 64-bit forms' values without 64-bit divisions
// (a called routine of cold code at the head of every call).
static_assert(int64_t(kGrid) * (int64_t(kBatch) * (kMaxPages - 1) + kDelaySum + kGrid) < (int64_t(1) << 31),
              "the SCORE split fits 32-bit arithmetic");
__device__ __forceinline__ void score_x32(int total, int &num, int &den) {
  constexpr int kDr = kRowDelayPages, kDf = kFinDelayPages, kFree = int(kSplitFree), kRowsC = int(kSplitRows);
  if (total >= kFree * kDf + kRowsC * (kDf - kDr)) {
    num = total + int(kDelaySum);
    den = kGrid;
  } else if (kFree == 0 || total >= kFree * kDr) {
    num = total + kRowsC * kDr;
    den = kFree + kRowsC;
  } else {
    num = total;
    den = kFree;
  }
}
__device__ __forceinline__ int score_cut32(int cta, int num, int den) {
  const int fins = q_finishers_below(cta), rows = (cta < kPrimaryRows ? cta : kPrimaryRows) - fins,
            free = cta - (cta < kPrimaryRows ? cta : kPrimaryRows);
  const int row_share = num - kRowDelayPages * den, fin_share = num - kFinDelayPages * den;
  return (free * num + rows * (row_share > 0 ? row_share : 0) + fins * (fin_share > 0 ? fin_share : 0)) / den;
}
__device__ __forceinline__ int block_cut32(int n, int m, int c0, int j) {
  constexpr int kD = kBlockDelayPages;
  const int q0 = q_finishers_below(c0), qb = q_finishers_below(c0 + m) - q0, qj = q_finishers_below(c0 + j) - q0;
  if (qb > 0 && qb < m && n >= kD * (m - qb) && (n + kD * qb + m - 1) / m < kMaxScorePagesPerCta)
    return (j * (n + kD * qb) - m * kD * qj) / m;
  return n * j / m;
}
// Equal-length requests: the smallest request block holds 1 + (kGrid - kBatch) / kBatch CTAs (pages / that each)
// against kBatch / kGrid of the pages for an even share. 1000 x the ratio, and the policy's limits.
constexpr int kBlockExcessPermille = 1000 * kGrid / (kBatch * (1 + (kGrid - kBatch) / kBatch));
constexpr int kBlockSlackPermille = 1020;
constexpr int kShortRangePages = 48;
// Long ranges (at least kLongRangePages pages per CTA): balanced, so no request's block streams alone at the end.
constexpr int kLongRangePages = 256;
constexpr bool kAlwaysBalanced = kBlockExcessPermille > kBlockSlackPermille;
// Out of line (one call per CTA and call, by the issue warp): its index arithmetic stays out of the kernel's register
// allocation. Its request loops are rolled and its arithmetic is 32-bit (score_x32 ..): the function runs once per
// call, and fully unrolled over the requests (with a 64-bit division per request) it was about 1900 instructions of code
// fetched every call.
__device__ __noinline__ void score_work(const int *kv, int cta, ScoreWork *out) {
  int total = 0, requests = 0, fewest = 0x7fffffff;
#pragma unroll 1
  for (int b = 0; b < kBatch; ++b) {
    const int n = history_pages(kv[b]);
    total += n;
    requests += n > 0 ? 1 : 0;
    if (n > 0 && n < fewest) fewest = n;
  }
  ScoreWork w{0, 0, 0, {}};
  int num = 0, den = 1;
  score_x32(total, num, den);
  // Balanced ranges: every scored request exceeds a range by at least two pages, so a range meets at most two.
  if (total > 0 && fewest >= (num + den - 1) / den + 1 + 2 &&
      (kAlwaysBalanced || total <= kShortRangePages * kGrid || total >= kLongRangePages * kGrid)) {
    const int lo = score_cut32(cta, num, den), hi = score_cut32(cta + 1, num, den);
#pragma unroll 1
    for (int b = 0, base = 0; b < kBatch; ++b) {
      const int n = history_pages(kv[b]);
      const int s0 = lo > base ? lo : base, s1 = hi < base + n ? hi : base + n;
      if (s0 < s1) {  // constant indices: the work stays in registers
        if (w.segs == 0)
          w.seg[0] = ScoreSeg{b, s0 - base, s1 - s0, s0 - lo};
        else
          w.seg[1] = ScoreSeg{b, s0 - base, s1 - s0, s0 - lo};
        ++w.segs;
      }
      base += n;
    }
    w.pages = hi - lo;
    w.items = hi - lo;
    *out = w;
    return;
  }
  const int spare = kGrid - requests;
#pragma unroll 1
  for (int b = 0, base = 0, k = 0; b < kBatch && total > 0; ++b) {
    const int n = history_pages(kv[b]);
    if (n == 0) continue;
    const int c0 = k + spare * base / total, c1 = k + 1 + spare * (base + n) / total;
    if (cta >= c0 && cta < c1) {
      const int j = cta - c0, m = c1 - c0;
      const int lo = block_cut32(n, m, c0, j), hi = block_cut32(n, m, c0, j + 1);
      if (lo < hi) {
        w.seg[0] = ScoreSeg{b, lo, hi - lo, 0};
        w.segs = 1;
        w.pages = hi - lo;
        w.items = hi - lo;
      }
      *out = w;
      return;
    }
    base += n;
    ++k;
  }
  *out = w;
}

// score_work on the 32 lanes of one warp (lane b: request b; every lane gets the result): the same ranges as
// score_work (the same pure formulas; prefix sums by shuffles instead of the serial request loops), so a SCORE CTA's
// work is known a few instructions after its request lengths land (score_work's rolled loops and divisions ran on one
// lane at the head of the stage, on the stage's critical path).
__device__ __forceinline__ ScoreWork score_work_warp(int kv_lane, int cta, int lane) {
  static_assert(kBatch <= 32, "one request per lane");
  const int n = lane < kBatch ? history_pages(kv_lane) : 0;
  int incl = n, cnt = n > 0 ? 1 : 0;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, incl, d), c = __shfl_up_sync(0xffffffffu, cnt, d);
    if (lane >= d) {
      incl += v;
      cnt += c;
    }
  }
  const int total = __shfl_sync(0xffffffffu, incl, 31), requests = __shfl_sync(0xffffffffu, cnt, 31);
  const int base = incl - n, k = cnt - (n > 0 ? 1 : 0);
  const int fewest = __reduce_min_sync(0xffffffffu, n > 0 ? n : 0x7fffffff);
  ScoreWork w{0, 0, 0, {}};
  int num = 0, den = 1;
  score_x32(total, num, den);
  if (total > 0 && fewest >= (num + den - 1) / den + 1 + 2 &&
      (kAlwaysBalanced || total <= kShortRangePages * kGrid || total >= kLongRangePages * kGrid)) {
    const int lo = score_cut32(cta, num, den), hi = score_cut32(cta + 1, num, den);
    const int s0 = lo > base ? lo : base, s1 = hi < base + n ? hi : base + n;
    const uint32_t m = __ballot_sync(0xffffffffu, lane < kBatch && s0 < s1);
    // score_work's segments: the first intersecting request, then (overwritten by every later one) the last.
    const int first = __ffs(m) - 1, last = 31 - __clz(m);
#pragma unroll
    for (int i = 0; i < kMaxScoreSegs; ++i) {
      const int src = i == 0 ? first : last;
      const int a0 = __shfl_sync(0xffffffffu, s0 - base, src < 0 ? 0 : src);
      const int a1 = __shfl_sync(0xffffffffu, s1 - s0, src < 0 ? 0 : src);
      const int a2 = __shfl_sync(0xffffffffu, s0 - lo, src < 0 ? 0 : src);
      if (m != 0u && (i == 0 || __popc(m) > 1)) w.seg[i] = ScoreSeg{src, a0, a1, a2};
    }
    w.segs = __popc(m);
    w.pages = hi - lo;
    w.items = hi - lo;
    return w;
  }
  if (total > 0) {
    const int spare = kGrid - requests;
    const int c0 = k + spare * base / total, c1 = k + 1 + spare * (base + n) / total;
    // The requests' CTA blocks [c0, c1) are adjacent: at most one lane holds this CTA.
    const bool mine = lane < kBatch && n > 0 && cta >= c0 && cta < c1;
    const uint32_t m = __ballot_sync(0xffffffffu, mine);
    int lo = 0, hi = 0;
    if (mine) {
      lo = block_cut32(n, c1 - c0, c0, cta - c0);
      hi = block_cut32(n, c1 - c0, c0, cta - c0 + 1);
    }
    const int src = m != 0u ? __ffs(m) - 1 : 0;
    lo = __shfl_sync(0xffffffffu, lo, src);
    hi = __shfl_sync(0xffffffffu, hi, src);
    if (m != 0u && lo < hi) {
      w.seg[0] = ScoreSeg{src, lo, hi - lo, 0};
      w.segs = 1;
      w.pages = hi - lo;
      w.items = hi - lo;
    }
  }
  return w;
}

// ---- TOPK + ATTN, row-centric: primary row r on CTA r (r < kPrimaryRows). The CTA selects the row's pages (TOPK,
// after its SCORE range), streams the 16 selected K / V pages through its ring (one split per page, four worker
// groups) and merges the 16 splits itself (no split records, no cross-CTA COMBINE) ----
__host__ __device__ constexpr bool is_row_cta(int cta) { return cta < kPrimaryRows; }
__host__ __device__ constexpr bool is_topk_cta(int cta) { return is_row_cta(cta); }
__host__ __device__ constexpr int topk_cta_row(int cta) { return cta; }
static_assert(kIdxFinishBase < kPrimaryRows, "the finisher CTAs are row CTAs");

// ---- overflow rows: row kGrid + o (o < kOverflowRows) is the second row of CTA o ("owner"), which finishes its Q
// heads into a second Q stash, selects its pages (a second TOPK into shared memory) and streams its 16 selected pages
// through the same ring right after the primary row's (one continuous page sequence: no split records, no cross-CTA
// merge). The second row's products follow the primary row's merge (its split accumulators reuse the primary row's
// tensor-memory columns).
__host__ __device__ constexpr bool is_overflow_owner(int cta) { return cta < kOverflowRows; }
__host__ __device__ constexpr int overflow_row(int cta) { return kGrid + cta; }

// ---- ATTN helpers (the non-mega ATTN stage, B = 25..27: every overflow row has a row CTA without one beside it):
// the helper CTA kOverflowRows + o of owner o computes slots kHelpSplit .. 15 of the owner's overflow row FIRST (before
// its own row), exports their (m, l) and BF16 partials into the arena (kAttnStats / kAttnO) and releases the owner's
// kHelpDone counter once per call; owner o computes slots 0 .. kHelpSplit - 1 after its primary row and merges all 16
// splits in split order (its own from tensor memory, the helper's from the arena, after its acquire). The owners' second
// row is halved and the helpers' share is ready long before the owners merge (no owner waits on a helper's own row).
constexpr bool kAttnHelp = 2 * kOverflowRows <= kPrimaryRows;
constexpr int kHelpSplit = 8;
__host__ __device__ constexpr bool is_attn_helper(int cta) {
  return kAttnHelp && cta >= kOverflowRows && cta < 2 * kOverflowRows;
}
__host__ __device__ constexpr int helped_owner(int cta) { return cta - kOverflowRows; }
// Of an overflow row's c valid slots: the owner's (the first kHelpSplit with a helper, else all), the helper's.
__host__ __device__ constexpr int owner_local_slots(int c) { return kAttnHelp ? (c < kHelpSplit ? c : kHelpSplit) : c; }
__host__ __device__ constexpr int helper_slots(int c) { return c > kHelpSplit ? c - kHelpSplit : 0; }

// ---- OPROJ: one item (Wo M tile of 128 channels, K half) per CTA 0 .. kOprojItems - 1, in kOprojRounds rounds of up
// to 128 tokens (round t: tokens 128 t ..). Per round the two K splits of a tile exchange token halves of 64 and each
// reduces and publishes its half. The item's 8 K blocks land in the ring and move to tensor memory once; per round the
// O image fills the scratch (the partner's half) and the ring's region (the own half) ----
constexpr int kOprojSplits = 2;
constexpr int kOprojBlocks = kAttnBlocks / kOprojSplits;  // 8
constexpr int kOprojItems = kWoTiles * kOprojSplits;     // 96
constexpr int kOprojRounds = kTokenTiles;                // 2
constexpr int kRoundTokens = kTileM;                     // 128
__host__ __device__ constexpr int round_tokens(int t) {
  return kTokens - kRoundTokens * t < kRoundTokens ? kTokens - kRoundTokens * t : kRoundTokens;
}
// The items run on the last kOprojItems CTAs: the CTAs past the overflow owners (one row each) reach OPROJ first, so
// round 0 overlaps the owners' second rows.
constexpr int kOprojBase = kGrid - kOprojItems;  // 52
static_assert(kOprojBase % kOprojSplits == 0, "the two K splits of a tile are adjacent CTAs");
__host__ __device__ constexpr bool has_oproj_item(int cta) { return cta >= kOprojBase; }
__host__ __device__ constexpr ProjItem oproj_item(int cta) {
  return ProjItem{(cta - kOprojBase) / kOprojSplits, (cta - kOprojBase) % kOprojSplits,
                  ((cta - kOprojBase) % kOprojSplits) * kOprojBlocks, kOprojBlocks};
}
// OPROJ jobs (one round of one item): round 1 of tile (c - kOprojBase) / 2 on CTA c >= kOprojBase (split c % 2). The
// owners' round 1 follows their second row; their tiles' round 0 runs early, on the CTAs past the owners (one row each,
// "early" CTAs): early pair q (CTAs kOverflowRows + 2 q, + 1) takes round 0 of the owners' tiles j = q, q + kEarlyPairs,
// .. (< kLateTiles), then its own tile's rounds 0 and 1 (Wo kept in tensor memory between them). Both CTAs of a pair run
// the same job sequence (the K splits exchange halves per job).
constexpr int kEarlyCtas = kGrid - kOverflowRows;                     // 40 .. 96
constexpr int kEarlyPairs = kEarlyCtas / 2;
constexpr int kLateTiles = (kOverflowRows - kOprojBase) / kOprojSplits;  // 0 .. 28
static_assert(kOverflowRows >= kOprojBase && kOverflowRows % 2 == 0 && kEarlyCtas % 2 == 0,
              "the owners' OPROJ CTAs and the early pairs split the OPROJ CTAs at a tile boundary");
static_assert(kLateTiles + kEarlyPairs == kWoTiles, "every tile's round 1 has one pair");
// An early pair takes at most one extra job (tile q): with more owners' tiles than early pairs (B = 32: 28 > 20) the
// remaining tiles' round 0 (tiles kEarlyPairs .. kLateTiles - 1, "spill" tiles) runs on the owner pairs without an
// OPROJ item (CTAs 2 q, 2 q + 1 for tile kEarlyPairs + q), after their second row (OReady0 is long complete by then): a
// second extra job would put the early pair's own round 1, the last tiles the FINAL CTAs wait for, a whole job behind
// OReady1.
constexpr int kSpillTiles = kLateTiles > kEarlyPairs ? kLateTiles - kEarlyPairs : 0;  // 0 (B < 32), 8 (B = 32)
static_assert(2 * kSpillTiles <= kOprojBase, "the spill tiles' pairs are owner pairs without an OPROJ item");
struct OprojJob {
  int tile, split, round;
  bool reuse;  // the previous job's tile: its Wo blocks and scales are in tensor memory
};
__host__ __device__ constexpr int oproj_extra_jobs(int cta) {
  return cta >= kOverflowRows && (cta - kOverflowRows) / 2 < kLateTiles ? 1 : 0;
}
__host__ __device__ constexpr bool is_spill_cta(int cta) { return cta < 2 * kSpillTiles; }
// The non-mega OPROJ stage kernel (every O row is complete at its stage wait, so no job waits for a late row): CTA
// c < kOprojCtas takes Wo tile c / 3 and token group g = c % 3 (tokens 64 g .. 64 g + 63: round g / 2, half g % 2); the
// CTA of group 2 also takes group 3 (tokens 192 .. kTokens - 1, its Wo tile kept in tensor memory). Every CTA publishes
// its first job one job after the stage wait (the TP4 mailbox's NVLink traffic starts early), and no CTA runs more than
// two jobs of one Wo tile (the persistent kernel's table: two or three jobs on 96 / 112 CTAs).
// One CTA per Wo tile (48): its four token groups of 64 (rounds 0 and 1, halves 0 and 1) one after the other, the tile's
// K blocks 0..7 kept in tensor memory and its scale atoms loaded once; the other SMs are free for the FINAL stage's CTAs
// (they land while the OPROJ jobs run) and the tile's Wo is read once per call.
static_assert(kTokens > 3 * kOHalfTokens && kTokens <= 4 * kOHalfTokens && 2 * kOHalfTokens == kRoundTokens,
              "four token groups of 64 (the last one partial or full) in two rounds");
constexpr int kOprojJobsPerCta = 4;
constexpr int kOprojCtas = kWoTiles;  // 48
static_assert(kOprojCtas <= kGrid, "one OPROJ CTA per tile fits the grid");
__host__ __device__ constexpr int oproj_jobs(int cta) { return cta < kOprojCtas ? kOprojJobsPerCta : 0; }
__host__ __device__ constexpr OprojJob oproj_job(int cta, int k) { return OprojJob{cta, k % 2, k / 2, k > 0}; }
// Every (tile, token group) has exactly one job (each (rank, token, tile) mailbox row is written once per call).
__host__ __device__ constexpr bool oproj_jobs_cover() {
  for (int t = 0; t < kWoTiles; ++t)
    for (int g = 0; g < 4; ++g) {
      int n = 0;
      for (int c = 0; c < kOprojCtas; ++c)
        for (int k = 0; k < oproj_jobs(c); ++k) {
          const OprojJob j = oproj_job(c, k);
          n += (j.tile == t && 2 * j.round + j.split == g) ? 1 : 0;
          if (k > 0 && (j.tile != oproj_job(c, 0).tile || !j.reuse)) return false;
        }
      if (n != 1) return false;
    }
  return true;
}
static_assert(oproj_jobs_cover(), "the OPROJ jobs cover every (tile, token group) once; a second job reuses its tile");
// (The persistent kernel's job table: early pairs, spill pairs and the owners' round 1, see the constants above.)
static_assert(kSpillTiles == 0 || kEarlyPairs + kSpillTiles == kLateTiles, "the spill tiles complete the owners' tiles");
static_assert(kOprojBase % 2 == 0, "split = cta % 2");
// FINAL: a two-token CTA that runs OPROJ jobs finishes both tokens concurrently on the two halves of its workers (its
// round-0 token is ready by the time its jobs are done); so does every two-token CTA once round 0's OPROJ runs on few
// CTAs (from B = 31 on at most 48: round 0's mailbox data lands close to round 1's). Otherwise one token after the
// other: the round-0 token is finished while round 1 is still pending (measured: B = 32 pair -2.2 % at 2K, B = 25
// sequential -1.1 %).
constexpr bool kPairFinalAll = kGrid - kOverflowRows <= 48;
// FINAL's two-token form per CTA (the persistent kernel's choice, kept: the same outputs): every two-token CTA once
// kPairFinalAll, else the two-token CTAs that had OPROJ jobs in the persistent kernel's table.
__host__ __device__ constexpr bool final_pair(int cta) {
  return kPairFinalAll || cta >= kOprojBase || is_spill_cta(cta);
}
// OReady arrivals per call: round 0 (tokens 0..127) one per row CTA below 128 after its merge; round 1 one per row
// >= 128 (the primary row CTAs 128 .. kPrimaryRows - 1 after their merge, the owners after their second row's merge).
constexpr int kOReadyArrivals0 = kRoundTokens;
constexpr int kOReadyArrivals1 = kTokens - kRoundTokens;
// Per token half (an OPROJ item multiplies one half of 64 rows): OReady counter (round t, half h) takes one arrival per
// row 128 t + 64 h .. of the tokens after its merge.
__host__ __device__ constexpr int oready_rows(int t, int h) {
  return kTokens - (kRoundTokens * t + 64 * h) >= 64 ? 64
         : (kTokens - (kRoundTokens * t + 64 * h) > 0 ? kTokens - (kRoundTokens * t + 64 * h) : 0);
}
static_assert(oready_rows(0, 0) + oready_rows(0, 1) == kOReadyArrivals0 &&
                  oready_rows(1, 0) + oready_rows(1, 1) == kOReadyArrivals1 && oready_rows(1, 1) > 0,
              "the halves cover the rounds' rows; every half holds rows");
static_assert(kPrimaryRows > kRoundTokens, "round 1 has primary rows");

// ---- FINAL: one token per CTA on the last kFinalCtas CTAs (two once the tokens exceed the grid) ----
constexpr int kFinalCtas = kPrimaryRows;
constexpr int kFinalCtaBase = kGrid - kFinalCtas;
__host__ __device__ constexpr bool is_final_cta(int cta) { return cta >= kFinalCtaBase; }
__host__ __device__ constexpr int final_tokens(int cta) {
  return cta < kFinalCtaBase ? 0 : (cta - kFinalCtaBase + kFinalCtas < kTokens ? 2 : 1);
}

// ---- shared-memory page ring and scratch ---------------------------------------------------
constexpr int kRingSlots = 4;
static_assert(kIdxBlocks <= kRingSlots, "an indexer item's activation blocks fit the ring at once");
constexpr uint32_t kRingBytes = kRingSlots * kSlotBytes;  // 128 KB
static_assert(kOprojBlocks <= kRingSlots * kBlocksPerSlot, "an OPROJ item's weights fit the ring");
// ATTN streams the rows' selected K / V pages (codes and scales of K and V: 18 KB) through their own ring over the same
// region: kAttnSlots page-sized slots with their own barriers (7 pages in flight instead of 4: a worker group's next
// page is copied while it works on the current one, not only after it released the previous one).
constexpr uint32_t kAttnSlotBytes = kKvBytes;                       // 18432
constexpr int kAttnSlots = int(kRingBytes / kAttnSlotBytes);       // 7
static_assert(kAttnSlotBytes % 1024 == 0 && kAttnSlots >= kRingSlots, "the page slots keep the 128B-swizzle alignment");
// PROJ streams its activation blocks (one K128 block of every token each, K-major SW128 [token][128 B]) through the
// ring, one block per ring item (kRingSlots blocks in flight: each block is an L2 round trip of up to 32 KB), and its
// weight blocks (K-major SW128 [128 rows][128 B]) through kWBufs scratch buffers (block b in buffer b % kWBufs, refilled
// once the products of block b - kWBufs are complete). Scratch: the weight buffers, the item's activation scale atoms
// ([block][token tile][512 B]) and weight scale atoms ([block][512 B]).
constexpr int kWBufs = kRingSlots;
constexpr uint32_t kWImage = 0;
constexpr uint32_t kActBlockBytes = uint32_t(kTokens) * 128;
constexpr uint32_t kActScale = kWImage + kWBufs * kBlockBytes;
constexpr uint32_t kWeightScale = kActScale + kItemBlocks * kActBlockAtomBytes;
constexpr uint32_t kProjScratchBytes = kWeightScale + kItemBlocks * kSfAtomBytes;
static_assert(kActBlockBytes % 1024 == 0 && kActBlockBytes <= kSlotBytes, "an activation block fills one ring slot");

// SCORE streams its KI pages through kKiBufs single-page buffers, kKiBufsPerGroup per worker group (page k of
// the CTA's range -> group k % kGroups, buffer k % kKiBufs, refilled by its own group), all in the ring's region (free
// once PROJ released the slots).
// Non-mega: the SCORE stage kernel's scratch below its QI tiles (the persistent kernel's PROJ scratch) holds nothing, so
// KI buffers 14 .. 19 take it. A CTA streams through ki_depth(range) of them: all 20 for short ranges (their stream
// starts with more pages in flight), 12 for long ones (HBM-bound: more pages in flight per CTA widened the spread across
// CTAs at long kv, and the slowest CTA ends the stage).
constexpr int kKiBufsPerGroup = 3;
constexpr int kKiBufs = kGroups * kKiBufsPerGroup;  // 12 (20 measured slower at 32K for 25 requests)
constexpr int kKiBufsLong = 12;
constexpr int kKiDeepMaxPages = 96;
static_assert(kKiBufsLong % kGroups == 0 && kKiBufsLong <= kKiBufs, "the long-range depth keeps page k on group k % 4");
// The range's pages past the first kKiBufs that the producer prefetches into L2 before its first fills (score::
// produce_score), for ranges of at least kKiHeadMinPages pages only: a short range's (up to ~55 pages at 32K) fills
// share HBM with the burst and SCORE's start slipped (measured -0.3 .. -0.6 % at 8K / 32K, +0.2 .. +1.0 % at 128K+).
constexpr int kKiHeadPages = 16;
constexpr int kKiHeadMinPages = 96;
constexpr int kScoreHeadEntries = kKiBufs + kKiHeadPages;  // the producer's range entries (head_ready)
constexpr int kKiRingFit = int(kRingBytes / kKiPageStride);  // 14
constexpr int kKiRingBufs = kKiBufs < kKiRingFit ? kKiBufs : kKiRingFit;  // 14 in the ring's region
constexpr int kKiSideBufs = kKiBufs - kKiRingBufs;            // 6 in the scratch from offset 0
constexpr uint32_t kKiSide = 0;
constexpr uint32_t kKiSideEnd = kKiSide + uint32_t(kKiSideBufs) * kKiPageStride;
static_assert(kKiPageStride % 1024 == 0, "the KI buffers keep the 128B-swizzle alignment");
// SCORE (after PROJ's region, so its page table can be staged at the entry): the segments' QI tiles [8 rows][128 B]
// K-major SW128, the range's physical KI pages, per-warp row maxima.
constexpr uint32_t kScoreN = 8;  // MMA N: the 8 QI rows (TS form, M = 128, N = 8: no zero-padded rows)
constexpr uint32_t kQiTile = kProjScratchBytes;
static_assert(kKiSideEnd <= kQiTile, "the side KI buffers lie below the SCORE scratch");
constexpr uint32_t kQiTileBytes = kScoreN * 128;
constexpr uint32_t kScorePages = kQiTile + kMaxScoreSegs * kQiTileBytes;  // int [kMaxScorePagesPerCta]
constexpr uint32_t kScoreMaxima = (kScorePages + kMaxScorePagesPerCta * 4 + 15) / 16 * 16;  // f32 [2][4][4][8]
constexpr uint32_t kScoreScratchEnd = kScoreMaxima + 2 * kGroups * kGroupWarps * kRows * 4;
// ATTN (after SCORE, from offset 0): Q tile, the merge state, then the group items' four V images, P images (2 KB each)
// and partials (512 B each); then OPROJ's Wo scale atoms (loaded while ATTN runs, after its region).
constexpr uint32_t kAttnScratchBytes = 16384 + 4 * (16384 + 2048 + 512) + kOprojBlocks * kSfAtomBytes;
constexpr uint32_t kScratchBytes = kScoreScratchEnd > kAttnScratchBytes ? kScoreScratchEnd : kAttnScratchBytes;
constexpr uint32_t kDynamicSmem = kRingBytes + kScratchBytes;
constexpr uint32_t kDynamicSmemAlloc = kDynamicSmem + 1024;  // slack to 1024-align the ring
static_assert(kDynamicSmemAlloc + 4096 <= 232448, "dynamic plus static shared memory fits");

// ---- tensor memory (one allocation of 512 columns per CTA) -------------------------------------
constexpr uint32_t kTmemCols = 512;
// PROJ / OPROJ: the weight scale columns (4 per K128 block), the operand scale columns (4 per K128 block and 128-token
// tile: an N > 128 MMA reads its B scales from consecutive 4-column atoms), then the accumulator (kTokens columns),
// issued by one thread over the item's K blocks in order (one FP32 accumulation chain).
constexpr uint32_t kTmemProjSfa = 0;
constexpr uint32_t kTmemProjSfb = kTmemProjSfa + 4 * kItemBlocks;                       // 32
constexpr uint32_t kTmemSfbBlockCols = 4 * uint32_t(kTokenTiles);                       // 8
constexpr uint32_t kTmemProjAcc = kTmemProjSfb + kTmemSfbBlockCols * kItemBlocks;       // 96
static_assert(kTmemProjAcc + kTokens <= kTmemCols, "PROJ tensor memory fits");
// SCORE: per worker group two operand slots (128 keys x 128 E4M3 dims = 32 columns each: page n + 1 is
// decoded during page n's product) and two accumulators (kScoreN columns), after PROJ's columns.
constexpr int kScoreStages = 2;  // TMEM operand / accumulator stages per worker group
constexpr uint32_t kTmemScoreA = 128;
constexpr uint32_t kTmemScoreAcc = kTmemScoreA + kGroups * kScoreStages * 32;  // [group][stage] accumulators
// (SCORE's columns overlap PROJ's accumulators: SCORE starts after the CTA's PROJ partials were read.)
static_assert(kTmemScoreAcc + kGroups * kScoreStages * kScoreN <= kTmemCols, "SCORE tensor memory fits");

// ---- arena (rank-private, zero-initialized once) ------------------------------
namespace arena {
constexpr size_t kLine = 128;
constexpr size_t kCounters = 0;  // u64 counters, one per 128-byte line
constexpr int kCntQiReady = 0;
constexpr int kCntKiReady = 1;
constexpr int kCntKvReady = 2;
constexpr int kCntQReady = 3;
constexpr int kCntScoreDone = 4;
constexpr int kCntOReady = 5;  // OPROJ round 0
constexpr int kCntOprojDone = 6;
constexpr int kCntXqReady = 7;
// PROJ partials of head slot h complete: one release arrival per K split of the head (6 per call).
constexpr int kCntPartReady0 = 8;
constexpr int kCntOReady1 = kCntPartReady0 + kHeadSlots;  // OPROJ round 1
// The second halves' counters (rows 64..127 of round 0, rows 192.. of round 1); the first halves keep kCntOReady /
// kCntOReady1.
constexpr int kCntOReady0b = kCntOReady1 + 1;
constexpr int kCntOReady1b = kCntOReady1 + 2;
__host__ __device__ constexpr int oready_counter(int t, int h) {
  return t == 0 ? (h == 0 ? kCntOReady : kCntOReady0b) : (h == 0 ? kCntOReady1 : kCntOReady1b);
}
constexpr int kCounterLines = 64;
static_assert(kCntOReady1b < kCounterLines, "one counter line per counter");
constexpr size_t kEpochs = kCounters + kCounterLines * kLine;  // u64 per CTA
constexpr size_t kError = kEpochs + kGrid * 8;                 // u32[8] deadline report
constexpr size_t kQ8 = 32768;                                   // e4m3 [kTokens][16][128]
constexpr size_t kQi8 = kQ8 + size_t(kTokens) * kHeads * kHeadDim;  // e4m3 [kTokens][128]
constexpr size_t kScores = kQi8 + size_t(kTokens) * kHeadDim;  // f32 [kTokens][8192] (diagnostics)
// TopK records of the overflow rows: 16 B {logical, physical, 0, epoch tag} per (row, slot), written by the owner's
// TOPK, polled by the chunk CTAs.
constexpr size_t kTopkRec = kScores + size_t(kTokens) * kMaxPages * 4;
constexpr size_t kAttnO = kTopkRec + size_t(kTokens) * kTopK * 16;
constexpr size_t kAttnStats = kAttnO + size_t(kTokens) * kTopK * kHeads * kHeadDim * 2;
constexpr size_t kOPayload = kAttnStats + size_t(kTokens) * kTopK * kHeads * 8;
constexpr size_t kOScale = kOPayload + size_t(kTokens) * kAttnK;
constexpr size_t kXq = kOScale + size_t(kTokens) * (kAttnK / 32);
constexpr size_t kXqScale = kXq + size_t(kTokens) * kHidden;
// QI records: 16 B {dims 8m .. 8m + 7 of one token (E4M3), 0, epoch tag} per (token, m), written
// by the QI finisher and polled by SCORE (single-copy atomic .b128: data and tag together).
constexpr size_t kQiRec = (kXqScale + size_t(kTokens) * (kHidden / 32) + 127) / 128 * 128;
constexpr size_t kQiRecBytes = size_t(kTokens) * (kHeadDim / 8) * 16;
// (No Q records, chunk records or HelpDone counters: every row's splits are merged on its own CTA.)
// ATTN helper counters (non-mega, kAttnHelp): one u64 per overflow row's owner (per 128-byte line), one release per call
// (target = the call's epoch); never discarded.
constexpr size_t kHelpDone = (kQiRec + kQiRecBytes + 127) / 128 * 128;
constexpr size_t kHelpDoneBytes = kAttnHelp ? size_t(kOverflowRows) * kLine : 0;
// MXFP8 activation as tagged records (diagnostics layout of the B <= 16 kernels, unused here).
constexpr int kORecsPerBlock = 11;
constexpr int kXqBlocks = kHiddenBlocks;  // 48 blocks per token
constexpr size_t kXqRec = kHelpDone + kHelpDoneBytes;
constexpr size_t kXqRecBytes = 0;
// Page scores as 8 B records {fp32, epoch} [kTokens rows][8192 pages], written by SCORE, polled by TOPK.
constexpr size_t kScoreRec = (kXqRec + kXqRecBytes + 127) / 128 * 128;
constexpr size_t kScoreRecBytes = size_t(kTokens) * kMaxPages * 8;
// PROJ partials as FP32 [head slot][K split][token][row] (untagged): each split CTA releases its head's
// partial counter after storing them; the head finishers acquire it, then read every partial once.
constexpr size_t kPartRec = (kScoreRec + kScoreRecBytes + 127) / 128 * 128;
constexpr size_t kPartRecBytes = size_t(kHeadSlots) * kMaxSplits * kTokens * kTileM * 4;
// The activation's UE8M0 scales as 128x4 atoms per (K128 block, 128-token tile), written by the NORM CTAs and
// bulk-copied by PROJ next to the activation image (arena kXq, read by TMA).
constexpr size_t kXqAtoms = (kPartRec + kPartRecBytes + 127) / 128 * 128;
constexpr size_t kXqAtomsBytes = size_t(kHiddenBlocks) * kActBlockAtomBytes;
// OPROJ split-0 partials: 16 B records {3 x fp32, epoch} per (tile, 8-token chunk, record, channel), see oproj.
constexpr size_t kOprojPart = (kXqAtoms + kXqAtomsBytes + 127) / 128 * 128;
constexpr size_t kOprojPartBytes = size_t(kWoTiles) * (kTokens / 8) * 3 * kTileM * 16;
constexpr size_t kBytes = (kOprojPart + kOprojPartBytes + 4095) / 4096 * 4096;
}  // namespace arena

}  // namespace attention_b25_32::ATTENTION_NS

namespace attention_b25_32::ATTENTION_NS {
static_assert(kMaxScorePagesPerCta >= (kBatch * (kMaxPages - 1) + kDelaySum + kGrid - 1) / kGrid + 1,
              "the balanced SCORE ranges fit the page table staging");
}  // namespace attention_b25_32::ATTENTION_NS
