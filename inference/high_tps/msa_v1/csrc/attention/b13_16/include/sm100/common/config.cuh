/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// Request-count-dependent geometry, arena layout and static work schedule of the MiniMax-M3.1 TP4
// decode Attention tensor-core OPs (nine to sixteen requests per call).
//
// The kernel is a persistent 148-CTA grid. Every CTA runs a fixed chain of OPs (NORM -> PROJ ->
// QKFIN -> SCORE -> TOPK -> ATTN -> COMBINE -> OPROJ -> FINAL, each gated by its role). The producer
// warp streams weight blocks and cache pages into a shared-memory ring, the issue warp drives the
// tensor cores (tcgen05, accumulators in tensor memory) and four worker groups convert, stage and
// reduce. All sides enumerate the same item sequence through the pure functions below.
#pragma once

#include "params.cuh"

// Each translation unit instantiates the kernel for one request count: ATTENTION_BATCH selects
// the role table and the arena layout; the code lives in namespace attention_b13_16::batch<N>.
#ifndef ATTENTION_BATCH
#error "define ATTENTION_BATCH (requests per call) before including the Attention instance"
#endif
#define ATTENTION_NS_CAT2(a, b) a##b
#define ATTENTION_NS_CAT(a, b) ATTENTION_NS_CAT2(a, b)
#define ATTENTION_NS ATTENTION_NS_CAT(batch, ATTENTION_BATCH)

namespace attention_b13_16::ATTENTION_NS {

// ---- requests and tokens ---------------------------------------------------------
// One request has 8 physical rows (Q <= 8 valid tokens at the tail); request b owns rows 8 b .. 8 b + 7.
constexpr int kBatch = ATTENTION_BATCH;
static_assert(kBatch >= 9 && kBatch <= 16, "this tree serves nine to sixteen requests per call");
constexpr int kRows = 8;
constexpr int kTokens = kRows * kBatch;  // 72 .. 128: the N of every projection MMA
static_assert(kTokens <= mailbox::kMtTokens, "the multi-token mailbox holds every token");

// ---- NORM: (token, slice) tasks on the last kNormCtas CTAs ---------------------------
// The largest slice count with kTokens x slices <= kGrid and 128-aligned slices (B = 9: 2, else 1). The slice's
// K32 groups are quantized by four worker threads each, in kNormPasses passes over the token's workers.
// 14..16 requests: two whole tokens per NORM CTA (worker threads 256 h .. 256 h + 255 serve token 2 c + h, each token
// with the RMS order of a one-token CTA), so only kNormCtas = kTokens / 2 CTAs carry NORM and every PROJ CTA below
// kNormCtaBase streams its weights from the entry instead of after its slice's publish (13 requests: one token per CTA).
constexpr int kNormSlices = 2 * kTokens <= kGrid ? 2 : 1;
constexpr int kNormSliceK = kHidden / kNormSlices;  // 3072 or 6144
constexpr int kNormSliceBlocks = kNormSliceK / kBlockK;
// (Non-mega: NORM is its own stage kernel, so every request count takes one token per CTA: kTokens CTAs, half the
// per-thread passes of a two-token CTA.)
constexpr int kNormTokensPerCta = 1;
constexpr int kNormTokenThreads = kWorkerThreads / kNormTokensPerCta;  // 512 or 256 workers per token
static_assert(kNormTokenThreads >= kConsumerThreads && kTokens % kNormTokensPerCta == 0,
              "a token's RMS statistic keeps its 256 consumer threads; the tokens pair up");
// CTA c (c = cta - kNormCtaBase): token (c % kTokensPerSliceSet) x kNormTokensPerCta + h, slice = c / that.
constexpr int kNormTaskTokens = kTokens / kNormTokensPerCta;
constexpr int kNormCtas = kNormTaskTokens * kNormSlices;
constexpr int kNormCtaBase = kGrid - kNormCtas;
constexpr int kNormGroupsPerPass = kNormTokenThreads / 4;  // 128 or 64 K32 groups (4 threads x 8 values each)
constexpr int kNormPasses = (kNormSliceK / 32 + kNormGroupsPerPass - 1) / kNormGroupsPerPass;  // 1, 2 or 3
static_assert(kNormCtas <= kGrid && kNormSliceK % kBlockK == 0, "NORM tasks fit the grid");
static_assert(kNormTokensPerCta == 1 || kNormSlices == 1, "two tokens per CTA only for whole-token tasks");

// ---- PROJ: one item (head tile, K split) per CTA 0 .. kProjItems - 1 ----------------------------
// The QI / KI tiles of the indexer critical path come first, then the 16 Q heads, K and V: one tile per item in 6 K
// splits of 8 K128 blocks (the activation image in two boxes of 4 blocks, see issue_proj_tile), half the FP32
// partials of 12 splits (written once, read once by the finishers). Tile = head slot (128 rows each).
constexpr int kIdxSplits = 6, kIdxBlocks = kHiddenBlocks / kIdxSplits;  // 8
constexpr int kQSplits = 6, kQBlocks = kHiddenBlocks / kQSplits;         // 8
constexpr int kKvSplits = kQSplits;                                      // K and V as the Q heads
constexpr int kIdxItems = 2 * kIdxSplits;                                // 12
constexpr int kQItems = (kHeads + 2) * kQSplits;                         // 108: Q heads 0..15, K (16), V (17)
constexpr int kProjItems = kIdxItems + kQItems;                          // 120
constexpr int kMaxSplits = kIdxSplits;
constexpr int kMaxItemBlocks = kXqBoxBlocks;  // K blocks of one activation box (scale-column stride of a tile)
constexpr int kMaxItemTiles = 2;              // scale / scratch sizing (every item now has one tile of 4 or 8 blocks)
constexpr int kMaxActAtoms = kQBlocks;        // activation scale atoms of an item (every K block of the item)
static_assert(kIdxBlocks == 2 * kXqBoxBlocks && kQBlocks == 2 * kXqBoxBlocks, "two activation boxes per item");
static_assert(kQSplits <= kMaxSplits, "the partials hold every split");
static_assert(kHeadK == kHeads && kHeadV == kHeads + 1, "K and V follow the Q heads");
static_assert(kProjItems <= kGrid, "one PROJ item per CTA");
struct ProjItem {
  // weight rows 128 head .. (tiles = 2: also 128 (head + 1) ..), K blocks block0 .. block0 + blocks - 1
  int head, split, block0, blocks, tiles;
};
__host__ __device__ constexpr bool has_proj_item(int cta) { return cta < kProjItems; }
__host__ __device__ constexpr ProjItem proj_item(int cta) {
  return cta < kIdxItems
             ? ProjItem{kHeadQi + cta / kIdxSplits, cta % kIdxSplits, (cta % kIdxSplits) * kIdxBlocks, kIdxBlocks, 1}
             : ProjItem{(cta - kIdxItems) / kQSplits, (cta - kIdxItems) % kQSplits,
                        ((cta - kIdxItems) % kQSplits) * kQBlocks, kQBlocks, 1};
}
// Ring items (weight slots) of an item.
__host__ __device__ constexpr int proj_slots(const ProjItem &it) { return it.tiles * it.blocks / kBlocksPerSlot; }
__host__ __device__ constexpr int head_splits(int head) { return head < kHeadQi ? kQSplits : kIdxSplits; }

// ---- head finishers -------------------------------------------------------------------------------
// The Q heads: every row CTA (row r = token r, see TOPK + ATTN below) finishes the 16 Q heads of its own token after
// its PROJ item (warp w: head w) into its Q stash, the Q tile its ATTN reads (no Q records, no Q finisher CTAs).
// The indexer and cache heads: one task per (request pair, CTA) on the CTAs past the PROJ items, serving the 16
// tokens of requests 2 j, 2 j + 1 (an odd B leaves the last pair one request): CTA kIdxFinishBase + 2 j finishes QI,
// then K, CTA kIdxFinishBase + 2 j + 1 KI, then V (QI / KI first: SCORE waits for them).
constexpr int kReqPairs = (kBatch + 1) / 2;  // 5 .. 8
constexpr int kIdxFinishBase = kProjItems > kTokens ? kProjItems : kTokens;  // no row CTA finishes a request pair
constexpr int kIdxFinishers = 2 * kReqPairs;
static_assert(kIdxFinishBase + kIdxFinishers <= kGrid, "finisher CTAs fit");
struct FinishTask {
  int heads[2], nh, pair;  // nh = 0: no task
};
__host__ __device__ constexpr FinishTask finish_task(int cta) {
  return cta >= kIdxFinishBase && cta < kIdxFinishBase + kIdxFinishers
             // (Non-mega: one head per finisher, QI or KI of the pair's tokens; the K / V heads of a token are finished by
             // its row CTA's warps kWorkerWarps, kWorkerWarps + 1 in the FIN stage.)
             ? ((cta - kIdxFinishBase) % 2 ? FinishTask{{kHeadKi, -1}, 1, (cta - kIdxFinishBase) / 2}
                                           : FinishTask{{kHeadQi, -1}, 1, (cta - kIdxFinishBase) / 2})
             : FinishTask{{0, 0}, 0, 0};
}
// Tokens of a task's pair: 2 x 8, or 8 for the last pair of an odd B.
__host__ __device__ constexpr int pair_tokens(int pair) { return 2 * pair + 1 < kBatch ? 2 * kRows : kRows; }
// Arrivals per call on the cache-row counters: one per KI task, one per K and V task.
constexpr int kKiReadyArrivals = kReqPairs;
constexpr int kKvReadyArrivals = 2 * kReqPairs;

// ---- SCORE: history pages 0 .. P_b - 2 of every request with P_b > 16 pages, streamed page by page through the KI
// buffers. Request blocks: every such request owns a contiguous block of CTAs (one, plus its share of the others in
// proportion to its pages) and splits its pages evenly over them, so a CTA's range lies inside one request; with equal
// lengths the blocks differ by one CTA, and the requests of the larger blocks finish early (their TOPK and ATTN
// overlap the others' streams). Balanced ranges: the CTAs split the concatenated history pages (a range meets at
// most two requests: two segments, streamed as one sequence) in proportion to their start (the finisher and row CTAs
// start late and take correspondingly fewer pages, see score_cut). Balanced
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
// The CTAs that start SCORE late: the request-pair finishers (QI / KI, then K / V of 16 tokens) by about
// kFinDelayPages pages' time, the row CTAs (their own 16 Q heads first) by about kRowDelayPages; the others start at
// once. Balanced ranges give CTA c the share max(0, X - d(c)) with X chosen so the shares cover every page: a
// piecewise-linear split (the finishers take none while X < kFinDelayPages, the row CTAs none while X < kRowDelayPages).
// Measured starts (rank-0 traces, 13 / 14 requests): every CTA waits for its segments' QI records (published ~9.7-10.5
// us), the row CTAs start after their own Q heads (~0.3-0.8 us, about two pages, after the CTAs without a task), the
// request-pair finishers after their second head (K / V; about three pages).
constexpr int kRowDelayPages = 2;
constexpr int kFinDelayPages = 2;  // with their K / V heads after SCORE the finishers start with the row CTAs
constexpr int kBlockDelayPages = 4;  // request blocks (block_cut)
static_assert(kFinDelayPages >= kRowDelayPages, "the finishers start after the row CTAs");
constexpr int kQFinishBase = kIdxFinishBase, kQFinishers = kIdxFinishers;
__host__ __device__ constexpr int q_finishers_below(int cta) {
  return cta < kQFinishBase ? 0 : (cta < kQFinishBase + kQFinishers ? cta - kQFinishBase : kQFinishers);
}
constexpr int64_t kSplitRows = kTokens, kSplitFins = kQFinishers, kSplitFree = kGrid - kTokens - kQFinishers;
static_assert(kSplitFree > 0 && kQFinishBase >= kTokens, "some CTAs start SCORE at once; the classes are disjoint");
constexpr int64_t kDelaySum = int64_t(kRowDelayPages) * kSplitRows + int64_t(kFinDelayPages) * kSplitFins;
// X = num / den for a total of `total` history pages.
struct ScoreX {
  int64_t num, den;
};
__host__ __device__ inline ScoreX score_x(int total) {
  constexpr int64_t kDr = kRowDelayPages, kDf = kFinDelayPages;
  if (int64_t(total) >= kSplitFree * kDf + kSplitRows * (kDf - kDr)) return ScoreX{int64_t(total) + kDelaySum, kGrid};
  if (int64_t(total) >= kSplitFree * kDr) return ScoreX{int64_t(total) + kSplitRows * kDr, kSplitFree + kSplitRows};
  return ScoreX{int64_t(total), kSplitFree};
}
// Balanced ranges of an average share of at least kRampMinShare pages: the shares ramp linearly from R pages
// below the balanced share (CTA 0) to R above it (CTA kGrid - 1), the total unchanged, so the requests finish
// SCORE in request order (the concatenated pages are in request order): the first request pairs reach OPROJ and the
// TP4 mailbox a few microseconds before the last ones, whose tiles then follow the mailbox traffic of the earlier pairs
// instead of all pairs publishing at once.
// The amplitude R: 3/5 of the average share, at most kRampPages pages, for an average share of at least kRampMinShare
// pages; half the share for the short ranges of kRampShortShare .. kRampMinShare - 1 pages (the 8K class: 2..9 pages,
// every CTA's share staying positive: the smallest balanced share is the row CTAs' X - kRowDelayPages, above the
// half), so the requests finish SCORE in request order there too and the OPROJ set's rows merge first.
constexpr int kRampPages = 20;
constexpr int kRampMinShare = 20;
constexpr int kRampShortShare = 5;
__host__ __device__ inline int score_ramp_pages(int total) {
  if (int64_t(total) < int64_t(kRampMinShare) * kGrid) {
    const int share = total / kGrid;
    // 14..16 requests: 7/8 of the share (short calls are bound by the TP4 mailbox traffic after the first pairs publish,
    // so the first pairs' earlier merges outweigh the last pairs' later ones); 13 requests keep the accepted half.
    return share >= kRampShortShare ? (kBatch != 13 ? 7 * share / 8 : share / 2) : 0;
  }
  const int64_t r = int64_t(total) * 3 / (int64_t(5) * kGrid);
  return r < kRampPages ? int(r) : kRampPages;
}
// First page of CTA c's balanced range (non-decreasing in c; 0 at c = 0, total at c = kGrid). Non-mega: every SCORE
// CTA starts its range after the same griddepcontrol.wait (the FIN stage's completion), and the TOPK / ATTN stage
// starts only once the whole SCORE stage completed, so the ranges are even: no start delays (the mega's row CTAs and
// finishers started late) and no request-order ramp (the mega's requests reached OPROJ in request order).
__host__ __device__ inline int score_cut(int cta, int total) { return int(int64_t(cta) * total / kGrid); }
// Request blocks: the first page of the block's j-th CTA (block of m CTAs from c0, n pages); the late CTAs of the
// block (finishers) take kBlockDelayPages pages fewer while the request's pages allow it (a block's late CTAs start
// with its other CTAs' first pages in flight: a smaller offset than the balanced split's).
// Non-mega: every CTA of a block starts together (see score_cut): even shares.
__host__ __device__ inline int block_cut(int n, int m, int c0, int j) {
  (void)c0;
  return int(int64_t(n) * j / m);
}
// An upper bound of the balanced ranges' length.
__host__ __device__ inline int score_share(int total) { return (total + kGrid - 1) / kGrid + 1; }
// Equal-length requests: the smallest request block holds 1 + (kGrid - kBatch) / kBatch CTAs (pages / that each)
// against kBatch / kGrid of the pages for an even share. 1000 x the ratio, and the policy's limits.
constexpr int kBlockExcessPermille = 1000 * kGrid / (kBatch * (1 + (kGrid - kBatch) / kBatch));
constexpr int kBlockSlackPermille = 1020;  // every request count of this package (13..16) takes the balanced ranges
constexpr int kShortRangePages = 48;
// Long ranges (at least kLongRangePages pages per CTA): balanced, so no request's block streams alone at the end.
constexpr int kLongRangePages = 256;
constexpr bool kAlwaysBalanced = kBlockExcessPermille > kBlockSlackPermille;
// Out of line (one call per CTA and call, by the issue warp): its 64-bit index arithmetic stays out of the
// kernel's register allocation.
__device__ __noinline__ void score_work(const int *kv, int cta, ScoreWork *out) {
  int total = 0, requests = 0, fewest = 0x7fffffff;
  for (int b = 0; b < kBatch; ++b) {
    const int n = history_pages(kv[b]);
    total += n;
    requests += n > 0 ? 1 : 0;
    if (n > 0 && n < fewest) fewest = n;
  }
  ScoreWork w{0, 0, 0, {}};
  // Balanced ranges: every scored request exceeds a range by at least two pages, so a range meets at most two.
  if (total > 0 && fewest >= score_share(total) + 2 &&
      (kAlwaysBalanced || int64_t(total) <= int64_t(kShortRangePages) * kGrid ||
       int64_t(total) >= int64_t(kLongRangePages) * kGrid)) {
    const int lo = score_cut(cta, total), hi = score_cut(cta + 1, total);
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
  const int64_t spare = kGrid - requests;
  for (int b = 0, base = 0, k = 0; b < kBatch && total > 0; ++b) {
    const int n = history_pages(kv[b]);
    if (n == 0) continue;
    const int c0 = k + int(spare * base / total), c1 = k + 1 + int(spare * (base + n) / total);
    if (cta >= c0 && cta < c1) {
      const int j = cta - c0, m = c1 - c0;
      const int lo = block_cut(n, m, c0, j), hi = block_cut(n, m, c0, j + 1);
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

// ---- TOPK + ATTN, row-centric: row r on CTA r (r < kTokens). The CTA selects the row's pages (TOPK, after its
// SCORE range), streams the 16 selected K / V pages through its ring (one split per page, four worker groups) and
// merges the 16 splits itself (no split records, no cross-CTA COMBINE) ----
__host__ __device__ constexpr bool is_row_cta(int cta) { return cta < kTokens; }
__host__ __device__ constexpr bool is_topk_cta(int cta) { return is_row_cta(cta); }
__host__ __device__ constexpr int topk_cta_row(int cta) { return cta; }
static_assert(kTokens <= kGrid, "one row per CTA");
static_assert(kIdxFinishBase >= kTokens, "the finisher CTAs are no row CTAs (a row CTA finishes its own Q heads)");

// ---- OPROJ: one item (Wo M tile of 128 channels, K half) per CTA of the OPROJ set; the two K splits of a tile (two
// consecutive CTAs of one cluster) exchange token halves and each reduces and publishes its half. The item's 8 K blocks
// land in the ring and move to tensor memory; its O image then fills the ring's region as two boxes of 4 blocks.
// The set: every CTA past the rows (kTokens .. kGrid - 1: no ATTN of their own, so their Wo blocks are in tensor
// memory once SCORE is done) and the first rows (0 .. kOprojRowCtas - 1), item index = OPROJ set position. With the
// SCORE share ramp the requests finish SCORE in request order, so the rows of the OPROJ set are the ones whose ATTN
// ends first: every OPROJ CTA has its Wo blocks in tensor memory before the last request pairs merge, and the rows that
// merge last (requests past kOprojRowCtas / kRows) have no OPROJ item, so after their merge only their pair's products
// and chunks remain (instead of the last rows' CTAs loading their Wo blocks and multiplying every pair after their own
// ATTN). Without a ramp (every row ends together) the set is equivalent to the last 96 CTAs. ----
constexpr int kOprojSplits = 2;
constexpr int kOprojBlocks = kAttnBlocks / kOprojSplits;  // 8
constexpr int kOprojItems = kWoTiles * kOprojSplits;     // 96
constexpr int kOprojBoxes = kOprojBlocks / kXqBoxBlocks;  // 2
constexpr int kOprojRowCtas = kOprojItems - (kGrid - kTokens);  // 76 (16 requests) .. 52 (13 requests)
static_assert(kOprojBlocks == kOprojBoxes * kMaxItemBlocks, "OPROJ operands fit the PROJ ones");
static_assert(kOprojRowCtas >= 0 && kOprojRowCtas <= kTokens && kOprojRowCtas % kOprojSplits == 0 &&
                  kTokens % kOprojSplits == 0 && kGrid % kOprojSplits == 0,
              "the two K splits of a tile are consecutive CTAs of one cluster, both row CTAs or both CTAs without a row");
__host__ __device__ constexpr bool has_oproj_item(int cta) { return cta < kOprojRowCtas || cta >= kTokens; }
__host__ __device__ constexpr int oproj_index(int cta) { return cta < kOprojRowCtas ? cta : cta - kTokens + kOprojRowCtas; }
__host__ __device__ constexpr ProjItem oproj_item(int cta) {
  return ProjItem{oproj_index(cta) / kOprojSplits, oproj_index(cta) % kOprojSplits,
                  (oproj_index(cta) % kOprojSplits) * kOprojBlocks, kOprojBlocks, 1};
}
static_assert(oproj_index(kOprojRowCtas - 1) == kOprojRowCtas - 1 && oproj_index(kTokens) == kOprojRowCtas &&
                  oproj_index(kGrid - 1) == kOprojItems - 1,
              "the OPROJ set enumerates every item once");

// ---- FINAL: one token per CTA on every CTA but the last kGrid - kTokens rows (kFinalSkip0 .. kTokens - 1: the rows
// that merge last under the SCORE share ramp, with no OPROJ item either); token = the CTA's position in that set, so
// the FINAL CTAs without an OPROJ item (which poll the mailbox from their merge on) stay kTokens - kOprojItems ----
constexpr int kFinalSkip0 = 2 * kTokens - kGrid;  // 108 (16 requests) .. 60 (13 requests)
static_assert(kFinalSkip0 >= kOprojRowCtas && kFinalSkip0 <= kTokens, "the rows without FINAL have no OPROJ item");
__host__ __device__ constexpr bool is_final_cta(int cta) { return cta < kFinalSkip0 || cta >= kTokens; }
__host__ __device__ constexpr int final_token_of(int cta) { return cta < kFinalSkip0 ? cta : cta - (kGrid - kTokens); }
static_assert(final_token_of(kFinalSkip0 - 1) == kFinalSkip0 - 1 && final_token_of(kTokens) == kFinalSkip0 &&
                  final_token_of(kGrid - 1) == kTokens - 1,
              "the FINAL set serves every token once");

// ---- non-mega stage grids (blockIdx -> mega CTA id) ----
// FIN: the row CTAs' Q-head tasks (CTAs 0 .. kTokens - 1), then the request-pair finishers (kIdxFinishBase ..).
constexpr int kFinStageCtas = kTokens + kIdxFinishers;
__host__ __device__ constexpr int fin_stage_cta(int i) { return i < kTokens ? i : kIdxFinishBase + (i - kTokens); }
// OPROJ: the OPROJ set in item order (cluster pairs = consecutive items = the two K splits of a tile).
constexpr int kOprojStageCtas = kOprojItems;
__host__ __device__ constexpr int oproj_stage_cta(int i) { return i < kOprojRowCtas ? i : kTokens + (i - kOprojRowCtas); }
// FINAL: token t's CTA (the inverse of final_token_of).
__host__ __device__ constexpr int final_stage_cta(int token) { return token < kFinalSkip0 ? token : token + (kGrid - kTokens); }
__host__ __device__ constexpr bool stage_maps_exact() {
  for (int i = 0; i < kOprojStageCtas; ++i)
    if (!has_oproj_item(oproj_stage_cta(i)) || oproj_index(oproj_stage_cta(i)) != i) return false;
  for (int t = 0; t < kTokens; ++t)
    if (!is_final_cta(final_stage_cta(t)) || final_token_of(final_stage_cta(t)) != t) return false;
  for (int i = 0; i < kFinStageCtas; ++i) {
    const int c = fin_stage_cta(i);
    if (!(is_row_cta(c) || finish_task(c).nh != 0) || (i >= kTokens && finish_task(c).nh == 0)) return false;
  }
  return true;
}
static_assert(stage_maps_exact() && kIdxFinishBase >= kTokens, "the stage grids enumerate their roles' CTAs once");

// ---- shared-memory page ring and scratch ---------------------------------------------------
constexpr int kRingSlots = 4;
constexpr uint32_t kRingBytes = kRingSlots * kSlotBytes;  // 128 KB
static_assert(kMaxItemTiles * kMaxItemBlocks <= kRingSlots * kBlocksPerSlot && kQBlocks <= kRingSlots * kBlocksPerSlot,
              "a PROJ item's weights fit the ring");
static_assert(kOprojBlocks <= kRingSlots * kBlocksPerSlot, "an OPROJ item's weights fit the ring");
// Scratch: the PROJ activation image (K-major SW128, [block][token][128 B]) and its scale atoms.
constexpr uint32_t kActImage = 0;
constexpr uint32_t kActImageBytes = kMaxItemBlocks * kTokens * 128;
constexpr uint32_t kActScale = kActImageBytes;  // [block][512 B]
constexpr uint32_t kWeightScale = kActScale + kMaxActAtoms * kSfAtomBytes;  // [tile][block][512 B]
constexpr uint32_t kProjScratchBytes = kWeightScale + kMaxItemTiles * kMaxItemBlocks * kSfAtomBytes;
// OPROJ's 8 O scale atoms start at kActScale (over PROJ's weight scale atoms, free by then).
static_assert(kActScale + kOprojBlocks * kSfAtomBytes <= kProjScratchBytes, "the O scale atoms fit");
// SCORE streams its KI pages through kKiBufs single-page buffers, kKiBufsPerGroup per worker group (page k of
// the CTA's range -> group k % kGroups, buffer k % kKiBufs, refilled by its own group): kKiRingBufs in the ring's
// region (free once PROJ released the slots), kKiSideBufs in the PROJ region of the scratch (free once the
// workers staged the QI tiles).
constexpr int kKiBufsPerGroup = 3;  // long ranges are HBM-bound: 12 pages in flight per CTA keep the stream at the floor
constexpr int kKiBufs = kGroups * kKiBufsPerGroup;  // 12
constexpr int kKiRingFit = int(kRingBytes / kKiPageStride);  // 14
constexpr int kKiRingBufs = kKiBufs < kKiRingFit ? kKiBufs : kKiRingFit;  // 12: every buffer in the ring's region
constexpr int kKiSideBufs = kKiBufs - kKiRingBufs;            // 0
constexpr uint32_t kKiSide = 0;
constexpr uint32_t kKiSideEnd = kKiSide + kKiSideBufs * kKiPageStride;
static_assert(kKiPageStride % 1024 == 0, "the KI buffers keep the 128B-swizzle alignment");
// SCORE (after PROJ's region and the side KI buffers, so its page table can be staged at the entry):
// the segments' QI tiles [8 rows][128 B] K-major SW128, the range's physical KI
// pages, per-warp row maxima.
constexpr uint32_t kScoreN = 8;  // MMA N: the 8 QI rows (TS form, M = 128, N = 8: no zero-padded rows)
constexpr uint32_t kQiTile = kProjScratchBytes > kKiSideEnd ? kProjScratchBytes : kKiSideEnd;
constexpr uint32_t kQiTileBytes = kScoreN * 128;
constexpr uint32_t kScorePages = kQiTile + kMaxScoreSegs * kQiTileBytes;  // int [kMaxScorePagesPerCta]
constexpr uint32_t kScoreMaxima = (kScorePages + kMaxScorePagesPerCta * 4 + 15) / 16 * 16;  // f32 [2][4][4][8]
constexpr uint32_t kScoreScratchEnd = kScoreMaxima + 2 * kGroups * kGroupWarps * kRows * 4;
// ATTN (after SCORE, from offset 0): Q tile, then either the joint items' K / V / P images (16 KB each) and
// column partials, or the group items' four V images, P images (2 KB each) and partials (512 B each); then
// OPROJ's Wo scale atoms (loaded while ATTN runs, after its region).
constexpr uint32_t kAttnScratchBytes = 16384 + 4 * (16384 + 2048 + 512) + kMaxItemTiles * kMaxItemBlocks * kSfAtomBytes;
constexpr uint32_t kScratchBytes = kScoreScratchEnd > kAttnScratchBytes ? kScoreScratchEnd : kAttnScratchBytes;
constexpr uint32_t kDynamicSmem = kRingBytes + kScratchBytes;
constexpr uint32_t kDynamicSmemAlloc = kDynamicSmem + 1024;  // slack to 1024-align the ring
static_assert(kDynamicSmemAlloc + 4096 <= 232448, "dynamic plus static shared memory fits");
static_assert(kActImageBytes % 1024 == 0, "every operand image keeps 1024-byte alignment");

// ---- tensor memory (one allocation of 512 columns per CTA) -------------------------------------
constexpr uint32_t kTmemCols = 512;
// PROJ / OPROJ: scale columns, then one accumulator (kTokens columns) per tile of the item, each issued by its
// own thread over the tile's K blocks in order (one FP32 accumulation chain per tile).
// Scale columns: tile t's block b at 4 (t kMaxItemBlocks + b) (OPROJ: one tile of 8 blocks, the same 32 columns).
constexpr uint32_t kTmemProjSfa = 0;  // weight scales, 4 columns per (tile, K128 block)
constexpr uint32_t kTmemProjSfb = kTmemProjSfa + 4 * kMaxItemTiles * kMaxItemBlocks;  // activation scales, the same
constexpr uint32_t kTmemProjAcc = kTmemProjSfb + 4 * kMaxItemTiles * kMaxItemBlocks;  // tile t at + kTmemProjTile t
constexpr uint32_t kTmemProjTile = 128;
constexpr int kMaxProjParts = kMaxItemTiles;  // issuing parts = tiles
// 8-block items: weight blocks 4..7 as A operands in tensor memory (block 4 + j at kTmemProjW + 32 j, column c = K bytes
// 4c .. 4c + 3), moved there by tcgen05.cp once they land, so that ring slots 2..3 take the activation's box 1.
constexpr uint32_t kTmemProjW = 256;
static_assert(kTmemProjAcc + kTmemProjTile <= kTmemProjW && kTmemProjW + kXqBoxBlocks * 32 <= kTmemCols,
              "the 8-block items' upper weight blocks fit tensor memory after the accumulator");
static_assert(uint32_t(kXqBoxBlocks) * kTokens * 128 <= 2 * kSlotBytes, "box 1 fits ring slots 2..3");
static_assert(kTokens <= int(kTmemProjTile) && kTmemProjAcc + kMaxItemTiles * kTmemProjTile <= kTmemCols,
              "PROJ tensor memory fits");
static_assert(kOprojBlocks <= kMaxItemTiles * kMaxItemBlocks, "OPROJ scale columns fit PROJ's");
// SCORE: per worker group two operand slots (128 keys x 128 E4M3 dims = 32 columns each: page n + 1 is
// decoded during page n's product) and two accumulators (kScoreN columns), after PROJ's columns.
constexpr uint32_t kTmemAttn = 0;  // ATTN: S, then O, of one item (128 columns; after PROJ, before OPROJ)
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
constexpr int kCntOReady = 5;
constexpr int kCntOprojDone = 6;
constexpr int kCntXqReady = 7;
// PROJ partials of head slot h complete: one release arrival per K split of the head (6 or 12 per call).
constexpr int kCntPartReady0 = 8;
// The rows of request b merged (o_out / o_sf_out written): one release arrival per row CTA of the request (8 per call).
// A second copy of XqReady (14..16 requests): every NORM CTA releases both (one fence, two relaxed adds), the odd PROJ
// CTAs poll the second, so the line taking the NORM arrivals has half the pollers. 13 requests keep the single copy.
constexpr bool kTwoXqReadyCopies = kBatch != 13;
constexpr int kCntXqReady1 = 28;
static_assert(kCntPartReady0 + kHeadSlots <= kCntXqReady1 && kCntXqReady1 < 32, "the second XqReady line is free");
constexpr int kCntOReadyReq0 = 32;
// A second copy of every request's OReady counter (14..16 requests): each row CTA releases both copies (one fence, two
// relaxed adds) and the OPROJ tiles of odd index poll the second, so every counter line has half the pollers while the
// merges' arrivals land on it. 13 requests keep the single copy (accepted schedule).
constexpr bool kTwoOReadyCopies = kBatch != 13;
constexpr int kCntOReadyReq1 = 48;
constexpr int kCounterLines = 64;
static_assert(kCntOReadyReq0 + kBatch <= kCntOReadyReq1 && kCntOReadyReq1 + kBatch <= kCounterLines,
              "the two OReady copies take one counter line per request each");
static_assert(kCntPartReady0 + kHeadSlots <= kCntOReadyReq0 && kCntOReadyReq0 + kBatch <= kCounterLines,
              "one counter line per head slot and per request");
constexpr size_t kEpochs = kCounters + kCounterLines * kLine;  // u64 per CTA
constexpr size_t kError = kEpochs + kGrid * 8;                 // u32[8] deadline report
constexpr size_t kQ8 = 32768;                                   // e4m3 [kTokens][16][128]
constexpr size_t kQi8 = kQ8 + size_t(kTokens) * kHeads * kHeadDim;  // e4m3 [kTokens][128]
constexpr size_t kScores = kQi8 + size_t(kTokens) * kHeadDim;  // f32 [kTokens][8192] (diagnostics)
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
// Q records: the same 16 B format per (token, head, m), written by the Q finishers, polled by ATTN.
constexpr size_t kQRec = kQiRec + kQiRecBytes;
constexpr size_t kQRecBytes = size_t(kTokens) * kHeads * (kHeadDim / 8) * 16;
// ATTN split partials as tagged records, polled by the COMBINE CTA of each head.
constexpr size_t kSplitORec = (kQRec + kQRecBytes + 127) / 128 * 128;
constexpr size_t kSplitORecBytes = size_t(kTokens) * kTopK * kHeads * (kHeadDim / 2) * 8;
constexpr size_t kSplitStatRec = kSplitORec + kSplitORecBytes;
constexpr size_t kSplitStatRecBytes = size_t(kTokens) * kTopK * kHeads * 16;
// O image as tagged records: per (row, head) block of 128 payload + 4 scale bytes = 33 words, 11
// records of {3 words, epoch}.
constexpr int kORecsPerBlock = 11;
constexpr size_t kORec = (kSplitStatRec + kSplitStatRecBytes + 127) / 128 * 128;
constexpr size_t kORecBytes = size_t(kTokens) * kHeads * kORecsPerBlock * 16;
// MXFP8 activation as tagged records: per (token, K128 block) 128 payload bytes in K order (word w =
// K bytes 4w .. 4w + 3) + 4 UE8M0 scale bytes = 33 words = 11 records {3 words, epoch}, written by
// the NORM CTAs, polled by PROJ.
constexpr int kXqBlocks = kHiddenBlocks;  // 48 blocks per token
constexpr size_t kXqRec = kORec + kORecBytes;
constexpr size_t kXqRecBytes = size_t(kTokens) * kXqBlocks * kORecsPerBlock * 16;
// Page scores as 8 B records {fp32, epoch} [kTokens rows][8192 pages], written by SCORE, polled by TOPK.
constexpr size_t kScoreRec = (kXqRec + kXqRecBytes + 127) / 128 * 128;
constexpr size_t kScoreRecBytes = size_t(kTokens) * kMaxPages * 8;
// PROJ partials as FP32 [head slot][K split][token][row] (untagged): each split CTA releases its head's
// partial counter after storing them; the head finishers acquire it, then read every partial once.
constexpr size_t kPartRec = (kScoreRec + kScoreRecBytes + 127) / 128 * 128;
constexpr size_t kPartRecBytes = size_t(kHeadSlots) * kMaxSplits * kTokens * kTileM * 4;
// The activation's UE8M0 scales as one 128x4 atom per K128 block (rows = tokens), written by the
// NORM CTAs and bulk-copied by PROJ next to the activation image (arena kXq, read by TMA).
constexpr size_t kXqAtoms = (kPartRec + kPartRecBytes + 127) / 128 * 128;
constexpr size_t kXqAtomsBytes = size_t(kHiddenBlocks) * kSfAtomBytes;
// OPROJ split-0 partials: 8 B records {fp32, epoch} per (tile, token, channel), polled by the reducer.
constexpr size_t kOprojPart = (kXqAtoms + kXqAtomsBytes + 127) / 128 * 128;
constexpr size_t kOprojPartBytes = size_t(kWoTiles) * 2 * (kTokens / 8) * 3 * kTileM * 16;  // [tile][split] records
// The O image's UE8M0 scales once more per request pair, as the OPROJ B-scale atoms of the pair's 16 tokens: [pair]
// [head][512 B], token 16 q + i at byte 16 i + group (the 128x4 atom layout of rows 0..15), written by the merges.
constexpr size_t kOPairSf = (kOprojPart + kOprojPartBytes + 127) / 128 * 128;
constexpr size_t kOPairSfBytes = size_t(kReqPairs) * kHeads * kSfAtomBytes;
// OPROJ pair arrivals: u64 per (Wo tile, request pair), one arrival per K split per call (the second arriver adds and
// publishes the pair's chunks).
constexpr size_t kOprojPairCnt = (kOPairSf + kOPairSfBytes + 127) / 128 * 128;
constexpr size_t kOprojPairCntBytes = size_t(kWoTiles) * 8 * 8;
// Non-mega stage kernels. The call epoch (the record tags of the FIN stage's QI records and the SCORE stage's score
// records, as in the mega; no stage polls them): one u64 word, zeroed with the arena, advanced once per call by the NORM
// stage (the first stage: the previous call is complete) and read by the later stages after their griddepcontrol.wait.
constexpr size_t kCallEpoch = (kOprojPairCnt + kOprojPairCntBytes + 127) / 128 * 128;
constexpr size_t kCallEpochBytes = kLine;
// The TOPK stage's selection for the ATTN stage (formerly the row CTA's shared memory): per row CTA int [64] = the 16
// selected logical pages (slot order, -1 padded), their 16 physical pages.
constexpr int kTopkSelInts = 64;
constexpr int kTopkSelPhys = kTopK;
constexpr size_t kTopkSel = (kCallEpoch + kCallEpochBytes + 127) / 128 * 128;
constexpr size_t kTopkSelBytes = size_t(kGrid) * kTopkSelInts * 4;
constexpr size_t kBytes = (kTopkSel + kTopkSelBytes + 4095) / 4096 * 4096;
}  // namespace arena

}  // namespace attention_b13_16::ATTENTION_NS

namespace attention_b13_16::ATTENTION_NS {
static_assert(kMaxScorePagesPerCta >= (kBatch * (kMaxPages - 1) + kDelaySum + kGrid - 1) / kGrid + 1 + kRampPages + 1,
              "the balanced SCORE ranges (with the long-range ramp) fit the page table staging");
}  // namespace attention_b13_16::ATTENTION_NS
