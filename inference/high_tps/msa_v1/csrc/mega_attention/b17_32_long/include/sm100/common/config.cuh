/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// Request-count-dependent geometry, arena layout and static work schedule of the MiniMax-M3.1 TP4
// decode Attention tensor-core mega kernel (17 to 32 requests per call).
//
// The kernel is a persistent 148-CTA grid. Every CTA runs a fixed chain of OPs (NORM -> PROJ ->
// QKFIN -> SCORE -> TOPK -> ATTN -> COMBINE -> OPROJ -> FINAL, each gated by its role). The
// producer warp streams weight blocks and cache pages into a shared-memory ring, the issue warp
// drives the tensor cores (tcgen05, accumulators in tensor memory) and four worker groups convert,
// stage and reduce. All sides enumerate the same item sequence through the pure functions below.
//
// Row r < kGrid ("primary") runs on CTA r. Once the 8 B rows exceed the grid, row kGrid + o
// ("overflow", o < kOverflowRows) is the second row of CTA o (its owner): its Q heads, TOPK, 16
// split slots and merge all run there, after the primary row's.
#pragma once

#include "params.cuh"

// Each translation unit instantiates the kernel for one request count: MEGA_ATTENTION_BATCH selects
// the role table and the arena layout; the code lives in namespace
// mega_attention_b17_32_long::batch<N>.
#ifndef MEGA_ATTENTION_BATCH
#error "define MEGA_ATTENTION_BATCH (requests per call) before including the mega kernel"
#endif
#define MEGA_ATTENTION_NS_CAT2(a, b) a##b
#define MEGA_ATTENTION_NS_CAT(a, b) MEGA_ATTENTION_NS_CAT2(a, b)
#define MEGA_ATTENTION_NS MEGA_ATTENTION_NS_CAT(batch, MEGA_ATTENTION_BATCH)

namespace mega_attention_b17_32_long::MEGA_ATTENTION_NS {

// ---- requests and tokens ---------------------------------------------------------
// One request has kRows = 8 physical rows (Q <= 8 valid tokens at the tail); request b owns rows 8
// b .. 8 b + 7.
constexpr int kBatch = MEGA_ATTENTION_BATCH;
static_assert(kBatch >= kMinBatch && kBatch <= kMaxBatch,
              "this tensor-core mega kernel serves 17 to 32 requests per call");
constexpr int kTokens = kRows * kBatch; // 136 .. 256: the N of every projection MMA
static_assert(kTokens <= mailbox::kMtTokens, "the multi-token mailbox holds every token");
// Primary rows (one per CTA) and overflow rows (rows kGrid .. kTokens - 1, owner CTA = row -
// kGrid).
constexpr int kPrimaryRows = kTokens < kGrid ? kTokens : kGrid; // 136 .. 148
constexpr int kOverflowRows = kTokens - kPrimaryRows;           // 0 .. 108
static_assert(kOverflowRows <= kPrimaryRows, "an owner CTA holds one overflow row");

// ---- NORM: one CTA per token, on the last kNormCtas CTAs (two tokens per CTA once the tokens
// exceed the grid: CTA c takes tokens c - kNormCtaBase and c - kNormCtaBase + kNormCtas). The
// token's K32 groups are quantized by four worker threads each, in kNormPasses passes over the 512
// workers.
constexpr int kNormCtas = kPrimaryRows;
constexpr int kNormCtaBase = kGrid - kNormCtas;
constexpr int kNormSliceK = kHidden;                   // one slice: the whole token
constexpr int kNormGroupsPerPass = kWorkerThreads / 4; // 128 K32 groups (4 threads x 8 values each)
constexpr int kNormPasses = (kNormSliceK / 32 + kNormGroupsPerPass - 1) / kNormGroupsPerPass; // 2
__host__ __device__ constexpr int norm_tokens(int cta) {
  return cta < kNormCtaBase ? 0 : (cta - kNormCtaBase + kNormCtas < kTokens ? 2 : 1);
}

// ---- PROJ: one item (head tile, K split) per CTA 0 .. kProjItems - 1 ----------------------------
// The QI / KI tiles of the indexer critical path come first, then the 16 Q heads, K and V: one tile
// per item in 6 K splits of 8 K128 blocks. The activation streams through the ring (one K128 block
// of every token, kTokens x 128 B, up to 32 KB, per ring item); the weight blocks go through kWBufs
// scratch buffers (see kWImage). The QI / KI tiles run in 12 K splits of 4 blocks: their items
// finish (and their partials land) well ahead of the 8-block items, so the QI records (which gate
// SCORE's start) and the KI rows are finished early and the finishers' second heads (K / V) start
// as soon as their own partials land.
constexpr int kIdxSplits = 12, kIdxBlocks = kHiddenBlocks / kIdxSplits; // 4
constexpr int kQSplits = 6, kQBlocks = kHiddenBlocks / kQSplits;        // 8
constexpr int kKvSplits = kQSplits;                                     // K and V as the Q heads
constexpr int kIdxItems = 2 * kIdxSplits;                               // 24
constexpr int kQItems = (kHeads + 2) * kQSplits; // 108: Q heads 0..15, K (16), V (17)
constexpr int kProjItems = kIdxItems + kQItems;  // 132
constexpr int kMaxSplits = kIdxSplits;
constexpr int kItemBlocks =
    kQBlocks; // K blocks of the largest item (the scratch and tensor-memory layouts)
static_assert(kIdxBlocks * kIdxSplits == kHiddenBlocks && kIdxBlocks <= kItemBlocks &&
                  kQBlocks == kItemBlocks,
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
  return cta < kIdxItems ? ProjItem{kHeadQi + cta / kIdxSplits, cta % kIdxSplits,
                                    (cta % kIdxSplits) * kIdxBlocks, kIdxBlocks}
                         : ProjItem{(cta - kIdxItems) / kQSplits, (cta - kIdxItems) % kQSplits,
                                    ((cta - kIdxItems) % kQSplits) * kQBlocks, kQBlocks};
}
// Ring items of an item: one per K128 block (the block's activation of every token; the weights
// stream through the scratch, see kWImage).
__host__ __device__ constexpr int proj_slots(const ProjItem &it) { return it.blocks; }
__host__ __device__ constexpr int head_splits(int head) {
  return head < kHeadQi ? kQSplits : kIdxSplits;
}
// The activation's UE8M0 scale atoms: one 128x4 atom per (K128 block, 128-token tile).
constexpr int kTokenTiles = (kTokens + kTileM - 1) / kTileM;                  // 2
constexpr uint32_t kActBlockAtomBytes = uint32_t(kTokenTiles) * kSfAtomBytes; // per K128 block

// ---- head finishers -----------------------------------------------------------------------------
// The Q heads: every row CTA finishes the 16 Q heads of its own primary row's token (warp w: head
// w) into its Q stash, the Q tile its ATTN reads, and an owner CTA its overflow row's token into a
// second stash (after its PROJ item, while the QI records it stages for SCORE are on their way).
// The indexer and cache heads: two CTAs per group of kFinGroupRequests requests (the 32 tokens of
// requests 4 j .. 4 j + 3; the last group may hold fewer) on the CTAs past the PROJ items: CTA
// kIdxFinishBase + 2 j + h finishes the group's tokens 2 w + h (warp w, one token each) in three
// phases: QI first (SCORE waits for the QI records: one token per warp, its 12 split partials in
// one round trip), then K and V (every row's local page waits for them), then KI.
constexpr int kFinGroupRequests = 4;
constexpr int kFinGroupTokens = kFinGroupRequests * kRows;                       // 32
constexpr int kFinGroups = (kBatch + kFinGroupRequests - 1) / kFinGroupRequests; // 5 .. 8
constexpr int kFinCtasPerGroup = 2;
constexpr int kIdxFinishBase = kProjItems;
constexpr int kIdxFinishers = kFinCtasPerGroup * kFinGroups;
static_assert(kIdxFinishBase + kIdxFinishers <= kGrid, "the finisher CTAs follow the PROJ items");
static_assert(kFinCtasPerGroup * kWorkerWarps == kFinGroupTokens, "one token per finisher warp");
struct FinishTask {
  int half, nh, group; // nh = 0: no task; half: the group's tokens 2 w + half
};
__host__ __device__ constexpr FinishTask finish_task(int cta) {
  return cta >= kIdxFinishBase && cta < kIdxFinishBase + kIdxFinishers
             ? FinishTask{(cta - kIdxFinishBase) % kFinCtasPerGroup, 4,
                          (cta - kIdxFinishBase) / kFinCtasPerGroup}
             : FinishTask{0, 0, 0};
}
// Tokens of a task's group: 32, or fewer for the last group.
__host__ __device__ constexpr int group_tokens(int group) {
  return kTokens - kFinGroupTokens * group < kFinGroupTokens ? kTokens - kFinGroupTokens * group
                                                             : kFinGroupTokens;
}
// Arrivals per call on the cache-row counters: one per finisher CTA after its KI rows, one after
// its K and V rows.
constexpr int kKiReadyArrivals = kIdxFinishers;
constexpr int kKvReadyArrivals = kIdxFinishers;

// ---- SCORE: history pages 0 .. P_b - 2 of every request with P_b > 16 pages, streamed page by
// page through the KI buffers. Request blocks: every such request owns a contiguous block of CTAs
// (one, plus its share of the others in proportion to its pages) and splits its pages evenly over
// them, so a CTA's range lies inside one request; with equal lengths the blocks differ by one CTA,
// and the requests of the larger blocks finish early (their TOPK and ATTN overlap the others'
// streams). Balanced ranges: the CTAs split the concatenated history pages (a range meets at most
// two requests: two segments, streamed as one sequence) in proportion to their start (the row CTAs
// start late, the finisher CTAs later still, and take correspondingly fewer pages, see
// score_cut32). Balanced ranges are used whenever every scored request exceeds a range by at least
// two pages, request blocks otherwise.
__host__ __device__ inline int history_pages(int kv) {
  const int pages = (kv + kPage - 1) / kPage;
  return pages > kTopK ? pages - 1 : 0;
}
// First page that may hold rows written by this call, and the pages row r of a request can see.
__host__ __device__ inline int new_row_page(int kv) { return (kv - kRows) / kPage; }
__host__ __device__ inline int visible_pages(int kv, int r) { return (kv - kRows + r) / kPage + 1; }
// ---- CP4: the per-request context-parallel indexer. A request with at least kCp4MinPages history
// pages is scored context-parallel: rank r scores the request's history pages 4 j + r for all four
// index heads (one KI decode, MMA N = 32: 4 heads x 8 rows; the other heads' QI arrive from their
// owners as 16 B LL records in the peer-exchange region) and sends each page's scores of index head
// h to the head's owner as they are reduced (16 B LL records {two rows' FP32 scores, epoch} in the
// owner's peer-exchange copy; its own head's into its arena): the owner ranks every page of its
// head with the head-sharded selection over the gathered FP32 scores (the same keys: FP32 score
// descending, lower page first), so the TopK and everything after it is the head-sharded result,
// bitwise. The mode is a pure function of the request's own kv. The threshold, a build parameter
// (MEGA_ATTENTION_CP4_MIN_PAGES, which the long build of this extension,
// inference/high_tps/msa_v1/mega_attention/_build.py, defines): CP4 costs a request one QI hop
// ahead of its SCORE pages and one score hop ahead of its TOPK and saves three quarters of its KI
// pages on every rank; the host routes the calls that reach it to this build (the API's cp4_rule).
#ifndef MEGA_ATTENTION_CP4_MIN_PAGES
#error "the long build defines MEGA_ATTENTION_CP4_MIN_PAGES (mega_attention/_build.py)"
#endif
constexpr int kCp4MinPages = MEGA_ATTENTION_CP4_MIN_PAGES;
constexpr int kCp4Local = kMaxPages / kWorld; // 2048: score records per index head of a CP4 row
static_assert(kCp4MinPages > kTopK, "a CP4 row ranks more than 16 pages (select_cp4)");
__host__ __device__ inline bool cp4_request(int kv) { return history_pages(kv) >= kCp4MinPages; }
// Rank r's pages 4 j + r below n.
__host__ __device__ inline int cp4_local_pages(int n, int r) {
  return n > r ? (n - r + kWorld - 1) / kWorld : 0;
}
// The pages a rank scores of a request (its SCORE share; this rank's local pages for a CP4
// request).
__host__ __device__ inline int scored_pages(int kv, int rank) {
  const int n = history_pages(kv);
  return cp4_request(kv) ? cp4_local_pages(n, rank) : n;
}
// The first range index of a segment whose page may hold this call's rows (KiReady), in the
// segment's index space.
__host__ __device__ inline int fresh_index(int kv, bool cp4, int rank) {
  const int f = new_row_page(kv);
  return cp4 ? (f - rank + kWorld - 1) / kWorld : f;
}
// A request's block has more than (kGrid - kBatch) * pages / total CTAs, so its CTAs hold fewer
// than total / (kGrid - kBatch) pages each (the balanced ranges: see the static_assert at the end
// of this file).
constexpr int kMaxScorePagesPerCta =
    (kBatch * (kMaxPages - 1) + kGrid - kBatch - 1) / (kGrid - kBatch);
struct ScoreSeg {
  int request, first, count,
      local; // pages first .. first + count - 1 of request; local = offset in the CTA range
  int cp4;   // a CP4 request: first / count index this rank's pages 4 j + rank (see cp4_request)
};
constexpr int kMaxScoreSegs = 2; // a CTA's SCORE range meets at most two requests (score_work)
struct ScoreWork {
  int segs, pages;
  ScoreSeg seg[kMaxScoreSegs];
};
// The CTAs that start SCORE late: the row CTAs by about kRowDelayPages pages' time, the finisher
// CTAs (QI, K and V, KI of 16 tokens) by about kFinDelayPages; the other CTAs ("free": no row, no
// finisher task) start at once. Balanced ranges give CTA c the share max(0, X - d(c)) with X chosen
// so the shares cover every page: a piecewise-linear split (the finishers take none while X <
// kFinDelayPages, the row CTAs none while X < kRowDelayPages).
constexpr int kRowDelayPages = 4;
constexpr int kFinDelayPages =
    48; // QI, K + V, KI of 16 tokens, then a row CTA's Q heads (long kv: L2 misses)
constexpr int kBlockDelayPages = 4; // request blocks (block_cut32)
static_assert(kFinDelayPages >= kRowDelayPages, "the finishers start after the row CTAs");
__host__ __device__ constexpr int q_finishers_below(int cta) {
  return cta < kIdxFinishBase
             ? 0
             : (cta < kIdxFinishBase + kIdxFinishers ? cta - kIdxFinishBase : kIdxFinishers);
}
// The three start classes: the finishers, the other row CTAs and the free CTAs (below CTA c:
// q_finishers_below(c), row_ctas_below(c) and the rest).
__host__ __device__ constexpr int row_ctas_below(int cta) {
  return (cta < kPrimaryRows ? cta : kPrimaryRows) -
         q_finishers_below(cta < kPrimaryRows ? cta : kPrimaryRows);
}
constexpr int64_t kSplitFins = kIdxFinishers, kSplitRows = row_ctas_below(kGrid),
                  kSplitFree = kGrid - kSplitFins - kSplitRows;
static_assert(kSplitRows > 0 && kSplitFree >= 0, "the classes partition the grid");
constexpr int64_t kDelaySum =
    int64_t(kRowDelayPages) * kSplitRows + int64_t(kFinDelayPages) * kSplitFins;
// The SCORE split in 32-bit arithmetic: every intermediate stays below 2^31 (at most kGrid times
// the pages plus the delay sum), so score_work, a called routine of cold code at the head of every
// call, needs no 64-bit division.
static_assert(int64_t(kGrid) * (int64_t(kBatch) * (kMaxPages - 1) + kDelaySum + kGrid) <
                  (int64_t(1) << 31),
              "the SCORE split fits 32-bit arithmetic");
// X = num / den for a total of `total` history pages.
__device__ __forceinline__ void score_x32(int total, int &num, int &den) {
  constexpr int kDr = kRowDelayPages, kDf = kFinDelayPages, kFree = int(kSplitFree),
                kRowsC = int(kSplitRows);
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
// First page of CTA c's balanced range (non-decreasing in c; 0 at c = 0, total at c = kGrid).
__device__ __forceinline__ int score_cut32(int cta, int num, int den) {
  const int fins = q_finishers_below(cta), rows = row_ctas_below(cta), free = cta - fins - rows;
  const int row_share = num - kRowDelayPages * den, fin_share = num - kFinDelayPages * den;
  return (free * num + rows * (row_share > 0 ? row_share : 0) +
          fins * (fin_share > 0 ? fin_share : 0)) /
         den;
}
// Request blocks: the first page of the block's j-th CTA (block of m CTAs from c0, n pages); the
// late CTAs of the block (finishers) take kBlockDelayPages pages fewer while the request's pages
// allow it (a block's late CTAs start with its other CTAs' first pages in flight: a smaller offset
// than the balanced split's).
__device__ __forceinline__ int block_cut32(int n, int m, int c0, int j) {
  constexpr int kD = kBlockDelayPages;
  const int q0 = q_finishers_below(c0), qb = q_finishers_below(c0 + m) - q0,
            qj = q_finishers_below(c0 + j) - q0;
  if (qb > 0 && qb < m && n >= kD * (m - qb) && (n + kD * qb + m - 1) / m < kMaxScorePagesPerCta)
    return (j * (n + kD * qb) - m * kD * qj) / m;
  return n * j / m;
}
// Out of line (one call per CTA and call, by the issue warp): its index arithmetic stays out of the
// kernel's register allocation. Its request loops are rolled and its arithmetic is 32-bit
// (score_x32 ..): it runs once per call as cold code, fetched at every call, so its size matters
// more than its loop overhead.
__device__ __noinline__ void score_work(const int *kv, int cta, int rank, ScoreWork *out) {
  int total = 0, requests = 0, fewest = 0x7fffffff;
#pragma unroll 1
  for (int b = 0; b < kBatch; ++b) {
    const int n = scored_pages(kv[b], rank);
    total += n;
    requests += n > 0 ? 1 : 0;
    if (n > 0 && n < fewest)
      fewest = n;
  }
  ScoreWork w{0, 0, {}};
  int num = 0, den = 1;
  score_x32(total, num, den);
  // Balanced ranges: every scored request exceeds a range by at least two pages, so a range meets
  // at most two.
  if (total > 0 && fewest >= (num + den - 1) / den + 1 + 2) {
    const int lo = score_cut32(cta, num, den), hi = score_cut32(cta + 1, num, den);
#pragma unroll 1
    for (int b = 0, base = 0; b < kBatch; ++b) {
      const int n = scored_pages(kv[b], rank);
      const int s0 = lo > base ? lo : base, s1 = hi < base + n ? hi : base + n;
      if (s0 < s1) { // constant indices: the work stays in registers
        const int c4 = cp4_request(kv[b]) ? 1 : 0;
        if (w.segs == 0)
          w.seg[0] = ScoreSeg{b, s0 - base, s1 - s0, s0 - lo, c4};
        else
          w.seg[1] = ScoreSeg{b, s0 - base, s1 - s0, s0 - lo, c4};
        ++w.segs;
      }
      base += n;
    }
    w.pages = hi - lo;
    *out = w;
    return;
  }
  const int spare = kGrid - requests;
#pragma unroll 1
  for (int b = 0, base = 0, k = 0; b < kBatch && total > 0; ++b) {
    const int n = scored_pages(kv[b], rank);
    if (n == 0)
      continue;
    const int c0 = k + spare * base / total, c1 = k + 1 + spare * (base + n) / total;
    if (cta >= c0 && cta < c1) {
      const int j = cta - c0, m = c1 - c0;
      const int lo = block_cut32(n, m, c0, j), hi = block_cut32(n, m, c0, j + 1);
      if (lo < hi) {
        w.seg[0] = ScoreSeg{b, lo, hi - lo, 0, cp4_request(kv[b]) ? 1 : 0};
        w.segs = 1;
        w.pages = hi - lo;
      }
      *out = w;
      return;
    }
    base += n;
    ++k;
  }
  *out = w;
}

// ---- TOPK + ATTN, row-centric: primary row r on CTA r (r < kPrimaryRows). The CTA selects the
// row's pages (TOPK, after its SCORE range), streams the 16 selected K / V pages through its ring
// (one split per page, four worker groups) and merges the 16 splits itself (no split records, no
// cross-CTA COMBINE) ----
__host__ __device__ constexpr bool is_row_cta(int cta) { return cta < kPrimaryRows; }
__host__ __device__ constexpr bool is_topk_cta(int cta) { return is_row_cta(cta); }
__host__ __device__ constexpr int topk_cta_row(int cta) { return cta; }

// ---- overflow rows: row kGrid + o (o < kOverflowRows) is the second row of CTA o ("owner"), which
// finishes its Q heads into a second Q stash, selects its pages (a second TOPK into shared memory)
// and streams its 16 selected pages through the same ring right after the primary row's (one
// continuous page sequence: no split records, no cross-CTA merge). The second row's products follow
// the primary row's merge (its split accumulators reuse the primary row's tensor-memory columns).
__host__ __device__ constexpr bool is_overflow_owner(int cta) { return cta < kOverflowRows; }
__host__ __device__ constexpr int overflow_row(int cta) { return kGrid + cta; }

// ---- OPROJ: one item (Wo M tile of 128 channels, token half) per CTA kOprojBase .. kGrid - 1, in
// kOprojRounds rounds of up to 128 tokens (round t: tokens 128 t ..; half s: 64 from 128 t + 64 s).
// A job (one round of one tile's token half) multiplies all 16 K128 blocks of Wo in one FP32
// accumulation chain (tc_oproj.cuh) and publishes its tokens; the job table below places the jobs.
constexpr int kOprojSplits = 2;
constexpr int kOprojBlocks = kAttnBlocks / kOprojSplits; // 8
constexpr int kOprojItems = kWoTiles * kOprojSplits;     // 96
constexpr int kOprojRounds = kTokenTiles;                // 2
constexpr int kRoundTokens = kTileM;                     // 128
// The rounds in which token half s holds rows (a job of an empty half would publish nothing): every
// round for the first half, for the second half the rounds that reach past its first 64 rows.
__host__ __device__ constexpr int half_rounds(int s) {
  return (kTokens - kOHalfTokens * s + kRoundTokens - 1) / kRoundTokens;
}
static_assert(half_rounds(0) == kOprojRounds && half_rounds(1) >= 1,
              "round 0 holds rows of both halves");
// The items run on the last kOprojItems CTAs: the CTAs past the overflow owners (at most one row
// each) reach OPROJ first, so round 0 overlaps the owners' second rows.
constexpr int kOprojBase = kGrid - kOprojItems; // 52
static_assert(kOprojBase % kOprojSplits == 0, "the two token halves of a tile are adjacent CTAs");
// OPROJ jobs (one round of one tile's token half, split = cta % 2; both CTAs of a pair share one
// tile order). The CTAs from kEarlyBase on ("early" CTAs: past the owners, at most one row each)
// run the rounds of their own tile that hold rows of their half (Wo kept in tensor memory between
// them). The tiles of the owners that hold an OPROJ item (CTAs kOprojBase .. kOverflowRows - 1,
// "late" tiles) run round 1 there, after the owners' second rows; their round 0 runs early: early
// pair q (CTAs kEarlyBase + 2 q, + 1) takes round 0 of late tile q first (an extra job). The CTAs
// below both kOprojBase and kEarlyBase hold no OPROJ item.
constexpr int kEarlyBase = kOverflowRows > kOprojBase ? kOverflowRows : kOprojBase; // 52 .. 108
constexpr int kEarlyCtas = kGrid - kEarlyBase;                                      // 40 .. 96
constexpr int kEarlyPairs = kEarlyCtas / 2;
constexpr int kLateTiles = (kEarlyBase - kOprojBase) / kOprojSplits; // 0 .. 28
static_assert(kEarlyBase % kOprojSplits == 0,
              "the early pairs and the late tiles split at a tile boundary");
static_assert(kLateTiles + kEarlyPairs == kWoTiles, "every tile's round 1 has one pair");
static_assert(kLateTiles == 0 || half_rounds(1) == kOprojRounds,
              "the late tiles hold rows in every round's halves");
// An early pair takes at most one extra job: a second one would put its own tile's round 1, the
// last tiles the FINAL CTAs wait for, a whole job behind OReady1. The late tiles past the early
// pairs (tiles kEarlyPairs .. kLateTiles - 1, "spill" tiles) run round 0 on owner pairs without an
// OPROJ item (CTAs 2 q, 2 q + 1 for tile kEarlyPairs + q), after their second row (OReady0 is long
// complete by then).
constexpr int kSpillTiles = kLateTiles > kEarlyPairs ? kLateTiles - kEarlyPairs : 0; // 0 .. 8
static_assert(2 * kSpillTiles <= kOprojBase,
              "the spill tiles' pairs are owner pairs without an OPROJ item");
struct OprojJob {
  int tile, split, round;
  bool reuse; // the previous job's tile: its Wo blocks and scales are in tensor memory
};
__host__ __device__ constexpr int oproj_extra_jobs(int cta) {
  return cta >= kEarlyBase && (cta - kEarlyBase) / 2 < kLateTiles ? 1 : 0;
}
__host__ __device__ constexpr bool is_spill_cta(int cta) { return cta < 2 * kSpillTiles; }
__host__ __device__ constexpr int oproj_jobs(int cta) {
  return cta >= kEarlyBase ? oproj_extra_jobs(cta) + half_rounds(cta % 2)
                           : (cta >= kOprojBase || is_spill_cta(cta) ? 1 : 0);
}
__host__ __device__ constexpr OprojJob oproj_job(int cta, int k) {
  return cta >= kEarlyBase
             ? (k < oproj_extra_jobs(cta)
                    ? OprojJob{(cta - kEarlyBase) / 2, cta % 2, 0, false}
                    : OprojJob{(cta - kOprojBase) / 2, cta % 2, k - oproj_extra_jobs(cta),
                               k > oproj_extra_jobs(cta)})
             : (cta >= kOprojBase
                    ? OprojJob{(cta - kOprojBase) / 2, cta % 2, kOprojRounds - 1, false}
                    : OprojJob{kEarlyPairs + cta / 2, cta % 2, 0, false});
}
// Every tile's round 0 has exactly one pair: early pair q (tile q < kLateTiles, extra job), the
// spill pairs (tiles kEarlyPairs .. kLateTiles - 1) and each early pair's own tile; round 1: the
// owners' OPROJ pairs and the early CTAs whose token half holds round-1 rows (half_rounds).
static_assert(kSpillTiles == 0 || kEarlyPairs + kSpillTiles == kLateTiles,
              "the spill tiles complete the owners' tiles");
// OReady arrivals per call: round 0 (tokens 0..127) one per row CTA below 128 after its merge;
// round 1 one per row >= 128 (the primary row CTAs 128 .. kPrimaryRows - 1 after their merge, the
// owners after their second row's merge).
constexpr int kOReadyArrivals0 = kRoundTokens;
constexpr int kOReadyArrivals1 = kTokens - kRoundTokens;
// Per token half (an OPROJ item multiplies one half of 64 rows): OReady counter (round t, half h)
// takes one arrival per row 128 t + 64 h .. of the tokens after its merge. A half without rows has
// no job (half_rounds).
__host__ __device__ constexpr int oready_rows(int t, int h) {
  return kTokens - (kRoundTokens * t + 64 * h) >= 64
             ? 64
             : (kTokens - (kRoundTokens * t + 64 * h) > 0 ? kTokens - (kRoundTokens * t + 64 * h)
                                                          : 0);
}
static_assert(oready_rows(0, 0) + oready_rows(0, 1) == kOReadyArrivals0 &&
                  oready_rows(1, 0) + oready_rows(1, 1) == kOReadyArrivals1,
              "the halves cover the rounds' rows");
static_assert(kPrimaryRows > kRoundTokens, "round 1 has primary rows");
// The job table runs every (tile, round, token half) that holds rows exactly once, each CTA's jobs
// on its own half; a reused tile is the previous job's.
__host__ __device__ constexpr bool oproj_jobs_cover() {
  int runs[kWoTiles][kOprojRounds][kOprojSplits] = {};
  for (int c = 0; c < kGrid; ++c)
    for (int k = 0, prev = -1; k < oproj_jobs(c); ++k) {
      const OprojJob j = oproj_job(c, k);
      if (j.split != c % kOprojSplits || (j.reuse && j.tile != prev))
        return false;
      ++runs[j.tile][j.round][j.split];
      prev = j.tile;
    }
  for (int t = 0; t < kWoTiles; ++t)
    for (int r = 0; r < kOprojRounds; ++r)
      for (int s = 0; s < kOprojSplits; ++s)
        if (runs[t][r][s] != (oready_rows(r, s) > 0 ? 1 : 0))
          return false;
  return true;
}
static_assert(oproj_jobs_cover(),
              "the OPROJ jobs run every (tile, round, token half) with rows once");

// ---- FINAL: one token per CTA on the last kFinalCtas CTAs (two once the tokens exceed the grid)
constexpr int kFinalCtas = kPrimaryRows;
constexpr int kFinalCtaBase = kGrid - kFinalCtas;
__host__ __device__ constexpr bool is_final_cta(int cta) { return cta >= kFinalCtaBase; }
__host__ __device__ constexpr int final_tokens(int cta) {
  return cta < kFinalCtaBase ? 0 : (cta - kFinalCtaBase + kFinalCtas < kTokens ? 2 : 1);
}
// A two-token CTA (an owner) finishes both tokens concurrently on the two halves of its workers
// (final_token_pair) when it holds an OPROJ item (its round-0 token is ready by the time its jobs
// are done) or when the CTAs past the owners are at most one per Wo tile (round 0's mailbox data
// then lands close to round 1's); otherwise one token after the other, the round-0 token while
// round 1 is still pending. The two forms group the post-norm sum of squares differently, so the
// rule is part of the numerics (and independent of the OPROJ job table).
__host__ __device__ constexpr bool final_pair(int cta) {
  return final_tokens(cta) == 2 && (kGrid - kOverflowRows <= kWoTiles || cta >= kOprojBase);
}

// ---- shared-memory page ring and scratch ---------------------------------------------------
constexpr int kRingSlots = 4;
static_assert(kIdxBlocks <= kRingSlots, "an indexer item's activation blocks fit the ring at once");
constexpr uint32_t kRingBytes = kRingSlots * kSlotBytes; // 128 KB
static_assert(kOprojBlocks <= kRingSlots * kBlocksPerSlot, "an OPROJ item's weights fit the ring");
// ATTN streams the rows' selected K / V pages (codes and scales of K and V: 18 KB) through their
// own ring over the same region: kAttnSlots page-sized slots with their own barriers (7 pages in
// flight instead of 4: a worker group's next page is copied while it works on the current one, not
// only after it released the previous one).
constexpr uint32_t kAttnSlotBytes = kKvBytes;                // 18432
constexpr int kAttnSlots = int(kRingBytes / kAttnSlotBytes); // 7
static_assert(kAttnSlotBytes % 1024 == 0 && kAttnSlots >= kRingSlots,
              "the page slots keep the 128B-swizzle alignment");
// PROJ streams its activation blocks (one K128 block of every token each, K-major SW128 [token][128
// B]) through the ring, one block per ring item (kRingSlots blocks in flight: each block is an L2
// round trip of up to 32 KB), and its weight blocks (K-major SW128 [128 rows][128 B]) through
// kWBufs scratch buffers (block b in buffer b % kWBufs, refilled once the products of block b -
// kWBufs are complete). Scratch: the weight buffers, the item's activation scale atoms
// ([block][token tile][512 B]) and weight scale atoms ([block][512 B]).
constexpr int kWBufs = kRingSlots;
constexpr uint32_t kWImage = 0;
constexpr uint32_t kActBlockBytes = uint32_t(kTokens) * 128;
constexpr uint32_t kActScale = kWImage + kWBufs * kBlockBytes;
constexpr uint32_t kWeightScale = kActScale + kItemBlocks * kActBlockAtomBytes;
constexpr uint32_t kProjScratchBytes = kWeightScale + kItemBlocks * kSfAtomBytes;
static_assert(kActBlockBytes % 1024 == 0 && kActBlockBytes <= kSlotBytes,
              "an activation block fills one ring slot");

// SCORE streams its KI pages through kKiBufs single-page buffers, kKiBufsPerGroup per worker group
// (page k of the CTA's range -> group k % kGroups, buffer k % kKiBufs, refilled by its own group),
// all in the ring's region (free once PROJ released the slots).
constexpr int kKiBufsPerGroup =
    3; // long ranges are HBM-bound: 12 pages in flight per CTA keep the stream at the floor
constexpr int kKiBufs = kGroups * kKiBufsPerGroup; // 12
constexpr int kScoreHeadEntries =
    kKiBufs; // the range entries the producer reads (its first fills: head_ready)
static_assert(kKiBufs * kKiPageStride <= kRingBytes, "every KI buffer lies in the ring's region");
static_assert(kKiPageStride % 1024 == 0, "the KI buffers keep the 128B-swizzle alignment");
// SCORE (after PROJ's region, so its page table can be staged at the entry): the segments' QI tiles
// [8 rows][128 B] K-major SW128, the range's physical KI pages, per-warp row maxima.
constexpr uint32_t kScoreN =
    8; // MMA N: the 8 QI rows (TS form, M = 128, N = 8: no zero-padded rows)
constexpr uint32_t kQiTile = kProjScratchBytes;
constexpr uint32_t kQiTileBytes = kScoreN * 128;
constexpr uint32_t kScorePages =
    kQiTile + kMaxScoreSegs * kQiTileBytes; // int [kMaxScorePagesPerCta]
constexpr uint32_t kScoreMaxima =
    (kScorePages + kMaxScorePagesPerCta * 4 + 15) / 16 * 16; // f32 [2][4][4][8]
constexpr uint32_t kScoreScratchEnd = kScoreMaxima + 2 * kGroups * kGroupWarps * kRows * 4;
// CP4 segments: their QI tiles [32 rows: head-major, 8 rows each][128 B] K-major SW128 and the
// per-warp maxima of their 32 columns, in the PROJ weight buffers' region (free once the CTA's PROJ
// is done; TOPK's page table takes it only after SCORE; the Q stashes at 40960 stay clear).
constexpr uint32_t kCp4QiTile = 16384;
constexpr uint32_t kCp4QiTileBytes = 4 * kScoreN * 128; // 4096
constexpr uint32_t kCp4Maxima =
    kCp4QiTile + kMaxScoreSegs * kCp4QiTileBytes; // f32 [2][4 groups][4 warps][32]
constexpr uint32_t kCp4MaximaEnd = kCp4Maxima + 2 * kGroups * kGroupWarps * 32 * 4;
static_assert(kCp4QiTile % 1024 == 0 && kCp4MaximaEnd <= 40960,
              "the CP4 SCORE scratch lies before the Q stashes");
// ATTN (after SCORE, from offset 0): Q tile, the merge state, then the group items' four V images
// (16 KB each) and P images (2 KB each); then FINAL's warp sums (64 B at tc_oproj.cuh kWarpSq,
// past OPROJ's alternate staging, which ends with the P images; tc_oproj.cuh asserts the fit).
// The scratch is ATTN's region; SCORE's ends inside it.
constexpr uint32_t kAttnScratchBytes = 16384 + 4 * (16384 + 2048) + 64;
constexpr uint32_t kScratchBytes = kAttnScratchBytes;
static_assert(kScoreScratchEnd <= kScratchBytes, "SCORE's scratch lies inside ATTN's");
constexpr uint32_t kDynamicSmem = kRingBytes + kScratchBytes;
constexpr uint32_t kDynamicSmemAlloc = kDynamicSmem + 1024; // slack to 1024-align the ring
static_assert(kDynamicSmemAlloc + 4096 <= 232448, "dynamic plus static shared memory fits");

// ---- tensor memory (one allocation of 512 columns per CTA) -------------------------------------
constexpr uint32_t kTmemCols = 512;
// PROJ / OPROJ: the weight scale columns (4 per K128 block), the operand scale columns (4 per K128
// block and 128-token tile: an N > 128 MMA reads its B scales from consecutive 4-column atoms),
// then the accumulator (kTokens columns), issued by one thread over the item's K blocks in order
// (one FP32 accumulation chain).
constexpr uint32_t kTmemProjSfa = 0;
constexpr uint32_t kTmemProjSfb = kTmemProjSfa + 4 * kItemBlocks;                 // 32
constexpr uint32_t kTmemSfbBlockCols = 4 * uint32_t(kTokenTiles);                 // 8
constexpr uint32_t kTmemProjAcc = kTmemProjSfb + kTmemSfbBlockCols * kItemBlocks; // 96
static_assert(kTmemProjAcc + kTokens <= kTmemCols, "PROJ tensor memory fits");
// SCORE (ScoreTmem<false>): per worker group two operand slots (128 keys x 128 E4M3 dims = 32
// columns each: page n + 1 is decoded during page n's product) and two accumulators (kScoreN
// columns, [group][stage]), after PROJ's columns (SCORE's columns overlap PROJ's accumulators:
// SCORE starts after the CTA's PROJ partials were read). A CTA whose range holds a CP4 segment
// (ScoreTmem<true>): an accumulator stage takes a CP4 page's N = 32 columns (4 index heads x 8
// rows; its other pages use the first kScoreN), the operands from column 0.
constexpr int kScoreStages = 2; // TMEM operand / accumulator stages per worker group
constexpr uint32_t kTmemScoreA = 128;
template <bool kCp4> struct ScoreTmem {
  static constexpr uint32_t kA = kCp4 ? 0u : kTmemScoreA;
  static constexpr uint32_t kAcc = kA + kGroups * kScoreStages * 32;
  static constexpr uint32_t kAccCols = kCp4 ? 32u : kScoreN;
  static_assert(kAcc + kGroups * kScoreStages * kAccCols <= kTmemCols, "SCORE tensor memory fits");
};

// ---- arena (rank-private, zero-initialized once) ------------------------------
namespace arena {
constexpr size_t kLine = 128;
constexpr size_t kCounters = 0; // u64 counters, one per 128-byte line
// (Counter lines 0, 3, 4 and 6 are unused.)
constexpr int kCntKiReady = 1;
constexpr int kCntKvReady = 2;
constexpr int kCntOReady = 5; // OPROJ round 0
constexpr int kCntXqReady = 7;
// PROJ partials of head slot h complete: one release arrival per K split of the head
// (head_splits(h) per call).
constexpr int kCntPartReady0 = 8;
constexpr int kCntOReady1 = kCntPartReady0 + kHeadSlots; // OPROJ round 1
// The second halves' counters (rows 64..127 of round 0, rows 192.. of round 1); the first halves
// keep kCntOReady / kCntOReady1.
constexpr int kCntOReady0b = kCntOReady1 + 1;
constexpr int kCntOReady1b = kCntOReady1 + 2;
__host__ __device__ constexpr int oready_counter(int t, int h) {
  return t == 0 ? (h == 0 ? kCntOReady : kCntOReady0b) : (h == 0 ? kCntOReady1 : kCntOReady1b);
}
constexpr int kCounterLines = 64;
static_assert(kCntOReady1b < kCounterLines, "one counter line per counter");
constexpr size_t kEpochs = kCounters + kCounterLines * kLine; // u64 per CTA
// The MXFP8 activation e4m3 [kTokens][6144] after the epoch words (4 KiB aligned), read by TMA.
constexpr size_t kXq = (kEpochs + kGrid * 8 + 4095) / 4096 * 4096;
// QI records: 16 B {dims 8m .. 8m + 7 of one token (E4M3), 0, epoch tag} per (token, m), written
// by the QI finisher and polled by SCORE (single-copy atomic .b128: data and tag together).
constexpr size_t kQiRec = (kXq + size_t(kTokens) * kHidden + 127) / 128 * 128;
constexpr size_t kQiRecBytes = size_t(kTokens) * (kHeadDim / 8) * 16;
// Page scores as 8 B records {fp32, epoch} [kTokens rows][8192 pages], written by SCORE, polled by
// TOPK.
constexpr size_t kScoreRec = (kQiRec + kQiRecBytes + 127) / 128 * 128;
constexpr size_t kScoreRecBytes = size_t(kTokens) * kMaxPages * 8;
// PROJ partials as FP32 [head slot][K split][token][row] (untagged): each split CTA releases its
// head's partial counter after storing them; the head finishers acquire it, then read every partial
// once.
constexpr size_t kPartRec = (kScoreRec + kScoreRecBytes + 127) / 128 * 128;
constexpr size_t kPartRecBytes = size_t(kHeadSlots) * kMaxSplits * kTokens * kTileM * 4;
// The activation's UE8M0 scales as 128x4 atoms per (K128 block, 128-token tile), written by the
// NORM CTAs and bulk-copied by PROJ next to the activation image (arena kXq, read by TMA).
constexpr size_t kXqAtoms = (kPartRec + kPartRecBytes + 127) / 128 * 128;
constexpr size_t kXqAtomsBytes = size_t(kHiddenBlocks) * kActBlockAtomBytes;
// CP4 page scores of this rank's own index head: 16 B LL records {scores of rows 2 q, 2 q + 1, PX
// epoch} per (request, row pair q, local page j), written by SCORE (page 4 j + rank), polled by the
// request's TOPK.
constexpr size_t kCp4Own = (kXqAtoms + kXqAtomsBytes + 127) / 128 * 128;
constexpr size_t kCp4OwnBytes = size_t(kBatch) * (kRows / 2) * kCp4Local * 16;
constexpr size_t kBytes = (kCp4Own + kCp4OwnBytes + 4095) / 4096 * 4096;
} // namespace arena

} // namespace mega_attention_b17_32_long::MEGA_ATTENTION_NS

namespace mega_attention_b17_32_long::MEGA_ATTENTION_NS {
static_assert(kMaxScorePagesPerCta >=
                  (kBatch * (kMaxPages - 1) + kDelaySum + kGrid - 1) / kGrid + 1,
              "the balanced SCORE ranges fit the page table staging");
} // namespace mega_attention_b17_32_long::MEGA_ATTENTION_NS
