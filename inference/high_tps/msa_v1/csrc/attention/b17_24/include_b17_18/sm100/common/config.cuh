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
// kGrid + o ("overflow", o < kOverflowRows) has its TOPK, its Q heads and its merge on CTA o (its owner) and its 16
// split slots in four chunks of four slots on four other CTAs, which return the splits as records.
#pragma once

#include "params.cuh"

// Each translation unit instantiates the kernel for one request count: ATTENTION_BATCH selects
// the role table and the arena layout; the code lives in namespace attention_b17_24::batch<N>.
#ifndef ATTENTION_BATCH
#error "define ATTENTION_BATCH (requests per call) before including the Attention instance"
#endif
#define ATTENTION_NS_CAT2(a, b) a##b
#define ATTENTION_NS_CAT(a, b) ATTENTION_NS_CAT2(a, b)
#define ATTENTION_NS ATTENTION_NS_CAT(batch, ATTENTION_BATCH)

namespace attention_b17_24::ATTENTION_NS {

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
constexpr int kIdxSplits = 6, kIdxBlocks = kHiddenBlocks / kIdxSplits;  // 8
constexpr int kQSplits = 6, kQBlocks = kHiddenBlocks / kQSplits;         // 8
constexpr int kKvSplits = kQSplits;                                      // K and V as the Q heads
constexpr int kIdxItems = 2 * kIdxSplits;                                // 12
constexpr int kQItems = (kHeads + 2) * kQSplits;                         // 108: Q heads 0..15, K (16), V (17)
constexpr int kProjItems = kIdxItems + kQItems;                          // 120
constexpr int kMaxSplits = kIdxSplits;
constexpr int kItemBlocks = kQBlocks;  // K blocks of every item
static_assert(kIdxBlocks == kItemBlocks && kQBlocks == kItemBlocks, "every item has 8 K blocks");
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
// Ring items (weight slots) of an item.
__host__ __device__ constexpr int proj_slots(const ProjItem &it) { return it.blocks / kBlocksPerSlot; }
__host__ __device__ constexpr int head_splits(int head) { return head < kHeadQi ? kQSplits : kIdxSplits; }
// The activation's UE8M0 scale atoms: one 128x4 atom per (K128 block, 128-token tile).
constexpr int kTokenTiles = (kTokens + kTileM - 1) / kTileM;  // 2
constexpr uint32_t kActBlockAtomBytes = uint32_t(kTokenTiles) * kSfAtomBytes;  // per K128 block

// ---- head finishers -------------------------------------------------------------------------------
// The Q heads: every row CTA finishes the 16 Q heads of its own primary row's token after its PROJ item (warp w: head
// w) into its Q stash, the Q tile its ATTN reads; an owner CTA then finishes its overflow row's token into tagged Q
// records (read by the overflow row's chunk CTAs).
// The indexer and cache heads: one task per (group of kFinGroupRequests requests, CTA) on the last kIdxFinishers CTAs
// of the grid (past the PROJ items; rowless where the tokens leave CTAs without a primary row, else rows of OPROJ's
// second round, which is needed last), serving the 32 tokens of requests 4 j .. 4 j + 3 (the last group may hold
// fewer): CTA kIdxFinishBase + 2 j finishes QI, then K, CTA kIdxFinishBase + 2 j + 1 KI, then V (QI / KI first: SCORE
// waits for them). Warp w takes tokens 32 j + w and 32 j + w + 16, both tokens' split partials in flight at once.
constexpr int kFinGroupRequests = 4;
constexpr int kFinGroupTokens = kFinGroupRequests * kRows;                          // 32
constexpr int kFinGroups = (kBatch + kFinGroupRequests - 1) / kFinGroupRequests;  // 5 .. 8
constexpr int kFinTokensPerWarp = kFinGroupTokens / kWorkerWarps;                 // 2
// Non-mega: no request-group finisher CTAs (every row CTA finishes its own token's index / cache heads, see
// proj::finish_row_all); the SCORE start classes keep only the row CTAs and the CTAs past them.
constexpr int kIdxFinishers = 0;
constexpr int kIdxFinishBase = kGrid - kIdxFinishers;
static_assert(kIdxFinishBase >= kProjItems, "the finisher CTAs have no PROJ item");
static_assert(kFinTokensPerWarp * kWorkerWarps == kFinGroupTokens, "two tokens per finisher warp");
struct FinishTask {
  int heads[2], nh, group;  // nh = 0: no task
};
__host__ __device__ constexpr FinishTask finish_task(int cta) {
  return cta >= kIdxFinishBase && cta < kIdxFinishBase + kIdxFinishers
             ? ((cta - kIdxFinishBase) % 2 ? FinishTask{{kHeadKi, kHeadV}, 2, (cta - kIdxFinishBase) / 2}
                                           : FinishTask{{kHeadQi, kHeadK}, 2, (cta - kIdxFinishBase) / 2})
             : FinishTask{{0, 0}, 0, 0};
}
// Tokens of a task's group: 32, or fewer for the last group.
__host__ __device__ constexpr int group_tokens(int group) {
  return kTokens - kFinGroupTokens * group < kFinGroupTokens ? kTokens - kFinGroupTokens * group : kFinGroupTokens;
}
// Arrivals per call on the cache-row counters: one per KI task, one per K and V task.
constexpr int kKiReadyArrivals = kFinGroups;
constexpr int kKvReadyArrivals = 2 * kFinGroups;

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
// The CTAs that start SCORE late: the row CTAs (their own 16 Q heads first) by about kRowDelayPages pages' time, the
// finisher CTAs (QI / KI, then K / V of 32 tokens, then their own row's Q heads) by about kFinDelayPages; the CTAs past
// the rows start at once. Balanced ranges give CTA c the share max(0, X - d(c)) with X chosen so the shares cover every
// page: a piecewise-linear split (the finishers take none while X < kFinDelayPages, the row CTAs none while X <
// kRowDelayPages).
constexpr int kRowDelayPages = 0;  // non-mega: every SCORE CTA starts at the FIN stage's completion
constexpr int kFinDelayPages = 12;  // the rowless finishers start SCORE ~1..2 us after the row CTAs (rows publish QI early)
constexpr int kBlockDelayPages = 4;  // request blocks (block_cut)
static_assert(kFinDelayPages >= kRowDelayPages, "the finishers start after the row CTAs");
constexpr int kQFinishBase = kIdxFinishBase, kQFinishers = kIdxFinishers;
__host__ __device__ constexpr int q_finishers_below(int cta) {
  return cta < kQFinishBase ? 0 : (cta < kQFinishBase + kQFinishers ? cta - kQFinishBase : kQFinishers);
}
// The three start classes, in CTA order: the row CTAs that do not finish heads (0 .. kSplitRows - 1), the CTAs without
// a row or a finisher task, the finishers (the last kQFinishers CTAs, with or without a row).
constexpr int64_t kSplitFins = kQFinishers;
constexpr int64_t kSplitRows = kPrimaryRows < kQFinishBase ? kPrimaryRows : kQFinishBase;
constexpr int64_t kSplitFree = kGrid - kSplitRows - kSplitFins;
static_assert(kSplitRows > 0 && kSplitFree >= 0, "the classes partition the grid");
constexpr int64_t kDelaySum = int64_t(kRowDelayPages) * kSplitRows + int64_t(kFinDelayPages) * kSplitFins;
// X = num / den for a total of `total` history pages.
struct ScoreX {
  int num, den;  // (32-bit: num <= 24 x 8191 + kDelaySum, den <= kGrid; every product below stays under 2^31)
};
__host__ __device__ inline ScoreX score_x(int total) {
  constexpr int64_t kDr = kRowDelayPages, kDf = kFinDelayPages;
  if (int64_t(total) >= kSplitFree * kDf + kSplitRows * (kDf - kDr)) return ScoreX{total + int(kDelaySum), kGrid};
  if (kSplitFree == 0 || int64_t(total) >= kSplitFree * kDr)
    return ScoreX{total + int(kSplitRows * kDr), int(kSplitFree + kSplitRows)};
  return ScoreX{total, int(kSplitFree)};
}
// First page of CTA c's balanced range (non-decreasing in c; 0 at c = 0, total at c = kGrid).
__host__ __device__ inline int score_cut(int cta, int total) {
  const ScoreX x = score_x(total);
  const int fins = q_finishers_below(cta), rows = cta < kSplitRows ? cta : kSplitRows, free = cta - rows - fins;
  const int row_share = x.num - kRowDelayPages * x.den, fin_share = x.num - kFinDelayPages * x.den;
  return (free * x.num + rows * (row_share > 0 ? row_share : 0) + fins * (fin_share > 0 ? fin_share : 0)) / x.den;
}
// Request blocks: the first page of the block's j-th CTA (block of m CTAs from c0, n pages); the late CTAs of the
// block (finishers) take kBlockDelayPages pages fewer while the request's pages allow it (a block's late CTAs start
// with its other CTAs' first pages in flight: a smaller offset than the balanced split's).
__host__ __device__ inline int block_cut(int n, int m, int c0, int j) {
  constexpr int kD = kBlockDelayPages;
  const int q0 = q_finishers_below(c0), qb = q_finishers_below(c0 + m) - q0, qj = q_finishers_below(c0 + j) - q0;
  if (qb > 0 && qb < m && n >= kD * (m - qb) && (n + kD * qb + m - 1) / m < kMaxScorePagesPerCta)
    return (j * (n + kD * qb) - m * kD * qj) / m;
  return n * j / m;
}
// An upper bound of the balanced ranges' length.
__host__ __device__ inline int score_share(int total) {
  const ScoreX x = score_x(total);
  return int((x.num + x.den - 1) / x.den) + 1;
}
// Equal-length requests: the smallest request block holds 1 + (kGrid - kBatch) / kBatch CTAs (pages / that each)
// against kBatch / kGrid of the pages for an even share. 1000 x the ratio, and the policy's limits.
constexpr int kBlockExcessPermille = 1000 * kGrid / (kBatch * (1 + (kGrid - kBatch) / kBatch));
constexpr int kBlockSlackPermille = 1020;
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
  const int spare = kGrid - requests;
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

// ---- TOPK + ATTN, row-centric: primary row r on CTA r (r < kPrimaryRows). The CTA selects the row's pages (TOPK,
// after its SCORE range), streams the 16 selected K / V pages through its ring (one split per page, four worker
// groups) and merges the 16 splits itself (no split records, no cross-CTA COMBINE) ----
__host__ __device__ constexpr bool is_row_cta(int cta) { return cta < kPrimaryRows; }
__host__ __device__ constexpr bool is_topk_cta(int cta) { return is_row_cta(cta); }
__host__ __device__ constexpr int topk_cta_row(int cta) { return cta; }

// ---- overflow rows: row kGrid + o (o < kOverflowRows) is owned by CTA o, which finishes its Q heads (as tagged
// records), selects its pages (a second TOPK, published as tagged TopK records), and merges its 16 splits from the
// chunk records. Its slots run in kChunksPerRow chunks of kChunkSlots slots (one round of the four worker groups) on
// the helper CTAs: the CTAs that neither own an overflow row nor finish heads (both start their ATTN late), chunk q =
// 4 o + k (slots 4 k .. 4 k + 3) on helper q % kHelpers as that CTA's (q / kHelpers)-th chunk, after its own merge
// (its producer builds the chunks' item lists from the TopK records and streams their pages right after the own row's,
// its workers stage the chunks' Q tiles with the own row's); each chunk CTA writes its slots' BF16(O scale_v) and
// (m, l) records and arrives on the row's HelpDone counter once.
constexpr int kChunkSlots = kGroups;                        // 4
constexpr int kChunksPerRow = kTopK / kChunkSlots;           // 4
constexpr int kOverflowChunks = kChunksPerRow * kOverflowRows;
constexpr int kHelperBase = kOverflowRows;
constexpr int kHelpers = kIdxFinishBase - kHelperBase;  // 92 .. 138
static_assert(kHelpers >= kChunksPerRow, "a row's chunks run on distinct CTAs");
static_assert(kHelperBase + kHelpers <= kPrimaryRows || kOverflowRows == 0, "helpers are row CTAs");
constexpr int kMaxCtaChunks = (kOverflowChunks + kHelpers - 1) / kHelpers;  // 0 .. 2
static_assert(kMaxCtaChunks <= 2, "two staged chunk Q tiles");
__host__ __device__ constexpr bool is_overflow_owner(int cta) { return cta < kOverflowRows; }
__host__ __device__ constexpr int overflow_row(int cta) { return kGrid + cta; }
// Chunks of CTA c: q = (c - kHelperBase) + kHelpers j for j < cta_chunks(c).
__host__ __device__ constexpr int cta_chunks(int cta) {
  return cta >= kHelperBase && cta < kHelperBase + kHelpers && cta - kHelperBase < kOverflowChunks
             ? (kOverflowChunks - (cta - kHelperBase) + kHelpers - 1) / kHelpers
             : 0;
}
__host__ __device__ constexpr int cta_chunk(int cta, int j) { return cta - kHelperBase + kHelpers * j; }
__host__ __device__ constexpr int chunk_row(int q) { return kGrid + q / kChunksPerRow; }
__host__ __device__ constexpr int chunk_slot0(int q) { return kChunkSlots * (q % kChunksPerRow); }
// HelpDone arrivals per overflow row and call: one per chunk.
constexpr int kHelpArrivals = kChunksPerRow;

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
__host__ __device__ constexpr bool has_oproj_item(int cta) { return cta < kOprojItems; }
__host__ __device__ constexpr ProjItem oproj_item(int cta) {
  return ProjItem{cta / kOprojSplits, cta % kOprojSplits, (cta % kOprojSplits) * kOprojBlocks, kOprojBlocks};
}
// OReady arrivals per call: round 0 (tokens 0..127) one per row CTA below 128 after its merge; round 1 one per row
// >= 128 (the primary row CTAs 128 .. kPrimaryRows - 1 after their merge, the owners after the overflow merge).
constexpr int kOReadyArrivals0 = kRoundTokens;
constexpr int kOReadyArrivals1 = kTokens - kRoundTokens;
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
constexpr uint32_t kRingBytes = kRingSlots * kSlotBytes;  // 128 KB
// ATTN's K / V page pairs (kKvBytes = 18 KB) packed into the ring's region as kAttnSlots slots (pipe.cuh PageRing):
// three pages more in flight than one slot per worker group.
constexpr int kAttnSlots = int(kRingBytes / kKvBytes);  // 7
static_assert(kKvBytes % 1024 == 0 && kAttnSlots >= kGroups + 1, "1024-aligned page pairs, a page ahead of the groups");
static_assert(kItemBlocks <= kRingSlots * kBlocksPerSlot, "a PROJ item's weights fit the ring");
static_assert(kOprojBlocks <= kRingSlots * kBlocksPerSlot, "an OPROJ item's weights fit the ring");
// Scratch: the PROJ activation buffers (one K128 block of every token each, K-major SW128 [token][128 B]), the item's
// activation scale atoms ([block][token tile][512 B]) and weight scale atoms ([block][512 B]).
// As many buffers as the scratch holds next to SCORE's region (more blocks in flight: the activation's L2 round trips
// overlap): 4 up to 144 tokens, else 3.
constexpr int kActBufs = 4 * kTokens * 128 + 12288 + 2048 + 4 * ((kBatch * (kMaxPages - 1) + kGrid - kBatch - 1) /
                                                                    (kGrid - kBatch)) + 1040 <= 96256
                             ? 4
                             : 3;
constexpr uint32_t kActImage = 0;
constexpr uint32_t kActBlockBytes = uint32_t(kTokens) * 128;
constexpr uint32_t kActScale = kActImage + kActBufs * kActBlockBytes;
constexpr uint32_t kWeightScale = kActScale + kItemBlocks * kActBlockAtomBytes;
constexpr uint32_t kProjScratchBytes = kWeightScale + kItemBlocks * kSfAtomBytes;
static_assert(kActBlockBytes % 1024 == 0, "every activation buffer keeps 1024-byte alignment");
// SCORE streams its KI pages through kKiBufs single-page buffers, kKiBufsPerGroup per worker group (page k of
// the CTA's range -> group k % kGroups, buffer k % kKiBufs, refilled by its own group), all in the ring's region (free
// once PROJ released the slots).
constexpr int kKiBufsPerGroup = 3;  // long ranges are HBM-bound: 12 pages in flight per CTA keep the stream at the floor
constexpr int kKiBufs = kGroups * kKiBufsPerGroup;  // 12
constexpr int kKiRingFit = int(kRingBytes / kKiPageStride);  // 14
constexpr int kKiRingBufs = kKiBufs < kKiRingFit ? kKiBufs : kKiRingFit;  // 12: every buffer in the ring's region
constexpr int kKiSideBufs = kKiBufs - kKiRingBufs;            // 0
static_assert(kKiSideBufs == 0, "every KI buffer lies in the ring's region");
constexpr uint32_t kKiSide = 0;
constexpr uint32_t kKiSideEnd = kKiSide;
static_assert(kKiPageStride % 1024 == 0, "the KI buffers keep the 128B-swizzle alignment");
// SCORE (after PROJ's region, so its page table can be staged at the entry): the segments' QI tiles [8 rows][128 B]
// K-major SW128, the range's physical KI pages, per-warp row maxima.
constexpr uint32_t kScoreN = 8;  // MMA N: the 8 QI rows (TS form, M = 128, N = 8: no zero-padded rows)
constexpr uint32_t kQiTile = kProjScratchBytes;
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
// Three stages: page n is reduced two pages later (after the decode of page n + 2), so its product has two decodes'
// time to complete (with two stages the reduce waited on the product's round trip). PROJ's columns are free by then.
constexpr int kScoreStages = 3;  // TMEM operand / accumulator stages per worker group
constexpr uint32_t kTmemScoreA = 0;  // operand [group][stage] at 96 group + 32 stage
constexpr uint32_t kTmemScoreGroupA = kScoreStages * 32;
constexpr uint32_t kTmemScoreAcc = kTmemScoreA + kGroups * kScoreStages * 32;  // [group][stage] accumulators
constexpr uint32_t kTmemScoreGroupAcc = kScoreStages * kScoreN;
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
constexpr int kCounterLines = 64;
static_assert(kCntOReady1 < kCounterLines, "one counter line per counter");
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
// Q records: the same 16 B format per (token, head, m), written by the overflow owners, polled by the chunk CTAs.
constexpr size_t kQRec = kQiRec + kQiRecBytes;
constexpr size_t kQRecBytes = size_t(kTokens) * kHeads * (kHeadDim / 8) * 16;
// Overflow splits as chunk records: BF16(O scale_v) [head quad][dim][4 heads] (4 KB) and FP32 (m, l) [head] per (overflow
// row, slot), untagged (published by the row's HelpDone counter).
constexpr size_t kHelperO = (kQRec + kQRecBytes + 127) / 128 * 128;
constexpr size_t kHelperOBytes = size_t(kOverflowRows) * kTopK * kHeads * kHeadDim * 2;
constexpr size_t kHelperStat = kHelperO + kHelperOBytes;
constexpr size_t kHelperStatBytes = size_t(kOverflowRows) * kTopK * kHeads * 8;
// HelpDone counters: one 128-byte line per overflow row (kHelpArrivals release arrivals per call).
constexpr size_t kHelpDone = (kHelperStat + kHelperStatBytes + 127) / 128 * 128;
constexpr size_t kHelpDoneBytes = size_t(kOverflowRows) * kLine;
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

}  // namespace attention_b17_24::ATTENTION_NS

namespace attention_b17_24::ATTENTION_NS {
static_assert(kMaxScorePagesPerCta >= (kBatch * (kMaxPages - 1) + kDelaySum + kGrid - 1) / kGrid + 1,
              "the balanced SCORE ranges fit the page table staging");
}  // namespace attention_b17_24::ATTENTION_NS
