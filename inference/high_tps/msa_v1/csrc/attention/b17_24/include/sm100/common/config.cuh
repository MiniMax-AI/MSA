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
// (past the PROJ items, and past the rows as far as the grid has room), serving the tokens of requests G j .. G j + G - 1
// (G = kFinGroupRequests): CTA kIdxFinishBase + 2 j finishes QI, then K, CTA kIdxFinishBase + 2 j + 1 KI, then V (QI / KI
// first: SCORE waits for them). Warp w takes tokens 8 G j + w + 16 i. G = 2 (one token per warp: one L2 round trip per
// head), or 3 where that puts every task on a CTA without a row (B = 17: its 12 row-free CTAs; no row then waits
// behind a finish).
constexpr int kFinGroupRequests = 2 * ((kBatch + 2) / 3) <= kGrid - kPrimaryRows ? 3 : 2;
constexpr int kFinGroupTokens = kFinGroupRequests * kRows;                          // 16 / 24
constexpr int kFinGroups = (kBatch + kFinGroupRequests - 1) / kFinGroupRequests;  // 6 .. 12
constexpr int kFinTokensPerWarp = (kFinGroupTokens + kWorkerWarps - 1) / kWorkerWarps;  // 1 / 2
// Non-mega: no request-group finisher CTAs (every row CTA finishes its own token's index / cache heads, an owner its
// overflow token's as well: proj::finish_tok_all); every CTA is a row CTA of the SCORE start classes.
constexpr int kIdxFinishers = 0;
constexpr int kIdxFinishBase = kGrid - kIdxFinishers;
static_assert(kIdxFinishBase >= kProjItems, "the finisher CTAs carry no PROJ item");
static_assert(kFinTokensPerWarp * kWorkerWarps >= kFinGroupTokens, "every token of a task has a warp");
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
// finisher CTAs (QI / KI, then K / V of 16 tokens, then their own row's Q heads if they hold a row) by about
// kFinDelayPages; the other CTAs start at once. Balanced ranges give CTA c the share max(0, X - d(c)) with X chosen so
// the shares cover every page: a piecewise-linear split (the finishers take none while X < kFinDelayPages, the row
// CTAs none while X < kRowDelayPages). (The page counts are the start delays measured at about 0.25 us per page.)
// Non-mega: every SCORE CTA waits for the FIN stage's completion; the CTAs dispatched last (on the SMs of FIN's last
// CTAs: the overflow owners finish two tokens) are the grid's last kOverflowRows CTAs, which start about 1.5 us late.
constexpr int kRowDelayPages = 0;
constexpr int kFinDelayPages = 4;
constexpr int kBlockDelayPages = 4;  // request blocks (block_cut)
static_assert(kFinDelayPages >= kRowDelayPages, "the finishers start after the row CTAs");
// The late class: FIN runs one token per CTA (kTokens CTAs), so kOverflowRows SMs hold two FIN CTAs, and a SCORE CTA
// (dispatched in CTA order, the last ones last) finds room beside a single FIN CTA only: the last kOverflowRows SCORE
// CTAs start their prologue when FIN ends, the others before (fin_stage / score_stage register caps).
constexpr int kQFinishers = kOverflowRows, kQFinishBase = kGrid - kQFinishers;  // the late class (non-mega)
__host__ __device__ constexpr int q_finishers_below(int cta) {
  return cta < kQFinishBase ? 0 : (cta < kQFinishBase + kQFinishers ? cta - kQFinishBase : kQFinishers);
}
// Row CTAs below cta that are not finishers (the finishers are the last CTAs: some of them may hold rows).
__host__ __device__ constexpr int rows_below(int cta) {
  const int rows = cta < kPrimaryRows ? cta : kPrimaryRows;
  return rows - (rows > kQFinishBase ? rows - kQFinishBase : 0);
}
// The three start classes: the finishers, the other row CTAs and the remaining CTAs.
constexpr int64_t kSplitFins = kQFinishers, kSplitRows = rows_below(kGrid), kSplitFree = kGrid - kSplitFins - kSplitRows;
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
  const int fins = q_finishers_below(cta), rows = rows_below(cta), free = cta - fins - rows;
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
// records), selects its pages (a second TOPK, published as tagged TopK records), and merges its 16 splits. The owner
// runs the row's first kOwnSlots slots itself (after its primary row's merge: their O stays in tensor memory, no
// records); the other slots run in kChunksPerRow helper chunks of kChunkSlots slots (one round of the four worker
// groups): chunk q (slots kOwnSlots + 4 (q % kChunksPerRow) ..) on CTA kGrid - 1 - q, at most one chunk per CTA. Each
// helper writes its slots' BF16(O scale_v) and (m, l) records and arrives on the row's HelpDone counter once.
// kOwnSlots = 8 where four helper chunks per row would exceed one per CTA (B = 24: 88 helper chunks on 104 CTAs past
// the owners instead of 176 chunks, 28 CTAs with two); otherwise 0 (four helper chunks per row).
constexpr int kChunkSlots = kGroups;  // 4
// An owner selects its two rows at once (worker halves) while each ranks at most kPairMaxPages pages; an OPROJ CTA whose
// row sees more than kWoPrefetchPages pages prefetches its Wo blocks into L2 behind its last ATTN pages.
constexpr int kPairMaxPages = 512;
constexpr int kWoPrefetchPages = 512;
// Non-mega (B = 24): overflow row kGrid + o runs on the CTA pair (2 o, 2 o + 1), a 2-CTA cluster of the ATTN stage:
// each CTA runs kOwnSlots = 8 of its 16 slots (even CTA slots 0 .. 7, odd CTA slots 8 .. 15) after its primary row,
// the odd CTA hands its slots' records to the even CTA through distributed shared memory and the even CTA merges the
// row inside the cluster (no helper chunks, no COMBINE stage: the stage boundary and the split records' round trip
// through L2 are gone; the pair CTAs' 16 + 8 slots bound the stage as the owners' did).
constexpr bool kPairRows = kOverflowRows > 0;
constexpr int kOwnSlots = kPairRows ? kTopK / 2 : 0;
constexpr int kChunksPerRow = 0;
constexpr int kOverflowChunks = kChunksPerRow * kOverflowRows;
constexpr int kMaxCtaChunks = kOverflowChunks > 0 ? 1 : 0;
static_assert(kOverflowChunks <= kGrid, "at most one helper chunk per CTA");
static_assert(kOwnSlots == 0 || kOverflowChunks <= kGrid - kOverflowRows, "an owner with own slots helps no other row");
__host__ __device__ constexpr bool is_overflow_owner(int cta) { return cta < kOverflowRows; }
__host__ __device__ constexpr int overflow_row(int cta) { return kGrid + cta; }
// The ATTN stage's overflow pairs: CTA cta < 2 kOverflowRows runs slots pair_slot0(cta) .. + kOwnSlots - 1 of row
// pair_row(cta); the even CTA (cluster rank 0) publishes the row's selection and merges the row. (The FIN stage still
// finishes overflow token o on CTA o: is_overflow_owner / overflow_row.)
__host__ __device__ constexpr bool is_pair_cta(int cta) { return kPairRows && cta < 2 * kOverflowRows; }
__host__ __device__ constexpr int pair_row(int cta) { return kGrid + cta / 2; }
__host__ __device__ constexpr int pair_slot0(int cta) { return (cta & 1) * kOwnSlots; }
static_assert(2 * kOverflowRows <= kGrid && kGrid % 2 == 0, "the overflow pairs fit the grid's 2-CTA clusters");
// The helper chunk of CTA c: q = kGrid - 1 - c while q < kOverflowChunks.
__host__ __device__ constexpr int cta_chunks(int cta) { return kGrid - 1 - cta < kOverflowChunks ? 1 : 0; }
__host__ __device__ constexpr int cta_chunk(int cta, int j) { return kGrid - 1 - cta + 0 * j; }
__host__ __device__ constexpr int chunk_row(int q) { return kGrid + (kChunksPerRow > 0 ? q / kChunksPerRow : 0); }
__host__ __device__ constexpr int chunk_slot0(int q) {
  return kOwnSlots + kChunkSlots * (kChunksPerRow > 0 ? q % kChunksPerRow : 0);
}
// HelpDone arrivals per overflow row and call: one per helper chunk.
constexpr int kHelpArrivals = kChunksPerRow;

// ---- OPROJ: one item (Wo M tile of 128 channels, K half) per CTA 0 .. kOprojItems - 1, in kOprojRounds rounds of up
// to 128 tokens (round t: tokens 128 t ..). Per round the two K splits of a tile exchange token halves of 64 and each
// reduces and publishes its half. The item's 8 K blocks land in the ring and move to tensor memory once; per round the
// O image fills the scratch (the partner's half) and the ring's region (the own half) ----
// While every token fits two halves (T <= kOneRoundTokens) OPROJ could run one round: halves of 64 and T - 64 tokens,
// after both OReady counters. Every request count here runs two rounds (B = 17 / 18 as well: round 0's 128 tokens go
// out while the last rows merge, round 1 carries the rest).
constexpr int kOprojSplits = 2;
constexpr int kOprojBlocks = kAttnBlocks / kOprojSplits;  // 8
constexpr int kOprojItems = kWoTiles * kOprojSplits;     // 96
constexpr int kOneRoundTokens = 128;
constexpr bool kOprojOneRound = kTokens <= kOneRoundTokens;
constexpr int kOprojRounds = kOprojOneRound ? 1 : kTokenTiles;  // 1 / 2
constexpr int kRoundTokens = kTileM;                             // 128: the two-round split (and OReady's)
constexpr int kOHalf0 = 64;                                       // a round's first token half
constexpr int kOHalf1 = kOprojOneRound ? kTokens - kOHalf0 : 64;  // its second (72 / 80 at B = 17 / 18)
constexpr int kOBoxRows = kOHalf1;                                // rows of the O image's TMA box (both halves)
constexpr int kOScaleTiles = kOprojOneRound ? kTokenTiles : 1;    // O scale atoms per K block of a round
static_assert(kOHalf1 >= kOHalf0 && kOHalf1 % 8 == 0 && kOHalf1 <= 2 * kOHalf0, "the second half holds 64 .. 128 tokens");
__host__ __device__ constexpr int round_tokens(int t) {
  return kOprojOneRound ? kTokens
                        : (kTokens - kRoundTokens * t < kRoundTokens ? kTokens - kRoundTokens * t : kRoundTokens);
}
// With overflow rows (B >= 19) the OPROJ items lie on the last kOprojItems CTAs (item i on CTA kGrid - 1 - i): past the
// overflow owners, whose ATTN work (second chunks, the overflow merge) ends last and would hold up the round-0 products
// in their tensor memory and scratch. Without (B <= 18) on the first kOprojItems CTAs (item i on CTA i): rows with PROJ
// items, merged early (the last CTAs' rows and finishes end late and would hold up the Wo move of the single round).
__host__ __device__ constexpr int oproj_index(int cta) { return kOverflowRows > 0 ? kGrid - 1 - cta : cta; }
__host__ __device__ constexpr bool has_oproj_item(int cta) {
  return kOverflowRows > 0 ? cta >= kGrid - kOprojItems : cta < kOprojItems;
}
__host__ __device__ constexpr ProjItem oproj_item(int cta) {
  return ProjItem{oproj_index(cta) / kOprojSplits, oproj_index(cta) % kOprojSplits,
                  (oproj_index(cta) % kOprojSplits) * kOprojBlocks, kOprojBlocks};
}
static_assert(kOverflowRows == 0 || kGrid - kOprojItems >= kOverflowRows, "no overflow owner carries an OPROJ item");
// OReady arrivals per call: round 0 (tokens 0..127) one per row CTA below 128 after its merge; round 1 one per row
// >= 128 (the primary row CTAs 128 .. kPrimaryRows - 1 after their merge, the owners after the overflow merge).
constexpr int kOReadyArrivals0 = kRoundTokens;
constexpr int kOReadyArrivals1 = kTokens - kRoundTokens;
static_assert(kPrimaryRows > kRoundTokens, "round 1 has primary rows");

// ---- FINAL: one token per CTA on the last kFinalCtas CTAs (two once the tokens exceed the grid) ----
// The first kFinalPairs FINAL CTAs take two adjacent tokens of OPROJ round 0 each (2 c, 2 c + 1: one publisher chunk),
// the others one token each, in token order: the last round's tokens, whose partials land last, all sit on
// single-token CTAs (a CTA's second token never waits behind its first for the last round's data).
constexpr int kFinalCtas = kPrimaryRows;
constexpr int kFinalCtaBase = kGrid - kFinalCtas;
constexpr int kFinalPairs = kTokens - kFinalCtas;
static_assert(2 * kFinalPairs <= kRoundTokens, "the paired FINAL tokens are tokens of OPROJ round 0");
__host__ __device__ constexpr bool is_final_cta(int cta) { return cta >= kFinalCtaBase; }
__host__ __device__ constexpr int final_tokens(int cta) {
  return cta < kFinalCtaBase ? 0 : (cta - kFinalCtaBase < kFinalPairs ? 2 : 1);
}
__host__ __device__ constexpr int final_token_of(int cta, int i) {
  return cta - kFinalCtaBase < kFinalPairs ? 2 * (cta - kFinalCtaBase) + i : cta - kFinalCtaBase + kFinalPairs;
}

// ---- shared-memory page ring and scratch ---------------------------------------------------
constexpr int kRingSlots = 4;
constexpr uint32_t kRingBytes = kRingSlots * kSlotBytes;  // 128 KB
// ATTN's K / V page pairs (kKvBytes = 18 KB) packed into the ring's region as kAttnSlots slots with their own
// barriers (pipe.cuh PageRing): the producer runs up to three pages ahead of the four worker groups.
constexpr int kAttnSlots = int(kRingBytes / kKvBytes);  // 7
static_assert(kKvBytes % 1024 == 0 && kAttnSlots >= kGroups + 1, "1024-aligned page pairs, a page ahead of the groups");
static_assert(kItemBlocks <= kRingSlots * kBlocksPerSlot, "a PROJ item's weights fit the ring");
static_assert(kOprojBlocks <= kRingSlots * kBlocksPerSlot, "an OPROJ item's weights fit the ring");
// Scratch: the PROJ activation buffers (one K128 block of every token each, K-major SW128 [token][128 B]), the item's
// activation scale atoms ([block][token tile][512 B]) and weight scale atoms ([block][512 B]).
// PROJ weights in tensor memory (T <= 160: the accumulator ends below column kTmemProjW): the workers move the item's 8
// weight blocks from the ring into tensor memory right after NORM, and all 8 activation blocks land at once, the first
// kActRingBlocks in the ring's region, the others in the scratch. Otherwise the weights stay in the ring and the
// activation streams through kActBufs scratch buffers (three blocks in flight: the stream from L2 is latency-bound).
constexpr bool kProjTmemW = false;  // non-mega: the streamed PROJ below (see kProjTwoPass)
constexpr uint32_t kActBlockBytes = uint32_t(kTokens) * 128;
// Two-pass PROJ (T > 160: the accumulator of every token and the weights do not fit tensor memory with every scale
// column): the item's weights move into tensor memory (as kProjTmemW), every activation block is requested at once (token
// tile 1's 8 blocks with every scale atom into the scratch at XqReady, tile 0's into the ring's region once the weights
// left it) and the products run per token tile: tile 1 (N = T - 128) first, then tile 0 (N = 128), the activation scale
// atoms of one tile at a time in a 32-column window. Tile 1's partials are stored and released (PartReady of (head, tile
// 1)) by worker groups 1..3 while tile 0's activation lands; then every worker stores tile 0's. The activation's TMA box
// is 64 tokens.
// Non-mega: the stage's weights arrive from HBM well after its activation (the NORM stage's image, L2), so the products
// stream (weights as shared-memory operands in the ring, block by block as they land, the activation through three
// scratch buffers, N = kTokens <= 256 in one accumulator) instead of waiting for every weight to reach tensor memory
// (the persistent kernel's two-pass form, which overlapped the weights with NORM on other CTAs).
constexpr bool kProjTwoPass = false;
constexpr int kPartTiles = kProjTwoPass ? 2 : 1;      // PartReady counters per head (one per token tile)
constexpr int kTile1Tokens = kTokens - kTileM;        // tile 1's tokens (N of its products)
constexpr int kXqBoxRows = kProjTwoPass ? 64 : kTokens;
static_assert(!kProjTwoPass || (kTile1Tokens % kXqBoxRows == 0 && kTileM % kXqBoxRows == 0 && kTile1Tokens % 8 == 0),
              "the two passes load whole 64-token boxes");
// Two-pass: a scratch block holds one K block of tile 1 (kTile1Tokens x 128 B); tile 0's blocks fill the ring's region.
constexpr uint32_t kActBufBytes = kProjTwoPass ? uint32_t(kTile1Tokens) * 128 : kActBlockBytes;
constexpr uint32_t kTile0BlockBytes = uint32_t(kTileM) * 128;
static_assert(!kProjTwoPass || (kItemBlocks * kTile0BlockBytes <= kRingBytes && kActBufBytes % 1024 == 0),
              "tile 0's blocks fill the ring's region; tile 1's keep 1024-byte alignment");
constexpr int kActRingBlocks = kProjTmemW ? int(kRingBytes / kActBlockBytes) : 0;  // 7 (T <= 144) / 6
constexpr int kActBufs = kProjTmemW ? kItemBlocks - kActRingBlocks : (kProjTwoPass ? kItemBlocks : 3);  // scratch blocks
// act_full barriers (two-pass: tile 0's block b on [b], tile 1 with every scale atom on [kItemBlocks]).
constexpr int kActBars = kProjTmemW ? kItemBlocks : (kProjTwoPass ? kItemBlocks + 1 : kActBufs);
static_assert(!kProjTmemW || (kActRingBlocks >= 1 && kActRingBlocks < kItemBlocks), "the activation splits ring / scratch");
constexpr uint32_t kActImage = 0;
constexpr uint32_t kActScale = kActImage + kActBufs * kActBufBytes;
constexpr uint32_t kWeightScale = kActScale + kItemBlocks * kActBlockAtomBytes;
constexpr uint32_t kProjScratchBytes = kWeightScale + kItemBlocks * kSfAtomBytes;
static_assert(kActBlockBytes % 1024 == 0 && kActBufBytes % 1024 == 0, "every activation buffer keeps 1024-byte alignment");
// SCORE streams its KI pages through kKiBufs single-page buffers, kKiBufsPerGroup per worker group (page k of
// the CTA's range -> group k % kGroups, buffer k % kKiBufs, refilled by its own group), all in the ring's region (free
// once PROJ released the slots).
// Three per group (12 per CTA, every buffer in the ring's region): long ranges stream at the HBM floor with 8 .. 12
// pages in flight per CTA; more outstanding pages only deepen the HBM queues.
constexpr int kKiBufsPerGroup = 4;
constexpr int kKiBufs = kGroups * kKiBufsPerGroup;  // 12
// A group streams its range with kKiBufsPerGroup pages in flight while the CTA's range is at most kKiLongRangePages pages
// long, with kKiDepthLong beyond (long ranges stream at the HBM floor: deeper queues only slowed them).
constexpr int kKiLongRangePages = 400;
constexpr int kKiDepthLong = kKiBufsPerGroup > 3 ? 3 : kKiBufsPerGroup;
constexpr int kKiRingFit = int(kRingBytes / kKiPageStride);  // 14
constexpr int kKiRingBufs = kKiBufs < kKiRingFit ? kKiBufs : kKiRingFit;  // 12 in the ring's region
constexpr int kKiSideBufs = kKiBufs - kKiRingBufs;            // 0 in the scratch
constexpr uint32_t kKiSide = 0;
constexpr uint32_t kKiSideEnd = kKiSide + uint32_t(kKiSideBufs) * kKiPageStride;
static_assert(kKiPageStride % 1024 == 0, "the KI buffers keep the 128B-swizzle alignment");
// SCORE (after PROJ's region, so its page table can be staged at the entry): the segments' QI tiles [8 rows][128 B]
// K-major SW128, the range's physical KI pages, per-warp row maxima.
constexpr uint32_t kScoreN = 8;  // MMA N: the 8 QI rows (TS form, M = 128, N = 8: no zero-padded rows)
// (Past the row's Q stash, proj::kQStash .. + 2 KB, as well.)
constexpr uint32_t kQiTile = kProjScratchBytes > 43008u ? kProjScratchBytes : 43008u;
constexpr uint32_t kQiTileBytes = kScoreN * 128;
constexpr uint32_t kScorePages = kQiTile + kMaxScoreSegs * kQiTileBytes;  // int [kMaxScorePagesPerCta]
constexpr uint32_t kScoreMaxima = (kScorePages + kMaxScorePagesPerCta * 4 + 15) / 16 * 16;  // f32 [2][4][4][8]
constexpr uint32_t kScoreScratchEnd = kScoreMaxima + 2 * kGroups * kGroupWarps * kRows * 4;
// ATTN (after SCORE, from offset 0): Q tile, the merge state, then the group items' four V images, P images (2 KB each)
// and partials (512 B each); then OPROJ's Wo scale atoms (loaded while ATTN runs, after its region).
constexpr uint32_t kAttnScratchBytes = 16384 + 4 * (16384 + 2048 + 512) + kOprojBlocks * kSfAtomBytes;
constexpr uint32_t kScratchBytes = kScoreScratchEnd > kAttnScratchBytes ? kScoreScratchEnd : kAttnScratchBytes;
// Past every OP's scratch: the Q tile [16 heads][128 B] (SW128) of the CTA's second ATTN run, written while its
// primary row runs: a helper chunk's row (staged from the owner's Q records by the producer warp's idle lanes) or an
// owner's own overflow slots (written by its overflow Q finish).
constexpr uint32_t kRunQTile = (kScratchBytes + 1023u) / 1024u * 1024u;
constexpr uint32_t kDynamicSmem = kRingBytes + kRunQTile + kHeads * kHeadDim;
constexpr uint32_t kDynamicSmemAlloc = kDynamicSmem + 1024;  // slack to 1024-align the ring
static_assert(kDynamicSmemAlloc + 2048 <= 232448, "dynamic plus static shared memory fits");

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
constexpr uint32_t kTmemProjW = 256;  // the PROJ weight blocks (kProjTmemW: block b at kTmemProjW + 32 b)
// Two-pass PROJ: SFA at kTmemProjSfa, the window of one token tile's activation scale atoms (block b at kTmemP2Sfb + 4 b),
// the accumulator (token t at kTmemP2Acc + t), the weights from kTmemProjW.
constexpr uint32_t kTmemP2Sfb = kTmemProjSfa + 4 * kItemBlocks;  // 32
constexpr uint32_t kTmemP2Acc = kTmemP2Sfb + 4 * kItemBlocks;    // 64
static_assert(!kProjTwoPass || (kTmemP2Acc + kTokens <= kTmemProjW && kTmemProjW + 32 * kItemBlocks <= kTmemCols),
              "two-pass PROJ tensor memory: scales, the window, every token's accumulator and the weights");
static_assert(!kProjTmemW || (kTmemProjAcc + kTokens <= kTmemProjW && kTmemProjW + 32 * kItemBlocks <= kTmemCols),
              "PROJ weights in tensor memory past the accumulator");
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
// PROJ partials of head slot h complete: one release arrival per K split of the head (6 per call); with a two-pass PROJ
// one counter per (head slot, token tile) (counter kCntPartReady0 + h + kHeadSlots t).
constexpr int kCntPartReady0 = 8;
constexpr int kCntOReady1 = kCntPartReady0 + kPartTiles * kHeadSlots;  // OPROJ round 1
constexpr int kCounterLines = 64;
static_assert(kCntOReady1 < kCounterLines, "one counter line per counter");
// The PartReady counter of (head slot, token): its token tile's.
__host__ __device__ constexpr int part_ready(int head, int tok) {
  return kCntPartReady0 + head + (kProjTwoPass && tok >= kTileM ? kHeadSlots : 0);
}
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
// The overflow rows' Q tiles ([16 heads][128 B] SW128 images, 2 KB each), written by the owners' overflow Q finish and
// released by the row's QDone counter (one release per call), bulk-copied by the helper CTAs' producer lanes.
constexpr size_t kOvQTile = (kOprojPart + kOprojPartBytes + 127) / 128 * 128;
constexpr size_t kOvQTileBytes = size_t(kOverflowRows) * kHeads * kHeadDim;
constexpr size_t kQDone = (kOvQTile + kOvQTileBytes + 127) / 128 * 128;
constexpr size_t kQDoneBytes = size_t(kOverflowRows) * kLine;
constexpr size_t kBytes = (kQDone + kQDoneBytes + 4095) / 4096 * 4096;
}  // namespace arena

}  // namespace attention_b17_24::ATTENTION_NS

namespace attention_b17_24::ATTENTION_NS {
static_assert(kMaxScorePagesPerCta >= (kBatch * (kMaxPages - 1) + kDelaySum + kGrid - 1) / kGrid + 1,
              "the balanced SCORE ranges fit the page table staging");
}  // namespace attention_b17_24::ATTENTION_NS
