/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// Request-count-dependent geometry, arena layout and static work schedule of the MiniMax-M3.1 TP4
// decode Attention tensor-core OPs (three to eight requests per call).
//
// The kernel is a persistent 148-CTA grid. Every CTA runs a fixed chain of OPs (NORM -> PROJ ->
// QKFIN -> SCORE -> TOPK -> ATTN -> COMBINE -> OPROJ -> FINAL, each gated by its role). The producer
// warp streams weight blocks and cache pages into a shared-memory ring, the issue warp drives the
// tensor cores (tcgen05, accumulators in tensor memory) and four worker groups convert, stage and
// reduce. All sides enumerate the same item sequence through the pure functions below.
#pragma once

#include "params.cuh"

// Each translation unit instantiates the kernel for one request count: ATTENTION_BATCH selects
// the role table and the arena layout; the code lives in namespace attention_b3_8::batch<N>.
#ifndef ATTENTION_BATCH
#error "define ATTENTION_BATCH (requests per call) before including the Attention instance"
#endif
#define ATTENTION_NS_CAT2(a, b) a##b
#define ATTENTION_NS_CAT(a, b) ATTENTION_NS_CAT2(a, b)
#define ATTENTION_NS ATTENTION_NS_CAT(batch, ATTENTION_BATCH)

namespace attention_b3_8::ATTENTION_NS {

// ---- requests and tokens ---------------------------------------------------------
// One request has 8 physical rows (Q <= 8 valid tokens at the tail); request b owns rows 8 b .. 8 b + 7.
constexpr int kBatch = ATTENTION_BATCH;
static_assert(kBatch >= 3 && kBatch <= 8, "this tree serves three to eight requests per call");
constexpr int kRows = 8;
constexpr int kTokens = kRows * kBatch;  // 24 .. 64: the N of every projection MMA
static_assert(kTokens <= mailbox::kMtTokens, "the multi-token mailbox holds every token");

// ---- NORM: (token, slice) tasks on the last kNormCtas CTAs ---------------------------
// The largest slice count with kTokens x slices <= kGrid and 128-aligned slices.
constexpr int kNormSlices = kTokens <= 24 ? 6 : kTokens <= 32 ? 4 : kTokens <= 48 ? 3 : 2;
constexpr int kNormSliceK = kHidden / kNormSlices;  // 1024 .. 3072
constexpr int kNormSliceBlocks = kNormSliceK / kBlockK;
constexpr int kNormCtas = kTokens * kNormSlices;  // token = c % kTokens, slice = c / kTokens
constexpr int kNormCtaBase = kGrid - kNormCtas;
static_assert(kNormCtas <= kGrid && kNormSliceK % kBlockK == 0, "NORM tasks fit the grid");
static_assert(kNormSliceK / 8 <= kWorkerThreads, "one thread per 8 values of a slice");

// ---- PROJ: one item (head tile, K split) per CTA 0 .. kProjItems - 1 ---------------------------
// The QI / KI tiles first, then Q (heads 0..15), K, V, every head in 6 splits of 8 blocks. Tile = head slot (128 rows
// each). (Non-mega: the FIN stage kernel starts only once every PROJ item is complete, so the indexer heads gain
// nothing from finer splits; 6 splits fold without the two-half exchange and leave 28 SMs free during PROJ.)
constexpr int kIdxSplits = 6, kIdxBlocks = kHiddenBlocks / kIdxSplits;  // 8
constexpr int kQkvSplits = 6, kQkvBlocks = kHiddenBlocks / kQkvSplits;   // 8
constexpr int kIdxItems = 2 * kIdxSplits;                                // 24
constexpr int kProjItems = kIdxItems + (kHeadSlots - 2) * kQkvSplits;    // 132
constexpr int kMaxSplits = kIdxSplits;
constexpr int kMaxItemBlocks = kQkvBlocks;
static_assert(kIdxBlocks % kXqBoxBlocks == 0 && kQkvBlocks % kXqBoxBlocks == 0, "whole activation boxes");
static_assert(kProjItems <= kGrid, "one PROJ item per CTA");
struct ProjItem {
  int head, split, block0, blocks;  // weight rows 128 head .., K blocks block0 .. block0 + blocks - 1
};
__host__ __device__ constexpr int head_splits(int head) { return head >= kHeadQi ? kIdxSplits : kQkvSplits; }
__host__ __device__ constexpr bool has_proj_item(int cta) { return cta < kProjItems; }
__host__ __device__ constexpr ProjItem proj_item(int cta) {
  return cta < kIdxItems
             ? ProjItem{kHeadQi + cta / kIdxSplits, cta % kIdxSplits, (cta % kIdxSplits) * kIdxBlocks, kIdxBlocks}
             : ProjItem{(cta - kIdxItems) / kQkvSplits, (cta - kIdxItems) % kQkvSplits,
                        ((cta - kIdxItems) % kQkvSplits) * kQkvBlocks, kQkvBlocks};
}

// ---- head finishers: one (head or Q head pair, request) task per CTA ------------------------
// QI / KI of request b on CTAs kIdxFinishBase + 2 b (+ 1): no PROJ item, so they wait from the entry;
// Q heads (h, h + 8) of request b on CTA kQFinishBase + 8 b + h and K / V of request b on CTAs
// kKvFinishBase + 2 b (+ 1), each after that CTA's own PROJ item.
constexpr int kIdxFinishBase = kProjItems;
constexpr int kQFinishBase = kIdxItems;
constexpr int kQFinishers = 8 * kBatch;
constexpr int kKvFinishBase = kQFinishBase + kQFinishers;
static_assert(kIdxFinishBase + 2 * kBatch <= kGrid && kKvFinishBase + 2 * kBatch <= kProjItems,
              "finisher CTAs fit");
struct FinishTask {
  int heads[2], nh, request;  // nh = 0: no task
};
__host__ __device__ constexpr FinishTask finish_task(int cta) {
  return cta >= kIdxFinishBase && cta < kIdxFinishBase + 2 * kBatch
             ? FinishTask{{(cta - kIdxFinishBase) % 2 ? kHeadKi : kHeadQi, 0}, 1, (cta - kIdxFinishBase) / 2}
         : cta >= kQFinishBase && cta < kQFinishBase + kQFinishers
             ? FinishTask{{(cta - kQFinishBase) % 8, (cta - kQFinishBase) % 8 + 8}, 2, (cta - kQFinishBase) / 8}
         : cta >= kKvFinishBase && cta < kKvFinishBase + 2 * kBatch
             ? FinishTask{{(cta - kKvFinishBase) % 2 ? kHeadV : kHeadK, 0}, 1, (cta - kKvFinishBase) / 2}
             : FinishTask{{0, 0}, 0, 0};
}
// Arrivals per call on the cache-row counters: one per KI finisher, one per K and V finisher.
constexpr int kKiReadyArrivals = kBatch;
constexpr int kKvReadyArrivals = 2 * kBatch;

// ---- SCORE: history pages 0 .. P_b - 2 of every request with P_b > 16 pages. Every such request owns a
// contiguous block of CTAs (one, plus its share of the others in proportion to its pages) and splits its
// pages evenly over them, so a CTA's range lies inside one request (a range that crosses a request
// boundary streams its second segment measurably slower: an even split of the concatenated pages over the grid
// measured slower at eight requests). The SCORE loops still read every page's request, logical page and fresh-page
// bound through a segment cursor (score_seg_of). Streamed page by page through the KI buffers.
__host__ __device__ inline int history_pages(int kv) {
  const int pages = (kv + kPage - 1) / kPage;
  return pages > kTopK ? pages - 1 : 0;
}
// First page that may hold rows written by this call, and the pages row r of a request can see.
__host__ __device__ inline int new_row_page(int kv) { return (kv - kRows) / kPage; }
__host__ __device__ inline int visible_pages(int kv, int r) { return (kv - kRows + r) / kPage + 1; }
// Head-finisher CTAs start their SCORE pages after their finish task, when the other CTAs of the request's block have
// decoded their first pages: inside a block every finisher CTA takes kFinisherDeficit pages fewer than the others (none
// when the block has too few pages), so the block's CTAs end SCORE together and the request's TOPK starts earlier.
constexpr int kFinisherDeficit = 3;
// Finisher CTAs form two contiguous ranges: Q heads then K / V on kQFinishBase .., QI / KI on kIdxFinishBase ..
__host__ __device__ constexpr int finishers_in(int a, int b) {
  return (b < kKvFinishBase + 2 * kBatch ? b : kKvFinishBase + 2 * kBatch) - (a > kQFinishBase ? a : kQFinishBase) > 0
             ? (b < kKvFinishBase + 2 * kBatch ? b : kKvFinishBase + 2 * kBatch) - (a > kQFinishBase ? a : kQFinishBase)
             : 0;
}
__host__ __device__ constexpr int idx_finishers_in(int a, int b) {
  return (b < kIdxFinishBase + 2 * kBatch ? b : kIdxFinishBase + 2 * kBatch) - (a > kIdxFinishBase ? a : kIdxFinishBase) > 0
             ? (b < kIdxFinishBase + 2 * kBatch ? b : kIdxFinishBase + 2 * kBatch) - (a > kIdxFinishBase ? a : kIdxFinishBase)
             : 0;
}
__host__ __device__ constexpr int head_finishers_in(int a, int b) { return finishers_in(a, b) + idx_finishers_in(a, b); }
static_assert(kQFinishBase + kQFinishers == kKvFinishBase, "Q and K / V finishers are one contiguous range");
// Row-aligned request counts with few pages per CTA (at most kScoreAwarePagesPerCta on average): the request blocks are
// contiguous ranges of SCORE positions (score_position) that interleave the head-finisher CTAs evenly among the others,
// so no block is mostly finishers, and a finisher position takes kScoreInterleaveDeficit pages fewer (none when the
// block's pages do not cover that). With more pages per CTA the blocks stay contiguous CTA ranges, aligned with the
// requests' ATTN groups (a request's TOPK and ATTN then start as soon as its own block is done).
constexpr bool kScoreRowAligned = kBatch < 6 && 4 * (kGrid / kBatch) >= kRows * kTopK;  // = kRowAligned (asserted below)
constexpr int kScoreAwarePagesPerCta = 32;
constexpr int kScoreInterleaveDeficit = 5;
constexpr int kScoreFinishers = 12 * kBatch;  // Q head pairs (8 B) and K / V (2 B) from kQFinishBase, QI / KI (2 B)
constexpr int kScoreOthers = kGrid - kScoreFinishers;
__host__ __device__ constexpr bool score_finisher(int cta) { return head_finishers_in(cta, cta + 1) != 0; }
__host__ __device__ constexpr int score_finisher_index(int cta) {
  return cta < kIdxFinishBase ? cta - kQFinishBase : 10 * kBatch + cta - kIdxFinishBase;
}
__host__ __device__ constexpr int score_other_index(int cta) {
  return cta < kQFinishBase ? cta : cta < kIdxFinishBase ? cta - 10 * kBatch : cta - 12 * kBatch;
}
// Finisher positions among the first x SCORE positions (position v holds a finisher iff this grows at v + 1).
__host__ __device__ constexpr int score_finishers_before(int x) { return x * kScoreFinishers / kGrid; }
__host__ __device__ constexpr int score_position(int cta) {
  return score_finisher(cta) ? ((score_finisher_index(cta) + 1) * kGrid + kScoreFinishers - 1) / kScoreFinishers - 1
                             : score_other_index(cta) * kGrid / kScoreOthers;
}
constexpr bool score_positions_ok() {
  bool seen[kGrid] = {};
  int finishers = 0;
  for (int c = 0; c < kGrid; ++c) {
    const int v = score_position(c);
    if (v < 0 || v >= kGrid || seen[v]) return false;
    seen[v] = true;
    if ((score_finishers_before(v + 1) > score_finishers_before(v)) != score_finisher(c)) return false;
    finishers += score_finisher(c) ? 1 : 0;
  }
  return finishers == kScoreFinishers && kScoreOthers > 0 && head_finishers_in(0, kGrid) == kScoreFinishers;
}
static_assert(score_positions_ok(), "the SCORE positions are a permutation with the finishers at their positions");
// A request's block has more than (kGrid - kBatch) * pages / total CTAs, so its CTAs hold fewer than
// total / (kGrid - kBatch) pages each (plus the finisher deficit the others take over).
constexpr int kMaxScorePagesPerCta =
    (kBatch * (kMaxPages - 1) + kGrid - kBatch - 1) / (kGrid - kBatch) + kFinisherDeficit + 1;
static_assert(kScoreAwarePagesPerCta * kGrid / (kGrid - kBatch) + kScoreInterleaveDeficit + 1 <= kMaxScorePagesPerCta,
              "an interleaved range fits the SCORE page table");
struct ScoreSeg {
  int request, first, count, local;  // pages first .. first + count - 1 of request; local = offset in the CTA range
};
struct ScoreWork {
  int segs, pages, items;
  int fresh;  // the first range page that may hold rows written by this call (INT_MAX: none)
  ScoreSeg seg[kBatch];
};
// Written in place (the work lives in shared memory: a dynamically indexed local copy would be local memory).
// Non-mega SCORE stage kernel: no CTA of the SCORE grid runs another OP and TOPK starts only once every SCORE CTA has
// completed, so the concatenated history pages of all requests split over the whole grid (ranges may cross request
// boundaries: segments, at most kBatch) and the stage ends with its slowest CTA. Blocks are dispatched in block order:
// the first kGrid - kScoreLate find SMs free of the FIN stage kernel (kScoreLate = 12 B blocks of 512 threads, one per
// SM, resident beside PROJ), the last kScoreLate start only when FIN blocks exit (after FIN completed), several
// microseconds later. Those take kScoreLateDeficit pages fewer (none when the pages do not cover that: then the others
// split them evenly). fresh = the first range page that may hold rows written by this call (any segment).
constexpr int kScoreLate = 12 * kBatch;
// SCORE blocks (<= 64 registers, compact scratch) are resident beside the FIN blocks: every block starts its range
// at about the same time, so the late blocks take no pages fewer (an even split).
constexpr int kScoreLateDeficit = 0;
static_assert(kScoreLate < kGrid, "some SCORE blocks start early");
static_assert((kBatch * (kMaxPages - 1) + kScoreLate * kScoreLateDeficit) / kGrid + 1 <= kMaxScorePagesPerCta &&
                  kScoreLateDeficit + 1 <= kMaxScorePagesPerCta,
              "every SCORE range fits the SCORE page table");
// Pages of the blocks before block c (c = 0 .. kGrid).
__host__ __device__ inline int score_cum(int total, int c) {
  const int early = kGrid - kScoreLate;
  if (int64_t(total) + int64_t(kScoreLate) * kScoreLateDeficit >= int64_t(kGrid) * kScoreLateDeficit) {
    const int64_t a = int64_t(total) + int64_t(kScoreLate) * kScoreLateDeficit;
    return int(a * c / kGrid) - kScoreLateDeficit * (c > early ? c - early : 0);
  }
  return int(int64_t(total) * (c < early ? c : early) / early);
}
__host__ __device__ inline void score_work(const int (&kv)[kBatch], int cta, ScoreWork &w) {
  int total = 0;
  for (int b = 0; b < kBatch; ++b) total += history_pages(kv[b]);
  w.segs = 0;
  w.pages = 0;
  w.items = 0;
  w.fresh = 0x7fffffff;
  const int lo = score_cum(total, cta), hi = score_cum(total, cta + 1);
  for (int b = 0, base = 0; b < kBatch; ++b) {
    const int n = history_pages(kv[b]);
    const int first = lo > base ? lo : base, end = hi < base + n ? hi : base + n;
    if (first < end) {
      w.seg[w.segs] = ScoreSeg{b, first - base, end - first, first - lo};
      ++w.segs;
      const int fr = new_row_page(kv[b]);  // request pages >= fr may hold rows written by this call
      if (w.fresh == 0x7fffffff && end - base > fr) w.fresh = (first - lo) + (fr > first - base ? fr - (first - base) : 0);
    }
    base += n;
  }
  w.pages = hi > lo ? hi - lo : 0;
  w.items = w.pages;
}
// The segment of range page k, searched forward from segment s (a caller visits its pages in increasing order).
__host__ __device__ inline int score_seg_of(const ScoreWork &w, int k, int s) {
  while (s + 1 < w.segs && k >= w.seg[s + 1].local) ++s;
  return s;
}

// ---- ATTN: request b on CTAs b kAttnGroup .. (b + 1) kAttnGroup - 1, one item per distinct selected page ----
// Row pairs (kRowPair, from kRowPairMinBatch requests: every request needs two rounds of the worker groups anyway):
// row R = 8 b + r on the CTA pair (cluster) 2 R, 2 R + 1. Cluster rank k serves the row's slots 8 k .. 8 k + 7 (one
// one-row item per selected page) and merges heads 8 k .. 8 k + 7 of the row's 16 splits, its own and the peer's
// through distributed shared memory (no split records, no separate COMBINE); rank 0 runs the row's TOPK and hands
// slots 8 .. 15 to rank 1 through distributed shared memory.
// Non-mega: every request count uses the row pairs. Each pair merges its row's splits inside the cluster (no COMBINE
// stage kernel and its kernel boundary), and with 2 T = 48 .. 80 CTAs at three to five requests the TOPK_ATTN stage
// leaves most SMs to the OPROJ blocks' Wo prologue (row-aligned groups and the generic layout occupy 145 .. 148).
constexpr int kRowPairMinBatch = 3;
constexpr bool kRowPair = kBatch >= kRowPairMinBatch;
// Row quads: when four CTAs per row fit the grid (three and four requests: 96 / 128 CTAs) a row runs on a cluster of
// kRowCtas = 4 CTAs; rank k serves slots 4 k .. 4 k + 3 (one round of the four worker groups instead of two) and merges
// heads 4 k .. 4 k + 3 of the row's 16 splits (the words of the other ranks' slots through distributed shared memory).
// Otherwise row pairs (kRowCtas = 2). The per-split arithmetic and the merge order are the same for both.
constexpr int kRowCtas = kRowPair && 4 * kTokens <= kGrid ? 4 : 2;
constexpr int kPairSlots = kTopK / kRowCtas;   // slots of a CTA of the row's cluster
constexpr int kRankHeads = kHeads / kRowCtas;  // heads a CTA of the row's cluster merges
constexpr int kRowPairCtas = kRowCtas * kTokens;
static_assert(kRowPairCtas <= kGrid || !kRowPair, "every row's CTA cluster fits the grid");
static_assert(kPairSlots % kGroups == 0 && kPairSlots >= kGroups, "whole rounds of the worker groups per CTA");
constexpr int kAttnGroup = kGrid / kBatch;
constexpr int kMaxAttnItems = kRowPair ? kPairSlots : (kRows * kTopK + kAttnGroup - 1) / kAttnGroup;
__host__ __device__ constexpr int attn_request(int cta) {
  return kRowPair ? (cta < kRowPairCtas ? cta / (kRowCtas * kRows) : -1) : (cta < kAttnGroup * kBatch ? cta / kAttnGroup : -1);
}
// ---- ATTN with at most four requests (one-row items fit one round of the group's worker groups): row-aligned groups.
// Group CTA jc of request b serves row jc % 8 (the k = jc / 8-th of the row's ra_row_ctas CTAs): it selects the row's
// TopK itself (no TopK records between CTAs) and runs the row's slots k, k + n, k + 2 n, .. as one-row items; COMBINE
// merges the split records as for every other request count.
constexpr bool kRowAligned = !kRowPair && 4 * kAttnGroup >= kRows * kTopK;

__host__ __device__ constexpr int ra_row_ctas(int r) { return (kAttnGroup - r + kRows - 1) / kRows; }
static_assert(!kRowAligned || ra_row_ctas(kRows - 1) >= 1, "every row has a CTA");

// ---- TOPK: one row per CTA (after its SCORE range): row r of request b on CTA b kAttnGroup + kAttnGroup - 8 + r,
// the last CTAs of the request's ATTN group (item k of a request goes to group CTA k mod kAttnGroup, so these
// CTAs, whose item lists start after their TOPK, never hold more items than the group's first CTAs); with row
// pairs on both CTAs of the row's pair (each selects the row itself: no hand-off between them) ----
constexpr int kTopkGroupBase = kAttnGroup - kRows;
static_assert(kTopkGroupBase >= 0, "a request's TOPK rows fit its ATTN group");
__host__ __device__ constexpr bool is_topk_cta(int cta) {
  return kRowPair      ? cta < kRowPairCtas
         : kRowAligned ? cta < kAttnGroup * kBatch
                       : (cta < kAttnGroup * kBatch && cta % kAttnGroup >= kTopkGroupBase);
}
__host__ __device__ constexpr int topk_cta_row(int cta) {
  return kRowPair      ? cta / kRowCtas
         : kRowAligned ? (cta / kAttnGroup) * kRows + (cta % kAttnGroup) % kRows
                       : (cta / kAttnGroup) * kRows + cta % kAttnGroup - kTopkGroupBase;
}

// ---- OPROJ: one item (Wo M tile of 128 channels, K half) per CTA 0 .. kOprojItems - 1; the CTA of
// split 1 reduces the tile (split 0's partial records + its own accumulator) and publishes it ----
constexpr int kOprojSplits = 2;
constexpr int kOprojBlocks = kAttnBlocks / kOprojSplits;  // 8
constexpr int kOprojItems = kWoTiles * kOprojSplits;     // 96
static_assert(kOprojBlocks <= kMaxItemBlocks && kOprojBlocks % kXqBoxBlocks == 0, "OPROJ operands fit the PROJ ones");
__host__ __device__ constexpr bool has_oproj_item(int cta) { return cta < kOprojItems; }
__host__ __device__ constexpr ProjItem oproj_item(int cta) {
  return ProjItem{cta / kOprojSplits, cta % kOprojSplits, (cta % kOprojSplits) * kOprojBlocks, kOprojBlocks};
}

// ---- FINAL: one token per CTA pair (cluster) on the last 2 kTokens CTAs; cluster rank h owns channels 3072 h .. ----
constexpr int kFinalCtaBase = kGrid - 2 * kTokens;
static_assert(kFinalCtaBase >= 0 && kFinalCtaBase % 2 == 0, "every token's FINAL halves form one cluster");
__host__ __device__ constexpr bool is_final_cta(int cta) { return cta >= kFinalCtaBase; }

// ---- shared-memory page ring and scratch ---------------------------------------------------
constexpr int kRingSlots = 4;
constexpr uint32_t kRingBytes = kRingSlots * kSlotBytes;  // 128 KB
static_assert(kMaxItemBlocks <= kRingSlots * kBlocksPerSlot, "a PROJ item's weights fit the ring");
// Scratch: the PROJ activation image (K-major SW128, [block][token][128 B]) and its scale atoms.
constexpr uint32_t kActImage = 0;
constexpr uint32_t kActImageBytes = kMaxItemBlocks * kTokens * 128;
constexpr uint32_t kActScale = kActImageBytes;  // [block][512 B]
constexpr uint32_t kWeightScale = kActScale + kMaxItemBlocks * kSfAtomBytes;  // [block][512 B]
constexpr uint32_t kProjScratchBytes = kWeightScale + kMaxItemBlocks * kSfAtomBytes;
// SCORE streams its KI pages through kKiBufs single-page buffers, kKiBufsPerGroup per worker group (page k of
// the CTA's range -> group k % kGroups, buffer k % kKiBufs, refilled by its own group): kKiRingBufs in the ring's
// region (free once PROJ released the slots), kKiSideBufs in the PROJ region of the scratch (free once the
// workers staged the QI tiles).
// (Four per group: fewer copies in flight per SM keep the issue threads' TMA refills from stalling behind a full copy
// queue, which delays the products they also issue.)
constexpr int kKiBufsPerGroup = 4;
constexpr int kKiBufs = kGroups * kKiBufsPerGroup;  // 16
constexpr int kKiRingBufs = int(kRingBytes / kKiPageStride);  // 14
constexpr int kKiSideBufs = kKiBufs - kKiRingBufs;            // 2
constexpr uint32_t kKiSide = 0;
constexpr uint32_t kKiSideEnd = kKiSide + kKiSideBufs * kKiPageStride;
static_assert(kKiPageStride % 1024 == 0, "the KI buffers keep the 128B-swizzle alignment");
// SCORE (after PROJ's region and the side KI buffers, so its page table can be staged at the entry):
// the segments' QI tiles [16 rows][128 B] K-major SW128 (rows 8..15 zero), the range's physical KI
// pages, per-warp row maxima.
constexpr uint32_t kScoreN = 16;  // MMA N: 8 QI rows, zero-padded (TS form, M = 128)
// Non-mega: SCORE is its own stage kernel (no PROJ operands, TOPK page table or FINAL region share its CTA), so its
// scratch starts right after the side KI buffers: a SCORE block (about 166 KB at eight requests) then fits beside a FIN
// block (24 KB) and becomes resident before FIN completes.
constexpr uint32_t kQiTile = (kKiSideEnd + 1023u) / 1024u * 1024u;
constexpr uint32_t kQiTileBytes = kScoreN * 128;
constexpr uint32_t kScorePages = kQiTile + kBatch * kQiTileBytes;  // int [kMaxScorePagesPerCta]
constexpr uint32_t kScoreMaxima = (kScorePages + kMaxScorePagesPerCta * 4 + 15) / 16 * 16;  // f32 [2][4][4][8]
constexpr uint32_t kScoreScratchEnd = kScoreMaxima + 2 * kGroups * kGroupWarps * kRows * 4;
// ATTN (after SCORE, from offset 0): Q tile, then either the joint items' K / V / P images (16 KB each) and
// column partials, or the group items' four V images, P images (2 KB each) and partials (512 B each); then
// OPROJ's Wo scale atoms (loaded while ATTN runs, after its region).
constexpr uint32_t kAttnScratchBytes = 16384 + 4 * (16384 + 2048 + 512) + kMaxItemBlocks * kSfAtomBytes;
constexpr uint32_t kScratchBytes = kScoreScratchEnd > kAttnScratchBytes ? kScoreScratchEnd : kAttnScratchBytes;
constexpr uint32_t kDynamicSmem = kRingBytes + kScratchBytes;
constexpr uint32_t kDynamicSmemAlloc = kDynamicSmem + 1024;  // slack to 1024-align the ring
static_assert(kDynamicSmemAlloc + 4096 <= 232448, "dynamic plus static shared memory fits");
static_assert(kActImageBytes % 1024 == 0, "every operand image keeps 1024-byte alignment");

// ---- tensor memory (one allocation of 512 columns per CTA) -------------------------------------
constexpr uint32_t kTmemCols = 512;
// PROJ / OPROJ: scale columns, then one accumulator (kTokens columns) per issuing part (one ring slot of
// weight blocks each; the epilogue adds the parts in part order).
constexpr uint32_t kTmemProjSfa = 0;                      // 4 columns per K128 block
constexpr uint32_t kTmemProjSfb = kTmemProjSfa + 4 * kMaxItemBlocks;
constexpr uint32_t kTmemProjAcc = kTmemProjSfb + 4 * kMaxItemBlocks;  // part j at kTmemProjAcc + kTmemProjPart j
constexpr uint32_t kTmemProjPart = 64;
constexpr int kMaxProjParts = kMaxItemBlocks / kBlocksPerSlot;  // 4
// OPROJ: one accumulator (kTokens columns at kTmemProjAcc) and the Wo half-tile as the tensor-memory A operand (lane =
// weight row, 32 columns of four K-consecutive E4M3 values per K128 block), staged from the ring after the CTA's ATTN.
constexpr uint32_t kTmemOprojA = kTmemProjAcc + kTmemProjPart;
static_assert(kTmemOprojA + 32 * kMaxItemBlocks <= kTmemCols, "OPROJ's tensor-memory A operand fits");
static_assert(kTokens <= int(kTmemProjPart) && kTmemProjAcc + kMaxProjParts * kTmemProjPart <= kTmemCols,
              "PROJ tensor memory fits");
// SCORE: per worker group two operand slots (128 keys x 128 E4M3 dims = 32 columns each: page n + 1 is
// decoded during page n's product) and two accumulators (kScoreN columns), after PROJ's columns.
constexpr uint32_t kTmemAttn = 0;  // ATTN: S, then O, of one item (128 columns; after PROJ, before OPROJ)
constexpr int kScoreStages = 2;  // TMEM operand / accumulator stages per worker group
constexpr uint32_t kTmemScoreA = 128;
constexpr uint32_t kTmemScoreAcc = kTmemScoreA + kGroups * kScoreStages * 32;  // [group][stage] accumulators
// (SCORE's columns overlap PROJ's accumulators: SCORE starts after the CTA's PROJ partials were read.)
static_assert(kTmemScoreAcc + kGroups * kScoreStages * kScoreN <= kTmemCols, "SCORE tensor memory fits");

// The attention output reaches OPROJ as tagged records (arena::kOutRec) polled by the OPROJ CTAs, for request counts
// without row pairs; with row pairs every OPROJ CTA would poll twice as many records, so those keep the OReady counters
// and the O-image TMA.
constexpr bool kOutRecords = !kRowPair;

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
// Row pairs: OReady per OPROJ K split (heads 8 s .. 8 s + 7 are merged by the rank-s CTA of every row pair: kTokens
// arrivals each, on kCntOReady for split 0 and kCntOReady1 for split 1); otherwise kCntOReady with kGrid arrivals.
constexpr int kCntOReady1 = 28;
// PROJ partials of head slot h complete: one release arrival per K split of the head (6 or 12 per call).
constexpr int kCntPartReady0 = 8;
constexpr int kCounterLines = 64;
static_assert(kCntPartReady0 + kHeadSlots <= kCounterLines, "one counter line per head slot");
// The split records of request b are complete: one release arrival per CTA of its ATTN group (kAttnGroup per call).
constexpr int kCntAttnDone0 = 48;
static_assert(kCntPartReady0 + kHeadSlots <= kCntOReady1 && kCntOReady1 < kCntAttnDone0, "OReady1 has its own line");
static_assert(kCntPartReady0 + kHeadSlots <= kCntAttnDone0 && kCntAttnDone0 + kBatch <= kCounterLines,
              "one counter line per request");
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
constexpr size_t kOprojPartBytes = size_t(kWoTiles) * kTokens * kTileM * 8;
// The attention output as tagged records for OPROJ: per (row, head) 16 records {E4M3 dims 8 r .. 8 r + 7 (two words), the
// UE8M0 scale code of their K32 group, epoch tag}, written by the merge (COMBINE / row-pair merge) next to o_out / o_sf_out
// and polled by the OPROJ CTAs (each record carries its own completeness: no OReady release / acquire, no O-image TMA).
constexpr size_t kOutRec = (kOprojPart + kOprojPartBytes + 127) / 128 * 128;
constexpr size_t kOutRecBytes = size_t(kTokens) * kHeads * 16 * 16;
constexpr size_t kBytes = (kOutRec + kOutRecBytes + 4095) / 4096 * 4096;
}  // namespace arena

}  // namespace attention_b3_8::ATTENTION_NS
