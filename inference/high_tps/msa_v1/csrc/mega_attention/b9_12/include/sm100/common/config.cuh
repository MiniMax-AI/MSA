/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// Request-count-dependent geometry, arena layout and static work schedule of the MiniMax-M3.1 TP4
// decode Attention tensor-core mega kernel (nine to twelve requests per call).
//
// The kernel is a persistent 148-CTA grid. Every CTA runs a fixed chain of OPs (NORM -> PROJ ->
// QKFIN -> SCORE -> TOPK -> ATTN -> COMBINE -> OPROJ -> FINAL, each gated by its role). The
// producer warp streams weight blocks and cache pages into a shared-memory ring, the issue warp
// drives the tensor cores (tcgen05, accumulators in tensor memory) and four worker groups convert,
// stage and reduce. All sides enumerate the same item sequence through the pure functions below.
#pragma once

#include "params.cuh"

// Each translation unit instantiates the kernel for one request count: MEGA_ATTENTION_BATCH selects
// the role table and the arena layout; the code lives in namespace mega_attention_b9_12::batch<N>.
#ifndef MEGA_ATTENTION_BATCH
#error "define MEGA_ATTENTION_BATCH (requests per call) before including the mega kernel"
#endif
// MEGA_ATTENTION_CP4=1 (the build define of the long variant of this extension,
// mega_attention/_build.py) compiles the context-parallel indexer mode (kCp4Enabled) into every
// instance; the default build compiles it into the instance for 9 requests only.
#ifndef MEGA_ATTENTION_CP4
#define MEGA_ATTENTION_CP4 0
#endif
#define MEGA_ATTENTION_NS_CAT2(a, b) a##b
#define MEGA_ATTENTION_NS_CAT(a, b) MEGA_ATTENTION_NS_CAT2(a, b)
#define MEGA_ATTENTION_NS MEGA_ATTENTION_NS_CAT(batch, MEGA_ATTENTION_BATCH)

namespace mega_attention_b9_12::MEGA_ATTENTION_NS {

// ---- requests and tokens ---------------------------------------------------------
// One request has 8 physical rows (Q <= 8 valid tokens at the tail); request b owns rows 8 b .. 8 b
// + 7.
constexpr int kBatch = MEGA_ATTENTION_BATCH;
static_assert(kBatch >= 9 && kBatch <= 12,
              "this tensor-core mega kernel serves nine to twelve requests per call");
constexpr int kRows = 8;
constexpr int kTokens = kRows * kBatch; // 72 .. 96: the N of every projection MMA
static_assert(kTokens <= mailbox::kMtTokens, "the multi-token mailbox holds every token");

// ---- NORM: one token per CTA on the last kNormCtas CTAs ---------------------------
// The token's K32 groups are quantized by four worker threads each, in kNormPasses passes over the
// 512 workers.
constexpr int kNormCtas = kTokens; // token = c (NORM CTA c = cta - kNormCtaBase)
constexpr int kNormCtaBase = kGrid - kNormCtas;
constexpr int kNormGroupsPerPass = kWorkerThreads / 4; // 128 K32 groups (4 threads x 8 values each)
constexpr int kNormPasses = (kHidden / 32 + kNormGroupsPerPass - 1) / kNormGroupsPerPass; // 2
static_assert(kNormCtas <= kGrid && kHidden % kBlockK == 0,
              "NORM tasks fit the grid and quantize whole K128 blocks");

// ---- PROJ: one item (head tile, K split) per CTA 0 .. kProjItems - 1 ---------------------------
// The QI / KI tiles of the indexer critical path come first: 12 K splits of 4 K128 blocks (one
// activation box of 4 blocks x kTokens rows). Q (heads 0..15), K, V follow with one tile per item
// in 6 K splits of 8 K128 blocks: the item's 8 weight blocks fill the ring and its activation
// streams as two boxes through the one image (box 1 once the MMAs of box 0 have read it). A CTA's
// FP32 partials are then one tile (the head finishers sum 6 splits of it), the bytes each CTA
// stores and each finisher loads per head half of a 12-split tile pair's. Tile = head slot.
constexpr int kIdxSplits = 12, kIdxBlocks = kHiddenBlocks / kIdxSplits; // 4
constexpr int kQkvSplits = 6, kQkvBlocks = kHiddenBlocks / kQkvSplits;  // 8
constexpr int kQkvHeads = kHeadSlots - 2;                               // 18
constexpr int kIdxItems = 2 * kIdxSplits;                               // 24
constexpr int kProjItems = kIdxItems + kQkvHeads * kQkvSplits;          // 132
constexpr int kMaxSplits = kIdxSplits;
constexpr int kMaxItemBlocks =
    kXqBoxBlocks; // K blocks of one activation box (= of the activation image)
// The scale-atom / tensor-memory layout of an item: 2 x 4 blocks (an 8-block item fills both).
constexpr int kMaxItemTiles = 2;
static_assert(kIdxBlocks == kXqBoxBlocks && kQkvBlocks == 2 * kXqBoxBlocks,
              "one or two activation boxes per item");
static_assert(kQkvBlocks <= kMaxItemTiles * kMaxItemBlocks,
              "an 8-block tile fits the scale layout of two 4-block tiles");
static_assert(kProjItems <= kGrid, "one PROJ item per CTA");
struct ProjItem {
  // weight rows 128 head .. 128 head + 127, K blocks block0 .. block0 + blocks - 1
  int head, split, block0, blocks;
};
__host__ __device__ constexpr bool has_proj_item(int cta) { return cta < kProjItems; }
__host__ __device__ constexpr ProjItem proj_item(int cta) {
  return cta < kIdxItems ? ProjItem{kHeadQi + cta / kIdxSplits, cta % kIdxSplits,
                                    (cta % kIdxSplits) * kIdxBlocks, kIdxBlocks}
                         : ProjItem{(cta - kIdxItems) / kQkvSplits, (cta - kIdxItems) % kQkvSplits,
                                    ((cta - kIdxItems) % kQkvSplits) * kQkvBlocks, kQkvBlocks};
}
// K splits (= partial releases per call) of head slot `head`.
__host__ __device__ constexpr int head_splits(int head) {
  return head >= kHeadQi ? kIdxSplits : kQkvSplits;
}
// Ring items (2-block slots) of a PROJ item: its weights fill items 0 .. proj_ring_items - 1.
__host__ __device__ constexpr int proj_ring_items(const ProjItem &it) {
  return it.blocks / kBlocksPerSlot;
}

// ---- head finishers: one (head, request pair) task per CTA ------------------------
// A task serves the 16 tokens of requests 2 j, 2 j + 1 (j = the task's pair; an odd B leaves the
// last pair one request). QI per request and KI per pair: see kKiOnIdle below (the QI finishers
// have no PROJ item, so they wait from the entry); Q heads of pair j on CTAs kQFinishBase +
// kQTasksPerPair j + .., K / V of pair j on CTAs kKvFinishBase + 2 j (+ 1), each after that CTA's
// own PROJ item. Every Q head has its own task (one head's partial loads and finish on the Q path):
// with at most 6 request pairs the 16 Q and 2 K / V tasks per pair fit the PROJ CTAs (static_assert
// below).
constexpr int kReqPairs = (kBatch + 1) / 2; // 5 .. 6
constexpr int kQTasksPerPair = 16;
constexpr int kIdxFinishBase = kProjItems;
constexpr int kQFinishBase = kIdxItems;
constexpr int kQFinishers = kQTasksPerPair * kReqPairs;
constexpr int kKvFinishBase = kQFinishBase + kQFinishers;
// Tokens of a task's pair: 2 x 8, or 8 for the last pair of an odd B.
__host__ __device__ constexpr int pair_tokens(int pair) {
  return 2 * pair + 1 < kBatch ? 2 * kRows : kRows;
}
// QI per request: one QI finisher CTA per request on the CTAs without a PROJ item (CTAs
// kIdxFinishBase + b): each sums the 12 K splits of one request's 8 tokens (half the partial loads
// of a pair task; QI gates SCORE). KI keeps one task per pair (kKiReadyArrivals = kReqPairs): on
// the CTAs without a PROJ item after the QI tasks when they fit (B = 9, 10), else on the CTAs of
// the last kReqPairs QI / KI PROJ items (B = 11, 12: after their own PROJ partials, as the Q / K /
// V finishers do; their SCORE ranges join the delay model below).
constexpr bool kKiOnIdle = kBatch + kReqPairs <= kGrid - kIdxFinishBase;
constexpr int kKiFinishBase = kKiOnIdle ? kIdxFinishBase + kBatch : kIdxItems - kReqPairs;
static_assert(kIdxFinishBase + kBatch <= kGrid && kKvFinishBase + 2 * kReqPairs <= kProjItems,
              "finisher CTAs fit");
static_assert(kKiOnIdle ? kKiFinishBase + kReqPairs <= kGrid
                        : (kKiFinishBase >= 0 && kKiFinishBase + kReqPairs == kQFinishBase),
              "KI finishers: after the QI tasks, or right before the Q finishers (one contiguous "
              "delayed range)");
struct FinishTask {
  int head, nh;   // nh = 0: no task, 1: the task finishes head slot `head`
  int tok0, ntok; // tokens tok0 .. tok0 + ntok - 1 (warp w serves token tok0 + w)
};
__host__ __device__ constexpr FinishTask pair_task(int head, int pair) {
  return FinishTask{head, 1, 2 * kRows * pair, pair_tokens(pair)};
}
__host__ __device__ constexpr FinishTask finish_task(int cta) {
  if (cta >= kIdxFinishBase && cta < kIdxFinishBase + kBatch) {
    const int b = cta - kIdxFinishBase;
    return FinishTask{kHeadQi, 1, kRows * b, kRows};
  }
  if (cta >= kKiFinishBase && cta < kKiFinishBase + kReqPairs)
    return pair_task(kHeadKi, cta - kKiFinishBase);
  if (cta >= kQFinishBase && cta < kQFinishBase + kQFinishers)
    return pair_task((cta - kQFinishBase) % 16, (cta - kQFinishBase) / 16);
  if (cta >= kKvFinishBase && cta < kKvFinishBase + 2 * kReqPairs)
    return pair_task((cta - kKvFinishBase) % 2 ? kHeadV : kHeadK, (cta - kKvFinishBase) / 2);
  return FinishTask{0, 0, 0, 0};
}
// Arrivals per call on the cache-row counters: one per KI finisher, one per K and V finisher.
constexpr int kKiReadyArrivals = kReqPairs;
constexpr int kKvReadyArrivals = 2 * kReqPairs;

// ---- SCORE: history pages 0 .. P_b - 2 of every request with P_b > 16 pages. Every such request
// owns a contiguous block of CTAs (one, plus its share of the others in proportion to its pages)
// and splits its pages evenly over them, so a CTA's range lies inside one request; when every
// scored request holds more than one CTA's share, the ranges are balanced over the concatenated
// pages instead (two segments at most, see score_work). Streamed page by page through the KI
// buffers.
__host__ __device__ inline int history_pages(int kv) {
  const int pages = (kv + kPage - 1) / kPage;
  return pages > kTopK ? pages - 1 : 0;
}
// First page that may hold rows written by this call, and the pages row r of a request can see.
__host__ __device__ inline int new_row_page(int kv) { return (kv - kRows) / kPage; }
__host__ __device__ inline int visible_pages(int kv, int r) { return (kv - kRows + r) / kPage + 1; }
// A request's block has more than (kGrid - kBatch) * pages / total CTAs, so its CTAs hold fewer
// than total / (kGrid - kBatch) pages each.
constexpr int kMaxScorePagesPerCta =
    (kBatch * (kMaxPages - 1) + kGrid - kBatch - 1) / (kGrid - kBatch);
struct ScoreSeg {
  int request, first, count,
      local; // pages first .. first + count - 1 of request; local = offset in the CTA range
};
constexpr int kMaxScoreSegs = 2; // a CTA's SCORE range meets at most two requests (score_work)
struct ScoreWork {
  int segs, pages, items;
  ScoreSeg seg[kBatch];
};
// When every scored request holds more than one CTA's share of the pages (long requests), the
// ranges are balanced over the concatenated history pages instead of per-request CTA blocks (whose
// 12 / 13-CTA split leaves the slowest block about 8 % more pages than the mean): CTA c takes pages
// [c total / kGrid, (c + 1) total / kGrid), so a range meets at most two requests (two segments,
// streamed as one sequence). Delay model: the CTAs with a Q / K / V (B = 11, 12: or KI)
// head-finisher task on a PROJ CTA (kScoreDelayBegin .. kScoreDelayEnd - 1, contiguous) run that
// task after their first SCORE page is decoded and enter the SCORE loop about a microsecond after
// the others (the Q partials of the NORM CTAs' PROJ items come last), so each takes
// kScoreDelayPages pages fewer (bounds P(c) = c (total
// + D n) / kGrid - D q(c), q(c) = delayed CTAs below c, n = all delayed CTAs): only when no range
// turns empty (total >= D kGrid) and every range, at most (total + D n) / kGrid + 1 pages, still
// meets at most two requests (fewest >= that + 1).
constexpr int kScoreDelayBegin =
    kKiOnIdle ? kQFinishBase : kKiFinishBase; // (B = 11, 12: the KI finishers too)
constexpr int kScoreDelayEnd = kKvFinishBase + 2 * kReqPairs;
constexpr int kScoreDelayed = kScoreDelayEnd - kScoreDelayBegin;
constexpr int kScoreDelayPages = kBatch >= 12 ? 4 : 3; // (B = 12: 114 delayed CTAs)
static_assert((kBatch * (kMaxPages - 1) + kScoreDelayPages * kScoreDelayed) / kGrid + 1 <=
                  kMaxScorePagesPerCta,
              "a delayed-model range fits the page list");
// Only ranges past kScoreDelayMinPages pages per CTA: shorter ones (8K) are hinted into L2 at the
// weights' arrival and SCORE starts once the QI tiles are staged, which the Q / K / V finishes do
// not trail (with the delay applied there, their CTAs would end SCORE before the undelayed ones).
constexpr int kScoreDelayMinPages =
    kBatch >= 12 ? 8 : 32; // (B <= 11: 32K-class ranges balanced as well)
// (Computed once per CTA by one lane at the entry, next to NORM and the weight copies: compact
// code, 32-bit arithmetic and loops that are not unrolled. Every product and quotient below is
// exact in 32 bits: history pages <= kMaxPages - 1 per request, so each numerator is at most kGrid
// (kBatch (kMaxPages - 1) + kScoreDelayPages kScoreDelayed) < 2^31.)
static_assert(int64_t(kGrid) * (int64_t(kBatch) * (kMaxPages - 1) +
                                int64_t(kScoreDelayPages) * kScoreDelayed + 2 * kGrid) <
                  (int64_t(1) << 31),
              "score_work's 32-bit products are exact");
// Token-group stagger at long kv (at least kScoreRampMinPages pages per CTA): the balanced bounds
// move down by R c (kGrid - c) / kGrid^2 pages (R = ext kScoreRampPermille / 1000), i.e. CTA c's
// range changes by about R (2 c + 1 - kGrid) / kGrid^2: -r of the mean for the first CTA, +r for
// the last. The requests of the first OPROJ token groups (the first pages of the concatenated
// order) then finish SCORE and TOPK earlier, the last groups' later: past SCORE a long call is
// bound by the first group's mailbox publish plus the NVLink transfer of every group, which the
// later groups' publishes reach with slack. The bounds stay a function of kv only (monotone,
// bound(kGrid) = total); a range, at most ext / kGrid + R / kGrid + 2 pages, still meets at most
// two requests (fewest kGrid >= ext + R + 3 kGrid). (B = 9 maps the first token group's rows onto
// the early cluster pairs, half of them past the CTAs the ramp favours: no ramp there.) R = min(ext
// kScoreRampPermille / 1000, kScoreRampMaxPages): the first / last CTA's SCORE end moves by about R
// / kGrid pages whatever the length: the token groups' publish spacing the NVLink-bound mailbox
// transfer wants does not scale with kv. From kScoreRampMinPages pages per CTA on: B = 9 from the
// 128K class (every row a pair row), B >= 10 from 512K (their last token groups hold solo rows,
// which run all 16 slots on one CTA).
constexpr int kScoreRampPermille = 125;
constexpr int kScoreRampMaxPages = 1184;
constexpr int kScoreRampMinPages = kBatch == 9 ? 48 : 128;
static_assert((int64_t(kBatch) * (kMaxPages - 1) + int64_t(kScoreDelayPages) * kScoreDelayed +
               kScoreRampMaxPages) /
                          kGrid +
                      3 <=
                  kMaxScorePagesPerCta,
              "a ramped range fits the page list");
static_assert(int64_t(kBatch) * (kMaxPages - 1 + kScoreDelayPages) * kScoreRampPermille / 1000 <
                      (int64_t(1) << 32) &&
                  int64_t(kScoreRampMaxPages) * (kGrid / 2) * (kGrid / 2) < (int64_t(1) << 31),
              "the ramp's 32-bit products are exact");
// B = 9, the 32K class (kScoreRampLoMinPages .. kScoreRampMinPages - 1 pages per CTA, no delay
// model there: the ranges in early-CTAs-first order): the same stagger with R = ext
// kScoreRampLoPermille / 1000 (its SCORE streams a quarter of the 128K class's pages, so a larger
// fraction gives a comparable shift of the first token group's SCORE / TOPK end).
constexpr int kScoreRampLoPermille = kBatch == 9 ? 300 : 0;
constexpr int kScoreRampLoMinPages = 12;
static_assert((int64_t(kScoreRampMinPages) * kGrid + int64_t(kScoreDelayPages) * kScoreDelayed) *
                              (1000 + kScoreRampLoPermille) / (int64_t(kGrid) * 1000) +
                          3 <=
                      kMaxScorePagesPerCta &&
                  (int64_t(kScoreRampMinPages) * kGrid +
                   int64_t(kScoreDelayPages) * kScoreDelayed) *
                          kScoreRampLoPermille / 1000 * (kGrid / 2) * (kGrid / 2) <
                      (int64_t(1) << 31),
              "a low-ramped range fits the page list and its 32-bit products are exact");
// B = 9: the balanced ranges without the delay model in the order early CTAs (no Q / K / V head
// task: CTAs below kScoreDelayBegin and from kScoreDelayEnd on) first, then the head-finisher CTAs
// (a bijection on the CTAs).
constexpr bool kScoreEarlyFirst = kBatch == 9;
__host__ __device__ constexpr int score_position(int c) {
  return c < kScoreDelayBegin
             ? c
             : (c >= kScoreDelayEnd ? c - kScoreDelayed : c + (kGrid - kScoreDelayEnd));
}
// B = 9 long ranges: CTAs below kScoreDelayBegin (positions 0 ..), the next kLongGroupCtas CTAs
// from kScoreDelayEnd on (the rest of the first token group's pairs), the head-finisher CTAs
// (kScoreDelayBegin .. kScoreDelayEnd - 1, delayed), then the remaining CTAs. kLongDelayLo = the
// first delayed position.
constexpr int kLongGroupCtas =
    kScoreEarlyFirst ? 2 * 24 - kScoreDelayBegin : 0; // (B = 9: 24; 24 = its token-group rows)
constexpr int kLongDelayLo = kScoreDelayBegin + kLongGroupCtas;
static_assert(kScoreDelayEnd + kLongGroupCtas <= kGrid && kLongGroupCtas >= 0,
              "the long order's group CTAs exist");
__host__ __device__ constexpr int score_position_long(int c) {
  return c < kScoreDelayBegin                  ? c
         : c < kScoreDelayEnd                  ? c + kLongGroupCtas
         : c < kScoreDelayEnd + kLongGroupCtas ? c - kScoreDelayEnd + kScoreDelayBegin
                                               : c;
}
// ---- CP4, the context-parallel indexer mode (cp4.cuh; compiled by the instances with kCp4Enabled)
// ----------------- A request with at least kCp4MinPages history pages is scored CP4 when the
// context has peer mappings (prank = this rank; -1 without them: every request head-sharded): rank
// r scores the request's pages p = r (mod 4) for all four index heads (index head h = rank h's QI,
// all-gathered through the peer-exchange region; one KI decode, MMA N = 32 = 4 heads x 8 rows) and
// forwards every page's exact FP32 score of head h to rank h (LL records into rank h's region, its
// own head's into its own). Rank h's TOPK then ranks all of the row's pages exactly as head-sharded
// (the same scores, the same selection): the TopK, and everything after it, is the head-sharded
// one. The mode of a request is a function of its own length and the context, identical on every
// CTA and rank of the call. A call without a CP4 request runs the head-sharded code (score_work,
// the head-sharded SCORE / TOPK loops). Only the instances with kCp4Enabled compile the mode (the
// instance for 9 requests; every instance of the long variant's build, MEGA_ATTENTION_CP4=1): in
// the others every predicate below is constant-false and the CP4 paths are not emitted. Which
// request counts compile the mode into the default build is a tuning choice for B300: the default
// instances for 10 .. 12 requests carry only the head-sharded code, and a host that scores their
// long requests context-parallel routes them to the long build.
constexpr bool kCp4Enabled = MEGA_ATTENTION_CP4 != 0 || kBatch == 9;
constexpr int kCp4Ranks = kWorld;
constexpr int kCp4MinPages = 2048;
constexpr uint32_t kCp4N =
    kRows * kCp4Ranks; // 32: MMA N of a CP4 page, column 8 h + r = row r of index head h
static_assert(kCp4MinPages - 1 > 2 * kWorkerThreads,
              "a CP4 row ranks more than 1024 pages (the W >= 4 selections of topk::select_ll)");
__host__ __device__ inline bool cp4_request(int kv, int prank) {
  return kCp4Enabled && prank >= 0 && history_pages(kv) >= kCp4MinPages;
}
// Pages of n history pages in rank r's subset (pages r, r + 4, ..).
__host__ __device__ inline int cp4_count(int n, int r) {
  return n > r ? (n - 1 - r) / kCp4Ranks + 1 : 0;
}
// SCORE pages of a request on this rank (its page sequence's length).
__host__ __device__ inline int score_pages(int kv, int prank) {
  const int n = history_pages(kv);
  return cp4_request(kv, prank) ? cp4_count(n, prank) : n;
}
// A segment of a CP4 request carries kSegCp4 in its request field: its page sequence index i is
// this rank's logical page 4 i + rank (first / count / local are sequence indices). Only the CP4
// loops see such segments (score_has_cp4); the head-sharded loops run ranges without them.
constexpr int kSegCp4 = 0x100;
static_assert(kBatch <= kSegCp4, "the request index fits below the CP4 flag");
__host__ __device__ inline ScoreSeg score_seg(const int (&kv)[kBatch], int prank, int b, int first,
                                              int count, int local) {
  return ScoreSeg{cp4_request(kv[b], prank) ? b | kSegCp4 : b, first, count, local};
}
__host__ __device__ inline bool seg_cp4(const ScoreSeg &sg) { return (sg.request & kSegCp4) != 0; }
__host__ __device__ inline int seg_request(const ScoreSeg &sg) {
  return sg.request & (kSegCp4 - 1);
}
// Logical page of sequence index i of a segment (CP4: this rank's page 4 i + rank).
__host__ __device__ inline int seg_logical(const ScoreSeg &sg, int i, int rank) {
  return seg_cp4(sg) ? kCp4Ranks * i + rank : i;
}
// Whether a SCORE range holds a CP4 segment (its loops are the CP4 ones).
__host__ __device__ inline bool score_has_cp4(const ScoreWork &w) {
  return (w.segs > 0 && seg_cp4(w.seg[0])) || (w.segs > 1 && seg_cp4(w.seg[1]));
}
// A range of two segments, a CP4 one before a head-sharded one in the concatenated order (the end
// of a CP4 request's pages and the start of the next request's), streams and scores the
// head-sharded segment first: its pages are then in the producer's first fill and the groups' first
// products, so that request's rows, whose selection waits for every page of the request, do not
// wait for the CTA's CP4 pages. Only the order inside the range changes (its pages, and every
// record, are the same).
__host__ __device__ inline void hs_first(ScoreWork &w) {
  if (w.segs == 2 && seg_cp4(w.seg[0]) && !seg_cp4(w.seg[1])) {
    ScoreSeg hs = w.seg[1], cp = w.seg[0];
    hs.local = 0;
    cp.local = hs.count;
    w.seg[0] = hs;
    w.seg[1] = cp;
  }
}
// Calls holding a CP4 request (score_work_cp4): the delay model from kScoreDelayMinCp4Pages pages
// per CTA (the head-finisher CTAs' Q / K / V tasks end about when the other ranks' QI lands, so
// they enter the CP4 products late at any range length) with kCp4DelayPages pages (they overlap the
// wait for the other ranks' QI, which every CTA's CP4 products share: one delay page fewer at B >=
// 10), B = 12 with the QI finisher CTAs (right after the delay block: their QI task precedes their
// SCORE) in the delayed block, and no ramp (every CTA's CP4 pages wait for the same QI all-gather,
// and each CP4 row's selection waits for the last range of every rank).
constexpr int kScoreDelayMinCp4Pages = 4;
constexpr int kCp4DelayPages = kBatch >= 10 ? kScoreDelayPages - 1 : kScoreDelayPages;
constexpr bool kCp4DelayQi = kBatch >= 12;
constexpr int kCp4DelayEnd = kCp4DelayQi ? kIdxFinishBase + kBatch : kScoreDelayEnd;
// (B = 9, a CP4 call: the model's lighter ranges start at the first CTA, which host the first OPROJ
// token group's rows (the group whose merge starts the call's OPROJ chain): they enter SCORE on
// time but their rows' merges are the earliest the chain can use; the CTAs past the head-finisher
// block take the balance.)
constexpr bool kCp4DelayFromFirst = kBatch == 9;
static_assert(!kCp4DelayFromFirst || kScoreEarlyFirst, "the B = 9 long order");
static_assert((kBatch * (kMaxPages - 1) + kScoreDelayPages * (kLongDelayLo + kScoreDelayed)) /
                          kGrid +
                      3 <=
                  kMaxScorePagesPerCta,
              "a CP4 call's delay-model range from the first CTA fits the page list");
static_assert(
    kCp4DelayEnd <= kGrid && !(kScoreEarlyFirst && kCp4DelayQi) &&
        (kBatch * (kMaxPages - 1) + kScoreDelayPages * (kCp4DelayEnd - kScoreDelayBegin)) / kGrid +
                3 <=
            kMaxScorePagesPerCta,
    "a CP4 call's delay-model range fits the page list (QI finishers delayed)");
__host__ __device__ inline ScoreWork score_work(const int (&kv)[kBatch], int cta) {
  int total = 0, requests = 0, fewest = 0x7fffffff;
#pragma unroll 1
  for (int b = 0; b < kBatch; ++b) {
    const int n = history_pages(kv[b]);
    total += n;
    requests += n > 0 ? 1 : 0;
    if (n > 0 && n < fewest)
      fewest = n;
  }
  ScoreWork w{0, 0, 0, {}};
  if (total > 0 && fewest * kGrid >= total + 2 * kGrid) {
    const int d = total > kScoreDelayMinPages * kGrid &&
                          fewest * kGrid >= total + kScoreDelayPages * kScoreDelayed + 2 * kGrid
                      ? kScoreDelayPages
                      : 0;
    const uint32_t ext = uint32_t(total + d * kScoreDelayed);
    // (see kScoreRampPermille and kScoreRampLoPermille)
    const bool lo_ramp = total < kScoreRampMinPages * kGrid;
    const uint32_t ramp =
        lo_ramp ? ext * uint32_t(kScoreRampLoPermille) / 1000u
                : min(ext * uint32_t(kScoreRampPermille) / 1000u, uint32_t(kScoreRampMaxPages));
    const uint32_t r =
        (!lo_ramp || (kScoreRampLoPermille > 0 && total >= kScoreRampLoMinPages * kGrid)) &&
                fewest * kGrid >= int(ext + ramp) + 3 * kGrid
            ? ramp
            : 0u;
    auto bound = [&](int c) {
      const int q =
          c < kScoreDelayBegin ? 0 : (c < kScoreDelayEnd ? c - kScoreDelayBegin : kScoreDelayed);
      return int(ext * uint32_t(c) / uint32_t(kGrid)) -
             int(r * uint32_t(c * (kGrid - c)) / uint32_t(kGrid * kGrid)) - d * q;
    };
    // Without the delay model (short balanced ranges) the head-finisher CTAs end SCORE last: B = 9
    // orders the ranges early CTAs first (score_position), so the first requests (the first OPROJ
    // token group's rows) are scored by the CTAs that end SCORE first (with the delay model every
    // range ends about together: the CTA order is kept).
    int lo, hi;
    if (kScoreEarlyFirst && d != 0) {
      // B = 9 with the delay model (long ranges, the ramp may apply): the ranges in the order of
      // the CTAs hosting the first token group's rows (CTAs below kScoreDelayBegin, then the
      // head-finisher-free CTAs of the remapped group-0 pairs), then the head-finisher CTAs, then
      // the rest: the ramp favours the first token group's rows and the requests they score, as it
      // favours the first CTAs in the plain order. The delay counts the head-finisher positions
      // below x.
      const int xc = score_position_long(cta);
      auto lbound = [&](int x) {
        const int q = x <= kLongDelayLo
                          ? 0
                          : (x <= kLongDelayLo + kScoreDelayed ? x - kLongDelayLo : kScoreDelayed);
        return int(ext * uint32_t(x) / uint32_t(kGrid)) -
               int(r * uint32_t(x * (kGrid - x)) / uint32_t(kGrid * kGrid)) - d * q;
      };
      lo = lbound(xc);
      hi = lbound(xc + 1);
    } else {
      const int pc = kScoreEarlyFirst && d == 0 ? score_position(cta) : cta;
      lo = bound(pc);
      hi = bound(pc + 1);
    }
#pragma unroll 1
    for (int b = 0, base = 0; b < kBatch; ++b) {
      const int n = history_pages(kv[b]);
      const int s0 = lo > base ? lo : base, s1 = hi < base + n ? hi : base + n;
      if (s0 < s1) { // constant indices: the work stays in registers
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
    return w;
  }
  const uint32_t spare = uint32_t(kGrid - requests);
#pragma unroll 1
  for (int b = 0, base = 0, k = 0; b < kBatch && total > 0; ++b) {
    const int n = history_pages(kv[b]);
    if (n == 0)
      continue;
    const int c0 = k + int(spare * uint32_t(base) / uint32_t(total));
    const int c1 = k + 1 + int(spare * uint32_t(base + n) / uint32_t(total));
    if (cta >= c0 && cta < c1) {
      const int j = cta - c0, m = c1 - c0;
      const int lo = int(uint32_t(n) * uint32_t(j) / uint32_t(m)),
                hi = int(uint32_t(n) * uint32_t(j + 1) / uint32_t(m));
      if (lo < hi) {
        w.seg[0] = ScoreSeg{b, lo, hi - lo, 0};
        w.segs = 1;
        w.pages = hi - lo;
        w.items = hi - lo;
      }
      return w;
    }
    base += n;
    ++k;
  }
  return w;
}

// score_work of a call holding a CP4 request (prank >= 0): this rank's page sequences (score_pages
// / score_seg), the CP4 delay model and no ramp (see kScoreDelayMinCp4Pages), the head-sharded
// segment first (hs_first). Out of line: called by one lane at the entry of a CP4 call only.
__device__ __noinline__ void score_work_cp4(const int (&kv)[kBatch], int cta, int prank,
                                            ScoreWork &out) {
  int total = 0, requests = 0, fewest = 0x7fffffff;
#pragma unroll 1
  for (int b = 0; b < kBatch; ++b) {
    const int n = score_pages(kv[b], prank);
    total += n;
    requests += n > 0 ? 1 : 0;
    if (n > 0 && n < fewest)
      fewest = n;
  }
  ScoreWork w{0, 0, 0, {}};
  if (total > 0 && fewest * kGrid >= total + 2 * kGrid) {
    constexpr int dlo = kCp4DelayFromFirst ? 0 : kScoreDelayBegin,
                  llo = kCp4DelayFromFirst ? 0 : kLongDelayLo;
    constexpr int dhi = kCp4DelayEnd,
                  ndel = kScoreEarlyFirst ? kLongDelayLo + kScoreDelayed - llo : dhi - dlo;
    const int d = total > kScoreDelayMinCp4Pages * kGrid &&
                          fewest * kGrid >= total + kCp4DelayPages * ndel + 2 * kGrid
                      ? kCp4DelayPages
                      : 0;
    const uint32_t ext = uint32_t(total + d * ndel);
    const uint32_t r = 0u; // (no ramp in a CP4 call)
    auto bound = [&](int c) {
      const int q = c < dlo ? 0 : (c < dhi ? c - dlo : dhi - dlo);
      return int(ext * uint32_t(c) / uint32_t(kGrid)) -
             int(r * uint32_t(c * (kGrid - c)) / uint32_t(kGrid * kGrid)) - d * q;
    };
    // Without the delay model (short balanced ranges) the head-finisher CTAs end SCORE last: B = 9
    // orders the ranges early CTAs first (score_position), so the first requests (the first OPROJ
    // token group's rows) are scored by the CTAs that end SCORE first (with the delay model every
    // range ends about together: the CTA order is kept).
    int lo, hi;
    if (kScoreEarlyFirst && d != 0) {
      // B = 9 with the delay model (no ramp in a CP4 call): the ranges in the long order
      // (score_position_long: the CTAs below kScoreDelayBegin, the kLongGroupCtas CTAs from
      // kScoreDelayEnd on, the head-finisher CTAs, then the rest). The delay counts every position
      // below x up to the end of the head-finisher block (the lighter ranges from the first CTA on,
      // see kCp4DelayFromFirst).
      const int xc = score_position_long(cta);
      auto lbound = [&](int x) {
        const int q =
            x <= llo ? 0
                     : (x <= kLongDelayLo + kScoreDelayed ? x - llo
                                                          : kLongDelayLo + kScoreDelayed - llo);
        return int(ext * uint32_t(x) / uint32_t(kGrid)) -
               int(r * uint32_t(x * (kGrid - x)) / uint32_t(kGrid * kGrid)) - d * q;
      };
      lo = lbound(xc);
      hi = lbound(xc + 1);
    } else {
      const int pc = kScoreEarlyFirst && d == 0 ? score_position(cta) : cta;
      lo = bound(pc);
      hi = bound(pc + 1);
    }
#pragma unroll 1
    for (int b = 0, base = 0; b < kBatch; ++b) {
      const int n = score_pages(kv[b], prank);
      const int s0 = lo > base ? lo : base, s1 = hi < base + n ? hi : base + n;
      if (s0 < s1) { // constant indices: the work stays in registers
        if (w.segs == 0)
          w.seg[0] = score_seg(kv, prank, b, s0 - base, s1 - s0, s0 - lo);
        else
          w.seg[1] = score_seg(kv, prank, b, s0 - base, s1 - s0, s0 - lo);
        ++w.segs;
      }
      base += n;
    }
    w.pages = hi - lo;
    w.items = hi - lo;
    hs_first(w);
    out = w;
    return;
  }
  const uint32_t spare = uint32_t(kGrid - requests);
#pragma unroll 1
  for (int b = 0, base = 0, k = 0; b < kBatch && total > 0; ++b) {
    const int n = score_pages(kv[b], prank);
    if (n == 0)
      continue;
    const int c0 = k + int(spare * uint32_t(base) / uint32_t(total));
    const int c1 = k + 1 + int(spare * uint32_t(base + n) / uint32_t(total));
    if (cta >= c0 && cta < c1) {
      const int j = cta - c0, m = c1 - c0;
      const int lo = int(uint32_t(n) * uint32_t(j) / uint32_t(m)),
                hi = int(uint32_t(n) * uint32_t(j + 1) / uint32_t(m));
      if (lo < hi) {
        w.seg[0] = score_seg(kv, prank, b, lo, hi - lo, 0);
        w.segs = 1;
        w.pages = hi - lo;
        w.items = hi - lo;
      }
      out = w;
      return;
    }
    base += n;
    ++k;
  }
  out = w;
}

// ---- TOPK + ATTN, row-centric: row r on CTA r (r < kTokens). The CTA selects the row's pages
// (TOPK, after its SCORE range), streams the 16 selected K / V pages through its ring (one split
// per page, four worker groups) and merges the 16 splits itself (no split records, no cross-CTA
// COMBINE) ---- Pair rows and solo rows: every CTA of the grid serves one row. The first kPairRows
// rows run in pair mode: row r on the cluster pair 2 r (half 0), 2 r + 1 (half 1); both CTAs select
// the row's pages (the same exact TOPK), each runs the split slots kPairSlots half .. + kPairSlots
// - 1 (two rounds of its worker groups), then they exchange the BF16 split partials of the other's
// heads through distributed shared memory and each merges the 16 splits (split order) of heads
// kPairHeads half .. + kPairHeads - 1. The other rows (B = 10..12: kGrid - 2 kPairRows CTAs left)
// run solo: row r on CTA kPairRows + r runs all its 16 slots (four rounds) and merges them from its
// own tensor memory. No row's splits pass through global memory to its merge, and the pair rows
// (the first OPROJ token groups) reach OPROJ and the TP4 mailbox a round earlier than the solo
// rows. OPROJ token groups (see below): 24 rows for B = 9, 11, 12 (B = 9: three equal groups of its
// 72 pair rows, the first one published once 24 rows are merged), 32 rows for B = 10.
constexpr int kOGroupTokens = kBatch >= 11 || kBatch == 9 ? 24 : 32;
// B = 11, 12: the pair rows are whole OPROJ token groups (48 rows: two groups of 24), so no pair
// row's group waits for a solo row's merge: the pair rows' tokens (half of them) reach the TP4
// mailbox about two rounds before the solo rows', and the NVLink-bound transfer of the mailbox
// payload overlaps the solo rows' last rounds (B = 12: 48 tokens wait for the solo merges, where
// 32-row groups would hold 64). The CTAs past the rows (kGrid - 2 kPairRows - kSoloRows) have no
// TOPK / ATTN role.
constexpr int kPairRowsMax =
    kTokens < kGrid - kTokens ? kTokens : kGrid - kTokens; // 72, 68, 60, 52
constexpr int kPairRows =
    kBatch >= 11 ? kPairRowsMax / kOGroupTokens * kOGroupTokens : kPairRowsMax; // 72, 68, 48, 48
constexpr int kSoloRows = kTokens - kPairRows;                                  // 0, 12, 40, 48
static_assert(2 * kPairRows + kSoloRows <= kGrid, "one row per CTA");
constexpr bool kPairAttn = kSoloRows == 0; // every row in pair mode (B = 9)
constexpr int kPairSlots = kTopK / 2;
constexpr int kPairHeads = kHeads / 2;
__host__ __device__ constexpr bool is_pair_cta(int cta) { return cta < 2 * kPairRows; }
__host__ __device__ constexpr bool is_row_cta(int cta) { return cta < 2 * kPairRows + kSoloRows; }
// B = 9 (every row a pair row): the rows in the order of the early cluster pairs first (CTAs
// without a Q / K / V head task, which end SCORE and hence TOPK first when the ranges are not
// delay-balanced: pairs below kScoreDelayBegin / 2 and from kScoreDelayEnd / 2 on), so the first
// OPROJ token group (rows 0 .. 23), whose publish starts the NVLink-bound mailbox transfer, is
// merged first; the head-finisher pairs take the later rows. Other request counts: pair p = row p.
constexpr bool kRowsEarlyFirst = kBatch == 9;
constexpr int kEarlyPairLo = kScoreDelayBegin / 2, kEarlyPairHi = kScoreDelayEnd / 2;
__host__ __device__ constexpr int pair_row(int p) {
  return !kRowsEarlyFirst || p < kEarlyPairLo ? p
         : p >= kEarlyPairHi                  ? p - (kEarlyPairHi - kEarlyPairLo)
                                              : p + (kPairRows - kEarlyPairHi);
}
__host__ __device__ constexpr int cta_row(int cta) {
  return cta < 2 * kPairRows ? pair_row(cta / 2) : cta - kPairRows;
}
__host__ __device__ constexpr bool rows_permute() {
  bool seen[kPairRows] = {};
  for (int p = 0; p < kPairRows; ++p) {
    const int r = pair_row(p);
    if (r < 0 || r >= kPairRows || seen[r])
      return false;
    seen[r] = true;
  }
  bool pos[kGrid] = {}, lpos[kGrid] = {};
  for (int c = 0; c < kGrid; ++c) {
    const int q = score_position(c), l = score_position_long(c);
    if (q < 0 || q >= kGrid || pos[q] || l < 0 || l >= kGrid || lpos[l])
      return false;
    pos[q] = true;
    lpos[l] = true;
    // (the long order's delayed positions are exactly the head-finisher CTAs)
    if ((l >= kLongDelayLo && l < kLongDelayLo + kScoreDelayed) !=
        (c >= kScoreDelayBegin && c < kScoreDelayEnd))
      return false;
  }
  return true;
}
static_assert(rows_permute(), "pair_row permutes the pair rows, score_position the CTAs");
static_assert(
    !kRowsEarlyFirst ||
        (kScoreDelayBegin % 2 == 0 && kScoreDelayEnd % 2 == 0 && kEarlyPairHi <= kPairRows &&
         kEarlyPairLo + (kPairRows - kEarlyPairHi) >= kOGroupTokens),
    "B = 9: whole cluster pairs per class; the first token group's rows all on early pairs");
__host__ __device__ constexpr int pair_half(int cta) { return cta < 2 * kPairRows ? cta % 2 : 0; }
// The CTA's split slots: s0 .. s0 + cta_slots - 1 (pair halves: 8 each; solo rows: all 16).
__host__ __device__ constexpr int cta_slot0(int cta) {
  return is_pair_cta(cta) ? kPairSlots * pair_half(cta) : 0;
}
__host__ __device__ constexpr int cta_slots(int cta) {
  return is_pair_cta(cta) ? kPairSlots : kTopK;
}
__host__ __device__ constexpr bool is_topk_cta(int cta) { return is_row_cta(cta); }
static_assert(kTokens <= kGrid, "one row per CTA");

// Requests of at most this many pages have all their K / V pages prefetched into L2 before TOPK (B
// = 12: 14 MB).
constexpr int kKvPrefetchPages = 64;

// ---- OPROJ: one item (Wo M tile of 128 channels, K half) per CTA 0 .. 2 kWoTiles - 1 (96 items);
// the two K splits of a tile exchange token chunks and each reduces and publishes its chunks. The
// item's 8 K blocks land in the ring and move to tensor memory; its O image then fills the ring's
// region token group by token group ----
constexpr int kOprojSplits = 2;
constexpr int kOprojBlocks = kAttnBlocks / kOprojSplits; // 8
constexpr int kOprojBoxes = kOprojBlocks / kXqBoxBlocks; // 2
// The O image of an OPROJ token group arrives in kOParts boxes of kOBoxBlocks K128 blocks (one box,
// on its own barrier; the group's scale atoms on another): the products of a part start once it
// landed.
constexpr int kOParts = kOprojBlocks / kOBoxBlocks; // 1
// OPROJ CTAs whose SCORE range has at least this many pages (the long requests: B = 12 from ~380K
// tokens, B = 9 from ~500K) hint their Wo item into L2 as their SCORE products end (see the
// kernel's issue warp). Shorter ranges end their SCORE close together, and the 12.6 MB of hints
// would then land in the K / V page burst after TOPK.
constexpr int kWoHintRange = 240;
static_assert(kOprojBlocks == kOprojBoxes * kMaxItemBlocks, "OPROJ operands fit the PROJ ones");
// Tile t on the cluster pair 2 t, 2 t + 1 (the tile's K splits): the pairs of rows
// 0 .. kWoTiles - 1 (pair rows; their merges end first).
static_assert(kWoTiles <= kPairRows, "the OPROJ tiles sit on pair rows");
__host__ __device__ constexpr bool has_oproj_item(int cta) { return cta < 2 * kWoTiles; }
__host__ __device__ constexpr ProjItem oproj_item(int cta) {
  return ProjItem{cta / kOprojSplits, cta % kOprojSplits, (cta % kOprojSplits) * kOprojBlocks,
                  kOprojBlocks};
}

// OPROJ token groups: every OPROJ item consumes the O image in groups of kOGroupTokens rows (group
// j: rows kOGroupTokens j .., see o_group_rows; at most 32 rows: one tensor-memory column of each
// of the group's 128x4 scale atoms), each once the group's rows are merged (one counter per group,
// one release per row CTA of the group and call), so a group's MMAs, split exchange and mailbox
// publish overlap the merges of the later groups and the TP4 transfer starts early.
constexpr int kOGroups = (kTokens + kOGroupTokens - 1) / kOGroupTokens; // 3, 3, 4, 4
static_assert(kBatch < 11 || kPairRows % kOGroupTokens == 0,
              "B = 11, 12: no token group mixes pair and solo rows");
__host__ __device__ constexpr int o_group_rows(int j) {
  return kTokens - kOGroupTokens * j < kOGroupTokens ? kTokens - kOGroupTokens * j : kOGroupTokens;
}
// Arrivals per call on group j's counter: one per row CTA after its merge (a pair row's two CTAs
// each after their heads'). With CP4 two per row (a pair row's two CTAs one each, a solo row's CTA
// two at once), so the count does not depend on which rows run in pair mode, which the per-call row
// placement (call_row_cp4) may change.
__host__ __device__ constexpr int o_group_arrivals(int j) {
  return kCp4Enabled ? 2 * o_group_rows(j)
                     : o_group_rows(j) + (kPairRows - kOGroupTokens * j <= 0 ? 0
                                          : kPairRows - kOGroupTokens * j < o_group_rows(j)
                                              ? kPairRows - kOGroupTokens * j
                                              : o_group_rows(j));
}
static_assert(kOGroupTokens % 8 == 0 &&
                  kOGroups * kOGroupTokens * kOprojBlocks * 128 <= int(4 * 32768),
              "whole 8-token chunks per group; every group's O image fits the ring's region");

// The order in which the OPROJ roles of a call take the token groups, packed 4 bits per position
// (position k: group (order >> 4 k) & 15). Group order (kOGroupOrderIdentity) in every call without
// a CP4 request. A call holding a CP4 request takes the groups holding one last (its long SCORE
// stream on every rank, its owner selection and its K / V pages from HBM make its rows the last
// merged), by the length of their longest CP4 request (ties: group order), the others first in
// group order: in group order a long request's group held every later group's OPROJ, mailbox
// publish and NVLink transfer behind its own merge. A function of kv and the context only,
// evaluated alike by every OPROJ role of both K splits (producer, issue thread, reducing workers):
// a group's operands, accumulator and scale columns, barriers, exchange slots and mailbox rows are
// its own, so only the time at which it is taken moves.
static_assert(kOGroups <= 8, "the packed group order holds every group");
__host__ __device__ constexpr uint32_t o_order_identity() {
  uint32_t o = 0u;
  for (int k = 0; k < kOGroups; ++k)
    o |= uint32_t(k) << (4 * k);
  return o;
}
constexpr uint32_t kOGroupOrderIdentity = o_order_identity();
__host__ __device__ inline int o_order_at(uint32_t order, int k) {
  return int((order >> (4 * k)) & 15u);
}
// (CP4 calls only: one lane at the entry, after score_work_cp4)
__device__ __noinline__ uint32_t o_group_order_cp4(const int (&kv)[kBatch], int prank) {
  int key[kOGroups];
#pragma unroll
  for (int j = 0; j < kOGroups; ++j) {
    int longest = 0;
#pragma unroll
    for (int b = kOGroupTokens * j / kRows;
         b < (kOGroupTokens * (j + 1) + kRows - 1) / kRows && b < kBatch; ++b)
      if (cp4_request(kv[b], prank))
        longest = max(longest, history_pages(kv[b]));
    key[j] = longest;
  }
  uint32_t order = 0u;
#pragma unroll
  for (int j = 0; j < kOGroups; ++j) {
    // (position of group j: the groups with a smaller key, or the same key and a lower index,
    // precede it)
    int pos = 0;
#pragma unroll
    for (int i = 0; i < kOGroups; ++i)
      pos += key[i] < key[j] || (key[i] == key[j] && i < j) ? 1 : 0;
    order |= uint32_t(j) << (4 * pos);
  }
  return order;
}

// ---- Per-call row placement (calls holding a CP4 request) ----
// A request's rows run where its request slot's CTAs are (row = slot request x 8 + r). In a call
// holding a CP4 request the CP4 requests move to the "free" slots (whole requests in pair mode on
// cluster pairs without an OPROJ item), swapping CTAs with the requests there: an OPROJ CTA takes
// its token groups only after its own row's merge, and a CP4 row (its owner selection after every
// rank's SCORE, its K / V pages from HBM) is merged last, so on an OPROJ CTA it held every token
// group of the tile behind it. Whole requests move (a row keeps its position in its request; the
// outputs stay at the request's rows); the OGroup counts are two per row in either mode
// (o_group_arrivals). A function of kv and the context only, evaluated alike by every CTA; every
// other call keeps the static rows (cta_row).
__host__ __device__ constexpr int row_cta0(int r) {
  for (int c = 0; c < kGrid; ++c)
    if (is_row_cta(c) && cta_row(c) == r)
      return c;
  return -1;
}
// Slot kinds: 0 mixed, 1 solo rows off the OPROJ CTAs, 2 pair rows on OPROJ CTAs (held), 3 pair
// rows off them (free).
__host__ __device__ constexpr int slot_kind(int s) {
  int pair = 0, held = 0;
  for (int r = kRows * s; r < kRows * (s + 1); ++r) {
    const int c = row_cta0(r);
    pair += is_pair_cta(c) ? 1 : 0;
    held += has_oproj_item(c) || (is_pair_cta(c) && has_oproj_item(c + 1)) ? 1 : 0;
  }
  return pair == 0       ? (held == 0 ? 1 : 0)
         : pair == kRows ? (held == 0       ? 3
                            : held == kRows ? 2
                                            : 0)
                         : 0;
}
__host__ __device__ constexpr uint32_t slot_mask(int kind) {
  uint32_t m = 0u;
  for (int s = 0; s < kBatch; ++s)
    m |= slot_kind(s) == kind ? 1u << s : 0u;
  return m;
}
constexpr uint32_t kSoloSlotMask = slot_mask(1), kHeldSlotMask = slot_mask(2),
                   kFreeSlotMask = slot_mask(3);
__host__ __device__ constexpr bool rows_served_once() {
  for (int r = 0; r < kTokens; ++r)
    if (row_cta0(r) < 0)
      return false;
  return true;
}
static_assert(rows_served_once(), "every row has its CTA");
// The call's only request of at least kOOneMinPages history pages (a CP4 request) on a held slot
// holds its OPROJ tiles behind its rows' merge: those tiles take every token group in one pass once
// every row is merged (o_one, see oproj::produce_oproj / issue_oproj: N = kTokens products, the
// same single K chain per token as the groups' products).
constexpr int kOOneMinPages = 4095;
// This CTA's row in a call holding a CP4 request (the whole warp, converged; kv in shared memory,
// cp4 = the call's CP4 requests): each free slot, in descending order, takes the longest CP4
// request (ties: the lower slot) on a held or solo slot when it is longer than the free slot's own
// CP4 request (0: a head-sharded request). Then, with solo slots and while no CP4 request sits on a
// held slot, the held slots in descending order take the call's only request of at least
// kOOneMinPages history pages from a solo slot (two ATTN rounds instead of four and the pair
// selection; its tile's OPROJ takes the single pass, see kOOneMinPages).
__device__ __forceinline__ int call_row_cp4(const int (&kv)[kBatch], uint32_t cp4, int cta,
                                            int lane) {
  const int srow = cta_row(cta);
  constexpr uint32_t kHeldTargets = kSoloSlotMask != 0u ? kHeldSlotMask : 0u;
  int req = lane; // (lane = slot: the request placed there, and its CP4 length)
  int len = lane < kBatch && ((cp4 >> lane) & 1u) != 0u ? history_pages(kv[lane]) : 0;
  const bool one = __popc(__ballot_sync(0xffffffffu, len >= kOOneMinPages)) == 1;
  uint32_t todo = kFreeSlotMask | (one ? kHeldTargets : 0u);
#pragma unroll 1
  while (todo != 0u) {
    const uint32_t free_left = todo & kFreeSlotMask;
    const int t = free_left != 0u ? 31 - __clz(free_left) : 31 - __clz(todo);
    todo &= ~(1u << t);
    const bool free_target = free_left != 0u;
    if (!free_target && __any_sync(0xffffffffu, ((kHeldSlotMask >> lane) & 1u) != 0u && len > 0))
      break;
    const uint32_t from = free_target ? (kHeldSlotMask | kSoloSlotMask) : kSoloSlotMask;
    const bool cand = ((from >> lane) & 1u) != 0u && (free_target ? len > 0 : len >= kOOneMinPages);
    const uint32_t best =
        __reduce_max_sync(0xffffffffu, cand ? (uint32_t(len) << 8) | uint32_t(255 - lane) : 0u);
    const int t_len = __shfl_sync(0xffffffffu, len, t);
    if (best != 0u && int(best >> 8) > t_len) {
      const int s = 255 - int(best & 255u);
      const int rs = __shfl_sync(0xffffffffu, req, s), rt = __shfl_sync(0xffffffffu, req, t);
      if (lane == s) {
        req = rt;
        len = t_len;
      }
      if (lane == t) {
        req = rs;
        len = int(best >> 8);
      }
    }
  }
  return __shfl_sync(0xffffffffu, req, (srow / kRows) & 31) * kRows + srow % kRows;
}

// ---- FINAL: one token per CTA on the last kTokens CTAs ----
constexpr int kFinalCtaBase = kGrid - kTokens;
__host__ __device__ constexpr bool is_final_cta(int cta) { return cta >= kFinalCtaBase; }

// ---- shared-memory page ring and scratch ---------------------------------------------------
constexpr int kRingSlots = 4;
constexpr uint32_t kRingBytes = kRingSlots * kSlotBytes; // 128 KB
static_assert(kMaxItemTiles * kMaxItemBlocks <= kRingSlots * kBlocksPerSlot,
              "a PROJ item's weights fit the ring");
static_assert(kOprojBlocks <= kRingSlots * kBlocksPerSlot, "an OPROJ item's weights fit the ring");
// Scratch: the PROJ activation image (K-major SW128, [block][token][128 B]) and its scale atoms.
constexpr uint32_t kActImage = 0;
constexpr uint32_t kActImageBytes = kMaxItemBlocks * kTokens * 128;
constexpr uint32_t kActScale = kActImageBytes;                               // [block][512 B]
constexpr uint32_t kWeightScale = kActScale + kMaxItemBlocks * kSfAtomBytes; // [tile][block][512 B]
constexpr uint32_t kProjScratchBytes = kWeightScale + kMaxItemTiles * kMaxItemBlocks * kSfAtomBytes;
// OPROJ's 8 O scale atoms start at kActScale (over PROJ's weight scale atoms, free by then).
static_assert(kActScale + kOprojBlocks * kSfAtomBytes <= kProjScratchBytes,
              "the O scale atoms fit");
// SCORE streams its KI pages through kKiBufs single-page buffers, kKiBufsPerGroup per worker group
// (page k of the CTA's range -> group k % kGroups, buffer k % kKiBufs, refilled by its own group):
// kKiRingBufs in the ring's region (free once PROJ released the slots), kKiSideBufs in the PROJ
// region of the scratch (free once the workers staged the QI tiles). Four buffers per group: the KI
// stream is HBM-bound on random pages, and fewer copies in flight (16 x 148 pages) queue less at
// the memory controllers than five.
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
constexpr uint32_t kQiTile = kProjScratchBytes;
constexpr uint32_t kQiTileBytes = kScoreN * 128;
constexpr uint32_t kScorePages =
    kQiTile + kMaxScoreSegs * kQiTileBytes; // int [kMaxScorePagesPerCta]
constexpr uint32_t kScoreMaxima =
    (kScorePages + kMaxScorePagesPerCta * 4 + 15) / 16 * 16; // f32 [2][4][4][8]
constexpr uint32_t kScoreScratchEnd = kScoreMaxima + 2 * kGroups * kGroupWarps * kRows * 4;
// CP4 segments: their QI tiles ([32 rows = 8 h + row][128 B] K-major SW128, all four index heads)
// and the per-warp maxima of their pages (f32 [2][group][warp][32]) in PROJ's region past the side
// KI buffers: the workers stage a CP4 tile once their PROJ item is over (the MMAs have read its
// operands: side_free), and reduce only after it.
constexpr uint32_t kCp4QiTileBytes = kCp4N * 128;
constexpr uint32_t kCp4QiTile = (kKiSideEnd + 1023) / 1024 * 1024;
constexpr uint32_t kCp4Maxima = kCp4QiTile + kMaxScoreSegs * kCp4QiTileBytes;
constexpr uint32_t kCp4MaximaEnd = kCp4Maxima + 2 * kGroups * kGroupWarps * kCp4N * 4;
static_assert(kCp4MaximaEnd <= kProjScratchBytes, "the CP4 SCORE scratch fits PROJ's region");
// ATTN (after SCORE, from offset 0): the merge state and the row's Q tile (16 KB), then the four
// worker groups' V images (16 KB each), P images (2 KB each) and partials (512 B each); then
// OPROJ's Wo scale atoms (loaded while ATTN runs, after its region).
constexpr uint32_t kAttnScratchBytes =
    16384 + 4 * (16384 + 2048 + 512) + kMaxItemTiles * kMaxItemBlocks * kSfAtomBytes;
constexpr uint32_t kScratchBytes = kAttnScratchBytes;
// An 8-block PROJ item's activation box 1 in its own image (and scale atoms) past SCORE's scratch
// when it fits (B = 9): loaded with box 0 at XqReady instead of over box 0's image once its MMAs
// read it (one TMA round trip less before the item's last products). The region is free during
// PROJ: SCORE's scratch ends before it, ATTN / OPROJ / FINAL follow PROJ, and the long TopK table
// copy into the scratch's tail (score::kTopkTableBig) waits for side_free.
constexpr uint32_t kActImage2 = (kScoreScratchEnd + 1023) / 1024 * 1024;
constexpr uint32_t kActScale2 = kActImage2 + kActImageBytes;
constexpr bool kBox1Early = kActScale2 + kXqBoxBlocks * kSfAtomBytes <= kScratchBytes;
constexpr uint32_t kDynamicSmem = kRingBytes + kScratchBytes;
constexpr uint32_t kDynamicSmemAlloc = kDynamicSmem + 1024; // slack to 1024-align the ring
static_assert(kDynamicSmemAlloc + 4096 <= 232448, "dynamic plus static shared memory fits");
static_assert(kActImageBytes % 1024 == 0, "every operand image keeps 1024-byte alignment");

// ---- tensor memory (one allocation of 512 columns per CTA) -------------------------------------
constexpr uint32_t kTmemCols = 512;
// PROJ / OPROJ: scale columns, then one accumulator (kTokens columns), issued by one thread over
// the item's K blocks in order (one FP32 accumulation chain).
// Scale columns: block b at 4 b (an 8-block item or the OPROJ item: 32 columns).
constexpr uint32_t kTmemProjSfa = 0; // weight scales, 4 columns per K128 block
constexpr uint32_t kTmemProjSfb =
    kTmemProjSfa + 4 * kMaxItemTiles * kMaxItemBlocks; // activation scales, the same
constexpr uint32_t kTmemProjAcc = kTmemProjSfb + 4 * kMaxItemTiles * kMaxItemBlocks;
constexpr uint32_t kTmemProjTile = 128;
static_assert(kTokens <= int(kTmemProjTile), "the PROJ accumulator holds every token");
// The PROJ item's weight blocks as tensor-memory A operands (block b at kTmemProjA + 32 b, 32
// columns per K128 block), written by the worker warps as the ring slots land
// (proj::weights_to_tmem).
constexpr uint32_t kTmemProjA = 256;
static_assert(kTmemProjAcc + kTmemProjTile <= kTmemProjA &&
                  kTmemProjA + kMaxItemTiles * kMaxItemBlocks * 32 <= kTmemCols,
              "the PROJ weight operands fit tensor memory after the accumulator");
static_assert(kMaxItemTiles * kMaxItemBlocks / kBlocksPerSlot * kGroupWarps <= kWorkerWarps,
              "one quad of worker warps per weight slot");
static_assert(kOprojBlocks <= kMaxItemTiles * kMaxItemBlocks, "OPROJ scale columns fit PROJ's");
// SCORE: per worker group two operand slots (128 keys x 128 E4M3 dims = 32 columns each: page n + 1
// is decoded during page n's product) and two accumulators (kScoreN columns), after PROJ's columns.
constexpr int kScoreStages = 2; // TMEM operand / accumulator stages per worker group
constexpr uint32_t kTmemScoreA = 128;
constexpr uint32_t kTmemScoreAcc =
    kTmemScoreA + kGroups * kScoreStages * 32; // [group][stage] accumulators
// (SCORE's columns overlap PROJ's accumulators: SCORE starts after the CTA's PROJ partials were
// read.)
static_assert(kTmemScoreAcc + kGroups * kScoreStages * kScoreN <= kTmemCols,
              "SCORE tensor memory fits");

// The accumulator of (group, stage) in a range with a CP4 segment: 32 columns (a CP4 page's N = 32;
// a head-sharded page of such a range uses the first 16), groups 0 / 1 in columns 0 .. 127 (PROJ's,
// free once the CTA's PROJ partials were read; ATTN's only after SCORE), groups 2 / 3 at
// kTmemScoreAcc.
__host__ __device__ constexpr uint32_t score_acc_col(int g, uint32_t s) {
  return g < 2 ? 32u * (2u * uint32_t(g) + s) : kTmemScoreAcc + 32u * (2u * uint32_t(g - 2) + s);
}
static_assert(score_acc_col(1, 1) + kCp4N <= kTmemScoreA &&
                  score_acc_col(3, 1) + kCp4N <= kTmemCols &&
                  score_acc_col(2, 0) >= kTmemScoreA + kGroups * kScoreStages * 32,
              "the CP4 SCORE accumulators fit beside the operands");

// ---- arena (rank-private, zero-initialized once) ------------------------------
namespace arena {
constexpr size_t kLine = 128;
constexpr size_t kCounters = 0; // u64 counters, one per 128-byte line
constexpr int kCntKiReady = 1;
constexpr int kCntKvReady = 2;
constexpr int kCntXqReady = 7;
// PROJ partials of head slot h complete: one release arrival per K split of the head (6 or 12 per
// call).
constexpr int kCntPartReady0 = 8;
constexpr int kCounterLines = 64;
static_assert(kCntPartReady0 + kHeadSlots <= kCounterLines, "one counter line per head slot");
// OPROJ token group j's rows are merged (o_out, o_sf_out and the group's scale atoms): one release
// per row CTA.
constexpr int kCntOGroup0 = 32;
static_assert(kCntOGroup0 >= kCntPartReady0 + kHeadSlots && kCntOGroup0 + kOGroups <= kCounterLines,
              "one counter line per OPROJ token group");
constexpr size_t kEpochs = kCounters + kCounterLines * kLine; // u64 per CTA
constexpr size_t kEpochsBytes = size_t(kGrid) * 8;
// The NORM CTAs' MXFP8 activation [kTokens][6144] (read by PROJ's TMA).
constexpr size_t kXq = (kEpochs + kEpochsBytes + 127) / 128 * 128;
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
// The O scale atoms per OPROJ token group: UE8M0 [group][head][32 rows x 16 B] (group row r' at r'
// 16 + k, the other bytes unused), written by the row merges next to o_sf_out and bulk-copied by
// OPROJ after the group's counter.
constexpr size_t kOGroupSf = (kXqAtoms + kXqAtomsBytes + 127) / 128 * 128;
constexpr size_t kOGroupSfBytes = size_t(kOGroups) * kHeads * kSfAtomBytes;
constexpr size_t kBytes = (kOGroupSf + kOGroupSfBytes + 4095) / 4096 * 4096;
} // namespace arena

} // namespace mega_attention_b9_12::MEGA_ATTENTION_NS
