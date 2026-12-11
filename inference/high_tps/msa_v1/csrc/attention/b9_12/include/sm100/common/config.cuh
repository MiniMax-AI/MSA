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
// the role table and the arena layout; the code lives in namespace attention_b9_12::batch<N>.
#ifndef ATTENTION_BATCH
#error "define ATTENTION_BATCH (requests per call) before including the Attention instance"
#endif
#define ATTENTION_NS_CAT2(a, b) a##b
#define ATTENTION_NS_CAT(a, b) ATTENTION_NS_CAT2(a, b)
#define ATTENTION_NS ATTENTION_NS_CAT(batch, ATTENTION_BATCH)

namespace attention_b9_12::ATTENTION_NS {

// ---- requests and tokens ---------------------------------------------------------
// One request has 8 physical rows (Q <= 8 valid tokens at the tail); request b owns rows 8 b .. 8 b + 7.
constexpr int kBatch = ATTENTION_BATCH;
static_assert(kBatch >= 9 && kBatch <= 16, "this tree serves nine to sixteen requests per call");
constexpr int kRows = 8;
constexpr int kTokens = kRows * kBatch;  // 72 .. 128: the N of every projection MMA
static_assert(kTokens <= mailbox::kMtTokens, "the multi-token mailbox holds every token");

// ---- NORM: (token, slice) tasks on the last kNormCtas CTAs ---------------------------
// The largest slice count with kTokens x slices <= kGrid and 128-aligned slices (B = 9: 2, else 1). The slice's
// K32 groups are quantized by four worker threads each, in kNormPasses passes over the 512 workers.
constexpr int kNormSlices = 1;  // one token per NORM CTA (B = 9: CTAs 0 .. 75 stream their PROJ weights from the entry)
constexpr int kNormSliceK = kHidden / kNormSlices;  // 3072 or 6144
constexpr int kNormSliceBlocks = kNormSliceK / kBlockK;
constexpr int kNormCtas = kTokens * kNormSlices;  // token = c % kTokens, slice = c / kTokens
constexpr int kNormCtaBase = kGrid - kNormCtas;
constexpr int kNormGroupsPerPass = kWorkerThreads / 4;  // 128 K32 groups (4 threads x 8 values each)
constexpr int kNormPasses = (kNormSliceK / 32 + kNormGroupsPerPass - 1) / kNormGroupsPerPass;  // 1 or 2
static_assert(kNormCtas <= kGrid && kNormSliceK % kBlockK == 0, "NORM tasks fit the grid");

// ---- PROJ: one item (head tile, K split) per CTA 0 .. kProjItems - 1 ---------------------------
// The QI / KI tiles of the indexer critical path come first: 12 K splits of 4 K128 blocks (one activation box of
// 4 blocks x kTokens rows). Q (heads 0..15), K, V follow with one tile per item in 6 K splits of 8 K128 blocks: the
// item's 8 weight blocks fill the ring and its activation streams as two boxes through the one image (box 1 once
// the MMAs of box 0 have read it). A CTA's FP32 partials are then one tile (the head finishers sum 6 splits of it),
// the bytes each CTA stores and each finisher loads per head half of a 12-split tile pair's. Tile = head slot.
// Non-mega: the QI / KI tiles take the Q / K / V items' shape (6 K splits of 8 K128 blocks): the PROJ stage completes as a
// whole (no indexer-first path to favour), its grid shrinks to 120 CTAs (more SMs free for the FIN and SCORE CTAs from
// PROJ's trigger on) and the indexer finishers load half the partials.
constexpr int kIdxSplits = 6, kIdxBlocks = kHiddenBlocks / kIdxSplits;  // 8
constexpr int kQkvSplits = 6, kQkvBlocks = kHiddenBlocks / kQkvSplits;   // 8
constexpr int kQkvHeads = kHeadSlots - 2;                                // 18
constexpr int kIdxItems = 2 * kIdxSplits;                                // 12
constexpr int kProjItems = kIdxItems + kQkvHeads * kQkvSplits;           // 120
constexpr int kMaxSplits = kIdxSplits;
constexpr int kMaxItemBlocks = kXqBoxBlocks;  // K blocks of one activation box (= of the activation image)
constexpr int kMaxItemTiles = 2;  // scale-atom / tensor-memory layout: 2 x 4 blocks (one tile of 8 blocks: t = 0)
static_assert((kIdxBlocks == kXqBoxBlocks || kIdxBlocks == 2 * kXqBoxBlocks) && kQkvBlocks == 2 * kXqBoxBlocks,
              "one or two activation boxes per item");
static_assert(kQkvBlocks <= kMaxItemTiles * kMaxItemBlocks, "an 8-block tile fits the scale layout of two 4-block tiles");
static_assert(kProjItems <= kGrid, "one PROJ item per CTA");
struct ProjItem {
  // weight rows 128 head .. (tiles = 2: also 128 (head + 1) ..), K blocks block0 .. block0 + blocks - 1
  int head, split, block0, blocks, tiles;
};
__host__ __device__ constexpr bool has_proj_item(int cta) { return cta < kProjItems; }
__host__ __device__ constexpr ProjItem proj_item(int cta) {
  return cta < kIdxItems
             ? ProjItem{kHeadQi + cta / kIdxSplits, cta % kIdxSplits, (cta % kIdxSplits) * kIdxBlocks, kIdxBlocks, 1}
             : ProjItem{(cta - kIdxItems) / kQkvSplits, (cta - kIdxItems) % kQkvSplits,
                        ((cta - kIdxItems) % kQkvSplits) * kQkvBlocks, kQkvBlocks, 1};
}
// K splits (= partial releases per call) of head slot `head`.
__host__ __device__ constexpr int head_splits(int head) { return head >= kHeadQi ? kIdxSplits : kQkvSplits; }
// Ring items (2-block slots) of a PROJ item: its weights fill items 0 .. proj_ring_items - 1.
__host__ __device__ constexpr int proj_ring_items(const ProjItem &it) { return it.tiles * (it.blocks / kBlocksPerSlot); }

// ---- head finishers: one (head or Q head pair, request pair) task per CTA ------------------------
// A task serves the 16 tokens of requests 2 j, 2 j + 1 (j = the task's pair; an odd B leaves the last pair one
// request). QI per request and KI per pair: see kKiOnIdle below (the QI finishers have no PROJ item, so they wait from the entry);
// Q heads of pair j on CTAs kQFinishBase + kQTasksPerPair j + .., K / V of pair j on CTAs kKvFinishBase + 2 j (+ 1),
// each after that CTA's own PROJ item. With at most 6 request pairs every Q head has its own task (one head's
// partial loads and finish on the Q path); with more, a task finishes the head pair (h, h + 8).
constexpr int kReqPairs = (kBatch + 1) / 2;  // 5 .. 8
constexpr bool kQSingleHead = 16 * kReqPairs + 2 * kReqPairs + kIdxItems <= kProjItems;  // B <= 12
constexpr int kQTasksPerPair = kQSingleHead ? 16 : 8;
constexpr int kIdxFinishBase = kProjItems;
constexpr int kQFinishBase = kIdxItems;
constexpr int kQFinishers = kQTasksPerPair * kReqPairs;
constexpr int kKvFinishBase = kQFinishBase + kQFinishers;
// Tokens of a task's pair: 2 x 8, or 8 for the last pair of an odd B.
__host__ __device__ constexpr int pair_tokens(int pair) { return 2 * pair + 1 < kBatch ? 2 * kRows : kRows; }
// QI per request: one QI finisher CTA per request on the CTAs without a PROJ item (CTAs kIdxFinishBase + b): each sums
// the 12 K splits of one request's 8 tokens (half the partial loads of a pair task; QI gates SCORE). KI keeps one task
// per pair (kKiReadyArrivals = kReqPairs): on the CTAs without a PROJ item after the QI tasks when they fit (B = 9, 10),
// else on the CTAs of the last kReqPairs QI / KI PROJ items (B = 11, 12: after their own PROJ partials, as the Q / K / V
// finishers do; their SCORE ranges join the delay model below).
constexpr bool kKiOnIdle = kBatch + kReqPairs <= kGrid - kIdxFinishBase;
constexpr int kKiFinishBase = kKiOnIdle ? kIdxFinishBase + kBatch : kIdxItems - kReqPairs;
static_assert(kIdxFinishBase + kBatch <= kGrid && kKvFinishBase + 2 * kReqPairs <= kProjItems, "finisher CTAs fit");
static_assert(kKiOnIdle ? kKiFinishBase + kReqPairs <= kGrid : (kKiFinishBase >= 0 && kKiFinishBase + kReqPairs == kQFinishBase),
              "KI finishers: after the QI tasks, or right before the Q finishers (one contiguous delayed range)");
struct FinishTask {
  int heads[2], nh, pair;  // nh = 0: no task
  int tok0, ntok;          // tokens tok0 .. tok0 + ntok - 1 (warp w serves token tok0 + w)
};
__host__ __device__ constexpr FinishTask pair_task(int h0, int h1, int nh, int pair) {
  return FinishTask{{h0, h1}, nh, pair, 2 * kRows * pair, pair_tokens(pair)};
}
__host__ __device__ constexpr FinishTask finish_task(int cta) {
  if (cta >= kIdxFinishBase && cta < kIdxFinishBase + kBatch) {
    const int b = cta - kIdxFinishBase;
    return FinishTask{{kHeadQi, 0}, 1, b / 2, kRows * b, kRows};
  }
  if (cta >= kKiFinishBase && cta < kKiFinishBase + kReqPairs) return pair_task(kHeadKi, 0, 1, cta - kKiFinishBase);
  if (cta >= kQFinishBase && cta < kQFinishBase + kQFinishers)
    return kQSingleHead ? pair_task((cta - kQFinishBase) % 16, 0, 1, (cta - kQFinishBase) / 16)
                        : pair_task((cta - kQFinishBase) % 8, (cta - kQFinishBase) % 8 + 8, 2, (cta - kQFinishBase) / 8);
  if (cta >= kKvFinishBase && cta < kKvFinishBase + 2 * kReqPairs)
    return pair_task((cta - kKvFinishBase) % 2 ? kHeadV : kHeadK, 0, 1, (cta - kKvFinishBase) / 2);
  return FinishTask{{0, 0}, 0, 0, 0, 0};
}
// Non-mega FIN split along the mega's role table (every cross-CTA dependency stays a kernel boundary): the indexer
// finishers (QI, KI: SCORE reads their records and cache rows) are the FIN stage kernel, one request per CTA each (8
// worker warps, one token each: 2 B CTAs on the SMs PROJ leaves free); the Q / K / V finishers (read only by ATTN) run on their
// mega CTAs kQFinishBase .. kKvFinishBase + 2 kReqPairs - 1, which are SCORE CTAs in the mega as well: inside the SCORE
// stage kernel (no dependency between them and SCORE), after that kernel's wait (PROJ completed before the FIN stage).
constexpr int kFinIdxCtas = 2 * kBatch;  // QI per request, then KI per request (8 tokens: 8 worker warps each)
__host__ __device__ constexpr FinishTask fin_idx_task(int i) {
  return i < kBatch ? FinishTask{{kHeadQi, 0}, 1, i / 2, kRows * i, kRows}
                    : FinishTask{{kHeadKi, 0}, 1, (i - kBatch) / 2, kRows * (i - kBatch), kRows};
}
__host__ __device__ constexpr bool has_fin_qkv(int cta) { return cta >= kQFinishBase && cta < kKvFinishBase + 2 * kReqPairs; }
__host__ __device__ constexpr FinishTask fin_qkv_task(int cta) {
  return has_fin_qkv(cta) ? finish_task(cta) : FinishTask{{0, 0}, 0, 0, 0, 0};
}
__host__ __device__ constexpr bool fin_split_exact() {
  // Every head-finisher task runs exactly once: the QI / KI pair tasks in the FIN kernel (the per-request QI tasks,
  // merged per pair), every Q / K / V task in the SCORE kernel.
  int qkv = 0;
  for (int c = 0; c < kGrid; ++c) {
    const FinishTask t = finish_task(c);
    if (t.nh == 0) continue;
    const bool idx = t.heads[0] == kHeadQi || t.heads[0] == kHeadKi;
    if (idx == has_fin_qkv(c)) return false;
    if (!idx) ++qkv;
  }
  return qkv == kKvFinishBase + 2 * kReqPairs - kQFinishBase && kKvFinishBase + 2 * kReqPairs <= kGrid;
}
static_assert(fin_split_exact(), "the FIN kernel holds the indexer finishers, the SCORE kernel every Q / K / V finisher");
// No FIN stage: the indexer finishers' output tasks (fin_idx_task: QI per request -> q records, kQi8, qi_out; KI per request
// -> its NVFP4 cache rows, unless the CTA scoring the request's straddled page writes them, see ki_owned) run in the SCORE
// kernel on its last kFinIdxCtas CTAs (after its griddepcontrol.wait on the PROJ stage; no Q / K / V finisher there), and
// every SCORE CTA finishes the QI tiles of its own range's requests itself from the same partials (no cross-CTA hand-off).
constexpr int kIdxTaskBase = kGrid - kFinIdxCtas;
static_assert(kKvFinishBase + 2 * kReqPairs <= kIdxTaskBase, "the indexer tasks follow the Q / K / V finisher CTAs");
__host__ __device__ constexpr FinishTask fin_idx_score_task(int cta) {
  return cta >= kIdxTaskBase ? fin_idx_task(cta - kIdxTaskBase) : FinishTask{{0, 0}, 0, 0, 0, 0};
}
// The SCORE grid's order (blockIdx -> mega CTA id): the indexer-task CTAs first (the block scheduler places the first
// blocks on the SMs the PROJ stage leaves free, so their task inputs and first KI fills land during PROJ), then CTAs 0 ..
// in order (resident as the PROJ CTAs leave their SMs).
__host__ __device__ constexpr int score_stage_cta(int i) { return i < kFinIdxCtas ? kIdxTaskBase + i : i - kFinIdxCtas; }
static_assert(kFinIdxCtas + kProjItems <= kGrid, "the FIN CTAs fit the SMs the PROJ stage leaves free");

// Arrivals per call on the cache-row counters: one per KI finisher, one per K and V finisher.
constexpr int kKiReadyArrivals = kReqPairs;
constexpr int kKvReadyArrivals = 2 * kReqPairs;
// Non-mega FIN stage: its grid is the CTAs with a head-finisher task, in CTA order: range A (the Q, then K / V tasks;
// B = 11, 12: preceded by the KI tasks on CTAs 18..23) and range B (the QI tasks; B = 9, 10: followed by the KI tasks).
constexpr int kFinLoA = kKiOnIdle ? kQFinishBase : kKiFinishBase;
constexpr int kFinHiA = kKvFinishBase + 2 * kReqPairs;
constexpr int kFinLoB = kIdxFinishBase;
constexpr int kFinHiB = kIdxFinishBase + kBatch + (kKiOnIdle ? kReqPairs : 0);
constexpr int kFinCtas = (kFinHiA - kFinLoA) + (kFinHiB - kFinLoB);
__host__ __device__ constexpr int fin_cta(int i) { return i < kFinHiA - kFinLoA ? kFinLoA + i : kFinLoB + (i - (kFinHiA - kFinLoA)); }
__host__ __device__ constexpr bool fin_ctas_exact() {
  int i = 0;
  for (int c = 0; c < kGrid; ++c) {
    if (finish_task(c).nh == 0) continue;
    if (i >= kFinCtas || fin_cta(i) != c) return false;
    ++i;
  }
  return i == kFinCtas;
}
static_assert(kFinHiA <= kFinLoB && fin_ctas_exact(), "the FIN stage grid is exactly the head-finisher CTAs, in order");

// ---- SCORE: history pages 0 .. P_b - 2 of every request with P_b > 16 pages. Every such request owns a
// contiguous block of CTAs (one, plus its share of the others in proportion to its pages) and splits its
// pages evenly over them, so a CTA's range lies inside one request; when every scored request holds more
// than one CTA's share, the ranges are balanced over the concatenated pages instead (two segments at most,
// see score_work). Streamed page by page through the KI buffers.
__host__ __device__ inline int history_pages(int kv) {
  const int pages = (kv + kPage - 1) / kPage;
  return pages > kTopK ? pages - 1 : 0;
}
// First page that may hold rows written by this call, and the pages row r of a request can see.
__host__ __device__ inline int new_row_page(int kv) { return (kv - kRows) / kPage; }
__host__ __device__ inline int visible_pages(int kv, int r) { return (kv - kRows + r) / kPage + 1; }
// A request whose new rows start inside its last history page (kv % kPage in 1 .. kRows - 1): SCORE scores that page
// (history page history_pages(kv) - 1 = new_row_page(kv)) and it holds rows of this call, so the CTA whose range ends the
// request there finishes and writes the request's KI cache rows itself (its own copies of the page follow those stores);
// the request's KI output task then writes nothing.
__host__ __device__ inline bool ki_owned(int kv) {
  const int h = history_pages(kv);
  return h > 0 && new_row_page(kv) < h;
}
// A request's block has more than (kGrid - kBatch) * pages / total CTAs, so its CTAs hold fewer than
// total / (kGrid - kBatch) pages each.
constexpr int kMaxScorePagesPerCta = (kBatch * (kMaxPages - 1) + kGrid - kBatch - 1) / (kGrid - kBatch);
struct ScoreSeg {
  int request, first, count, local;  // pages first .. first + count - 1 of request; local = offset in the CTA range
};
constexpr int kMaxScoreSegs = 2;  // a CTA's SCORE range meets at most two requests (score_work)
struct ScoreWork {
  int segs, pages, items;
  ScoreSeg seg[kBatch];
};
// When every scored request holds more than one CTA's share of the pages (long requests), the ranges are balanced
// over the concatenated history pages instead of per-request CTA blocks (whose 12 / 13-CTA split leaves the slowest
// block about 8 % more pages than the mean): CTA c takes pages [c total / kGrid, (c + 1) total / kGrid), so a range
// meets at most two requests (two segments, streamed as one sequence).
// Delay model: the CTAs with a Q / K / V (B = 11, 12: or KI) head-finisher task on a PROJ CTA (kScoreDelayBegin ..
// kScoreDelayEnd - 1, contiguous) run that
// task after their first SCORE page is decoded and enter the SCORE loop about a microsecond after the others (the Q
// partials of the NORM CTAs' PROJ items come last), so each takes kScoreDelayPages pages fewer (bounds P(c) = c (total
// + D n) / kGrid - D q(c), q(c) = delayed CTAs below c, n = all delayed CTAs): only when no range turns empty (total >=
// D kGrid) and every range, at most (total + D n) / kGrid + 1 pages, still meets at most two requests (fewest >= that +
// 1).
constexpr int kScoreDelayBegin = kKiOnIdle ? kQFinishBase : kKiFinishBase;  // (B = 11, 12: the KI finishers too)
constexpr int kScoreDelayEnd = kKvFinishBase + 2 * kReqPairs;
constexpr int kScoreDelayed = kScoreDelayEnd - kScoreDelayBegin;
constexpr int kScoreDelayPages = kBatch >= 12 ? 4 : 3;  // (B = 12: 108 delayed CTAs start ~1.2 us late)
static_assert((kBatch * (kMaxPages - 1) + kScoreDelayPages * kScoreDelayed) / kGrid + 1 <= kMaxScorePagesPerCta,
              "a delayed-model range fits the page list");
// Only ranges past kScoreDelayMinPages pages per CTA: shorter ones (8K) were hinted into L2 at the weights' arrival and
// SCORE starts once the QI tiles are staged, which the Q / K / V finishes do not trail (their CTAs ended SCORE ~0.7 us
// before the undelayed ones with the delay applied there).
constexpr int kScoreDelayMinPages = kBatch >= 12 ? 8 : 32;  // (B <= 11: 32K-class ranges balanced as well)
// (Computed once per CTA by one lane at the entry, next to NORM and the weight copies: compact code, 32-bit arithmetic
// and loops that are not unrolled. Every product and quotient below is exact in 32 bits: history pages <= kMaxPages - 1
// per request, so each numerator is at most kGrid (kBatch (kMaxPages - 1) + kScoreDelayPages kScoreDelayed) < 2^31.)
static_assert(int64_t(kGrid) * (int64_t(kBatch) * (kMaxPages - 1) + int64_t(kScoreDelayPages) * kScoreDelayed + 2 * kGrid) <
                  (int64_t(1) << 31),
              "score_work's 32-bit products are exact");
// Token-group stagger at long kv (at least kScoreRampMinPages pages per CTA): the balanced bounds move down by
// R c (kGrid - c) / kGrid^2 pages (R = ext kScoreRampPermille / 1000), i.e. CTA c's range changes by about
// R (2 c + 1 - kGrid) / kGrid^2: -r of the mean for the first CTA, +r for the last. The requests of the first OPROJ token
// groups (the first pages of the concatenated order) then finish SCORE and TOPK earlier, the last groups' later: past
// SCORE a long call is bound by the first group's mailbox publish plus the NVLink transfer of every group, which the
// later groups' publishes reach with slack. The bounds stay a function of kv only (monotone, bound(kGrid) = total); a
// range, at most ext / kGrid + R / kGrid + 2 pages, still meets at most two requests (fewest kGrid >= ext + R + 3 kGrid).
// (B = 9 maps the first token group's rows onto the early cluster pairs, half of them past the CTAs the ramp favours:
// no ramp there.)
// R = min(ext kScoreRampPermille / 1000, kScoreRampMaxPages): the first / last CTA's SCORE end moves by about R / kGrid
// pages (~1.7 us of the HBM-bound stream) whatever the length: the token groups' publish spacing the NVLink-bound mailbox
// transfer wants does not scale with kv (a larger R measured slower at B = 12 1M, a smaller one slower at 512K). From
// kScoreRampMinPages pages per CTA on: B = 9 from the 128K class (every row a pair row), B >= 10 from 512K (their last
// token groups' solo rows ran slower with the 128K stagger at B = 12).
constexpr int kScoreRampPermille = 125;
constexpr int kScoreRampMaxPages = 1184;
constexpr int kScoreRampMinPages = kBatch == 9 ? 48 : 128;
static_assert((int64_t(kBatch) * (kMaxPages - 1) + int64_t(kScoreDelayPages) * kScoreDelayed + kScoreRampMaxPages) / kGrid +
                      3 <= kMaxScorePagesPerCta,
              "a ramped range fits the page list");
static_assert(int64_t(kBatch) * (kMaxPages - 1 + kScoreDelayPages) * kScoreRampPermille / 1000 < (int64_t(1) << 32) &&
                  int64_t(kScoreRampMaxPages) * (kGrid / 2) * (kGrid / 2) < (int64_t(1) << 31),
              "the ramp's 32-bit products are exact");
// B = 9, the 32K class (kScoreRampLoMinPages .. kScoreRampMinPages - 1 pages per CTA, no delay model there: the ranges in
// early-CTAs-first order): the same stagger with R = ext kScoreRampLoPermille / 1000 (its SCORE is ~4x shorter than the
// 128K class's, so a larger fraction gives a comparable shift of the first token group's SCORE / TOPK end).
constexpr int kScoreRampLoPermille = kBatch == 9 ? 300 : 0;
constexpr int kScoreRampLoMinPages = 12;
static_assert((int64_t(kScoreRampMinPages) * kGrid + int64_t(kScoreDelayPages) * kScoreDelayed) * (1000 + kScoreRampLoPermille) /
                      (int64_t(kGrid) * 1000) + 3 <= kMaxScorePagesPerCta &&
                  (int64_t(kScoreRampMinPages) * kGrid + int64_t(kScoreDelayPages) * kScoreDelayed) * kScoreRampLoPermille /
                          1000 * (kGrid / 2) * (kGrid / 2) < (int64_t(1) << 31),
              "a low-ramped range fits the page list and its 32-bit products are exact");
// B = 9: the balanced ranges without the delay model in the order early CTAs (no Q / K / V head task: CTAs below
// kScoreDelayBegin and from kScoreDelayEnd on) first, then the head-finisher CTAs (a bijection on the CTAs).
constexpr bool kScoreEarlyFirst = kBatch == 9;
__host__ __device__ constexpr int score_position(int c) {
  return c < kScoreDelayBegin ? c : (c >= kScoreDelayEnd ? c - kScoreDelayed : c + (kGrid - kScoreDelayEnd));
}
// B = 9 long ranges: CTAs below kScoreDelayBegin (positions 0 ..), the next kLongGroupCtas CTAs from kScoreDelayEnd on
// (the rest of the first token group's pairs), the head-finisher CTAs (kScoreDelayBegin .. kScoreDelayEnd - 1, delayed),
// then the remaining CTAs. kLongDelayLo = the first delayed position.
constexpr int kLongGroupCtas = kScoreEarlyFirst ? 2 * 24 - kScoreDelayBegin : 0;  // (B = 9: 24; 24 = its token-group rows)
constexpr int kLongDelayLo = kScoreDelayBegin + kLongGroupCtas;
static_assert(kScoreDelayEnd + kLongGroupCtas <= kGrid && kLongGroupCtas >= 0, "the long order's group CTAs exist");
__host__ __device__ constexpr int score_position_long(int c) {
  return c < kScoreDelayBegin                       ? c
         : c < kScoreDelayEnd                       ? c + kLongGroupCtas
         : c < kScoreDelayEnd + kLongGroupCtas      ? c - kScoreDelayEnd + kScoreDelayBegin
                                                    : c;
}
// Non-mega SCORE stage: balanced ranges (a range of at most total / kGrid + 1 pages meets at most two requests: every
// request holds more than total / kGrid + 2 pages there).
constexpr bool kScoreBalanced = true;
constexpr int kScoreFinDelay = 4;    // ~0.8 us of a long range's streaming (the Q / K / V finish runs ~1.2 us)
// The indexer-task CTAs (resident first, see score_stage_cta) finish their QI tile and an 8-token QI / KI task before
// their pages, as the Q / K / V finisher CTAs: B <= 10 gives them the same delay (measured faster at 512K / 1M there),
// B >= 11 none (its long ranges measured slower with it).
constexpr int kScoreLateDelay = kBatch <= 10 ? kScoreFinDelay : 0;
__host__ __device__ inline ScoreWork score_work(const int (&kv)[kBatch], int cta) {
  int total = 0, requests = 0, fewest = 0x7fffffff;
#pragma unroll 1
  for (int b = 0; b < kBatch; ++b) {
    const int n = history_pages(kv[b]);
    total += n;
    requests += n > 0 ? 1 : 0;
    if (n > 0 && n < fewest) fewest = n;
  }
  ScoreWork w{0, 0, 0, {}};
  if (kScoreBalanced && total > 0 && fewest * kGrid >= total + 2 * kGrid) {
    // Non-mega: the SCORE CTAs start their pages at about the same time (TOPK follows the whole stage: no token-group
    // stagger to favour), except two blocks that start later: the Q / K / V finisher CTAs (their task runs after the
    // wait, before their pages) take kScoreFinDelay pages fewer, the last kFinIdxCtas CTAs (the QI / KI output tasks, also
    // before their pages) kScoreLateDelay fewer; both scaled down on short ranges (at most a quarter / half of the mean
    // range), and only while every range still meets at most two requests.
    constexpr int kFin0 = kQFinishBase, kFinN = kKvFinishBase + 2 * kReqPairs - kQFinishBase;
    constexpr int kLate0 = kGrid - kFinIdxCtas, kLateN = kFinIdxCtas;
    static_assert(kFin0 + kFinN <= kLate0, "the finisher block precedes the late block");
    const int mean = total / kGrid;
    int d1 = min(kScoreFinDelay, mean / 4), d2 = min(kScoreLateDelay, mean / 2);
    if (fewest * kGrid < total + d1 * kFinN + d2 * kLateN + 3 * kGrid) d1 = d2 = 0;
    const uint32_t ext = uint32_t(total + d1 * kFinN + d2 * kLateN);
    auto bound = [&](int c) {
      const int q1 = c < kFin0 ? 0 : (c < kFin0 + kFinN ? c - kFin0 : kFinN);
      const int q2 = c < kLate0 ? 0 : c - kLate0;
      return int(ext * uint32_t(c) / uint32_t(kGrid)) - d1 * q1 - d2 * q2;
    };
    const int lo = bound(cta);
    const int hi = bound(cta + 1);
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
    return w;
  }
  if (total > 0 && fewest * kGrid >= total + 2 * kGrid) {
    const int d = total > kScoreDelayMinPages * kGrid &&
                          fewest * kGrid >= total + kScoreDelayPages * kScoreDelayed + 2 * kGrid
                      ? kScoreDelayPages
                      : 0;
    const uint32_t ext = uint32_t(total + d * kScoreDelayed);
    // (see kScoreRampPermille and kScoreRampLoPermille)
    const bool lo_ramp = total < kScoreRampMinPages * kGrid;
    const uint32_t ramp = lo_ramp ? ext * uint32_t(kScoreRampLoPermille) / 1000u
                                  : min(ext * uint32_t(kScoreRampPermille) / 1000u, uint32_t(kScoreRampMaxPages));
    const uint32_t r = (!lo_ramp || (kScoreRampLoPermille > 0 && total >= kScoreRampLoMinPages * kGrid)) &&
                               fewest * kGrid >= int(ext + ramp) + 3 * kGrid
                           ? ramp
                           : 0u;
    auto bound = [&](int c) {
      const int q = c < kScoreDelayBegin ? 0 : (c < kScoreDelayEnd ? c - kScoreDelayBegin : kScoreDelayed);
      return int(ext * uint32_t(c) / uint32_t(kGrid)) - int(r * uint32_t(c * (kGrid - c)) / uint32_t(kGrid * kGrid)) -
             d * q;
    };
    // Without the delay model (short balanced ranges) the head-finisher CTAs end SCORE last: B = 9 orders the ranges
    // early CTAs first (score_position), so the first requests (the first OPROJ token group's rows) are scored by the
    // CTAs that end SCORE first (with the delay model every range ends about together: the CTA order is kept).
    int lo, hi;
    if (kScoreEarlyFirst && d != 0) {
      // B = 9 with the delay model (long ranges, the ramp may apply): the ranges in the order of the CTAs hosting the first
      // token group's rows (CTAs below kScoreDelayBegin, then the head-finisher-free CTAs of the remapped group-0 pairs),
      // then the head-finisher CTAs, then the rest: the ramp favours the first token group's rows and the requests they
      // score, as it favours the first CTAs in the plain order. The delay counts the head-finisher positions below x.
      const int xc = score_position_long(cta);
      auto lbound = [&](int x) {
        const int q = x <= kLongDelayLo ? 0 : (x <= kLongDelayLo + kScoreDelayed ? x - kLongDelayLo : kScoreDelayed);
        return int(ext * uint32_t(x) / uint32_t(kGrid)) - int(r * uint32_t(x * (kGrid - x)) / uint32_t(kGrid * kGrid)) -
               d * q;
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
    return w;
  }
  const uint32_t spare = uint32_t(kGrid - requests);
#pragma unroll 1
  for (int b = 0, base = 0, k = 0; b < kBatch && total > 0; ++b) {
    const int n = history_pages(kv[b]);
    if (n == 0) continue;
    const int c0 = k + int(spare * uint32_t(base) / uint32_t(total));
    const int c1 = k + 1 + int(spare * uint32_t(base + n) / uint32_t(total));
    if (cta >= c0 && cta < c1) {
      const int j = cta - c0, m = c1 - c0;
      const int lo = int(uint32_t(n) * uint32_t(j) / uint32_t(m)), hi = int(uint32_t(n) * uint32_t(j + 1) / uint32_t(m));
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

#ifdef __CUDACC__
// score_work on one warp (the SCORE CTA's issue warp at its entry, every lane; lane b < kBatch takes request b, kv_lane =
// its length): the same ranges as score_work (the same integer arithmetic), with the per-request loops as warp scans,
// reductions and ballots. score_work's serial loops ran on one lane before the CTA's first barrier, which every warp of
// the SCORE CTA (the finisher tasks and the QI tiles included) waited for. Every lane returns the same work.
__device__ __forceinline__ ScoreWork score_work_warp(int kv_lane, int cta, int lane) {
  static_assert(kBatch <= 32, "one lane per request");
  const int n = lane < kBatch ? history_pages(kv_lane) : 0;
  int incl = n;  // inclusive prefix sum of the requests' history pages
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int t = __shfl_up_sync(0xffffffffu, incl, off);
    if (lane >= off) incl += t;
  }
  const int base = incl - n;
  const int total = __shfl_sync(0xffffffffu, incl, 31);
  const uint32_t has = __ballot_sync(0xffffffffu, n > 0);
  const int requests = __popc(has);
  const int fewest = __reduce_min_sync(0xffffffffu, uint32_t(n > 0 ? n : 0x7fffffff));
  ScoreWork w{0, 0, 0, {}};
  // The lane segments' fields (lane b: its request's part of [lo, hi)), gathered into seg[0] / seg[1] in request order.
  auto gather = [&](bool valid, int first, int count, int local) {
    const uint32_t mask = __ballot_sync(0xffffffffu, valid);
    const int b0 = __ffs(mask) - 1, b1 = __ffs(mask & (mask - 1u)) - 1;
    const int f0 = __shfl_sync(0xffffffffu, first, b0 & 31), c0 = __shfl_sync(0xffffffffu, count, b0 & 31);
    const int l0 = __shfl_sync(0xffffffffu, local, b0 & 31);
    const int f1 = __shfl_sync(0xffffffffu, first, b1 & 31), c1 = __shfl_sync(0xffffffffu, count, b1 & 31);
    const int l1 = __shfl_sync(0xffffffffu, local, b1 & 31);
    if (b0 >= 0) {
      w.seg[0] = ScoreSeg{b0, f0, c0, l0};
      w.segs = 1;
    }
    if (b1 >= 0) {
      w.seg[1] = ScoreSeg{b1, f1, c1, l1};
      w.segs = 2;
    }
  };
  if (total > 0 && fewest * kGrid >= total + 2 * kGrid) {
    static_assert(kScoreBalanced, "score_work_warp follows score_work's balanced ranges");
    constexpr int kFin0 = kQFinishBase, kFinN = kKvFinishBase + 2 * kReqPairs - kQFinishBase;
    constexpr int kLate0 = kGrid - kFinIdxCtas, kLateN = kFinIdxCtas;
    const int mean = total / kGrid;
    int d1 = min(kScoreFinDelay, mean / 4), d2 = min(kScoreLateDelay, mean / 2);
    if (fewest * kGrid < total + d1 * kFinN + d2 * kLateN + 3 * kGrid) d1 = d2 = 0;
    const uint32_t ext = uint32_t(total + d1 * kFinN + d2 * kLateN);
    auto bound = [&](int c) {
      const int q1 = c < kFin0 ? 0 : (c < kFin0 + kFinN ? c - kFin0 : kFinN);
      const int q2 = c < kLate0 ? 0 : c - kLate0;
      return int(ext * uint32_t(c) / uint32_t(kGrid)) - d1 * q1 - d2 * q2;
    };
    const int lo = bound(cta);
    const int hi = bound(cta + 1);
    const int s0 = lo > base ? lo : base, s1 = hi < base + n ? hi : base + n;
    gather(lane < kBatch && s0 < s1, s0 - base, s1 - s0, s0 - lo);
    w.pages = hi - lo;
    w.items = hi - lo;
    return w;
  }
  if (total > 0) {
    const uint32_t spare = uint32_t(kGrid - requests);
    const int k = __popc(has & ((1u << lane) - 1u));  // the requests with pages before this one
    const int c0 = k + int(spare * uint32_t(base) / uint32_t(total));
    const int c1 = k + 1 + int(spare * uint32_t(base + n) / uint32_t(total));
    const bool mine = lane < kBatch && n > 0 && cta >= c0 && cta < c1;
    const int j = cta - c0, m = c1 - c0;
    const int lo = mine ? int(uint32_t(n) * uint32_t(j) / uint32_t(m)) : 0;
    const int hi = mine ? int(uint32_t(n) * uint32_t(j + 1) / uint32_t(m)) : 0;
    gather(mine && lo < hi, lo, hi - lo, 0);
    if (w.segs > 0) {
      w.pages = w.seg[0].count;
      w.items = w.seg[0].count;
    }
  }
  return w;
}
#endif

// ---- TOPK + ATTN, row-centric: row r on CTA r (r < kTokens). The CTA selects the row's pages (TOPK, after its
// SCORE range), streams the 16 selected K / V pages through its ring (one split per page, four worker groups) and
// merges the 16 splits itself (no split records, no cross-CTA COMBINE) ----
// Pair rows and solo rows: every CTA of the grid serves one row. The first kPairRows rows run in pair mode: row r on the
// cluster pair 2 r (half 0), 2 r + 1 (half 1); both CTAs select the row's pages (the same exact TOPK), each runs the
// split slots kPairSlots half .. + kPairSlots - 1 (two rounds of its worker groups), then they exchange the BF16 split
// partials of the other's heads through distributed shared memory and each merges the 16 splits (split order) of heads
// kPairHeads half .. + kPairHeads - 1. The other rows (B = 10..12: kGrid - 2 kPairRows CTAs left) run solo: row r on
// CTA kPairRows + r runs all its 16 slots (four rounds) and merges them from its own tensor memory. No helper CTAs: no
// cross-CTA hand-off through global memory between a row's splits and its merge, and the pair rows (the first OPROJ
// token groups) reach OPROJ and the TP4 mailbox a round earlier than the solo rows.
// OPROJ token groups (see below): 24 rows for B = 9, 11, 12 (B = 9: three equal groups of its 72 pair rows, the first one
// published once 24 rows are merged), 32 rows for B = 10.
constexpr int kOGroupTokens = kBatch >= 11 || kBatch == 9 ? 24 : 32;
// B = 11, 12: the pair rows are whole OPROJ token groups (48 rows: two groups of 24), so no pair row's group waits for a
// solo row's merge: the pair rows' tokens (half of them) reach the TP4 mailbox about two rounds before the solo rows',
// and the NVLink-bound transfer of the mailbox payload overlaps the solo rows' last rounds (B = 12: 64 tokens published
// after the solo merges with 32-row groups, 48 now). The CTAs past the rows (kGrid - 2 kPairRows - kSoloRows) have no
// TOPK / ATTN role.
constexpr int kPairRowsMax = kTokens < kGrid - kTokens ? kTokens : kGrid - kTokens;  // 72, 68, 60, 52
constexpr int kPairRows = kBatch >= 11 ? kPairRowsMax / kOGroupTokens * kOGroupTokens : kPairRowsMax;  // 72, 68, 48, 48
constexpr int kSoloRows = kTokens - kPairRows;                                    // 0, 12, 40, 48
static_assert(2 * kPairRows + kSoloRows <= kGrid, "one row per CTA");
// Non-mega TOPK and ATTN stages: their grid is the row CTAs 0 .. kRowCtas - 1 (whole 2-CTA clusters).
constexpr int kRowCtas = 2 * kPairRows + kSoloRows;  // 144, 148, 136, 144
static_assert(kRowCtas % 2 == 0, "the row CTAs form whole clusters of two");
constexpr bool kPairAttn = kSoloRows == 0;  // every row in pair mode (B = 9)
constexpr int kPairSlots = kTopK / 2;
constexpr int kPairHeads = kHeads / 2;
__host__ __device__ constexpr bool is_pair_cta(int cta) { return cta < 2 * kPairRows; }
__host__ __device__ constexpr bool is_row_cta(int cta) { return cta < 2 * kPairRows + kSoloRows; }
// B = 9 (every row a pair row): the rows in the order of the early cluster pairs first (CTAs without a Q / K / V head task,
// which end SCORE and hence TOPK first when the ranges are not delay-balanced: pairs below kScoreDelayBegin / 2 and
// from kScoreDelayEnd / 2 on), so the first OPROJ token group (rows 0 .. 23), whose publish starts the NVLink-bound
// mailbox transfer, is merged first; the head-finisher pairs take the later rows. Other request counts: pair p = row p.
constexpr bool kRowsEarlyFirst = kBatch == 9;
constexpr int kEarlyPairLo = kScoreDelayBegin / 2, kEarlyPairHi = kScoreDelayEnd / 2;
__host__ __device__ constexpr int pair_row(int p) {
  return !kRowsEarlyFirst || p < kEarlyPairLo ? p
         : p >= kEarlyPairHi ? p - (kEarlyPairHi - kEarlyPairLo) : p + (kPairRows - kEarlyPairHi);
}
__host__ __device__ constexpr int cta_row(int cta) { return cta < 2 * kPairRows ? pair_row(cta / 2) : cta - kPairRows; }
__host__ __device__ constexpr bool rows_permute() {
  bool seen[kPairRows] = {};
  for (int p = 0; p < kPairRows; ++p) {
    const int r = pair_row(p);
    if (r < 0 || r >= kPairRows || seen[r]) return false;
    seen[r] = true;
  }
  bool pos[kGrid] = {}, lpos[kGrid] = {};
  for (int c = 0; c < kGrid; ++c) {
    const int q = score_position(c), l = score_position_long(c);
    if (q < 0 || q >= kGrid || pos[q] || l < 0 || l >= kGrid || lpos[l]) return false;
    pos[q] = true;
    lpos[l] = true;
    // (the long order's delayed positions are exactly the head-finisher CTAs)
    if ((l >= kLongDelayLo && l < kLongDelayLo + kScoreDelayed) != (c >= kScoreDelayBegin && c < kScoreDelayEnd)) return false;
  }
  return true;
}
static_assert(rows_permute(), "pair_row permutes the pair rows, score_position the CTAs");
static_assert(!kRowsEarlyFirst || (kScoreDelayBegin % 2 == 0 && kScoreDelayEnd % 2 == 0 && kEarlyPairHi <= kPairRows &&
                                   kEarlyPairLo + (kPairRows - kEarlyPairHi) >= kOGroupTokens),
              "B = 9: whole cluster pairs per class; the first token group's rows all on early pairs");
__host__ __device__ constexpr int pair_half(int cta) { return cta < 2 * kPairRows ? cta % 2 : 0; }
// The CTA's split slots: s0 .. s0 + cta_slots - 1 (pair halves: 8 each; solo rows: all 16).
__host__ __device__ constexpr int cta_slot0(int cta) { return is_pair_cta(cta) ? kPairSlots * pair_half(cta) : 0; }
__host__ __device__ constexpr int cta_slots(int cta) { return is_pair_cta(cta) ? kPairSlots : kTopK; }
__host__ __device__ constexpr bool is_topk_cta(int cta) { return is_row_cta(cta); }
__host__ __device__ constexpr int topk_cta_row(int cta) { return cta_row(cta); }
// Non-mega row stage: the solo rows' CTAs (16 slots, four ATTN rounds: the stage's longest) take the first blockIdx values
// (the row CTAs are placed on SMs in blockIdx order as the SCORE CTAs leave them), the pair CTAs follow as whole clusters
// (kSoloRows is even). Returns the row CTA id (the mega's: pair CTAs 0 .. 2 kPairRows - 1, solo CTAs after).
__host__ __device__ constexpr int row_stage_cta(int i) { return i < kSoloRows ? 2 * kPairRows + i : i - kSoloRows; }
static_assert(kSoloRows % 2 == 0, "the pair CTAs after the solo ones form whole clusters");
static_assert(kTokens <= kGrid, "one row per CTA");

// ---- ATTN helpers: the CTAs past the row CTAs (idle in ATTN otherwise) take the row's slots kRowSlots .. 15. Row
// CTA r runs its slots 0 .. kRowSlots - 1 (kRowSlots / 4 rounds of its worker groups); helper i = cta - kTokens serves
// one row or two rows of the same request (rows 2 i, 2 i + 1 for i < kHelperPairs, whose TOPKs end together, then
// row kHelperPairs + i): it reads the rows' TopK records, runs their helper slots with the same per-split arithmetic
// and publishes BF16(O scale_v) [slot][head quad][dim][4 heads] plus (m, l) [slot][head] untagged, then releases each row's
// HelpDone counter (one arrival per row and call, whatever the row's valid slots). The row CTA acquires it before its
// merge, which adds the helper splits after its own in split order.
constexpr int kHelperCtas = kGrid - kTokens;                         // 76, 68, 60, 52
// Row CTAs 12 slots (three rounds), helpers 4 per row: the helper path (TopK record, its round(s), the release and the
// row's loads) stays shorter than the row's own rounds, so the merge does not wait for it.
constexpr int kRowSlots = 12;
constexpr int kHelperSlots = kTopK - kRowSlots;                      // per row: 8 or 4
constexpr int kHelperMaxRows = (kTokens + kHelperCtas - 1) / kHelperCtas;  // 1 or 2
constexpr int kHelperMaxItems = kHelperMaxRows * kHelperSlots;      // 8
static_assert(kHelperMaxItems <= 8 && kHelperMaxItems <= kTopK, "a helper's items fit two rounds of its groups");
constexpr int kHelperPairs = kTokens > kHelperCtas ? kTokens - kHelperCtas : 0;  // helpers serving two rows
static_assert(kRows % 2 == 0 && 2 * kHelperPairs + (kHelperCtas - kHelperPairs) >= kTokens, "every row has a helper");
// Staggered rows: helper i (i < kHelperUsed) serves "early" row i first, then (i < kHelperPairs) "late" row
// kHelperUsed + i. Its items are ordered by row (the early row's slots first: one round of its groups) and each row's
// HelpDone is released as soon as that row's helper splits are stored, so the early rows (0 .. kHelperUsed - 1) merge
// without waiting for the helper's second round: their token groups reach OPROJ (and the TP4 mailbox) first.
constexpr int kHelperUsed = kTokens - kHelperPairs;  // helpers in use: 72, 68, 60, 52
static_assert(kHelperPairs <= kHelperUsed && kHelperUsed <= kHelperCtas, "every second row follows a first row");
__host__ __device__ constexpr bool is_helper_cta(int cta) {
  return false && cta >= kTokens && cta - kTokens < kHelperUsed;  // (no helper CTAs: pair / solo rows, see above)
}
// Rows of helper CTA cta: helper_row(cta, k) for k < helper_rows(cta).
__host__ __device__ constexpr int helper_rows(int cta) {
  return is_helper_cta(cta) ? (cta - kTokens < kHelperPairs ? 2 : 1) : 0;
}
__host__ __device__ constexpr int helper_row(int cta, int k) {
  return k == 0 ? cta - kTokens : kHelperUsed + (cta - kTokens);
}
static_assert(kHelperMaxRows <= 2, "a helper serves at most two rows");
// Requests of at most this many pages have all their K / V pages prefetched into L2 before TOPK (B = 12: 14 MB).
constexpr int kKvPrefetchPages = 64;

// ---- OPROJ: one item (Wo M tile of 128 channels, K half) per CTA 0 .. kOprojItems - 1; the two K splits of
// a tile exchange token halves and each reduces and publishes its half. The item's 8 K blocks land in the ring
// and move to tensor memory; its O image then fills the ring's region as two boxes of 4 blocks loaded at once ----
constexpr int kOprojSplits = 2;
constexpr int kOprojBlocks = kAttnBlocks / kOprojSplits;  // 8
constexpr int kOprojItems = kWoTiles * kOprojSplits;     // 96
constexpr int kOprojBoxes = kOprojBlocks / kXqBoxBlocks;  // 2
// The O image of an OPROJ token group arrives in kOParts boxes of kOBoxBlocks K128 blocks (each with its scale atoms, on
// its own barrier): the products of a part start once it landed, so a group's last products follow its last part closely.
constexpr int kOParts = kOprojBlocks / kOBoxBlocks;  // 1
// OPROJ CTAs whose SCORE range has at least this many pages (the long requests: B = 12 from ~380K tokens, B = 9 from
// ~500K) hint their Wo item into L2 as their SCORE products end (see the kernel's issue warp). Shorter ranges end their
// SCORE close together, and the 12.6 MB of hints then land in the K / V page burst after TOPK (measured slower at 128K).
constexpr int kWoHintRange = 240;
static_assert(kOprojBlocks == kOprojBoxes * kMaxItemBlocks, "OPROJ operands fit the PROJ ones");
// The OPROJ CTAs (cluster pairs 2 t, 2 t + 1 = the tile's K splits) are the early rows' CTAs (tiles 0 ..
// kOprojRowTiles - 1 on CTAs 0 .. 2 kOprojRowTiles - 1) and the helpers (the other tiles from CTA kTokens on): never a
// late row, whose merge ends last, so every token group's OPROJ runs as soon as its rows are merged.
constexpr int kOprojRowTiles = kHelperUsed / 2 < kWoTiles ? kHelperUsed / 2 : kWoTiles;
static_assert(kHelperUsed % 2 == 0 && kTokens % 2 == 0, "OPROJ cluster pairs never straddle a role boundary");
static_assert(2 * (kWoTiles - kOprojRowTiles) <= kHelperUsed, "the remaining tiles fit the helper CTAs");
// Pair mode: tile t on the cluster pair 2 t, 2 t + 1 (the pairs of rows 0 .. kWoTiles - 1).
// Tile t on the cluster pair 2 t, 2 t + 1: the pairs of rows 0 .. kWoTiles - 1 (pair rows; their merges end first).
static_assert(kWoTiles <= kPairRows, "the OPROJ tiles sit on pair rows");
__host__ __device__ constexpr bool has_oproj_item(int cta) { return cta < 2 * kWoTiles; }
__host__ __device__ constexpr ProjItem oproj_item(int cta) {
  return ProjItem{cta / kOprojSplits, cta % kOprojSplits, (cta % kOprojSplits) * kOprojBlocks, kOprojBlocks, 1};
}

// OPROJ token groups: every OPROJ item consumes the O image in groups of kOGroupTokens rows (row CTAs 32 j .. 32 j + 31;
// 32 rows = one tensor-memory column of a 128x4 scale atom), each once the group's rows are merged (one counter per group,
// one release per row CTA of the group and call), so a group's MMAs, split exchange and mailbox publish overlap the
// merges of the later groups and the TP4 transfer starts early.
constexpr int kOGroups = (kTokens + kOGroupTokens - 1) / kOGroupTokens;  // 3, 3, 4, 4
static_assert(kBatch < 11 || kPairRows % kOGroupTokens == 0, "B = 11, 12: no token group mixes pair and solo rows");
__host__ __device__ constexpr int o_group_rows(int j) {
  return kTokens - kOGroupTokens * j < kOGroupTokens ? kTokens - kOGroupTokens * j : kOGroupTokens;
}
// Arrivals per call on group j's counter: one per row CTA after its merge (a pair row's two CTAs each after their heads').
__host__ __device__ constexpr int o_group_arrivals(int j) {
  return o_group_rows(j) +
         (kPairRows - kOGroupTokens * j <= 0 ? 0
          : kPairRows - kOGroupTokens * j < o_group_rows(j) ? kPairRows - kOGroupTokens * j : o_group_rows(j));
}
static_assert(kOGroupTokens % 8 == 0 && kOGroups * kOGroupTokens * kOprojBlocks * 128 <= int(4 * 32768),
              "whole 8-token chunks per group; every group's O image fits the ring's region");

// ---- FINAL: one token per CTA on the last kTokens CTAs ----
constexpr int kFinalCtaBase = kGrid - kTokens;
__host__ __device__ constexpr bool is_final_cta(int cta) { return cta >= kFinalCtaBase; }

// ---- shared-memory page ring and scratch ---------------------------------------------------
constexpr int kRingSlots = 4;
constexpr uint32_t kRingBytes = kRingSlots * kSlotBytes;  // 128 KB
static_assert(kMaxItemTiles * kMaxItemBlocks <= kRingSlots * kBlocksPerSlot, "a PROJ item's weights fit the ring");
static_assert(kOprojBlocks <= kRingSlots * kBlocksPerSlot, "an OPROJ item's weights fit the ring");
// Scratch: the PROJ activation image (K-major SW128, [block][token][128 B]) and its scale atoms.
constexpr uint32_t kActImage = 0;
constexpr uint32_t kActImageBytes = kMaxItemBlocks * kTokens * 128;
constexpr uint32_t kActScale = kActImageBytes;  // [block][512 B]
constexpr uint32_t kWeightScale = kActScale + kMaxItemBlocks * kSfAtomBytes;  // [tile][block][512 B]
constexpr uint32_t kProjScratchBytes = kWeightScale + kMaxItemTiles * kMaxItemBlocks * kSfAtomBytes;
// OPROJ's 8 O scale atoms start at kActScale (over PROJ's weight scale atoms, free by then).
static_assert(kActScale + kOprojBlocks * kSfAtomBytes <= kProjScratchBytes, "the O scale atoms fit");
// SCORE streams its KI pages through kKiBufs single-page buffers, kKiBufsPerGroup per worker group (page k of
// the CTA's range -> group k % kGroups, buffer k % kKiBufs, refilled by its own group): kKiRingBufs in the ring's
// region (free once PROJ released the slots), kKiSideBufs in the PROJ region of the scratch (free once the
// workers staged the QI tiles).
// Four buffers per group: the KI stream is HBM-bound on random pages, and fewer copies in flight (16 x 148 pages)
// queue less at the memory controllers than five (measured faster at 32K..1M).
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
// An 8-block PROJ item's activation box 1 in its own image (and scale atoms) past SCORE's scratch when it fits (B = 9):
// loaded with box 0 at XqReady instead of over box 0's image once its MMAs read it (one TMA round trip less before the
// item's last products). The region is free during PROJ: SCORE's scratch ends before it, ATTN / OPROJ / FINAL follow
// PROJ, and the long TopK table copy into the scratch's tail (score::kTopkTableBig) waits for side_free.
constexpr uint32_t kActImage2 = (kScoreScratchEnd + 1023) / 1024 * 1024;
constexpr uint32_t kActScale2 = kActImage2 + kActImageBytes;
constexpr bool kBox1Early = kActScale2 + kXqBoxBlocks * kSfAtomBytes <= kScratchBytes;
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
static_assert(kTokens <= int(kTmemProjTile) && kTmemProjAcc + kMaxItemTiles * kTmemProjTile <= kTmemCols,
              "PROJ tensor memory fits");
// The PROJ item's weight blocks as tensor-memory A operands (block b at kTmemProjA + 32 b, 32 columns per K128 block),
// written by the worker warps as the ring slots land (proj::weights_to_tmem).
constexpr uint32_t kTmemProjA = 256;
static_assert(kTmemProjAcc + kTmemProjTile <= kTmemProjA && kTmemProjA + kMaxItemTiles * kMaxItemBlocks * 32 <= kTmemCols,
              "the PROJ weight operands fit tensor memory after the accumulator");
static_assert(kMaxItemTiles * kMaxItemBlocks / kBlocksPerSlot * kGroupWarps <= kWorkerWarps,
              "one quad of worker warps per weight slot");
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
constexpr int kCounterLines = 64;
static_assert(kCntPartReady0 + kHeadSlots <= kCounterLines, "one counter line per head slot");
// OPROJ token group j's rows are merged (o_out, o_sf_out and the group's scale atoms): one release per row CTA.
constexpr int kCntOGroup0 = 32;
static_assert(kCntOGroup0 >= kCntPartReady0 + kHeadSlots && kCntOGroup0 + kOGroups <= kCounterLines,
              "one counter line per OPROJ token group");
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
// ATTN helpers' splits (untagged, published by the row's HelpDone counter): BF16(O scale_v) [row][slot][head quad][dim][4]
// and FP32 (m, l) [row][slot][head]; the counters one per row (128-byte lines).
constexpr size_t kHelperO = (kOprojPart + kOprojPartBytes + 127) / 128 * 128;
constexpr size_t kHelperOBytes = size_t(kTokens) * kTopK * kHeadDim * kHeads * 2;
constexpr size_t kHelperStat = kHelperO + kHelperOBytes;
constexpr size_t kHelperStatBytes = size_t(kTokens) * kTopK * kHeads * 8;
constexpr size_t kHelpDone = kHelperStat + kHelperStatBytes;
constexpr size_t kHelpDoneBytes = size_t(kTokens) * kLine;
// The O scale atoms per OPROJ token group: UE8M0 [group][head][32 rows x 16 B] (group row r' at r' 16 + k, the
// other bytes unused), written by the row merges next to o_sf_out and bulk-copied by OPROJ after the group's counter.
constexpr size_t kOGroupSf = (kHelpDone + kHelpDoneBytes + 127) / 128 * 128;
constexpr size_t kOGroupSfBytes = size_t(kOGroups) * kHeads * kSfAtomBytes;
// Non-mega stage kernels. The call epoch (the record tags of the FIN stage's Q / QI records and the SCORE stage's score
// records, as in the mega; no stage polls them): one u64 word, zeroed with the arena, advanced once per call by the NORM
// stage (the first stage: the previous call is complete) and read by the later stages after their griddepcontrol.wait.
constexpr size_t kCallEpoch = (kOGroupSf + kOGroupSfBytes + 127) / 128 * 128;
constexpr size_t kCallEpochBytes = kLine;
// The TOPK stage's selection for the ATTN stage (formerly the row CTA's shared memory): per row CTA int [64] = the 16
// selected logical pages (ascending, -1 padded), their 16 physical pages, then the CTA's own ATTN slot count.
constexpr int kTopkSelInts = 64;
constexpr int kTopkSelPhys = kTopK;
constexpr int kTopkSelCount = 2 * kTopK;
constexpr size_t kTopkSel = (kCallEpoch + kCallEpochBytes + 127) / 128 * 128;
constexpr size_t kTopkSelBytes = size_t(kGrid) * kTopkSelInts * 4;
constexpr size_t kBytes = (kTopkSel + kTopkSelBytes + 4095) / 4096 * 4096;
}  // namespace arena

}  // namespace attention_b9_12::ATTENTION_NS
