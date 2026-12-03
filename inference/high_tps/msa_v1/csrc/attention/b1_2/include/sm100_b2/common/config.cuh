/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// Request-count-dependent geometry, arena layout and static work schedule of the
// MiniMax-M3.1 TP4 decode Attention OPs (two requests per call).
//
// The role table below is the one of the persistent 148-CTA mega kernel ("mega CTA ids"). The non-mega
// form runs every OP as its own stage kernel (kernel/attention_stages.cuh) whose CTA b plays mega CTA
// stage_cta(stage, b); producer warps stream weight tiles and cache pages into a shared-memory page ring
// while eight consumer warps compute, both sides enumerating the same item sequence of their stage.
#pragma once

#include "../../sm100/common/params.cuh"

// Each translation unit instantiates the kernel for one request count: ATTENTION_BATCH selects the
// role table and the arena layout; the code lives in namespace attention_b1_2::batch<ATTENTION_BATCH>.
#ifndef ATTENTION_BATCH
#error "define ATTENTION_BATCH (requests per call) before including the Attention instance"
#endif
#define ATTENTION_NS_CAT2(a, b) a##b
#define ATTENTION_NS_CAT(a, b) ATTENTION_NS_CAT2(a, b)
#define ATTENTION_NS ATTENTION_NS_CAT(batch, ATTENTION_BATCH)

namespace attention_b1_2::ATTENTION_NS {

// ---- requests and role CTAs ----------------------------------------------------
// One request has 8 physical rows (Q <= 8 valid tokens at the tail); request b owns rows 8 b .. 8 b + 7.
constexpr int kBatch = ATTENTION_BATCH;  // requests per call
static_assert(kBatch == 1 || kBatch == 2, "this tree serves one or two requests per call");
constexpr int kRows = 8;                 // physical rows per request
constexpr int kTokens = kRows * kBatch;  // physical rows per call
constexpr int kAttnCtas = kRows * kTopK;         // 128: CTA (row, slot) serves that pair of every request
constexpr int kWoTilesPerCta = kWoTiles / kAttnCtas;  // 3
constexpr int kFinalCtaBase = 128;                 // kTokens FINAL CTAs, one per token
constexpr int kTopkCtaBase = kGrid - kTokens;      // kTokens TOPK CTAs, one per row
// Head finishers (no SCORE pages): Q head pairs (h, h + 8) per request, then QI, KI, K, V.
constexpr int kFinishCtaBase = 128;
constexpr int kQFinishers = 8 * kBatch;  // CTA 128 + 8 b + h finishes heads h, h + 8 of request b
constexpr int kFinishCtas = kQFinishers + 4;
// Six K slices of 1024 per token: 96 NORM CTAs (52..147), so the 48 CTAs whose PROJ item 0 is a QI / KI tile
// (they head the indexer critical path) are not NORM CTAs and issue that tile at entry.
constexpr int kNormSlices = 6;
constexpr int kNormCtas = kTokens * kNormSlices;  // token = c % kTokens, slice = c / kTokens
constexpr int kNormCtaBase = kGrid - kNormCtas;   // the last kNormCtas CTAs
constexpr int kNormSliceK = kHidden / kNormSlices;  // 1024
static_assert(kWoTiles % kAttnCtas == 0, "Wo tiles divide over the attention CTAs");
// FINAL comes last in the OP chain, so a FINAL CTA may also be a head finisher or a TOPK CTA (two
// requests); it is never an attention CTA, whose OPROJ results it waits for.
static_assert(kTopkCtaBase + kTokens <= kGrid && kFinalCtaBase >= kAttnCtas && kFinalCtaBase + kTokens <= kGrid,
              "role CTAs fit the grid and FINAL never waits on itself");
static_assert(kNormCtaBase >= 0, "NORM CTAs fit the grid");
static_assert(kNormSliceK % 128 == 0 && kNormSliceK / 32 <= kConsumerThreads / 8, "whole 128-K record blocks, one quantizer octet per K32 group");
// TOPK CTAs: kTopkCtaBase .. kGrid - 1, one row each, after their head-finisher work (the Q heads must
// not wait behind a selection: ATTN needs them right after it).
__host__ __device__ constexpr bool is_topk_cta(int cta) { return cta >= kTopkCtaBase && cta < kTopkCtaBase + kTokens; }
__host__ __device__ constexpr int topk_row_of(int cta) { return cta - kTopkCtaBase; }

// ---- shared-memory page ring ---------------------------------------------------
// Two requests keep two terminal K/V items: one slot fewer, a larger scratch (token-wide images).
constexpr int kRingSlots = kBatch == 1 ? 6 : 5;
constexpr uint32_t kRingBytes = kRingSlots * kSlotBytes;
constexpr uint32_t kScratchBytes = kBatch == 1 ? 33792 : 65536;
constexpr uint32_t kDynamicSmem = kRingBytes + kScratchBytes;
constexpr uint32_t kDynamicSmemAlloc = kDynamicSmem + 1024;  // slack to 1024-align the ring
static_assert(kDynamicSmemAlloc + 1024 <= 232448, "dynamic plus static shared memory fits");

// ---- arena (rank-private, zero-initialized once) ------------------------------
namespace arena {
constexpr size_t kLine = 128;
constexpr size_t kCounters = 0;  // u64 counters, one per 128-byte line
// Lines 0..5 and 7..63 are unused in the non-mega form (the mega kernel's readiness counters and tickets between
// OPs: kernel boundaries order those hand-offs now).
constexpr int kCntOprojDone = 6;  // intra-OPROJ (B = 1): kAttnCtas arrivals per call advance the publish words
constexpr int kCounterLines = 64;
constexpr size_t kEpochs = kCounters + kCounterLines * kLine;  // u64 [kGrid]: word 0 = completed calls (the call epoch)
constexpr size_t kError = kEpochs + kGrid * 8;                 // u32[8] deadline report
constexpr size_t kProjPartial = 32768;  // f32 [160 tiles][3 segs][16 rows][8 tokens]
constexpr size_t kProjPartialBytes = size_t(kProjTiles) * kKSegs * kTileRows * kTokens * 4;
constexpr size_t kQ8 = kProjPartial + kProjPartialBytes;  // e4m3 [8][16][128]
constexpr size_t kQi8 = kQ8 + kTokens * kHeads * kHeadDim;  // e4m3 [8][128]
constexpr size_t kScores = kQi8 + kTokens * kHeadDim;        // f32 [8][8192]
// Anchor lines (kAnchor bytes, never written: zero since the arena's allocation) separate the record regions that
// stages read right after their griddepcontrol.wait: a stage touches the anchors around its region before the wait
// (data of no call), so the address translation of the region's pages is in place when the reads start.
constexpr size_t kAnchor = 128;
// The NORM -> PROJ and TAC -> OPROJ hand-offs as plain images in the consumers' shared-memory order (read with a
// few bulk copies after the wait), inside the persistent kernel's unused score buffer, each region preceded and
// followed by a never-written anchor line. Activation: E4M3 [token][6144] (each 128-K block in B-fragment order)
// and UE8M0 [K segment][token][64 groups]; attention output: E4M3 [token][2048] (fragment order per head) and
// UE8M0 [token][64 groups].
constexpr size_t kXqImg = kScores + kAnchor;
constexpr size_t kXqImgBytes = size_t(kTokens) * kHidden;
constexpr size_t kXqImgSc = kXqImg + kXqImgBytes + kAnchor;
constexpr size_t kXqImgScBytes = size_t(kKSegs) * kTokens * (kTileK / 32);
constexpr size_t kOImg = kXqImgSc + kXqImgScBytes + kAnchor;
constexpr size_t kOImgBytes = size_t(kTokens) * kAttnK;
constexpr size_t kOImgSc = kOImg + kOImgBytes + kAnchor;
constexpr size_t kOImgScBytes = size_t(kTokens) * (kAttnK / 32);
constexpr size_t kImgEnd = kOImgSc + kOImgScBytes;  // the images span [kXqImg, kImgEnd)
constexpr size_t kTopkRec = kScores + size_t(kTokens) * kMaxPages * 4;
static_assert(kScores % 128 == 0 && kXqImgBytes % 128 == 0 && kXqImgScBytes % 128 == 0 && kOImgBytes % 128 == 0 &&
                  kImgEnd + kAnchor <= kTopkRec,
              "the images and their anchor lines fit the unused score buffer");  // 16 B [8][16]
constexpr size_t kAttnO = kTopkRec + kTokens * kTopK * 16;  // bf16 [8][16 slots][16][128]
constexpr size_t kAttnStats = kAttnO + size_t(kTokens) * kTopK * kHeads * kHeadDim * 2;
constexpr size_t kOPayload = kAttnStats + kTokens * kTopK * kHeads * 8;  // e4m3 fragment order
constexpr size_t kOScale = kOPayload + kTokens * kAttnK;                 // u8 [8][64]
constexpr size_t kXq = kOScale + kTokens * (kAttnK / 32);  // e4m3 [8][6144], fragment order
constexpr size_t kXqScale = kXq + kTokens * kHidden;        // u8 [8][192]
// QI records: 16 B {dims 8m .. 8m + 7 of one token (E4M3), 0, epoch tag} per (token, m), written
// by the QI finisher (single-copy atomic .b128: data and tag together; SCORE reads the kQi8 copy).
constexpr size_t kQiRec = (kXqScale + kTokens * (kHidden / 32) + 127) / 128 * 128;
constexpr size_t kQiRecBytes = size_t(kTokens) * (kHeadDim / 8) * 16;
// Q records: the same 16 B format per (token, head, m), written by the Q finishers (ATTN reads the kQ8 copy).
constexpr size_t kQRec = kQiRec + kQiRecBytes;
constexpr size_t kQRecBytes = size_t(kTokens) * kHeads * (kHeadDim / 8) * 16;
// QI-head PROJ partials as 8 B records {fp32 partial, epoch tag} per (QI tile, seg, token, row): the
// QI finisher reads them (FIN stage).
constexpr size_t kQiPartRec = (kQRec + kQRecBytes + 127) / 128 * 128;
constexpr size_t kQiPartRecBytes = size_t(kTilesPerHead) * kKSegs * kTokens * kTileRows * 8;
// ATTN split partials as tagged records, read by the COMBINE CTA of each head (COMBINE stage):
// O: 8 B {bf16x2 of dims 2j, 2j + 1, epoch} per (row, split, head, j); stats: 16 B {m, l, 0, epoch}.
constexpr size_t kSplitORec = (kQiPartRec + kQiPartRecBytes + 127) / 128 * 128;
constexpr size_t kSplitORecBytes = size_t(kTokens) * kTopK * kHeads * (kHeadDim / 2) * 8;
constexpr size_t kSplitStatRec = kSplitORec + kSplitORecBytes;
constexpr size_t kSplitStatRecBytes = size_t(kTokens) * kTopK * kHeads * 16;
// O image (fragment-order MXFP8 payload + scales of the OProj activation) as tagged records: per
// (row, head) block of 128 payload + 4 scale bytes = 33 words, 11 records of {3 words, epoch}.
constexpr int kORecsPerBlock = 11;
constexpr size_t kORec = (kSplitStatRec + kSplitStatRecBytes + 127) / 128 * 128 + kAnchor;
constexpr size_t kORecBytes = size_t(kTokens) * kHeads * kORecsPerBlock * 16;
// MXFP8 activation as tagged records: per (token, block of 4 K32 groups) 128 payload + 4 scale
// bytes = 33 words = 11 records {3 words, epoch}, written by the NORM CTAs, read by PROJ (PROJ stage).
constexpr int kXqBlocks = kHidden / 128;  // 48 blocks per token
constexpr size_t kXqRec = kORec + kORecBytes + kAnchor;
constexpr size_t kXqRecBytes = size_t(kTokens) * kXqBlocks * kORecsPerBlock * 16;
// Page scores as 8 B records {fp32, epoch} [8 rows][8192 pages], written by the SCORE CTAs and
// read by TOPK (TOPK stage).
constexpr size_t kScoreRec = (kXqRec + kXqRecBytes + 127) / 128 * 128 + kAnchor;
constexpr size_t kScoreRecBytes = size_t(kTokens) * kMaxPages * 8;
// Every PROJ partial as an 8 B record {fp32 partial, epoch tag} per (tile, seg, token, row): the head
// finishers read them (FIN stage).
constexpr size_t kPartRec = (kScoreRec + kScoreRecBytes + 127) / 128 * 128 + kAnchor;
constexpr size_t kPartRecBytes = size_t(kProjTiles) * kKSegs * kTokens * kTileRows * 8;
// The PROJ -> FIN hand-off as a plain FP32 image [head slot][K segment][token][128 dims] in the records' space (no
// tags: the FIN stage reads it only after the PROJ stage kernel completed; each finishing lane loads its four dims of
// the three K segments with one 16-byte load each).
constexpr size_t kPartImg = kPartRec;
static_assert(size_t(kHeadSlots) * kKSegs * kTokens * kHeadDim * 4 <= kPartRecBytes, "the partial image fits");
constexpr size_t kBytes = (kPartRec + kPartRecBytes + kAnchor + 4095) / 4096 * 4096;
static_assert(kORecBytes % 128 == 0 && kXqRecBytes % 128 == 0 && kScoreRecBytes % 128 == 0 && kPartRecBytes % 128 == 0 &&
                  kXqRec == kORec + kORecBytes + kAnchor && kQ8 >= kAnchor && kQ8 % 128 == 0,
              "anchor lines between the record regions");
}  // namespace arena

// ---- static schedule -------------------------------------------------------------
// PROJ: 480 items = 160 row tiles x 3 K segments over the 146 CTAs that are not indexer-head
// finishers. Projection CTA ordinal c' owns segment c' % 3 and walks a priority-ordered tile
// list (QI, KI, K, V, then Q) with stride = CTAs per segment, so the QI/KI items are the
// first item of 48 CTAs.
constexpr int kQiFinisher = kFinishCtaBase + kQFinishers;  // finishes the QI head (no PROJ items, no SCORE pages)
constexpr int kKiFinisher = kQiFinisher + 1;                // finishes the KI head (no PROJ items)
constexpr int kKFinisher = kQiFinisher + 2;                 // finishes the K head
constexpr int kVFinisher = kQiFinisher + 3;                 // finishes the V head
static_assert(kVFinisher == kFinishCtaBase + kFinishCtas - 1 && kFinishCtaBase + kFinishCtas <= kGrid,
              "the head finishers fit the grid");
// Two requests: the QI / KI / K / V finishers own no projection tiles (the K / V heads gate the new-row
// pages of ATTN), so the 144 CTAs before them own the 480 items (at most 4 each).
// PROJ: 120 CTAs of exactly four items (the per-CTA maximum of any wider grid as well), so 28 SMs stay free for the
// FIN stage's 20 CTAs, which then become resident (and stage their inputs) while PROJ still runs.
constexpr int kProjCtas = 120;
__host__ __device__ constexpr int proj_ordinal(int cta) { return cta < kProjCtas ? cta : -1; }
__host__ __device__ constexpr int proj_seg(int cta) { return proj_ordinal(cta) % kKSegs; }
__host__ __device__ constexpr int proj_seg_ctas(int seg) {
  return (kProjCtas - seg + kKSegs - 1) / kKSegs;
}
__host__ __device__ constexpr int proj_priority_tile(int order) {
  // [144..159] QI then KI, [128..143] K then V, then Q tiles 0..127
  return order < 16 ? 144 + order : (order < 32 ? 128 + (order - 16) : order - 32);
}
__host__ __device__ constexpr int proj_items(int cta) {
  const int c = proj_ordinal(cta);
  if (c < 0) return 0;
  const int j = c / kKSegs, n = proj_seg_ctas(c % kKSegs);
  return j < kProjTiles ? (kProjTiles - 1 - j) / n + 1 : 0;
}
__host__ __device__ constexpr int proj_tile(int cta, int i) {
  const int c = proj_ordinal(cta);
  return proj_priority_tile(c / kKSegs + i * proj_seg_ctas(c % kKSegs));
}

// SCORE: pages 0..P-2 of a request are the only pages its rows rank. The history pages of all
// requests are concatenated (request 0 first); every SCORE CTA owns a contiguous range of that
// sequence, split into one segment per request it touches.
__host__ __device__ inline int score_pages(int kv) {
  const int pages = (kv + kPage - 1) / kPage;
  return pages > kTopK ? pages - 1 : 0;
}
// Largest SCORE range of one CTA (kBatch (kMaxPages - 1) history pages over kScoreCtas CTAs), rounded up.
constexpr int kMaxScorePagesPerCta = kBatch == 1 ? 64 : 128;
__host__ __device__ constexpr bool is_finish_cta(int cta) {
  return cta >= kFinishCtaBase && cta < kFinishCtaBase + kFinishCtas;
}
// SCORE CTAs: the attention CTAs, plus the late CTAs past them when there are many pages (score_work).
constexpr int kScoreCtas = kAttnCtas;
static_assert((kBatch * (kMaxPages - 1) + kScoreCtas - 1) / kScoreCtas <= kMaxScorePagesPerCta,
              "the SCORE page table of one CTA fits its shared-memory cache");
__host__ __device__ inline int total_score_pages(const int (&kv)[kBatch]) {
  int s = 0;
#pragma unroll
  for (int b = 0; b < kBatch; ++b) s += score_pages(kv[b]);
  return s;
}
// One request's part of a CTA's SCORE range: pages [begin, end) of request `request`, local index
// `local` (position in the CTA's range) of its first page.
struct ScoreSeg {
  int request, begin, end, local;
};
struct ScoreWork {
  ScoreSeg seg[kBatch];
  int segs, pages, items;
};
// A CTA with SCORE items has one segment per request it touches: always exactly one at B = 1 (a
// compile-time count and request there, so no loop state stays live across the SCORE items).
__host__ __device__ inline int score_segs(const ScoreWork &w) { return kBatch == 1 ? 1 : w.segs; }
__host__ __device__ inline int seg_request(const ScoreSeg &g) { return kBatch == 1 ? 0 : g.request; }
// Two requests: the SCORE blocks 0..127 own the first `regular` pages of the sequence; the kLateCtas blocks past
// them (landing on the FIN stage's SMs, so they start streaming up to ~1.5 us later) score the remaining `late`
// pages, kLateLag pages fewer each (none while a regular block has at most kLateLag pages), so every block of the
// stage finishes at about the same time.
constexpr int kLateCtas = kGrid - kAttnCtas;  // 20
constexpr int kLateLag = 8;
__host__ __device__ inline int late_score_pages(int total) {
  return total > kAttnCtas * kLateLag
             ? int((int64_t(kLateCtas) * (total - kAttnCtas * kLateLag)) / (kAttnCtas + kLateCtas))
             : 0;
}
__host__ __device__ inline ScoreWork score_work(const int (&kv)[kBatch], int cta) {
  const int total = total_score_pages(kv);
  const int late = late_score_pages(total), regular = total - late;
  const int begin = cta < kAttnCtas ? int((int64_t(regular) * cta) / kAttnCtas)
                                    : regular + int((int64_t(late) * (cta - kAttnCtas)) / kLateCtas);
  const int end = cta < kAttnCtas ? int((int64_t(regular) * (cta + 1)) / kAttnCtas)
                                  : regular + int((int64_t(late) * (cta - kAttnCtas + 1)) / kLateCtas);
  // Segment slots by select (a runtime index into a register array would put it in local memory): the
  // segment of request b goes to slot b when every earlier request has one, else to slot b - 1.
  ScoreWork w;
  w.pages = end - begin;
  int segs = 0, items = 0, base = 0;
#pragma unroll
  for (int b = 0; b < kBatch; ++b) {
    const int s = score_pages(kv[b]);
    const int lo = max(begin, base), hi = min(end, base + s);
    const ScoreSeg g{b, lo - base, hi - base, lo - begin};
#pragma unroll
    for (int k = 0; k <= b; ++k)
      if (lo < hi && segs == k) w.seg[k] = g;
    if (lo < hi) {
      items += (hi - lo + kKiPagesPerItem - 1) / kKiPagesPerItem;
      ++segs;
    }
    base += s;
  }
  w.segs = segs;
  w.items = items;
  return w;
}
// QI / KI finishers own no projection tiles.

// PROJ partial releases go through the release helper warp when every SCORE CTA has more than
// two pages to scan (SCORE then dominates and the consumers should not wait on the fence).
__host__ __device__ inline bool helper_release(const int (&kv)[kBatch]) {
  return total_score_pages(kv) > 2 * kScoreCtas;
}

// Wo / KV: attention CTAs 0..127 (row = cta / 16, slot = cta % 16) own three contiguous
// 16-channel Wo tiles and the K/V page item of (row, slot) of every request, all terminal ring items.
__host__ __device__ constexpr bool is_attn_cta(int cta) { return cta < kAttnCtas; }
__host__ __device__ constexpr int wo_items(int cta) { return is_attn_cta(cta) ? kWoTilesPerCta : 0; }

// First page of a request that may hold rows written by this call.
__host__ __device__ inline int new_row_page(int kv) { return (kv - kRows) / kPage; }
// Pages visible to physical row r of a request (positions kv-8 .. kv-1).
__host__ __device__ inline int visible_pages(int kv, int row) {
  return (kv - kRows + row) / kPage + 1;
}

struct ItemCounts {
  int proj, score, wo, kv;
};
__host__ __device__ inline ItemCounts item_counts(const ScoreWork &sw, int cta, uint32_t mask) {
  ItemCounts c;
  c.proj = (mask & kPhProj) ? proj_items(cta) : 0;
  c.score = (mask & kPhScore) ? sw.items : 0;
  c.wo = (mask & kPhOproj) ? wo_items(cta) : 0;
  c.kv = ((mask & kPhAttn) && is_attn_cta(cta)) ? kBatch : 0;
  return c;
}

// ---- non-mega stage kernels -----------------------------------------------------------
// One call = these nine kernels in this order (one launch each, programmatic dependent launch from
// PROJ on). Every hand-off between two of them that crosses CTAs is ordered by the kernel boundary.
enum Stage : int {
  kStNorm = 0,
  kStProj,
  kStFin,
  kStScore,
  kStTopk,
  kStAttn,
  kStCombine,
  kStOproj,
  kStFinal,
  kStages
};
// Grid of each stage: the mega CTAs with that role (SCORE: every CTA that may own SCORE pages, the late CTAs
// included; CTAs without pages in a call exit at once; TOPK: the dedicated row CTAs only).
__host__ __device__ constexpr int stage_grid(int stage) {
  return stage == kStNorm      ? kNormCtas
         : stage == kStProj    ? kProjCtas
         : stage == kStFin     ? kFinishCtas
         : stage == kStScore   ? kGrid
         : stage == kStTopk    ? kTokens
         : stage == kStFinal   ? kTokens
         : stage == kStAttn    ? kTokens * kTopK / 4  // TAC: 16 rows x 4 CTAs of four splits
                               : kAttnCtas;  // OPROJ
}
// Mega CTA id of block b of a stage.
__host__ __device__ constexpr int stage_cta(int stage, int b) {
  return stage == kStNorm      ? kNormCtaBase + b
         : stage == kStFin     ? kFinishCtaBase + b
         : stage == kStTopk    ? kTopkCtaBase + b
         : stage == kStFinal   ? kFinalCtaBase + b
                               : b;  // PROJ (CTAs 0..143), SCORE, ATTN, COMBINE, OPROJ
}
static_assert(kNormCtaBase + kNormCtas == kGrid && kFinishCtaBase + kFinishCtas == kGrid &&
                  kTopkCtaBase + kTokens == kGrid && proj_ordinal(kProjCtas - 1) == kProjCtas - 1 &&
                  kProjCtas % kKSegs == 0 && kProjTiles % (kProjCtas / kKSegs) == 0 &&
                  kProjTiles / (kProjCtas / kKSegs) <= kRingSlots,
              "stage blocks map onto their role CTAs");

// The stage kernels launched per call, in order: TOPK and COMBINE run inside the ATTN stage (the TAC kernel: one
// thread-block cluster of kTacCluster CTAs per row pair, the selections and split merges cluster-local).
constexpr int kLaunchedStages[] = {kStNorm, kStProj, kStFin, kStScore, kStAttn, kStOproj, kStFinal};
constexpr int kLaunched = int(sizeof(kLaunchedStages) / sizeof(kLaunchedStages[0]));
constexpr int kTacCluster = 4;  // CTAs per TAC cluster (one row of one request, four splits per CTA)

}  // namespace attention_b1_2::ATTENTION_NS
