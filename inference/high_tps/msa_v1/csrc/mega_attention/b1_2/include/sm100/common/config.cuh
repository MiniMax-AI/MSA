/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// Request-count-dependent geometry, arena layout and static work schedule of the
// MiniMax-M3.1 TP4 decode Attention mega kernel.
//
// The kernel is a persistent 148-CTA grid. Every CTA runs a fixed chain of OPs
// (PROJ -> QKFIN -> SCORE -> TOPK -> ATTN -> COMBINE -> OPROJ -> FINAL, each
// gated by its role). Four producer warps stream weight tiles and cache pages
// into a shared-memory page ring while eight consumer warps compute. Both sides
// enumerate the same item sequence through the pure functions below.
#pragma once

#include "params.cuh"

// Each translation unit instantiates the kernel for one request count: MEGA_ATTENTION_BATCH selects
// the role table and the arena layout; the code lives in namespace
// mega_attention_b1_2::batch<MEGA_ATTENTION_BATCH>.
#ifndef MEGA_ATTENTION_BATCH
#error "define MEGA_ATTENTION_BATCH (requests per call) before including the mega kernel"
#endif
#define MEGA_ATTENTION_NS_CAT2(a, b) a##b
#define MEGA_ATTENTION_NS_CAT(a, b) MEGA_ATTENTION_NS_CAT2(a, b)
#define MEGA_ATTENTION_NS MEGA_ATTENTION_NS_CAT(batch, MEGA_ATTENTION_BATCH)

namespace mega_attention_b1_2::MEGA_ATTENTION_NS {

// ---- requests and role CTAs ----------------------------------------------------
// One request has 8 physical rows (Q <= 8 valid tokens at the tail); request b owns rows 8 b .. 8 b
// + 7.
constexpr int kBatch = MEGA_ATTENTION_BATCH; // requests per call
static_assert(kBatch == 1, "this header set serves one request per call (include/sm100_b2: two)");
constexpr int kRows = 8;                 // physical rows per request
constexpr int kTokens = kRows * kBatch;  // physical rows per call
constexpr int kAttnCtas = kRows * kTopK; // 128: CTA (row, slot) serves that pair of every request
constexpr int kWoTilesPerCta = kWoTiles / kAttnCtas; // 3
constexpr int kFinalCtaBase = 128;                   // kTokens FINAL CTAs, one per token
constexpr int kTopkCtaBase = kGrid - kTokens;        // kTokens TOPK CTAs, one per row
// Head finishers (no SCORE pages): Q head pairs (h, h + 8) per request, then QI, KI, K, V.
constexpr int kFinishCtaBase = 128;
constexpr int kQFinishers = 8 * kBatch; // CTA 128 + 8 b + h finishes heads h, h + 8 of request b
constexpr int kFinishCtas = kQFinishers + 4;
// Six K slices of 1024 per token: 48 NORM CTAs (80..127, see norm_ordinal).
constexpr int kNormSlices = 6;
constexpr int kNormCtas = kTokens * kNormSlices;   // token = c % kTokens, slice = c / kTokens
constexpr int kNormSliceK = kHidden / kNormSlices; // 1024
static_assert(kWoTiles % kAttnCtas == 0, "Wo tiles divide over the attention CTAs");
// FINAL comes last in the OP chain, so a FINAL CTA may also be a head finisher; it is never an
// attention CTA, whose OPROJ results it waits for.
static_assert(kTopkCtaBase + kTokens <= kGrid && kFinalCtaBase >= kAttnCtas &&
                  kFinalCtaBase + kTokens <= kGrid,
              "role CTAs fit the grid and FINAL never waits on itself");
// The 48 NORM CTAs are attention CTAs 80..127: neither the indexer-tile CTAs (0..47, the QI / KI
// critical path) nor the head finishers (128..139: the Q records and the local page's K / V rows
// ATTN waits for are finished after their own PROJ items, which then start with the other non-NORM
// CTAs) nor the TOPK CTAs (140..147). Ordinal c: token c % kTokens, slice c / kTokens.
constexpr int kNormCtaFirst = kAttnCtas - kNormCtas; // 80
__host__ __device__ constexpr int norm_ordinal(int cta) {
  return cta >= kNormCtaFirst && cta < kAttnCtas ? cta - kNormCtaFirst : -1;
}
static_assert(kNormCtaFirst >= 48 && kNormSliceK % 128 == 0,
              "NORM CTAs past the indexer-tile CTAs, whole record blocks");

// ---- shared-memory page ring ---------------------------------------------------
constexpr int kRingSlots = 6;
constexpr uint32_t kRingBytes = kRingSlots * kSlotBytes;
constexpr uint32_t kScratchBytes = 33792;
constexpr uint32_t kDynamicSmem = kRingBytes + kScratchBytes;
constexpr uint32_t kDynamicSmemAlloc = kDynamicSmem + 1024; // slack to 1024-align the ring
static_assert(kDynamicSmemAlloc + 1024 <= 232448, "dynamic plus static shared memory fits");

// ---- arena (rank-private, zero-initialized once) ------------------------------
namespace arena {
constexpr size_t kLine = 128;
constexpr size_t kCounters = 0; // u64 counters, one per 128-byte line
constexpr int kCntQiReady = 0;
constexpr int kCntKiReady = 1;
constexpr int kCntKvReady = 2;
constexpr int kCntQReady = 3;
constexpr int kCntOprojDone = 6;
constexpr int kCounterLines = 64;
constexpr size_t kEpochs = kCounters + kCounterLines * kLine; // u64 per CTA
// TopK records: 16 B {logical page, physical page, valid tokens, epoch tag} per (row, slot)
// [kTokens][16], written by TOPK, polled by the attention CTAs' producers ahead of their K/V page
// copies.
constexpr size_t kTopkRec = (kEpochs + size_t(kGrid) * 8 + 127) / 128 * 128;
// QI records: 16 B {dims 8m .. 8m + 7 of one token (E4M3), 0, epoch tag} per (token, m), written
// by the QI finisher and polled by SCORE (single-copy atomic .b128: data and tag together).
constexpr size_t kQiRec = (kTopkRec + kTokens * kTopK * 16 + 127) / 128 * 128;
constexpr size_t kQiRecBytes = size_t(kTokens) * (kHeadDim / 8) * 16;
// Q records: the same 16 B format per (token, head, m), written by the Q finishers, polled by ATTN.
constexpr size_t kQRec = kQiRec + kQiRecBytes;
constexpr size_t kQRecBytes = size_t(kTokens) * kHeads * (kHeadDim / 8) * 16;
// ATTN split partials as tagged records, polled by the COMBINE CTA of each head:
// O: 8 B {bf16x2 of dims 2j, 2j + 1, epoch} per (row, split, head, j); stats: 16 B {m, l, 0,
// epoch}.
constexpr size_t kSplitORec = (kQRec + kQRecBytes + 127) / 128 * 128;
constexpr size_t kSplitORecBytes = size_t(kTokens) * kTopK * kHeads * (kHeadDim / 2) * 8;
constexpr size_t kSplitStatRec = kSplitORec + kSplitORecBytes;
constexpr size_t kSplitStatRecBytes = size_t(kTokens) * kTopK * kHeads * 16;
// O image (fragment-order MXFP8 payload + scales of the OProj activation) as tagged records: per
// (row, head) block of 128 payload + 4 scale bytes = 33 words, 11 records of {3 words, epoch}.
constexpr int kORecsPerBlock = 11;
constexpr size_t kORec = (kSplitStatRec + kSplitStatRecBytes + 127) / 128 * 128;
constexpr size_t kORecBytes = size_t(kTokens) * kHeads * kORecsPerBlock * 16;
// MXFP8 activation as tagged records: per (token, block of 4 K32 groups) 128 payload + 4 scale
// bytes = 33 words = 11 records {3 words, epoch}, written by the NORM CTAs, polled by PROJ.
constexpr int kXqBlocks = kHidden / 128; // 48 blocks per token
constexpr size_t kXqRec = kORec + kORecBytes;
constexpr size_t kXqRecBytes = size_t(kTokens) * kXqBlocks * kORecsPerBlock * 16;
// Page scores as 8 B records {fp32, epoch} [8 rows][8192 pages], written by the SCORE CTAs and
// polled by TOPK directly (no counter, release fence or score reload on this hand-off).
constexpr size_t kScoreRec = (kXqRec + kXqRecBytes + 127) / 128 * 128;
constexpr size_t kScoreRecBytes = size_t(kTokens) * kMaxPages * 8;
// Every PROJ partial as an 8 B record {fp32 partial, epoch tag} per (tile, seg, token, row): the
// head finishers poll them directly (no counter, release fence or partial reload).
constexpr size_t kPartRec = (kScoreRec + kScoreRecBytes + 127) / 128 * 128;
constexpr size_t kPartRecBytes = size_t(kProjTiles) * kKSegs * kTokens * kTileRows * 8;
constexpr size_t kBytes = (kPartRec + kPartRecBytes + 4095) / 4096 * 4096;
} // namespace arena

// ---- static schedule -------------------------------------------------------------
// PROJ: 480 items = 160 row tiles x 3 K segments over the 146 CTAs that are not indexer-head
// finishers. Projection CTA ordinal c' owns segment c' % 3 and walks a priority-ordered tile
// list (QI, KI, K, V, then Q) with stride = CTAs per segment, so the QI/KI items are the
// first item of 48 CTAs.
constexpr int kQiFinisher =
    kFinishCtaBase + kQFinishers;            // finishes the QI head (no PROJ items, no SCORE pages)
constexpr int kKiFinisher = kQiFinisher + 1; // finishes the KI head (no PROJ items)
constexpr int kKFinisher = kQiFinisher + 2;  // finishes the K head
constexpr int kVFinisher = kQiFinisher + 3;  // finishes the V head
static_assert(kVFinisher == kFinishCtaBase + kFinishCtas - 1 &&
                  kFinishCtaBase + kFinishCtas <= kGrid,
              "the head finishers fit the grid");
constexpr int kProjCtas = kGrid - 2;
__host__ __device__ constexpr int proj_ordinal(int cta) {
  return cta < kQiFinisher ? cta : (cta > kKiFinisher ? cta - 2 : -1);
}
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
  if (c < 0)
    return 0;
  const int j = c / kKSegs, n = proj_seg_ctas(c % kKSegs);
  return j < kProjTiles ? (kProjTiles - 1 - j) / n + 1 : 0;
}
__host__ __device__ constexpr int proj_tile(int cta, int i) {
  const int c = proj_ordinal(cta);
  return proj_priority_tile(c / kKSegs + i * proj_seg_ctas(c % kKSegs));
}

// SCORE: pages 0..P-2 of a request are the only pages its rows rank. The history pages of all
// requests are concatenated (request 0 first); every CTA except the 12 head finishers owns a
// contiguous range of that sequence, split into one segment per request it touches.
__host__ __device__ inline int score_pages(int kv) {
  const int pages = (kv + kPage - 1) / kPage;
  return pages > kTopK ? pages - 1 : 0;
}
// Largest SCORE range of one CTA (kBatch (kMaxPages - 1) history pages over kScoreCtas CTAs),
// rounded up.
constexpr int kMaxScorePagesPerCta = 64;
__host__ __device__ constexpr bool is_finish_cta(int cta) {
  return cta >= kFinishCtaBase && cta < kFinishCtaBase + kFinishCtas;
}
// SCORE CTAs: every CTA but the head finishers (0..127 and 140..147).
constexpr int kScoreCtas = kGrid - kFinishCtas;
static_assert((kBatch * (kMaxPages - 1) + kScoreCtas - 1) / kScoreCtas <= kMaxScorePagesPerCta,
              "the SCORE page table of one CTA fits its shared-memory cache");
// Long ranges (more than kWideScoreMinPages history pages: every SCORE CTA streams for many items)
// add the eight Q-head finishers to the SCORE CTAs: they score before finishing their heads (Q is
// needed after TOPK). The QI / KI / K / V finishers never score (SCORE and the local page's K / V
// wait on them).
constexpr int kWideScoreMinPages = 12 * kScoreCtas;
constexpr int kWideScoreCtas = kScoreCtas + kQFinishers; // 144
__host__ __device__ inline int total_score_pages(const int (&kv)[kBatch]) {
  int s = 0;
#pragma unroll
  for (int b = 0; b < kBatch; ++b)
    s += score_pages(kv[b]);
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
// A CTA with SCORE items has exactly one segment, seg[0], of the one request (a compile-time count
// and request, so no loop state stays live across the SCORE items).
// CP4, the context-parallel indexer mode (contexts with peer mappings): rank r scores the history
// pages p = r (mod 4) of the request for all four index heads; its local page i is p = 4 i + r.
// Taken when the call's history pages reach kCp4MinPages, identically on every CTA of every rank
// (kv and the peer mappings are the same on the four ranks); shorter calls keep the head-sharded
// path, which ends the decode step of one request about as early as CP4 there.
constexpr int kCp4MinPages = 4608;
__host__ __device__ inline int cp4_local_pages(int pages, int rank) {
  return pages > rank ? (pages - rank + 3) / 4 : 0;
}
// CP4 calls send every page score straight to the head's owner (one selection over all pages there,
// streamed in during SCORE; the owner's records cover the at most kMaxPages - 1 history pages of a
// request).
__host__ __device__ inline bool cp4_mode(const int (&kv)[kBatch]) {
  return total_score_pages(kv) >= kCp4MinPages;
}
// cp4: the range counts this rank's local pages (begin / end / local are local page indices).
__host__ __device__ inline ScoreWork score_work(const int (&kv)[kBatch], int cta, bool cp4 = false,
                                                int rank = 0) {
  int total = 0;
#pragma unroll
  for (int b = 0; b < kBatch; ++b)
    total += cp4 ? cp4_local_pages(score_pages(kv[b]), rank) : score_pages(kv[b]);
  // Long ranges: the Q-head finishers score too (before their heads, which ATTN needs only after
  // TOPK).
  const bool wide = total > kWideScoreMinPages;
  const bool q_finisher = cta >= kFinishCtaBase && cta < kFinishCtaBase + kQFinishers;
  const int ordinal = cta < kFinishCtaBase ? cta
                      : q_finisher         ? (wide ? cta : -1)
                      : is_finish_cta(cta) ? -1
                                           : cta - (wide ? kFinishCtas - kQFinishers : kFinishCtas);
  // Compile-time divisors (this runs on every CTA's entry path); total * (ordinal + 1) < 8192 * 144
  // fits 32 bits.
  static_assert(int64_t(kMaxPages) * kWideScoreCtas < (int64_t(1) << 31),
                "32-bit SCORE range arithmetic");
  // CP4 calls: ranges of whole local page pairs (the owner's records hold two consecutive local
  // pages of one CTA; one request, so a range starting at an even position starts at an even local
  // page).
  static_assert(kBatch == 1, "one request: the CP4 ranges start at even local pages");
  const bool pairs = cp4;
  const int units = pairs ? (total + 1) >> 1 : total;
  const int num0 = units * ordinal, num1 = units * (ordinal + 1);
  int begin = ordinal < 0 ? 0 : (wide ? num0 / kWideScoreCtas : num0 / kScoreCtas);
  int end = ordinal < 0 ? 0 : (wide ? num1 / kWideScoreCtas : num1 / kScoreCtas);
  if (pairs) {
    begin = min(2 * begin, total);
    end = min(2 * end, total);
  }
  ScoreWork w;
  w.segs = 0;
  w.pages = end - begin;
  w.items = 0;
  int base = 0;
#pragma unroll
  for (int b = 0; b < kBatch; ++b) {
    const int s = cp4 ? cp4_local_pages(score_pages(kv[b]), rank) : score_pages(kv[b]);
    const int lo = max(begin, base), hi = min(end, base + s);
    if (lo < hi) {
      w.seg[w.segs] = ScoreSeg{b, lo - base, hi - base, lo - begin};
      w.items += (hi - lo + kKiPagesPerItem - 1) / kKiPagesPerItem;
      ++w.segs;
    }
    base += s;
  }
  return w;
}
// QI / KI finishers own no projection tiles and start polling at once.

// Wo / KV: attention CTAs 0..127 (row = cta / 16, slot = cta % 16) own three contiguous
// 16-channel Wo tiles and the K/V page item of (row, slot) of every request, all terminal ring
// items.
__host__ __device__ constexpr bool is_attn_cta(int cta) { return cta < kAttnCtas; }
__host__ __device__ constexpr int wo_items(int cta) {
  return is_attn_cta(cta) ? kWoTilesPerCta : 0;
}

// First page of a request that may hold rows written by this call.
__host__ __device__ inline int new_row_page(int kv) { return (kv - kRows) / kPage; }
// Pages visible to physical row r of a request (positions kv-8 .. kv-1).
__host__ __device__ inline int visible_pages(int kv, int row) {
  return (kv - kRows + row) / kPage + 1;
}

struct ItemCounts {
  int proj, score, wo, kv;
};
__host__ __device__ inline ItemCounts item_counts(const ScoreWork &sw, int cta) {
  ItemCounts c;
  c.proj = proj_items(cta);
  c.score = sw.items;
  c.wo = wo_items(cta);
  c.kv = is_attn_cta(cta) ? kBatch : 0;
  return c;
}

} // namespace mega_attention_b1_2::MEGA_ATTENTION_NS
