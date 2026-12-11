/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// Request-count-dependent geometry, arena layout and static work schedule of the MiniMax-M3.1 TP4
// decode Attention tensor-core mega kernel (13 to 16 requests per call).
//
// The kernel is a persistent 148-CTA grid. Every CTA runs a fixed chain of OPs (NORM -> PROJ ->
// QKFIN -> SCORE -> TOPK -> ATTN -> COMBINE -> OPROJ -> FINAL, each gated by its role). The
// producer warp streams weight blocks and cache pages into a shared-memory ring, the two issue
// warps drive the tensor cores (tcgen05, accumulators in tensor memory) and four worker groups
// convert, stage and reduce. All sides enumerate the same item sequence through the pure functions
// below.
#pragma once

#include "params.cuh"

// Each translation unit instantiates the kernel for one request count: MEGA_ATTENTION_BATCH selects
// the role table and the arena layout; the code lives in namespace mega_attention_b13_16::batch<N>.
#ifndef MEGA_ATTENTION_BATCH
#error "define MEGA_ATTENTION_BATCH (requests per call) before including the mega kernel"
#endif
#define MEGA_ATTENTION_NS_CAT2(a, b) a##b
#define MEGA_ATTENTION_NS_CAT(a, b) MEGA_ATTENTION_NS_CAT2(a, b)
#define MEGA_ATTENTION_NS MEGA_ATTENTION_NS_CAT(batch, MEGA_ATTENTION_BATCH)

namespace mega_attention_b13_16::MEGA_ATTENTION_NS {

// ---- requests and tokens ---------------------------------------------------------
// One request has 8 physical rows (Q <= 8 valid tokens at the tail); request b owns rows 8 b .. 8 b
// + 7.
constexpr int kBatch = MEGA_ATTENTION_BATCH;
static_assert(kBatch >= 13 && kBatch <= 16,
              "this tensor-core mega kernel serves 13 to 16 requests per call");
constexpr int kRows = 8;
constexpr int kTokens = kRows * kBatch; // 104 .. 128: the N of every projection MMA
static_assert(kTokens <= mailbox::kMtTokens, "the multi-token mailbox holds every token");

// ---- NORM: whole-token tasks on the last kNormCtas CTAs ---------------------------
// A token's K32 groups are quantized by four worker threads each, in kNormPasses passes over the
// token's workers.
// 14..16 requests: two whole tokens per NORM CTA (worker threads 256 h .. 256 h + 255 serve token
// 2 c + h, each token with the RMS order of a one-token CTA), so only kNormCtas = kTokens / 2 CTAs
// carry NORM and every PROJ CTA below kNormCtaBase streams its weights from the entry instead of
// after its tokens' publish (13 requests: one token per CTA).
constexpr int kNormTokensPerCta = kBatch >= 14 ? 2 : 1;
constexpr int kNormTokenThreads =
    kWorkerThreads / kNormTokensPerCta; // 512 or 256 workers per token
static_assert(kNormTokenThreads >= kConsumerThreads && kTokens % kNormTokensPerCta == 0,
              "a token's RMS statistic keeps its 256 consumer threads; the tokens pair up");
// CTA c (c = cta - kNormCtaBase): token c x kNormTokensPerCta + h.
constexpr int kNormCtas = kTokens / kNormTokensPerCta;
constexpr int kNormCtaBase = kGrid - kNormCtas;
constexpr int kNormGroupsPerPass =
    kNormTokenThreads / 4; // 128 or 64 K32 groups (4 threads x 8 values each)
// kNormPasses: 2 (13 requests) or 3 (14..16 requests).
constexpr int kNormPasses = (kHidden / 32 + kNormGroupsPerPass - 1) / kNormGroupsPerPass;
static_assert(kNormCtas <= kGrid, "NORM tasks fit the grid");

// ---- PROJ: one item (head tile, K split) per CTA 0 .. kProjItems - 1 ----------------------------
// The QI / KI tiles of the indexer critical path come first, then the 16 Q heads, K and V: one tile
// per item in 6 K splits of 8 K128 blocks (the activation image in two boxes of 4 blocks, see
// issue_proj_tile), FP32 partials per split (written once, read once by the finishers). Tile = head
// slot (128 rows each).
constexpr int kIdxSplits = 6, kIdxBlocks = kHiddenBlocks / kIdxSplits; // 8
constexpr int kQSplits = 6, kQBlocks = kHiddenBlocks / kQSplits;       // 8
constexpr int kKvSplits = kQSplits;                                    // K and V as the Q heads
constexpr int kIdxItems = 2 * kIdxSplits;                              // 12
constexpr int kQItems = (kHeads + 2) * kQSplits; // 108: Q heads 0..15, K (16), V (17)
constexpr int kProjItems = kIdxItems + kQItems;  // 120
constexpr int kMaxSplits = kIdxSplits;
constexpr int kMaxItemBlocks = kXqBoxBlocks; // K blocks of one activation box
constexpr int kMaxActAtoms =
    kQBlocks; // activation scale atoms of an item (every K block of the item)
static_assert(kIdxBlocks == 2 * kXqBoxBlocks && kQBlocks == 2 * kXqBoxBlocks,
              "two activation boxes per item");
static_assert(kQSplits <= kMaxSplits, "the partials hold every split");
static_assert(kHeadK == kHeads && kHeadV == kHeads + 1, "K and V follow the Q heads");
static_assert(kProjItems <= kGrid, "one PROJ item per CTA");
struct ProjItem {
  // weight rows 128 head .. 128 head + 127; K blocks block0 .. block0 + blocks - 1
  int head, split, block0, blocks;
};
__host__ __device__ constexpr bool has_proj_item(int cta) { return cta < kProjItems; }
__host__ __device__ constexpr ProjItem proj_item(int cta) {
  return cta < kIdxItems ? ProjItem{kHeadQi + cta / kIdxSplits, cta % kIdxSplits,
                                    (cta % kIdxSplits) * kIdxBlocks, kIdxBlocks}
                         : ProjItem{(cta - kIdxItems) / kQSplits, (cta - kIdxItems) % kQSplits,
                                    ((cta - kIdxItems) % kQSplits) * kQBlocks, kQBlocks};
}
// Ring items (weight slots) of an item.
__host__ __device__ constexpr int proj_slots(const ProjItem &it) {
  return it.blocks / kBlocksPerSlot;
}
__host__ __device__ constexpr int head_splits(int head) {
  return head < kHeadQi ? kQSplits : kIdxSplits;
}

// ---- head finishers
// ------------------------------------------------------------------------------- The Q heads:
// every row CTA (row r = token r, see TOPK + ATTN below) finishes the 16 Q heads of its own token
// after its PROJ item (warp w: head w) into its Q stash, the Q tile its ATTN reads (no Q records,
// no Q finisher CTAs). The indexer and cache heads: one task per (request pair, CTA) on the CTAs
// past the PROJ items, serving the 16 tokens of requests 2 j, 2 j + 1 (an odd B leaves the last
// pair one request): CTA kIdxFinishBase + 2 j finishes QI, then K, CTA kIdxFinishBase + 2 j + 1 KI,
// then V (QI / KI first: SCORE waits for them).
constexpr int kReqPairs = (kBatch + 1) / 2; // 7 .. 8
constexpr int kIdxFinishBase =
    kProjItems > kTokens ? kProjItems : kTokens; // no row CTA finishes a request pair
constexpr int kIdxFinishers = 2 * kReqPairs;
static_assert(kIdxFinishBase + kIdxFinishers <= kGrid, "finisher CTAs fit");
struct FinishTask {
  int heads[2], nh, pair; // nh = 0: no task
};
__host__ __device__ constexpr FinishTask finish_task(int cta) {
  return cta >= kIdxFinishBase && cta < kIdxFinishBase + kIdxFinishers
             ? ((cta - kIdxFinishBase) % 2
                    ? FinishTask{{kHeadKi, kHeadV}, 2, (cta - kIdxFinishBase) / 2}
                    : FinishTask{{kHeadQi, kHeadK}, 2, (cta - kIdxFinishBase) / 2})
             : FinishTask{{0, 0}, 0, 0};
}
// Tokens of a task's pair: 2 x 8, or 8 for the last pair of an odd B.
__host__ __device__ constexpr int pair_tokens(int pair) {
  return 2 * pair + 1 < kBatch ? 2 * kRows : kRows;
}
// Arrivals per call on the cache-row counters: one per KI task, one per K and V task.
constexpr int kKiReadyArrivals = kReqPairs;
constexpr int kKvReadyArrivals = 2 * kReqPairs;

// ---- SCORE: history pages 0 .. P_b - 2 of every request with P_b > 16 pages, streamed page by
// page through the KI buffers. Request blocks: every such request owns a contiguous block of CTAs
// (one, plus its share of the others in proportion to its pages) and splits its pages evenly over
// them, so a CTA's range lies inside one request; with equal lengths the blocks differ by one CTA,
// and the requests of the larger blocks finish early (their TOPK and ATTN overlap the others'
// streams). Balanced ranges: the CTAs split the concatenated history pages (a range meets at most
// two requests: two segments, streamed as one sequence) evenly, with the share ramp of
// score_ramp_pages (score_work). Balanced ranges are used whenever every scored request holds at
// least two pages more than a balanced range can hold (score_work's share bound); else the request
// blocks.
__host__ __device__ inline int history_pages(int kv) {
  const int pages = (kv + kPage - 1) / kPage;
  return pages > kTopK ? pages - 1 : 0;
}
// First page that may hold rows written by this call, and the pages row r of a request can see.
__host__ __device__ inline int new_row_page(int kv) { return (kv - kRows) / kPage; }
__host__ __device__ inline int visible_pages(int kv, int r) { return (kv - kRows + r) / kPage + 1; }
// CP4, the context-parallel indexer mode (cp4.cuh): a request with at least kCp4MinPages history
// pages is scored over the four ranks on a context with peer mappings; rank q then holds items j =
// 0 .. cp4_items(n, q) - 1 of its n pages below a bound, item j = page 4 j + q.
constexpr int kCp4MinPages = 2048;
static_assert(kCp4MinPages >= 4 * 64,
              "every rank holds >= 64 pages of a CP4 row (its local selection ranks >= 16)");
__host__ __device__ inline int cp4_items(int n, int rank) {
  return n > rank ? (n - rank + kWorld - 1) / kWorld : 0;
}
// A request's block has more than (kGrid - kBatch) * pages / total CTAs, so its CTAs hold fewer
// than total / (kGrid - kBatch) pages each (the balanced ranges hold at most score_work's share
// bound).
constexpr int kMaxScorePagesPerCta =
    (kBatch * (kMaxPages - 1) + kGrid - kBatch - 1) / (kGrid - kBatch);
struct ScoreSeg {
  int request, first, count,
      local; // items first .. first + count - 1 of request; local = offset in the CTA range
  int cp4;   // a CP4 request: item j is page 4 j + rank (else item = page)
};
constexpr int kMaxScoreSegs = 2; // a CTA's SCORE range meets at most two requests (score_work)
struct ScoreWork {
  int segs, pages;
  ScoreSeg seg[kMaxScoreSegs];
};
// The balanced ranges hold no start delay per CTA class (row CTAs, request-pair finishers): the QI
// records gate every CTA's SCORE start, and the row CTAs' Q heads and the finishers' QI / KI heads
// are done before them, so no class starts late.
constexpr int kBlockDelayPages = 4; // request blocks (block_cut)
constexpr int kQFinishBase = kIdxFinishBase, kQFinishers = kIdxFinishers;
__host__ __device__ constexpr int q_finishers_below(int cta) {
  return cta < kQFinishBase ? 0
                            : (cta < kQFinishBase + kQFinishers ? cta - kQFinishBase : kQFinishers);
}
// Balanced ranges of an average share of at least kRampMinShare pages: the shares ramp linearly
// from R pages below the balanced share (CTA 0) to R above it (CTA kGrid - 1), the total unchanged,
// so the requests finish SCORE in request order (the concatenated pages are in request order): the
// first request pairs reach OPROJ and the TP4 mailbox a few microseconds before the last ones,
// whose tiles then follow the mailbox traffic of the earlier pairs instead of all pairs publishing
// at once. The amplitude R: 3/5 of the average share, at most kRampPages pages, for an average
// share of at least kRampMinShare pages; 7/8 of the share for the short ranges of kRampShortShare
// .. kRampMinShare - 1 pages (the 4K..8K classes: shares of 2..9 pages; every CTA keeps at least an
// eighth of the share), so the requests finish SCORE in request order there too and the OPROJ set's
// rows merge first.
constexpr int kRampPages = 20;
constexpr int kRampMinShare = 20;
constexpr int kRampShortShare = 2;
// A call with a CP4 request (ramp == kRampCp4) takes a quarter of the average share (at most
// kRampPages): the full ramp's larger shares at the end of the request order would hold the
// requests there (a CP4 request among them) several pages longer; a quarter ramp still lets the
// front request pairs reach OPROJ and the TP4 mailbox first (the call's tail drains the mailbox
// traffic from the first publish on) while the CTAs holding a CP4 request's last items take at most
// a quarter share more.
constexpr int kRampCp4 = 2;
__host__ __device__ inline int score_ramp_pages(int total, int ramp) {
  if (ramp == kRampCp4) {
    const int share = total / kGrid;
    return share / 4 < kRampPages ? share / 4 : kRampPages;
  }
  if (int64_t(total) < int64_t(kRampMinShare) * kGrid) {
    const int share = total / kGrid;
    // 7/8 of the share: short calls are bound by the TP4 mailbox traffic after the first pairs
    // publish, so the first pairs' earlier merges outweigh the last pairs' later ones.
    return share >= kRampShortShare ? 7 * share / 8 : 0;
  }
  const int64_t r = int64_t(total) * 3 / (int64_t(5) * kGrid);
  return r < kRampPages ? int(r) : kRampPages;
}
// Request blocks: the first page of the block's j-th CTA (block of m CTAs from c0, n pages); the
// late CTAs of the block (finishers) take kBlockDelayPages pages fewer while the request's pages
// allow it (a block's late CTAs start with its other CTAs' first pages in flight: a smaller offset
// than the balanced split's).
__host__ __device__ inline int block_cut(int n, int m, int c0, int j) {
  constexpr int64_t kD = kBlockDelayPages;
  const int q0 = q_finishers_below(c0), qb = q_finishers_below(c0 + m) - q0,
            qj = q_finishers_below(c0 + j) - q0;
  if (qb > 0 && qb < m && int64_t(n) >= kD * (m - qb) &&
      (int64_t(n) + kD * qb + m - 1) / m < int64_t(kMaxScorePagesPerCta))
    return int((int64_t(j) * (int64_t(n) + kD * qb) - int64_t(m) * kD * qj) / m);
  return int(int64_t(n) * j / m);
}
// Long SCORE ranges (at least kLongRangePages pages): a PROJ CTA's producer streams their first
// fill without waiting for the CTA's partials (mega_attention_kernel).
constexpr int kLongRangePages = 256;
// Out of line (one call per CTA and call, by the issue warp): its 64-bit index arithmetic stays out
// of the kernel's register allocation. The items of a request: its history pages, or this rank's
// quarter of them for a CP4 request (cp4: bit b).
__device__ __forceinline__ int score_items(const int *kv, uint32_t cp4, int rank, int b) {
  const int n = history_pages(kv[b]);
  return (cp4 >> b) & 1u ? cp4_items(n, rank) : n;
}
// A call with CP4 requests: the OPROJ set's rows (oproj_index_rt: the head-sharded requests' rows
// in row order, the first kOprojRowsRt of them) take only head-sharded pages (class A); every other
// CTA (the CP4 requests' rows, the rows past the OPROJ set, the CTAs without a row) takes CP4 items
// (class B). An OPROJ item starts once its CTA's own row merged and then multiplies every request
// pair in turn, so every pair's chunks wait for the slowest OPROJ row; a class A range needs only
// this rank's QI records (no wait for the peers' Qi), so the OPROJ rows select, attend and merge
// first. The CP4 stream is HBM-bound, so it takes about as long on the class B CTAs alone.
constexpr int kOprojRowsRt =
    kWoTiles * 2 - (kGrid - kTokens); // kOprojRowCtas (static_assert below)
// Class A CTA: its OPROJ set position (= its rank among the class A CTAs), else -1.
__device__ __forceinline__ int cp4_class_a(int cta, uint32_t cp4) {
  if (cta >= kTokens || ((cp4 >> (cta / kRows)) & 1u))
    return -1;
  const int b = cta / kRows, pos = (b - __popc(cp4 & ((1u << b) - 1u))) * kRows + cta % kRows;
  return pos < kOprojRowsRt ? pos : -1;
}
constexpr int kCp4CapPages = 20; // kKiBufs + 2 kGroups (static_assert below)
__device__ __noinline__ void score_work(const int *kv, uint32_t cp4, int rank, int cta,
                                        ScoreWork *out) {
  int total = 0, requests = 0, fewest = 0x7fffffff;
  int hs_total = 0, hs_fewest = 0x7fffffff, cp4_total = 0;
  // (Once per CTA: the loops below stay rolled, which keeps this out-of-line function small.)
#pragma unroll 1
  for (int b = 0; b < kBatch; ++b) {
    const int n = score_items(kv, cp4, rank, b);
    total += n;
    requests += n > 0 ? 1 : 0;
    if (n > 0 && n < fewest)
      fewest = n;
    if ((cp4 >> b) & 1u) {
      cp4_total += n;
    } else if (n > 0) {
      hs_total += n;
      if (n < hs_fewest)
        hs_fewest = n;
    }
  }
  ScoreWork w{0, 0, {}};
  // The CP4 call split (classes A / B above): balanced cuts of the head-sharded pages over the
  // class A CTAs (in OPROJ set order) and of the CP4 items over the class B CTAs (in CTA order),
  // each concatenation in request order. Taken when a class A range meets at most two requests and
  // holds no more pages than a class B range; else the split below.
  if (cp4 != 0u && hs_total > 0 && cp4_total > 0) {
    const int hs_rows = kRows * (kBatch - __popc(cp4));
    // At most the largest share of the balanced split (its quarter ramp) per class B CTA, so the
    // CP4 stream keeps its bytes in flight; the OPROJ rows past na then take CP4 items too (the
    // last OPROJ rows: the last request pairs).
    const int even = (total + kGrid - 1) / kGrid, cap0 = even + score_ramp_pages(total, kRampCp4);
    // At most kCp4CapPages (the KI buffers plus two refill rounds): a page past them is refilled
    // only after the range's second product, one HBM round trip behind the peers' Qi on the CP4
    // request's chain.
    const int cap = cap0 < kCp4CapPages ? cap0 : kCp4CapPages;
    const int need_b = (cp4_total + cap - 1) / cap;
    int na = hs_rows < kOprojRowsRt ? hs_rows : kOprojRowsRt;
    if (na > kGrid - need_b)
      na = kGrid - need_b;
    const int nb = kGrid - na;
    const int share_a = na > 0 ? (hs_total + na - 1) / na : 0, share_b = (cp4_total + nb - 1) / nb;
    if (na > 0 && hs_fewest >= share_a + 2 && share_a <= share_b) {
      int pa = cp4_class_a(cta, cp4);
      if (pa >= na)
        pa = -1; // an OPROJ row past na (the cap above) takes CP4 items
      int lo, hi, c4;
      if (pa >= 0) {
        lo = int(uint32_t(pa) * uint32_t(hs_total) / uint32_t(na));
        hi = int(uint32_t(pa + 1) * uint32_t(hs_total) / uint32_t(na));
        c4 = 0;
      } else {
        // Class A CTAs below this one: the first na head-sharded rows (row order) below min(cta,
        // kTokens).
        const int c = cta < kTokens ? cta : kTokens, bc = c / kRows;
        int hs_below = (bc - __popc(cp4 & ((1u << bc) - 1u))) * kRows;
        if (bc < kBatch && !((cp4 >> bc) & 1u))
          hs_below += c % kRows;
        const int rb = cta - (hs_below < na ? hs_below : na);
        lo = int(uint32_t(rb) * uint32_t(cp4_total) / uint32_t(nb));
        hi = int(uint32_t(rb + 1) * uint32_t(cp4_total) / uint32_t(nb));
        c4 = 1;
      }
#pragma unroll 1
      for (int b = 0, base = 0; b < kBatch; ++b) {
        if (int((cp4 >> b) & 1u) != c4)
          continue;
        const int n = score_items(kv, cp4, rank, b);
        const int s0 = lo > base ? lo : base, s1 = hi < base + n ? hi : base + n;
        if (s0 < s1) { // constant indices: the work stays in registers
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
  }
  const int ramp = cp4 == 0u ? 1 : kRampCp4;
  // The balanced cuts (first page of CTA c: c total / kGrid minus the ramp R c (kGrid - c) / (kGrid
  // - 1), 0 at both ends, per-CTA share change -R .. +R, R = score_ramp_pages) and the range-length
  // bound, without start delays, in 32-bit arithmetic with constant divisors (every product stays
  // below 2^32 for total <= 16 x 8191 and cta <= kGrid), so no 64-bit division precedes work_ready.
  static_assert(int64_t(kGrid) * kBatch * kMaxPages < (int64_t(1) << 32), "32-bit cut products");
  const uint32_t ramp_r = uint32_t(score_ramp_pages(total, ramp));
  auto cut = [&](int c) {
    const uint32_t u = uint32_t(c);
    return int(u * uint32_t(total) / uint32_t(kGrid)) -
           int(ramp_r * u * (uint32_t(kGrid) - u) / uint32_t(kGrid - 1));
  };
  const int share_bound =
      int((uint32_t(total) + uint32_t(kGrid) - 1u) / uint32_t(kGrid)) + 1 +
      (ramp_r > 0u ? int(ramp_r) + 1 : 0); // an upper bound of the balanced ranges' length
  // Balanced ranges: every scored request exceeds a range by at least two pages, so a range meets
  // at most two.
  if (total > 0 && fewest >= share_bound + 2) {
    const int lo = cut(cta), hi = cut(cta + 1);
    // The concatenation: the head-sharded requests' pages first, in request order, then the CP4
    // requests' items (pass 1; none without CP4). The short requests' pages land on the front CTAs,
    // whose ramp shares are the smallest, so their records and TopK come first (their pairs reach
    // OPROJ and the mailbox first); a CP4 request's longer chain starts from the back CTAs' later
    // range ends.
#pragma unroll 1
    for (int i = 0, base = 0; i < 2 * kBatch; ++i) {
      const int b = i < kBatch ? i : i - kBatch;
      const int c4 = int((cp4 >> b) & 1u);
      if (c4 != (i < kBatch ? 0 : 1))
        continue;
      const int n = score_items(kv, cp4, rank, b);
      const int s0 = lo > base ? lo : base, s1 = hi < base + n ? hi : base + n;
      if (s0 < s1) { // constant indices: the work stays in registers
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
  const int64_t spare = kGrid - requests;
#pragma unroll 1
  for (int b = 0, base = 0, k = 0; b < kBatch && total > 0; ++b) {
    const int n = score_items(kv, cp4, rank, b);
    if (n == 0)
      continue;
    const int c0 = k + int(spare * base / total), c1 = k + 1 + int(spare * (base + n) / total);
    if (cta >= c0 && cta < c1) {
      const int j = cta - c0, m = c1 - c0;
      const int lo = block_cut(n, m, c0, j), hi = block_cut(n, m, c0, j + 1);
      if (lo < hi) {
        w.seg[0] = ScoreSeg{b, lo, hi - lo, 0, int((cp4 >> b) & 1u)};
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

// ---- TOPK + ATTN, row-centric: row r on CTA r (r < kTokens). The CTA selects the row's pages
// (TOPK, after its SCORE range), streams the 16 selected K / V pages through its ring (one split
// per page, four worker groups) and merges the 16 splits itself (no split records, no cross-CTA
// COMBINE) ----
__host__ __device__ constexpr bool is_row_cta(int cta) { return cta < kTokens; }
__host__ __device__ constexpr bool is_topk_cta(int cta) { return is_row_cta(cta); }
__host__ __device__ constexpr int topk_cta_row(int cta) { return cta; }
static_assert(kTokens <= kGrid, "one row per CTA");
static_assert(kIdxFinishBase >= kTokens,
              "the finisher CTAs are no row CTAs (a row CTA finishes its own Q heads)");

// ---- OPROJ: one item (Wo M tile of 128 channels, K half) per CTA of the OPROJ set; the two K
// splits of a tile (two consecutive CTAs of one cluster) exchange token halves and each reduces and
// publishes its half. The item's 8 K blocks land in the ring and move to tensor memory; its O image
// then fills the ring's region as two boxes of 4 blocks. The set: every CTA past the rows (kTokens
// .. kGrid - 1: no ATTN of their own, so their Wo blocks are in tensor memory once SCORE is done)
// and the first rows (0 .. kOprojRowCtas - 1), item index = OPROJ set position. With the SCORE
// share ramp the requests finish SCORE in request order, so the rows of the OPROJ set are the ones
// whose ATTN ends first: every OPROJ CTA has its Wo blocks in tensor memory before the last request
// pairs merge, and the rows that merge last (requests past kOprojRowCtas / kRows) have no OPROJ
// item, so after their merge only their pair's products and chunks remain (instead of the last
// rows' CTAs loading their Wo blocks and multiplying every pair after their own ATTN). Without a
// ramp (every row ends together) the set is equivalent to the last 96 CTAs. ----
constexpr int kOprojSplits = 2;
constexpr int kOprojBlocks = kAttnBlocks / kOprojSplits; // 8
constexpr int kOprojItems = kWoTiles * kOprojSplits;     // 96
constexpr int kOprojBoxes = kOprojBlocks / kXqBoxBlocks; // 2
constexpr int kOprojRowCtas =
    kOprojItems - (kGrid - kTokens); // 76 (16 requests) .. 52 (13 requests)
static_assert(kOprojBlocks == kOprojBoxes * kMaxItemBlocks, "OPROJ operands fit the PROJ ones");
static_assert(kOprojRowCtas >= 0 && kOprojRowCtas <= kTokens && kOprojRowCtas % kOprojSplits == 0 &&
                  kTokens % kOprojSplits == 0 && kGrid % kOprojSplits == 0,
              "the two K splits of a tile are consecutive CTAs of one cluster, both row CTAs or "
              "both CTAs without a row");
__host__ __device__ constexpr ProjItem oproj_item_at(int index) {
  return ProjItem{index / kOprojSplits, index % kOprojSplits, (index % kOprojSplits) * kOprojBlocks,
                  kOprojBlocks};
}
// The OPROJ set of a call with CP4 requests (cp4: bit b, ctl.cp4mask): a CP4 request's rows merge
// last (their TopK waits for the candidate exchange), and an OPROJ item on such a row would hold
// its Wo tile, and with it every pair's chunks of that tile, until the row's ATTN is done. The row
// CTAs are taken in row order with the head-sharded requests' rows ahead of the CP4 requests'
// (whole requests: 8 rows, so the two K splits of a tile stay one cluster, split = CTA parity), the
// first kOprojRowCtas of them; the CTAs past the rows as in the static set. -1: no item. cp4 == 0:
// the static set (item cta for the row CTAs below kOprojRowCtas, cta - kTokens + kOprojRowCtas past
// the rows). A function of this call's kv only (every CTA of every rank derives the same set).
__device__ __forceinline__ int oproj_index_rt(int cta, uint32_t cp4) {
  if (cta >= kTokens)
    return cta - kTokens + kOprojRowCtas;
  const int b = cta / kRows;
  const int below = __popc(cp4 & ((1u << b) - 1u));
  const int pos =
      (((cp4 >> b) & 1u) ? kBatch - __popc(cp4) + below : b - below) * kRows + cta % kRows;
  return pos < kOprojRowCtas ? pos : -1;
}
static_assert(kRows % kOprojSplits == 0, "a request's rows hold whole clusters");
static_assert(kOprojRowsRt == kOprojRowCtas,
              "the CP4 call split's class A CTAs are the OPROJ set's rows");

// ---- FINAL: one token per CTA on every CTA but the last kGrid - kTokens rows (kFinalSkip0 ..
// kTokens - 1: the rows that merge last under the SCORE share ramp, with no OPROJ item either);
// token = the CTA's position in that set, so the FINAL CTAs without an OPROJ item (which poll the
// mailbox from their merge on) stay kTokens - kOprojItems ----
constexpr int kFinalSkip0 = 2 * kTokens - kGrid; // 108 (16 requests) .. 60 (13 requests)
static_assert(kFinalSkip0 >= kOprojRowCtas && kFinalSkip0 <= kTokens,
              "the rows without FINAL have no OPROJ item");
__host__ __device__ constexpr bool is_final_cta(int cta) {
  return cta < kFinalSkip0 || cta >= kTokens;
}
__host__ __device__ constexpr int final_token_of(int cta) {
  return cta < kFinalSkip0 ? cta : cta - (kGrid - kTokens);
}
static_assert(final_token_of(kFinalSkip0 - 1) == kFinalSkip0 - 1 &&
                  final_token_of(kTokens) == kFinalSkip0 &&
                  final_token_of(kGrid - 1) == kTokens - 1,
              "the FINAL set serves every token once");

// ---- shared-memory page ring and scratch ---------------------------------------------------
constexpr int kRingSlots = 4;
constexpr uint32_t kRingBytes = kRingSlots * kSlotBytes; // 128 KB
static_assert(kQBlocks <= kRingSlots * kBlocksPerSlot, "a PROJ item's weights fit the ring");
static_assert(kOprojBlocks <= kRingSlots * kBlocksPerSlot, "an OPROJ item's weights fit the ring");
// Scratch: the PROJ activation image (K-major SW128, [block][token][128 B]) and its scale atoms.
constexpr uint32_t kActImage = 0;
constexpr uint32_t kActImageBytes = kMaxItemBlocks * kTokens * 128;
constexpr uint32_t kActScale = kActImageBytes;                             // [block][512 B]
constexpr uint32_t kWeightScale = kActScale + kMaxActAtoms * kSfAtomBytes; // [block][512 B]
constexpr uint32_t kProjScratchBytes = kWeightScale + kQBlocks * kSfAtomBytes;
// OPROJ's 8 O scale atoms start at kActScale (over PROJ's weight scale atoms, free by then).
static_assert(kActScale + kOprojBlocks * kSfAtomBytes <= kProjScratchBytes,
              "the O scale atoms fit");
// SCORE streams its KI pages through kKiBufs single-page buffers in the ring's region (free once
// PROJ released the slots), kKiBufsPerGroup per worker group (page k of the CTA's range -> group k
// % kGroups, buffer k % kKiBufs, refilled by its own group).
constexpr int kKiBufsPerGroup =
    3; // long ranges are HBM-bound: 12 pages in flight per CTA keep the stream at the floor
constexpr int kKiBufs = kGroups * kKiBufsPerGroup; // 12
static_assert(kCp4CapPages == kKiBufs + 2 * kGroups,
              "the CP4 class B cap: the first fill and two refill rounds");
static_assert(kKiBufs * kKiPageStride <= kRingBytes, "the KI buffers fit the ring's region");
static_assert(kKiBufs < kLongRangePages,
              "a range that fits the first fill is shorter than a long range");
static_assert(kKiPageStride % 1024 == 0, "the KI buffers keep the 128B-swizzle alignment");
// SCORE (after PROJ's region, so its page table can be staged at the entry): the segments' QI tiles
// [8 rows][128 B] K-major SW128, the range's physical KI pages, per-warp row maxima.
constexpr uint32_t kScoreN =
    8; // MMA N: the 8 QI rows (TS form, M = 128, N = 8: no zero-padded rows)
constexpr uint32_t kScoreNCp4 =
    kWorld * kScoreN; // CP4 segments: 8 rows x 4 index heads (row 8 h + r)
constexpr uint32_t kQiTile = kProjScratchBytes;
constexpr uint32_t kQiTileBytes = kScoreNCp4 * 128;
constexpr uint32_t kScorePages =
    kQiTile + kMaxScoreSegs * kQiTileBytes; // int [kMaxScorePagesPerCta]
// Per-warp row maxima: f32 [2 buffers][4 groups][4 column chunks (CP4: index heads)][4 warps][8
// rows].
constexpr uint32_t kScoreMaxima = (kScorePages + kMaxScorePagesPerCta * 4 + 15) / 16 * 16;
constexpr int kScoreChunks = kWorld;
constexpr uint32_t kScoreScratchEnd =
    kScoreMaxima + 2 * kGroups * kScoreChunks * kGroupWarps * kRows * 4;
// ATTN (after SCORE, from offset 0): 16 KB for the row's Q tile, merge state and softmax partials,
// then per worker group a V image (16 KB) and a P image (2 KB); then OPROJ's Wo scale atoms (loaded
// while ATTN runs, after its region) and 2 KB that FINAL's post-norm gammas (oproj::kFinalGamma,
// over the P images and the Wo scale atoms) run into.
constexpr uint32_t kAttnScratchBytes =
    16384 + 4 * (16384 + 2048) + kOprojBlocks * kSfAtomBytes + 2048;
constexpr uint32_t kScratchBytes = kAttnScratchBytes;
static_assert(kScoreScratchEnd <= kAttnScratchBytes,
              "SCORE's scratch (CP4 QI tiles and maxima) stays inside ATTN's");
constexpr uint32_t kDynamicSmem = kRingBytes + kScratchBytes;
constexpr uint32_t kDynamicSmemAlloc = kDynamicSmem + 1024; // slack to 1024-align the ring
static_assert(kDynamicSmemAlloc + 4096 <= 232448, "dynamic plus static shared memory fits");
static_assert(kActImageBytes % 1024 == 0, "every operand image keeps 1024-byte alignment");

// ---- tensor memory (one allocation of 512 columns per CTA) -------------------------------------
constexpr uint32_t kTmemCols = 512;
// PROJ / OPROJ: scale columns, then the item's accumulator (kTokens columns), issued by one thread
// over the item's K blocks in order (one FP32 accumulation chain).
// Scale columns: block b at 4 b (OPROJ: 8 blocks, the same 32 columns).
constexpr uint32_t kTmemProjSfa = 0; // weight scales, 4 columns per K128 block
constexpr uint32_t kTmemProjSfb = kTmemProjSfa + 4 * kQBlocks; // activation scales, the same
constexpr uint32_t kTmemProjAcc = kTmemProjSfb + 4 * kQBlocks; // the item's accumulator
constexpr uint32_t kTmemProjTile = 128;                        // the accumulator's columns
// A PROJ item's weight blocks 4..7 as A operands in tensor memory (block 4 + j at kTmemProjW + 32
// j, column c = K bytes 4c .. 4c + 3), moved there by tcgen05.cp once they land, so that ring slots
// 2..3 take the activation's box 1.
constexpr uint32_t kTmemProjW = 256;
static_assert(kTmemProjAcc + kTmemProjTile <= kTmemProjW &&
                  kTmemProjW + kXqBoxBlocks * 32 <= kTmemCols,
              "a PROJ item's upper weight blocks fit tensor memory after the accumulator");
static_assert(uint32_t(kXqBoxBlocks) * kTokens * 128 <= 2 * kSlotBytes,
              "box 1 fits ring slots 2..3");
static_assert(kTokens <= int(kTmemProjTile) && kTmemProjAcc + kTmemProjTile <= kTmemCols,
              "PROJ tensor memory fits");
static_assert(kOprojBlocks <= kQBlocks, "OPROJ scale columns fit PROJ's");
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
// A range with CP4 segments: accumulators of kScoreNCp4 columns (a CP4 page's four index heads; a
// head-sharded page of such a range uses the first kScoreN), then the operand slots: group g's
// stage s accumulator at 64 g + 32 s, operand at kTmemCp4A + 64 g + 32 s (every SCORE thread
// derives the range's layout from the range itself).
constexpr uint32_t kTmemCp4Acc = 0;
constexpr uint32_t kTmemCp4A = kTmemCp4Acc + kGroups * kScoreStages * kScoreNCp4; // 256
static_assert(kTmemCp4A + kGroups * kScoreStages * 32 <= kTmemCols && kScoreNCp4 == 32,
              "CP4 SCORE tensor memory fits");
// The SCORE tensor-memory layout of a range: operand base, accumulator base and the accumulator
// strides per group and per stage (columns).
struct ScoreTmem {
  uint32_t a, acc, acc_group, acc_stage;
};
__device__ __forceinline__ ScoreTmem score_tmem(bool cp4) {
  return cp4 ? ScoreTmem{kTmemCp4A, kTmemCp4Acc, 2 * kScoreNCp4, kScoreNCp4}
             : ScoreTmem{kTmemScoreA, kTmemScoreAcc, 2 * kScoreN, kScoreN};
}

// ---- arena (rank-private, zero-initialized once) ------------------------------
namespace arena {
constexpr size_t kLine = 128;
constexpr size_t kCounters = 0; // u64 counters, one per 128-byte line
constexpr int kCntKiReady = 1;
constexpr int kCntKvReady = 2;
constexpr int kCntXqReady = 7;
// PROJ partials of head slot h complete: one release arrival per K split of the head (6 per call).
constexpr int kCntPartReady0 = 8;
// A second copy of XqReady (14..16 requests): every NORM CTA releases both (one fence, two relaxed
// adds), the odd PROJ CTAs poll the second, so the line taking the NORM arrivals has half the
// pollers. 13 requests keep the single copy.
constexpr bool kTwoXqReadyCopies = kBatch != 13;
constexpr int kCntXqReady1 = 28;
static_assert(kCntPartReady0 + kHeadSlots <= kCntXqReady1 && kCntXqReady1 < 32,
              "the second XqReady line is free");
// The rows of request b merged (o_out / o_sf_out written): one release arrival per row CTA of the
// request (8 per call).
constexpr int kCntOReadyReq0 = 32;
// A second copy of every request's OReady counter: each row CTA releases both copies (one fence,
// two relaxed adds) and the OPROJ tiles of odd index poll the second, so every counter line has
// half the pollers while the merges' arrivals land on it.
constexpr int kCntOReadyReq1 = 48;
constexpr int kCounterLines = 64;
static_assert(kCntOReadyReq0 + kBatch <= kCntOReadyReq1 && kCntOReadyReq1 + kBatch <= kCounterLines,
              "the two OReady copies take one counter line per request each");
static_assert(kCntPartReady0 + kHeadSlots <= kCntOReadyReq0 &&
                  kCntOReadyReq0 + kBatch <= kCounterLines,
              "one counter line per head slot and per request");
constexpr size_t kEpochs = kCounters + kCounterLines * kLine; // u64 per CTA
// The NORM CTAs' MXFP8 activation [kTokens][6144] (E4M3, read by PROJ's TMA boxes).
constexpr size_t kXq = 32768;
static_assert(kEpochs + kGrid * 8 <= kXq && kXq % 128 == 0,
              "the activation follows the epoch words");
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
// The activation's UE8M0 scales as one 128x4 atom per K128 block (rows = tokens), written by the
// NORM CTAs and bulk-copied by PROJ next to the activation image (arena kXq, read by TMA).
constexpr size_t kXqAtoms = (kPartRec + kPartRecBytes + 127) / 128 * 128;
constexpr size_t kXqAtomsBytes = size_t(kHiddenBlocks) * kSfAtomBytes;
// The O image's UE8M0 scales once more per request pair, as the OPROJ B-scale atoms of the pair's
// 16 tokens: [pair] [head][512 B], token 16 q + i at byte 16 i + group (the 128x4 atom layout of
// rows 0..15), written by the merges.
constexpr size_t kOPairSf = (kXqAtoms + kXqAtomsBytes + 127) / 128 * 128;
constexpr size_t kOPairSfBytes = size_t(kReqPairs) * kHeads * kSfAtomBytes;
constexpr size_t kBytes = (kOPairSf + kOPairSfBytes + 4095) / 4096 * 4096;
} // namespace arena

} // namespace mega_attention_b13_16::MEGA_ATTENTION_NS

namespace mega_attention_b13_16::MEGA_ATTENTION_NS {
static_assert(kMaxScorePagesPerCta >=
                  (kBatch * (kMaxPages - 1) + kGrid - 1) / kGrid + 1 + kRampPages + 1,
              "the balanced SCORE ranges (with the long-range ramp) fit the page table staging");
} // namespace mega_attention_b13_16::MEGA_ATTENTION_NS
