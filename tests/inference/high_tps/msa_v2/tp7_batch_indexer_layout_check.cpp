// CPU invariants of the rank-0 multi-request indexer shape, policy and private-arena headers of
// one op root (the whole-range root idx/ or a segment copy idx_b<min>_<max>/, first on the include
// path). Built and run by test_tp7_batch_indexer_layout.py with the host C++ compiler; exits
// non-zero and prints the first failing check otherwise. Request counts and token counts are those
// of the root's range (segment.h); the sections a root's tables have are switched on by the test
// (TP7B_CHECK_*: classification, shape tables, PROJ claims, exit protocol, policy), the layout of
// the shared private arena always runs. The rules a segment copy changes are the test's per-root
// settings (TP7B_*, default: the whole-range root's): the compact select's upper bound, the rank
// select of short compact rows, the small requests, the absent quarter path, the SCORE unit
// widths and the NORM slice rule; the values come from the root's headers.
#include "indexer_batch_shape.cuh"
#include "segment.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace m3idxb;

#ifndef TP7B_CHECK_CLASSIFICATION
#define TP7B_CHECK_CLASSIFICATION 1
#endif
#ifndef TP7B_CHECK_SHAPE_TABLES
#define TP7B_CHECK_SHAPE_TABLES 1
#endif
#ifndef TP7B_CHECK_PROJ_CLAIMS
#define TP7B_CHECK_PROJ_CLAIMS 1
#endif
#ifndef TP7B_CHECK_EXIT
#define TP7B_CHECK_EXIT 1
#endif
#ifndef TP7B_CHECK_POLICY
#define TP7B_CHECK_POLICY 1
#endif
#ifndef TP7B_CHECK_NORM_SLICES
#define TP7B_CHECK_NORM_SLICES 1
#endif
// Rows of more blocks stream (the single-request rule: kIdxLongMinBlocks = 8192).
#ifndef TP7B_COMPACT_MAX_BLOCKS
#define TP7B_COMPACT_MAX_BLOCKS kIdxLongMinBlocks
#endif
// Compact rows of at most this many blocks take a rank select that reads no histogram (0: none).
#ifndef TP7B_RANK_SELECT_MAX_BLOCKS
#define TP7B_RANK_SELECT_MAX_BLOCKS 0
#endif
// 1: a scored request whose rows all have at most kSmallMaxBlocks blocks is one TOPK unit of
// kPathSmall (two units of kSmallUnitRows rows with TOPK groups) and counts no histogram.
#ifndef TP7B_SMALL_REQUESTS
#define TP7B_SMALL_REQUESTS 0
#endif
// 1: the root has no quarter path (one TOPK unit per token).
#ifndef TP7B_NO_QUARTER_PATH
#define TP7B_NO_QUARTER_PATH 0
#endif
// 1: rows of more than 128 and at most kSmallMaxBlocks blocks take the small path (kPathSmall).
#ifndef TP7B_SMALL_TOKEN_PATH
#define TP7B_SMALL_TOKEN_PATH 0
#endif
// 1: TOPK reads no SCORE histogram (the compact select counts the digits of its staged row).
#ifndef TP7B_TOPK_READS_NO_HIST
#define TP7B_TOPK_READS_NO_HIST 0
#endif
// 1: the SCORE units of a request with a streaming token are 128-key units of one page.
#ifndef TP7B_LONG_UNITS_128
#define TP7B_LONG_UNITS_128 1
#endif
// A SCORE unit width besides the powers of two (0: none).
#ifndef TP7B_SCORE_EXTRA_WIDTH
#define TP7B_SCORE_EXTRA_WIDTH 0
#endif
// 1: paired (small) and doubled (compact) TOPK units of two tokens, and fused calls without SCORE /
// TOPK tables (BatchShape::fused).
#ifndef TP7B_PAIRED_UNITS
#define TP7B_PAIRED_UNITS 0
#endif
// The SCORE unit widths: powers of two in [min, max] keys.
#ifndef TP7B_SCORE_MIN_WIDTH
#define TP7B_SCORE_MIN_WIDTH 32
#endif
#ifndef TP7B_SCORE_MAX_WIDTH
#define TP7B_SCORE_MAX_WIDTH 128
#endif
// NORM slices: 0 = B s >= kGrid or the widest slice 8 (s in 1, 2, 4, 7, 8); 1 = B s >= kGrid or
// the widest slice 7 (s in 1, 2, 4, 7); 2 = rule 0, or 14 / 28 slices while every item has its own
// CTA (B s <= kGrid); 3 = kNormHalves items per request and slice in one round of the grid
// (2 B s <= kGrid unless s = 1), the largest s of 7, 4, 2, 1.
#ifndef TP7B_NORM_RULE
#define TP7B_NORM_RULE 0
#endif
#if TP7B_NO_QUARTER_PATH
constexpr int kPathQuarter = -1; // never a token's path
static constexpr int token_units(int) { return 1; }
#endif

// The request counts of the root's instances (the whole-range root: 1 .. kMaxB).
using RootRange = m3batch::seg::ThisRange;
constexpr int kBLo = RootRange::kBMin, kBHi = RootRange::kBMax;
constexpr int kNLo = RootRange::kNMin, kNHi = RootRange::kNMax;

// Token counts of the root's range among `wanted`, plus both ends of the range.
[[maybe_unused]] static std::vector<int> token_counts(std::initializer_list<int> wanted) {
  std::set<int> out = {kNLo, kNHi};
  for (int n : wanted)
    if (n >= kNLo && n <= kNHi)
      out.insert(n);
  return std::vector<int>(out.begin(), out.end());
}
[[maybe_unused]] static int clamp_b(int b) { return std::min(std::max(b, kBLo), kBHi); }

static int g_failures = 0;
#define CHECK(cond, ...)                                                                           \
  do {                                                                                             \
    if (!(cond)) {                                                                                 \
      if (g_failures < 20) {                                                                       \
        std::fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #cond);                       \
        std::fprintf(stderr, __VA_ARGS__);                                                         \
        std::fprintf(stderr, "\n");                                                                \
      }                                                                                            \
      ++g_failures;                                                                                \
    }                                                                                              \
  } while (0)

#if TP7B_CHECK_CLASSIFICATION
// Rules restated from the single-request kernel (indexer_ia_idx_ops.cuh topk_publish and
// idx_long_rows, indexer_ia_m3_abi.h kIdxLongMinBlocks), independent of the batch headers.
static int single_request_path(int past, int t, bool extended_split) {
  const int C = (past + t + 1 + 15) / 16;
  if (C > TP7B_COMPACT_MAX_BLOCKS) // the single-request kernel: 8192
    return kPathStreaming;
  if (extended_split && C >= 4096)
    return kPathQuarter;
  if (C <= 128)
    return kPathTrivial;
#if TP7B_SMALL_TOKEN_PATH
  if (C <= kSmallMaxBlocks)
    return kPathSmall;
#endif
  return kPathCompact;
}
static bool single_request_long_rows(int past) { return (past + 16) / 16 > 8192; }

// The path of a token's TOPK unit: a small request's rows are one unit of kPathSmall.
static int unit_path(int past, int C, int n) {
#if TP7B_SMALL_REQUESTS
  if (request_small(past))
    return kPathSmall;
#endif
  (void)past;
  return token_path(C, n);
}
// TOPK reads the token's histogram rows: the radix select (topk_reads_hist), not the rank select of
// a short compact row.
static bool reads_hist(int C, int path) {
  const bool rank =
      TP7B_RANK_SELECT_MAX_BLOCKS > 0 && path == kPathCompact && C <= TP7B_RANK_SELECT_MAX_BLOCKS;
  return !TP7B_TOPK_READS_NO_HIST && topk_reads_hist(path) && !rank;
}

static std::vector<int> forced_pasts() {
  std::vector<int> v;
  for (int p = 0; p < 64; ++p)
    v.push_back(p);
  for (int p = 2025; p <= 2072; ++p)
    v.push_back(p);
  for (int p = 65500; p <= 65560; ++p)
    v.push_back(p);
  for (int p = 131040; p <= 131100; ++p)
    v.push_back(p);
  // the rank-select, small-request and compact-select bounds of the segment copies
  for (int lo : {4060, 8160, 262100})
    for (int p = lo; p <= lo + 60; ++p)
      v.push_back(p);
  for (int base : {4096, 65536, 131072, 524288, 1048576 - 8})
    for (int r : {7, 8, 15, 505, 511})
      v.push_back(std::max(0, base - 512 + r));
  return v;
}
#endif

static void check_layout() {
  using namespace priv;
  const size_t regions[] = {
      kHdrEpoch,      kHdrClaims,      kHdrTicketXq, kHdrTicketProj, kHdrTicketQ, kHdrTicketScore,
      kHdrTicketTok,  kHdrTicketOwner, kHdrStampX,   kHdrStampQ,     kHdrStampK,  kHdrStampS,
      kHdrStampOwner, kHdrStampTp,     kHdrReady,    kHdrPathWord,   kHdrBytes,   kTokImgCodes,
      kTokImgScales,  kQkRows,         kQImage,      kIds,           kIdLengths,  kCoarseHist,
      kFineHist,      kQuarterRec,     kQuarterXchg, kGroupMax};
  for (size_t i = 1; i < sizeof(regions) / sizeof(regions[0]); ++i)
    CHECK(regions[i - 1] <= regions[i], "region %zu starts before region %zu", i, i - 1);
  // sizes of the regions follow from their element counts
  CHECK(kHdrClaims >= kHdrEpoch + kGrid * 4, "epoch words");
  CHECK(kHdrTicketXq >= kHdrClaims + size_t(kMaxB + 1) * kClaimSetBytes, "claim sets");
  CHECK(kHdrTicketQ >= kHdrTicketProj + size_t(kTcTiles) * kTcMaxPasses * 4, "proj tickets");
  CHECK(kHdrTicketOwner >= kHdrTicketTok + kNCap * 4, "token tickets");
  CHECK(kHdrReady >= kHdrStampTp + size_t(kTcTiles) * kTcMaxPasses * 4, "proj stamps");
  CHECK(kHdrPathWord >= kHdrReady + size_t(kReadyEntries) * 4, "ready queue");
  CHECK(kHdrBytes >= kHdrPathWord + kNCap * 4, "path words");
  CHECK(kTokImgScales >= kTokImgCodes + kTokImgCodeBytes &&
            kQkRows >= kTokImgScales + kTokImgScaleBytes,
        "token image");
  CHECK(kQImage >= kQkRows + size_t(kNCap) * kQkRowBytes, "qk rows");
  CHECK(kIds >= kQImage + size_t(kMaxB) * kQImageBytes, "Q images");
  CHECK(kFineHist >= kCoarseHist + size_t(kNCap) * kCoarseBins * 4, "coarse rows");
  CHECK(kQuarterRec >= kFineHist + size_t(kNCap) * kFineCompactBins * 4, "fine rows");
  CHECK(kGroupMax >= kQuarterXchg + 2 * kQuarterXchgPassBytes, "quarter exchange");
  CHECK(proj_partial_bytes(kProjSplitsMax) == m3ia::kProjPartialScratchBytes &&
            proj_partial_index(1, 0) == size_t(kNCap) * kIdxRows,
        "proj partial scratch");
  CHECK(kTokImgCodes % 1024 == 0 && kTokImgScales % 1024 == 0 && kGroupMax % 1024 == 0,
        "bulk-copy alignment of the token image and the group-maximum rows");
  for (int t = 0; t < kTcTiles; ++t)
    for (int p = 0; p < kTcMaxPasses; ++p)
      CHECK(ticket_proj_off(t, p) < kHdrTicketQ, "proj ticket in range");
  for (int B = 0; B <= kMaxB; ++B)
    for (int w = 0; w < kClaimWords; ++w)
      CHECK(claim_off(B, w) % kLine == 0 && claim_off(B, w) < kHdrTicketXq, "claim word line");
  // plan-dependent tail
  const int contexts[] = {8, 4088, 131072, 1048576};
  for (int ctx : contexts) {
    const PrivLayout l = priv_layout(ctx, int64_t(64) << 20);
    CHECK(l.sum_stride == m3batch::group_stride(ctx), "sum stride for %d", ctx);
    CHECK(l.keys >= l.group_max + size_t(kNCap) * size_t(l.sum_stride) * 4, "group max rows");
    CHECK(l.bytes >= l.keys + size_t(l.index_key_capacity) * 4 && l.bytes % 4096 == 0,
          "arena bytes");
    // every request's group-max row fits the plan pitch
    for (int past : {0, ctx / 2, ctx})
      CHECK(m3batch::group_stride(past) <= l.sum_stride, "request group-max row fits");
  }
  // fixed part at the full shape: 27.2 MiB of rows, histograms and exchange (the PROJ partials
  // live in the plan's shared scratch)
  const PrivLayout full = priv_layout(1 << 20, 0);
  CHECK(full.bytes > (size_t(24) << 20) && full.bytes < (size_t(32) << 20), "fixed bytes %zu",
        full.bytes);
  std::printf("layout: fixed bytes at 1M context = %.2f MB, header = %.1f KB\n",
              double(full.bytes) / (1 << 20), double(kHdrBytes) / 1024);
}

#if TP7B_CHECK_CLASSIFICATION
static void check_classification() {
  for (int past : forced_pasts()) {
    bool any_counted = false;
    for (int t = 0; t < kTokensPerRequest; ++t) {
      const int C = token_blocks(past, t);
      CHECK(C == (past + t) / 16 + 1, "C of past %d token %d", past, t);
      for (int n : token_counts({16, 64, 512})) {
#if TP7B_NO_QUARTER_PATH
        const bool split = false;
#else
        const bool split = policy::topk_split(n, C) > 1;
#endif
        const int got = token_path(C, n);
        const int want = single_request_path(past, t, split);
        CHECK(got == want, "path past %d t %d N %d: %d vs %d", past, t, n, got, want);
        CHECK(!split || (C >= kTopkSplitMinBlocks && C <= kIdxLongMinBlocks && n <= 16),
              "split range");
        // reads are covered by writes (histogram rows counted, group maxima written), on the path
        // of the token's TOPK unit
        const int unit = unit_path(past, C, n);
        if (reads_hist(C, unit))
          CHECK(score_writes_hist(past, t), "hist read without write past %d t %d", past, t);
        if (topk_reads_group_max(unit))
          CHECK(score_writes_group_max(past), "gmax read without write past %d", past);
        CHECK(topk_clears_hist(past, t) == score_writes_hist(past, t), "hist clear");
        CHECK(topk_clears_group_max(past) == score_writes_group_max(past), "gmax clear");
        // a trivial token neither reads nor is counted
        if (got == kPathTrivial)
          CHECK(!score_writes_hist(past, t), "trivial token counted past %d t %d", past, t);
      }
      any_counted = any_counted || token_counted(C);
    }
    CHECK(request_long(past) == single_request_long_rows(past), "long rows past %d", past);
    // some row streams: C(t = 7) = (past + 7) / 16 + 1 above the compact bound
    CHECK(request_any_long(past) == (past >= 16 * TP7B_COMPACT_MAX_BLOCKS - 7), "any_long past %d",
          past);
    CHECK(request_long(past) == (past >= 131072), "long past %d", past);
    CHECK(request_scored(past) == (past > kTrivialMaxPast), "scored past %d", past);
    CHECK(request_score_units(past, 128) == 0 || request_scored(past), "U_b = 0 rule");
    if (token_path(token_blocks(past, 0), kNHi) == kPathStreaming) // every row streams
      CHECK(!any_counted, "long request counts no histogram");
  }
}
#endif

#if TP7B_CHECK_SHAPE_TABLES
// Deterministic request tables.
static std::vector<int32_t> make_words(const std::vector<int> &past) {
  std::vector<int32_t> w(m3batch::kRequestTableWords, 0);
  w[m3batch::kWordNTokens] = int32_t(past.size()) * kTokensPerRequest;
  w[m3batch::kWordNRequests] = int32_t(past.size());
  for (size_t b = 0; b < past.size(); ++b) {
    w[m3batch::kWordPast + b] = past[b];
    w[m3batch::kWordReqId + b] = int32_t(1000 + 7 * b);
  }
  return w;
}

static std::vector<int> random_pasts(std::mt19937 &rng, int B, int mode) {
  std::vector<int> v(B);
  for (int b = 0; b < B; ++b) {
    switch (mode) {
    case 0:
      v[b] = 4096 - 8 - int(rng() % 512);
      break;
    case 1:
      v[b] = int(rng() % 4096);
      break;
    case 2:
      v[b] = (b == 0) ? (1 << 20) - 8 - int(rng() % 512) : 4096 - 8 - int(rng() % 512);
      break;
    case 3:
      v[b] = 131065 + int(rng() % 16);
      break;
    default:
      v[b] = 2033 + int(rng() % 15);
      break;
    }
  }
  return v;
}

static void check_shape_tables(std::mt19937 &rng) {
  for (int B = kBLo; B <= kBHi; ++B) {
    for (int mode = 0; mode < 5; ++mode) {
      const std::vector<int> past = random_pasts(rng, B, mode);
      const std::vector<int32_t> words = make_words(past);
      BatchShape s{};
      batch_shape_fill(s, words.data(), kGrid);
      CHECK(s.n_requests == B && s.n_tokens == 8 * B, "shape counts");
      CHECK((s.score_width >= TP7B_SCORE_MIN_WIDTH && s.score_width <= TP7B_SCORE_MAX_WIDTH &&
             (s.score_width & (s.score_width - 1)) == 0) ||
                (TP7B_SCORE_EXTRA_WIDTH > 0 && s.score_width == TP7B_SCORE_EXTRA_WIDTH),
            "width %d", s.score_width);
      bool fused = false; // a fused call: no SCORE or TOPK table
#if TP7B_PAIRED_UNITS
      bool want_fused = policy::kFusedUnits && (policy::kFusedPairs || !fused_pair(s.n_tokens));
      for (int b = 0; b < B; ++b)
        want_fused = want_fused && request_fused(past[b], s.n_tokens);
      fused = s.fused != 0;
      CHECK(fused == want_fused && (!fused || (s.score_units == 0 && s.topk_units == 0)),
            "fused call B %d", B);
#endif
      // LPT: a permutation in (units desc, slot asc)
      std::vector<int> seen(B, 0);
      for (int i = 0; i < B; ++i)
        seen[s.lpt[i]]++;
      for (int b = 0; b < B; ++b)
        CHECK(seen[b] == 1, "lpt permutation B %d", B);
      for (int i = 1; i < B; ++i) {
        const int a = s.lpt[i - 1], c = s.lpt[i];
        const int ua = request_score_units(past[a], s.score_width);
        const int uc = request_score_units(past[c], s.score_width);
        CHECK(ua > uc || (ua == uc && a < c), "lpt order B %d", B);
      }
      // SCORE units cover each request's key range exactly once; a unit lies in the pages of 128
      // keys from its first key's page (two pages for a 256-key unit)
      std::vector<std::vector<int>> cover(B);
      for (int b = 0; b < B; ++b)
        cover[b].assign(request_score_keys(past[b]), 0);
      for (int u = 0; u < s.score_units; ++u) {
        const ScoreUnit su = score_unit_decode(s, u);
        CHECK(su.request >= 0 && su.request < B && request_scored(past[su.request]), "unit req");
        const int width = request_score_width(past[su.request], s.score_width);
        CHECK(su.key_begin < su.key_end && su.key_begin / 128 == su.page &&
                  (su.key_end - 1) / 128 < su.page + (width + 127) / 128,
              "unit within its pages");
        for (int k = su.key_begin; k < su.key_end; ++k)
          cover[su.request][k]++;
        if (TP7B_LONG_UNITS_128 && request_any_long(past[su.request]))
          CHECK(su.key_end - su.key_begin <= 128 && su.key_begin % 128 == 0, "long width");
      }
      for (int b = 0; b < B; ++b) {
        const int want = request_scored(past[b]) && !fused ? 1 : 0;
        for (size_t k = 0; k < cover[b].size(); ++k)
          CHECK(cover[b][k] == want, "score key %zu of request %d covered %d", k, b, cover[b][k]);
      }
      // TOPK units: every token has token_units(path) units, long tokens first per request
      std::vector<int> tok_units(8 * B, 0);
      int last_req = -1;
      bool seen_short = false;
      for (int u = 0; u < s.topk_units; ++u) {
        const TopkUnit tu = topk_unit_decode(s, u);
        CHECK(tu.token >= 0 && tu.token / 8 == tu.request, "topk unit decode");
        if (tu.token < 0)
          continue;
        if (tu.request != last_req) {
          last_req = tu.request;
          seen_short = false;
        }
        if (tu.path != kPathStreaming)
          seen_short = true;
        else
          CHECK(!seen_short, "long tokens first within request %d", tu.request);
        int rows = 1; // the request's rows the unit selects, from tu.token
#if TP7B_PAIRED_UNITS
        const bool any_streaming = s.any_streaming != 0;
        const bool paired = request_topk_paired(past[tu.request], s.n_tokens, any_streaming);
        const bool doubled = request_topk_doubled(past[tu.request], s.n_tokens, any_streaming);
        CHECK(any_streaming == std::any_of(past.begin(), past.end(), request_any_long),
              "streaming flag B %d", B);
        if (paired || doubled) {
          rows = 2;
          CHECK(tu.token % 2 == 0 && tu.split == (paired ? 1 : 2) &&
                    tu.path == (paired ? kPathSmall : kPathCompact),
                "paired / doubled unit of request %d", tu.request);
        }
#endif
#if TP7B_SMALL_REQUESTS
        if (tu.path == kPathSmall) {
          rows = s.topk_group ? kSmallUnitRows : kTokensPerRequest;
          CHECK(request_small(past[tu.request]) && tu.token % kTokensPerRequest == rows * tu.split,
                "small unit rows of request %d", tu.request);
        }
#endif
        if (rows == 1)
          CHECK(tu.split == tok_units[tu.token], "splits in order");
        for (int r = 0; r < rows; ++r)
          tok_units[tu.token + r]++;
      }
      for (int n = 0; n < 8 * B && !fused; ++n) {
        const int path = token_path(token_blocks(past[n / 8], n % 8), s.n_tokens);
        int want = token_units(path);
#if TP7B_SMALL_REQUESTS
        if (request_small(past[n / 8]))
          want = 1; // one unit selects the row
#endif
        CHECK(tok_units[n] == want, "token %d units", n);
      }
      // key rows: prefix in slot order, stride a multiple of 8 covering the request's blocks
      for (int b = 0; b < B; ++b) {
        const int64_t stride = (s.key_prefix[b + 1] - s.key_prefix[b]) / 8;
        CHECK(stride % 8 == 0 && stride >= m3batch::blocks_of(past[b]), "key stride");
      }
      const int max_past = *std::max_element(past.begin(), past.end());
      const PrivLayout l = priv_layout(max_past, s.key_words);
      CHECK(batch_shape_fits(s, l), "fits its own capacity (max past = max_context)");
      CHECK(!batch_shape_fits(s, priv_layout(max_past, s.key_words - 1)), "key capacity");
      CHECK(!batch_shape_fits(s, priv_layout(max_past - 1, s.key_words)), "context capacity");
    }
  }
}
#endif

// PROJ claim protocol under a random interleaving of workers: every unit exactly once, the units
// of a tile cover its 28 pages exactly once, every (tile, pass) ticket filled by exactly S splits
// with one last arrival.
#if TP7B_CHECK_PROJ_CLAIMS
static void check_proj_claims(std::mt19937 &rng) {
  for (int workers : {148, 147, 136, 68, 17, 1}) {
    for (int splits = 1; splits <= 8; ++splits) {
      for (int N : token_counts({8, 64, 128, 136, 512})) {
        const int units = proj_units(splits), base = proj_claim_base(workers, splits);
        const int passes = proj_passes(N);
        std::vector<int> done(units, 0), pages(kTcTiles * kTcPagesK, 0);
        std::vector<int> ticket(kTcTiles * passes, 0), last(kTcTiles * passes, 0);
        uint32_t claim = 0;
        std::vector<int> cur(workers);
        for (int w = 0; w < workers; ++w)
          cur[w] = proj_static_unit(w, workers, splits);
        std::vector<int> live;
        for (int w = 0; w < workers; ++w)
          live.push_back(w);
        while (!live.empty()) {
          const size_t pick = rng() % live.size();
          const int w = live[pick];
          int u = cur[w];
          if (u < 0) // no static unit: first claim
            u = base + int(claim++);
          if (u >= units) {
            live.erase(live.begin() + long(pick));
            continue;
          }
          done[u]++;
          const ProjUnit pu = proj_unit_decode(u, splits);
          CHECK(pu.npages >= 1 && pu.page0 + pu.npages <= kTcPagesK, "unit pages");
          for (int p = pu.page0; p < pu.page0 + pu.npages; ++p)
            pages[pu.tile * kTcPagesK + p]++;
          for (int p = 0; p < passes; ++p) {
            const int k = pu.tile * passes + p;
            if (++ticket[k] == splits) {
              last[k]++;
              ticket[k] = 0; // the last arrival resets the ticket
            }
          }
          cur[w] = base + int(claim++);
        }
        for (int u = 0; u < units; ++u)
          CHECK(done[u] == 1, "unit %d done %d (workers %d splits %d)", u, done[u], workers,
                splits);
        for (int v : pages)
          CHECK(v == 1, "page coverage (splits %d)", splits);
        for (int k = 0; k < kTcTiles * passes; ++k)
          CHECK(last[k] == 1 && ticket[k] == 0, "ticket %d (workers %d splits %d)", k, workers,
                splits);
      }
    }
  }
}
#endif

#if TP7B_CHECK_EXIT
// Exit protocol on one slot over a sequence of calls with varying B (each B clamped into the root's
// range), and the use-count rule.
static void check_exit_and_epochs(std::mt19937 &rng) {
  std::vector<std::vector<int>> sequences = {{2, 40, 5, 64, 2},     {8, 2, 2, 8},
                                             {64, 16, 16, 64},      {1, 5, 1, 40, 2},
                                             {kBLo, kBHi, kBLo, kBHi}, {kBHi, kBLo, kBLo, kBHi}};
  for (auto &seq : sequences)
    for (int &b : seq)
      b = clamp_b(b);
  for (const auto &seq : sequences) {
    std::vector<uint32_t> words(priv::kHdrTicketXq / 4, 0);
    std::vector<uint32_t> epoch_attn(kGrid, 0), epoch_moe(kGrid, 0);
    std::vector<std::vector<uint32_t>> use_ia(kMaxB + 1, std::vector<uint32_t>(kGrid, 0));
    std::vector<std::vector<uint32_t>> use_moe(kMaxB + 1, std::vector<uint32_t>(kGrid, 0));
    std::vector<int> occurrences(kMaxB + 1, 0);
    for (int B : seq) {
      occurrences[B]++;
      uint32_t *set = words.data() + claim_off(B, 0) / 4;
#if TP7B_CHECK_PROJ_CLAIMS
      // claims of the call
      const int units = proj_units();
      uint32_t *proj = set + priv::kClaimProj * 32;
      CHECK(*proj == 0, "claim word starts at zero for B %d", B);
      for (int i = proj_claim_base(); i < units + kGrid; ++i)
        imb_atom_add(proj, 1u);
#endif
      std::vector<int> order(kGrid);
      for (int c = 0; c < kGrid; ++c)
        order[c] = c;
      std::shuffle(order.begin(), order.end(), rng);
      int resets = 0;
      for (int c : order) {
        const ReceiveEpochs e =
            advance_receive_epochs(&epoch_attn[c], &use_ia[B][c], &use_moe[B][c], &epoch_moe[c]);
        CHECK(e.use_b == uint32_t(occurrences[B]), "use count of B %d", B);
        resets += int(cta_exit(set, priv::kLine / 4));
      }
      CHECK(resets == 1, "one reset per call");
      for (int w = 0; w < priv::kClaimWords; ++w)
        CHECK(set[w * 32] == 0, "claim word %d reset", w);
    }
    for (int B = 1; B <= kMaxB; ++B)
      for (int c = 0; c < kGrid; ++c)
        CHECK(use_ia[B][c] == uint32_t(occurrences[B]) && use_moe[B][c] == use_ia[B][c],
              "final use count B %d", B);
    for (int c = 0; c < kGrid; ++c)
      CHECK(epoch_attn[c] == seq.size() && epoch_moe[c] == epoch_attn[c], "epochs");
  }
}
#endif

#if TP7B_CHECK_POLICY
static void check_policy() {
  for (int B = kBLo; B <= kBHi; ++B)
    for (int64_t cs : {int64_t(8), int64_t(1) << 19, int64_t(1) << 21, int64_t(1) << 26}) {
      const int k = policy::late_ctas(B, cs);
      CHECK(k >= 1 && k <= policy::kLateMax, "late CTAs %d", k);
    }
#if TP7B_CHECK_NORM_SLICES
  for (int n = kNLo; n <= kNHi; n += 8) {
    const int s = policy::norm_slices(n), B = n / 8;
#if TP7B_NORM_RULE == 3
    // kNormHalves items per request and slice: one round of the grid, the largest slice count
    constexpr int halves = policy::kNormHalves;
    CHECK((s == 1 || s == 2 || s == 4 || s == 7) && (kH / 32 / s) % (4 * halves) == 0,
          "norm slices: whole four-group passes of each half");
    const int wider = s == 1 ? 2 : s == 2 ? 4 : s == 4 ? 7 : 0;
    CHECK((halves * B * s <= kGrid || s == 1) && (wider == 0 || halves * B * wider > kGrid),
          "norm items in one round of the grid (B=%d s=%d)", B, s);
#else
    const bool cover = s == 1 || s == 2 || s == 4 || s == 7 || (TP7B_NORM_RULE != 1 && s == 8);
    const bool own_cta = TP7B_NORM_RULE == 2 && (s == 14 || s == 28) && B * s <= kGrid;
    CHECK((cover || own_cta) && (kH / 32 / s) % 4 == 0, "norm slices: whole four-group passes");
    const int widest = TP7B_NORM_RULE == 1 ? 7 : 8;
    CHECK(own_cta || B * s >= kGrid || s == widest, "norm items cover the grid (B=%d s=%d)", B, s);
#endif
  }
#endif
}
#endif

int main() {
  [[maybe_unused]] std::mt19937 rng(7919u);
  check_layout();
#if TP7B_CHECK_CLASSIFICATION
  check_classification();
#endif
#if TP7B_CHECK_SHAPE_TABLES
  check_shape_tables(rng);
#endif
#if TP7B_CHECK_PROJ_CLAIMS
  check_proj_claims(rng);
#endif
#if TP7B_CHECK_EXIT
  check_exit_and_epochs(rng);
#endif
#if TP7B_CHECK_POLICY
  check_policy();
#endif
  if (g_failures) {
    std::fprintf(stderr, "%d failures\n", g_failures);
    return 1;
  }
  std::printf("tp7 batch indexer layout: all checks passed (B %d .. %d)\n", kBLo, kBHi);
  return 0;
}
