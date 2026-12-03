#pragma once
// Rank-0 multi-request indexer: everything derived from the request table (per-request score
// geometry, token paths, LPT order, PROJ items, SCORE / TOPK units, owner items) and the claim /
// exit protocol. Every CTA derives the same values at entry from the same words; nothing here is
// written by the host besides the request table. Host-includable for the CPU tests.
#include "indexer_batch_policy.h"
#include "moe_m3_abi.h"

namespace m3idxb {

__host__ __device__ constexpr int imin(int a, int b) { return a < b ? a : b; }
__host__ __device__ constexpr int imax(int a, int b) { return a > b ? a : b; }
__host__ __device__ constexpr int ceil_div(int a, int b) { return (a + b - 1) / b; }

// ---------------------------------------------------------------------------------------------
// Token and request classification (C_t = blocks visible to token t = (past + t) / 16 + 1).
// The compact select stages a whole row in shared memory (the TOPK key area holds 16384 keys), so
// rows up to kCompactMaxBlocks take it; longer rows stream over SCORE's group maxima. Rows of at
// most kSmallMaxBlocks (one key per consumer thread) take the small select: the threshold key by
// block counts, no histogram (SCORE counts none for them).
constexpr int kCompactMaxBlocks = 16384;
constexpr int kSmallMaxBlocks = kConsumerThreads;
static_assert(kCompactMaxBlocks >= kIdxLongMinBlocks,
              "the compact select covers every row below the long-row threshold kIdxLongMinBlocks");
static_assert(kSmallMaxBlocks > kTrivialMaxBlocks && kSmallMaxBlocks == 256,
              "a small row: one key per consumer thread");
// No quarter path: the quarter TOPK split of the single-request stack and of the whole-range root
// (four units per row of 4096 .. 8192 blocks) applies only to calls of at most 16 tokens, and this
// segment's calls have N >= 136 (indexer_batch_policy.h static_assert).
enum TokenPath : int {
  kPathTrivial = 0,   // C <= 128: ids are 0 .. C - 1, no SCORE input
  kPathCompact = 1,   // 256 < C <= 16384, one unit: compact two-level radix select
  kPathStreaming = 3, // C > 16384: streaming long-history select over the group maxima
  kPathSmall = 4,     // 128 < C <= 256, one unit: the rank select of one key per thread
};

__host__ __device__ constexpr int token_blocks(int past, int t) {
  return m3batch::row_blocks(past, t);
}
__host__ __device__ constexpr int token_path(int blocks, int /*n_tokens*/) {
  return blocks > kCompactMaxBlocks   ? kPathStreaming
         : blocks > kSmallMaxBlocks   ? kPathCompact
         : blocks > kTrivialMaxBlocks ? kPathSmall
                                      : kPathTrivial;
}
// SCORE counts no histogram row: the compact TOPK counts the fine digits of its staged row itself
// (indexer_batch_topk.cuh topk_pass12_compact), so no token is counted and no row is cleared.
__host__ __device__ constexpr bool token_counted(int /*blocks*/) { return false; }
// Some token of the request streams: SCORE writes the group maxima of all eight rows (any unit
// width: the key-major readout combines a group's two warp quarters).
__host__ __device__ constexpr bool request_any_long(int past) {
  return token_blocks(past, kTokensPerRequest - 1) > kCompactMaxBlocks;
}
// Every token's row is longer than kIdxLongMinBlocks (m3batch::is_long); not a path rule here (the
// streaming path starts above kCompactMaxBlocks) and no kernel code reads it.
__host__ __device__ constexpr bool request_long(int past) { return m3batch::is_long(past); }
// Every token takes the streaming select (token 0's row is the shortest).
__host__ __device__ constexpr bool request_all_streaming(int past) {
  return token_blocks(past, 0) > kCompactMaxBlocks;
}
// Some token needs SCORE input.
__host__ __device__ constexpr bool request_scored(int past) {
  return token_blocks(past, kTokensPerRequest - 1) > kTrivialMaxBlocks;
}
__host__ __device__ constexpr int request_score_keys(int past) {
  return kIdxCentroids * m3batch::blocks_of(past);
}
// Every request of a call has the call's unit width (streaming requests included).
__host__ __device__ constexpr int request_score_width(int /*past*/, int call_width) {
  return call_width;
}
__host__ __device__ constexpr int request_score_units(int past, int call_width) {
  return request_scored(past)
             ? ceil_div(request_score_keys(past), request_score_width(past, call_width))
             : 0;
}

// ---------------------------------------------------------------------------------------------
// Per-call shape. Every CTA fills it from the request table at entry (device: in op scratch).
struct BatchShape {
  int n_tokens, n_requests;
  int score_width;     // SCORE unit width of every request of the call (streaming included)
  int any_streaming;   // 1: some request has a streaming token (C > kCompactMaxBlocks)
  int score_units;     // total SCORE units
  int topk_units;      // total TOPK units
  int64_t key_words;   // total u32 key-row words (all tokens)
  int64_t context_sum; // sum over requests of past_b + 8
  int past[kMaxB];
  int rid[kMaxB];
  int lpt[kMaxB];                // request at LPT position i: (SCORE units desc, slot asc)
  int unit_prefix[kMaxB + 1];    // SCORE unit prefix in LPT order
  int topk_prefix[kMaxB + 1];    // TOPK unit prefix in LPT order
  int64_t key_prefix[kMaxB + 1]; // key-row word prefix in slot order
  // the call's designated streaming request (indexer_batch_policy.h kStreamDesignatedCtas): the one
  // request with a streaming token, when every token of it streams, the call claims its TOPK units
  // from the ready queue (topk_units > kGrid) and policy::score_delegated gives the same answer
  // for kGrid and kGrid - kStreamDesignatedCtas workers; -1: none. It selects only the
  // designated CTAs' role (no SCORE unit, the streaming select's dry pass); its TOPK units are
  // queued and claimed like every other request's.
  int stream_req;
  // 1: a fused call (call_fused: policy::kFusedUnits, request_fused for every request)
  int fused;
};
// The designated streaming request of a call from the masks of its requests with a streaming
// token (any) and of those whose every token streams (all).
__host__ __device__ inline int stream_request_of(uint32_t any, uint32_t all, int B, int topk_units,
                                                 int score_units) {
  const bool one = any != 0u && (any & (any - 1u)) == 0u;
  // the SCORE accounting is the same for the grid and for the CTAs sharing the table (the
  // loader's and the accountant's tests agree: indexer_batch_score.cuh score_produce /
  // score_account)
  const bool same_acct =
      policy::score_delegated(B, score_units, kGrid) ==
      policy::score_delegated(B, score_units, kGrid - policy::kStreamDesignatedCtas);
  if (!one || all != any || topk_units <= kGrid || !same_acct)
    return -1;
  int b = 0;
  while (((any >> b) & 1u) == 0u)
    ++b;
  return b;
}
// TOPK units claimed from the ready queue: every TOPK unit of a queue call (the designated
// streaming request's units are queued as well).
__host__ __device__ inline int topk_queue_units(const BatchShape &s) { return s.topk_units; }

__host__ __device__ inline int call_score_width(const int *past, int B, int workers) {
  bool any_long = false;
  for (int b = 0; b < B; ++b)
    any_long = any_long || request_any_long(past[b]);
  int width = 32;
  {
    int units3 = 0;
    for (int b = 0; b < B; ++b)
      units3 += request_score_units(past[b], policy::kScore3Width);
    if (policy::score_width3_ok(B, units3, workers, any_long))
      return policy::kScore3Width;
  }
  for (int w = policy::kScoreMaxWidth; w >= 32; w >>= 1) {
    int units = 0;
    for (int b = 0; b < B; ++b)
      units += request_score_units(past[b], w);
    if (policy::score_width_ok(w, units, workers, any_long)) {
      width = w;
      break;
    }
  }
  return width;
}

// LPT rank of request b: the number of requests before it in (units desc, slot asc). The scalar
// fill uses it; the warp fill computes the same ranks with one request per lane.
__host__ __device__ inline int lpt_rank(const int *units, int B, int b) {
  int rank = 0;
  for (int j = 0; j < B; ++j)
    rank += int(units[j] > units[b] || (units[j] == units[b] && j < b));
  return rank;
}

// One TOPK unit per token (no quarter split), except paired small units: in a call whose token
// units would exceed one round of the grid (N = 8 B > kGrid, B >= 19) and that has no streaming
// request (whose streaming units, not the small ones, end such a call's TOPK), a request whose
// eight tokens all take the small select (C grows with t: tokens 0 and 7 decide) runs four units
// of two tokens (indexer_batch_topk.cuh topk_pair_run: one token per half of the consumer warps),
// so the call's TOPK takes fewer rounds; every other request keeps one unit per token. The entry's
// shape fill runs no per-token loop for it (run once per call, cold: instruction fetch, not
// arithmetic, bounds that code).
__host__ __device__ constexpr bool topk_pair_call(int n_tokens, bool any_streaming) {
  return n_tokens > kGrid && !any_streaming;
}
__host__ __device__ constexpr bool request_topk_paired(int past, int n_tokens, bool any_streaming) {
  return topk_pair_call(n_tokens, any_streaming) &&
         token_path(token_blocks(past, 0), n_tokens) == kPathSmall &&
         token_path(token_blocks(past, kTokensPerRequest - 1), n_tokens) == kPathSmall;
}
// Doubled compact units: in the same calls (N > kGrid, no streaming request), a request whose eight
// tokens all take the compact select runs four units of two tokens on the whole CTA, one token
// after the other (indexer_batch_topk.cuh topk_double_run: the second token's row is copied into
// the SCORE ring region while the first token is selected), so the call's compact tokens take one
// round of the grid instead of two (N = 8 B <= 2 kGrid for every B of the segment).
__host__ __device__ constexpr bool request_topk_doubled(int past, int n_tokens,
                                                        bool any_streaming) {
  return topk_pair_call(n_tokens, any_streaming) &&
         token_path(token_blocks(past, 0), n_tokens) == kPathCompact &&
         token_path(token_blocks(past, kTokensPerRequest - 1), n_tokens) == kPathCompact;
}
static_assert(kTokensPerRequest % 2 == 0, "paired and doubled units take two tokens each");
static_assert(2 * kGrid >= kTokensPerRequest * m3batch::seg::ThisRange::kBMax,
              "two tokens per unit: every call of the segment's TOPK units fit one round");
static_assert(!topk_pair_call(kGrid + 8, true),
              "a call with a streaming request pairs or doubles no units: a streaming request has "
              "one TOPK unit per token (topk_queue_units)");
__host__ __device__ inline int request_topk_units(int past, int n_tokens, bool any_streaming) {
  return request_topk_paired(past, n_tokens, any_streaming) ||
                 request_topk_doubled(past, n_tokens, any_streaming)
             ? kTokensPerRequest / 2
             : kTokensPerRequest;
}

// Fused calls (policy::kFusedUnits, indexer_batch_fused.cuh): every request has all eight tokens on
// the small select path (C grows with t: tokens 0 and 7 decide); the call's fused units f <
// fused_units(N) (token f each; with N > kGrid, fused_pair, token pairs: policy::kFusedPairs) are
// claimed by the CTAs' loaders (indexer_batch_fused.cuh fused_loader), and the shape's SCORE and
// TOPK tables are empty (batch_shape_fill / _warp: score_units = topk_units = 0, BatchShape::fused
// = 1); the loader and the index tail branch on call_fused.
__host__ __device__ constexpr bool request_fused(int past, int n_tokens) {
  return token_path(token_blocks(past, 0), n_tokens) == kPathSmall &&
         token_path(token_blocks(past, kTokensPerRequest - 1), n_tokens) == kPathSmall;
}
__host__ __device__ constexpr bool fused_pair(int n_tokens) { return n_tokens > kGrid; }
__host__ __device__ constexpr int fused_units(int n_tokens) {
  return fused_pair(n_tokens) ? n_tokens / 2 : n_tokens;
}
static_assert(fused_units(kTokensPerRequest *m3batch::seg::ThisRange::kBMax) <= kGrid &&
                  fused_units(kGrid) <= kGrid && fused_units(kGrid + kTokensPerRequest) <= kGrid,
              "every call's fused units fit one round of the grid (one unit per CTA)");
static_assert(m3batch::seg::ThisRange::kBMax <= 32, "call_fused: one request per lane");
#if defined(__CUDACC__)
// The call is fused (call-uniform: the entry's shape fill decided it from N and the pasts).
__device__ __forceinline__ bool call_fused(const BatchShape &s, int /*lane*/) {
  return policy::kFusedUnits && s.fused != 0; // the entry's shape fill (batch_shape_fill_warp)
}
#endif

// Scalar fill: the values of batch_shape_fill_warp (which the kernel runs) from one thread.
__host__ __device__ inline void batch_shape_fill(BatchShape &s, const int32_t *words, int workers) {
  s.n_tokens = words[m3batch::kWordNTokens];
  s.n_requests = words[m3batch::kWordNRequests];
  const int B = s.n_requests;
  s.context_sum = 0;
  for (int b = 0; b < B; ++b) {
    s.past[b] = words[m3batch::kWordPast + b];
    s.rid[b] = words[m3batch::kWordReqId + b];
    s.context_sum += int64_t(s.past[b]) + kTokensPerRequest;
  }
  s.score_width = call_score_width(s.past, B, workers);
  bool fused = policy::kFusedUnits && (policy::kFusedPairs || !fused_pair(s.n_tokens));
  for (int b = 0; b < B; ++b)
    fused = fused && request_fused(s.past[b], s.n_tokens);
  s.fused = fused ? 1 : 0;
  s.any_streaming = 0;
  for (int b = 0; b < B; ++b)
    s.any_streaming |= request_any_long(s.past[b]) ? 1 : 0;
  int units[kMaxB];
  for (int b = 0; b < B; ++b)
    units[b] = request_score_units(s.past[b], s.score_width);
  for (int b = 0; b < B; ++b)
    s.lpt[lpt_rank(units, B, b)] = b;
  s.unit_prefix[0] = 0;
  s.topk_prefix[0] = 0;
  for (int i = 0; i < B; ++i) {
    const int b = s.lpt[i];
    s.unit_prefix[i + 1] = s.unit_prefix[i] + (fused ? 0 : units[b]);
    s.topk_prefix[i + 1] =
        s.topk_prefix[i] +
        (fused ? 0 : request_topk_units(s.past[b], s.n_tokens, s.any_streaming != 0));
  }
  s.score_units = s.unit_prefix[B];
  s.topk_units = s.topk_prefix[B];
  uint32_t m_any = 0u, m_all = 0u;
  for (int b = 0; b < B && b < 32; ++b) {
    m_any |= request_any_long(s.past[b]) ? 1u << b : 0u;
    m_all |= request_all_streaming(s.past[b]) ? 1u << b : 0u;
  }
  s.stream_req = B <= 32 ? stream_request_of(m_any, m_all, B, s.topk_units,
                                             policy::score_units_eq(s.score_units, s.score_width))
                         : -1;
  s.key_prefix[0] = 0;
  for (int b = 0; b < B; ++b)
    s.key_prefix[b + 1] = s.key_prefix[b] + m3batch::index_key_words(s.past[b]);
  s.key_words = s.key_prefix[B];
}

// Capacity limits of a call (device: trap on violation at entry). (The table's structural shape is
// checked first by m3batch::check_table_shape.) max_context is the largest past of a request; the
// key words of the call fit index_key_capacity.
__host__ __device__ inline bool batch_shape_fits(const BatchShape &s, const PrivLayout &l) {
  if (!m3batch::table_shape_valid(s.n_tokens, s.n_requests) || s.key_words > l.index_key_capacity)
    return false;
  for (int b = 0; b < s.n_requests; ++b)
    if (s.past[b] < 0 || s.past[b] > l.max_context)
      return false;
  return true;
}

// Position of LPT index i whose prefix interval holds unit u (prefix strictly increasing over
// non-empty requests; empty requests are skipped).
__host__ __device__ inline int prefix_find(const int *prefix, int B, int u) {
  int lo = 0, hi = B; // invariant: prefix[lo] <= u < prefix[hi]
  while (hi - lo > 1) {
    const int mid = (lo + hi) >> 1;
    if (prefix[mid] <= u)
      lo = mid;
    else
      hi = mid;
  }
  return lo;
}

// ---------------------------------------------------------------------------------------------
// PROJ units (tcgen05): tile = 128 rows of [Wq; Wk] (tiles 0..15 are the 16 index Q heads, tile
// 16 the K head), split s = pages [s 28 / S_t, (s + 1) 28 / S_t) of K, S_t the tile's split count.
// A call of several passes (proj_per_pass) runs, per pass, the Q tiles' units (split * 16 + tile,
// S_t = S) and then the K tile's units (S_t = policy::kProjSplitsK); a call of one pass runs unit
// u = split * kTcTiles + tile (S_t = S). CTA u < proj_call_units owns unit u (no claims). The
// (tile, pass) ticket collects the splits' partials (one red.release.gpu.add per unit; the QKFIN
// items of the pair poll it until it holds S_t, and the QKFIN item of the pass's first request
// covering the tile stores stamp_tp once it observed the full count), and the QKFIN items add the
// partials in split order.
__host__ __device__ constexpr int proj_units(int splits = policy::kProjSplits) {
  return kTcTiles * splits;
}
__host__ __device__ constexpr int proj_passes(int n_tokens) {
  return ceil_div(n_tokens, kTcPassTokens);
}
// Units of one pass each (policy::kProjPerPass): unit u = (pass * S + split) * kTcTiles + tile
// runs pass u / (kTcTiles S) only, when the units of every pass fit the workers.
__host__ __device__ constexpr bool proj_per_pass(int n_tokens, int splits) {
  return policy::kProjPerPass && proj_passes(n_tokens) > 1 &&
         kTcTiles * splits * proj_passes(n_tokens) <= policy::kProjWorkers;
}
// Per-pass calls: the 16 Q tiles in S splits and the K tile (kTcTiles - 1) in policy::kProjSplitsK
// splits; per pass the units are the Q tiles' (split * 16 + tile), then the K tile's splits.
__host__ __device__ constexpr int proj_pass_units(int splits) {
  return (kTcTiles - 1) * splits + policy::kProjSplitsK;
}
// The call's PROJ units (CTAs 0 .. units - 1 own one each).
__host__ __device__ constexpr int proj_call_units(int n_tokens, int splits) {
  return proj_per_pass(n_tokens, splits) ? proj_pass_units(splits) * proj_passes(n_tokens)
                                         : proj_units(splits);
}
struct ProjUnit {
  int tile, split, page0, npages, pass0, npass; // passes pass0 .. pass0 + npass - 1
  int nsplits;                                  // the tile's split count (its ticket's total)
};
__host__ __device__ constexpr ProjUnit proj_unit_decode(int u, int splits, int n_tokens) {
  const bool per_pass = proj_per_pass(n_tokens, splits);
  if (!per_pass) {
    const int ui = u % proj_units(splits), sp = ui / kTcTiles;
    return ProjUnit{ui % kTcTiles,
                    sp,
                    sp * kTcPagesK / splits,
                    (sp + 1) * kTcPagesK / splits - sp * kTcPagesK / splits,
                    0,
                    proj_passes(n_tokens),
                    splits};
  }
  const int pu = proj_pass_units(splits), pass = u / pu, v = u % pu;
  const int qu = (kTcTiles - 1) * splits;
  const int tile = v < qu ? v % (kTcTiles - 1) : kTcTiles - 1;
  const int sp = v < qu ? v / (kTcTiles - 1) : v - qu;
  const int ns = v < qu ? splits : policy::kProjSplitsK;
  return ProjUnit{
      tile, sp, sp * kTcPagesK / ns, (sp + 1) * kTcPagesK / ns - sp * kTcPagesK / ns, pass, 1, ns};
}
static_assert(proj_pass_units(policy::kProjSplits) * 2 <= policy::kProjWorkers &&
                  policy::kProjSplitsK <= kProjSplitsMax && kTcPagesK % policy::kProjSplitsK == 0,
              "the two passes of a 256-token call run as units of one pass each; the K tile's "
              "partials fit the partial planes in whole pages");

// ---------------------------------------------------------------------------------------------
// SCORE units (LPT order): unit u -> (request, key range).
struct ScoreUnit {
  int request, key_begin, key_end, page;
};
__host__ __device__ inline ScoreUnit score_unit_decode(const BatchShape &s, int u) {
  const int i = prefix_find(s.unit_prefix, s.n_requests, u);
  const int b = s.lpt[i], j = u - s.unit_prefix[i];
  const int past = s.past[b], w = request_score_width(past, s.score_width);
  const int k0 = j * w;
  return ScoreUnit{b, k0, imin(k0 + w, request_score_keys(past)), k0 / 128};
}

// TOPK units of a request: one per token, the streaming tokens (C > kCompactMaxBlocks, a suffix of
// the request's tokens: C grows with t) first, then the others, each in ascending token order; a
// paired request's unit k takes tokens 2 k and 2 k + 1 (split = 1: the pair, path small), a doubled
// request's unit k the same two tokens (split = 2: one after the other, path compact). The unit's
// token in closed form (each TOPK unit decodes it once, cold).
struct TopkUnit {
  int request, token, split, path;
};
__host__ __device__ inline TopkUnit topk_unit_of_request(int past, int n_tokens, bool any_streaming,
                                                         int b, int k) {
  if (request_topk_paired(past, n_tokens, any_streaming))
    return TopkUnit{b, kTokensPerRequest * b + 2 * k, 1, kPathSmall};
  if (request_topk_doubled(past, n_tokens, any_streaming))
    return TopkUnit{b, kTokensPerRequest * b + 2 * k, 2, kPathCompact};
  int f = kTokensPerRequest;
  while (f > 0 && token_blocks(past, f - 1) > kCompactMaxBlocks)
    --f;
  const int ns = kTokensPerRequest - f;
  const int t = k < ns ? f + k : k - ns;
  return TopkUnit{b, kTokensPerRequest * b + t, 0, token_path(token_blocks(past, t), n_tokens)};
}
// TOPK claims of the call (indexer_batch_topk.cuh): direct claims behind the requests' SCORE
// tickets when every TOPK unit fits one round of the grid, else the ready queue (call-uniform).
__host__ __device__ inline bool topk_direct_call(const BatchShape &s) {
  return s.topk_units <= kGrid;
}
__host__ __device__ inline TopkUnit topk_unit_decode(const BatchShape &s, int u) {
  const int i = prefix_find(s.topk_prefix, s.n_requests, u);
  const int b = s.lpt[i];
  return topk_unit_of_request(s.past[b], s.n_tokens, s.any_streaming != 0, b, u - s.topk_prefix[i]);
}

// Rows SCORE writes and TOPK clears (the histogram rows are zero outside a call).
__host__ __device__ constexpr bool score_writes_hist(int past, int t) {
  return request_scored(past) && token_counted(token_blocks(past, t));
}
__host__ __device__ constexpr bool score_writes_group_max(int past) {
  return request_any_long(past);
}
// The TOPK paths that read the SCORE rows of a token (the CPU layout check's predicates):
// streaming rows read the group maxima. No path reads a SCORE histogram row: SCORE counts no
// histogram in this segment (token_counted), and the compact select ignores its histogram argument
// (indexer_batch_topk.cuh topk_pass12_compact counts the digits of its staged row).
__host__ __device__ constexpr bool topk_reads_hist(int /*path*/) { return false; }
__host__ __device__ constexpr bool topk_reads_group_max(int path) { return path == kPathStreaming; }
// The last unit of token t clears every row SCORE wrote for it.
__host__ __device__ constexpr bool topk_clears_hist(int past, int t) {
  return score_writes_hist(past, t);
}
__host__ __device__ constexpr bool topk_clears_group_max(int past) {
  return score_writes_group_max(past);
}

// ---------------------------------------------------------------------------------------------
// Owner table model: 2N residual half rows first, then 14N (token, chunk) owner items, two
// consecutive items per claim. The kernel's task table is owner::owner_tasks
// (indexer_batch_owner.cuh): 2N residual tasks, then 7N pair tasks, one task per claim.
constexpr int kOwnerItemsPerClaim = 2;
__host__ __device__ constexpr int owner_items(int n_tokens) {
  return kResidHalves * n_tokens + kOwnerChunks * n_tokens;
}
struct OwnerItem {
  int kind; // 0: residual half row, 1: owner chunk
  int token, part;
};
__host__ __device__ constexpr OwnerItem owner_item_decode(int i, int n_tokens) {
  return i < kResidHalves * n_tokens ? OwnerItem{0, i / kResidHalves, i % kResidHalves}
                                     : OwnerItem{1, (i - kResidHalves * n_tokens) / kOwnerChunks,
                                                 (i - kResidHalves * n_tokens) % kOwnerChunks};
}

// ---------------------------------------------------------------------------------------------
// Relaxed GPU-scope word access (host: plain access, for the CPU model of the protocols).
__host__ __device__ inline uint32_t imb_ld_relaxed(const uint32_t *p) {
#if defined(__CUDA_ARCH__)
  uint32_t v;
  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
#else
  return *p;
#endif
}
__host__ __device__ inline void imb_st_relaxed(uint32_t *p, uint32_t v) {
#if defined(__CUDA_ARCH__)
  asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#else
  *p = v;
#endif
}
__host__ __device__ inline uint32_t imb_atom_add(uint32_t *p, uint32_t v) {
#if defined(__CUDA_ARCH__)
  uint32_t old;
  asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], %2;"
               : "=r"(old)
               : "l"(p), "r"(v)
               : "memory");
  return old;
#else
  const uint32_t old = *p;
  *p = old + v;
  return old;
#endif
}

// Receive-call entry of one CTA (ranks 1..7): the attention epoch advances by one; the use count of
// the call's B is read and advanced by one in the main IA arena and written with the same value
// into the MoE arena; the MoE epoch takes the attention epoch.
struct ReceiveEpochs {
  uint32_t epoch, use_b;
};
__host__ __device__ inline ReceiveEpochs advance_receive_epochs(uint32_t *epoch_attn,
                                                                uint32_t *use_b_ia,
                                                                uint32_t *use_b_moe,
                                                                uint32_t *epoch_moe) {
  ReceiveEpochs e;
  // both loads first (one round trip; the four words are distinct), then the four stores
  const uint32_t ea = imb_ld_relaxed(epoch_attn);
  const uint32_t ub = imb_ld_relaxed(use_b_ia);
  e.epoch = ea + 1u;
  e.use_b = ub + 1u;
  imb_st_relaxed(epoch_attn, e.epoch);
  imb_st_relaxed(use_b_ia, e.use_b);
  imb_st_relaxed(use_b_moe, e.use_b);
  imb_st_relaxed(epoch_moe, e.epoch);
  return e;
}

// The rank-0 receive call (it collects the attention result) on its slot: the main IA arena and the
// MoE arena of the slot (m3ia::arena / m3moe::arena offsets).
__host__ __device__ inline ReceiveEpochs advance_slot_epochs(uint8_t *ia_main, uint8_t *moe_arena,
                                                             int B, int cta) {
  return advance_receive_epochs(
      reinterpret_cast<uint32_t *>(ia_main + m3ia::arena::kEpochAttn) + cta,
      reinterpret_cast<uint32_t *>(ia_main + m3ia::arena::epoch_b_off(B)) + cta,
      reinterpret_cast<uint32_t *>(moe_arena + m3moe::arena::epoch_b_off(B)) + cta,
      reinterpret_cast<uint32_t *>(moe_arena + m3moe::arena::kEpochMoe) + cta);
}

// advance_slot_epochs with the slot's two words already read (ea = main
// kEpochAttn[cta], ub = main epoch_b_off(B)[cta], relaxed): the same four stores in the same order.
__host__ __device__ inline ReceiveEpochs advance_slot_epochs_read(uint8_t *ia_main,
                                                                  uint8_t *moe_arena, int B,
                                                                  int cta, uint32_t ea,
                                                                  uint32_t ub) {
  ReceiveEpochs e;
  e.epoch = ea + 1u;
  e.use_b = ub + 1u;
  imb_st_relaxed(reinterpret_cast<uint32_t *>(ia_main + m3ia::arena::kEpochAttn) + cta, e.epoch);
  imb_st_relaxed(reinterpret_cast<uint32_t *>(ia_main + m3ia::arena::epoch_b_off(B)) + cta,
                 e.use_b);
  imb_st_relaxed(reinterpret_cast<uint32_t *>(moe_arena + m3moe::arena::epoch_b_off(B)) + cta,
                 e.use_b);
  imb_st_relaxed(reinterpret_cast<uint32_t *>(moe_arena + m3moe::arena::kEpochMoe) + cta, e.epoch);
  return e;
}

#if defined(__CUDACC__)
// One warp (all 32 lanes, s in shared memory): the call's shape from the request table (L2
// reads), equal to batch_shape_fill. Lane l holds request l (B <= 32 in this segment); the width
// and the context sum are warp sums, the LPT rank of a request comes from one ballot per bit of the
// unit counts, the prefixes are warp scans in LPT order (SCORE, TOPK units) and in slot order (key
// words).
__device__ inline void batch_shape_fill_warp(BatchShape &s, const int32_t *words, int workers,
                                             int lane) {
  constexpr unsigned kAll = 0xffffffffu;
  static_assert(kMaxB <= 64 && m3batch::kRequestTableWords == 4 + 2 * kMaxB,
                "two request slots per lane; the table holds every slot");
  // this segment's calls (check_call below) hold at most 32 requests: slot l + 32 is never used
  constexpr bool kOneSlot = m3batch::seg::ThisRange::kBMax <= 32;
  static_assert(kOneSlot, "segment b17_32: B <= 32, one request per lane");
  // the whole table in one round trip: the header and the lane's two slots (every slot of the
  // table exists; slots at or beyond B are not used), then the shape check
  const int n_tokens = __ldcg(words + m3batch::kWordNTokens);
  const int B = __ldcg(words + m3batch::kWordNRequests);
  int pw[2], rw[2];
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    pw[k] = __ldcg(words + m3batch::kWordPast + lane + 32 * k);
    rw[k] = __ldcg(words + m3batch::kWordReqId + lane + 32 * k);
  }
  m3batch::check_table_shape(n_tokens, B);
  // this instance serves the segment's request counts only (segment.h): a call outside them stops
  // here, before any of its work, as the segments' range check prescribes
  m3batch::seg::ThisRange::check_call(n_tokens, B);
  // one request per lane (kOneSlot): lane l holds request l
  const bool valid = lane < B;
  int past[2] = {0, 0};
  if (valid) {
    past[0] = pw[0];
    s.past[lane] = past[0];
    s.rid[lane] = rw[0];
  }
  // the context sum: two exact 32-bit warp sums of the halves of the lanes' past (B <= 32 and
  // 0 <= past < 2^31: a negative past traps in the capacity check below), plus 8 B
  const uint32_t pv = valid ? uint32_t(past[0]) : 0u;
  const uint32_t cs_lo = __reduce_add_sync(kAll, pv & 0xffffu);
  const uint32_t cs_hi = __reduce_add_sync(kAll, pv >> 16);
  const int64_t cs =
      (int64_t(cs_hi) << 16) + int64_t(cs_lo) + int64_t(kTokensPerRequest) * int64_t(B);
  const bool any_long = __any_sync(kAll, valid && request_any_long(past[0]));
  // a fused call: every request's tokens on the small path (the SCORE and TOPK tables are then
  // empty: the fused units are claimed by the CTAs' loaders, indexer_batch_fused.cuh)
  const bool fused = policy::kFusedUnits && (policy::kFusedPairs || !fused_pair(n_tokens)) &&
                     __all_sync(kAll, !valid || request_fused(past[0], n_tokens));
  // the requests with a streaming token / with every token streaming (stream_req)
  const uint32_t m_any = __ballot_sync(kAll, valid && request_any_long(past[0]));
  const uint32_t m_all = __ballot_sync(kAll, valid && request_all_streaming(past[0]));
  // the unit width: three-page units (384 keys) when the policy accepts them, else the widest of
  // 256 / 128 / 64 it accepts, else 32. These widths are powers of two, so a request's units
  // ceil(keys / w) are shifts; the call's totals are independent warp sums.
  static_assert(policy::kScoreMaxWidth == 256, "the unit widths 256, 128, 64, 32");
  const int keys = valid && request_scored(past[0]) ? request_score_keys(past[0]) : 0;
  const int c256 = (keys + 255) >> 8, c128 = (keys + 127) >> 7, c64 = (keys + 63) >> 6,
            c32 = (keys + 31) >> 5;
  const int t256 = int(__reduce_add_sync(kAll, uint32_t(c256)));
  const int t128 = int(__reduce_add_sync(kAll, uint32_t(c128)));
  const int t64 = int(__reduce_add_sync(kAll, uint32_t(c64)));
  // three-page units of deep calls (policy::kScore3Width): ceil(keys / 384)
  const int c384 = (keys + policy::kScore3Width - 1) / policy::kScore3Width;
  const int t384 = int(__reduce_add_sync(kAll, uint32_t(c384)));
  const int width = policy::score_width3_ok(B, t384, workers, any_long)    ? policy::kScore3Width
                    : policy::score_width_ok(256, t256, workers, any_long) ? 256
                    : policy::score_width_ok(128, t128, workers, any_long) ? 128
                    : policy::score_width_ok(64, t64, workers, any_long)   ? 64
                                                                           : 32;
  int u[2] = {width == policy::kScore3Width ? c384
              : width == 256                ? c256
              : width == 128                ? c128
              : width == 64                 ? c64
                                            : c32,
              0};
  // LPT ranks: (units desc, slot asc)
  int rank[2] = {0, 0};
  if constexpr (kOneSlot) {
    // one request per lane: rank = the requests with more units + the earlier slots with as many,
    // by one ballot per bit of the unit counts from the top (the lanes still equal to this one on
    // the bits above: a set bit where this lane's is clear is a larger count); no serial loop over
    // the B requests. Lanes at or beyond B hold 0 units and are not in the starting mask.
    const uint32_t mine = uint32_t(u[0]);
    const uint32_t umax = __reduce_max_sync(kAll, mine);
    uint32_t eq = __ballot_sync(kAll, lane < B);
    int greater = 0;
#pragma unroll 1
    for (int bit = umax == 0u ? -1 : 31 - __clz(int(umax)); bit >= 0; --bit) {
      const bool one = ((mine >> bit) & 1u) != 0u;
      const uint32_t ones = __ballot_sync(kAll, one);
      greater += one ? 0 : __popc(eq & ones);
      eq &= one ? ones : ~ones;
    }
    rank[0] = greater + __popc(eq & ((1u << lane) - 1u));
  } else {
#pragma unroll 1
    for (int j = 0; j < B; ++j) {
      const int uj0 = __shfl_sync(kAll, u[0], j & 31), uj1 = __shfl_sync(kAll, u[1], j & 31);
      const int uj = j < 32 ? uj0 : uj1;
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int b = lane + 32 * k;
        rank[k] += int(uj > u[k] || (uj == u[k] && j < b));
      }
    }
  }
#pragma unroll
  for (int k = 0; k < 2; ++k)
    if (lane + 32 * k < B)
      s.lpt[rank[k]] = lane + 32 * k;
  __syncwarp();
  // prefixes: SCORE / TOPK units in LPT order, key words in slot order (inclusive warp scans with
  // the carry of the first 32 positions)
  int carry_u = 0, carry_t = 0;
  int64_t carry_k = 0;
  if (lane == 0) {
    s.unit_prefix[0] = 0;
    s.topk_prefix[0] = 0;
    s.key_prefix[0] = 0;
  }
#pragma unroll 1
  for (int k = 0; k < (kOneSlot ? 1 : 2); ++k) {
    const int i = lane + 32 * k;
    int pu = 0, pt = 0;
    int64_t pk = 0;
    // the units of request lpt[i] from its lane (one slot per lane: i = lane), the key words of
    // request i from this lane's own past
    const int b = i < B ? s.lpt[i] : 0;
    const int ub = __shfl_sync(kAll, u[0], b & 31);
    if (i < B) {
      pu = fused ? 0 : ub;
      pt = fused ? 0 : request_topk_units(s.past[b], n_tokens, any_long);
      pk = m3batch::index_key_words(past[0]);
    }
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int ou = __shfl_up_sync(kAll, pu, o), ot = __shfl_up_sync(kAll, pt, o);
      const int64_t ok = __shfl_up_sync(kAll, pk, o);
      if (lane >= o) {
        pu += ou;
        pt += ot;
        pk += ok;
      }
    }
    pu += carry_u;
    pt += carry_t;
    pk += carry_k;
    if (i < B) {
      s.unit_prefix[i + 1] = pu;
      s.topk_prefix[i + 1] = pt;
      s.key_prefix[i + 1] = pk;
    }
    carry_u = __shfl_sync(kAll, pu, 31);
    carry_t = __shfl_sync(kAll, pt, 31);
    carry_k = __shfl_sync(kAll, pk, 31);
  }
  __syncwarp();
  if (lane == 0) {
    s.n_tokens = n_tokens;
    s.n_requests = B;
    s.context_sum = cs;
    s.score_width = width;
    s.any_streaming = any_long ? 1 : 0;
    s.score_units = s.unit_prefix[B];
    s.topk_units = s.topk_prefix[B];
    s.key_words = s.key_prefix[B];
    s.stream_req = stream_request_of(m_any, m_all, B, s.topk_units,
                                     policy::score_units_eq(s.score_units, s.score_width));
    s.fused = fused ? 1 : 0;
  }
  __syncwarp();
}

// One warp, entry of a CTA: the call's shape from the request table (batch_shape_fill_warp, which
// also stops a call outside this segment's request counts), then the capacity checks of the plan:
// a table the arena or the partial scratch cannot hold, or a request id outside the block tables,
// traps before any work.
__device__ inline void batch_shape_load_warp(BatchShape &s, const m3ia::IndexerBatchArgs &a,
                                             int workers, int lane) {
  const int32_t *words = reinterpret_cast<const int32_t *>(a.requests);
  batch_shape_fill_warp(s, words, workers, lane); // checks the table shape after its one load

  // the capacity checks (batch_shape_fits, the request ids, the partial scratch), lane-parallel
  const PrivLayout l = priv_layout(a);
  bool bad = false;
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int b = lane + 32 * k;
    if (b < s.n_requests)
      bad |=
          s.past[b] < 0 || s.past[b] > l.max_context || s.rid[b] < 0 || s.rid[b] >= a.max_requests;
  }
  if (lane == 0)
    bad |= !m3batch::table_shape_valid(s.n_tokens, s.n_requests) ||
           s.key_words > l.index_key_capacity || a.proj_partial_scratch == nullptr ||
           a.proj_partial_bytes < proj_partial_bytes(policy::kProjSplitsUsedMax);
  if (__any_sync(0xffffffffu, bad))
    __trap();
}

#endif

// Single exit point of a CTA: the kGrid-th exit of a call resets the call's claim set (the
// claim words of the next use of this slot with the same B start at zero).
__host__ __device__ inline bool cta_exit(uint32_t *claim_set_base, size_t line_words) {
  uint32_t *exit_w = claim_set_base + size_t(priv::kClaimExit) * line_words;
  const uint32_t old = imb_atom_add(exit_w, 1u);
  if (old + 1u != uint32_t(kGrid))
    return false;
  for (int w = 0; w < priv::kClaimWords; ++w)
    imb_st_relaxed(claim_set_base + size_t(w) * line_words, 0u);
  // the SCORE line's second word: the claimed range slots of a deep call (indexer_batch_score.cuh
  // score_claim64)
  imb_st_relaxed(claim_set_base + size_t(priv::kClaimScore) * line_words + 1u, 0u);
  return true;
}

} // namespace m3idxb
