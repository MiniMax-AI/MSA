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
enum TokenPath : int {
  kPathTrivial = 0,   // C <= 128: ids are 0 .. C - 1, no SCORE input
  kPathCompact = 1,   // 128 < C <= 8192, one unit: compact two-level radix select
  kPathQuarter = 2,   // 4096 <= C <= 8192 and the split policy: four units
  kPathStreaming = 3, // C > 8192: streaming long-history select over the group maxima
  kPathSmall = 4,     // a scored request whose rows all have C <= kSmallMaxBlocks: one unit for
                      // the request, one warp per row (selection and publication), no histogram
};
// Rows of at most kSmallMaxBlocks blocks are selected by one warp each (16 keys per lane).
constexpr int kSmallMaxBlocks = 512;

__host__ __device__ constexpr int token_blocks(int past, int t) {
  return m3batch::row_blocks(past, t);
}
__host__ __device__ constexpr int token_path(int blocks, int n_tokens) {
  return blocks > kIdxLongMinBlocks                 ? kPathStreaming
         : policy::topk_split(n_tokens, blocks) > 1 ? kPathQuarter
         : blocks > kTrivialMaxBlocks               ? kPathCompact
                                                    : kPathTrivial;
}
// TOPK units of a token of a request that is not small; a small request has one unit, or two
// (rows 0 .. 3 and 4 .. 7) in a call with TOPK groups (request_topk_units).
__host__ __device__ constexpr int token_units(int path) {
  return path == kPathQuarter ? kTopkSplit : 1;
}
// SCORE counts the coarse / fine histogram row of token t only for the radix paths.
__host__ __device__ constexpr bool token_counted(int blocks) {
  return blocks > kTrivialMaxBlocks && blocks <= kIdxLongMinBlocks;
}
// Some token of the request streams: SCORE writes the group maxima of all eight rows and keeps
// 128-key (key-major) units for the request.
__host__ __device__ constexpr bool request_any_long(int past) {
  return token_blocks(past, kTokensPerRequest - 1) > kIdxLongMinBlocks;
}
// Every token streams (no histogram row is counted); no kernel code reads it.
__host__ __device__ constexpr bool request_long(int past) { return m3batch::is_long(past); }
// Some token needs SCORE input.
__host__ __device__ constexpr bool request_scored(int past) {
  return token_blocks(past, kTokensPerRequest - 1) > kTrivialMaxBlocks;
}
// A scored request whose eight rows all have at most kSmallMaxBlocks blocks: its TOPK is one unit
// (kPathSmall) and SCORE counts no histogram row for it.
__host__ __device__ constexpr bool request_small(int past) {
  return request_scored(past) && token_blocks(past, kTokensPerRequest - 1) <= kSmallMaxBlocks;
}
__host__ __device__ constexpr int request_score_keys(int past) {
  return kIdxCentroids * m3batch::blocks_of(past);
}
__host__ __device__ constexpr int request_score_width(int past, int call_width) {
  return request_any_long(past) ? 128 : call_width;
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
  int score_width;     // SCORE unit width of the requests without a streaming token
  int score_units;     // total SCORE units
  int topk_units;      // total TOPK units
  int topk_group;      // 1: TOPK units per consumer group (small requests as two units), 0: per CTA
  int64_t key_words;   // total u32 key-row words (all tokens)
  int64_t context_sum; // sum over requests of past_b + 8
  int past[kMaxB];
  int rid[kMaxB];
  int lpt[kMaxB];                // request at LPT position i: (SCORE units desc, slot asc)
  int unit_prefix[kMaxB + 1];    // SCORE unit prefix in LPT order
  int topk_prefix[kMaxB + 1];    // TOPK unit prefix in LPT order
  int64_t key_prefix[kMaxB + 1]; // key-row word prefix in slot order
};

__host__ __device__ inline int call_score_width(const int *past, int B, int workers) {
  int width = 32;
  for (int w = 128; w >= 32; w >>= 1) {
    int units = 0;
    for (int b = 0; b < B; ++b)
      units += request_score_units(past[b], w);
    if (units >= policy::kScoreMinUnitsPerWorker * workers) {
      width = w;
      break;
    }
  }
  return width;
}

// LPT rank of request b: the number of requests before it in (units desc, slot asc). The scalar
// fill uses it; the warp fill computes the same ranks with two requests per lane.
__host__ __device__ inline int lpt_rank(const int *units, int B, int b) {
  int rank = 0;
  for (int j = 0; j < B; ++j)
    rank += int(units[j] > units[b] || (units[j] == units[b] && j < b));
  return rank;
}

// A small request's TOPK: in a call with TOPK groups (group = 1) two units, rows 0 .. 3 and
// 4 .. 7 (one row per warp of a TOPK group); otherwise one unit (one row per consumer warp).
constexpr int kSmallUnitRows = 4;
static_assert(kTokensPerRequest % kSmallUnitRows == 0, "small units of four rows");
__host__ __device__ inline int request_topk_units(int past, int n_tokens, bool group) {
  if (request_small(past))
    return group ? kTokensPerRequest / kSmallUnitRows : 1;
  int u = 0;
  for (int t = 0; t < kTokensPerRequest; ++t)
    u += token_units(token_path(token_blocks(past, t), n_tokens));
  return u;
}

// Scalar fill: the reference form of the shape (the kernel's two-part warp fill,
// batch_shape_load_warp_a and batch_shape_fill_warp_b, computes the same values).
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
  int units[kMaxB];
  for (int b = 0; b < B; ++b)
    units[b] = request_score_units(s.past[b], s.score_width);
  for (int b = 0; b < B; ++b)
    s.lpt[lpt_rank(units, B, b)] = b;
  // TOPK width from the call's CTA-width unit count (policy::topk_group_mode)
  int cta_units = 0;
  for (int b = 0; b < B; ++b)
    cta_units += request_topk_units(s.past[b], s.n_tokens, false);
  s.topk_group = policy::topk_group_mode(cta_units, workers) ? 1 : 0;
  s.unit_prefix[0] = 0;
  s.topk_prefix[0] = 0;
  for (int i = 0; i < B; ++i) {
    const int b = s.lpt[i];
    s.unit_prefix[i + 1] = s.unit_prefix[i] + units[b];
    s.topk_prefix[i + 1] =
        s.topk_prefix[i] + request_topk_units(s.past[b], s.n_tokens, s.topk_group != 0);
  }
  s.score_units = s.unit_prefix[B];
  s.topk_units = s.topk_prefix[B];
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
// PROJ units (tcgen05): (tile, split, pass), tile = 128 rows of [Wq; Wk] (tiles 0..15 are the 16
// index Q heads, tile 16 the K head), split s = pages [s 28 / S, (s + 1) 28 / S) of K, pass = one
// of the call's balanced token passes; every unit of a call runs on its own worker
// (proj_call_units). The (tile, pass) ticket collects the splits' partials; its last arrival
// publishes the pass's stamp, and QKFIN adds the partials in split order.
__host__ __device__ constexpr int proj_passes(int n_tokens) {
  return ceil_div(n_tokens, kTcPassTokens);
}
// Balanced passes: the call's B requests in proj_passes(N) passes of pass_requests(B) =
// ceil(B / passes) requests each (the last pass holds the rest), so that no pass carries a ragged
// remainder of a few tokens whose PROJ units would stream every weight page for them (B 33: three
// passes of 11 requests = 88 tokens instead of 128 + 128 + 8). A pass holds at most kTcPassTokens
// tokens, starts at a multiple of 8 tokens (the image's swizzle phase) and covers whole requests.
__host__ __device__ constexpr int pass_requests(int n_requests) {
  return n_requests <= 0
             ? 1
             : ceil_div(n_requests, ceil_div(kTokensPerRequest * n_requests, kTcPassTokens));
}
__host__ __device__ constexpr int request_pass(int b, int n_requests) {
  return b / pass_requests(n_requests);
}
__host__ __device__ constexpr bool balanced_passes_valid() {
  for (int B = 1; B <= kMaxB; ++B) {
    const int rp = pass_requests(B), passes = proj_passes(kTokensPerRequest * B);
    if (rp < 1 || kTokensPerRequest * rp > kTcPassTokens || ceil_div(B, rp) != passes)
      return false;
  }
  return true;
}
static_assert(
    balanced_passes_valid(),
    "balanced passes: at most kTcPassTokens tokens each, the call's pass count unchanged");
// The PROJ units of a call (tile, split, pass): u = (pass S + split) x kTcTiles + tile, S =
// policy::proj_splits(N); unit u runs on worker u.
__host__ __device__ constexpr int proj_call_units(int n_tokens) {
  return kTcTiles * policy::proj_splits(n_tokens) * proj_passes(n_tokens);
}
struct ProjUnit {
  int tile, split, page0, npages;
};
// (tile, split) of a unit index modulo kTcTiles x splits, the split's pages.
__host__ __device__ constexpr ProjUnit proj_unit_decode(int u, int splits) {
  return ProjUnit{u % kTcTiles, u / kTcTiles, (u / kTcTiles) * kTcPagesK / splits,
                  ((u / kTcTiles) + 1) * kTcPagesK / splits - (u / kTcTiles) * kTcPagesK / splits};
}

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

// TOPK units of a request (long tokens first, then ascending token, quarters in order).
struct TopkUnit {
  int request, token, split, path;
};
__host__ __device__ inline TopkUnit topk_unit_of_request(int past, int n_tokens, int b, int k,
                                                         bool group) {
  if (request_small(past))
    return group ? TopkUnit{b, kTokensPerRequest * b + kSmallUnitRows * k, k, kPathSmall}
                 : TopkUnit{b, kTokensPerRequest * b, 0, kPathSmall};
  for (int pass = 0; pass < 2; ++pass) {
    for (int t = 0; t < kTokensPerRequest; ++t) {
      const int path = token_path(token_blocks(past, t), n_tokens);
      if ((path == kPathStreaming) != (pass == 0))
        continue;
      const int n = token_units(path);
      if (k < n)
        return TopkUnit{b, kTokensPerRequest * b + t, k, path};
      k -= n;
    }
  }
  return TopkUnit{b, -1, -1, -1};
}
__host__ __device__ inline TopkUnit topk_unit_decode(const BatchShape &s, int u) {
  const int i = prefix_find(s.topk_prefix, s.n_requests, u);
  const int b = s.lpt[i];
  return topk_unit_of_request(s.past[b], s.n_tokens, b, u - s.topk_prefix[i], s.topk_group != 0);
}

// Rows SCORE writes and TOPK clears (the histogram rows are zero outside a call).
__host__ __device__ constexpr bool score_writes_hist(int past, int t) {
  return request_scored(past) && !request_small(past) && token_counted(token_blocks(past, t));
}
__host__ __device__ constexpr bool score_writes_group_max(int past) {
  return request_any_long(past);
}
// The TOPK paths that read the SCORE rows of a token (the CPU layout check's predicates), per
// path: compact and quarter rows read the coarse / fine histograms, streaming rows the group
// maxima; a small request's units (kPathSmall, topk_unit_decode) read neither.
__host__ __device__ constexpr bool topk_reads_hist(int path) {
  return path == kPathCompact || path == kPathQuarter;
}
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
  e.epoch = imb_ld_relaxed(epoch_attn) + 1u;
  imb_st_relaxed(epoch_attn, e.epoch);
  e.use_b = imb_ld_relaxed(use_b_ia) + 1u;
  imb_st_relaxed(use_b_ia, e.use_b);
  imb_st_relaxed(use_b_moe, e.use_b);
  imb_st_relaxed(epoch_moe, e.epoch);
  return e;
}

#if defined(__CUDACC__)
// The call's shape in two parts, one warp each (all 32 lanes, s in shared memory; lane l holds
// requests l and l + 32). Part A (one warp, at the entry, before the CTA barrier that
// precedes every phase): the request table's words, its shape check, the slots (past, request id),
// N, B, the key-row words of the call and the capacity checks (batch_shape_load_warp_a: a table
// the arena or the partial scratch cannot hold stops the kernel before any work). Part B (one
// warp, behind the entry barrier, while NORM runs; batch_shape_fill_warp_b): the context sum, the
// SCORE unit width, the TOPK width, the LPT order and the unit / key prefixes. Only SCORE and TOPK
// read part B, behind the CTA's shape-ready barrier; NORM, PROJ, QKFIN and the owner role read
// part A only. The values are batch_shape_fill's.
__device__ inline void batch_shape_load_warp_a(BatchShape &s, const m3ia::IndexerBatchArgs &a,
                                               int lane) {
  constexpr unsigned kAll = 0xffffffffu;
  static_assert(kMaxB <= 64, "two requests per lane");
  const int32_t *words = reinterpret_cast<const int32_t *>(a.requests);
  // the shape words and both of the lane's slots in one round trip (the table holds kMaxB slots)
  const int n_tokens = __ldcg(words + m3batch::kWordNTokens);
  const int B = __ldcg(words + m3batch::kWordNRequests);
  int pw[2], rw[2];
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    pw[k] = __ldcg(words + m3batch::kWordPast + lane + 32 * k);
    rw[k] = __ldcg(words + m3batch::kWordReqId + lane + 32 * k);
  }
  // a table the layout cannot hold stops the kernel before its shape is used
  m3batch::check_table_shape(n_tokens, B);
  const PrivLayout l = priv_layout(a);
  bool bad = false;
  int64_t kw = 0;
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int b = lane + 32 * k;
    if (b < B) {
      s.past[b] = pw[k];
      s.rid[b] = rw[k];
      kw += m3batch::index_key_words(pw[k]);
      bad |= pw[k] < 0 || pw[k] > l.max_context || rw[k] < 0 || rw[k] >= a.max_requests;
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    kw += __shfl_xor_sync(kAll, kw, o);
  // the capacity checks (batch_shape_fits, the request ids, the partial scratch), lane-parallel
  if (lane == 0) {
    bad |= !m3batch::table_shape_valid(n_tokens, B) || kw > l.index_key_capacity ||
           a.proj_partial_scratch == nullptr ||
           a.proj_partial_bytes < proj_partial_bytes(policy::proj_splits(n_tokens));
    s.n_tokens = n_tokens;
    s.n_requests = B;
    s.key_words = kw;
  }
  if (__any_sync(kAll, bad))
    __trap();
  __syncwarp();
}

// One warp, behind the CTA barrier that published part A: part B of the shape from the slots in
// shared memory (the warp's own stores are ordered by __syncwarp; the caller publishes the fields
// to the other warps through the shape-ready barrier).
// lpt_inv (shared memory, kMaxB bytes): byte b = the LPT position of request b (b < B), the inverse
// of s.lpt, stored with it (the TOPK enqueues of SCORE completions read it instead of scanning
// s.lpt: lpt_position's dependent load chain grows with the position).
__device__ inline void batch_shape_fill_warp_b(BatchShape &s, int workers, int lane,
                                               uint8_t *lpt_inv) {
  constexpr unsigned kAll = 0xffffffffu;
  static_assert(kMaxB <= 64, "two requests per lane");
  const int n_tokens = s.n_tokens, B = s.n_requests;
  int past[2];
  int64_t cs = 0;
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int b = lane + 32 * k;
    past[k] = 0;
    if (b < B) {
      past[k] = s.past[b];
      cs += int64_t(past[k]) + kTokensPerRequest;
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    cs += __shfl_xor_sync(kAll, cs, o);
  int width = 32;
#pragma unroll 1
  for (int w = 128; w >= 32; w >>= 1) {
    int units = 0;
#pragma unroll
    for (int k = 0; k < 2; ++k)
      if (lane + 32 * k < B)
        units += request_score_units(past[k], w);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
      units += __shfl_xor_sync(kAll, units, o);
    if (units >= policy::kScoreMinUnitsPerWorker * workers) {
      width = w;
      break;
    }
  }
  // TOPK width from the call's CTA-width unit count (policy::topk_group_mode)
  int cta_units = 0;
#pragma unroll
  for (int k = 0; k < 2; ++k)
    if (lane + 32 * k < B)
      cta_units += request_topk_units(past[k], n_tokens, false);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    cta_units += __shfl_xor_sync(kAll, cta_units, o);
  const bool group = policy::topk_group_mode(cta_units, workers);
  int u[2];
#pragma unroll
  for (int k = 0; k < 2; ++k)
    u[k] = lane + 32 * k < B ? request_score_units(past[k], width) : 0;
  // LPT ranks: (units desc, slot asc)
  int rank[2] = {0, 0};
#pragma unroll 8
  for (int j = 0; j < B; ++j) {
    const int uj0 = __shfl_sync(kAll, u[0], j & 31), uj1 = __shfl_sync(kAll, u[1], j & 31);
    const int uj = j < 32 ? uj0 : uj1;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int b = lane + 32 * k;
      rank[k] += int(uj > u[k] || (uj == u[k] && j < b));
    }
  }
#pragma unroll
  for (int k = 0; k < 2; ++k)
    if (lane + 32 * k < B) {
      s.lpt[rank[k]] = lane + 32 * k;
      lpt_inv[lane + 32 * k] = uint8_t(rank[k]);
    }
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
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int i = lane + 32 * k;
    int pu = 0, pt = 0;
    int64_t pk = 0;
    if (i < B) {
      const int b = s.lpt[i];
      pu = request_score_units(s.past[b], width);
      pt = request_topk_units(s.past[b], n_tokens, group);
      pk = m3batch::index_key_words(s.past[i]);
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
    s.context_sum = cs;
    s.score_width = width;
    s.score_units = s.unit_prefix[B];
    s.topk_units = s.topk_prefix[B];
    s.topk_group = group ? 1 : 0;
  }
  __syncwarp();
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
  return true;
}

} // namespace m3idxb
