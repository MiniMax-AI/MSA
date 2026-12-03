#pragma once
// Rank-0 multi-request indexer: everything derived from the request table (per-request score
// geometry, token paths, LPT order, PROJ items, SCORE / TOPK units) and the claim / exit protocol.
// Every CTA derives the same values at entry from the same words; nothing here is written by the
// host besides the request table. Host-includable for the CPU tests (the device-only parts are
// under __CUDACC__).
#include "indexer_batch_policy.h"
#include "moe_m3_abi.h"
#include "segment.h"

namespace m3idxb {

__host__ __device__ constexpr int imin(int a, int b) { return a < b ? a : b; }
__host__ __device__ constexpr int imax(int a, int b) { return a > b ? a : b; }
__host__ __device__ constexpr int ceil_div(int a, int b) { return (a + b - 1) / b; }

// ---------------------------------------------------------------------------------------------
// Token and request classification (C_t = blocks visible to token t = (past + t) / 16 + 1).
enum TokenPath : int {
  kPathTrivial = 0,   // C <= 128: ids are 0 .. C - 1, no SCORE input
  kPathCompact = 1,   // 128 < C <= kCompactMaxBlocks, one unit: compact two-level radix select
  kPathQuarter = 2,   // 4096 <= C <= 8192 and the split policy: four units
  kPathStreaming = 3, // C > kCompactMaxBlocks: streaming long-history select over the group maxima
};
// The compact select stages the whole row in shared memory (topk::kMaxBlocks keys, 64 KiB) and
// takes its first two digits from SCORE's histograms: one bulk copy and shared-memory passes. The
// streaming select reads the group maxima and the candidate groups' keys from global memory in
// several dependent rounds; it serves the rows the staging cannot hold (C > 16384). The key rows,
// the selection and its records do not depend on the path (the host selection on the keys).
constexpr int kCompactMaxBlocks = 16384;
static_assert(kCompactMaxBlocks >= kIdxLongMinBlocks, "the compact tier covers the quarter tier");

__host__ __device__ constexpr int token_blocks(int past, int t) {
  return m3batch::row_blocks(past, t);
}
__host__ __device__ constexpr int token_path(int blocks, int n_tokens) {
  return blocks > kCompactMaxBlocks                 ? kPathStreaming
         : policy::topk_split(n_tokens, blocks) > 1 ? kPathQuarter
         : blocks > kTrivialMaxBlocks               ? kPathCompact
                                                    : kPathTrivial;
}
__host__ __device__ constexpr int token_units(int path) {
  return path == kPathQuarter ? kTopkSplit : 1;
}
// SCORE counts the coarse / fine histogram row of token t only for the radix paths.
__host__ __device__ constexpr bool token_counted(int blocks) {
  return blocks > kTrivialMaxBlocks && blocks <= kCompactMaxBlocks;
}
// Some token of the request streams: SCORE writes the group maxima of all eight rows and keeps
// 128-key (key-major) units for the request.
__host__ __device__ constexpr bool request_any_long(int past) {
  return token_blocks(past, kTokensPerRequest - 1) > kCompactMaxBlocks;
}
// Every token's row is longer than kIdxLongMinBlocks (m3batch::is_long); not a path rule here (the
// streaming path starts above kCompactMaxBlocks) and no kernel code reads it.
__host__ __device__ constexpr bool request_long(int past) { return m3batch::is_long(past); }
// Some token needs SCORE input.
__host__ __device__ constexpr bool request_scored(int past) {
  return token_blocks(past, kTokensPerRequest - 1) > kTrivialMaxBlocks;
}
__host__ __device__ constexpr int request_score_keys(int past) {
  return kIdxCentroids * m3batch::blocks_of(past);
}
// The widest SCORE unit: two pages (256 keys); a request with a streaming token keeps 128 (below).
constexpr int kScoreMaxWidth = 256;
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
  int width = policy::kScoreFallbackWidth; // when no width gives every worker a unit
  for (int w = kScoreMaxWidth; w >= 32; w >>= 1) {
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

__host__ __device__ inline int request_topk_units(int past, int n_tokens) {
  int u = 0;
  for (int t = 0; t < kTokensPerRequest; ++t)
    u += token_units(token_path(token_blocks(past, t), n_tokens));
  return u;
}

// Scalar fill: the reference form of the entry's warp fill (batch_shape_early_warp and
// batch_shape_late_warp compute the same values).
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
  s.unit_prefix[0] = 0;
  s.topk_prefix[0] = 0;
  for (int i = 0; i < B; ++i) {
    const int b = s.lpt[i];
    s.unit_prefix[i + 1] = s.unit_prefix[i] + units[b];
    s.topk_prefix[i + 1] = s.topk_prefix[i] + request_topk_units(s.past[b], s.n_tokens);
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
// PROJ units (tcgen05): unit u = split * kTcTiles + tile, tile = 128 rows of [Wq; Wk] (tiles
// 0..15 are the 16 index Q heads, tile 16 the K head), split s = pages [s 28 / S, (s + 1) 28 / S)
// of K. A unit runs every 128-token pass of the call. Static first units: workers 0 .. U - 1 own
// unit w; later units come from U + claim (U = min(workers, units)), so every unit has exactly one
// owner for any worker count. The (tile, pass) ticket counts the splits whose partials are stored;
// the QKFIN items add the partials in split order (indexer_batch_proj.cuh).
__host__ __device__ constexpr int proj_units(int splits = policy::kProjSplits) {
  return kTcTiles * splits;
}
__host__ __device__ constexpr int proj_passes(int n_tokens) {
  return ceil_div(n_tokens, kTcPassTokens);
}
__host__ __device__ constexpr int proj_claim_base(int workers = policy::kProjWorkers,
                                                  int splits = policy::kProjSplits) {
  return imin(workers, proj_units(splits));
}
__host__ __device__ constexpr int proj_static_unit(int worker, int workers = policy::kProjWorkers,
                                                   int splits = policy::kProjSplits) {
  return worker < proj_claim_base(workers, splits) ? worker : -1;
}
struct ProjUnit {
  int tile, split, page0, npages;
};
__host__ __device__ constexpr ProjUnit proj_unit_decode(int u, int splits = policy::kProjSplits) {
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
__host__ __device__ inline TopkUnit topk_unit_of_request(int past, int n_tokens, int b, int k) {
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
  return topk_unit_of_request(s.past[b], s.n_tokens, b, u - s.topk_prefix[i]);
}

// Rows SCORE writes and TOPK clears (the histogram rows are zero outside a call).
__host__ __device__ constexpr bool score_writes_hist(int past, int t) {
  return request_scored(past) && token_counted(token_blocks(past, t));
}
__host__ __device__ constexpr bool score_writes_group_max(int past) {
  return request_any_long(past);
}
// The TOPK paths that read the SCORE rows of a token (the CPU layout check's predicates): compact
// and quarter rows read the coarse / fine histograms, streaming rows the group maxima.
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

// The entry split by the segment's request-count range (segment.h: every call of this instance
// has B = SegRange::kBMin .. kBMax; SegRange::b / n give the compiler that range as an assumption).
// Part 1, before the entry barrier (one warp): the request table in one round trip, the traps
// (the table's shape, the segment's check_call, the capacities of batch_shape_fits, the request
// ids, the partial scratch), and the words the first phase reads (n_tokens, n_requests; past and
// rid of every request). Part 2, after the barrier (the same warp, its registers): the derived
// words (SCORE width, LPT order, unit / key prefixes, sums) with batch_shape_fill's values; their
// readers wait for the warp's arrival on a named barrier.
using SegRange = m3batch::seg::ThisRange;
static_assert(SegRange::kBMax <= 32, "one request slot per lane of the entry warp");
struct TableWords {
  int n_tokens, n_requests, past, rid; // lane l: slot l
};
__device__ inline TableWords batch_shape_early_warp(BatchShape &s, const m3ia::IndexerBatchArgs &a,
                                                    int lane) {
  constexpr unsigned kAll = 0xffffffffu;
  const int32_t *words = reinterpret_cast<const int32_t *>(a.requests);
  TableWords t;
  t.n_tokens = __ldcg(words + m3batch::kWordNTokens);
  t.n_requests = __ldcg(words + m3batch::kWordNRequests);
  t.past = __ldcg(words + m3batch::kWordPast + lane);
  t.rid = __ldcg(words + m3batch::kWordReqId + lane);
  m3batch::check_table_shape(t.n_tokens, t.n_requests);
  SegRange::check_call(t.n_tokens, t.n_requests);
  const int B = SegRange::b(t.n_requests);
  // the capacity checks (batch_shape_fits, the request ids, the partial scratch), lane-parallel
  const PrivLayout l = priv_layout(a);
  bool bad = false;
  int64_t kw = 0;
  if (lane < B) {
    bad = t.past < 0 || t.past > l.max_context || t.rid < 0 || t.rid >= a.max_requests;
    s.past[lane] = t.past;
    s.rid[lane] = t.rid;
    kw = m3batch::index_key_words(t.past);
  }
#pragma unroll
  for (int o = 1; o < SegRange::kBMax; o <<= 1) // the requests sit in lanes 0 .. kBMax - 1
    kw += __shfl_xor_sync(kAll, kw, o);
  if (lane == 0) {
    bad |= kw > l.index_key_capacity || a.proj_partial_scratch == nullptr ||
           a.proj_partial_bytes < proj_partial_bytes(policy::kProjSplits);
    s.n_tokens = t.n_tokens;
    s.n_requests = t.n_requests;
  }
  if (__any_sync(kAll, bad))
    __trap();
  return t;
}
// Part 2: the derived words of batch_shape_fill from part 1's registers (B <= kBMax <= 32: one
// request per lane; warp sums and scans over the lanes 0 .. kBMax - 1 that hold the requests).
__device__ inline void batch_shape_late_warp(BatchShape &s, const TableWords &t, int workers,
                                             int lane) {
  constexpr unsigned kAll = 0xffffffffu;
  const int B = SegRange::b(t.n_requests);
  const int n_tokens = SegRange::n(t.n_tokens);
  const bool live = lane < B;
  const int past = live ? t.past : 0;
  int64_t cs = live ? int64_t(past) + kTokensPerRequest : 0;
#pragma unroll
  for (int o = 1; o < SegRange::kBMax; o <<= 1)
    cs += __shfl_xor_sync(kAll, cs, o);
  int width = policy::kScoreFallbackWidth; // when no width gives every worker a unit
#pragma unroll 1
  for (int w = kScoreMaxWidth; w >= 32; w >>= 1) {
    int units = live ? request_score_units(past, w) : 0;
#pragma unroll
    for (int o = 1; o < SegRange::kBMax; o <<= 1)
      units += __shfl_xor_sync(kAll, units, o);
    units = __shfl_sync(kAll, units, 0); // every lane takes lane 0's total (a uniform break)
    if (units >= policy::kScoreMinUnitsPerWorker * workers) {
      width = w;
      break;
    }
  }
  const int u = live ? request_score_units(past, width) : 0;
  // LPT ranks: (units desc, slot asc)
  int rank = 0;
#pragma unroll 1
  for (int j = 0; j < B; ++j) {
    const int uj = __shfl_sync(kAll, u, j);
    rank += int(uj > u || (uj == u && j < lane));
  }
  if (live)
    s.lpt[rank] = lane;
  __syncwarp();
  // prefixes: SCORE / TOPK units in LPT order, key words in slot order (inclusive scans)
  int pu = 0, pt = 0;
  int64_t pk = 0;
  if (live) {
    const int b = s.lpt[lane];
    pu = request_score_units(s.past[b], width);
    pt = request_topk_units(s.past[b], n_tokens);
    pk = m3batch::index_key_words(past);
  }
#pragma unroll
  for (int o = 1; o < SegRange::kBMax; o <<= 1) {
    const int ou = __shfl_up_sync(kAll, pu, o), ot = __shfl_up_sync(kAll, pt, o);
    const int64_t ok = __shfl_up_sync(kAll, pk, o);
    if (lane >= o) {
      pu += ou;
      pt += ot;
      pk += ok;
    }
  }
  if (lane == 0) {
    s.unit_prefix[0] = 0;
    s.topk_prefix[0] = 0;
    s.key_prefix[0] = 0;
  }
  if (live) {
    s.unit_prefix[lane + 1] = pu;
    s.topk_prefix[lane + 1] = pt;
    s.key_prefix[lane + 1] = pk;
  }
  __syncwarp();
  if (lane == 0) {
    s.context_sum = cs;
    s.score_width = width;
    s.score_units = s.unit_prefix[B];
    s.topk_units = s.topk_prefix[B];
    s.key_words = s.key_prefix[B];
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
