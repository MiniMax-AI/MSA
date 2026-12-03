#pragma once
// Rank-0 multi-request indexer: everything derived from the request table (per-request score
// geometry, token paths, LPT order, PROJ items, SCORE / TOPK units) and the claim / exit protocol.
// Every CTA derives the same values at entry from the same words; nothing here is written by the
// host besides the request table. Host-includable for the CPU tests.
#include "indexer_batch_policy.h"
#include "segment.h"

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
};

__host__ __device__ constexpr int token_blocks(int past, int t) {
  return m3batch::row_blocks(past, t);
}
__host__ __device__ constexpr int token_path(int blocks, int n_tokens) {
  return blocks > kIdxLongMinBlocks                 ? kPathStreaming
         : policy::topk_split(n_tokens, blocks) > 1 ? kPathQuarter
         : blocks > kTrivialMaxBlocks               ? kPathCompact
                                                    : kPathTrivial;
}
__host__ __device__ constexpr int token_units(int path) {
  return path == kPathQuarter ? kTopkSplit : 1;
}
// SCORE counts the coarse / fine histogram row of token t only for the radix paths.
__host__ __device__ constexpr bool token_counted(int blocks) {
  return blocks > kTrivialMaxBlocks && blocks <= kIdxLongMinBlocks;
}
// Some token of the request has its histogram row counted (C_t is non-decreasing in t, the counted
// tokens an interval: some t counts iff C_7 > kTrivialMaxBlocks and C_0 <= kIdxLongMinBlocks).
__host__ __device__ constexpr bool request_counted(int past) {
  return token_blocks(past, kTokensPerRequest - 1) > kTrivialMaxBlocks &&
         token_blocks(past, 0) <= kIdxLongMinBlocks;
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
__host__ __device__ constexpr int request_score_keys(int past) {
  return kIdxCentroids * m3batch::blocks_of(past);
}
__host__ __device__ constexpr int request_score_width(int past, int call_width) {
  return request_any_long(past) ? 128 : call_width;
}
__host__ __device__ constexpr int request_score_units(int past, int call_width) {
  if (!request_scored(past))
    return 0;
  const int keys = request_score_keys(past), w = request_score_width(past, call_width);
  // the unit widths are 32, 64 or 128 keys: constant divisors (no integer division by a run-time
  // value on the SCORE ticket's path), the generic form otherwise
  return w == 128  ? ceil_div(keys, 128)
         : w == 64 ? ceil_div(keys, 64)
         : w == 32 ? ceil_div(keys, 32)
                   : ceil_div(keys, w);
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
  int width = 32;
  for (int w = 128; w >= 32; w >>= 1) {
    int units = 0;
    for (int b = 0; b < B; ++b)
      units += request_score_units(past[b], w);
    if (units >= policy::score_min_units(workers)) {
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
#pragma unroll 1
  for (int t = 0; t < kTokensPerRequest; ++t)
    u += token_units(token_path(token_blocks(past, t), n_tokens));
  return u;
}

// Scalar fill (the host form of the shape; the kernel fills with batch_shape_head_warp and
// batch_shape_tail_warp).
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
// Every call of this segment has N <= ThisRange::kNMax <= kTcPassTokens tokens: one PROJ pass
// (proj_passes is 1 on its whole range; the unit loops below take it as a constant).
constexpr bool kSingleProjPass = m3batch::seg::ThisRange::kNMax <= kTcPassTokens;
__host__ __device__ constexpr int proj_passes(int n_tokens) {
  return ceil_div(n_tokens, kTcPassTokens);
}
// The passes of a call of this segment: the constant 1 (kSingleProjPass; the entry traps a call
// whose B is outside the segment's range before any PROJ code runs).
__host__ __device__ constexpr int proj_call_passes(int n_tokens) {
  return kSingleProjPass ? 1 : proj_passes(n_tokens);
}
static_assert(kSingleProjPass && proj_passes(m3batch::seg::ThisRange::kNMax) == 1 &&
                  proj_passes(m3batch::seg::ThisRange::kNMin) == 1,
              "one PROJ pass on the segment's whole token range");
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
// Unit u -> (tile, split): the K head's splits first (units 0 .. splits - 1, on workers
// 0 .. splits - 1, below every lookahead NORM token CTA kGrid - N .. kGrid - 1 of the segment, so
// the K tile's weight pages are never deferred behind a token), then the 16 Q tiles split-major.
__host__ __device__ constexpr ProjUnit proj_unit_decode(int u, int splits = policy::kProjSplits) {
  const int tile = u < splits ? kTcTiles - 1 : (u - splits) % (kTcTiles - 1);
  const int split = u < splits ? u : (u - splits) / (kTcTiles - 1);
  return ProjUnit{tile, split, split * kTcPagesK / splits,
                  (split + 1) * kTcPagesK / splits - split * kTcPagesK / splits};
}
__host__ __device__ constexpr bool proj_unit_decode_bijective(int splits) {
  for (int t = 0; t < kTcTiles; ++t)
    for (int sp = 0; sp < splits; ++sp) {
      int hits = 0;
      for (int u = 0; u < kTcTiles * splits; ++u) {
        const ProjUnit pu = proj_unit_decode(u, splits);
        hits += (pu.tile == t && pu.split == sp) ? 1 : 0;
      }
      if (hits != 1)
        return false;
    }
  return true;
}
static_assert(proj_unit_decode_bijective(policy::kProjSplits),
              "unit -> (tile, split) is a bijection on 17 kProjSplits units");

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
  // rolled loops: the decode is inlined at several places of the kernel, and every copy of its
  // code is fetched cold at a call's start
#pragma unroll 1
  for (int pass = 0; pass < 2; ++pass) {
#pragma unroll 1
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

// The warp fill in two halves (the entry's critical path keeps only the table read and the capacity
// checks; the derived fields follow while the CTA's NORM copies are in flight).
// Head, one warp at entry: every word the call needs in one round of L2 reads (lane l: requests
// l, l + 32), the per-request words into s (past, rid), N and B, then the checks: the table's
// shape, the segment's B range, the pasts against max_context, the ids against max_requests and
// the PROJ partial scratch (a violation traps before any work). The context sum, the key-word
// total and the index-key capacity check follow in the tail.
// Request slots per lane of the shape warps: every call of this segment has B <= ThisRange::kBMax
// requests (the head warp traps any other call before a reader of the shape), so lanes
// l + 32 k, k < kReqHalves, cover them (one slot per lane for B <= 32).
constexpr int kReqHalves = (m3batch::seg::ThisRange::kBMax + 31) / 32;
static_assert(kReqHalves >= 1 && kReqHalves <= 2 &&
                  32 * kReqHalves >= m3batch::seg::ThisRange::kBMax,
              "the shape warps' request slots cover the segment's request counts");
// The launch words the head reads (HeadWords): its caller loads them before the table's round trip
// (the table pointer as a constant-bank operand, the tests' words through a generic pointer to the
// launch, so that they are memory loads issued in program order); as constant-bank operands ptxas
// would place them where the tests use them, behind the table's words and the tests' branches - one
// more constant-cache round trip after the table's on the entry's slowest role (consumer warp 0).
struct HeadWords {
  const int32_t *words; // the request table
  int32_t max_context, max_requests;
  const float *partial_scratch;
  uint64_t partial_bytes;
};
// t: the table pointer (read by the caller as a constant-bank operand, the table loads' only
// launch dependency); a: the launch's batch arguments through the generic pointer.
__device__ __forceinline__ HeadWords head_words(const int32_t *t, const m3ia::IndexerBatchArgs &a) {
  return HeadWords{t, a.max_context, a.max_requests, a.proj_partial_scratch, a.proj_partial_bytes};
}
__device__ inline void batch_shape_head_warp(BatchShape &s, const HeadWords &h, int lane) {
  constexpr unsigned kAll = 0xffffffffu;
  static_assert(kMaxB <= 64, "two requests per lane");
  const int32_t *words = h.words;
  const int n_tokens = __ldcg(words + m3batch::kWordNTokens);
  const int B = __ldcg(words + m3batch::kWordNRequests);
  // the segment's calls have B <= ThisRange::kBMax requests (a call outside the range traps
  // below): kReqHalves request slots per lane (lane l: requests l, l + 32, ..)
  int past[2] = {0, 0}, rid[2] = {0, 0};
#pragma unroll
  for (int k = 0; k < kReqHalves; ++k) {
    past[k] = __ldcg(words + m3batch::kWordPast + lane + 32 * k);
    rid[k] = __ldcg(words + m3batch::kWordReqId + lane + 32 * k);
  }
  m3batch::check_table_shape(n_tokens, B);
  bool bad = false;
#pragma unroll
  for (int k = 0; k < kReqHalves; ++k) {
    const int b = lane + 32 * k;
    if (b < B) {
      s.past[b] = past[k];
      s.rid[b] = rid[k];
      bad |= past[k] < 0 || past[k] > h.max_context || rid[k] < 0 || rid[k] >= h.max_requests;
    }
  }
  // the segment's request-count range (B 9 .. 16, segment.h; N = 8 B is checked with the table
  // shape): a call outside it traps with the capacity checks below, as ThisRange::check_call
  // would - the NORM issuer's first copies (norm_issue_first) assume that every token below
  // ThisRange::kNMin exists
  using Range = m3batch::seg::ThisRange;
  static_assert(Range::kBounded && Range::kNMin == kTokensPerRequest * Range::kBMin,
                "the segment's range bounds B (and so N = 8 B)");
  if (lane == 0)
    bad |= !m3batch::table_shape_valid(n_tokens, B) || B < Range::kBMin || B > Range::kBMax ||
           h.partial_scratch == nullptr ||
           h.partial_bytes < proj_partial_bytes(policy::kProjSplits);
  if (__any_sync(kAll, bad))
    __trap();
  if (lane == 0) {
    s.n_tokens = n_tokens;
    s.n_requests = B;
  }
  // (the context sum, the key-word total and the index-key capacity check: batch_shape_tail_warp,
  // in every call with index work, before any reader of them - off the entry's critical warp)
  __syncwarp();
}

// Tail, the same warp later (s.n_tokens, s.n_requests, s.past from the head): the SCORE width,
// LPT order, the unit / key prefixes, the context sum and the key-word total (the values of the
// scalar batch_shape_fill), then the index-key capacity check.
__device__ inline void batch_shape_tail_warp(BatchShape &s, const m3ia::IndexerBatchArgs &a,
                                             int workers, int lane) {
  constexpr unsigned kAll = 0xffffffffu;
  const int n_tokens = s.n_tokens, B = s.n_requests;
  // B <= ThisRange::kBMax (the head warp trapped any other call): kReqHalves request slots per
  // lane
  int past[2] = {0, 0};
#pragma unroll
  for (int k = 0; k < kReqHalves; ++k)
    past[k] = lane + 32 * k < B ? s.past[lane + 32 * k] : 0;
  // the context sum (late_ctas): sum over the requests of past + 8
  int64_t cs = 0;
#pragma unroll
  for (int k = 0; k < kReqHalves; ++k)
    if (lane + 32 * k < B)
      cs += int64_t(past[k]) + kTokensPerRequest;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    cs += __shfl_xor_sync(kAll, cs, o);
  // the widest SCORE unit of 128 / 64 / 32 keys that still gives policy::score_min_units(workers)
  // units (the three unit sums in one set of warp sums)
  int u3[3] = {0, 0, 0};
#pragma unroll
  for (int k = 0; k < kReqHalves; ++k)
    if (lane + 32 * k < B) {
      u3[0] += request_score_units(past[k], 128);
      u3[1] += request_score_units(past[k], 64);
      u3[2] += request_score_units(past[k], 32);
    }
#pragma unroll 1
  for (int o = 16; o > 0; o >>= 1) {
    u3[0] += __shfl_xor_sync(kAll, u3[0], o);
    u3[1] += __shfl_xor_sync(kAll, u3[1], o);
    u3[2] += __shfl_xor_sync(kAll, u3[2], o);
  }
  const int need = policy::score_min_units(workers);
  const int width = u3[0] >= need ? 128 : u3[1] >= need ? 64 : 32;
  int u[2] = {0, 0};
#pragma unroll
  for (int k = 0; k < kReqHalves; ++k)
    u[k] = lane + 32 * k < B ? request_score_units(past[k], width) : 0;
  // LPT ranks: (units desc, slot asc)
  int rank[2] = {0, 0};
#pragma unroll 1
  for (int j = 0; j < B; ++j) {
    int uj = __shfl_sync(kAll, u[0], j & 31);
    if constexpr (kReqHalves > 1) {
      const int uj1 = __shfl_sync(kAll, u[1], j & 31);
      uj = j < 32 ? uj : uj1;
    }
#pragma unroll
    for (int k = 0; k < kReqHalves; ++k) {
      const int b = lane + 32 * k;
      rank[k] += int(uj > u[k] || (uj == u[k] && j < b));
    }
  }
#pragma unroll
  for (int k = 0; k < kReqHalves; ++k)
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
  for (int k = 0; k < kReqHalves; ++k) {
    if (32 * k >= B) // no request in this half (warp-uniform)
      break;
    const int i = lane + 32 * k;
    int pu = 0, pt = 0;
    int64_t pk = 0;
    if (i < B) {
      const int b = s.lpt[i];
      pu = request_score_units(s.past[b], width);
      pt = request_topk_units(s.past[b], n_tokens);
      pk = m3batch::index_key_words(s.past[i]);
    }
#pragma unroll 1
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
    s.score_width = width;
    s.score_units = s.unit_prefix[B];
    s.topk_units = s.topk_prefix[B];
    s.context_sum = cs;
    s.key_words = s.key_prefix[B];
    // the capacity check of the index keys (the head warp checked the table's shape, the range of
    // the call and the pasts / ids): a call whose key rows the arena cannot hold stops here, before
    // the consumers pass kShapeTailBar (no key-row access precedes it)
    if (s.key_words > priv_layout(a).index_key_capacity)
      __trap();
  }
  __syncwarp();
}

#endif

// Single exit point of a CTA: the kGrid-th exit of a call resets the call's claim set (the
// claim words of the next use of this slot with the same B start at zero).
__host__ __device__ inline bool cta_exit(uint32_t *claim_set_base, size_t line_words) {
  uint32_t *exit_w = claim_set_base + size_t(priv::kClaimExit) * line_words;
#if defined(__CUDA_ARCH__)
  // a release RMW (the CTA's claim-set accesses, and those ordered before it by the CTA's barriers,
  // precede it); only the kGrid-th arrival, which resets the set, needs the acquire: its RMW read
  // the last value of every earlier arrival's release sequence on the exit word, and the fence
  // behind it (fence.acq_rel.gpu, an acquire fence) completes the acquire pattern, so its reset
  // follows every CTA's claim-set accesses
  uint32_t old;
  asm volatile("atom.add.release.gpu.global.u32 %0, [%1], %2;"
               : "=r"(old)
               : "l"(exit_w), "r"(1u)
               : "memory");
  if (old + 1u != uint32_t(kGrid))
    return false;
  asm volatile("fence.acq_rel.gpu;" ::: "memory");
#else
  const uint32_t old = imb_atom_add(exit_w, 1u);
  if (old + 1u != uint32_t(kGrid))
    return false;
#endif
  for (int w = 0; w < priv::kClaimWords; ++w)
    imb_st_relaxed(claim_set_base + size_t(w) * line_words, 0u);
  return true;
}

} // namespace m3idxb
