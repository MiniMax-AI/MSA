#pragma once
// Rank-0 multi-request indexer: everything derived from the request table (per-request score
// geometry, token paths, LPT order, PROJ items, SCORE / TOPK units) and the claim / exit protocol.
// Every CTA derives the same values at entry from the same words; nothing here is written by the
// host besides the request table. Host-includable for the CPU tests.
#include "indexer_batch_policy.h"
#include "moe_m3_abi.h"
#include "segment.h"

namespace m3idxb {

__host__ __device__ constexpr int imin(int a, int b) { return a < b ? a : b; }
__host__ __device__ constexpr int imax(int a, int b) { return a > b ? a : b; }
__host__ __device__ constexpr int ceil_div(int a, int b) { return (a + b - 1) / b; }

// the word of fine bin `bin` ((key >> 16) & 2047) in a token's compact fine histogram row
// (kFineCompactBins words): bins interleaved over the row's 64 lines of 128 B (bin b at word (b mod
// 64) * 32 + b / 64), so that neighbouring bins, where a row's keys concentrate, lie on different
// L2 lines (SCORE's reductions into one line serialize at its L2 slice). A bijection of [0, 2048):
// every bin keeps its own word, the row's bytes and size do not change. Writers: SCORE's fine
// reductions (indexer_batch_score.cuh store_and_count / store_and_count2); readers: the compact
// select's fine digit (indexer_batch_topk.cuh topk_select_digit_fine); topk_clear_rows clears the
// whole row.
__host__ __device__ constexpr uint32_t fine_word(uint32_t bin) {
  return ((bin & 63u) << 5) | (bin >> 6);
}
__host__ __device__ constexpr bool fine_word_bijective() {
  // the inverse (word & 31) * 64 + word / 32 recovers every bin (a bijection of [0, 2048)), and
  // bin b lies on line b mod 64 (any 64 consecutive bins on 64 different lines)
  for (uint32_t b = 0; b < 2048u; ++b) {
    const uint32_t w = fine_word(b);
    if (w >= 2048u || (w & 31u) * 64u + (w >> 5) != b || (w >> 5) != (b & 63u))
      return false;
  }
  return true;
}
static_assert(kFineCompactBins == 2048 && fine_word(0) == 0u && fine_word(2047) == 2047u &&
                  fine_word_bijective(),
              "the fine bins interleaved over the row's 64 lines (a bijection of the row)");

// ---------------------------------------------------------------------------------------------
// Token and request classification (C_t = blocks visible to token t = (past + t) / 16 + 1).
enum TokenPath : int {
  kPathTrivial = 0,   // C <= 128: ids are 0 .. C - 1, no SCORE input
  kPathCompact = 1,   // 128 < C <= policy::kCompactMaxBlocks, one unit: rank or radix select
  kPathQuarter = 2,   // four units of the split policy (no call of this segment, kSegQuarter)
  kPathStreaming = 3, // C > policy::kCompactMaxBlocks: streaming select over the group maxima
};

__host__ __device__ constexpr int token_blocks(int past, int t) {
  return m3batch::row_blocks(past, t);
}
// quarter units (policy topk_split: calls of at most kTopkSplitMaxTokens = 16 tokens) exist in no
// call of the segment (B 5..8: N >= 40), so the classification does not test for them and the
// quarter path is not compiled (topk_unit_run)
constexpr bool kSegQuarter =
    kTokensPerRequest * m3batch::seg::ThisRange::kBMin <= policy::kTopkSplitMaxTokens;
static_assert(!kSegQuarter, "no quarter TOPK unit in the segment's calls (N >= 40 > 16)");
__host__ __device__ constexpr int token_path(int blocks, int n_tokens) {
  return blocks > policy::kCompactMaxBlocks                        ? kPathStreaming
         : kSegQuarter && policy::topk_split(n_tokens, blocks) > 1 ? kPathQuarter
         : blocks > kTrivialMaxBlocks                              ? kPathCompact
                                                                   : kPathTrivial;
}
__host__ __device__ constexpr int token_units(int path) {
  return kSegQuarter && path == kPathQuarter ? kTopkSplit : 1;
}
// SCORE counts the coarse / fine histogram row of token t only for the radix paths that read it:
// a compact row of at most kRankMaxBlocks blocks takes the rank select (topk_select_rank, keys
// only), so its row is neither counted nor cleared.
constexpr int kRankMaxBlocks = kConsumerThreads;
__host__ __device__ constexpr bool token_counted(int blocks) {
  return blocks > kRankMaxBlocks && blocks <= policy::kCompactMaxBlocks;
}
static_assert(kRankMaxBlocks > kTrivialMaxBlocks, "the rank select serves compact rows only");
// Some token of the request streams: SCORE writes the group maxima of all eight rows and keeps
// 128-key (key-major) units for the request.
__host__ __device__ constexpr bool request_any_long(int past) {
  return token_blocks(past, kTokensPerRequest - 1) > policy::kCompactMaxBlocks;
}
// Every token's row is longer than kIdxLongMinBlocks (m3batch::is_long); not a path rule here (the
// streaming path starts above policy::kCompactMaxBlocks) and no kernel code reads it.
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
// a SCORE width is 128 or 256 keys (call_score_width and batch_shape_fill_warp8's rule choose
// kScoreMinWidth = 128 or 256 = kMaxUnitKeys, request_score_width keeps 128 or the call's width), a
// power of two, so the unit count is a shift of the rounded-up key count (no integer division by
// the runtime width on the SCORE -> TOPK hand-off, score_arrive_complete / topk_request_ready /
// topk_request_wait); the same value for both widths (keys >= 0)
__host__ __device__ constexpr int score_width_log2(int w) { return w == 256 ? 8 : 7; }
__host__ __device__ constexpr int request_score_units(int past, int call_width) {
  return request_scored(past)
             ? (request_score_keys(past) + request_score_width(past, call_width) - 1) >>
                   score_width_log2(request_score_width(past, call_width))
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

// the narrowest SCORE unit width of a call is 128 keys (a call whose 32- or 64-key units would fit
// one round takes 128-key units, one round as well: every call of the segment's 4K rows), so the
// 32- and 64-key unit code is not instantiated
constexpr int kScoreMinWidth = 128;
static_assert(score_width_log2(128) == 7 && score_width_log2(256) == 8 && kScoreMinWidth == 128 &&
                  (1 << score_width_log2(kScoreMinWidth)) == kScoreMinWidth,
              "the SCORE widths 128 / 256 are the shift's powers of two");
// A record call: its SCORE units all fit one round (128-key units, below) and its TOPK units do not
// outnumber the CTAs that hold no SCORE unit in that round; its rank-select rows
// (kTrivialMaxBlocks < C <= kRankMaxBlocks, a row SCORE counts no histogram for) get their keys as
// tagged key records as well (indexer_batch_score.cuh readout, indexer_batch_topk.cuh
// topk_select_rank), and its 128-key units take the key-major readout: SCORE and TOPK take the same
// call-uniform test. The test assigns no unit to a CTA; every TOPK unit of every call is claimed
// from the ticketed queue. In such a call a request whose rows are all trivial or rank-select rows
// is TOPK-claimable once its SCORE units are all claimed (indexer_batch_topk.cuh
// topk_request_ready).
__host__ __device__ inline bool score_rec_call(const BatchShape &s) {
  return s.score_units <= kGrid && kGrid - s.score_units >= s.topk_units;
}
// The record call's premise: every SCORE unit of a record call is a 128-key unit, so the record
// stores of its 128-key readout (the key-major score::unit_mma_readout_km128, which every unit of a
// record call takes; readout<4> in the other calls) cover every rank-select row of such a call.
// call_score_width (and batch_shape_fill_warp8's warp form of its rule) takes 256-key units only
// when the call's 256-key units number at least kScoreMinUnitsPerWorker x workers
// (workers = kGrid), i.e. more than kGrid, and then score_units > kGrid: not a record call (a
// request with a streaming token keeps 128-key units in any call, request_score_width)
static_assert(policy::kScoreMinUnitsPerWorker * kGrid > kGrid && kScoreMinWidth == 128,
              "a record call (score_units <= kGrid) has 128-key SCORE units only");
__host__ __device__ constexpr bool rank_rec_row(int blocks) {
  return blocks > kTrivialMaxBlocks && blocks <= kRankMaxBlocks;
}
// word 3 of the key records. The records live in the fine histogram words, a region the other
// calls' kernels write as u32 bin counts (at most 2^16 per bin), where a plain epoch tag could
// equal a payload; a valid record holds {key, key, epoch, kRecCheck} and the reader compares words
// 2 / 3 with one 64-bit test. kRecCheck is a NaN as FP32 and as both BF16 halves and above every
// count, so no finite payload of those formats equals words 2 / 3; word 2 keeps the whole 32-bit
// epoch (no truncation); the cleared record {0, 0, 0, 0} never validates.
constexpr uint32_t kRecCheck = 0xFFFFFFFFu;
static_assert((kRecCheck & 0x7F800000u) == 0x7F800000u && (kRecCheck & 0x007FFFFFu) != 0u &&
                  (kRecCheck >> 16) > 0xFF80u && (kRecCheck & 0xFFFFu) > 0xFF80u &&
                  kRecCheck > (1u << 16),
              "the check word is an FP32 NaN, two BF16 NaNs and above every bin count");
__host__ __device__ inline int call_score_width(const int *past, int B, int workers) {
  // the narrowest width of 128 whose units fit one round of the workers (no 32- or 64-key units)
  for (int w = kScoreMinWidth; w <= 128; w <<= 1) {
    int units = 0;
    for (int b = 0; b < B; ++b)
      units += request_score_units(past[b], w);
    if (units <= workers)
      return w;
  }
  int width = kScoreMinWidth;
  for (int w = 256; w >= kScoreMinWidth; w >>= 1) {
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
// fill uses it; the warp fill computes the same ranks with one request per lane.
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

// Scalar fill: the sequential form of the warp fill batch_shape_fill_warp8 (the same shape for the
// same table).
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
// the units of a request with a streaming token (streaming rows first, then the others, each
// token's units in order), out of line on the device (the loop below), so the decode's common path
// (every request without a streaming token: unit k is token k) stays contiguous at its call sites
// (index_tail's dry-TOPK test, topk_unit_run) instead of carrying two inlined copies of the sixteen
// classifications, which that path does not need; the same unit for every (past, k)
#if defined(__CUDACC__)
#define IDXB_DEVICE_NOINLINE __noinline__
#else
#define IDXB_DEVICE_NOINLINE
#endif
static __host__ __device__ IDXB_DEVICE_NOINLINE TopkUnit topk_unit_of_long_request(int past,
                                                                                   int n_tokens,
                                                                                   int b, int k) {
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
__host__ __device__ inline TopkUnit topk_unit_of_request(int past, int n_tokens, int b, int k) {
  // a request without a streaming token (its last token's row, the longest, is compact or
  // trivial) has its tokens in order, one unit each (no quarter units in the segment's
  // calls, !kSegQuarter): unit k is token k, the loop's result without its sixteen classifications
  static_assert(!kSegQuarter, "one TOPK unit per token");
  if (!request_any_long(past))
    return k < kTokensPerRequest ? TopkUnit{b, kTokensPerRequest * b + k, 0,
                                            token_path(token_blocks(past, k), n_tokens)}
                                 : TopkUnit{b, -1, -1, -1};
  return topk_unit_of_long_request(past, n_tokens, b, k);
}
// every request of the segment's calls has kTokensPerRequest TOPK units (one per token: token_units
// is 1 for every path without the quarter path, !kSegQuarter), so the shape's topk_prefix is
// i x kTokensPerRequest and TOPK unit u belongs to the request at LPT position
// u / kTokensPerRequest, unit k = u % kTokensPerRequest of it (no binary search over the prefix: no
// dependent shared loads on every TOPK unit's decode and on thread 0's claim polls)
static_assert(!kSegQuarter && token_units(kPathTrivial) == 1 && token_units(kPathCompact) == 1 &&
                  token_units(kPathStreaming) == 1 && kTokensPerRequest == 8,
              "one TOPK unit per token, eight per request");
__host__ __device__ constexpr int topk_request_pos(int u) { return u / kTokensPerRequest; }
__host__ __device__ inline TopkUnit topk_unit_decode(const BatchShape &s, int u) {
  const int i = topk_request_pos(u);
  const int b = s.lpt[i];
  return topk_unit_of_request(s.past[b], s.n_tokens, b, u - kTokensPerRequest * i);
}

// Rows SCORE writes and TOPK clears (the histogram rows are zero outside a call).
__host__ __device__ constexpr bool score_writes_hist(int past, int t) {
  return request_scored(past) && token_counted(token_blocks(past, t));
}
__host__ __device__ constexpr bool score_writes_group_max(int past) {
  return request_any_long(past);
}
// The TOPK paths that read the SCORE rows of a token (the CPU layout check's predicates), per
// path: a compact row reads the coarse / fine histograms only when C > kRankMaxBlocks (smaller
// compact rows take the rank select over the keys or the key records, indexer_batch_topk.cuh
// topk_unit_run), streaming rows read the group maxima.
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

// The receive call's slot epochs (advance_receive_epochs' words and values) in two halves on
// separate threads of the entry: the attention epoch advances by one and the MoE epoch takes it
// (independent of the call's B); the use count of the call's B advances by one in the main IA
// arena and is written into the MoE arena.
__host__ __device__ inline uint32_t advance_slot_epoch_attn(uint8_t *ia_main, uint8_t *moe_arena,
                                                            int cta) {
  uint32_t *epoch_attn = reinterpret_cast<uint32_t *>(ia_main + m3ia::arena::kEpochAttn) + cta;
  const uint32_t e = imb_ld_relaxed(epoch_attn) + 1u;
  imb_st_relaxed(epoch_attn, e);
  imb_st_relaxed(reinterpret_cast<uint32_t *>(moe_arena + m3moe::arena::kEpochMoe) + cta, e);
  return e;
}

#if defined(__CUDACC__)
// The table words of a lane: the counts and the lane's kLaneSlots request slots (the table always
// holds kMaxB slots: words beyond the call's B are read and not used), loaded at once (one round
// trip).
// request slots per lane of the warp fill: the segment's largest B (8) fits one slot, so the second
// slot of the generic two-slot fill (B up to 64) is not compiled
constexpr int kLaneSlots = (m3batch::seg::ThisRange::kBMax + 31) / 32;
static_assert(kLaneSlots >= 1 && kLaneSlots <= 2 &&
                  32 * kLaneSlots >= m3batch::seg::ThisRange::kBMax,
              "the segment's requests fit the lanes' slots");

// the warp fill of the segment's calls (B <= kSegLanes requests), called by batch_shape_load_warp:
// one request per lane of lanes 0 .. B - 1, the SCORE unit counts of the 128 / 256-key widths
// reduced together over the eight lanes and the width chosen from them by call_score_width's rule,
// the LPT ranks from eight shuffles, the prefixes by three-level scans (the shape the sequential
// call_score_width and prefix rules give for the same table); a table of more requests traps.
constexpr int kSegLanes = 8;
static_assert(m3batch::seg::ThisRange::kBMax <= kSegLanes && kScoreMinWidth == 128 &&
                  policy::kScoreMinUnitsPerWorker == 2,
              "one request per lane of eight; the widths 128 / 256");
__device__ inline void batch_shape_fill_warp8(BatchShape &s, int n_tokens, int B, int past_l,
                                              int rid_l, int workers, int lane) {
  constexpr unsigned kAll = 0xffffffffu;
  const bool in = lane < B;
  const int p = in ? past_l : 0;
  if (in) {
    s.past[lane] = p;
    s.rid[lane] = rid_l;
  }
  int64_t cs = in ? int64_t(p) + kTokensPerRequest : 0;
  int u128 = in ? request_score_units(p, 128) : 0;
  int u256 = in ? request_score_units(p, 256) : 0;
  // sums over lanes 0 .. 7 (xor within each eight-lane group; lanes 8 .. 31 hold zeros)
#pragma unroll
  for (int o = kSegLanes / 2; o > 0; o >>= 1) {
    cs += __shfl_xor_sync(kAll, cs, o);
    u128 += __shfl_xor_sync(kAll, u128, o);
    u256 += __shfl_xor_sync(kAll, u256, o);
  }
  // call_score_width (no 64-key units): 128 when its units fit one round of the workers, else 256
  // when it gives every worker two units, else 128
  const int width = u128 <= workers                                     ? 128
                    : u256 >= policy::kScoreMinUnitsPerWorker * workers ? 256
                                                                        : 128;
  const int u = in ? request_score_units(p, width) : 0;
  // LPT ranks: (units desc, slot asc)
  int rank = 0;
#pragma unroll
  for (int j = 0; j < kSegLanes; ++j) {
    const int uj = __shfl_sync(kAll, u, j);
    rank += int(j < B && (uj > u || (uj == u && j < lane)));
  }
  if (in)
    s.lpt[rank] = lane;
  __syncwarp();
  // prefixes: SCORE / TOPK units in LPT order, key words in slot order (inclusive scans)
  int pu = 0, pt = 0;
  int64_t pk = 0;
  if (in) {
    const int b = s.lpt[lane], pb = s.past[b];
    pu = request_score_units(pb, width);
    pt = request_topk_units(pb, n_tokens);
    pk = m3batch::index_key_words(p);
  }
#pragma unroll
  for (int o = 1; o < kSegLanes; o <<= 1) {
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
  if (in) {
    s.unit_prefix[lane + 1] = pu;
    s.topk_prefix[lane + 1] = pt;
    s.key_prefix[lane + 1] = pk;
  }
  const int last = B > 0 ? B - 1 : 0;
  const int su = __shfl_sync(kAll, pu, last), st = __shfl_sync(kAll, pt, last);
  const int64_t sk = __shfl_sync(kAll, pk, last);
  if (lane == 0) {
    s.n_tokens = n_tokens;
    s.n_requests = B;
    s.context_sum = cs;
    s.score_width = width;
    s.score_units = B > 0 ? su : 0;
    s.topk_units = B > 0 ? st : 0;
    s.key_words = B > 0 ? sk : 0;
  }
  __syncwarp();
}

// One warp, entry of a CTA: the call's shape from the request table (batch_shape_fill_warp8; a
// table of more than kSegLanes requests traps), then the capacity checks of the plan: a table the
// arena or the partial scratch cannot hold, or a request id outside the block tables, traps before
// any work.
__device__ inline void batch_shape_load_warp(BatchShape &s, const m3ia::IndexerBatchArgs &a,
                                             int workers, int lane) {
  const int32_t *words = reinterpret_cast<const int32_t *>(a.requests);
  // the call's words and request slot `lane` (the segment's calls have at most eight)
  const int n_tokens = __ldcg(words + m3batch::kWordNTokens);
  const int B = __ldcg(words + m3batch::kWordNRequests);
  const int past_l = __ldcg(words + m3batch::kWordPast + lane);
  const int rid_l = __ldcg(words + m3batch::kWordReqId + lane);
  m3batch::check_table_shape(n_tokens, B);
  if (B > kSegLanes) // a request count beyond the segment's range (the host never sends one here)
    __trap();
  batch_shape_fill_warp8(s, n_tokens, B, past_l, rid_l, workers, lane);
  // the capacity checks (batch_shape_fits, the request ids, the partial scratch), lane-parallel
  const PrivLayout l = priv_layout(a);
  bool bad = false;
  if (lane < s.n_requests)
    bad |= s.past[lane] < 0 || s.past[lane] > l.max_context || s.rid[lane] < 0 ||
           s.rid[lane] >= a.max_requests;
  if (lane == 0)
    bad |= !m3batch::table_shape_valid(s.n_tokens, s.n_requests) ||
           s.key_words > l.index_key_capacity || a.proj_partial_scratch == nullptr ||
           a.proj_partial_bytes < proj_partial_bytes(policy::kProjSplits);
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
  return true;
}

} // namespace m3idxb
