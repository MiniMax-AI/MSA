/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// Exact TopK of one row: the 15 largest history-page scores (lower page wins ties) plus the
// local page, ascending. The order is the one of runtime_topk (ordered FP32 score, then lower
// page); only the search differs: the ordered score is bucketed in integer space, relative to
// the row minimum, in two 16-bit levels. Level 1 ranks (o - lo) >> shift; when the 15th and
// 16th candidates share a level-1 bucket, level 2 ranks the exact low bits (o - lo) & mask of
// that bucket's pages. Both levels together resolve the full 32-bit key, so the selection is
// exact for every score distribution with at most two passes over registers.
#pragma once

#include <climits>

#include "../common/sync.cuh"
#include "common/kernel/include/sm100_m3_decode_topk_runtime.hpp" // ordered_score

namespace mega_attention_b1_2::MEGA_ATTENTION_NS::topk {

namespace rt = cutlass::m3_decode::collective::runtime_topk;

constexpr int kMaxCandidates = 512; // threshold pass; more candidates take the bucket path

struct alignas(16) Scratch {
  uint64_t exact[kMaxCandidates];    // threshold pass: exact keys (ordered score << 32 | ~page)
  uint32_t cand[kConsumerWarps][16]; // per-warp top-16 keys, descending
  uint32_t slots[16];                // block top-16 keys, descending
  uint32_t lo[kConsumerWarps];
  uint32_t hi[kConsumerWarps];
  uint32_t count[kConsumerWarps];
  int selected[16];
  // kOrd selections (the local lists of CP4, the context-parallel indexer mode): sel_ord[r] = the
  // ordered score of selected[r] on the exact paths; sel_hist = 1 when the bucket path
  // (select_history) chose (sel_ord not written), 2 when the threshold paths' ranking lanes stored
  // their slot's LL record themselves (ll_dst set: slot r at ll_dst + 16 r as {ordered score, page
  // 4 i + ll_rank, ll_e}, one 128-bit store). ll_dst, ll_e and ll_rank are written by the caller's
  // thread 0 before the selection (its barriers publish them).
  uint32_t sel_ord[16];
  uint32_t sel_hist;
  uint8_t *ll_dst;
  uint64_t ll_e;
  int ll_rank;
};

// One CP4 LL record {w0, w1, e}: a single 128-bit relaxed system-scope store (as cp4::st_ll).
__device__ __forceinline__ void st_ll_rec(void *a, uint32_t w0, uint32_t w1, uint64_t e) {
  const uint64_t lo = uint64_t(w0) | (uint64_t(w1) << 32);
  asm volatile(
      "{\n\t.reg .b128 r;\n\tmov.b128 r, {%1, %2};\n\tst.relaxed.sys.global.b128 [%0], r;\n\t}" ::
          "l"(a),
      "l"(lo), "l"(e)
      : "memory");
}

// Ordered scores of pages tid + i * 256 (i < W, clamped to n - 1) from the tagged 8-byte score
// records; with poll, every load is re-issued until its record carries `tag` (all W loads stay in
// flight at once).
template <int W>
__device__ __forceinline__ void load_scores(const uint8_t *recs, uint32_t tag, bool poll, int n,
                                            int tid, uint32_t (&o)[W]) {
  // Pages >= n are not ranked (callers ignore their value): no load, so no thread polls a clamped
  // copy.
  uint2 r[W];
#pragma unroll
  for (int i = 0; i < W; ++i) {
    const int page = tid + i * kConsumerThreads;
    r[i] = page < n ? ld_rec64(recs + size_t(page) * 8) : make_uint2(0u, tag);
  }
  uint32_t pending = 0u;
#pragma unroll
  for (int i = 0; i < W; ++i)
    if (poll && r[i].y != tag)
      pending |= 1u << i;
  while (__any_sync(0xffffffffu, pending != 0u)) { // warp-uniform rounds (no divergent spin)
#pragma unroll
    for (int i = 0; i < W; ++i)
      if (pending & (1u << i))
        r[i] = ld_rec64(recs + size_t(tid + i * kConsumerThreads) * 8);
#pragma unroll
    for (int i = 0; i < W; ++i)
      if ((pending & (1u << i)) && r[i].y == tag)
        pending &= ~(1u << i);
  }
#pragma unroll
  for (int i = 0; i < W; ++i)
    o[i] = r[i].x;
}

// Descending bitonic sort of W (power of two) keys; every index is a compile-time constant, so
// the keys stay in registers.
template <int W> __device__ __forceinline__ void sort_desc(uint32_t (&a)[W]) {
#pragma unroll
  for (int k = 2; k <= W; k <<= 1) {
#pragma unroll
    for (int j = k >> 1; j > 0; j >>= 1) {
#pragma unroll
      for (int i = 0; i < W; ++i) {
        const int l = i ^ j;
        if (l > i) {
          const uint32_t x = a[i], y = a[l];
          const uint32_t big = max(x, y), small = min(x, y);
          const bool desc = (i & k) == 0;
          a[i] = desc ? big : small;
          a[l] = desc ? small : big;
        }
      }
    }
  }
}

// Block top-16 of 32-bit keys (0 = no candidate; valid keys are unique). All 256 consumer
// threads call; s.slots holds the result when this returns.
template <int W>
__device__ __forceinline__ void block_top16(uint32_t (&keys)[W], Scratch &s, int tid) {
  const int lane = tid & 31, warp = tid >> 5;
  sort_desc(keys);
  constexpr int kLive = W < 16 ? W : 16;
#pragma unroll
  for (int round = 0; round < 16; ++round) {
    const uint32_t winner = __reduce_max_sync(0xffffffffu, keys[0]);
    if (lane == 0)
      s.cand[warp][round] = winner;
    const bool won = keys[0] == winner;
#pragma unroll
    for (int i = 0; i < kLive - 1; ++i)
      keys[i] = won ? keys[i + 1] : keys[i];
    keys[kLive - 1] = won ? 0u : keys[kLive - 1];
  }
  consumer_sync();
  if (warp == 0) {
    const uint4 w = reinterpret_cast<const uint4 *>(s.cand)[lane];
    uint32_t run[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int round = 0; round < 16; ++round) {
      const uint32_t winner = __reduce_max_sync(0xffffffffu, run[0]);
      if (lane == 0)
        s.slots[round] = winner;
      const bool won = run[0] == winner;
#pragma unroll
      for (int i = 0; i < 3; ++i)
        run[i] = won ? run[i + 1] : run[i];
      run[3] = won ? 0u : run[3];
    }
  }
  consumer_sync();
}

__device__ __forceinline__ int key_page(uint32_t key) { return int(0xffffu - (key & 0xffffu)); }

// n = ranked history pages (16 <= n <= W * 256). Writes s.selected[0..14].
template <int W, bool kOrd>
__device__ __noinline__ void select_history(const uint8_t *recs, uint32_t tag, int n, Scratch &s) {
  const int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  uint32_t o[W];
  uint32_t lo = 0xffffffffu, hi = 0u;
  if constexpr (kOrd) {
    if (tid == 0)
      s.sel_hist = 1u;
  }
  load_scores<W>(recs, tag, false, n, tid, o); // complete: select_threshold saw every tag
#pragma unroll
  for (int i = 0; i < W; ++i) {
    const int page = tid + i * kConsumerThreads;
    o[i] = page < n ? rt::ordered_score(__uint_as_float(o[i])) : 0u;
    if (page < n) {
      lo = min(lo, o[i]);
      hi = max(hi, o[i]);
    }
  }
  lo = __reduce_min_sync(0xffffffffu, lo);
  hi = __reduce_max_sync(0xffffffffu, hi);
  if (lane == 0) {
    s.lo[warp] = lo;
    s.hi[warp] = hi;
  }
  consumer_sync();
#pragma unroll
  for (int w = 0; w < kConsumerWarps; ++w) {
    lo = min(lo, s.lo[w]);
    hi = max(hi, s.hi[w]);
  }
  const uint32_t range = hi - lo;
  const int shift = max(0, 16 - __clz(range)); // bit length of the range minus 16
  uint32_t keys[W];
#pragma unroll
  for (int i = 0; i < W; ++i) {
    const int page = tid + i * kConsumerThreads;
    keys[i] = page < n ? (((o[i] - lo) >> shift) << 16) | (~uint32_t(page) & 0xffffu) : 0u;
  }
  block_top16(keys, s, tid);
  const uint32_t boundary = s.slots[14] >> 16;
  if (shift == 0 || (s.slots[15] >> 16) != boundary) {
    // Level-1 buckets are exact, or the boundary bucket lies entirely inside the top 15.
    if (tid < 15)
      s.selected[tid] = key_page(s.slots[tid]);
    consumer_sync();
    return;
  }
  // The boundary bucket is shared by the 15th and the 16th candidate: rank its pages by the
  // exact low bits. Every page of a higher bucket is selected.
  int strict = 0;
  while (strict < 15 && (s.slots[strict] >> 16) > boundary)
    ++strict;
  if (tid < strict)
    s.selected[tid] = key_page(s.slots[tid]);
  const uint32_t mask = (1u << shift) - 1u; // shift in [1, 16]
#pragma unroll
  for (int i = 0; i < W; ++i) {
    const int page = tid + i * kConsumerThreads;
    const bool in = page < n && ((o[i] - lo) >> shift) == boundary;
    keys[i] = in ? (((o[i] - lo) & mask) << 16) | (~uint32_t(page) & 0xffffu) : 0u;
  }
  block_top16(keys, s, tid); // its first barrier orders every read of the level-1 slots
  if (tid >= strict && tid < 15)
    s.selected[tid] = key_page(s.slots[tid - strict]);
  consumer_sync();
}

// Threshold pass. T = the smallest over the eight warps of the warp's second-largest lane maximum:
// every warp holds two values >= T, so at least 16 pages score >= T and the top 15 all do. The
// pages >= T are compacted (exact 64-bit keys) and each one is ranked by counting the keys above
// it. Returns false (nothing selected) when more than kMaxCandidates pages reach T.
template <int W, bool kOrd>
__device__ __noinline__ bool select_threshold(const uint8_t *recs, uint32_t tag, bool poll, int n,
                                              Scratch &s) {
  const int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  if (tid == 0)
    s.count[0] = 0u; // compaction counter (read only after the first barrier)
  uint32_t o[W];
  uint32_t m = 0u;
  bool has = false;
  // Every record polled at once, from clamped (always valid) addresses.
  load_scores<W>(recs, tag, poll, n, tid, o);
#pragma unroll
  for (int i = 0; i < W; ++i) {
    const int page = tid + i * kConsumerThreads;
    o[i] = page < n ? rt::ordered_score(__uint_as_float(o[i])) : 0u;
    if (page < n) {
      m = has ? max(m, o[i]) : o[i];
      has = true;
    }
  }
  // Second-largest lane maximum of this warp (lanes without pages do not count).
  const uint32_t holders = __ballot_sync(0xffffffffu, has);
  const uint32_t first = __reduce_max_sync(0xffffffffu, has ? m : 0u);
  const uint32_t tied = __ballot_sync(0xffffffffu, has && m == first);
  const uint32_t second =
      __popc(tied) >= 2 ? first : __reduce_max_sync(0xffffffffu, (has && m != first) ? m : 0u);
  if (lane == 0)
    s.lo[warp] = __popc(holders) >= 2 ? second : 0u;
  if (lane == 0)
    s.hi[warp] = __popc(holders) >= 2 ? 1u : 0u;
  consumer_sync();
  uint32_t threshold = 0xffffffffu;
  bool all = true;
#pragma unroll
  for (int w = 0; w < kConsumerWarps; ++w) {
    threshold = min(threshold, s.lo[w]);
    all = all && s.hi[w] != 0u;
  }
  if (!all)
    threshold = 0u; // fewer than 16 guaranteed values: every page is a candidate (n < 256)
  int c = 0;
#pragma unroll
  for (int i = 0; i < W; ++i)
    c += (tid + i * kConsumerThreads < n && o[i] >= threshold) ? 1 : 0;
  // Compaction slots from the shared-memory counter (zeroed at entry, before the first barrier):
  // the candidates land in arrival order, which the ranking does not depend on (each key is ranked
  // by counting the larger keys).
  int pos = c ? int(atomicAdd(&s.count[0], uint32_t(c))) : 0;
  if (pos + c <= kMaxCandidates) {
#pragma unroll
    for (int i = 0; i < W; ++i) {
      const int page = tid + i * kConsumerThreads;
      if (page < n && o[i] >= threshold) {
        s.exact[pos] = (uint64_t(o[i]) << 32) | uint64_t(~uint32_t(page));
        ++pos;
      }
    }
  }
  consumer_sync();
  const int total = int(s.count[0]);
  if (total > kMaxCandidates)
    return false; // uniform: every thread read the same count
  if (total <= kConsumerThreads / 4) {
    // Four consecutive lanes rank one candidate, each over a quarter of the keys.
    const int t = tid >> 2, q = tid & 3;
    const uint64_t key = t < total ? s.exact[t] : 0ull;
    int rank = 0;
#pragma unroll 4
    for (int j = q; j < total; j += 4)
      rank += s.exact[j] > key ? 1 : 0;
    rank += __shfl_xor_sync(0xffffffffu, rank, 1);
    rank += __shfl_xor_sync(0xffffffffu, rank, 2);
    if (t < total && q == 0 && rank < 15) {
      s.selected[rank] = int(~uint32_t(key));
      if constexpr (kOrd)
        s.sel_ord[rank] = uint32_t(key >> 32);
    }
  } else if (total <= kConsumerThreads / 2) {
    // Two consecutive lanes rank one candidate, each over half of the keys: every consumer warp
    // takes part (one lane per candidate would leave half of them idle and double the dependent
    // compare chain of the others).
    const int t = tid >> 1, q = tid & 1;
    const uint64_t key = t < total ? s.exact[t] : 0ull;
    int rank = 0;
#pragma unroll 4
    for (int j = q; j < total; j += 2)
      rank += s.exact[j] > key ? 1 : 0;
    rank += __shfl_xor_sync(0xffffffffu, rank, 1);
    if (t < total && q == 0 && rank < 15) {
      s.selected[rank] = int(~uint32_t(key));
      if constexpr (kOrd)
        s.sel_ord[rank] = uint32_t(key >> 32);
    }
  } else {
    for (int t = tid; t < total; t += kConsumerThreads) {
      const uint64_t key = s.exact[t];
      int rank = 0;
#pragma unroll 4
      for (int j = 0; j < total; ++j)
        rank += s.exact[j] > key ? 1 : 0;
      if (rank < 15) {
        s.selected[rank] = int(~uint32_t(key));
        if constexpr (kOrd)
          s.sel_ord[rank] = uint32_t(key >> 32);
      }
    }
  }
  consumer_sync();
  return true;
}

// The threshold pass for n > 256 ranked pages (W >= 2: every lane holds pages, so every warp has 32
// holders). The same selection as select_threshold with fewer instructions per page: T = the
// smallest over the eight warps of the warp's second-largest lane-maximum exact key (ordered score,
// then lower page; keys are unique, so every warp holds two distinct keys >= T and at least 16
// pages reach T, the top 15 among them); each lane marks its pages >= T in a bit mask once, which
// the count (popc) and the compaction reuse. Returns false (nothing selected) when more than
// kMaxCandidates pages reach T.
template <int W, bool kOrd>
__device__ __noinline__ bool select_threshold_wide(const uint8_t *recs, uint32_t tag, bool poll,
                                                   int n, Scratch &s) {
  static_assert(W >= 2 && W <= 32, "wide threshold pass: 2 .. 32 pages per thread");
  const int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  if (tid == 0)
    s.count[0] = 0u; // compaction counter (read only after the first barrier)
  uint32_t o[W];
  load_scores<W>(recs, tag, poll, n, tid, o);
  // Ordered scores (0 for pages >= n) and the lane maximum: ordered score m of page tid + 256 mi,
  // the lowest page among equal scores (pages ascend with i; page tid < 256 < n always exists, a
  // missing page never wins with 0).
  const int lim = n - tid; // page tid + 256 i exists iff 256 i < lim
  uint32_t m = 0u;
  int mi = 0;
#pragma unroll
  for (int i = 0; i < W; ++i) {
    const uint32_t ov = kConsumerThreads * i < lim ? rt::ordered_score(__uint_as_float(o[i])) : 0u;
    o[i] = ov;
    if (i == 0 || ov > m) {
      m = ov;
      mi = i;
    }
  }
  const uint32_t ml =
      ~uint32_t(tid + kConsumerThreads * mi); // low word of the lane-maximum key (never 0)
  const uint32_t fh = __reduce_max_sync(0xffffffffu, m);
  const uint32_t fl = __reduce_max_sync(0xffffffffu, m == fh ? ml : 0u);
  const bool top = m == fh && ml == fl;
  const uint32_t sh = __reduce_max_sync(0xffffffffu, top ? 0u : m);
  const uint32_t sl = __reduce_max_sync(0xffffffffu, (!top && m == sh) ? ml : 0u);
  if (lane == 0) {
    s.lo[warp] = sh;
    s.hi[warp] = sl;
  }
  consumer_sync();
  uint32_t th = s.lo[0], tl = s.hi[0];
#pragma unroll
  for (int w = 1; w < kConsumerWarps; ++w) {
    const uint32_t h = s.lo[w], l = s.hi[w];
    if (h < th || (h == th && l < tl)) {
      th = h;
      tl = l;
    }
  }
  // Key (o, ~page) >= (th, tl): o > th, or o == th and page <= ~tl (the threshold key's page). A
  // missing page (o = 0, page >= n > ~tl) never qualifies.
  const int pt = int(~tl) - tid; // page tid + 256 i <= ~tl  iff  256 i <= pt
  uint32_t cm = 0u;
#pragma unroll
  for (int i = 0; i < W; ++i)
    if (o[i] > th || (o[i] == th && kConsumerThreads * i <= pt))
      cm |= 1u << i;
  const int c = __popc(cm);
  // Compaction slots from the shared-memory counter (zeroed at entry, before the first barrier):
  // the candidates land in arrival order, which the ranking does not depend on (each key is ranked
  // by counting the larger keys).
  int pos = c ? int(atomicAdd(&s.count[0], uint32_t(c))) : 0;
  if (pos + c <= kMaxCandidates) {
#pragma unroll
    for (int i = 0; i < W; ++i)
      if (cm & (1u << i)) {
        s.exact[pos] = (uint64_t(o[i]) << 32) | uint64_t(~uint32_t(tid + kConsumerThreads * i));
        ++pos;
      }
  }
  consumer_sync();
  const int total = int(s.count[0]);
  if (total > kMaxCandidates)
    return false; // uniform: every thread read the same count
  if (total <= kConsumerThreads / 4) {
    // Four consecutive lanes rank one candidate, each over a quarter of the keys.
    const int t = tid >> 2, q = tid & 3;
    const uint64_t key = t < total ? s.exact[t] : 0ull;
    int rank = 0;
#pragma unroll 4
    for (int j = q; j < total; j += 4)
      rank += s.exact[j] > key ? 1 : 0;
    rank += __shfl_xor_sync(0xffffffffu, rank, 1);
    rank += __shfl_xor_sync(0xffffffffu, rank, 2);
    if (t < total && q == 0 && rank < 15) {
      s.selected[rank] = int(~uint32_t(key));
      if constexpr (kOrd)
        s.sel_ord[rank] = uint32_t(key >> 32);
    }
  } else if (total <= kConsumerThreads / 2) {
    // Two consecutive lanes rank one candidate, each over half of the keys: every consumer warp
    // takes part (one lane per candidate would leave half of them idle and double the dependent
    // compare chain of the others).
    const int t = tid >> 1, q = tid & 1;
    const uint64_t key = t < total ? s.exact[t] : 0ull;
    int rank = 0;
#pragma unroll 4
    for (int j = q; j < total; j += 2)
      rank += s.exact[j] > key ? 1 : 0;
    rank += __shfl_xor_sync(0xffffffffu, rank, 1);
    if (t < total && q == 0 && rank < 15) {
      s.selected[rank] = int(~uint32_t(key));
      if constexpr (kOrd)
        s.sel_ord[rank] = uint32_t(key >> 32);
    }
  } else {
    for (int t = tid; t < total; t += kConsumerThreads) {
      const uint64_t key = s.exact[t];
      int rank = 0;
#pragma unroll 4
      for (int j = 0; j < total; ++j)
        rank += s.exact[j] > key ? 1 : 0;
      if (rank < 15) {
        s.selected[rank] = int(~uint32_t(key));
        if constexpr (kOrd)
          s.sel_ord[rank] = uint32_t(key >> 32);
      }
    }
  }
  consumer_sync();
  return true;
}

// select_threshold for the long rows (W >= 4, (W / 2) * 256 < n <= W * 256): thread t holds the
// record pairs of pages 2 t + 512 j, 2 t + 1 + 512 j (one 16-byte load each; the second record's
// tag is checked only when it is a ranked page, so an unwritten record past n never stalls the
// poll). Pairs j < W / 4 are always pages, so those loads, conversions and compares carry no page
// predicate, and every lane holds pages (no holder bookkeeping). The same threshold, candidate set,
// keys and ranking as select_threshold.
template <int W, bool kOrd>
__device__ __noinline__ bool select_threshold_big(const uint8_t *recs, uint32_t tag, bool poll,
                                                  int n, Scratch &s) {
  static_assert(W >= 4, "rows of more than 512 ranked pages (every lane holds a whole first pair)");
  constexpr int kPairs = W / 2, kSure = W / 4;
  const int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  if (tid == 0)
    s.count[0] = 0u; // compaction counter (read only after the first barrier)
  const uint8_t *mine = recs + size_t(tid) * 16;
  auto page_of = [&](int i) { return 2 * tid + (i & 1) + (i >> 1) * (2 * kConsumerThreads); };
  uint4 r[kPairs];
#pragma unroll
  for (int j = 0; j < kPairs; ++j)
    r[j] = (j < kSure || page_of(2 * j) < n) ? ld_rec(mine + size_t(j) * (2 * kConsumerThreads * 8))
                                             : make_uint4(0u, tag, 0u, tag);
  // Both records of the pair must carry this call's tag, except a second record past n (not a
  // ranked page; pairs j < kSure are always two ranked pages).
  auto done = [&](int j) {
    return r[j].y == tag && (r[j].w == tag || (j >= kSure && page_of(2 * j + 1) >= n));
  };
  uint32_t pending = 0u;
#pragma unroll
  for (int j = 0; j < kPairs; ++j)
    if (poll && !done(j))
      pending |= 1u << j;
  while (__any_sync(0xffffffffu, pending != 0u)) { // warp-uniform rounds (no divergent spin)
#pragma unroll
    for (int j = 0; j < kPairs; ++j)
      if (pending & (1u << j))
        r[j] = ld_rec(mine + size_t(j) * (2 * kConsumerThreads * 8));
#pragma unroll
    for (int j = 0; j < kPairs; ++j)
      if ((pending & (1u << j)) && done(j))
        pending &= ~(1u << j);
  }
  uint32_t o[W];
  bool valid[W];
#pragma unroll
  for (int i = 0; i < W; ++i)
    valid[i] = (i >> 1) < kSure || page_of(i) < n;
  uint32_t m = rt::ordered_score(__uint_as_float(r[0].x));
  o[0] = m;
#pragma unroll
  for (int i = 1; i < W; ++i) {
    const uint32_t bits = (i & 1) ? r[i >> 1].z : r[i >> 1].x;
    o[i] = valid[i] ? rt::ordered_score(__uint_as_float(bits)) : 0u;
    if (valid[i])
      m = max(m, o[i]);
  }
  // Second-largest lane maximum of this warp (every lane holds pages).
  const uint32_t first = __reduce_max_sync(0xffffffffu, m);
  const uint32_t tied = __ballot_sync(0xffffffffu, m == first);
  const uint32_t second =
      __popc(tied) >= 2 ? first : __reduce_max_sync(0xffffffffu, m != first ? m : 0u);
  if (lane == 0)
    s.lo[warp] = second;
  consumer_sync();
  uint32_t threshold = 0xffffffffu;
#pragma unroll
  for (int w = 0; w < kConsumerWarps; ++w)
    threshold = min(threshold, s.lo[w]);
  int c = 0;
#pragma unroll
  for (int i = 0; i < W; ++i)
    c += (valid[i] && o[i] >= threshold) ? 1 : 0;
  // Compaction slots from the shared-memory counter (zeroed at entry, before the first barrier):
  // the candidates land in arrival order, which the ranking does not depend on (each key is ranked
  // by counting the larger keys).
  int pos = c ? int(atomicAdd(&s.count[0], uint32_t(c))) : 0;
  if (pos + c <= kMaxCandidates) {
#pragma unroll
    for (int i = 0; i < W; ++i) {
      if (valid[i] && o[i] >= threshold) {
        s.exact[pos] = (uint64_t(o[i]) << 32) | uint64_t(~uint32_t(page_of(i)));
        ++pos;
      }
    }
  }
  consumer_sync();
  const int total = int(s.count[0]);
  if (total > kMaxCandidates)
    return false; // uniform: every thread read the same count
  // The candidate of score rank r < 15: into the selection (s.selected / s.sel_ord), or, for a CP4
  // local list (kOrd with ll_dst), straight into its LL slot r: no barrier, position pass or sender
  // between ranking and send.
  uint8_t *const ll = kOrd ? s.ll_dst : nullptr;
  auto emit = [&](int r, uint64_t key) {
    if constexpr (kOrd) {
      if (ll != nullptr) {
        st_ll_rec(ll + size_t(r) * 16, uint32_t(key >> 32),
                  uint32_t(kWorld * int(~uint32_t(key)) + s.ll_rank), s.ll_e);
        return;
      }
      s.sel_ord[r] = uint32_t(key >> 32);
    }
    s.selected[r] = int(~uint32_t(key));
  };
  if (total <= kConsumerThreads / 4) {
    // Four consecutive lanes rank one candidate, each over a quarter of the keys.
    const int t = tid >> 2, q = tid & 3;
    const uint64_t key = t < total ? s.exact[t] : 0ull;
    int rank = 0;
#pragma unroll 4
    for (int j = q; j < total; j += 4)
      rank += s.exact[j] > key ? 1 : 0;
    rank += __shfl_xor_sync(0xffffffffu, rank, 1);
    rank += __shfl_xor_sync(0xffffffffu, rank, 2);
    if (t < total && q == 0 && rank < 15)
      emit(rank, key);
  } else if (total <= kConsumerThreads / 2) {
    // Two consecutive lanes rank one candidate, each over half of the keys: every consumer warp
    // takes part (one lane per candidate would leave half of them idle and double the dependent
    // compare chain of the others).
    const int t = tid >> 1, q = tid & 1;
    const uint64_t key = t < total ? s.exact[t] : 0ull;
    int rank = 0;
#pragma unroll 4
    for (int j = q; j < total; j += 2)
      rank += s.exact[j] > key ? 1 : 0;
    rank += __shfl_xor_sync(0xffffffffu, rank, 1);
    if (t < total && q == 0 && rank < 15)
      emit(rank, key);
  } else {
    for (int t = tid; t < total; t += kConsumerThreads) {
      const uint64_t key = s.exact[t];
      int rank = 0;
#pragma unroll 4
      for (int j = 0; j < total; ++j)
        rank += s.exact[j] > key ? 1 : 0;
      if (rank < 15)
        emit(rank, key);
    }
  }
  if constexpr (kOrd) {
    if (ll != nullptr && tid == 0)
      s.sel_hist = 2u;
  }
  consumer_sync();
  return true;
}

// select_threshold_big for the longest rows (W = 16, 32), branch-free: thread t holds the record
// pairs of pages 2 t + 512 j, 2 t + 1 + 512 j (one 16-byte load each; the second record's tag is
// checked only when it is a ranked page, so an unwritten record past n never stalls the poll).
// Pairs j < W / 4 are always pages, so those loads, conversions and compares carry no page
// predicate, and every lane holds pages (no holder bookkeeping). The same threshold, candidate set,
// keys and ranking as select_threshold. The per-page work is branch-free: the ranked pages form a
// bit mask computed once, the pair tags are checked without short-circuit branches, and the
// candidates (pages >= T) form a second mask that the count (popc) and the compaction (its set bits
// only, in ascending page order as before) reuse.
template <int W, bool kOrd>
__device__ __noinline__ bool select_threshold_lean(const uint8_t *recs, uint32_t tag, bool poll,
                                                   int n, Scratch &s) {
  static_assert(W >= 16 && W <= 32,
                "rows of more than 2048 ranked pages (every lane holds a whole first pair)");
  constexpr int kPairs = W / 2, kSure = W / 4;
  const int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  if (tid == 0)
    s.count[0] = 0u; // compaction counter (read only after the first barrier)
  const uint8_t *mine = recs + size_t(tid) * 16;
  auto page_of = [&](int i) { return 2 * tid + (i & 1) + (i >> 1) * (2 * kConsumerThreads); };
  // Bit i: value i (page page_of(i)) is a ranked page; pairs j < kSure always hold two.
  uint32_t ranked = 0u;
#pragma unroll
  for (int i = 0; i < W; ++i)
    if ((i >> 1) < kSure || page_of(i) < n)
      ranked |= 1u << i;
  auto is_ranked = [&](int i) { return (i >> 1) < kSure || ((ranked >> i) & 1u) != 0u; };
  uint4 r[kPairs];
#pragma unroll
  for (int j = 0; j < kPairs; ++j)
    r[j] = is_ranked(2 * j) ? ld_rec(mine + size_t(j) * (2 * kConsumerThreads * 8))
                            : make_uint4(0u, tag, 0u, tag);
  // Both records of the pair must carry this call's tag, except a second record past n (not a
  // ranked page).
  auto done = [&](int j) { return (r[j].y == tag) & ((r[j].w == tag) | !is_ranked(2 * j + 1)); };
  uint32_t pending = 0u;
#pragma unroll
  for (int j = 0; j < kPairs; ++j)
    if (poll && !done(j))
      pending |= 1u << j;
  while (__any_sync(0xffffffffu, pending != 0u)) { // warp-uniform rounds (no divergent spin)
#pragma unroll
    for (int j = 0; j < kPairs; ++j)
      if (pending & (1u << j))
        r[j] = ld_rec(mine + size_t(j) * (2 * kConsumerThreads * 8));
#pragma unroll
    for (int j = 0; j < kPairs; ++j)
      if (done(j))
        pending &= ~(1u << j);
  }
  // Ordered scores (0 for pages >= n: no ranked page's is below a missing one's) and the lane
  // maximum.
  uint32_t o[W];
  uint32_t m = 0u;
#pragma unroll
  for (int i = 0; i < W; ++i) {
    const uint32_t bits = (i & 1) ? r[i >> 1].z : r[i >> 1].x;
    o[i] = is_ranked(i) ? rt::ordered_score(__uint_as_float(bits)) : 0u;
    m = max(m, o[i]);
  }
  // Second-largest lane maximum of this warp (every lane holds pages).
  const uint32_t first = __reduce_max_sync(0xffffffffu, m);
  const uint32_t tied = __ballot_sync(0xffffffffu, m == first);
  const uint32_t second =
      __popc(tied) >= 2 ? first : __reduce_max_sync(0xffffffffu, m != first ? m : 0u);
  if (lane == 0)
    s.lo[warp] = second;
  consumer_sync();
  uint32_t threshold = 0xffffffffu;
#pragma unroll
  for (int w = 0; w < kConsumerWarps; ++w)
    threshold = min(threshold, s.lo[w]);
  uint32_t cm = 0u;
#pragma unroll
  for (int i = 0; i < W; ++i)
    cm |= (o[i] >= threshold ? 1u : 0u) << i;
  cm &= ranked;
  const int c = __popc(cm);
  // Compaction slots from the shared-memory counter (zeroed at entry, before the first barrier):
  // the candidates land in arrival order, which the ranking does not depend on (each key is ranked
  // by counting the larger keys).
  int pos = c ? int(atomicAdd(&s.count[0], uint32_t(c))) : 0;
  if (pos + c <= kMaxCandidates) {
    // This thread's candidates (lowest set bit first), each value picked by a select tree (a
    // register array indexed at run time would go to local memory); most threads hold none.
    for (uint32_t b = cm; b != 0u; b &= b - 1u) {
      const int i = __ffs(int(b)) - 1;
      uint32_t t[W];
#pragma unroll
      for (int k = 0; k < W; ++k)
        t[k] = o[k];
#pragma unroll
      for (int step = 1; step < W; step <<= 1) {
        const bool up = (i & step) != 0;
#pragma unroll
        for (int k = 0; k + step < W; k += 2 * step)
          t[k] = up ? t[k + step] : t[k];
      }
      s.exact[pos++] = (uint64_t(t[0]) << 32) | uint64_t(~uint32_t(page_of(i)));
    }
  }
  consumer_sync();
  const int total = int(s.count[0]);
  if (total > kMaxCandidates)
    return false; // uniform: every thread read the same count
  if (total <= kConsumerThreads / 4) {
    // Four consecutive lanes rank one candidate, each over a quarter of the keys.
    const int t = tid >> 2, q = tid & 3;
    const uint64_t key = t < total ? s.exact[t] : 0ull;
    int rank = 0;
#pragma unroll 4
    for (int j = q; j < total; j += 4)
      rank += s.exact[j] > key ? 1 : 0;
    rank += __shfl_xor_sync(0xffffffffu, rank, 1);
    rank += __shfl_xor_sync(0xffffffffu, rank, 2);
    if (t < total && q == 0 && rank < 15) {
      s.selected[rank] = int(~uint32_t(key));
      if constexpr (kOrd)
        s.sel_ord[rank] = uint32_t(key >> 32);
    }
  } else if (total <= kConsumerThreads / 2) {
    // Two consecutive lanes rank one candidate, each over half of the keys: every consumer warp
    // takes part (one lane per candidate would leave half of them idle and double the dependent
    // compare chain of the others).
    const int t = tid >> 1, q = tid & 1;
    const uint64_t key = t < total ? s.exact[t] : 0ull;
    int rank = 0;
#pragma unroll 4
    for (int j = q; j < total; j += 2)
      rank += s.exact[j] > key ? 1 : 0;
    rank += __shfl_xor_sync(0xffffffffu, rank, 1);
    if (t < total && q == 0 && rank < 15) {
      s.selected[rank] = int(~uint32_t(key));
      if constexpr (kOrd)
        s.sel_ord[rank] = uint32_t(key >> 32);
    }
  } else {
    for (int t = tid; t < total; t += kConsumerThreads) {
      const uint64_t key = s.exact[t];
      int rank = 0;
#pragma unroll 4
      for (int j = 0; j < total; ++j)
        rank += s.exact[j] > key ? 1 : 0;
      if (rank < 15) {
        s.selected[rank] = int(~uint32_t(key));
        if constexpr (kOrd)
          s.sel_ord[rank] = uint32_t(key >> 32);
      }
    }
  }
  consumer_sync();
  return true;
}

// 16 <= n <= 64 ranked pages: every page is a candidate. Thread p < n polls page p's record and
// stores its exact key; four lanes rank each candidate over all n keys. The same keys, tie-break
// and selection as the threshold pass, without its threshold / count / compaction steps. Writes
// s.selected[0..14].
template <bool kOrd>
__device__ __noinline__ void select_direct64(const uint8_t *recs, uint32_t tag, bool poll, int n,
                                             Scratch &s) {
  const int tid = int(threadIdx.x);
  uint32_t o[1];
  load_scores<1>(recs, tag, poll, n, tid, o);
  if (tid < n)
    s.exact[tid] =
        (uint64_t(rt::ordered_score(__uint_as_float(o[0]))) << 32) | uint64_t(~uint32_t(tid));
  consumer_sync();
  const int t = tid >> 2, q = tid & 3;
  const uint64_t key = t < n ? s.exact[t] : 0ull;
  int rank = 0;
#pragma unroll 4
  for (int j = q; j < n; j += 4)
    rank += s.exact[j] > key ? 1 : 0;
  rank += __shfl_xor_sync(0xffffffffu, rank, 1);
  rank += __shfl_xor_sync(0xffffffffu, rank, 2);
  if (t < n && q == 0 && rank < 15) {
    s.selected[rank] = t;
    if constexpr (kOrd)
      s.sel_ord[rank] = uint32_t(key >> 32);
  }
  consumer_sync();
}

// All 256 consumer threads call. Thread t < 16 receives one entry of the ascending selection (-1
// padded): its logical page `page` at position `pos` (no barrier after the selection: each of these
// threads uses its own entry).
template <bool kOrd = false>
__device__ __forceinline__ void select(const uint8_t *recs, uint32_t tag, bool poll,
                                       int visible_pages, Scratch &s, int &page, int &pos) {
  const int tid = int(threadIdx.x);
  if (visible_pages <= 16) {
    page = tid < visible_pages ? tid : -1;
    pos = tid;
    return;
  }
  const int n = visible_pages - 1;
  if constexpr (kOrd) {
    if (tid == 0)
      s.sel_hist = 0u; // (select_history sets it; every path ends with a consumer barrier)
  }
  // Every row polls block-wide (one record per thread for n <= 256): a single polling warp
  // behind the waiting warps stalls for many microseconds.
  if (n <= 64) {
    select_direct64<kOrd>(recs, tag, poll, n, s);
  } else if (n <= 256) {
    if (!select_threshold<1, kOrd>(recs, tag, poll, n, s))
      select_history<1, kOrd>(recs, tag, n, s);
  } else if (n <= 512) {
    if (!select_threshold_wide<2, kOrd>(recs, tag, poll, n, s))
      select_history<2, kOrd>(recs, tag, n, s);
  } else if (n <= 1024) {
    if (!select_threshold_big<4, kOrd>(recs, tag, poll, n, s))
      select_history<4, kOrd>(recs, tag, n, s);
  } else if (n <= 2048) {
    if (!select_threshold_big<8, kOrd>(recs, tag, poll, n, s))
      select_history<8, kOrd>(recs, tag, n, s);
  } else if (n <= 4096) {
    if (!select_threshold_lean<16, kOrd>(recs, tag, poll, n, s))
      select_history<16, kOrd>(recs, tag, n, s);
  } else {
    if (!select_threshold_lean<32, kOrd>(recs, tag, poll, n, s))
      select_history<32, kOrd>(recs, tag, n, s);
  }
  if (tid < 16) {
    // Ascending order of the 15 selected pages and the local page n (distinct): each entry's
    // position is the number of entries below it (independent compares instead of a dependent
    // shuffle sorting network).
    page = tid < 15 ? s.selected[tid] : n;
    pos = 0;
#pragma unroll
    for (int k = 0; k < 15; ++k)
      pos += s.selected[k] < page ? 1 : 0;
    pos += n < page ? 1 : 0;
  }
}

} // namespace mega_attention_b1_2::MEGA_ATTENTION_NS::topk
