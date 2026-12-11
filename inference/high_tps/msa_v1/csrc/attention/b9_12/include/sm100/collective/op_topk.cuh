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
#include "../common/tc_mma.cuh"
#include "common/kernel/include/sm100_m3_decode_topk_runtime.hpp"  // ordered_score

namespace attention_b9_12::ATTENTION_NS::topk {

namespace rt = cutlass::m3_decode::collective::runtime_topk;

constexpr int kMaxCandidates = 512;  // threshold pass; more candidates take the bucket path
// Diagnostic stamps of the selection's steps (stamps = the CTA's trace row in the diagnostic binary, else nullptr).
__device__ __forceinline__ void stamp(unsigned long long *stamps, int id) {
  if (stamps != nullptr && threadIdx.x == 0) stamps[id] = globaltimer();
}
// The selection runs on the 512 worker threads (W = ceil(n / 512) <= 16 scores per thread: with 576
// threads per CTA a thread has 96 registers, and larger arrays spill to local memory, an L2 round trip
// with the shared-memory carve-out).
constexpr int kSelThreads = kWorkerThreads;
constexpr int kSelWarps = kWorkerWarps;

struct alignas(16) Scratch {
  uint64_t exact[kMaxCandidates];     // threshold pass: exact keys (ordered score << 32 | ~page)
  uint32_t cand[kSelWarps][16];  // per-warp top-16 keys, descending
  uint32_t slots[16];                 // block top-16 keys, descending
  uint32_t lo[kSelWarps];
  uint32_t hi[kSelWarps];
  uint32_t count[kSelWarps];
  int selected[16];
};

// Ordered scores of pages tid + i * 512 (i < W, clamped to n - 1) from the tagged 8-byte score records;
// with poll, every load is re-issued until its record carries `tag` (all W loads stay in flight at once).
// select() dispatches W scores per thread only for n > (W / 2) kSelThreads (W >= 2): every thread's first W / 2 pages
// are ranked, only the later ones need the bound check.
template <int W>
__device__ __forceinline__ constexpr int always_ranked() { return W >= 2 ? W / 2 : 0; }
template <int W>
__device__ __forceinline__ void load_scores(const uint8_t *recs, uint32_t tag, bool poll, int n, int tid,
                                            uint32_t (&o)[W]) {
  // Pages >= n are not ranked (callers ignore their value): no load. (Non-mega: 4-byte untagged records, complete at the
  // stage boundary: read once, never polled.)
#pragma unroll
  for (int i = 0; i < W; ++i) {
    const int page = tid + i * kSelThreads;
    o[i] = i < always_ranked<W>() || page < n ? ld_rec32(recs + size_t(page) * 4) : 0u;
  }
}

// Descending bitonic sort of W (power of two) keys; every index is a compile-time constant, so
// the keys stay in registers.
template <int W>
__device__ __forceinline__ void sort_desc(uint32_t (&a)[W]) {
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

// Block top-16 of 32-bit keys (0 = no candidate; valid keys are unique). All 512 worker threads
// call; s.slots holds the result when this returns.
template <int W>
__device__ __forceinline__ void block_top16(uint32_t (&keys)[W], Scratch &s, int tid) {
  const int lane = tid & 31, warp = tid >> 5;
  sort_desc(keys);
  constexpr int kLive = W < 16 ? W : 16;
#pragma unroll
  for (int round = 0; round < 16; ++round) {
    const uint32_t winner = __reduce_max_sync(0xffffffffu, keys[0]);
    if (lane == 0) s.cand[warp][round] = winner;
    const bool won = keys[0] == winner;
#pragma unroll
    for (int i = 0; i < kLive - 1; ++i) keys[i] = won ? keys[i + 1] : keys[i];
    keys[kLive - 1] = won ? 0u : keys[kLive - 1];
  }
  worker_sync();
  if (warp == 0) {  // lane l: entries 8 l .. 8 l + 7 (half of one warp's descending list)
    static_assert(kSelWarps * 16 == 32 * 8, "eight candidates per lane");
    const uint4 w0 = reinterpret_cast<const uint4 *>(s.cand)[2 * lane];
    const uint4 w1 = reinterpret_cast<const uint4 *>(s.cand)[2 * lane + 1];
    uint32_t run[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
    for (int round = 0; round < 16; ++round) {
      const uint32_t winner = __reduce_max_sync(0xffffffffu, run[0]);
      if (lane == 0) s.slots[round] = winner;
      const bool won = run[0] == winner;
#pragma unroll
      for (int i = 0; i < 7; ++i) run[i] = won ? run[i + 1] : run[i];
      run[7] = won ? 0u : run[7];
    }
  }
  worker_sync();
}

__device__ __forceinline__ int key_page(uint32_t key) { return int(0xffffu - (key & 0xffffu)); }

// n = ranked history pages (16 <= n <= W * 512). Writes s.selected[0..14].
template <int W>
__device__ __noinline__ void select_history(const uint8_t *recs, uint32_t tag, int n, Scratch &s,
                                            unsigned long long *stamps) {
  const int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  stamp(stamps, 19);  // diagnostics: the threshold pass failed (bucket path)
  uint32_t o[W];
  uint32_t lo = 0xffffffffu, hi = 0u;
  load_scores<W>(recs, tag, false, n, tid, o);  // complete: select_threshold saw every tag
#pragma unroll
  for (int i = 0; i < W; ++i) {
    const int page = tid + i * kSelThreads;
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
  worker_sync();
#pragma unroll
  for (int w = 0; w < kSelWarps; ++w) {
    lo = min(lo, s.lo[w]);
    hi = max(hi, s.hi[w]);
  }
  const uint32_t range = hi - lo;
  const int shift = max(0, 16 - __clz(range));  // bit length of the range minus 16
  uint32_t keys[W];
#pragma unroll
  for (int i = 0; i < W; ++i) {
    const int page = tid + i * kSelThreads;
    keys[i] = page < n ? (((o[i] - lo) >> shift) << 16) | (~uint32_t(page) & 0xffffu) : 0u;
  }
  block_top16(keys, s, tid);
  const uint32_t boundary = s.slots[14] >> 16;
  if (shift == 0 || (s.slots[15] >> 16) != boundary) {
    // Level-1 buckets are exact, or the boundary bucket lies entirely inside the top 15.
    if (tid < 15) s.selected[tid] = key_page(s.slots[tid]);
    worker_sync();
    return;
  }
  // The boundary bucket is shared by the 15th and the 16th candidate: rank its pages by the
  // exact low bits. Every page of a higher bucket is selected.
  int strict = 0;
  while (strict < 15 && (s.slots[strict] >> 16) > boundary) ++strict;
  if (tid < strict) s.selected[tid] = key_page(s.slots[tid]);
  const uint32_t mask = (1u << shift) - 1u;  // shift in [1, 16]
#pragma unroll
  for (int i = 0; i < W; ++i) {
    const int page = tid + i * kSelThreads;
    const bool in = page < n && ((o[i] - lo) >> shift) == boundary;
    keys[i] = in ? (((o[i] - lo) & mask) << 16) | (~uint32_t(page) & 0xffffu) : 0u;
  }
  block_top16(keys, s, tid);  // its first barrier orders every read of the level-1 slots
  if (tid >= strict && tid < 15) s.selected[tid] = key_page(s.slots[tid - strict]);
  worker_sync();
}


// Threshold pass. T = the smallest second-largest lane maximum over the warps that hold pages in two or
// more lanes (at least eight of them): each such warp holds two values >= T, so at least 16 pages score
// >= T and the top 15 all do. The
// pages >= T are compacted (exact 64-bit keys) and each one is ranked by counting the keys above
// it. Returns false (nothing selected) when more than kMaxCandidates pages reach T.
template <int W>
__device__ __noinline__ bool select_threshold(const uint8_t *recs, uint32_t tag, bool poll, int n, Scratch &s,
                                              unsigned long long *stamps) {
  const int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  uint32_t o[W];
  uint32_t m = 0u;
  stamp(stamps, 16);  // diagnostics: the selection starts loading the records
  // Every record polled at once, from clamped (always valid) addresses.
  load_scores<W>(recs, tag, poll, n, tid, o);
  stamp(stamps, 17);  // diagnostics: thread 0's records are all present
  // Unranked records as 0 (no ordered score is below it: the maximum over all W is the maximum over the ranked ones).
  // A thread holds pages when any record is ranked: always for W >= 2 (its first W / 2 are), else page tid < n.
#pragma unroll
  for (int i = 0; i < W; ++i) {
    const bool ranked = i < always_ranked<W>() || tid + i * kSelThreads < n;
    o[i] = ranked ? rt::ordered_score(__uint_as_float(o[i])) : 0u;
    m = max(m, o[i]);
  }
  const bool has = always_ranked<W>() > 0 || tid < n;
  // Second-largest lane maximum of this warp (lanes without pages do not count).
  const uint32_t holders = __ballot_sync(0xffffffffu, has);
  const uint32_t first = __reduce_max_sync(0xffffffffu, has ? m : 0u);
  const uint32_t tied = __ballot_sync(0xffffffffu, has && m == first);
  const uint32_t second = __popc(tied) >= 2 ? first : __reduce_max_sync(0xffffffffu, (has && m != first) ? m : 0u);
  if (lane == 0) s.lo[warp] = __popc(holders) >= 2 ? second : 0u;
  if (lane == 0) s.hi[warp] = __popc(holders) >= 2 ? 1u : 0u;
  if (tid == 0) s.count[0] = 0u;  // the candidates' slot counter (shared atomic, after the barrier)
  // The first kSelThreads / 4 key slots zeroed (the candidates' keys are stored after the barrier): the ranking of at
  // most kSelThreads / 4 candidates reads whole chunks of 32 keys, the slots past the candidates as 0 (never above a key).
  if (tid < kSelThreads / 4) s.exact[tid] = 0ull;
  worker_sync();
  // Every warp with two page-holding lanes holds two values >= its second-largest lane maximum: the eighth largest
  // such maximum T over the qualified warps has eight warps at or above it, so at least 16 pages score >= T and the
  // top 15 all do (warps without pages do not count). Every warp ranks the 16 warp values itself (lane w < 16 holds
  // warp w's, 0 when not qualified; ties by warp index: a strict order) and takes rank 7's: no extra barrier.
  const bool holds = lane < kSelWarps && s.hi[lane] != 0u;
  const uint32_t mine = holds ? s.lo[lane] : 0u;
  const int qualified = __popc(__ballot_sync(0xffffffffu, holds));
  int above = 0;
#pragma unroll
  for (int u = 0; u < kSelWarps; ++u) {
    const uint32_t vu = __shfl_sync(0xffffffffu, mine, u);
    above += (vu > mine || (vu == mine && u < lane)) ? 1 : 0;
  }
  const uint32_t eighth = __ballot_sync(0xffffffffu, lane < kSelWarps && above == 7);
  uint32_t threshold = __shfl_sync(0xffffffffu, mine, __ffs(eighth) - 1);
  if (qualified < 8) threshold = 0u;  // fewer than 16 guaranteed values: every page is a candidate
  // The thread's candidates as a mask (bit i: record i is ranked and reaches the threshold), evaluated once.
  uint32_t cand = 0u;
#pragma unroll
  for (int i = 0; i < W; ++i)
    cand |= ((i < always_ranked<W>() || tid + i * kSelThreads < n) && o[i] >= threshold) ? 1u << i : 0u;
  // Each thread reserves its candidates' slots with one shared atomic (their order in s.exact is irrelevant: a
  // candidate's rank counts the strictly greater keys), and the keys are stored at once; the barrier then publishes
  // the keys and the total (no block-wide prefix sum). Threads without a candidate (most of them) skip both.
  if (cand != 0u) {
    uint32_t pos = atomicAdd(&s.count[0], uint32_t(__popc(cand)));
#pragma unroll
    for (int i = 0; i < W; ++i) {
      if (cand & (1u << i)) {
        if (pos < uint32_t(kMaxCandidates))
          s.exact[pos] = (uint64_t(o[i]) << 32) | uint64_t(~uint32_t(tid + i * kSelThreads));
        ++pos;
      }
    }
  }
  worker_sync();
  const int total = int(s.count[0]);
  stamp(stamps, 18);  // diagnostics: the threshold and the candidate count are known
  if (total > kMaxCandidates) return false;  // uniform: every thread read the same total
  if (total <= kSelThreads / 4) {
    // Four consecutive lanes rank one candidate, each over a quarter of the keys.
    const int t = tid >> 2, q = tid & 3;
    const uint64_t key = t < total ? s.exact[t] : 0ull;
    int rank = 0;
    // (chunks of 32 keys, 8 loads per lane in flight at once; the zeroed slots past `total` never count)
#pragma unroll 1
    for (int j0 = 0; j0 < total; j0 += 32) {
#pragma unroll
      for (int i = 0; i < 8; ++i) rank += s.exact[j0 + q + 4 * i] > key ? 1 : 0;
    }
    rank += __shfl_xor_sync(0xffffffffu, rank, 1);
    rank += __shfl_xor_sync(0xffffffffu, rank, 2);
    if (t < total && q == 0 && rank < 15) s.selected[rank] = int(~uint32_t(key));
  } else {
    for (int t = tid; t < total; t += kSelThreads) {
      const uint64_t key = s.exact[t];
      int rank = 0;
#pragma unroll 4
      for (int j = 0; j < total; ++j) rank += s.exact[j] > key ? 1 : 0;
      if (rank < 15) s.selected[rank] = int(~uint32_t(key));
    }
  }
  worker_sync();
  return true;
}

// n <= 64 ranked pages: warp 0 alone ranks the (at most) 64 exact keys against each other with
// shuffles; no block barrier. Writes s.selected[0..14].
// recs != nullptr: the scores are polled from tagged 8-byte records instead (no ScoreDone wait).
__device__ __noinline__ void select_warp64(const uint8_t *recs, uint32_t tag, bool poll, int n, Scratch &s) {
  const int lane = int(threadIdx.x) & 31, p0 = lane, p1 = lane + 32;
  const uint8_t *q0 = recs + size_t(p0 < n ? p0 : n - 1) * 4, *q1 = recs + size_t(p1 < n ? p1 : n - 1) * 4;
  const float v0 = __uint_as_float(ld_rec32(q0)), v1 = __uint_as_float(ld_rec32(q1));
  const uint64_t k0 = p0 < n ? rt::exact_key(v0, p0) : 0ull;  // valid keys are never 0
  const uint64_t k1 = p1 < n ? rt::exact_key(v1, p1) : 0ull;
  int r0 = 0, r1 = 0;
#pragma unroll 8
  for (int src = 0; src < 32; ++src) {
    const uint64_t a = __shfl_sync(0xffffffffu, k0, src), b = __shfl_sync(0xffffffffu, k1, src);
    r0 += (a > k0 ? 1 : 0) + (b > k0 ? 1 : 0);
    r1 += (a > k1 ? 1 : 0) + (b > k1 ? 1 : 0);
  }
  if (p0 < n && r0 < 15) s.selected[r0] = p0;
  if (p1 < n && r1 < 15) s.selected[r1] = p1;
  __syncwarp();
}

// 16 <= n <= 64 ranked pages: every page is a candidate. Thread p < n polls page p's record and stores
// its exact key; four lanes rank each candidate over all n keys. The same keys, tie-break and
// selection as the threshold pass, without its threshold / count / compaction steps. Writes
// s.selected[0..14].
__device__ __noinline__ void select_direct64(const uint8_t *recs, uint32_t tag, bool poll, int n, Scratch &s,
                                             unsigned long long *stamps) {
  const int tid = int(threadIdx.x);
  uint32_t o[1];
  stamp(stamps, 16);  // diagnostics: the selection starts loading the records
  load_scores<1>(recs, tag, poll, n, tid, o);
  stamp(stamps, 17);  // diagnostics: thread 0's record is present
  // Keys 0 .. 63, the absent pages' as 0 (valid keys are never 0, so a zero key never ranks above one): the ranking
  // below reads a fixed 16 keys per lane, every load in flight at once (no loop-carried trip count).
  if (tid < 64)
    s.exact[tid] = tid < n ? (uint64_t(rt::ordered_score(__uint_as_float(o[0]))) << 32) | uint64_t(~uint32_t(tid)) : 0ull;
  worker_sync();
  const int t = tid >> 2, q = tid & 3;
  const uint64_t key = t < n ? s.exact[t] : 0ull;
  int rank = 0;
#pragma unroll
  for (int i = 0; i < 16; ++i) rank += s.exact[q + 4 * i] > key ? 1 : 0;
  rank += __shfl_xor_sync(0xffffffffu, rank, 1);
  rank += __shfl_xor_sync(0xffffffffu, rank, 2);
  if (t < n && q == 0 && rank < 15) s.selected[rank] = t;
  worker_sync();
}

// All 512 worker threads call. output[0..15]: selected logical pages ascending (-1 padded), written by warp 0 and
// visible to warp 0 when this returns (the other warps return without waiting for it: their next barrier orders it).
__device__ __forceinline__ void select(const uint8_t *recs, uint32_t tag, bool poll, int visible_pages,
                                       Scratch &s, int *output, unsigned long long *stamps = nullptr) {
  const int tid = int(threadIdx.x);
  if (visible_pages <= 16) {
    if (tid < 16) output[tid] = tid < visible_pages ? tid : -1;
    if (tid < 32) __syncwarp();
    return;
  }
  const int n = visible_pages - 1;
  // Every row polls block-wide (one record per thread for n <= 512): a single polling warp behind
  // waiting warps was measured to stall for many microseconds.
  static_assert(16 * kSelThreads >= kMaxPages, "W <= 16 covers every row");
  if (n <= 64) {
    select_direct64(recs, tag, poll, n, s, stamps);
  } else if (n <= kSelThreads) {
    if (!select_threshold<1>(recs, tag, poll, n, s, stamps)) select_history<1>(recs, tag, n, s, stamps);
  } else if (n <= 2 * kSelThreads) {
    if (!select_threshold<2>(recs, tag, poll, n, s, stamps)) select_history<2>(recs, tag, n, s, stamps);
  } else if (n <= 4 * kSelThreads) {
    if (!select_threshold<4>(recs, tag, poll, n, s, stamps)) select_history<4>(recs, tag, n, s, stamps);
  } else if (n <= 8 * kSelThreads) {
    if (!select_threshold<8>(recs, tag, poll, n, s, stamps)) select_history<8>(recs, tag, n, s, stamps);
  } else {
    if (!select_threshold<16>(recs, tag, poll, n, s, stamps)) select_history<16>(recs, tag, n, s, stamps);
  }
  // (every selection ends with a worker barrier after its s.selected stores)
  // Warp 0: the 15 selected history pages (distinct) in ascending order, each at the count of the selected pages below
  // it (independent shuffles, no sorting network), then the local page n (above every history page) last.
  if (tid < 32) {
    const int page = tid < 15 ? s.selected[tid] : INT_MAX;
    int pos = 0;
#pragma unroll
    for (int k = 0; k < 15; ++k) pos += __shfl_sync(0xffffffffu, page, k) < page ? 1 : 0;
    if (tid < 15) output[pos] = page;
    if (tid == 15) output[15] = n;
    __syncwarp();
  }
}

}  // namespace attention_b9_12::ATTENTION_NS::topk
