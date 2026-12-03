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

namespace attention_b3_8::ATTENTION_NS::topk {

namespace rt = cutlass::m3_decode::collective::runtime_topk;

constexpr int kMaxCandidates = 512;  // threshold pass; more candidates take the bucket path
// Back-off of a polling round while many of a thread's score records are missing (long rows: the polls' L2 traffic
// competes with the SCORE stragglers' streams); short enough that the selection starts soon after the last record.
constexpr unsigned kPollBackoffNs = 192;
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
  uint32_t total;  // threshold pass: candidates claimed so far (shared-memory atomic)
  unsigned long long t_loaded;  // diagnostics
};

// The FP32 score payload of a page that is not ranked (>= n): a NaN, which no comparison selects and fmaxf ignores.
constexpr uint32_t kNoScore = 0x7fffffffu;
// One page's FP32 score bits (the SCORE stage kernel's 4-byte record, written before this stage's wait).
__device__ __forceinline__ uint32_t ld_score_hint(const uint8_t *a, uint64_t policy) {
  uint32_t v;
  asm volatile("ld.global.cg.L2::cache_hint.b32 %0, [%1], %2;" : "=r"(v) : "l"(a), "l"(policy) : "memory");
  return v;
}
// FP32 score bits of pages tid + i * 512 (i < W; kNoScore for pages >= n) from the 4-byte score records (the SCORE
// stage kernel completed before this stage's griddepcontrol.wait: every record is read once, all W loads in flight).
// (tag / poll: unused, kept for the call sites' signature.)
template <int W>
__device__ __forceinline__ void load_scores(const uint8_t *recs, uint32_t tag, bool poll, int n, int tid,
                                            uint32_t (&o)[W]) {
  (void)tag;
  (void)poll;
  const uint64_t policy = l2_evict_first();  // the records are read once: demoted (SCORE stored them evict_last)
#pragma unroll
  for (int i = 0; i < W; ++i) {
    const int page = tid + i * kSelThreads;
    o[i] = page < n ? ld_score_hint(recs + size_t(page) * 4, policy) : kNoScore;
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

// n = ranked history pages (16 <= n <= W * 512), o = their FP32 score bits as the threshold pass loaded them (kept in
// registers: no second pass over the records). Writes s.selected[0..14].
template <int W>
__device__ __forceinline__ void select_history(uint32_t (&o)[W], int n, Scratch &s) {
  const int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  uint32_t lo = 0xffffffffu, hi = 0u;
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


// Threshold pass. T = the eighth largest second-largest lane maximum over the warps that hold pages in two or
// more lanes (at least eight of them): eight such warps hold two values >= T each, so at least 16 pages score
// >= T and the top 15 all do. The threshold and the candidate test run on the FP32 scores (the order of the ordered
// keys: -0 equals +0, no score is NaN; unranked pages are NaN and never pass); only the pages >= T get exact 64-bit
// keys (ordered score << 32 | ~page), compacted through a shared-memory counter (their order is irrelevant: each is
// ranked by counting the keys above it, and the keys are unique). Returns false (nothing selected) when more than
// kMaxCandidates pages reach T.
__device__ __forceinline__ float redux_max_f32(float v) {
  asm volatile("redux.sync.max.f32 %0, %0, 0xffffffff;" : "+f"(v));
  return v;
}
template <int W, bool kStamp = false>
__device__ __forceinline__ bool select_threshold(const uint32_t (&o)[W], int n, Scratch &s) {
  const int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  const float kNegInf = __int_as_float(int(0xff800000u));
  float m = kNegInf;  // the lane maximum (fmaxf skips the unranked pages' NaN)
#pragma unroll
  for (int i = 0; i < W; ++i) m = fmaxf(m, __uint_as_float(o[i]));
  const bool has = tid < n;  // the lane's first page is ranked
  // Second-largest lane maximum of this warp (lanes without pages do not count).
  const uint32_t holders = __ballot_sync(0xffffffffu, has);
  const float first = redux_max_f32(has ? m : kNegInf);
  const uint32_t tied = __ballot_sync(0xffffffffu, has && m == first);
  const float below = redux_max_f32((has && m != first) ? m : kNegInf);
  const float second = __popc(tied) >= 2 ? first : below;
  if (lane == 0) s.lo[warp] = __float_as_uint(second);
  if (lane == 0) s.hi[warp] = __popc(holders) >= 2 ? 1u : 0u;
  if (tid == 0) s.total = 0u;
  worker_sync();
  // Every warp with two page-holding lanes holds two values >= its second-largest lane maximum: the eight warps
  // whose second-largest lane maxima are the largest hold at least 16 pages scoring >= the eighth largest of them, T
  // (warps without pages do not count; their -inf sorts last). The lanes of every warp sort the 16 warps' values
  // (bitonic, ascending over lanes 0 .. 15; lane 8 holds the eighth largest).
  static_assert(kSelWarps == 16, "one warp value per lane of a half warp");
  // Lane l holds warp l % 16's value; T is the largest value with at least eight of the 16 values >= it (the eighth
  // largest; independent shuffles, no sorting chain).
  // (The longest rows, W = 16, keep the bitonic order and the per-value candidate claims: measured faster there.)
  float mine = s.hi[lane & 15] != 0u ? __uint_as_float(s.lo[lane & 15]) : kNegInf;
  const int qualified = __popc(__ballot_sync(0xffffffffu, lane < 16 && s.hi[lane & 15] != 0u));
  float threshold;
  if constexpr (W >= 16) {
#pragma unroll
    for (int span = 2; span <= 16; span *= 2) {
#pragma unroll
      for (int stride = span / 2; stride > 0; stride /= 2) {
        const float peer = __shfl_xor_sync(0xffffffffu, mine, stride);
        mine = ((lane & span) == 0) == ((lane & stride) == 0) ? fminf(mine, peer) : fmaxf(mine, peer);
      }
    }
    threshold = __shfl_sync(0xffffffffu, mine, 8);
  } else {
    int ge = 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) ge += __shfl_sync(0xffffffffu, mine, j) >= mine ? 1 : 0;
    threshold = redux_max_f32(ge >= 8 ? mine : kNegInf);
  }
  if (qualified < 8) threshold = kNegInf;  // fewer than 16 guaranteed values: every ranked page is a candidate
  // The candidate test as a bit mask (no branch per value); a thread with candidates claims their slots with one
  // shared-memory atomic (few threads have any).
  if constexpr (W >= 16) {
#pragma unroll
    for (int i = 0; i < W; ++i) {
      const float x = __uint_as_float(o[i]);
      if (x >= threshold) {
        const uint32_t pos = atomicAdd(&s.total, 1u);
        if (pos < uint32_t(kMaxCandidates))
          s.exact[pos] = (uint64_t(rt::ordered_score(x)) << 32) | uint64_t(~uint32_t(tid + i * kSelThreads));
      }
    }
  } else {
  uint32_t pass = 0u;
#pragma unroll
  for (int i = 0; i < W; ++i) pass |= (__uint_as_float(o[i]) >= threshold ? 1u : 0u) << i;
  if (pass != 0u) {
    uint32_t pos = atomicAdd(&s.total, uint32_t(__popc(pass)));
#pragma unroll
    for (int i = 0; i < W; ++i) {
      if (pass & (1u << i)) {
        if (pos < uint32_t(kMaxCandidates))
          s.exact[pos] = (uint64_t(rt::ordered_score(__uint_as_float(o[i]))) << 32) |
                         uint64_t(~uint32_t(tid + i * kSelThreads));
        ++pos;
      }
    }
  }
  }
  worker_sync();
  const int total = int(s.total);
  if (total > kMaxCandidates) return false;  // uniform: every thread read the same count
  if (total <= kSelThreads / 4) {
    // Four consecutive lanes rank one candidate, each over a quarter of the keys (warps without a candidate skip).
    const int t = tid >> 2, q = tid & 3;
    if ((tid & ~31) < 4 * total) {  // warp-uniform
      const uint64_t key = t < total ? s.exact[t] : 0ull;
      int rank = 0;
#pragma unroll 4
      for (int j = q; j < total; j += 4) rank += s.exact[j] > key ? 1 : 0;
      rank += __shfl_xor_sync(0xffffffffu, rank, 1);
      rank += __shfl_xor_sync(0xffffffffu, rank, 2);
      if (t < total && q == 0 && rank < 15) s.selected[rank] = int(~uint32_t(key));
    }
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

// 64 < n <= W * 512 ranked pages: every record loaded once (all in flight at once), the threshold pass, and when more
// than kMaxCandidates pages reach its threshold the two-level bucket selection on the same registers.
template <int W, bool kStamp = false>
__device__ __noinline__ void select_rows(const uint8_t *recs, uint32_t tag, bool poll, int n, Scratch &s) {
  const int tid = int(threadIdx.x);
  uint32_t o[W];
  load_scores<W>(recs, tag, poll, n, tid, o);
  if constexpr (kStamp) {
    worker_sync();
    if (tid == 0) s.t_loaded = globaltimer();  // diagnostics: every record of the row present
  }
  if (select_threshold<W, kStamp>(o, n, s)) return;
  select_history<W>(o, n, s);  // (its first worker barrier orders every thread past the threshold pass's reads)
}

// n <= 64 ranked pages: warp 0 alone ranks the (at most) 64 exact keys against each other with
// shuffles; no block barrier. Writes s.selected[0..14].
// recs != nullptr: the scores are polled from tagged 8-byte records instead (no ScoreDone wait).
__device__ __noinline__ void select_warp64(const uint8_t *recs, uint32_t tag, bool poll, int n, Scratch &s) {
  const int lane = int(threadIdx.x) & 31, p0 = lane, p1 = lane + 32;
  (void)tag;
  (void)poll;
  const uint64_t policy = l2_evict_first();
  const uint8_t *q0 = recs + size_t(p0 < n ? p0 : n - 1) * 4, *q1 = recs + size_t(p1 < n ? p1 : n - 1) * 4;
  const float v0 = __uint_as_float(ld_score_hint(q0, policy)), v1 = __uint_as_float(ld_score_hint(q1, policy));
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
__device__ __noinline__ void select_direct64(const uint8_t *recs, uint32_t tag, bool poll, int n, Scratch &s) {
  const int tid = int(threadIdx.x);
  uint32_t o[1];
  load_scores<1>(recs, tag, poll, n, tid, o);
  if (tid < n) s.exact[tid] = (uint64_t(rt::ordered_score(__uint_as_float(o[0]))) << 32) | uint64_t(~uint32_t(tid));
  worker_sync();
  const int t = tid >> 2, q = tid & 3;
  if ((tid & ~31) < 4 * n) {  // warp-uniform: warps without a candidate skip the ranking
    const uint64_t key = t < n ? s.exact[t] : 0ull;
    int rank = 0;
#pragma unroll 4
    for (int j = q; j < n; j += 4) rank += s.exact[j] > key ? 1 : 0;
    rank += __shfl_xor_sync(0xffffffffu, rank, 1);
    rank += __shfl_xor_sync(0xffffffffu, rank, 2);
    if (t < n && q == 0 && rank < 15) s.selected[rank] = t;
  }
  worker_sync();
}

// All 512 worker threads call. output[0..15]: selected logical pages ascending (-1 padded).
template <bool kStamp = false>
__device__ __forceinline__ void select(const uint8_t *recs, uint32_t tag, bool poll, int visible_pages,
                                       Scratch &s, int *output) {
  const int tid = int(threadIdx.x);
  if (visible_pages <= 16) {
    if (tid < 16) output[tid] = tid < visible_pages ? tid : -1;
    cp_async_wait_all();  // the caller's asynchronous copies (topk_row's page table) complete before the last barrier
    worker_sync();
    return;
  }
  const int n = visible_pages - 1;
  // Every row polls block-wide (one record per thread for n <= 512): a single polling warp behind
  // waiting warps was measured to stall for many microseconds.
  static_assert(16 * kSelThreads >= kMaxPages, "W <= 16 covers every row");
  if (n <= 64) {
    select_direct64(recs, tag, poll, n, s);
  } else if (n <= kSelThreads) {
    select_rows<1, kStamp>(recs, tag, poll, n, s);
  } else if (n <= 2 * kSelThreads) {
    select_rows<2, kStamp>(recs, tag, poll, n, s);
  } else if (n <= 4 * kSelThreads) {
    select_rows<4, kStamp>(recs, tag, poll, n, s);
  } else if (n <= 8 * kSelThreads) {
    select_rows<8, kStamp>(recs, tag, poll, n, s);
  } else {
    select_rows<16, kStamp>(recs, tag, poll, n, s);
  }
  if (tid < 32) {
    // The 15 selected history pages and the local page n are distinct: each of lanes 0 .. 15 writes its page at its
    // rank (independent shuffles, no sorting chain).
    const int page = tid < 15 ? s.selected[tid] : (tid == 15 ? n : INT_MAX);
    int rank = 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) rank += __shfl_sync(0xffffffffu, page, j) < page ? 1 : 0;
    if (tid < 16) output[rank] = page;
  }
  cp_async_wait_all();  // (see above) the page table is in shared memory after this barrier
  worker_sync();
}

}  // namespace attention_b3_8::ATTENTION_NS::topk
