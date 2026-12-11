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

namespace attention_b17_24::ATTENTION_NS::topk {

namespace rt = cutlass::m3_decode::collective::runtime_topk;

constexpr int kMaxCandidates = 512;  // threshold pass; more candidates take the bucket path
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

// W scores of one thread (pages tid + i * stride_pages, i < W) by plain L2 loads from one asm statement: every load
// writes its own register, so all W loads are in flight at once (as separate statements the compiler interleaved their
// uses and reused registers, about five loads per L2 round trip). The 4-byte score of each 8-byte record; addresses
// past the row's n ranked pages still lie inside the row's kMaxPages records (the caller masks their values).
template <int W, int kStrideBytes>
__device__ __forceinline__ void ldcg_scores(const uint8_t *base, uint32_t (&v)[W]) {
  static_assert(W == 1 || W == 2 || W == 4 || W == 8 || W == 16, "W in 1, 2, 4, 8, 16");
  if constexpr (W == 1) {
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v[0]) : "l"(base));
  } else if constexpr (W == 2) {
    asm volatile("ld.global.cg.u32 %0, [%2];\n\tld.global.cg.u32 %1, [%2+%3];"
                 : "=r"(v[0]), "=r"(v[1]) : "l"(base), "n"(kStrideBytes));
  } else if constexpr (W == 4) {
    asm volatile("ld.global.cg.u32 %0, [%4];\n\tld.global.cg.u32 %1, [%4+%5];\n\t"
                 "ld.global.cg.u32 %2, [%4+%6];\n\tld.global.cg.u32 %3, [%4+%7];"
                 : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3])
                 : "l"(base), "n"(kStrideBytes), "n"(2 * kStrideBytes), "n"(3 * kStrideBytes));
  } else if constexpr (W == 8) {
    asm volatile("ld.global.cg.u32 %0, [%8];\n\tld.global.cg.u32 %1, [%8+%9];\n\t"
                 "ld.global.cg.u32 %2, [%8+%10];\n\tld.global.cg.u32 %3, [%8+%11];\n\t"
                 "ld.global.cg.u32 %4, [%8+%12];\n\tld.global.cg.u32 %5, [%8+%13];\n\t"
                 "ld.global.cg.u32 %6, [%8+%14];\n\tld.global.cg.u32 %7, [%8+%15];"
                 : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7])
                 : "l"(base), "n"(kStrideBytes), "n"(2 * kStrideBytes), "n"(3 * kStrideBytes),
                   "n"(4 * kStrideBytes), "n"(5 * kStrideBytes), "n"(6 * kStrideBytes), "n"(7 * kStrideBytes));
  } else {
    asm volatile("ld.global.cg.u32 %0, [%16];\n\tld.global.cg.u32 %1, [%16+%17];\n\t"
                 "ld.global.cg.u32 %2, [%16+%18];\n\tld.global.cg.u32 %3, [%16+%19];\n\t"
                 "ld.global.cg.u32 %4, [%16+%20];\n\tld.global.cg.u32 %5, [%16+%21];\n\t"
                 "ld.global.cg.u32 %6, [%16+%22];\n\tld.global.cg.u32 %7, [%16+%23];\n\t"
                 "ld.global.cg.u32 %8, [%16+%24];\n\tld.global.cg.u32 %9, [%16+%25];\n\t"
                 "ld.global.cg.u32 %10, [%16+%26];\n\tld.global.cg.u32 %11, [%16+%27];\n\t"
                 "ld.global.cg.u32 %12, [%16+%28];\n\tld.global.cg.u32 %13, [%16+%29];\n\t"
                 "ld.global.cg.u32 %14, [%16+%30];\n\tld.global.cg.u32 %15, [%16+%31];"
                 : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7]),
                   "=r"(v[8]), "=r"(v[9]), "=r"(v[10]), "=r"(v[11]), "=r"(v[12]), "=r"(v[13]), "=r"(v[14]),
                   "=r"(v[15])
                 : "l"(base), "n"(kStrideBytes), "n"(2 * kStrideBytes), "n"(3 * kStrideBytes),
                   "n"(4 * kStrideBytes), "n"(5 * kStrideBytes), "n"(6 * kStrideBytes), "n"(7 * kStrideBytes),
                   "n"(8 * kStrideBytes), "n"(9 * kStrideBytes), "n"(10 * kStrideBytes), "n"(11 * kStrideBytes),
                   "n"(12 * kStrideBytes), "n"(13 * kStrideBytes), "n"(14 * kStrideBytes), "n"(15 * kStrideBytes));
  }
}

// One page score (FP32 bits) of the SCORE stage's 4-byte score array, as a {score, tag} pair for the record logic
// (complete at this stage's wait: the SCORE stage kernel finished; the scores carry no tag).
__device__ __forceinline__ uint2 ld_score4(const uint8_t *recs, int page, uint32_t tag) {
  uint32_t v;
  asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(recs + size_t(page) * 4) : "memory");
  return make_uint2(v, tag);
}

// Ordered scores of pages tid + i * 512 (i < W, clamped to n - 1) from the tagged 8-byte score records;
// with poll, every load is re-issued until its record carries `tag` (all W loads stay in flight at once).
template <int W>
__device__ __forceinline__ void load_scores(const uint8_t *recs, uint32_t tag, bool poll, int n, int tid,
                                            uint32_t (&o)[W]) {
  if (!poll) {
    // Complete records (the non-mega TOPK reads them after the SCORE stage kernel's completion): only the 4-byte
    // scores, by plain L2 loads (ld.global.cg, no volatile ordering), so all W loads of a thread are in flight at once
    // (the volatile strong loads were issued and consumed about five at a time, one L2 round trip per five).
    ldcg_scores<W, kSelThreads * 4>(recs + size_t(tid) * 4, o);
#pragma unroll
    for (int i = 0; i < W; ++i) o[i] = tid + i * kSelThreads < n ? o[i] : 0u;
    return;
  }
  // Pages >= n are not ranked (callers ignore their value): no load, so no thread polls a clamped copy.
  uint2 r[W];
#pragma unroll
  for (int i = 0; i < W; ++i) {
    const int page = tid + i * kSelThreads;
    r[i] = page < n ? ld_score4(recs, page, tag) : make_uint2(0u, tag);
  }
  uint32_t pending = 0u;
#pragma unroll
  for (int i = 0; i < W; ++i)
    if (poll && r[i].y != tag) pending |= 1u << i;
  while (pending) {
    // Backed off while many records are missing (SCORE stragglers still stream their pages).
    if (W >= 4 && __popc(pending) > W / 4) __nanosleep(256);
#pragma unroll
    for (int i = 0; i < W; ++i)
      if (pending & (1u << i)) r[i] = ld_score4(recs, tid + i * kSelThreads, tag);
#pragma unroll
    for (int i = 0; i < W; ++i)
      if ((pending & (1u << i)) && r[i].y == tag) pending &= ~(1u << i);
  }
#pragma unroll
  for (int i = 0; i < W; ++i) o[i] = r[i].x;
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
__device__ __noinline__ void select_history(const uint8_t *recs, uint32_t tag, int n, Scratch &s) {
  const int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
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
__device__ __noinline__ bool select_threshold(const uint8_t *recs, uint32_t tag, bool poll, int n, Scratch &s) {
  const int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  uint32_t o[W];
  uint32_t m = 0u;
  bool has = false;
  // Every record polled at once, from clamped (always valid) addresses.
  load_scores<W>(recs, tag, poll, n, tid, o);
#pragma unroll
  for (int i = 0; i < W; ++i) {
    const int page = tid + i * kSelThreads;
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
  const uint32_t second = __popc(tied) >= 2 ? first : __reduce_max_sync(0xffffffffu, (has && m != first) ? m : 0u);
  if (lane == 0) s.lo[warp] = __popc(holders) >= 2 ? second : 0u;
  if (lane == 0) s.hi[warp] = __popc(holders) >= 2 ? 1u : 0u;
  worker_sync();
  // Every warp with two page-holding lanes holds two values >= its second-largest lane maximum: over
  // eight such warps, at least 16 pages score >= their minimum T (warps without pages do not count).
  uint32_t threshold = 0xffffffffu;
  int qualified = 0;
#pragma unroll
  for (int w = 0; w < kSelWarps; ++w)
    if (s.hi[w] != 0u) {
      threshold = min(threshold, s.lo[w]);
      ++qualified;
    }
  if (qualified < 8) threshold = 0u;  // fewer than 16 guaranteed values: every page is a candidate
  int c = 0;
#pragma unroll
  for (int i = 0; i < W; ++i) c += (tid + i * kSelThreads < n && o[i] >= threshold) ? 1 : 0;
  int incl = c;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, incl, d);
    if (lane >= d) incl += v;
  }
  if (lane == 31) s.count[warp] = uint32_t(incl);
  worker_sync();
  int offset = 0, total = 0;
#pragma unroll
  for (int w = 0; w < kSelWarps; ++w) {
    const int cw = int(s.count[w]);
    offset += w < warp ? cw : 0;
    total += cw;
  }
  if (total > kMaxCandidates) return false;  // uniform: every thread read the same counts
  int pos = offset + incl - c;
#pragma unroll
  for (int i = 0; i < W; ++i) {
    const int page = tid + i * kSelThreads;
    if (page < n && o[i] >= threshold) {
      s.exact[pos] = (uint64_t(o[i]) << 32) | uint64_t(~uint32_t(page));
      ++pos;
    }
  }
  worker_sync();
  if (total <= kSelThreads / 4) {
    // Four consecutive lanes rank one candidate, each over a quarter of the keys.
    const int t = tid >> 2, q = tid & 3;
    const uint64_t key = t < total ? s.exact[t] : 0ull;
    int rank = 0;
#pragma unroll 4
    for (int j = q; j < total; j += 4) rank += s.exact[j] > key ? 1 : 0;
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
  const uint2 a = ld_score4(recs, p0 < n ? p0 : n - 1, tag), b = ld_score4(recs, p1 < n ? p1 : n - 1, tag);
  (void)poll;  // complete scores (the SCORE stage kernel finished at this stage's wait)
  const float v0 = __uint_as_float(a.x), v1 = __uint_as_float(b.x);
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
// its exact key; eight lanes rank each candidate over all n keys. The same keys, tie-break and
// selection as the threshold pass, without its threshold / count / compaction steps. Writes
// s.selected[0..14].
__device__ __noinline__ void select_direct64(const uint8_t *recs, uint32_t tag, bool poll, int n, Scratch &s) {
  const int tid = int(threadIdx.x);
  uint32_t o[1];
  load_scores<1>(recs, tag, poll, n, tid, o);
  if (tid < n) s.exact[tid] = (uint64_t(rt::ordered_score(__uint_as_float(o[0]))) << 32) | uint64_t(~uint32_t(tid));
  worker_sync();
  // Eight consecutive lanes rank one candidate (64 candidates x 8 = the 512 threads), each over an eighth of the keys.
  static_assert(64 * 8 == kSelThreads, "eight lanes per candidate");
  const int t = tid >> 3, q = tid & 7;
  const uint64_t key = t < n ? s.exact[t] : 0ull;
  int rank = 0;
#pragma unroll 4
  for (int j = q; j < n; j += 8) rank += s.exact[j] > key ? 1 : 0;
  rank += __shfl_xor_sync(0xffffffffu, rank, 1);
  rank += __shfl_xor_sync(0xffffffffu, rank, 2);
  rank += __shfl_xor_sync(0xffffffffu, rank, 4);
  if (t < n && q == 0 && rank < 15) s.selected[rank] = t;
  worker_sync();
}

// All 512 worker threads call. output[0..15]: selected logical pages ascending (-1 padded).
__device__ __forceinline__ void select(const uint8_t *recs, uint32_t tag, bool poll, int visible_pages,
                                       Scratch &s, int *output) {
  const int tid = int(threadIdx.x);
  if (visible_pages <= 16) {
    if (tid < 16) output[tid] = tid < visible_pages ? tid : -1;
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
    if (!select_threshold<1>(recs, tag, poll, n, s)) select_history<1>(recs, tag, n, s);
  } else if (n <= 2 * kSelThreads) {
    if (!select_threshold<2>(recs, tag, poll, n, s)) select_history<2>(recs, tag, n, s);
  } else if (n <= 4 * kSelThreads) {
    if (!select_threshold<4>(recs, tag, poll, n, s)) select_history<4>(recs, tag, n, s);
  } else if (n <= 8 * kSelThreads) {
    if (!select_threshold<8>(recs, tag, poll, n, s)) select_history<8>(recs, tag, n, s);
  } else {
    if (!select_threshold<16>(recs, tag, poll, n, s)) select_history<16>(recs, tag, n, s);
  }
  if (tid < 32) {
    int page = tid < 15 ? s.selected[tid] : (tid == 15 ? n : INT_MAX);
#pragma unroll
    for (int span = 2; span <= 16; span *= 2) {
#pragma unroll
      for (int stride = span / 2; stride > 0; stride /= 2) {
        const int peer = __shfl_xor_sync(0xffffffffu, page, stride);
        page = ((tid & span) == 0) == ((tid & stride) == 0) ? min(page, peer) : max(page, peer);
      }
    }
    if (tid < 16) output[tid] = page;
  }
  worker_sync();
}

// ---- Two rows at once (an overflow owner's primary and overflow rows): the same selection on each half of the worker
// warps (kThreads = 256 threads, 8 warps), with the half's own named barrier and scratch. Keys, tie-break, threshold rule
// and candidate ranking are those above; only the thread count differs. ----
namespace half {

constexpr int kThreads = kWorkerThreads / 2;
constexpr int kWarps = kThreads / 32;
static_assert(kWarps == 8, "two halves of 8 worker warps");
constexpr int kMaxW = 16;  // ranked pages <= kMaxW * kThreads

struct alignas(16) Scratch {
  uint64_t exact[kMaxCandidates];  // threshold pass: exact keys (ordered score << 32 | ~page)
  uint32_t cand[kWarps][16];       // per-warp top-16 keys, descending
  uint32_t slots[16];              // block top-16 keys, descending
  uint32_t lo[kWarps];
  uint32_t hi[kWarps];
  uint32_t count[kWarps];
  int selected[16];
};

template <int kBar>
__device__ __forceinline__ void hsync() {
  asm volatile("bar.sync %0, %1;" ::"n"(kBar), "n"(kThreads) : "memory");
}

// load_scores over the half's threads (tid = the half's thread index).
template <int W>
__device__ __forceinline__ void load_scores(const uint8_t *recs, uint32_t tag, bool poll, int n, int tid,
                                            uint32_t (&o)[W]) {
  if (!poll) {  // complete records: plain L2 loads of the scores, all in flight (as the full-block load_scores)
    ldcg_scores<W, kThreads * 4>(recs + size_t(tid) * 4, o);
#pragma unroll
    for (int i = 0; i < W; ++i) o[i] = tid + i * kThreads < n ? o[i] : 0u;
    return;
  }
  uint2 r[W];
#pragma unroll
  for (int i = 0; i < W; ++i) {
    const int page = tid + i * kThreads;
    r[i] = page < n ? ld_score4(recs, page, tag) : make_uint2(0u, tag);
  }
  uint32_t pending = 0u;
#pragma unroll
  for (int i = 0; i < W; ++i)
    if (poll && r[i].y != tag) pending |= 1u << i;
  while (pending) {
    if (W >= 4 && __popc(pending) > W / 4) __nanosleep(256);
#pragma unroll
    for (int i = 0; i < W; ++i)
      if (pending & (1u << i)) r[i] = ld_score4(recs, tid + i * kThreads, tag);
#pragma unroll
    for (int i = 0; i < W; ++i)
      if ((pending & (1u << i)) && r[i].y == tag) pending &= ~(1u << i);
  }
#pragma unroll
  for (int i = 0; i < W; ++i) o[i] = r[i].x;
}

// block_top16 over the half: per-warp top-16 lists, then warp 0 merges the 8 lists (lane l: entries 4 l .. 4 l + 3 of
// the flattened lists, a quarter of warp l / 4's descending list).
template <int W, int kBar>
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
  hsync<kBar>();
  if (warp == 0) {
    static_assert(kWarps * 16 == 32 * 4, "four candidates per lane");
    const uint4 w0 = reinterpret_cast<const uint4 *>(s.cand)[lane];
    uint32_t run[4] = {w0.x, w0.y, w0.z, w0.w};
#pragma unroll
    for (int round = 0; round < 16; ++round) {
      const uint32_t winner = __reduce_max_sync(0xffffffffu, run[0]);
      if (lane == 0) s.slots[round] = winner;
      const bool won = run[0] == winner;
#pragma unroll
      for (int i = 0; i < 3; ++i) run[i] = won ? run[i + 1] : run[i];
      run[3] = won ? 0u : run[3];
    }
  }
  hsync<kBar>();
}

// select_history over the half (n = ranked history pages, 16 <= n <= W * kThreads).
template <int W, int kBar>
__device__ __noinline__ void select_history(const uint8_t *recs, uint32_t tag, int n, Scratch &s, int tid) {
  const int lane = tid & 31, warp = tid >> 5;
  uint32_t o[W];
  uint32_t lo = 0xffffffffu, hi = 0u;
  load_scores<W>(recs, tag, false, n, tid, o);  // complete: select_threshold saw every tag
#pragma unroll
  for (int i = 0; i < W; ++i) {
    const int page = tid + i * kThreads;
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
  hsync<kBar>();
#pragma unroll
  for (int w = 0; w < kWarps; ++w) {
    lo = min(lo, s.lo[w]);
    hi = max(hi, s.hi[w]);
  }
  const uint32_t range = hi - lo;
  const int shift = max(0, 16 - __clz(range));
  uint32_t keys[W];
#pragma unroll
  for (int i = 0; i < W; ++i) {
    const int page = tid + i * kThreads;
    keys[i] = page < n ? (((o[i] - lo) >> shift) << 16) | (~uint32_t(page) & 0xffffu) : 0u;
  }
  block_top16<W, kBar>(keys, s, tid);
  const uint32_t boundary = s.slots[14] >> 16;
  if (shift == 0 || (s.slots[15] >> 16) != boundary) {
    if (tid < 15) s.selected[tid] = key_page(s.slots[tid]);
    hsync<kBar>();
    return;
  }
  int strict = 0;
  while (strict < 15 && (s.slots[strict] >> 16) > boundary) ++strict;
  if (tid < strict) s.selected[tid] = key_page(s.slots[tid]);
  const uint32_t mask = (1u << shift) - 1u;
#pragma unroll
  for (int i = 0; i < W; ++i) {
    const int page = tid + i * kThreads;
    const bool in = page < n && ((o[i] - lo) >> shift) == boundary;
    keys[i] = in ? (((o[i] - lo) & mask) << 16) | (~uint32_t(page) & 0xffffu) : 0u;
  }
  block_top16<W, kBar>(keys, s, tid);  // its first barrier orders every read of the level-1 slots
  if (tid >= strict && tid < 15) s.selected[tid] = key_page(s.slots[tid - strict]);
  hsync<kBar>();
}

// select_threshold over the half: the threshold rule needs eight warps with two page-holding lanes (all eight here).
template <int W, int kBar>
__device__ __noinline__ bool select_threshold(const uint8_t *recs, uint32_t tag, bool poll, int n, Scratch &s, int tid) {
  const int lane = tid & 31, warp = tid >> 5;
  uint32_t o[W];
  uint32_t m = 0u;
  bool has = false;
  load_scores<W>(recs, tag, poll, n, tid, o);
#pragma unroll
  for (int i = 0; i < W; ++i) {
    const int page = tid + i * kThreads;
    o[i] = page < n ? rt::ordered_score(__uint_as_float(o[i])) : 0u;
    if (page < n) {
      m = has ? max(m, o[i]) : o[i];
      has = true;
    }
  }
  const uint32_t holders = __ballot_sync(0xffffffffu, has);
  const uint32_t first = __reduce_max_sync(0xffffffffu, has ? m : 0u);
  const uint32_t tied = __ballot_sync(0xffffffffu, has && m == first);
  const uint32_t second = __popc(tied) >= 2 ? first : __reduce_max_sync(0xffffffffu, (has && m != first) ? m : 0u);
  if (lane == 0) s.lo[warp] = __popc(holders) >= 2 ? second : 0u;
  if (lane == 0) s.hi[warp] = __popc(holders) >= 2 ? 1u : 0u;
  hsync<kBar>();
  uint32_t threshold = 0xffffffffu;
  int qualified = 0;
#pragma unroll
  for (int w = 0; w < kWarps; ++w)
    if (s.hi[w] != 0u) {
      threshold = min(threshold, s.lo[w]);
      ++qualified;
    }
  if (qualified < 8) threshold = 0u;  // fewer than 16 guaranteed values: every page is a candidate
  int c = 0;
#pragma unroll
  for (int i = 0; i < W; ++i) c += (tid + i * kThreads < n && o[i] >= threshold) ? 1 : 0;
  int incl = c;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, incl, d);
    if (lane >= d) incl += v;
  }
  if (lane == 31) s.count[warp] = uint32_t(incl);
  hsync<kBar>();
  int offset = 0, total = 0;
#pragma unroll
  for (int w = 0; w < kWarps; ++w) {
    const int cw = int(s.count[w]);
    offset += w < warp ? cw : 0;
    total += cw;
  }
  if (total > kMaxCandidates) return false;  // uniform: every thread of the half read the same counts
  int pos = offset + incl - c;
#pragma unroll
  for (int i = 0; i < W; ++i) {
    const int page = tid + i * kThreads;
    if (page < n && o[i] >= threshold) {
      s.exact[pos] = (uint64_t(o[i]) << 32) | uint64_t(~uint32_t(page));
      ++pos;
    }
  }
  hsync<kBar>();
  if (total <= kThreads / 4) {
    // Four consecutive lanes rank one candidate, each over a quarter of the keys.
    const int t = tid >> 2, q = tid & 3;
    const uint64_t key = t < total ? s.exact[t] : 0ull;
    int rank = 0;
#pragma unroll 4
    for (int j = q; j < total; j += 4) rank += s.exact[j] > key ? 1 : 0;
    rank += __shfl_xor_sync(0xffffffffu, rank, 1);
    rank += __shfl_xor_sync(0xffffffffu, rank, 2);
    if (t < total && q == 0 && rank < 15) s.selected[rank] = int(~uint32_t(key));
  } else if (total <= kThreads / 2) {
    // Two consecutive lanes rank one candidate, each over half of the keys (the half has 256 threads: up to 128
    // candidates stay off the one-thread-per-candidate loop, as the full block's four-lane ranking does).
    const int t = tid >> 1, q = tid & 1;
    const uint64_t key = t < total ? s.exact[t] : 0ull;
    int rank = 0;
#pragma unroll 4
    for (int j = q; j < total; j += 2) rank += s.exact[j] > key ? 1 : 0;
    rank += __shfl_xor_sync(0xffffffffu, rank, 1);
    if (t < total && q == 0 && rank < 15) s.selected[rank] = int(~uint32_t(key));
  } else {
    for (int t = tid; t < total; t += kThreads) {
      const uint64_t key = s.exact[t];
      int rank = 0;
#pragma unroll 4
      for (int j = 0; j < total; ++j) rank += s.exact[j] > key ? 1 : 0;
      if (rank < 15) s.selected[rank] = int(~uint32_t(key));
    }
  }
  hsync<kBar>();
  return true;
}

// 16 <= n <= 64 ranked pages: every page is a candidate; four lanes rank each candidate (64 x 4 = the half's threads).
template <int kBar>
__device__ __noinline__ void select_direct64(const uint8_t *recs, uint32_t tag, bool poll, int n, Scratch &s, int tid) {
  uint32_t o[1];
  load_scores<1>(recs, tag, poll, n, tid, o);
  if (tid < n) s.exact[tid] = (uint64_t(rt::ordered_score(__uint_as_float(o[0]))) << 32) | uint64_t(~uint32_t(tid));
  hsync<kBar>();
  static_assert(64 * 4 == kThreads, "four lanes per candidate");
  const int t = tid >> 2, q = tid & 3;
  const uint64_t key = t < n ? s.exact[t] : 0ull;
  int rank = 0;
#pragma unroll 4
  for (int j = q; j < n; j += 4) rank += s.exact[j] > key ? 1 : 0;
  rank += __shfl_xor_sync(0xffffffffu, rank, 1);
  rank += __shfl_xor_sync(0xffffffffu, rank, 2);
  if (t < n && q == 0 && rank < 15) s.selected[rank] = t;
  hsync<kBar>();
}

// The half's threads call (tid = the half's thread index). output[0..15]: selected logical pages ascending (-1 padded).
// The caller guarantees visible_pages - 1 <= kMaxW * kThreads.
template <int kBar>
__device__ __forceinline__ void select(const uint8_t *recs, uint32_t tag, bool poll, int visible_pages, Scratch &s,
                                       int *output, int tid) {
  if (visible_pages <= 16) {
    if (tid < 16) output[tid] = tid < visible_pages ? tid : -1;
    hsync<kBar>();
    return;
  }
  const int n = visible_pages - 1;
  if (n <= 64) {
    select_direct64<kBar>(recs, tag, poll, n, s, tid);
  } else if (n <= kThreads) {
    if (!select_threshold<1, kBar>(recs, tag, poll, n, s, tid)) select_history<1, kBar>(recs, tag, n, s, tid);
  } else if (n <= 2 * kThreads) {
    if (!select_threshold<2, kBar>(recs, tag, poll, n, s, tid)) select_history<2, kBar>(recs, tag, n, s, tid);
  } else if (n <= 4 * kThreads) {
    if (!select_threshold<4, kBar>(recs, tag, poll, n, s, tid)) select_history<4, kBar>(recs, tag, n, s, tid);
  } else if (n <= 8 * kThreads) {
    if (!select_threshold<8, kBar>(recs, tag, poll, n, s, tid)) select_history<8, kBar>(recs, tag, n, s, tid);
  } else {
    if (!select_threshold<16, kBar>(recs, tag, poll, n, s, tid)) select_history<16, kBar>(recs, tag, n, s, tid);
  }
  if (tid < 32) {
    int page = tid < 15 ? s.selected[tid] : (tid == 15 ? n : INT_MAX);
#pragma unroll
    for (int span = 2; span <= 16; span *= 2) {
#pragma unroll
      for (int stride = span / 2; stride > 0; stride /= 2) {
        const int peer = __shfl_xor_sync(0xffffffffu, page, stride);
        page = ((tid & span) == 0) == ((tid & stride) == 0) ? min(page, peer) : max(page, peer);
      }
    }
    if (tid < 16) output[tid] = page;
  }
  hsync<kBar>();
}

}  // namespace half

}  // namespace attention_b17_24::ATTENTION_NS::topk
