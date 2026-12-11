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

#include "../common/sync.cuh"
#include "../common/tc_mma.cuh"
#include "common/kernel/include/sm100_m3_decode_topk_runtime.hpp" // ordered_score

namespace mega_attention_b13_16::MEGA_ATTENTION_NS::topk {

namespace rt = cutlass::m3_decode::collective::runtime_topk;

constexpr int kMaxCandidates = 512; // threshold pass; more candidates take the bucket path
// The selection runs on the 512 worker threads, so a thread holds W <= 16 scores (the smallest
// power of two >= ceil(n / 512), or 16 in the bucket path): with 608 threads per CTA a thread has
// at most 104 registers, and larger arrays spill to local memory, an L2 round trip with the
// shared-memory carve-out.
constexpr int kSelThreads = kWorkerThreads;
constexpr int kSelWarps = kWorkerWarps;

struct alignas(16) Scratch {
  uint64_t exact[kMaxCandidates]; // threshold pass: exact keys (ordered score << 32 | ~page)
  uint32_t cand[kSelWarps][16];   // per-warp top-16 keys, descending
  uint64_t cand64[kSelWarps]
                 [16]; // threshold pass, many candidates: per-warp top-16 exact keys, descending
  uint32_t slots[16];  // block top-16 keys, descending
  uint32_t lo[kSelWarps];
  uint32_t hi[kSelWarps];
  uint32_t wmax[kSelWarps]; // threshold pass: each warp's largest lane maximum (valid when hi[warp]
                            // >= 1)
  int ncand;                // threshold pass: candidate slots reserved in exact (atomic compaction)
  int selected[16];
};

// Raw FP32 score bits of pages tid + i * 512 (i < W) from the tagged 8-byte score records (the
// callers convert them with rt::ordered_score); with poll, every pending load is re-issued until
// its record carries `tag` (all pending loads stay in flight at once).
template <int W>
__device__ __forceinline__ void load_scores(const uint8_t *recs, uint32_t tag, bool poll, int n,
                                            int tid, uint32_t (&o)[W]) {
  // Pages >= n are not ranked (callers ignore their value): no load, the value 0 and `tag`, so the
  // poll skips them.
  uint2 r[W];
#pragma unroll
  for (int i = 0; i < W; ++i) {
    const int page = tid + i * kSelThreads;
    r[i] = page < n ? ld_rec64(recs + size_t(page) * 8) : make_uint2(0u, tag);
  }
  uint32_t pending = 0u;
#pragma unroll
  for (int i = 0; i < W; ++i)
    if (poll && r[i].y != tag)
      pending |= 1u << i;
  while (pending) {
    // Backed off while many records are missing (SCORE stragglers still stream their pages).
    if (W >= 4 && __popc(pending) > W / 4)
      __nanosleep(256);
#pragma unroll
    for (int i = 0; i < W; ++i)
      if (pending & (1u << i))
        r[i] = ld_rec64(recs + size_t(tid + i * kSelThreads) * 8);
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

// Block top-16 of 32-bit keys (0 = no candidate; valid keys are unique). All 512 worker threads
// call; s.slots holds the result when this returns.
template <int W>
__device__ __forceinline__ void block_top16(uint32_t (&keys)[W], Scratch &s, int tid) {
  const int lane = tid & 31, warp = tid >> 5;
  sort_desc(keys);
#pragma unroll
  for (int round = 0; round < 16; ++round) {
    const uint32_t winner = __reduce_max_sync(0xffffffffu, keys[0]);
    if (lane == 0)
      s.cand[warp][round] = winner;
    const bool won = keys[0] == winner;
#pragma unroll
    for (int i = 0; i < W - 1; ++i)
      keys[i] = won ? keys[i + 1] : keys[i];
    keys[W - 1] = won ? 0u : keys[W - 1];
  }
  worker_sync();
  if (warp == 0) { // lane l: entries 8 l .. 8 l + 7 (half of one warp's descending list)
    static_assert(kSelWarps * 16 == 32 * 8, "eight candidates per lane");
    const uint4 w0 = reinterpret_cast<const uint4 *>(s.cand)[2 * lane];
    const uint4 w1 = reinterpret_cast<const uint4 *>(s.cand)[2 * lane + 1];
    uint32_t run[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
    for (int round = 0; round < 16; ++round) {
      const uint32_t winner = __reduce_max_sync(0xffffffffu, run[0]);
      if (lane == 0)
        s.slots[round] = winner;
      const bool won = run[0] == winner;
#pragma unroll
      for (int i = 0; i < 7; ++i)
        run[i] = won ? run[i + 1] : run[i];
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
  load_scores<W>(recs, tag, false, n, tid, o); // complete: select_threshold saw every tag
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
  const int shift = max(0, 16 - __clz(range)); // bit length of the range minus 16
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
    if (tid < 15)
      s.selected[tid] = key_page(s.slots[tid]);
    cp_async_wait_all(); // the caller's page-table copies (read after this barrier)
    worker_sync();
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
    const int page = tid + i * kSelThreads;
    const bool in = page < n && ((o[i] - lo) >> shift) == boundary;
    keys[i] = in ? (((o[i] - lo) & mask) << 16) | (~uint32_t(page) & 0xffffu) : 0u;
  }
  block_top16(keys, s, tid); // its first barrier orders every read of the level-1 slots
  if (tid >= strict && tid < 15)
    s.selected[tid] = key_page(s.slots[tid - strict]);
  cp_async_wait_all(); // the caller's page-table copies (read after this barrier)
  worker_sync();
}

// Threshold pass. T = the larger of two lower bounds of the 15th largest score: the smallest
// second-largest lane maximum over the warps that hold pages in two or more lanes (at least eight
// of them: each holds two values >= it, so at least 16 pages score >= it), and, when at least 15
// warps hold pages, the (holders - 14)-th smallest warp maximum (at least 15 warps hold a value >=
// it). The top 15 all score >= T. The pages >= T are compacted (exact 64-bit keys, slots reserved
// atomically, in any order) and ranked: four lanes per candidate counting the keys above it, or
// (more than 128 candidates) per-warp top-16 extraction and a warp-0 merge, both independent of the
// slot order. Returns false (nothing selected) when more than kMaxCandidates pages reach T.
template <int W>
__device__ __noinline__ bool select_threshold(const uint8_t *recs, uint32_t tag, int n,
                                              Scratch &s) {
  const int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  uint32_t o[W];
  uint32_t m = 0u;
  bool has = false;
  // Every record of a page < n polled at once (pages >= n take no load).
  load_scores<W>(recs, tag, true, n, tid, o);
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
  const uint32_t second =
      __popc(tied) >= 2 ? first : __reduce_max_sync(0xffffffffu, (has && m != first) ? m : 0u);
  if (lane == 0) {
    s.lo[warp] = __popc(holders) >= 2 ? second : 0u;
    s.hi[warp] = uint32_t(min(__popc(holders), 2));
    s.wmax[warp] = first;
  }
  if (tid == 0)
    s.ncand = 0; // the compaction's slot counter (its atomics follow the barrier below)
  worker_sync();
  // Every warp with two page-holding lanes holds two values >= its second-largest lane maximum:
  // over eight such warps, at least 16 pages score >= their minimum (warps without pages do not
  // count). Every warp holding a page holds a value >= its maximum: with h >= 15 such warps, at
  // least 15 of them hold one >= the (h - 14)-th smallest maximum (16 warps: the second smallest,
  // ties included). Lane w reads warp w's entries; minima and counts are warp reductions.
  static_assert(kSelWarps <= 32, "one lane per selecting warp");
  const uint32_t hw = lane < kSelWarps ? s.hi[lane] : 0u;
  const bool qual = hw >= 2u;
  const int qualified = __popc(__ballot_sync(0xffffffffu, qual));
  uint32_t threshold = __reduce_min_sync(0xffffffffu, qual ? s.lo[lane] : 0xffffffffu);
  if (qualified < 8)
    threshold = 0u; // fewer than 16 guaranteed values: every page is a candidate
  {
    const bool held = hw >= 1u;
    const uint32_t wm = held ? s.wmax[lane] : 0xffffffffu;
    const int warps_held = __popc(__ballot_sync(0xffffffffu, held));
    const uint32_t min1 = __reduce_min_sync(0xffffffffu, wm);
    uint32_t bound = 0u;
    if (warps_held == kSelWarps) {
      const int at_min = __popc(__ballot_sync(0xffffffffu, held && wm == min1));
      bound = at_min >= 2 ? min1
                          : __reduce_min_sync(0xffffffffu, held && wm != min1 ? wm : 0xffffffffu);
    } else if (warps_held == kSelWarps - 1) {
      bound = min1;
    }
    static_assert(kSelWarps == 16,
                  "16 or 15 holding warps leave at least 15 warp maxima >= the bound");
    threshold = max(threshold, bound);
  }
  // The pages >= T, compacted into exact through one shared slot counter (each thread reserves its
  // candidates' slots with one atomic; the slot order varies, the ranking below does not depend on
  // it). Slots past kMaxCandidates are not written: that many candidates take the bucket path.
  int c = 0;
#pragma unroll
  for (int i = 0; i < W; ++i)
    c += (tid + i * kSelThreads < n && o[i] >= threshold) ? 1 : 0;
  int pos = c != 0 ? atomicAdd(&s.ncand, c) : 0;
#pragma unroll
  for (int i = 0; i < W; ++i) {
    const int page = tid + i * kSelThreads;
    if (page < n && o[i] >= threshold) {
      if (pos < kMaxCandidates)
        s.exact[pos] = (uint64_t(o[i]) << 32) | uint64_t(~uint32_t(page));
      ++pos;
    }
  }
  worker_sync();
  const int total = *reinterpret_cast<const volatile int *>(&s.ncand);
  if (total > kMaxCandidates)
    return false; // uniform: every thread read the same count
  if (total <= kSelThreads / 4) {
    // Four consecutive lanes rank one candidate, each over a quarter of the keys.
    const int t = tid >> 2, q = tid & 3;
    const uint64_t key = t < total ? s.exact[t] : 0ull;
    int rank = 0;
    if (t < total) { // only the candidates' lanes rank (the shuffles below reconverge)
#pragma unroll 4
      for (int j = q; j < total; j += 4)
        rank += s.exact[j] > key ? 1 : 0;
    }
    rank += __shfl_xor_sync(0xffffffffu, rank, 1);
    rank += __shfl_xor_sync(0xffffffffu, rank, 2);
    if (t < total && q == 0 && rank < 15)
      s.selected[rank] = int(~uint32_t(key));
  } else {
    // More candidates (<= kSelThreads, one per thread): each warp extracts its 16 largest exact
    // keys (unique 64-bit keys: high word by one max reduction, the low word among the lanes
    // holding it by a second), then warp 0 extracts the 15 largest of the 16 warps' lists (8
    // entries per lane, each lane's run descending). The same 15 keys as ranking every candidate
    // against all the others (the top 15 of the union of the per-warp top 16s), in rank order.
    uint64_t key =
        tid < total ? s.exact[tid] : 0ull; // valid keys are never 0 (their low word is ~page)
#pragma unroll 1
    for (int round = 0; round < 16; ++round) {
      const uint32_t hi = __reduce_max_sync(0xffffffffu, uint32_t(key >> 32));
      const uint32_t lo =
          __reduce_max_sync(0xffffffffu, uint32_t(key >> 32) == hi ? uint32_t(key) : 0u);
      const uint64_t winner = (uint64_t(hi) << 32) | lo;
      if (lane == 0)
        s.cand64[warp][round] = winner;
      if (key == winner)
        key = 0ull;
    }
    worker_sync();
    if (warp == 0) {
      static_assert(kSelWarps * 16 == 32 * 8, "eight candidates per lane");
      uint64_t run[8];
#pragma unroll
      for (int i = 0; i < 8; ++i)
        run[i] = (&s.cand64[0][0])[8 * lane + i];
#pragma unroll 1
      for (int round = 0; round < 15; ++round) {
        const uint32_t hi = __reduce_max_sync(0xffffffffu, uint32_t(run[0] >> 32));
        const uint32_t lo =
            __reduce_max_sync(0xffffffffu, uint32_t(run[0] >> 32) == hi ? uint32_t(run[0]) : 0u);
        const uint64_t winner = (uint64_t(hi) << 32) | lo;
        if (lane == 0)
          s.selected[round] = int(~uint32_t(winner));
        const bool won = run[0] == winner;
#pragma unroll
        for (int i = 0; i < 7; ++i)
          run[i] = won ? run[i + 1] : run[i];
        run[7] = won ? 0ull : run[7];
      }
    }
  }
  cp_async_wait_all(); // the caller's page-table copies (read after this barrier)
  worker_sync();
  return true;
}

// 16 <= n <= 64 ranked pages: every page is a candidate. Thread p < n polls page p's record and
// stores its exact key; four lanes rank each candidate over all n keys. The same keys, tie-break
// and selection as the threshold pass, without its threshold / count / compaction steps. Writes
// s.selected[0..14].
__device__ __noinline__ void select_direct64(const uint8_t *recs, uint32_t tag, int n, Scratch &s) {
  const int tid = int(threadIdx.x);
  uint32_t o[1];
  load_scores<1>(recs, tag, true, n, tid, o);
  if (tid < n)
    s.exact[tid] =
        (uint64_t(rt::ordered_score(__uint_as_float(o[0]))) << 32) | uint64_t(~uint32_t(tid));
  worker_sync();
  const int t = tid >> 2, q = tid & 3;
  const uint64_t key = t < n ? s.exact[t] : 0ull;
  int rank = 0;
  if (t < n) { // only the candidates' lanes rank (the shuffles below reconverge)
#pragma unroll 4
    for (int j = q; j < n; j += 4)
      rank += s.exact[j] > key ? 1 : 0;
  }
  rank += __shfl_xor_sync(0xffffffffu, rank, 1);
  rank += __shfl_xor_sync(0xffffffffu, rank, 2);
  if (t < n && q == 0 && rank < 15)
    s.selected[rank] = t;
  cp_async_wait_all(); // the caller's page-table copies (read after this barrier)
  worker_sync();
}

// All 512 worker threads call, visible_pages > 16: s.selected[0..14] holds the 15 selected history
// pages (in rank order) once this returns (the last barrier of the selection also completes the
// caller's cp.async copies).
__device__ __forceinline__ void select(const uint8_t *recs, uint32_t tag, int visible_pages,
                                       Scratch &s) {
  const int n = visible_pages - 1;
  // Every row polls block-wide (one record per thread for n <= 512): all of the row's record loads
  // are in flight at once, instead of one polling warp's while the other warps wait.
  static_assert(16 * kSelThreads >= kMaxPages, "W <= 16 covers every row");
  // The bucket path (more than kMaxCandidates pages reach the threshold) is rare: one instance (W =
  // 16 covers every n, pages >= n take no load and no key) instead of one per W keeps four
  // out-of-line copies out of the binary.
  bool done = true;
  if (n <= 64) {
    select_direct64(recs, tag, n, s);
  } else if (n <= kSelThreads) {
    done = select_threshold<1>(recs, tag, n, s);
  } else if (n <= 2 * kSelThreads) {
    done = select_threshold<2>(recs, tag, n, s);
  } else if (n <= 4 * kSelThreads) {
    done = select_threshold<4>(recs, tag, n, s);
  } else if (n <= 8 * kSelThreads) {
    done = select_threshold<8>(recs, tag, n, s);
  } else {
    done = select_threshold<16>(recs, tag, n, s);
  }
  if (!done)
    select_history<16>(recs, tag, n, s);
}

} // namespace mega_attention_b13_16::MEGA_ATTENTION_NS::topk
