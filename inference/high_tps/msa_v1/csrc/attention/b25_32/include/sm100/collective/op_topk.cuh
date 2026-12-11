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

namespace attention_b25_32::ATTENTION_NS::topk {

namespace rt = cutlass::m3_decode::collective::runtime_topk;

constexpr int kMaxCandidates = 512;  // threshold pass; more candidates take the bucket path
// The selection runs on kT threads: the 512 worker threads (one row), or one half of them (256 threads: an owner
// selects its two rows at once, warps 0..7 the primary row, warps 8..15 the overflow row). W = ceil(n / kT) <= 16
// scores per thread (with 576 threads per CTA a thread has 96 registers, and larger arrays spill to local memory, an
// L2 round trip with the shared-memory carve-out), so a half takes rows of at most 16 x 256 ranked pages. tid is the
// thread's index in its kT threads, bar the named barrier of those threads (6 = worker_sync for the 512).
constexpr int kSelThreads = kWorkerThreads;
constexpr int kSelWarps = kWorkerWarps;
constexpr int kHalfThreads = kWorkerThreads / 2;
constexpr int kHalfMaxRanked = 16 * kHalfThreads;  // 4096
template <int kT>
__device__ __forceinline__ void sel_sync(uint32_t bar) {
  asm volatile("bar.sync %0, %1;" ::"r"(bar), "n"(kT) : "memory");
}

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
template <int W, int kT>
__device__ __forceinline__ void load_scores(const uint8_t *recs, uint32_t tag, bool poll, int n, int tid,
                                            uint32_t (&o)[W]) {
  if (!poll && W % 8 == 0) {
    // Complete records (the caller's stage wait): the score words by L2 loads (ld.global.cg), eight per asm statement,
    // so all of the thread's loads are in flight before the first use (one load per statement was scheduled load, use,
    // load, use: about a round trip per record). Pages past n load the row's first record (a valid address), ignored.
#pragma unroll
    for (int i0 = 0; i0 < W; i0 += 8) {
      const uint8_t *a[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int page = tid + (i0 + j) * kT;
        a[j] = recs + size_t(page < n ? page : 0) * 8;
      }
      uint32_t v[8];
      asm volatile(
          "ld.global.cg.u32 %0, [%8];\n\t"
          "ld.global.cg.u32 %1, [%9];\n\t"
          "ld.global.cg.u32 %2, [%10];\n\t"
          "ld.global.cg.u32 %3, [%11];\n\t"
          "ld.global.cg.u32 %4, [%12];\n\t"
          "ld.global.cg.u32 %5, [%13];\n\t"
          "ld.global.cg.u32 %6, [%14];\n\t"
          "ld.global.cg.u32 %7, [%15];"
          : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7])
          : "l"(a[0]), "l"(a[1]), "l"(a[2]), "l"(a[3]), "l"(a[4]), "l"(a[5]), "l"(a[6]), "l"(a[7])
          : "memory");
#pragma unroll
      for (int j = 0; j < 8; ++j) o[i0 + j] = tid + (i0 + j) * kT < n ? v[j] : 0u;
    }
    return;
  }
  if (!poll && (W == 4 || W == 2)) {
    // (The same for the rows of 4 or 2 records per thread.)
    const uint8_t *a[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int page = tid + (j < W ? j : 0) * kT;
      a[j] = recs + size_t(page < n ? page : 0) * 8;
    }
    uint32_t v[4];
    if constexpr (W == 4)
      asm volatile(
          "ld.global.cg.u32 %0, [%4];\n\t"
          "ld.global.cg.u32 %1, [%5];\n\t"
          "ld.global.cg.u32 %2, [%6];\n\t"
          "ld.global.cg.u32 %3, [%7];"
          : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3])
          : "l"(a[0]), "l"(a[1]), "l"(a[2]), "l"(a[3])
          : "memory");
    else
      asm volatile(
          "ld.global.cg.u32 %0, [%2];\n\t"
          "ld.global.cg.u32 %1, [%3];"
          : "=r"(v[0]), "=r"(v[1])
          : "l"(a[0]), "l"(a[1])
          : "memory");
#pragma unroll
    for (int j = 0; j < W; ++j) o[j] = tid + j * kT < n ? v[j] : 0u;
    return;
  }
  if (!poll) {
    // (One record per thread.)
#pragma unroll
    for (int i = 0; i < W; ++i) {
      const int page = tid + i * kT;
      o[i] = page < n ? __ldcg(reinterpret_cast<const unsigned int *>(recs + size_t(page) * 8)) : 0u;
    }
    return;
  }
  // Pages >= n are not ranked (callers ignore their value): no load, so no thread polls a clamped copy.
  uint2 r[W];
#pragma unroll
  for (int i = 0; i < W; ++i) {
    const int page = tid + i * kT;
    r[i] = page < n ? ld_rec64(recs + size_t(page) * 8) : make_uint2(0u, tag);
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
      if (pending & (1u << i)) r[i] = ld_rec64(recs + size_t(tid + i * kT) * 8);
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
template <int W, int kT>
__device__ __forceinline__ void block_top16(uint32_t (&keys)[W], Scratch &s, int tid, uint32_t bar) {
  constexpr int kWarps = kT / 32;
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
  sel_sync<kT>(bar);
  if (warp == 0) {  // lane l: entries kE l .. kE l + kE - 1 (a descending run of one warp's list)
    constexpr int kE = kWarps * 16 / 32;  // 8 (512 threads) or 4 (256)
    static_assert(kE == 8 || kE == 4, "four or eight candidates per lane");
    uint32_t run[kE];
#pragma unroll
    for (int c = 0; c < kE / 4; ++c) {
      const uint4 w = reinterpret_cast<const uint4 *>(s.cand)[(kE / 4) * lane + c];
      run[4 * c] = w.x;
      run[4 * c + 1] = w.y;
      run[4 * c + 2] = w.z;
      run[4 * c + 3] = w.w;
    }
#pragma unroll
    for (int round = 0; round < 16; ++round) {
      const uint32_t winner = __reduce_max_sync(0xffffffffu, run[0]);
      if (lane == 0) s.slots[round] = winner;
      const bool won = run[0] == winner;
#pragma unroll
      for (int i = 0; i < kE - 1; ++i) run[i] = won ? run[i + 1] : run[i];
      run[kE - 1] = won ? 0u : run[kE - 1];
    }
  }
  sel_sync<kT>(bar);
}

__device__ __forceinline__ int key_page(uint32_t key) { return int(0xffffu - (key & 0xffffu)); }

// n = ranked history pages (16 <= n <= W * 512). Writes s.selected[0..14].
template <int W, int kT>
__device__ __noinline__ void select_history(const uint8_t *recs, uint32_t tag, int n, Scratch &s, int tid,
                                            uint32_t bar) {
  constexpr int kWarps = kT / 32;
  const int lane = tid & 31, warp = tid >> 5;
  uint32_t o[W];
  uint32_t lo = 0xffffffffu, hi = 0u;
  load_scores<W, kT>(recs, tag, false, n, tid, o);  // complete: select_threshold saw every tag
#pragma unroll
  for (int i = 0; i < W; ++i) {
    const int page = tid + i * kT;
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
  sel_sync<kT>(bar);
#pragma unroll
  for (int w = 0; w < kWarps; ++w) {
    lo = min(lo, s.lo[w]);
    hi = max(hi, s.hi[w]);
  }
  const uint32_t range = hi - lo;
  const int shift = max(0, 16 - __clz(range));  // bit length of the range minus 16
  uint32_t keys[W];
#pragma unroll
  for (int i = 0; i < W; ++i) {
    const int page = tid + i * kT;
    keys[i] = page < n ? (((o[i] - lo) >> shift) << 16) | (~uint32_t(page) & 0xffffu) : 0u;
  }
  block_top16<W, kT>(keys, s, tid, bar);
  const uint32_t boundary = s.slots[14] >> 16;
  if (shift == 0 || (s.slots[15] >> 16) != boundary) {
    // Level-1 buckets are exact, or the boundary bucket lies entirely inside the top 15.
    if (tid < 15) s.selected[tid] = key_page(s.slots[tid]);
    sel_sync<kT>(bar);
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
    const int page = tid + i * kT;
    const bool in = page < n && ((o[i] - lo) >> shift) == boundary;
    keys[i] = in ? (((o[i] - lo) & mask) << 16) | (~uint32_t(page) & 0xffffu) : 0u;
  }
  block_top16<W, kT>(keys, s, tid, bar);  // its first barrier orders every read of the level-1 slots
  if (tid >= strict && tid < 15) s.selected[tid] = key_page(s.slots[tid - strict]);
  sel_sync<kT>(bar);
}


// Threshold pass. T = the smallest second-largest lane maximum over the warps that hold pages in two or
// more lanes (at least eight of them): each such warp holds two values >= T, so at least 16 pages score
// >= T and the top 15 all do. The
// pages >= T are compacted (exact 64-bit keys) and each one is ranked by counting the keys above
// it. Returns false (nothing selected) when more than kMaxCandidates pages reach T.
template <int W, int kT>
__device__ __noinline__ bool select_threshold(const uint8_t *recs, uint32_t tag, bool poll, int n, Scratch &s,
                                              int tid, uint32_t bar) {
  constexpr int kWarps = kT / 32;
  static_assert(kWarps >= 8, "eight qualifying warps guarantee 16 pages at or above the threshold");
  const int lane = tid & 31, warp = tid >> 5;
  uint32_t o[W];
  uint32_t m = 0u;
  bool has = false;
  // Every record polled at once, from clamped (always valid) addresses.
  load_scores<W, kT>(recs, tag, poll, n, tid, o);
#pragma unroll
  for (int i = 0; i < W; ++i) {
    const int page = tid + i * kT;
    o[i] = page < n ? rt::ordered_score(__uint_as_float(o[i])) : 0u;
    if (page < n) {
      m = has ? max(m, o[i]) : o[i];
      has = true;
    }
  }
  // Each warp lists its four largest lane maxima (from distinct lanes; 0 for lanes without pages: no finite score
  // orders as 0), then every warp takes the 16th largest of the block's listed values T: 16 distinct lanes hold a page
  // scoring >= T, so at least 16 pages score >= T and the top 15 (score, then the lower page) all do. (T is about the
  // 16th largest lane maximum: few candidates, ranked by four lanes each, where the smallest of the warps' second-largest
  // lane maxima admitted hundreds at long rows, each ranked against all of them by one thread.)
  {
    uint32_t v = has ? m : 0u;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const uint32_t t = __reduce_max_sync(0xffffffffu, v);
      const uint32_t who = __ballot_sync(0xffffffffu, v == t);
      if (lane == 0) s.cand[warp][r] = t;
      if (lane == __ffs(who) - 1) v = 0u;  // one holder leaves the list: the next value is another lane's
    }
  }
  sel_sync<kT>(bar);
  uint32_t threshold = 0u;
  {
    constexpr int kListed = kWarps * 4;
    static_assert(kListed == 32 || kListed == 64, "one or two listed values per lane");
    uint32_t a = s.cand[lane >> 2][lane & 3], b = 0u;
    if constexpr (kListed == 64) b = s.cand[(lane + 32) >> 2][lane & 3];
#pragma unroll 1
    for (int r = 0; r < 16; ++r) {
      threshold = __reduce_max_sync(0xffffffffu, max(a, b));
      const uint32_t ha = __ballot_sync(0xffffffffu, a == threshold);
      const uint32_t hb = __ballot_sync(0xffffffffu, b == threshold);
      if (ha != 0u) {
        if (lane == __ffs(ha) - 1) a = 0u;
      } else if (lane == __ffs(hb) - 1) {
        b = 0u;
      }
    }
    // threshold: the 16th largest listed value (0 when fewer than 16 lanes hold pages: every page is a candidate).
  }
  int c = 0;
#pragma unroll
  for (int i = 0; i < W; ++i) c += (tid + i * kT < n && o[i] >= threshold) ? 1 : 0;
  int incl = c;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, incl, d);
    if (lane >= d) incl += v;
  }
  if (lane == 31) s.count[warp] = uint32_t(incl);
  sel_sync<kT>(bar);
  int offset = 0, total = 0;
#pragma unroll
  for (int w = 0; w < kWarps; ++w) {
    const int cw = int(s.count[w]);
    offset += w < warp ? cw : 0;
    total += cw;
  }
  if (total > kMaxCandidates) return false;  // uniform: every thread read the same counts
  int pos = offset + incl - c;
#pragma unroll
  for (int i = 0; i < W; ++i) {
    const int page = tid + i * kT;
    if (page < n && o[i] >= threshold) {
      s.exact[pos] = (uint64_t(o[i]) << 32) | uint64_t(~uint32_t(page));
      ++pos;
    }
  }
  sel_sync<kT>(bar);
  if (total <= kT / 4) {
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
    for (int t = tid; t < total; t += kT) {
      const uint64_t key = s.exact[t];
      int rank = 0;
#pragma unroll 4
      for (int j = 0; j < total; ++j) rank += s.exact[j] > key ? 1 : 0;
      if (rank < 15) s.selected[rank] = int(~uint32_t(key));
    }
  }
  sel_sync<kT>(bar);
  return true;
}

// n <= 64 ranked pages: warp 0 alone ranks the (at most) 64 exact keys against each other with
// shuffles; no block barrier. Writes s.selected[0..14].
// recs != nullptr: the scores are polled from tagged 8-byte records instead (no ScoreDone wait).
__device__ __noinline__ void select_warp64(const uint8_t *recs, uint32_t tag, bool poll, int n, Scratch &s) {
  const int lane = int(threadIdx.x) & 31, p0 = lane, p1 = lane + 32;
  const uint8_t *q0 = recs + size_t(p0 < n ? p0 : n - 1) * 8, *q1 = recs + size_t(p1 < n ? p1 : n - 1) * 8;
  uint2 a = ld_rec64(q0), b = ld_rec64(q1);
  while (poll && (a.y != tag || b.y != tag)) {
    if (a.y != tag) a = ld_rec64(q0);
    if (b.y != tag) b = ld_rec64(q1);
  }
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
// its exact key; four lanes rank each candidate over all n keys. The same keys, tie-break and
// selection as the threshold pass, without its threshold / count / compaction steps. Writes
// s.selected[0..14].
template <int kT>
__device__ __noinline__ void select_direct64(const uint8_t *recs, uint32_t tag, bool poll, int n, Scratch &s, int tid,
                                             uint32_t bar) {
  static_assert(kT >= 256, "four lanes per candidate cover 64 candidates");
  uint32_t o[1];
  load_scores<1, kT>(recs, tag, poll, n, tid, o);
  if (tid < n) s.exact[tid] = (uint64_t(rt::ordered_score(__uint_as_float(o[0]))) << 32) | uint64_t(~uint32_t(tid));
  sel_sync<kT>(bar);
  const int t = tid >> 2, q = tid & 3;
  const uint64_t key = t < n ? s.exact[t] : 0ull;
  int rank = 0;
#pragma unroll 4
  for (int j = q; j < n; j += 4) rank += s.exact[j] > key ? 1 : 0;
  rank += __shfl_xor_sync(0xffffffffu, rank, 1);
  rank += __shfl_xor_sync(0xffffffffu, rank, 2);
  if (t < n && q == 0 && rank < 15) s.selected[rank] = t;
  sel_sync<kT>(bar);
}

// kT threads call (thread tid of them, named barrier bar). output[0..15]: selected logical pages ascending (-1
// padded). The ranked pages n = visible_pages - 1 must not exceed 16 kT (every row on 512 threads; the caller checks
// the halves' rows against kHalfMaxRanked).
template <int kT>
__device__ __forceinline__ void select(const uint8_t *recs, uint32_t tag, bool poll, int visible_pages,
                                       Scratch &s, int *output, int tid, uint32_t bar) {
  if (visible_pages <= 16) {
    if (tid < 16) output[tid] = tid < visible_pages ? tid : -1;
    cp_async_wait_all();  // the caller's page-table copies (read after this barrier)
    sel_sync<kT>(bar);
    return;
  }
  const int n = visible_pages - 1;
  // Every row polls block-wide (one record per thread for n <= kT): a single polling warp behind
  // waiting warps was measured to stall for many microseconds.
  static_assert(16 * kSelThreads >= kMaxPages, "W <= 16 covers every row on the 512 threads");
  if (n <= 64) {
    select_direct64<kT>(recs, tag, poll, n, s, tid, bar);
  } else if (n <= kT) {
    if (!select_threshold<1, kT>(recs, tag, poll, n, s, tid, bar)) select_history<1, kT>(recs, tag, n, s, tid, bar);
  } else if (n <= 2 * kT) {
    if (!select_threshold<2, kT>(recs, tag, poll, n, s, tid, bar)) select_history<2, kT>(recs, tag, n, s, tid, bar);
  } else if (n <= 4 * kT) {
    if (!select_threshold<4, kT>(recs, tag, poll, n, s, tid, bar)) select_history<4, kT>(recs, tag, n, s, tid, bar);
  } else if (n <= 8 * kT) {
    if (!select_threshold<8, kT>(recs, tag, poll, n, s, tid, bar)) select_history<8, kT>(recs, tag, n, s, tid, bar);
  } else if (kT >= kSelThreads || n <= 16 * kT) {
    if (!select_threshold<16, kT>(recs, tag, poll, n, s, tid, bar)) select_history<16, kT>(recs, tag, n, s, tid, bar);
  } else if constexpr (kT < kSelThreads) {
    // A half of the workers (256 threads) and a row of more than 4096 ranked pages: 32 scores per thread.
    if (!select_threshold<32, kT>(recs, tag, poll, n, s, tid, bar)) select_history<32, kT>(recs, tag, n, s, tid, bar);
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
  cp_async_wait_all();  // the caller's page-table copies (read after this barrier)
  sel_sync<kT>(bar);
}

}  // namespace attention_b25_32::ATTENTION_NS::topk
