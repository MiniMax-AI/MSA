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

#include "../common/cp4.cuh"
#include "../common/sync.cuh"
#include "../common/tc_mma.cuh"
#include "common/kernel/include/sm100_m3_decode_topk_runtime.hpp" // ordered_score

namespace mega_attention_b9_12::MEGA_ATTENTION_NS::topk {

namespace rt = cutlass::m3_decode::collective::runtime_topk;

constexpr int kMaxCandidates = 512; // threshold pass; more candidates take the bucket path
// The selection runs on the 512 worker threads (W = ceil(n / 512) <= 16 scores per thread: with 576
// threads per CTA a thread has at most 112 registers, and larger arrays spill to local memory, an
// L2 round trip with the shared-memory carve-out).
constexpr int kSelThreads = kWorkerThreads;
constexpr int kSelWarps = kWorkerWarps;

struct alignas(16) Scratch {
  uint64_t exact[kMaxCandidates]; // threshold pass: exact keys (ordered score << 32 | ~page)
  uint32_t cand[kSelWarps][16];   // per-warp top-16 keys, descending
  uint32_t slots[16];             // block top-16 keys, descending
  uint32_t lo[kSelWarps];
  uint32_t hi[kSelWarps];
  uint32_t count[kSelWarps];
  int selected[16];
};
// The selection of a CP4 row (select_ll, select_ll_keys; config.cuh): the exact keys of the
// selected pages by rank beside the selection (a pair row's halves exchange them).
struct ScratchKeys : Scratch {
  uint64_t selkey[16];
};

// Ordered scores of pages tid + i * 512 (i < W, clamped to n - 1) from the tagged 8-byte score
// records; with poll, every load is re-issued until its record carries `tag` (all W loads stay in
// flight at once). select() dispatches W scores per thread only for n > (W / 2) kSelThreads (W >=
// 2): every thread's first W / 2 pages are ranked, only the later ones need the bound check.
template <int W> __device__ __forceinline__ constexpr int always_ranked() {
  return W >= 2 ? W / 2 : 0;
}
template <int W>
__device__ __forceinline__ void load_scores(const uint8_t *recs, uint32_t tag, bool poll, int n,
                                            int tid, uint32_t (&o)[W]) {
  // Pages >= n are not ranked (callers ignore their value): no load, so no thread polls a clamped
  // copy.
  uint2 r[W];
#pragma unroll
  for (int i = 0; i < W; ++i) {
    const int page = tid + i * kSelThreads;
    r[i] = i < always_ranked<W>() || page < n ? ld_rec64(recs + size_t(page) * 8)
                                              : make_uint2(0u, tag);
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
  worker_sync();
}

// Threshold pass. T = the smallest second-largest lane maximum over the warps that hold pages in
// two or more lanes (at least eight of them): each such warp holds two values >= T, so at least 16
// pages score
// >= T and the top 15 all do. The
// pages >= T are compacted (exact 64-bit keys) and each one is ranked by counting the keys above
// it. Returns false (nothing selected) when more than kMaxCandidates pages reach T.
template <int W>
__device__ __noinline__ bool select_threshold(const uint8_t *recs, uint32_t tag, bool poll, int n,
                                              Scratch &s) {
  const int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  uint32_t o[W];
  uint32_t m = 0u;
  // Every record polled at once, from clamped (always valid) addresses.
  load_scores<W>(recs, tag, poll, n, tid, o);
  // Unranked records as 0 (no ordered score is below it: the maximum over all W is the maximum over
  // the ranked ones). A thread holds pages when any record is ranked: always for W >= 2 (its first
  // W / 2 are), else page tid < n.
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
  const uint32_t second =
      __popc(tied) >= 2 ? first : __reduce_max_sync(0xffffffffu, (has && m != first) ? m : 0u);
  if (lane == 0)
    s.lo[warp] = __popc(holders) >= 2 ? second : 0u;
  if (lane == 0)
    s.hi[warp] = __popc(holders) >= 2 ? 1u : 0u;
  if (tid == 0)
    s.count[0] = 0u; // the candidates' slot counter (shared atomic, after the barrier)
  // The first kSelThreads / 4 key slots zeroed (the candidates' keys are stored after the barrier):
  // the ranking of at most kSelThreads / 4 candidates reads whole chunks of 32 keys, the slots past
  // the candidates as 0 (never above a key).
  if (tid < kSelThreads / 4)
    s.exact[tid] = 0ull;
  worker_sync();
  // Every warp with two page-holding lanes holds two values >= its second-largest lane maximum: the
  // eighth largest such maximum T over the qualified warps has eight warps at or above it, so at
  // least 16 pages score >= T and the top 15 all do (warps without pages do not count). Every warp
  // ranks the 16 warp values itself (lane w < 16 holds warp w's, 0 when not qualified; ties by warp
  // index: a strict order) and takes rank 7's: no extra barrier.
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
  if (qualified < 8)
    threshold = 0u; // fewer than 16 guaranteed values: every page is a candidate
  // The thread's candidates as a mask (bit i: record i is ranked and reaches the threshold),
  // evaluated once.
  uint32_t cand = 0u;
#pragma unroll
  for (int i = 0; i < W; ++i)
    cand |=
        ((i < always_ranked<W>() || tid + i * kSelThreads < n) && o[i] >= threshold) ? 1u << i : 0u;
  // Each thread reserves its candidates' slots with one shared atomic (their order in s.exact is
  // irrelevant: a candidate's rank counts the strictly greater keys), and the keys are stored at
  // once; the barrier then publishes the keys and the total (no block-wide prefix sum). Threads
  // without a candidate (most of them) skip both.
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
  if (total > kMaxCandidates)
    return false; // uniform: every thread read the same total
  if (total <= kSelThreads / 4) {
    // Four consecutive lanes rank one candidate, each over a quarter of the keys.
    const int t = tid >> 2, q = tid & 3;
    const uint64_t key = t < total ? s.exact[t] : 0ull;
    int rank = 0;
    // (chunks of 32 keys, 8 loads per lane in flight at once; the zeroed slots past `total` never
    // count)
#pragma unroll 1
    for (int j0 = 0; j0 < total; j0 += 32) {
#pragma unroll
      for (int i = 0; i < 8; ++i)
        rank += s.exact[j0 + q + 4 * i] > key ? 1 : 0;
    }
    rank += __shfl_xor_sync(0xffffffffu, rank, 1);
    rank += __shfl_xor_sync(0xffffffffu, rank, 2);
    if (t < total && q == 0 && rank < 15)
      s.selected[rank] = int(~uint32_t(key));
  } else {
    for (int t = tid; t < total; t += kSelThreads) {
      const uint64_t key = s.exact[t];
      int rank = 0;
#pragma unroll 4
      for (int j = 0; j < total; ++j)
        rank += s.exact[j] > key ? 1 : 0;
      if (rank < 15)
        s.selected[rank] = int(~uint32_t(key));
    }
  }
  worker_sync();
  return true;
}

// 16 <= n <= 64 ranked pages: every page is a candidate. Thread p < n polls page p's record and
// stores its exact key; four lanes rank each candidate over all n keys. The same keys, tie-break
// and selection as the threshold pass, without its threshold / count / compaction steps. Writes
// s.selected[0..14].
__device__ __noinline__ void select_direct64(const uint8_t *recs, uint32_t tag, bool poll, int n,
                                             Scratch &s) {
  const int tid = int(threadIdx.x);
  uint32_t o[1];
  load_scores<1>(recs, tag, poll, n, tid, o);
  // Keys 0 .. 63, the absent pages' as 0 (valid keys are never 0, so a zero key never ranks above
  // one): the ranking below reads a fixed 16 keys per lane, every load in flight at once (no
  // loop-carried trip count).
  if (tid < 64)
    s.exact[tid] = tid < n ? (uint64_t(rt::ordered_score(__uint_as_float(o[0]))) << 32) |
                                 uint64_t(~uint32_t(tid))
                           : 0ull;
  worker_sync();
  const int t = tid >> 2, q = tid & 3;
  const uint64_t key = t < n ? s.exact[t] : 0ull;
  int rank = 0;
#pragma unroll
  for (int i = 0; i < 16; ++i)
    rank += s.exact[q + 4 * i] > key ? 1 : 0;
  rank += __shfl_xor_sync(0xffffffffu, rank, 1);
  rank += __shfl_xor_sync(0xffffffffu, rank, 2);
  if (t < n && q == 0 && rank < 15)
    s.selected[rank] = t;
  worker_sync();
}

// All 512 worker threads call. output[0..15]: selected logical pages ascending (-1 padded), written
// by warp 0 and visible to warp 0 when this returns (the other warps return without waiting for it:
// their next barrier orders it).
__device__ __forceinline__ void select(const uint8_t *recs, uint32_t tag, bool poll,
                                       int visible_pages, Scratch &s, int *output) {
  const int tid = int(threadIdx.x);
  if (visible_pages <= 16) {
    if (tid < 16)
      output[tid] = tid < visible_pages ? tid : -1;
    if (tid < 32)
      __syncwarp();
    return;
  }
  const int n = visible_pages - 1;
  // Every row polls block-wide (one record per thread for n <= 512): no single warp polls the whole
  // row's records while the others wait.
  static_assert(16 * kSelThreads >= kMaxPages, "W <= 16 covers every row");
  if (n <= 64) {
    select_direct64(recs, tag, poll, n, s);
  } else if (n <= kSelThreads) {
    if (!select_threshold<1>(recs, tag, poll, n, s))
      select_history<1>(recs, tag, n, s);
  } else if (n <= 2 * kSelThreads) {
    if (!select_threshold<2>(recs, tag, poll, n, s))
      select_history<2>(recs, tag, n, s);
  } else if (n <= 4 * kSelThreads) {
    if (!select_threshold<4>(recs, tag, poll, n, s))
      select_history<4>(recs, tag, n, s);
  } else if (n <= 8 * kSelThreads) {
    if (!select_threshold<8>(recs, tag, poll, n, s))
      select_history<8>(recs, tag, n, s);
  } else {
    if (!select_threshold<16>(recs, tag, poll, n, s))
      select_history<16>(recs, tag, n, s);
  }
  // (every selection ends with a worker barrier after its s.selected stores)
  // Warp 0: the 15 selected history pages (distinct) in ascending order, each at the count of the
  // selected pages below it (independent shuffles, no sorting network), then the local page n
  // (above every history page) last.
  if (tid < 32) {
    const int page = tid < 15 ? s.selected[tid] : INT_MAX;
    int pos = 0;
#pragma unroll
    for (int k = 0; k < 15; ++k)
      pos += __shfl_sync(0xffffffffu, page, k) < page ? 1 : 0;
    if (tid < 15)
      output[pos] = page;
    if (tid == 15)
      output[15] = n;
    __syncwarp();
  }
}

// ---- CP4 rows (see config.cuh, CP4): the same selections over the forwarded LL score records ----
// Ordered scores of pages tid + i * 512 (i < W) from the LL records at recs + 16 page (score of the
// row = payload word `half`); with poll, every record is re-read until it carries `epoch`. Loads in
// batches of 8 (a 16-byte record per load), each batch's loads in flight at once.
template <int W, bool kDiag>
__device__ __forceinline__ void load_scores_ll(const uint8_t *recs, uint64_t epoch, int half,
                                               bool poll, int n, int tid, uint32_t (&o)[W],
                                               uint64_t dl_end) {
  constexpr int kB =
      W < 8 ? W
            : 8; // loads in flight per batch (a record = the row's word + the epoch: 3 registers)
  uint32_t pending = 0u;
#pragma unroll
  for (int i0 = 0; i0 < W; i0 += kB) {
    uint64_t ep[kB];
#pragma unroll
    for (int k = 0; k < kB; ++k) {
      const int i = i0 + k, page = tid + i * kSelThreads;
      if (i < always_ranked<W>() || page < n) {
        cp4::ld_ll_half(recs + size_t(page) * cp4::kScPageStride, half, o[i], ep[k]);
      } else {
        o[i] = 0u;
        ep[k] = epoch;
      }
    }
#pragma unroll
    for (int k = 0; k < kB; ++k)
      if (poll && ep[k] != epoch)
        pending |= 1u << (i0 + k);
  }
  while (pending) {
    // Backed off while many records are missing (the peers' SCORE stragglers still forward their
    // pages; the polls share L2 with their KI streams and the records' NVLink writes: longer while
    // most are missing); every pending record of a batch re-read at once. (A sleep of t lasts up to
    // about 2 t: the last records' detection waits up to one back-off.) (a thread's W records are
    // pages tid + 512 i: all from rank tid % 4, whose SCORE CTAs forward them in a burst; a short
    // back-off only while most of them are missing, so the burst's last record is seen one poll
    // after it lands)
    if (W >= 4 && __popc(pending) > W / 2)
      __nanosleep(64);
    // (each batch's loads predicated on the round's snapshot of the pending set, not on the
    // previous batch's checks: no batch's loads wait for another batch's round trip)
    const uint32_t pend = pending;
#pragma unroll
    for (int i0 = 0; i0 < W; i0 += kB) {
      if (((pend >> i0) & ((1u << kB) - 1u)) == 0u)
        continue;
      uint32_t w[kB];
      uint64_t ep[kB];
#pragma unroll
      for (int k = 0; k < kB; ++k) {
        ep[k] = 0ull;
        if (pend & (1u << (i0 + k)))
          cp4::ld_ll_half(recs + size_t(tid + (i0 + k) * kSelThreads) * cp4::kScPageStride, half,
                          w[k], ep[k]);
      }
#pragma unroll
      for (int k = 0; k < kB; ++k) {
        if ((pend & (1u << (i0 + k))) && ep[k] == epoch) {
          o[i0 + k] = w[k];
          pending &= ~(1u << (i0 + k));
        }
      }
    }
    if constexpr (kDiag) { // (the wait deadline of the diagnostic instance)
      if (dl_end != 0ull && globaltimer() > dl_end) {
        printf("mega attention wait timeout: cta %d thread %d site 0x662 (CP4 score records) epoch "
               "%llu pending %u\n",
               int(blockIdx.x), tid, (unsigned long long)epoch, pending);
        asm volatile("trap;");
      }
    }
  }
}

// n = ranked history pages (16 <= n <= W * 512). Writes s.selected[0..14].
template <int W>
__device__ __noinline__ void select_history_ll(const uint8_t *recs, uint64_t epoch, int half, int n,
                                               Scratch &s, int page0 = 0) {
  constexpr bool kDiag = false; // (no poll: every record was seen by select_threshold_ll)
  const int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  uint32_t o[W];
  uint32_t lo = 0xffffffffu, hi = 0u;
  load_scores_ll<W, kDiag>(recs, epoch, half, false, n, tid, o,
                           0ull); // complete: select_threshold_ll saw every epoch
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
      s.selected[tid] = page0 + key_page(s.slots[tid]);
    worker_sync();
    return;
  }
  // The boundary bucket is shared by the 15th and the 16th candidate: rank its pages by the
  // exact low bits. Every page of a higher bucket is selected.
  int strict = 0;
  while (strict < 15 && (s.slots[strict] >> 16) > boundary)
    ++strict;
  if (tid < strict)
    s.selected[tid] = page0 + key_page(s.slots[tid]);
  const uint32_t mask = (1u << shift) - 1u; // shift in [1, 16]
#pragma unroll
  for (int i = 0; i < W; ++i) {
    const int page = tid + i * kSelThreads;
    const bool in = page < n && ((o[i] - lo) >> shift) == boundary;
    keys[i] = in ? (((o[i] - lo) & mask) << 16) | (~uint32_t(page) & 0xffffu) : 0u;
  }
  block_top16(keys, s, tid); // its first barrier orders every read of the level-1 slots
  if (tid >= strict && tid < 15)
    s.selected[tid] = page0 + key_page(s.slots[tid - strict]);
  worker_sync();
}

// Threshold pass. T = the smallest second-largest lane maximum over the warps that hold pages in
// two or more lanes (at least eight of them): each such warp holds two values >= T, so at least 16
// pages score
// >= T and the top 15 all do. The
// pages >= T are compacted (exact 64-bit keys) and each one is ranked by counting the keys above
// it. Returns false (nothing selected) when more than kMaxCandidates pages reach T.
template <int W, bool kDiag>
__device__ __forceinline__ bool select_threshold_ll_body(const uint8_t *recs, uint64_t epoch,
                                                         int half, bool poll, int n, ScratchKeys &s,
                                                         uint64_t dl_end, int page0 = 0) {
  const int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  uint32_t o[W];
  uint32_t m = 0u;
  // Every record polled at once, from clamped (always valid) addresses.
  load_scores_ll<W, kDiag>(recs, epoch, half, poll, n, tid, o, dl_end);
  // Unranked records as 0 (no ordered score is below it: the maximum over all W is the maximum over
  // the ranked ones). A thread holds pages when any record is ranked: always for W >= 2 (its first
  // W / 2 are), else page tid < n.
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
  const uint32_t second =
      __popc(tied) >= 2 ? first : __reduce_max_sync(0xffffffffu, (has && m != first) ? m : 0u);
  if (lane == 0)
    s.lo[warp] = __popc(holders) >= 2 ? second : 0u;
  if (lane == 0)
    s.hi[warp] = __popc(holders) >= 2 ? 1u : 0u;
  if (tid == 0)
    s.count[0] = 0u; // the candidates' slot counter (shared atomic, after the barrier)
  // The first kSelThreads / 4 key slots zeroed (the candidates' keys are stored after the barrier):
  // the ranking of at most kSelThreads / 4 candidates reads whole chunks of 32 keys, the slots past
  // the candidates as 0 (never above a key).
  if (tid < kSelThreads / 4)
    s.exact[tid] = 0ull;
  worker_sync();
  // Every warp with two page-holding lanes holds two values >= its second-largest lane maximum: the
  // eighth largest such maximum T over the qualified warps has eight warps at or above it, so at
  // least 16 pages score >= T and the top 15 all do (warps without pages do not count). Every warp
  // ranks the 16 warp values itself (lane w < 16 holds warp w's, 0 when not qualified; ties by warp
  // index: a strict order) and takes rank 7's: no extra barrier.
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
  if (qualified < 8)
    threshold = 0u; // fewer than 16 guaranteed values: every page is a candidate
  // The thread's candidates as a mask (bit i: record i is ranked and reaches the threshold),
  // evaluated once.
  uint32_t cand = 0u;
#pragma unroll
  for (int i = 0; i < W; ++i)
    cand |=
        ((i < always_ranked<W>() || tid + i * kSelThreads < n) && o[i] >= threshold) ? 1u << i : 0u;
  // Each thread reserves its candidates' slots with one shared atomic (their order in s.exact is
  // irrelevant: a candidate's rank counts the strictly greater keys), and the keys are stored at
  // once; the barrier then publishes the keys and the total (no block-wide prefix sum). Threads
  // without a candidate (most of them) skip both.
  if (cand != 0u) {
    const uint32_t base = atomicAdd(&s.count[0], uint32_t(__popc(cand)));
#pragma unroll
    for (int i = 0; i < W; ++i) {
      // (record i's slot: base + the thread's candidates below it, the slots ++pos gave; predicated
      // stores, no branch per record)
      const uint32_t pos = base + uint32_t(__popc(cand & ((1u << i) - 1u)));
      if (((cand >> i) & 1u) != 0u && pos < uint32_t(kMaxCandidates))
        s.exact[pos] = (uint64_t(o[i]) << 32) | uint64_t(~uint32_t(page0 + tid + i * kSelThreads));
    }
  }
  worker_sync();
  const int total = int(s.count[0]);
  if (total > kMaxCandidates)
    return false; // uniform: every thread read the same total
  if (total <= kSelThreads / 4) {
    // Four consecutive lanes rank one candidate, each over a quarter of the keys; the warps past
    // the candidates (warp w holds candidates 8 w .. 8 w + 7) skip it (warp-uniform: their issue
    // slots go to the ranking warps).
    const int t = tid >> 2, q = tid & 3;
    if (8 * warp < total) {
      const uint64_t key = t < total ? s.exact[t] : 0ull;
      int rank = 0;
      // (chunks of 32 keys, 8 loads per lane in flight at once; the zeroed slots past `total` never
      // count)
#pragma unroll 1
      for (int j0 = 0; j0 < total; j0 += 32) {
#pragma unroll
        for (int i = 0; i < 8; ++i)
          rank += s.exact[j0 + q + 4 * i] > key ? 1 : 0;
      }
      rank += __shfl_xor_sync(0xffffffffu, rank, 1);
      rank += __shfl_xor_sync(0xffffffffu, rank, 2);
      if (t < total && q == 0 && rank < 15) {
        s.selected[rank] = int(~uint32_t(key));
        s.selkey[rank] = key;
      }
    }
  } else {
    for (int t = tid; t < total; t += kSelThreads) {
      const uint64_t key = s.exact[t];
      int rank = 0;
#pragma unroll 4
      for (int j = 0; j < total; ++j)
        rank += s.exact[j] > key ? 1 : 0;
      if (rank < 15) {
        s.selected[rank] = int(~uint32_t(key));
        s.selkey[rank] = key;
      }
    }
  }
  worker_sync();
  return true;
}
// (out of line for W = 4; the 1M / 512K-class rows (W = 16, 8) run the body inline, see select_ll)
template <int W, bool kDiag>
__device__ __noinline__ bool select_threshold_ll(const uint8_t *recs, uint64_t epoch, int half,
                                                 bool poll, int n, ScratchKeys &s, uint64_t dl_end,
                                                 int page0) {
  return select_threshold_ll_body<W, kDiag>(recs, epoch, half, poll, n, s, dl_end, page0);
}

// A CP4 row (n = visible_pages - 1 > 512 ranked pages: see kCp4MinPages): select() over its
// forwarded LL records.
template <bool kDiag>
__device__ __forceinline__ void select_ll(const uint8_t *recs, uint64_t epoch, int half,
                                          int visible_pages, ScratchKeys &s, int *output,
                                          uint64_t dl_end) {
  const int tid = int(threadIdx.x);
  const int n = visible_pages - 1;
  if (n <= 4 * kSelThreads) {
    if (!select_threshold_ll<4, kDiag>(recs, epoch, half, true, n, s, dl_end, 0))
      select_history_ll<4>(recs, epoch, half, n, s);
  } else if (n <= 8 * kSelThreads) {
    if (!select_threshold_ll_body<8, kDiag>(recs, epoch, half, true, n, s, dl_end))
      select_history_ll<8>(recs, epoch, half, n, s);
  } else {
    if (!select_threshold_ll_body<16, kDiag>(recs, epoch, half, true, n, s, dl_end))
      select_history_ll<16>(recs, epoch, half, n, s);
  }
  // (as select: the 15 history pages ascending, then the local page n)
  if (tid < 32) {
    const int page = tid < 15 ? s.selected[tid] : INT_MAX;
    int pos = 0;
#pragma unroll
    for (int k = 0; k < 15; ++k)
      pos += __shfl_sync(0xffffffffu, page, k) < page ? 1 : 0;
    if (tid < 15)
      output[pos] = page;
    if (tid == 15)
      output[15] = n;
    __syncwarp();
  }
}

// A CP4 pair row's half (see score::topk_row): the exact top 15 of pages page0 .. page0 + n - 1 of
// the row's forwarded LL records (recs = the record of page page0; 1023 <= n <= 4096), as exact
// keys (ordered score << 32 | ~page) by rank in s.selkey[0..14] and as pages in s.selected[0..14]
// (every worker thread calls; a worker barrier ends it). The bucket fallback ranks by bucket keys:
// its pages' exact keys are re-read from their (present) records.
template <bool kDiag>
__device__ __noinline__ void select_ll_keys(const uint8_t *recs, uint64_t epoch, int half, int n,
                                            int page0, ScratchKeys &s, uint64_t dl_end) {
  const int tid = int(threadIdx.x);
  bool done;
  // (a pair half ranks n >= 2048 pages: its row has more than 8 kSelThreads, see score::topk_row's
  // cp4_split; the widths below W = 4 are never taken)
  if (n <= 4 * kSelThreads) {
    done = select_threshold_ll_body<4, kDiag>(recs, epoch, half, true, n, s, dl_end, page0);
    if (!done)
      select_history_ll<4>(recs, epoch, half, n, s, page0);
  } else {
    done = select_threshold_ll_body<8, kDiag>(recs, epoch, half, true, n, s, dl_end, page0);
    if (!done)
      select_history_ll<8>(recs, epoch, half, n, s, page0);
  }
  if (!done) { // (uniform)
    if (tid < 15) {
      const int page = s.selected[tid];
      uint32_t word;
      uint64_t ep;
      cp4::ld_ll_half(recs + size_t(page - page0) * cp4::kScPageStride, half, word, ep);
      s.selkey[tid] = rt::exact_key(__uint_as_float(word), page);
    }
    worker_sync();
  }
}

} // namespace mega_attention_b9_12::MEGA_ATTENTION_NS::topk
