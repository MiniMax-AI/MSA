/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// Exact TopK of one row: the 15 largest history-page scores (lower page wins ties) plus the
// local page, ascending. The order is the one of runtime_topk (ordered FP32 score, then lower
// page); only the search differs: a threshold pass keeps the pages at or above a threshold that at
// least 16 pages reach and ranks their exact keys; when more than kMaxCandidates pages reach it
// (heavily tied scores) the 15 largest exact keys are taken as 15 block-wide maxima
// (select_rounds). Both are exact for every score distribution.
#pragma once

#include <climits>

#include "../common/cp4.cuh"
#include "../common/sync.cuh"
#include "../common/tc_mma.cuh"                                   // worker_sync
#include "common/kernel/include/sm100_m3_decode_topk_runtime.hpp" // ordered_score

namespace mega_attention_b17_32_long::MEGA_ATTENTION_NS::topk {

namespace rt = cutlass::m3_decode::collective::runtime_topk;

constexpr int kMaxCandidates = 512; // threshold pass; more candidates take select_rounds
// The selection runs on the kSelThreads = 512 worker threads (tid: the worker thread; barrier:
// worker_sync). W = ceil(n / kSelThreads) <= 16 scores per thread (with 576 threads per CTA a
// thread has 96 registers, and larger arrays spill to local memory, an L2 round trip with the
// shared-memory carve-out).
constexpr int kSelThreads = kWorkerThreads;
constexpr int kSelWarps = kWorkerWarps;

struct alignas(16) Scratch {
  uint64_t exact[kMaxCandidates]; // threshold pass: exact keys (ordered score << 32 | ~page)
  uint32_t lo[kSelWarps];
  uint32_t hi[kSelWarps];
  uint32_t count[kSelWarps];
  int selected[16];
};

// Raw FP32 score bits of pages tid + i kSelThreads (i < W; pages >= n are not loaded) from the
// tagged 8-byte score records; with poll, every load is re-issued until its record carries `tag`
// (all W loads stay in flight at once).
template <int W>
__device__ __forceinline__ void load_scores(const uint8_t *recs, uint32_t tag, bool poll, int n,
                                            int tid, uint32_t (&o)[W]) {
  // Pages >= n are not ranked (callers ignore their value): no load, so no thread polls a clamped
  // copy.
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

// The score source of a row: the head-sharded 8-byte records {fp32, tag} (page p at recs + 8 p), or
// a CP4 row's 16-byte LL records {fp32 of rows 2 q, 2 q + 1, PX epoch} gathered from the four ranks
// (score::cp4_score_src: with 512 threads a thread's pages tid + 512 i share one source rank, page
// tid + 512 i at base + 2048 i).
struct RecSrc {
  const uint8_t *recs;
  uint32_t tag;
};
template <bool kDiag> struct LlSrc {
  const uint8_t *base;
  uint64_t epoch;
  bool hi; // the row's score is the record's upper word (odd row)
  const Params *p;
  Deadline<kDiag> dl;
};
template <int W>
__device__ __forceinline__ void load_scores(const RecSrc &src, bool poll, int n, int tid,
                                            uint32_t (&o)[W]) {
  load_scores<W>(src.recs, src.tag, poll, n, tid, o);
}
// The LL records of the thread's pages, every load in flight at once; with poll, re-issued until
// each carries the call's PX epoch (a cross-rank wait: covered by the deadline instance).
template <int W, bool kDiag>
__device__ __forceinline__ void load_scores(const LlSrc<kDiag> &src, bool poll, int n, int tid,
                                            uint32_t (&o)[W]) {
  uint64_t d[W], e[W];
#pragma unroll
  for (int i = 0; i < W; ++i) {
    d[i] = 0ull;
    e[i] = src.epoch;
    if (tid + i * kSelThreads < n)
      cp4::ld_ll(src.base + size_t(i) * (4 * kSelThreads), d[i], e[i]);
  }
  uint32_t pending = 0u;
#pragma unroll
  for (int i = 0; i < W; ++i)
    if (poll && e[i] != src.epoch)
      pending |= 1u << i;
  while (pending) {
    if (W >= 4 && __popc(pending) > W / 4)
      __nanosleep(256);
#pragma unroll
    for (int i = 0; i < W; ++i)
      if (pending & (1u << i))
        cp4::ld_ll(src.base + size_t(i) * (4 * kSelThreads), d[i], e[i]);
#pragma unroll
    for (int i = 0; i < W; ++i)
      if ((pending & (1u << i)) && e[i] == src.epoch)
        pending &= ~(1u << i);
    src.dl.check(*src.p, 0x7c0u, uint64_t(__popc(pending)), src.epoch);
  }
#pragma unroll
  for (int i = 0; i < W; ++i)
    o[i] = src.hi ? uint32_t(d[i] >> 32) : uint32_t(d[i]);
}

// Threshold pass. T = the smallest second-largest lane maximum over the warps that hold pages in
// two or more lanes (at least eight of them): each such warp holds two values >= T, so at least 16
// pages score >= T and the top 15 all do. The pages >= T are compacted (exact 64-bit keys) and each
// one is ranked by counting the keys above it. Returns false (nothing selected) when more than
// kMaxCandidates pages reach T.
template <int W, class Src>
__device__ __forceinline__ bool threshold_pass(const Src &src, int n, Scratch &s, int tid) {
  static_assert(kSelWarps >= 8,
                "eight qualifying warps guarantee 16 pages at or above the threshold");
  const int lane = tid & 31, warp = tid >> 5;
  uint32_t o[W];
  uint32_t m = 0u;
  bool has = false;
  // Every record polled at once (pages >= n are not loaded).
  load_scores<W>(src, true, n, tid, o);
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
  if (lane == 0)
    s.lo[warp] = __popc(holders) >= 2 ? second : 0u;
  if (lane == 0)
    s.hi[warp] = __popc(holders) >= 2 ? 1u : 0u;
  worker_sync();
  // Every warp with two page-holding lanes holds two values >= its second-largest lane maximum:
  // over eight such warps, at least 16 pages score >= their minimum T (warps without pages do not
  // count).
  uint32_t threshold = 0xffffffffu;
  int qualified = 0;
#pragma unroll
  for (int w = 0; w < kSelWarps; ++w)
    if (s.hi[w] != 0u) {
      threshold = min(threshold, s.lo[w]);
      ++qualified;
    }
  if (qualified < 8)
    threshold = 0u; // fewer than 16 guaranteed values: every page is a candidate
  int c = 0;
#pragma unroll
  for (int i = 0; i < W; ++i)
    c += (tid + i * kSelThreads < n && o[i] >= threshold) ? 1 : 0;
  int incl = c;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, incl, d);
    if (lane >= d)
      incl += v;
  }
  if (lane == 31)
    s.count[warp] = uint32_t(incl);
  worker_sync();
  int offset = 0, total = 0;
#pragma unroll
  for (int w = 0; w < kSelWarps; ++w) {
    const int cw = int(s.count[w]);
    offset += w < warp ? cw : 0;
    total += cw;
  }
  if (total > kMaxCandidates)
    return false; // uniform: every thread read the same counts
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
    for (int j = q; j < total; j += 4)
      rank += s.exact[j] > key ? 1 : 0;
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
template <int W>
__device__ __noinline__ bool select_threshold(const uint8_t *recs, uint32_t tag, int n, Scratch &s,
                                              int tid) {
  return threshold_pass<W>(RecSrc{recs, tag}, n, s, tid);
}

// 16 <= n <= 64 ranked pages: every page is a candidate. Thread p < n polls page p's record and
// stores its exact key; four lanes rank each candidate over all n keys. The same keys, tie-break
// and selection as the threshold pass, without its threshold / count / compaction steps. Writes
// s.selected[0..14].
__device__ __noinline__ void select_direct64(const uint8_t *recs, uint32_t tag, int n, Scratch &s,
                                             int tid) {
  static_assert(kSelThreads >= 256, "four lanes per candidate cover 64 candidates");
  uint32_t o[1];
  load_scores<1>(recs, tag, true, n, tid, o);
  if (tid < n)
    s.exact[tid] =
        (uint64_t(rt::ordered_score(__uint_as_float(o[0]))) << 32) | uint64_t(~uint32_t(tid));
  worker_sync();
  const int t = tid >> 2, q = tid & 3;
  const uint64_t key = t < n ? s.exact[t] : 0ull;
  int rank = 0;
#pragma unroll 4
  for (int j = q; j < n; j += 4)
    rank += s.exact[j] > key ? 1 : 0;
  rank += __shfl_xor_sync(0xffffffffu, rank, 1);
  rank += __shfl_xor_sync(0xffffffffu, rank, 2);
  if (t < n && q == 0 && rank < 15)
    s.selected[rank] = t;
  worker_sync();
}

// The fallback of every row, head-sharded or CP4 (more than kMaxCandidates pages reached the
// threshold: heavily tied scores, e.g. aliased page tables): the 15 largest exact keys (ordered
// FP32 score << 32 | ~page, unique) as 15 block-wide maxima, each strictly below the previous one,
// so the same pages in the same order as the threshold pass. The round's warp maxima alternate
// between two halves of s.exact (round r + 2 rewrites a half only after round r + 1's barrier,
// which follows every thread's reads of round r).
template <int W, class Src>
__device__ __forceinline__ void select_rounds(const Src &src, int n, Scratch &s, int tid) {
  const int lane = tid & 31, warp = tid >> 5;
  uint32_t o[W];
  load_scores<W>(src, false, n, tid, o); // complete: the threshold pass saw every record
  uint64_t key[W];
#pragma unroll
  for (int i = 0; i < W; ++i) {
    const int page = tid + i * kSelThreads;
    key[i] = page < n ? (uint64_t(rt::ordered_score(__uint_as_float(o[i]))) << 32) |
                            uint64_t(~uint32_t(page))
                      : 0ull;
  }
  uint64_t bound = 0ull; // the previous round's key (round 0: none)
#pragma unroll 1
  for (int r = 0; r < 15; ++r) {
    uint64_t m = 0ull;
#pragma unroll
    for (int i = 0; i < W; ++i)
      m = (r == 0 || key[i] < bound) && key[i] > m ? key[i] : m;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
      const uint64_t other = __shfl_xor_sync(0xffffffffu, m, d);
      m = other > m ? other : m;
    }
    if (lane == 0)
      s.exact[(r & 1) * kSelWarps + warp] = m;
    worker_sync();
    uint64_t best = 0ull;
#pragma unroll
    for (int w = 0; w < kSelWarps; ++w) {
      const uint64_t v = s.exact[(r & 1) * kSelWarps + w];
      best = v > best ? v : best;
    }
    if (tid == 0)
      s.selected[r] = int(~uint32_t(best));
    bound = best;
  }
  worker_sync();
}

// The fallback of a head-sharded row (the 8-byte records; more than kMaxCandidates pages reached
// the threshold): select_rounds in one noinline instance.
template <int W>
__device__ __noinline__ void select_history(const uint8_t *recs, uint32_t tag, int n, Scratch &s,
                                            int tid) {
  select_rounds<W>(RecSrc{recs, tag}, n, s, tid);
}

// A CP4 row (the 512 worker threads, worker_sync): the threshold pass at the row's width (W records
// per thread: 1 up to 512 ranked pages, 8 up to 4096, else 16; a narrower pass is a fraction of the
// widest one's instructions and registers), over the row's gathered CP4 records (its n > 16 ranked
// pages; the same exact keys, so the same 15 pages as the head-sharded selection); false (nothing
// selected) when more than kMaxCandidates pages reach the threshold. One noinline instance per
// width and kDiag; the source's scalars are passed as such.
template <bool kDiag, int W>
__device__ __noinline__ bool select_cp4_pages(const uint8_t *base, uint64_t epoch, bool hi,
                                              const Params *p, unsigned long long dl_end, int n,
                                              Scratch &s, int tid) {
  Deadline<kDiag> dl;
  dl.end = dl_end;
  const LlSrc<kDiag> src{base, epoch, hi, p, dl};
  return threshold_pass<W>(src, n, s, tid);
}
// Its fallback (heavily tied scores): select_rounds at width 16 (every row width; loads and keys
// guarded by page < n).
template <bool kDiag>
__device__ __noinline__ void select_cp4_rounds(const uint8_t *base, uint64_t epoch, bool hi,
                                               const Params *p, unsigned long long dl_end, int n,
                                               Scratch &s, int tid) {
  Deadline<kDiag> dl;
  dl.end = dl_end;
  const LlSrc<kDiag> src{base, epoch, hi, p, dl};
  select_rounds<16>(src, n, s, tid);
}

// The worker threads call. output[0..15]: selected logical pages ascending (-1 padded). The
// ranked pages n = visible_pages - 1 must not exceed 16 kSelThreads.
__device__ __forceinline__ void select(const uint8_t *recs, uint32_t tag, int visible_pages,
                                       Scratch &s, int *output, int tid) {
  if (visible_pages <= 16) {
    if (tid < 16)
      output[tid] = tid < visible_pages ? tid : -1;
    cp_async_wait_all(); // the caller's page-table copies (read after this barrier)
    worker_sync();
    return;
  }
  const int n = visible_pages - 1;
  // Every row polls block-wide (one record per thread for n <= kSelThreads): a single polling
  // warp behind waiting warps stalls.
  static_assert(16 * kSelThreads >= kMaxPages, "W <= 16 covers every row on the 512 threads");
  if (n <= 64) {
    select_direct64(recs, tag, n, s, tid);
  } else {
    // The threshold pass at width 1 (at most kSelThreads ranked pages), else at width 16 (its
    // loads and keys are guarded by page < n); the fallback (more than kMaxCandidates pages reach
    // the threshold: heavily tied scores) in one instance for every width. A request of at least
    // kCp4MinPages history pages is CP4 (its rows rank in select_cp4).
    bool done;
    if (n <= kSelThreads)
      done = select_threshold<1>(recs, tag, n, s, tid);
    else
      done = select_threshold<16>(recs, tag, n, s, tid);
    if (!done)
      select_history<16>(recs, tag, n, s, tid);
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
    if (tid < 16)
      output[tid] = page;
  }
  cp_async_wait_all(); // the caller's page-table copies (read after this barrier)
  worker_sync();
}

// A CP4 row's selection (all 512 worker threads; at least kCp4MinPages ranked pages): output[0..15]
// as select's.
template <bool kDiag>
__device__ __forceinline__ void select_cp4(const LlSrc<kDiag> &src, int visible_pages, Scratch &s,
                                           int *output, int tid) {
  const int n = visible_pages - 1;
  unsigned long long end = 0ull;
  if constexpr (kDiag)
    end = src.dl.end;
  bool done;
  if (n <= kSelThreads)
    done = select_cp4_pages<kDiag, 1>(src.base, src.epoch, src.hi, src.p, end, n, s, tid);
  else if (n <= 8 * kSelThreads)
    done = select_cp4_pages<kDiag, 8>(src.base, src.epoch, src.hi, src.p, end, n, s, tid);
  else
    done = select_cp4_pages<kDiag, 16>(src.base, src.epoch, src.hi, src.p, end, n, s, tid);
  if (!done)
    select_cp4_rounds<kDiag>(src.base, src.epoch, src.hi, src.p, end, n, s, tid);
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
    if (tid < 16)
      output[tid] = page;
  }
  cp_async_wait_all(); // the caller's page-table copies (read after this barrier)
  worker_sync();
}

} // namespace mega_attention_b17_32_long::MEGA_ATTENTION_NS::topk
