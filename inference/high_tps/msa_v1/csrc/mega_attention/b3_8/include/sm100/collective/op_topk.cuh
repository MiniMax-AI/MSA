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
#include "common/kernel/include/sm100_m3_decode_topk_runtime.hpp" // ordered_score

namespace mega_attention_b3_8::MEGA_ATTENTION_NS::topk {

namespace rt = cutlass::m3_decode::collective::runtime_topk;

constexpr int kMaxCandidates = 512; // threshold pass; more candidates take the bucket path
// Back-off of a polling round while many of a thread's score records are missing (long rows: the
// polls' L2 traffic competes with the SCORE stragglers' streams); short enough that the selection
// starts soon after the last record.
constexpr unsigned kPollBackoffNs = 192;
// The selection runs on the 512 worker threads (W = ceil(n / 512) <= 16 scores per thread: with 576
// threads per CTA a thread has 96 registers, and larger arrays spill to local memory, an L2 round
// trip with the shared-memory carve-out).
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
  uint32_t total; // threshold pass: candidates claimed so far (shared-memory atomic)
};

// The FP32 score payload of a page that is not ranked (>= n): a NaN, which no comparison selects
// and fmaxf ignores.
constexpr uint32_t kNoScore = 0x7fffffffu;
// FP32 score bits of pages tid + i * 512 (i < W; kNoScore for pages >= n) from the tagged 8-byte
// score records; with poll, every load is re-issued until its record carries `tag` (all W loads
// stay in flight at once).
template <int W>
__device__ __forceinline__ void load_scores(const uint8_t *recs, uint32_t tag, bool poll, int n,
                                            int tid, uint32_t (&o)[W]) {
  // Pages >= n are not ranked (callers ignore their value): no load, so no thread polls a clamped
  // copy.
  uint2 r[W];
  // Long rows (W >= 4: more than 1024 pages, the KI stream still runs while they are polled): the
  // records stay resident (SCORE stored them evict_last; a line demoted by a poll could leave L2
  // behind the stream before the next poll, which would then wait for HBM). Shorter rows are read
  // once and demoted.
  const uint64_t policy = W >= 4 ? l2_evict_last() : l2_evict_first();
#pragma unroll
  for (int i = 0; i < W; ++i) {
    const int page = tid + i * kSelThreads;
    r[i] = page < n ? ld_rec64_hint(recs + size_t(page) * 8, policy) : make_uint2(kNoScore, tag);
  }
  uint32_t pending = 0u;
#pragma unroll
  for (int i = 0; i < W; ++i)
    if (poll && r[i].y != tag)
      pending |= 1u << i;
  while (pending) {
    // Backed off while many records are missing (SCORE stragglers still stream their pages: the
    // polls' L2 traffic would compete with their stream); at full rate once at most W / 4 are.
    if (W >= 4 && __popc(pending) > W / 4)
      __nanosleep(kPollBackoffNs);
#pragma unroll
    for (int i = 0; i < W; ++i)
      if (pending & (1u << i))
        r[i] = ld_rec64_hint(recs + size_t(tid + i * kSelThreads) * 8, policy);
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

// Threshold pass. T = the eighth largest second-largest lane maximum over the warps that hold pages
// in two or more lanes (at least eight of them): eight such warps hold two values >= T each, so at
// least 16 pages score
// >= T and the top 15 all do. The threshold and the candidate test run on the FP32 scores (the
// order of the ordered keys: -0 equals +0, no score is NaN; unranked pages are NaN and never pass);
// only the pages >= T get exact 64-bit keys (ordered score << 32 | ~page), compacted through a
// shared-memory counter (their order is irrelevant: each is ranked by counting the keys above it,
// and the keys are unique). Returns false (nothing selected) when more than kMaxCandidates pages
// reach T.
__device__ __forceinline__ float redux_max_f32(float v) {
  asm volatile("redux.sync.max.f32 %0, %0, 0xffffffff;" : "+f"(v));
  return v;
}
// Team selection of rows with kTeamMinPages .. kTeamPages history pages (32K tokens per request;
// keyed on the row's own visible pages, at every request count; 8K rows keep select_lean64, 16K
// rows and every longer head-sharded row the 512-thread pass, CP4 rows cp4_select): the threshold
// pass of select_threshold<1> on worker warps 0 .. 7 alone (team 0, named barrier 11, one page per
// thread; each of its eight warps holds two pages or more, so T, the smallest of their
// second-largest scores, has at least 16 pages >= it: the keys, tie-break and selection of the
// 512-thread pass). Worker warps 8 .. 15 (team 1, named barrier 12) run the same instructions at
// the same time as a warm-up pass on synthetic scores (a hash of the page: no record load, every
// store into team 1's own slots): code run once per call is cold in the instruction caches after
// the wait that precedes it, and team 0, which polls the row's last records
// meanwhile, then finds the selection warm. Writes s.selected[0 .. 14] (team 0) like
// select_threshold.
constexpr int kTeamThreads = kSelThreads / 2;
constexpr int kTeamPages = kTeamThreads - 1; // 255: one page per team-0 thread
constexpr int kTeamMinPages =
    (kTeamThreads / 32 - 1) * 32 + 2; // 226: the team's last warp holds two pages
struct alignas(16) TeamScratch {      // overlays Scratch::cand (team t's keys at exact[256 t ..])
  uint32_t second[kSelWarps];
  uint32_t holders[kSelWarps];
  uint32_t total[2];
  int selected[16];   // team 1's (team 0 writes Scratch::selected)
  int dry_out[3][16]; // team 1's publish targets (output, physical and logical pages: see select's
                      // team publish)
};
__device__ __forceinline__ void arrive_if(uint32_t pred, uint32_t bar) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.u32 p, %0, 0;\n\t@p mbarrier.arrive.shared::cta.b64 "
               "_, [%1];\n\t}" ::"r"(pred),
               "r"(bar)
               : "memory");
}
__device__ __forceinline__ uint32_t lds_u32_if(uint32_t pred, uint32_t a) {
  uint32_t v = 0u;
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.u32 p, %1, 0;\n\t@p ld.shared.u32 %0, [%2];\n\t}"
               : "+r"(v)
               : "r"(pred), "r"(a)
               : "memory");
  return v;
}
__host__ __device__ inline bool team_rows(int visible_pages) {
  return visible_pages - 1 >= kTeamMinPages && visible_pages - 1 <= kTeamPages;
}
constexpr bool kTeamPublish = kBatch == 8 || kBatch == 5;
static_assert(sizeof(TeamScratch) <= sizeof(Scratch::cand),
              "the team pass's counters overlay the candidate slots");
__device__ __forceinline__ void select_team(const uint8_t *recs, uint32_t tag, int n, Scratch &s) {
  const int tid = int(threadIdx.x), t = tid / kTeamThreads, ttid = tid % kTeamThreads,
            warp = tid >> 5, lane = tid & 31;
  uint32_t real; // team 0 (opaque: one copy of the code for both teams)
  asm volatile("mov.u32 %0, %1;" : "=r"(real) : "r"(uint32_t(t == 0)));
  TeamScratch &ts = *reinterpret_cast<TeamScratch *>(&s.cand[0][0]);
  uint64_t *const exact = s.exact + kTeamThreads * t;
  int *const selected = real != 0u ? s.selected : ts.selected;
  const uint32_t bar = 11u + uint32_t(t);
  const float kNegInf = __int_as_float(int(0xff800000u));
  const bool has = ttid < n;
  // Page ttid's record (team 1: a synthetic score in [1, 2), no load); pages >= n are not ranked.
  uint2 r = make_uint2(kNoScore, tag);
  if (has) {
    if (real != 0u)
      r = ld_rec64_hint(recs + size_t(ttid) * 8, l2_evict_first());
    else
      r = make_uint2(0x3f800000u | ((uint32_t(ttid) * 0x9e3779b1u) >> 9), tag);
  }
  while (__any_sync(0xffffffffu, r.y != tag)) { // (warp-uniform; team 1 never polls)
    if (r.y != tag)
      r = ld_rec64_hint(recs + size_t(ttid) * 8, l2_evict_first());
  }
  const float x = __uint_as_float(r.x);
  // Second-largest score of this warp (lanes without pages do not count).
  const uint32_t holders = __ballot_sync(0xffffffffu, has);
  const float first = redux_max_f32(has ? x : kNegInf);
  const uint32_t tied = __ballot_sync(0xffffffffu, has && x == first);
  const float below = redux_max_f32((has && x != first) ? x : kNegInf);
  const float second = __popc(tied) >= 2 ? first : below;
  if (lane == 0) {
    ts.second[warp] = __float_as_uint(second);
    ts.holders[warp] = __popc(holders) >= 2 ? 1u : 0u;
  }
  if (ttid == 0)
    ts.total[t] = 0u;
  asm volatile("bar.sync %0, %1;" ::"r"(bar), "n"(kTeamThreads) : "memory");
  // T: the smallest of the team's eight warp values when all eight warps qualify (each holds two
  // values >= its own, so at least 16 pages score >= T and the top 15 all do), else every ranked
  // page.
  const int w8 = 8 * t + (lane & 7);
  const float mine = ts.holders[w8] != 0u ? __uint_as_float(ts.second[w8]) : kNegInf;
  const int qualified = __popc(__ballot_sync(0xffffffffu, lane < 8 && ts.holders[w8] != 0u));
  float threshold = mine;
#pragma unroll
  for (int o = 1; o < 8; o <<= 1)
    threshold = fminf(threshold, __shfl_xor_sync(0xffffffffu, threshold, o));
  if (qualified < 8)
    threshold = kNegInf;
  if (has && x >= threshold) {
    const uint32_t pos = atomicAdd(&ts.total[t], 1u); // < n <= kTeamThreads
    exact[pos] = (uint64_t(rt::ordered_score(x)) << 32) | uint64_t(~uint32_t(ttid));
  }
  // (Team 0: this thread's copies of the row's page-table entries, topk_table_copy's entry ttid,
  // complete before the barrier: select's team publish reads the selected pages' entries after the
  // pass.)
  if constexpr (kTeamPublish)
    cp_async_wait_all();
  asm volatile("bar.sync %0, %1;" ::"r"(bar), "n"(kTeamThreads) : "memory");
  const int total = int(ts.total[t]); // >= 16, <= n
  if (total <= kTeamThreads / 4) {
    // Four consecutive lanes rank one candidate, each over a quarter of the keys (warps without a
    // candidate skip).
    const int c = ttid >> 2, q = ttid & 3;
    if ((ttid & ~31) < 4 * total) { // warp-uniform
      const uint64_t key = c < total ? exact[c] : 0ull;
      int rank = 0;
#pragma unroll 4
      for (int j = q; j < total; j += 4)
        rank += exact[j] > key ? 1 : 0;
      rank += __shfl_xor_sync(0xffffffffu, rank, 1);
      rank += __shfl_xor_sync(0xffffffffu, rank, 2);
      if (c < total && q == 0 && rank < 15)
        selected[rank] = int(~uint32_t(key));
    }
  } else if (ttid < total) {
    const uint64_t key = exact[ttid];
    int rank = 0;
#pragma unroll 4
    for (int j = 0; j < total; ++j)
      rank += exact[j] > key ? 1 : 0;
    if (rank < 15)
      selected[rank] = int(~uint32_t(key));
  }
  // (Team 0's ranks complete before select's warp 0 reads s.selected right after the return.)
  asm volatile("bar.sync %0, %1;" ::"r"(bar), "n"(kTeamThreads) : "memory");
}

// The compact threshold pass for long rows (W >= 4: scores staged in shared memory, a rolled claim
// loop; the ge-count threshold for every W). raw (W >= 4): [W][kSelThreads] f32 of
// shared memory free while the row is selected (the ring's memory: SCORE has left it and ATTN's
// copies follow the selection), the scores staged for the candidates' keys.
template <int W>
__device__ __noinline__ bool select_threshold(const uint8_t *recs, uint32_t tag, bool poll, int n,
                                              Scratch &s, float *raw) {
  if constexpr (W == 1) {
    if (poll && n >= kTeamMinPages && n <= kTeamPages) { // (CTA-uniform)
      select_team(recs, tag, n, s);
      return true;
    }
  }
  const int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  const float kNegInf = __int_as_float(int(0xff800000u));
  uint32_t o[W];
  // Every record polled at once, from clamped (always valid) addresses.
  load_scores<W>(recs, tag, poll, n, tid, o);
  float m = kNegInf; // the lane maximum (fmaxf skips the unranked pages' NaN)
#pragma unroll
  for (int i = 0; i < W; ++i) {
    m = fmaxf(m, __uint_as_float(o[i]));
    if constexpr (W >= 4)
      raw[i * kSelThreads + tid] = __uint_as_float(o[i]);
  }
  const bool has = tid < n; // the lane's first page is ranked
  // Second-largest lane maximum of this warp (lanes without pages do not count).
  const uint32_t holders = __ballot_sync(0xffffffffu, has);
  const float first = redux_max_f32(has ? m : kNegInf);
  const uint32_t tied = __ballot_sync(0xffffffffu, has && m == first);
  const float below = redux_max_f32((has && m != first) ? m : kNegInf);
  const float second = __popc(tied) >= 2 ? first : below;
  if (lane == 0)
    s.lo[warp] = __float_as_uint(second);
  if (lane == 0)
    s.hi[warp] = __popc(holders) >= 2 ? 1u : 0u;
  if (tid == 0)
    s.total = 0u;
  worker_sync();
  // Every warp with two page-holding lanes holds two values >= its second-largest lane maximum: the
  // eight warps whose second-largest lane maxima are the largest hold at least 16 pages scoring >=
  // the eighth largest of them, T (warps without pages do not count; their -inf sorts last).
  static_assert(kSelWarps == 16, "one warp value per lane of a half warp");
  // Lane l holds warp l % 16's value; T is the largest value with at least eight of the 16 values
  // >= it (the eighth largest; independent shuffles, no sorting chain).
  float mine = s.hi[lane & 15] != 0u ? __uint_as_float(s.lo[lane & 15]) : kNegInf;
  const int qualified = __popc(__ballot_sync(0xffffffffu, lane < 16 && s.hi[lane & 15] != 0u));
  float threshold;
  int ge = 0;
#pragma unroll
  for (int j = 0; j < 16; ++j)
    ge += __shfl_sync(0xffffffffu, mine, j) >= mine ? 1 : 0;
  threshold = redux_max_f32(ge >= 8 ? mine : kNegInf);
  if (qualified < 8)
    threshold = kNegInf; // fewer than 16 guaranteed values: every ranked page is a candidate
  // The candidate test as a bit mask (no branch per value); a thread with candidates claims their
  // slots with one shared-memory atomic (few threads have any) and writes their exact keys. Long
  // rows (W >= 4): a rolled loop over the mask, from the scores staged in shared memory
  // (straight-line code per value is fetched cold once per call, on the critical path after the KI
  // stream: it took longer than the arithmetic).
  uint32_t pass = 0u;
#pragma unroll
  for (int i = 0; i < W; ++i)
    pass |= (__uint_as_float(o[i]) >= threshold ? 1u : 0u) << i;
  if (pass != 0u) {
    uint32_t pos = atomicAdd(&s.total, uint32_t(__popc(pass)));
    if constexpr (W >= 4) {
#pragma unroll 1
      for (uint32_t mk = pass; mk != 0u; mk &= mk - 1u) {
        const int i = __ffs(int(mk)) - 1;
        if (pos < uint32_t(kMaxCandidates))
          s.exact[pos] = (uint64_t(rt::ordered_score(raw[i * kSelThreads + tid])) << 32) |
                         uint64_t(~uint32_t(tid + i * kSelThreads));
        ++pos;
      }
    } else {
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
  if (total > kMaxCandidates)
    return false; // uniform: every thread read the same count
  if (total <= kSelThreads / 4) {
    // Four consecutive lanes rank one candidate, each over a quarter of the keys (warps without a
    // candidate skip).
    const int t = tid >> 2, q = tid & 3;
    if ((tid & ~31) < 4 * total) { // warp-uniform
      const uint64_t key = t < total ? s.exact[t] : 0ull;
      int rank = 0;
#pragma unroll 4
      for (int j = q; j < total; j += 4)
        rank += s.exact[j] > key ? 1 : 0;
      rank += __shfl_xor_sync(0xffffffffu, rank, 1);
      rank += __shfl_xor_sync(0xffffffffu, rank, 2);
      if (t < total && q == 0 && rank < 15)
        s.selected[rank] = int(~uint32_t(key));
    }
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
  if (tid < n)
    s.exact[tid] =
        (uint64_t(rt::ordered_score(__uint_as_float(o[0]))) << 32) | uint64_t(~uint32_t(tid));
  worker_sync();
  const int t = tid >> 2, q = tid & 3;
  if ((tid & ~31) < 4 * n) { // warp-uniform: warps without a candidate skip the ranking
    const uint64_t key = t < n ? s.exact[t] : 0ull;
    int rank = 0;
#pragma unroll 4
    for (int j = q; j < n; j += 4)
      rank += s.exact[j] > key ? 1 : 0;
    rank += __shfl_xor_sync(0xffffffffu, rank, 1);
    rank += __shfl_xor_sync(0xffffffffu, rank, 2);
    if (t < n && q == 0 && rank < 15)
      s.selected[rank] = t;
  }
  worker_sync();
}

// 16 <= n <= kLeanPages ranked pages on worker warps 0 .. 7 (named barrier 14, 256 threads): thread
// p < n polls page p's record and stores its exact key, and threads p <= n load the row's
// page-table entry of page p (the local page n included) into shared memory with it (no page-table
// copy to wait for after the selection); four threads rank each key against a quarter of the keys
// each (the rank loop's shared-memory loads are latency-bound: fewer per thread); the 15 selected
// pages and the local page n go to output ascending (warp 0), their physical pages into the row's
// shared-memory page table at table_base (only these 16 entries: no copy of the table). The same
// keys, tie-break and selection as select_direct64. done_bar (if not 0): lanes 0 .. 15 of warp 0
// also publish the selection themselves, each its output slot (the physical page into phys_out, the
// logical one into ids_out) and one arrival on done_bar, instead of topk_row's publishing step
// after the return (one dependent step fewer before the ATTN copies; topk_row still writes
// kv_block_indexes from output).
constexpr int kLeanPages = 64;
constexpr int kLeanThreads = 256;
__host__ __device__ inline bool lean_table(int visible_pages) {
  return visible_pages > 16 && visible_pages - 1 <= kLeanPages;
}
// (Worker warps 8 .. 15, idle in a lean row's selection, run the same instructions at the same time
// as a warm-up pass, as select_team's second team: synthetic scores, no record or table load, no
// poll, their own named barrier and slots (exact[kLeanThreads ..], cand[8 ..], slots), no store to
// output, the table or phys_out / ids_out and no arrival. Warps 0 .. 7, which poll the row's last
// score records meanwhile, then find the code in the instruction caches.)
constexpr int kBarLeanWarm = 15;
__device__ __forceinline__ void select_lean64(const uint8_t *recs, uint32_t tag, bool poll, int n,
                                              Scratch &s, int *output, const int *table,
                                              uint32_t table_base, int *phys_out = nullptr,
                                              int *ids_out = nullptr, uint32_t done_bar = 0u) {
  uint32_t real; // worker warps 0 .. 7 (opaque: one copy of the code for both halves)
  asm volatile("mov.u32 %0, %1;" : "=r"(real) : "r"(uint32_t(int(threadIdx.x) < kLeanThreads)));
  const int tid = int(threadIdx.x) & (kLeanThreads - 1);
  static_assert(2 * kLeanThreads == kSelThreads, "the selection half and the warm-up half");
  uint32_t *const phys =
      real != 0u ? &s.cand[0][0]
                 : &s.cand[8][0]; // [page]: the row's page-table entries of pages 0 .. n
  uint64_t *const exact = real != 0u ? s.exact : s.exact + kLeanThreads;
  int *const selected = real != 0u ? s.selected : reinterpret_cast<int *>(s.slots);
  static_assert(
      kSelWarps * 16 >= 8 * 16 + kLeanPages + 1 && kMaxCandidates >= kLeanThreads + kLeanPages,
      "the warm-up pass's page-table entries and keys fit the slots behind the selection's");
  const uint32_t bar = real != 0u ? 14u : uint32_t(kBarLeanWarm);
  // Page tid's entry for pages 0 .. n (the local page n too, thread kLeanPages when n reaches it).
  const int entry = real != 0u && tid <= n ? __ldg(table + tid) : 0;
  if (tid < kLeanPages) {
    uint32_t o[1];
    if (real != 0u)
      load_scores<1>(recs, tag, poll, n, tid, o);
    else
      o[0] = 0x3f800000u |
             ((uint32_t(tid) * 0x9e3779b1u) >> 9); // (warm-up: a synthetic score in [1, 2))
    exact[tid] = tid < n ? (uint64_t(rt::ordered_score(__uint_as_float(o[0]))) << 32) |
                               uint64_t(~uint32_t(tid))
                         : 0ull;
  }
  if (tid <= n)
    phys[tid] = uint32_t(entry);
  asm volatile("bar.sync %0, %1;" ::"r"(bar), "n"(kLeanThreads) : "memory");
  {
    const int c = tid >> 2, q = tid & 3; // candidate c, quarter q of the keys
    static_assert(kLeanThreads == 4 * kLeanPages, "four threads per lean candidate");
    const uint64_t key = c < n ? exact[c] : 0ull;
    // Every one of the kLeanPages keys (slots n .. kLeanPages - 1 hold 0, which exceeds no key): a
    // fixed count of independent shared-memory loads, all in flight, instead of a loop over n.
    int rank = 0;
#pragma unroll
    for (int i = 0; i < kLeanPages / 4; ++i)
      rank += exact[q + 4 * i] > key ? 1 : 0;
    rank += __shfl_xor_sync(0xffffffffu, rank, 1);
    rank += __shfl_xor_sync(0xffffffffu, rank, 2);
    if (q == 0 && c < n && rank < 15)
      selected[rank] = c;
  }
  cp_async_wait_all(); // (this thread's earlier asynchronous copies, if any)
  asm volatile("bar.sync %0, %1;" ::"r"(bar), "n"(kLeanThreads) : "memory");
  if (tid < 32) {
    // The 15 selected history pages and the local page n are distinct: each of lanes 0 .. 15 writes
    // its page at its rank, and its physical page into the row's shared-memory table (topk_row
    // looks the selection up there).
    const int page = tid < 15 ? selected[tid] : (tid == 15 ? n : INT_MAX);
    const uint32_t ph = tid < 16 ? phys[page] : 0u;
    int r = 0;
#pragma unroll
    for (int j = 0; j < 16; ++j)
      r += __shfl_sync(0xffffffffu, page, j) < page ? 1 : 0;
    if (tid < 16 && real != 0u) {
      output[r] = page;
      sts_u32(table_base + 4u * uint32_t(page),
              ph); // the selected pages' entries of the row's shared-memory table
      if (done_bar != 0u) {
        phys_out[r] = int(ph);
        ids_out[r] = page;
        mbar_arrive(
            done_bar); // (releases this lane's slot; the producer copies the slot's K / V page)
      }
    }
    __syncwarp();
  }
}

// All 512 worker threads call. output[0..15]: selected logical pages ascending (-1 padded).
// kLean (head-sharded rows of topk_row): with a page table (table: the row's, global; table_base:
// its shared-memory copy's base) rows with 16 < visible <= kLeanPages + 1 take select_lean64, which
// returns on worker warps 0 .. 7 with output and the selected pages' table entries complete for
// warp 0 (the caller's next worker barrier publishes them to the others). (phys_out, ids_out,
// done_bar: the lean rows' own publishing, see select_lean64.)
template <bool kLean = false>
__device__ __forceinline__ void
select(const uint8_t *recs, uint32_t tag, bool poll, int visible_pages, Scratch &s, int *output,
       float *raw, const int *table = nullptr, uint32_t table_base = 0u, int *phys_out = nullptr,
       int *ids_out = nullptr, uint32_t done_bar = 0u) {
  const int tid = int(threadIdx.x);
  if constexpr (kLean) {
    if (table != nullptr && lean_table(visible_pages)) {
      select_lean64(recs, tag, poll, visible_pages - 1, s, output, table, table_base, phys_out,
                    ids_out, done_bar);
      return;
    }
  }
  if (visible_pages <= 16) {
    if (tid < 16)
      output[tid] = tid < visible_pages ? tid : -1;
    cp_async_wait_all(); // the caller's asynchronous copies (topk_row's page table) complete before
                         // the last barrier
    worker_sync();
    return;
  }
  const int n = visible_pages - 1;
  // Every row polls block-wide (one record per thread for n <= 512): a single polling warp
  // behind the waiting warps stalls for many microseconds.
  static_assert(16 * kSelThreads >= kMaxPages, "W <= 16 covers every row");
  if (n <= 64) {
    select_direct64(recs, tag, poll, n, s);
  } else if (n <= kSelThreads) {
    if (!select_threshold<1>(recs, tag, poll, n, s, raw))
      select_history<1>(recs, tag, n, s);
    // Team rows with done_bar (topk_row's head-sharded rows of the 32K class, select_team): each
    // team's first warp publishes the selection as select_lean64 does for the lean rows - the 15
    // pages and the local page n ascending into output, their physical pages from the row's
    // shared-memory page table (table_base; every entry 0 .. n was copied by a team-0 thread,
    // waited in the pass before its last two barriers) into phys_out, the logical ones into
    // ids_out, one arrival per slot on done_bar - and select ends without its 512-thread barrier
    // (the caller's next worker barrier precedes every other reader of the selection; the producer
    // and the MMA warp wait on done_bar). Team 1's first warp, back from its warmup run while team
    // 0 still polls, runs the same instructions into its own slots without the arrival and without
    // the page-table loads (team 0's copies, which it does not wait for: both predicated off): the
    // publish, run once per call right after the ranking, is then in the instruction caches.
    if (kTeamPublish && done_bar != 0u && poll && team_rows(visible_pages)) { // (CTA-uniform)
      if ((tid & (kTeamThreads - 1)) < 32) { // worker warps 0 (team 0) and 8 (team 1)
        uint32_t real;                       // (opaque: one copy of the code for both warps)
        asm volatile("mov.u32 %0, %1;" : "=r"(real) : "r"(uint32_t(tid < kTeamThreads)));
        TeamScratch &ts = *reinterpret_cast<TeamScratch *>(&s.cand[0][0]);
        const int lane = tid & 31;
        const int *const sel = real != 0u ? s.selected : ts.selected;
        const int page = lane < 15 ? sel[lane] : (lane == 15 ? n : INT_MAX);
        const uint32_t ph =
            lds_u32_if(real & uint32_t(lane < 16), table_base + 4u * uint32_t(page));
        int r = 0;
#pragma unroll
        for (int j = 0; j < 16; ++j)
          r += __shfl_sync(0xffffffffu, page, j) < page ? 1 : 0;
        if (lane < 16) {
          int *const out = real != 0u ? output : ts.dry_out[0];
          int *const po = real != 0u ? phys_out : ts.dry_out[1];
          int *const io = real != 0u ? ids_out : ts.dry_out[2];
          out[r] = page;
          po[r] = int(ph);
          io[r] = page;
          arrive_if(
              real,
              done_bar); // (releases this lane's slot; the producer copies the slot's K / V page)
        }
        __syncwarp();
      }
      return;
    }
  } else if (n <= 2 * kSelThreads) {
    if (!select_threshold<2>(recs, tag, poll, n, s, raw))
      select_history<2>(recs, tag, n, s);
  } else if (n <= 4 * kSelThreads) {
    if (!select_threshold<4>(recs, tag, poll, n, s, raw))
      select_history<4>(recs, tag, n, s);
  } else if (n <= 8 * kSelThreads) {
    if (!select_threshold<8>(recs, tag, poll, n, s, raw))
      select_history<8>(recs, tag, n, s);
  } else {
    if (!select_threshold<16>(recs, tag, poll, n, s, raw))
      select_history<16>(recs, tag, n, s);
  }
  if (tid < 32) {
    // The 15 selected history pages and the local page n are distinct: each of lanes 0 .. 15 writes
    // its page at its rank (independent shuffles, no sorting chain).
    const int page = tid < 15 ? s.selected[tid] : (tid == 15 ? n : INT_MAX);
    int rank = 0;
#pragma unroll
    for (int j = 0; j < 16; ++j)
      rank += __shfl_sync(0xffffffffu, page, j) < page ? 1 : 0;
    if (tid < 16)
      output[rank] = page;
  }
  cp_async_wait_all(); // (see above) the page table is in shared memory after this barrier
  worker_sync();
}

} // namespace mega_attention_b3_8::MEGA_ATTENTION_NS::topk
