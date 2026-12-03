/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// SCORE on the tensor cores and TOPK. A page's score for row r is the maximum over its tokens of
// qi[r] . QMUL4(ki) (the MegaAttention indexer formula, FP32 accumulation); every scored page lies
// before the row's local page, so all its tokens are visible. Per page, one worker group decodes
// the 128 keys (one thread per key) into its tensor-memory operand slot, the issue thread
// multiplies them by the request's QI tile (M128 keys x N16, rows 8..15 zero) and the group reduces
// the accumulator to tagged score records. TOPK selects the exact FP32 top-15 history pages plus
// the local page.
#pragma once

#include "../common/cp4.cuh"
#include "../common/math.cuh"
#include "../common/pipe.cuh"
#include "../common/tc_mma.cuh"
#include "op_topk.cuh"
#include "tc_proj.cuh" // proj::qi_fold (the head-sharded QI tiles)

namespace mega_attention_b3_8::MEGA_ATTENTION_NS::score {

// Byte offset of (token, 16-byte quarter) inside a 128B-swizzled 64-byte-row page.
__device__ __forceinline__ int swizzled_page_offset(int token, int quarter) {
  return (token >> 1) * 128 + ((((token & 1) * 4 + quarter) ^ ((token >> 1) & 7)) * 16);
}
// Rows with more visible pages than this (score records beyond 8 KB, select W >= 4) are read while
// the KI stream may still run: their arena lines are kept L2-resident (evict_last prefetches and
// polls); shorter rows keep the normal policies.
constexpr int kLongRowPages = 1024;
__device__ __forceinline__ uint8_t *score_rec(const Params &p, int row, int page) {
  return p.arena + arena::kScoreRec + (size_t(row) * kMaxPages + page) * 8;
}

// The KI page buffers: page k of the CTA's range uses buffer k % kKiBufs (the ring's region, then
// the side buffers in the scratch) and completes its full barrier's phase (k / kKiBufs) & 1. The
// producer fills each buffer first (pages 0 .. kKiBufs - 1); later pages are copied by the owning
// group's leader (TMA + bulk copy, L2 256 B promotion), once the group's four warps have decoded
// the buffer's previous page.
struct KiRing {
  uint32_t ring_base, side_base, full, empty;
  __device__ __forceinline__ uint32_t buffer(int b) const {
    return b < kKiRingBufs ? ring_base + uint32_t(b) * kKiPageStride
                           : side_base + uint32_t(b - kKiRingBufs) * kKiPageStride;
  }
  __device__ __forceinline__ uint32_t full_bar(int b) const { return full + 8u * uint32_t(b); }
  // CP4 (the context-parallel indexer mode) ranges: the buffer's current page was decoded
  // (kGroupWarps arrivals; phase u = the buffer's u-th page).
  __device__ __forceinline__ uint32_t empty_bar(int b) const { return empty + 8u * uint32_t(b); }
};
// One KI page (data by TMA, scales by a bulk copy) into the buffer of range page k.
__device__ __forceinline__ void load_ki_page(const Params &p, const KiRing &ki, int k, int physical,
                                             uint64_t policy) {
  const int b = k % kKiBufs;
  const uint32_t dst = ki.buffer(b), bar = ki.full_bar(b);
  mbar_arrive_expect_tx(bar, kKiPageStride);
  tma_load_3d(dst, &p.tm_ki, 0, 0, physical, bar, policy);
  bulk_g2s(dst + kPageDataBytes, p.ki_scale + int64_t(physical) * p.ki_scale_stride,
           kPageScaleBytes, bar, policy);
}

// SCORE's first KI pages into L2 while the front runs (the producer thread). HBM idles between the
// PROJ weight stream and SCORE's start (the head finishers, the QI records and the activation image
// are L2 traffic), and the KI buffers hold only the first kKiBufs pages: the stream then starts
// from L2. Paced (one page per kKiPrefetchPaceNs per CTA, ~6.7 TB/s over the grid) so that no deep
// HBM queue delays the front's own misses; a PROJ CTA starts it once its PROJ copies are issued.
// Pages already requested by a buffer copy are skipped (next moves past them).
constexpr int kKiPrefetchPages = 48;
constexpr unsigned long long kKiPrefetchPaceNs = 200ull;
// Calls without a CP4 request and beyond kKiAtOncePages history pages in all (the producer keys it
// on this call's lengths: the 8K .. 32K+ classes; the 4K class keeps kKiPrefetchPaceNs): their
// ranges - 9 to 14 pages per CTA at 32K tokens per request - take 9 to 14 pace intervals to
// request at kKiPrefetchPaceNs, so the first fill after the PROJ release would still read part of
// them from HBM; paced as CP4 ranges instead.
constexpr unsigned long long kKiPrefetchPaceMediumNs = 100ull;
// A CP4 range's prefetch at twice that rate (from work_ready on: a long range's buffer pages, then,
// once the QI tile is staged, refill_score_cp4's window ahead of the refills): its pages must be in
// L2 before the four-head QI arrives through the peer-exchange region.
constexpr unsigned long long kKiPrefetchPaceCp4Ns = 100ull;
struct KiPrefetch {
  const int *pages;
  int next, end;
  unsigned long long due;
  unsigned long long pace = kKiPrefetchPaceNs;
  __device__ __forceinline__ void step(const Params &p) {
    if (next >= end)
      return;
    const unsigned long long now = globaltimer();
    if (now < due)
      return;
    const int physical = pages[next++];
    tma_prefetch_3d(&p.tm_ki, 0, 0, physical);
    prefetch_l2(p.ki_scale + int64_t(physical) * p.ki_scale_stride, kPageScaleBytes);
    due = now + pace;
  }
  // Page k is requested by a buffer copy now.
  __device__ __forceinline__ void requested(int k) { next = next > k ? next : k + 1; }
};
// A blocking wait of the producer thread that keeps the prefetch going.
template <bool kDiag>
__device__ __forceinline__ void mbar_wait_pf(const Params &p, const Deadline<kDiag> &dl,
                                             uint32_t site, uint32_t bar, uint32_t parity,
                                             KiPrefetch &pf) {
  while (!mbar_test(bar, parity)) {
    pf.step(p);
    dl.check(p, site, parity, bar);
  }
}

// A CP4 range: the four heads' QI rows of its request (tile row 8 h + r) from the QI finishers of
// the four ranks (LL records in this rank's peer-exchange region, one per worker thread), then the
// proxy fence and the worker barrier. (Inlined into the CP4 group loop, itself out of line: the
// head-sharded calls never fetch it.) src: this thread's record (cp4_qi_src, computed at the group
// loop's entry: its Params loads, generic loads in the out-of-line loop, are then in flight under
// the first decodes instead of ahead of the first poll).
__device__ __forceinline__ const uint8_t *cp4_qi_src(const Params &p, int request,
                                                     uint64_t px_epoch, int tid) {
  constexpr int kRecs = kRows * (kHeadDim / 8); // 128 per request
  return cp4::own_payload(p) + cp4::qi_offset(px_epoch, request, tid / kRecs, tid % kRecs);
}
template <bool kDiag>
__device__ __forceinline__ void stage_qi_cp4_body(const Params &p, const Deadline<kDiag> &dl,
                                                  uint8_t *scratch, uint64_t px_epoch, int tid,
                                                  const uint8_t *src) {
  constexpr int kRecs = kRows * (kHeadDim / 8); // 128 per request
  static_assert(kWorld * kRecs == kWorkerThreads, "one QI record per worker thread");
  const int h = tid / kRecs, rec = tid % kRecs, r = rec / (kHeadDim / 8), m = rec % (kHeadDim / 8);
  uint64_t e;
  uint64_t v = cp4::ld_ll(src, e);
  while (__any_sync(0xffffffffu,
                    e != px_epoch)) { // (warp-uniform: polls until every lane has its record)
    dl.check(p, 0x620u + uint32_t(h), e, px_epoch);
    if (e != px_epoch)
      v = cp4::ld_ll(src, e);
  }
  *reinterpret_cast<uint2 *>(scratch + kQiTile + sw128_offset(kRows * h + r, 8 * m)) =
      make_uint2(uint32_t(v), uint32_t(v >> 32));
  fence_proxy_async_shared();
  worker_sync();
}
// A head-sharded range's QI tiles, one of two ways (qi_fold_range; every thread of the CTA derives
// the same choice). Short single-segment ranges (at most kQiFoldPages pages: each worker group has
// at most two, the QI path gates the first product): stage_qi_fold, the QI folded from the QI
// head's PROJ partials (proj::qi_fold: the finisher's arithmetic, so the bytes equal qi_out) by
// worker groups 2 and 3 before their first decode, while groups 0 and 1 decode theirs: the tile is
// ready one L2 round trip after the head's PartReady instead of after the finisher's record hop.
// Longer ranges (the KI pages gate them) keep stage_qi_records: the QI finishers' tagged records,
// staged by every worker thread once the groups have decoded their first two pages.
constexpr int kQiFoldPages = 2 * kGroups;
constexpr bool kQiFoldOnFinishers = kBatch != 5;
__device__ __forceinline__ bool qi_fold_range(const ScoreWork &w) {
  return kQiFold && w.segs == 1 && w.pages <= kQiFoldPages &&
         (kQiFoldOnFinishers || !score_finisher(int(blockIdx.x)));
}
template <bool kDiag>
__device__ __forceinline__ void stage_qi_records(const Params &p, const Deadline<kDiag> &dl,
                                                 uint8_t *scratch, const ScoreWork &w, uint32_t tag,
                                                 int tid) {
  constexpr int kRecs = kRows * (kHeadDim / 8); // 128 per request
  for (int i = tid; i < w.segs * kQiTileBytes / 16; i += kWorkerThreads) {
    const int s = i / (kQiTileBytes / 16), chunk = i % (kQiTileBytes / 16);
    if (chunk >= kRecs / 2)
      *reinterpret_cast<uint4 *>(scratch + kQiTile + s * kQiTileBytes + chunk * 16) =
          make_uint4(0u, 0u, 0u, 0u); // rows 8..15 (chunks 64..127 cover rows 8..15 in SW128 order)
  }
  for (int i = tid; i < w.segs * kRecs; i += kWorkerThreads) {
    const int s = i / kRecs, rec = i % kRecs, r = rec / (kHeadDim / 8), m = rec % (kHeadDim / 8);
    const uint8_t *src =
        p.arena + arena::kQiRec + (size_t(kRows * w.seg[s].request + r) * (kHeadDim / 8) + m) * 16;
    uint4 v = ld_rec(src);
    while (v.w != tag) {
      dl.check(p, 0x600u + uint32_t(s), v.w, tag);
      v = ld_rec(src);
    }
    *reinterpret_cast<uint2 *>(scratch + kQiTile + s * kQiTileBytes + sw128_offset(r, 8 * m)) =
        make_uint2(v.x, v.y);
  }
  fence_proxy_async_shared();
  worker_sync();
}
// stage_qi_fold: the fold warps (worker groups 2 and 3, ft = 0 .. 255) fold row ft / 32 of the
// range's request. One thread polls PartReady (a poll from every warp of every SCORE CTA would
// crowd the counter's line while the PROJ CTAs' releases arrive on it); the fold warps' named
// barrier then orders their partial loads after it. Each warp's norm / RoPE inputs are requested
// before the poll (they overlap it and the partial loads). Then the proxy fence, the barrier and
// qi_staged.
constexpr int kBarQiFold = 2; // named barrier of the fold warps (unused elsewhere)
constexpr int kQiFoldThreads = kWorkerThreads / 2;
static_assert(kQiFoldThreads / 32 == kRows, "one fold warp per row");
template <bool kDiag>
__device__ __forceinline__ void
stage_qi_fold(const Params &p, const Deadline<kDiag> &dl, uint8_t *scratch, const ScoreWork &w,
              uint64_t epoch, const int64_t *positions, int ft, uint32_t qi_staged) {
  constexpr int kRecs = kRows * (kHeadDim / 8); // 128 per request
  const int r = ft >> 5, lane = ft & 31, tok = kRows * w.seg[0].request + r;
  proj::QiFoldIn in;
  proj::qi_fold_load(p, positions[tok], lane, in);
  for (int chunk = kRecs / 2 + ft; chunk < kQiTileBytes / 16;
       chunk += kQiFoldThreads) // rows 8..15 (SW128 chunks 64..127)
    *reinterpret_cast<uint4 *>(scratch + kQiTile + chunk * 16) = make_uint4(0u, 0u, 0u, 0u);
  if (ft == 0)
    Counter::at(p.arena, arena::kCntPartReady0 + kHeadQi)
        .spin<kDiag>(p, dl, 0x640u, uint64_t(kIdxSplits) * epoch);
  asm volatile("bar.sync %0, %1;" ::"n"(kBarQiFold), "n"(kQiFoldThreads) : "memory");
  const uint32_t q = proj::qi_fold(p, tok, lane, in);
  *reinterpret_cast<uint32_t *>(scratch + kQiTile + sw128_offset(r, 4 * lane)) = q;
  fence_proxy_async_shared();
  asm volatile("bar.sync %0, %1;" ::"n"(kBarQiFold), "n"(kQiFoldThreads) : "memory");
  if (ft == 0)
    mbar_arrive(qi_staged);
}

// One page of a group: the 128 keys decoded (QMUL4) into the group's operand slot. thread = key.
// The key's 32 columns go out as one tensor-memory store (one tcgen05 instruction instead of four).
__device__ __forceinline__ void decode_page(uint32_t page, int key, uint32_t operand) {
  uint4 packed[4];
#pragma unroll
  for (int q = 0; q < 4; ++q)
    packed[q] = lds_128(page + swizzled_page_offset(key, q));
  const uint2 scales = lds_64(page + kPageDataBytes + key * 8);
  uint32_t w[32];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const uint32_t s0 = broadcast_scale_byte(scales, 2 * q),
                   s1 = broadcast_scale_byte(scales, 2 * q + 1);
    w[8 * q + 0] = qmul4(uint16_t(packed[q].x), s0);
    w[8 * q + 1] = qmul4(uint16_t(packed[q].x >> 16), s0);
    w[8 * q + 2] = qmul4(uint16_t(packed[q].y), s0);
    w[8 * q + 3] = qmul4(uint16_t(packed[q].y >> 16), s0);
    w[8 * q + 4] = qmul4(uint16_t(packed[q].z), s1);
    w[8 * q + 5] = qmul4(uint16_t(packed[q].z >> 16), s1);
    w[8 * q + 6] = qmul4(uint16_t(packed[q].w), s1);
    w[8 * q + 7] = qmul4(uint16_t(packed[q].w >> 16), s1);
  }
  tmem_st32(operand, w);
  tmem_wait_st();
}

// A CP4 page (row pairs: one 32-column store): as decode_page, with the KI buffer released (its
// empty barrier, one arrival per warp from lane 0) as soon as the warp's codes and scales are
// converted and their tensor-memory store issued - before the store's wait - so that the refill
// thread's copy of the buffer's next page is issued that much earlier (the CP4 stream keeps only
// four pages per group in flight).
__device__ __forceinline__ void decode_page_release(uint32_t page, int key, uint32_t operand,
                                                    uint32_t empty, int lane) {
  uint4 packed[4];
#pragma unroll
  for (int q = 0; q < 4; ++q)
    packed[q] = lds_128(page + swizzled_page_offset(key, q));
  const uint2 scales = lds_64(page + kPageDataBytes + key * 8);
  uint32_t w[32];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const uint32_t s0 = broadcast_scale_byte(scales, 2 * q),
                   s1 = broadcast_scale_byte(scales, 2 * q + 1);
    w[8 * q + 0] = qmul4(uint16_t(packed[q].x), s0);
    w[8 * q + 1] = qmul4(uint16_t(packed[q].x >> 16), s0);
    w[8 * q + 2] = qmul4(uint16_t(packed[q].y), s0);
    w[8 * q + 3] = qmul4(uint16_t(packed[q].y >> 16), s0);
    w[8 * q + 4] = qmul4(uint16_t(packed[q].z), s1);
    w[8 * q + 5] = qmul4(uint16_t(packed[q].z >> 16), s1);
    w[8 * q + 6] = qmul4(uint16_t(packed[q].w), s1);
    w[8 * q + 7] = qmul4(uint16_t(packed[q].w >> 16), s1);
  }
  tmem_st32(operand, w);
  // (Every lane's loads were consumed by its conversions above; the warp barrier orders them before
  // lane 0's arrival. The arrival precedes the store's wait, with the store's operands already
  // issued: no register is held across it.)
  __syncwarp();
  if (lane == 0)
    mbar_arrive(empty);
  tmem_wait_st();
}

// The accumulator of one page (lane = key, column = row) reduced to the 8 rows' maxima: per warp by
// redux.sync, across the group's four warps through shared memory (maxima buffer buf = the parity
// of the group's page count: the next write of the same buffer follows the group barrier of the
// group's next page, which every reader of this one has passed); one score record per row.
__device__ __forceinline__ void reduce_page(const Params &p, uint8_t *scratch, uint32_t acc,
                                            int group, int gw, int lane, int gtid, int request,
                                            int page, uint32_t buf, uint32_t tag) {
  float *const set = reinterpret_cast<float *>(scratch + kScoreMaxima) +
                     (int(buf) * kGroups + group) * kGroupWarps * kRows;
  // (Lane 0 stores the eight warp-uniform row maxima as two 16-byte stores.)
  uint32_t v[8];
  tmem_ld8(acc, v);
  float mx[8];
#pragma unroll
  for (int c = 0; c < kRows; ++c) {
    float m = __uint_as_float(v[c]);
    asm volatile("redux.sync.max.f32 %0, %1, 0xffffffff;" : "=f"(m) : "f"(m));
    mx[c] = m;
  }
  if (lane == 0) {
    float4 *dst = reinterpret_cast<float4 *>(set + gw * kRows);
    dst[0] = make_float4(mx[0], mx[1], mx[2], mx[3]);
    dst[1] = make_float4(mx[4], mx[5], mx[6], mx[7]);
  }
  tc_fence_before();
  group_sync(group);
  if (gtid < kRows) {
    const float m = fmaxf(fmaxf(set[gtid], set[kRows + gtid]),
                          fmaxf(set[2 * kRows + gtid], set[3 * kRows + gtid]));
    // evict_last: the records stay in L2 while the KI stream (evict_first) passes through it (TOPK
    // reads them after the stream; a record evicted mid-stream would be re-read from HBM behind the
    // stream's queue).
    const int row = kRows * request + (gtid & (kRows - 1));
    st_rec64_hint(score_rec(p, row, page), __float_as_uint(m), tag, l2_evict_last());
  }
}

constexpr int kFastFillPages =
    16; // ranges up to this many pages issue their first fill without spacing
// The producer lane: the first kKiBufs pages of the range (the issue threads refill the buffers).
// The ring's region is first written once PROJ released every slot (ring item next_item + k reuses
// slot k: its empty phase is waited, not advanced), the side buffers once the workers left the PROJ
// scratch (side_free). Pages that may hold rows written by this call wait for every KI finisher.
template <bool kDiag>
__device__ __forceinline__ void
produce_score(const Params &p, const Deadline<kDiag> &dl, const Ring &ring, const KiRing &ki,
              const ScoreWork &w, const int (&kv)[kBatch], const int *pages, uint32_t next_item,
              uint32_t side_free, uint64_t epoch, KiPrefetch &pf) {
  if (w.pages == 0)
    return;
  const uint64_t policy = l2_evict_first();
  for (int s = 0; s < kRingSlots; ++s) {
    const uint32_t reuse =
        next_item + (uint32_t(s) + kRingSlots - next_item % kRingSlots) % kRingSlots;
    mbar_wait_pf<kDiag>(p, dl, 0x318u, ring.empty_bar(reuse), Ring::phase(reuse) ^ 1u, pf);
  }
  bool ki_ready = false;
  const int n = min(w.pages, kKiBufs);
  if (w.pages <= kFastFillPages) {
    // A short range (its pages were L2-prefetched during the front): the copies back to back.
    const int fresh = w.fresh;
    for (int k = 0; k < n; ++k) {
      if (k == kKiRingBufs)
        mbar_wait_pf<kDiag>(p, dl, 0x319u, side_free, 0u, pf);
      if (!ki_ready && k >= fresh) {
        Counter::at(p.arena, arena::kCntKiReady)
            .spin<kDiag>(p, dl, 0x310u, uint64_t(kKiReadyArrivals) * epoch);
        fence_proxy_async_global();
        ki_ready = true;
      }
      pf.requested(k);
      load_ki_page(p, ki, k, pages[k], policy);
    }
    return;
  }
  // A longer range: each copy after its page's segment lookup (issued back to back, the first
  // fill's copies congest the memory system while the QI path's partials and records are in
  // flight).
  int seg = 0;
  for (int k = 0; k < n; ++k) {
    if (k == kKiRingBufs)
      mbar_wait_pf<kDiag>(p, dl, 0x319u, side_free, 0u, pf);
    seg = score_seg_of(w, k, seg);
    if (!ki_ready &&
        score_logical(w, seg, k - w.seg[seg].local) >= new_row_page(kv[w.seg[seg].request])) {
      Counter::at(p.arena, arena::kCntKiReady)
          .spin<kDiag>(p, dl, 0x310u, uint64_t(kKiReadyArrivals) * epoch);
      fence_proxy_async_global();
      ki_ready = true;
    }
    pf.requested(k);
    load_ki_page(p, ki, k, pages[k], policy);
  }
}

// An issue thread over two worker groups (g0, g0 + 1), in readiness order: page n of group g
// (operand and accumulator stage n % 2) is multiplied once the group's four warps decoded it
// (dq_ready), committed to mma_done. A group's pages are issued in order; the two groups do not
// wait for each other. dq_ready also means that the four warps have read the page's KI buffer: this
// thread then refills it with page k + kKiBufs of the range (TMA + bulk copy; pages that may hold
// rows written by this call wait for every KI finisher first), so the groups themselves neither
// join nor issue copies between their decodes.
template <bool kDiag, bool kReg>
__device__ __forceinline__ void
issue_score_impl(const Params &p, const Deadline<kDiag> &dl, uint32_t tmem, uint32_t scratch_u32,
                 const ScoreWork &w, const KiRing &ki, const int *pages, const int (&kv)[kBatch],
                 uint32_t dq_ready, uint32_t mma_done, uint32_t qi_staged, uint64_t epoch, int g0,
                 KiPrefetch *pf = nullptr) {
  const int npages =
      w.pages; // in a register (the loop's asm statements would reload it from shared memory)
  int np[2], count[2] = {0, 0};
#pragma unroll
  for (int j = 0; j < 2; ++j)
    np[j] = npages > g0 + j ? (npages - (g0 + j) + kGroups - 1) / kGroups : 0;
  const uint64_t policy = l2_evict_first();
  const int segs = w.segs;
  bool ki_ready = false, qi_ok = false;
  // Each group's segment cursors: its next product's page (QI tile) and its next refill's page
  // (fresh-page bound).
  int pseg[2] = {0, 0}, rseg[2] = {0, 0};
  // kReg (one or two segments: every request block and every even-split range that crosses at most
  // one request boundary): the second segment's first page and the segments' first fresh pages in
  // registers. A cursor's shared-memory loads per refill would sit on this thread's path between a
  // group's decode and the copy that refills its buffer.
  auto fresh_from = [&](int s) {
    const int f = score_fresh_rel(w, s, new_row_page(kv[w.seg[s].request])); // segment-relative
    return f < w.seg[s].count ? w.seg[s].local + (f > 0 ? f : 0) : npages;
  };
  const int split1 = kReg && segs > 1 ? w.seg[1].local : npages;
  const int fresh0 = kReg && segs > 0 ? fresh_from(0) : npages,
            fresh1 = kReg && segs > 1 ? fresh_from(1) : npages;
  // The physical page of each group's next refill, read one refill ahead (the copy waits on no
  // shared-memory load).
  int next_phys[2];
#pragma unroll
  for (int j = 0; j < 2; ++j)
    next_phys[j] = g0 + j + kKiBufs < npages ? pages[g0 + j + kKiBufs] : 0;
  while (count[0] < np[0] || count[1] < np[1]) {
    bool issued = false;
    uint32_t refill = 0u; // bit j: the buffer of group g0 + j's issued page is refilled after both
                          // groups' products
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int g = g0 + j;
      const uint32_t n = uint32_t(count[j]), k2 = n & 1u, bar = 8u * (2u * uint32_t(g) + k2);
      if (count[j] >= np[j] || !mbar_test(dq_ready + bar, (n >> 1) & 1u))
        continue;
      if (!qi_ok) { // the groups decode their first pages before the QI tile is staged
        if (pf != nullptr) {
          mbar_wait_pf<kDiag>(p, dl, 0x721u, qi_staged, 0u, *pf);
        } else {
          mbar_wait<kDiag>(p, dl, 0x721u, qi_staged, 0u);
        }
        qi_ok = true;
      }
      issued = true;
      if (kReg) {
        pseg[j] = int(g + kGroups * int(n) >= split1);
      } else if (segs > 1) {
        pseg[j] = score_seg_of(w, g + kGroups * int(n), pseg[j]);
      }
      const uint64_t qi = sw128_desc(scratch_u32 + kQiTile + uint32_t(pseg[j]) * kQiTileBytes);
      tc_fence_after();
      using L = ScoreTmem<false>;
      const uint32_t a = tmem + L::kA + uint32_t(64 * g) + 32u * k2;
      const uint32_t d = tmem + L::kAcc + uint32_t(2 * L::kCols * g) + uint32_t(L::kCols) * k2;
#pragma unroll
      for (int k = 0; k < kHeadDim / 32; ++k)
        mma_f8_ts<kScoreN>(d, a + uint32_t(8 * k), qi + uint64_t(2 * k), k != 0);
      tc_commit(mma_done + bar);
      ++count[j];
      if (g + kGroups * int(n) + kKiBufs < npages)
        refill |= 1u << j;
    }
    // The copies after the products: a group's product does not wait for the other group's copy.
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      if (!(refill & (1u << j)))
        continue;
      const int kn = g0 + j + kGroups * (count[j] - 1) +
                     kKiBufs; // the page that reuses the issued page's buffer
      bool fresh;
      if (kReg) {
        fresh = !ki_ready && kn >= (kn >= split1 ? fresh1 : fresh0);
      } else {
        if (segs > 1)
          rseg[j] = score_seg_of(w, kn, rseg[j]);
        const ScoreSeg &rs = w.seg[rseg[j]];
        fresh =
            !ki_ready && score_logical(w, rseg[j], kn - rs.local) >= new_row_page(kv[rs.request]);
      }
      if (fresh) {
        Counter::at(p.arena, arena::kCntKiReady)
            .spin<kDiag>(p, dl, 0x311u, uint64_t(kKiReadyArrivals) * epoch);
        fence_proxy_async_global();
        ki_ready = true;
      }
      if (pf != nullptr)
        pf->requested(kn);
      load_ki_page(p, ki, kn, next_phys[j], policy);
      next_phys[j] = kn + kGroups < npages ? pages[kn + kGroups] : 0;
    }
    // Until the first product (the groups decode their first pages during the front), the producer
    // thread keeps the front's KI prefetch going; afterwards only the buffer refills stream KI
    // (extra L2 prefetches in the HBM-saturated streaming phase slow it).
    if (pf != nullptr && !issued && !qi_ok)
      pf->step(p);
    dl.check(p, 0x720u + uint32_t(g0), uint64_t(count[0]), uint64_t(count[1]));
  }
}
constexpr int kCp4SuspendPages = 2 * kKiBufs;
constexpr uint32_t kCp4IssueSuspendNs = 256u;
template <bool kDiag>
__device__ __noinline__ void
issue_score_cp4(const Params &p, const Deadline<kDiag> dl, uint32_t tmem, uint32_t scratch_u32,
                const ScoreWork &w, uint32_t dq_ready, uint32_t mma_done, uint32_t qi_staged) {
  // This thread paces the range (every extra instruction per product lands on every CP4 call's
  // critical path), so its loop keeps each group's next barrier offset (8 x its stage) and phase
  // parity instead of deriving them from the page count at every poll, and waits for the four-head
  // QI tile once, ahead of the loop (no product precedes it: the groups' first decodes arrive on
  // dq_ready before it is staged).
  const int npages = w.pages;
  if (npages == 0)
    return; // (no range: the workers stage no QI tile)
  uint32_t off[kGroups], par[kGroups];
#pragma unroll
  for (int g = 0; g < kGroups; ++g) {
    off[g] = 0u;
    par[g] = 0u;
  }
  mbar_wait<kDiag>(p, dl, 0x721u, qi_staged, 0u);
  const uint64_t qi = sw128_desc(scratch_u32 + kQiTile); // the four-head tile (one segment)
  using L = ScoreTmem<true>;
  if (npages <= kCp4SuspendPages) {
    int left[kGroups];
#pragma unroll
    for (int g = 0; g < kGroups; ++g)
      left[g] = npages > g ? (npages - g + kGroups - 1) / kGroups : 0;
    for (;;) {
      bool open = false;
#pragma unroll
      for (int g = 0; g < kGroups; ++g) {
        if (left[g] == 0)
          continue;
        open = true;
        const uint32_t bar = 16u * uint32_t(g) + off[g]; // 8 (2 g + stage)
        if (!mbar_test(dq_ready + bar, par[g]))
          continue;
        tc_fence_after();
        const uint32_t a = tmem + L::kA + uint32_t(64 * g) + 4u * off[g]; // + 32 x stage
        const uint32_t d = tmem + L::kAcc + uint32_t(2 * L::kCols * g) + 4u * off[g];
        static_assert(L::kCols == 32, "the accumulator stage is 4 x the barrier offset");
#pragma unroll
        for (int k = 0; k < kHeadDim / 32; ++k)
          mma_f8_ts<32>(d, a + uint32_t(8 * k), qi + uint64_t(2 * k), k != 0);
        tc_commit(mma_done + bar);
        off[g] ^= 8u;
        par[g] ^= off[g] == 0u ? 1u : 0u; // (the stage wrapped: the next phase of both barriers)
        --left[g];
      }
      if (!open)
        break;
      dl.check(p, 0x722u, uint64_t(left[0] + left[1]), uint64_t(left[2] + left[3]));
    }
    return;
  }
  int next[kGroups]; // each group's next page (range index; >= npages: done)
#pragma unroll
  for (int g = 0; g < kGroups; ++g)
    next[g] = g;
  uint32_t known =
      0u; // bit g: group g's pending page was seen decoded by the suspension below (no second test)
  for (;;) {
    bool open = false, issued = false;
    uint32_t wait_bar = 0u, wait_par = 0u,
             wait_bit = 0u; // the oldest pending page's dq_ready phase and group bit
    int oldest = npages;
#pragma unroll
    for (int g = 0; g < kGroups; ++g) {
      if (next[g] >= npages)
        continue;
      open = true;
      const uint32_t bar = 16u * uint32_t(g) + off[g]; // 8 (2 g + stage)
      if ((known & (1u << g)) == 0u && !mbar_test(dq_ready + bar, par[g])) {
        if (next[g] < oldest) {
          oldest = next[g];
          wait_bar = bar;
          wait_par = par[g];
          wait_bit = 1u << g;
        }
        continue;
      }
      tc_fence_after();
      const uint32_t a = tmem + L::kA + uint32_t(64 * g) + 4u * off[g]; // + 32 x stage
      const uint32_t d = tmem + L::kAcc + uint32_t(2 * L::kCols * g) + 4u * off[g];
#pragma unroll
      for (int k = 0; k < kHeadDim / 32; ++k)
        mma_f8_ts<32>(d, a + uint32_t(8 * k), qi + uint64_t(2 * k), k != 0);
      tc_commit(mma_done + bar);
      off[g] ^= 8u;
      par[g] ^= off[g] == 0u ? 1u : 0u; // (the stage wrapped: the next phase of both barriers)
      next[g] += kGroups;
      issued = true;
    }
    if (!open)
      break;
    // No group ready: suspend on the oldest pending page (the groups decode in page order, so it is
    // the next to arrive).
    known = 0u;
    if (!issued && mbar_try_for(dq_ready + wait_bar, wait_par, kCp4IssueSuspendNs))
      known = wait_bit;
    dl.check(p, 0x722u, uint64_t(next[0] + next[1]), uint64_t(next[2] + next[3]));
  }
}
// The producer thread of a CP4 range, after the first fill (produce_score): page k >= kKiBufs
// reuses buffer k % kKiBufs once page k - kKiBufs was decoded (its empty barrier's phase (k -
// kKiBufs) / kKiBufs; the buffer's next page cannot be decoded before this copy, so no phase is
// missed). Every group's next refill is tested in turn (a slow group does not hold the others'
// copies). Pages that may hold rows written by this call wait for every KI finisher first. Once the
// four-head QI tile is staged (qi_staged), the thread keeps the range's KI prefetch going between
// refills (paced), up to kCp4PrefetchAhead pages beyond the oldest outstanding refill: the sixteen
// buffers alone keep too few bytes in flight per SM to cover the loaded HBM latency of a long range
// (the copies of prefetched pages read L2). Before it, a long range streams only its buffers (the
// front's window ends with them, see the producer): further KI traffic while the QI path runs (PROJ
// partials, the QI finishers, the cross-rank QI hop) delays the four-head QI, and with it every
// product of the range. (The prefetch cursor comes by value: a pointer to the caller's would put it
// in local memory.) (The KI tensor map's address and the scale array's base and stride in registers
// for the loop: a Params field read in this out-of-line function is a generic load, re-issued after
// every asm memory clobber of the loop, and each refill's scale copy and each prefetch waited for
// two of them on this thread - with the shared-memory carve-out an L2 round trip at worst.)
constexpr int kCp4PrefetchAhead = 32;
template <bool kDiag>
__device__ __noinline__ void refill_score_cp4(const Params &p, const Deadline<kDiag> dl,
                                              const ScoreWork &w, const KiRing ki, const int *pages,
                                              const int (&kv)[kBatch], uint64_t epoch, int pf_next,
                                              int pf_end, uint32_t qi_staged) {
  const int npages = w.pages;
  if (npages <= kKiBufs)
    return;
  const uint64_t policy = l2_evict_first();
  const CUtensorMap *const tm_ki = &p.tm_ki;
  const uint8_t *const ki_scale = p.ki_scale;
  const int64_t ki_scale_stride = p.ki_scale_stride;
  // The range's first page that may hold rows written by this call (range-relative; npages: none).
  const int f = score_fresh_rel(w, 0, new_row_page(kv[w.seg[0].request]));
  const int fresh = f < w.seg[0].count ? w.seg[0].local + (f > 0 ? f : 0) : npages;
  KiPrefetch pf{pages, pf_next, pf_end, 0ull, kKiPrefetchPaceCp4Ns};
  bool ki_ready = false, staged = false;
  int next[kGroups];
#pragma unroll
  for (int g = 0; g < kGroups; ++g)
    next[g] = kKiBufs + g;
  for (;;) {
    bool open = false, copied = false;
#pragma unroll
    for (int g = 0; g < kGroups; ++g) {
      const int kn = next[g];
      if (kn >= npages)
        continue;
      open = true;
      const int b = kn % kKiBufs;
      if (!mbar_test(ki.empty_bar(b), uint32_t((kn - kKiBufs) / kKiBufs) & 1u))
        continue;
      if (!ki_ready && kn >= fresh) {
        Counter::at(p.arena, arena::kCntKiReady)
            .spin<kDiag>(p, dl, 0x313u, uint64_t(kKiReadyArrivals) * epoch);
        fence_proxy_async_global();
        ki_ready = true;
      }
      pf.requested(kn);
      {
        const int physical = pages[kn];
        const uint32_t dst = ki.buffer(b), bar = ki.full_bar(b);
        mbar_arrive_expect_tx(bar, kKiPageStride);
        tma_load_3d(dst, tm_ki, 0, 0, physical, bar, policy);
        bulk_g2s(dst + kPageDataBytes, ki_scale + int64_t(physical) * ki_scale_stride,
                 kPageScaleBytes, bar, policy);
      }
      next[g] = kn + kGroups;
      copied = true;
    }
    if (!open)
      break;
    if (!copied) {
      if (!staged)
        staged = mbar_test(qi_staged, 0u);
      if (staged) {
        // (A group's next refill is its oldest outstanding one: the range's oldest is the smallest
        // of the four.)
        const int oldest = min(min(next[0], next[1]), min(next[2], next[3]));
        pf.end = min(npages, oldest + kCp4PrefetchAhead);
      }
      // (KiPrefetch::step with the parameters above.)
      bool fetched = false;
      if (pf.next < pf.end) {
        const unsigned long long now = globaltimer();
        if (now >= pf.due) {
          const int physical = pages[pf.next++];
          tma_prefetch_3d(tm_ki, 0, 0, physical);
          prefetch_l2(ki_scale + int64_t(physical) * ki_scale_stride, kPageScaleBytes);
          pf.due = now + pf.pace;
          fetched = true;
        }
      }
      // Idle (no copy, no prefetch due): a short sleep instead of the next poll round at once -
      // this thread shares worker warps 1, 5, 9, 13's scheduler, whose decodes and reduces pace the
      // range (each buffer's refill has a group's three other pages of slack; the prefetch's pace
      // is 100 ns).
      if (!fetched)
        __nanosleep(32);
    }
    dl.check(p, 0x723u, uint64_t(next[0] + next[1]), uint64_t(next[2] + next[3]));
  }
}
template <bool kDiag>
__device__ __forceinline__ void
issue_score(const Params &p, const Deadline<kDiag> &dl, uint32_t tmem, uint32_t scratch_u32,
            const ScoreWork &w, const KiRing &ki, const int *pages, const int (&kv)[kBatch],
            uint32_t dq_ready, uint32_t mma_done, uint32_t qi_staged, uint64_t epoch, int g0,
            KiPrefetch *pf = nullptr) {
  // One or two segments: the register loop; ranges over three or more requests (requests shorter
  // than a CTA's share of the even split, kBatch >= 6 only: see score_work) take the cursor loop.
  if (w.cp4) { // (one segment; its pages fit the KI buffers' first fill or stream: no prefetch past
               // this point)
    if (g0 == 0)
      issue_score_cp4<kDiag>(p, dl, tmem, scratch_u32, w, dq_ready, mma_done, qi_staged);
    else
      refill_score_cp4<kDiag>(p, dl, w, ki, pages, kv, epoch, pf != nullptr ? pf->next : 0,
                              pf != nullptr ? pf->end : 0, qi_staged);
    return;
  }
  if (w.segs <= 2) {
    issue_score_impl<kDiag, true>(p, dl, tmem, scratch_u32, w, ki, pages, kv, dq_ready, mma_done,
                                  qi_staged, epoch, g0, pf);
    return;
  }
  if constexpr (kBatch >= 6)
    issue_score_impl<kDiag, false>(p, dl, tmem, scratch_u32, w, ki, pages, kv, dq_ready, mma_done,
                                   qi_staged, epoch, g0, pf);
}

// A worker group (4 warps, 128 threads: thread gtid = key) over its pages (k = group, group + 4,
// ..): per page wait for its data (the buffer's full barrier, phase (k / kKiBufs) & 1), decode into
// operand stage n % 2 (n = the group's page count) and signal the issue thread (dq_ready; it also
// refills the buffer), then reduce the previous page (its product ran while this one was decoded).
// Operand stage n % 2 is rewritten only after page n - 2's product was waited (before page n - 2's
// reduce), accumulator n % 2 only after page n - 2 was reduced (before the decode of page n).
template <bool kDiag>
__device__ __forceinline__ void
score_group_impl(const Params &p, const Deadline<kDiag> &dl, const KiRing &ki, uint8_t *scratch,
                 uint32_t tmem, const ScoreWork &w, uint32_t dq_ready, uint32_t mma_done,
                 uint32_t qi_staged, uint32_t tag, uint64_t epoch, const int64_t *positions,
                 int group, int gw, int lane) {
  const int gtid = gw * 32 + lane, tid = group * (kGroupWarps * 32) + gtid;
  const uint32_t quadrant = uint32_t(32 * gw) << 16;
  using L = ScoreTmem<false>;
  const uint32_t operand = tmem + L::kA + uint32_t(64 * group) + quadrant;
  const uint32_t acc = tmem + L::kAcc + uint32_t(2 * L::kCols * group) + quadrant;
  const uint32_t bars = 8u * uint32_t(2 * group);
  const int npages = w.pages;
  uint32_t count = 0u;
  int prev_page = 0, prev_request = 0, seg = 0;
  // The QI tile (the issue threads wait for qi_staged before their first product). Longer ranges:
  // every worker thread, once, after this group decoded its first page (its decode needs no QI and
  // overlaps the QI finishers; the groups' second pages of a held first fill land while the records
  // arrive, so a tile staged after those pages would wait for them). Short ranges: worker groups 2
  // and 3 first, while groups 0 and 1 decode (stage_qi_fold; see qi_fold_range).
  const bool fold = qi_fold_range(w);
  bool staged = fold;
  auto stage = [&]() {
    stage_qi_records<kDiag>(p, dl, scratch, w, tag, tid);
    if (tid == 0)
      mbar_arrive(qi_staged);
    staged = true;
  };
  if (fold && group >= kGroups / 2)
    stage_qi_fold<kDiag>(p, dl, scratch, w, epoch, positions, tid - kQiFoldThreads, qi_staged);
  for (int k = group; k < npages; k += kGroups, ++count) {
    const int b = k % kKiBufs;
    const uint32_t buf = ki.buffer(b);
    mbar_wait<kDiag>(p, dl, 0x31bu, ki.full_bar(b), uint32_t(k / kKiBufs) & 1u);
    const uint32_t k2 = count & 1u;
    decode_page(buf, gtid, operand + 32u * k2);
    tc_fence_before();
    __syncwarp();
    if (lane == 0)
      mbar_arrive(dq_ready + bars + 8u * k2);
    if (count == 0u && !staged)
      stage();
    if (count > 0) {
      const uint32_t n = count - 1u, kp = n & 1u;
      mbar_wait<kDiag>(p, dl, 0x730u + uint32_t(group), mma_done + bars + 8u * kp, (n >> 1) & 1u);
      tc_fence_after();
      reduce_page(p, scratch, acc + uint32_t(L::kCols) * kp, group, gw, lane, gtid, prev_request,
                  prev_page, kp, tag);
    }
    seg = score_seg_of(w, k, seg);
    prev_page = w.seg[seg].first + (k - w.seg[seg].local);
    prev_request = w.seg[seg].request;
  }
  if (!staged)
    stage();
  if (count > 0) {
    const uint32_t n = count - 1u, kp = n & 1u;
    mbar_wait<kDiag>(p, dl, 0x730u + uint32_t(group), mma_done + bars + 8u * kp, (n >> 1) & 1u);
    tc_fence_after();
    reduce_page(p, scratch, acc + uint32_t(L::kCols) * kp, group, gw, lane, gtid, prev_request,
                prev_page, kp, tag);
  }
}

// reduce_page for a CP4 page (32 columns: head c / 8, row c % 8), with its 32 combining threads
// (the group's maxima of the four warps -> the 32 score records) on the group's warp
// kCp4CombineWarp: warps 0 / 1 of every group share their schedulers with the issue and refill
// threads (worker warp w runs on scheduler w % 4, as MMA warp 16 and producer warp 17 on schedulers
// 0 / 1), and the group's next page waits for its slowest warp (dq_ready). rec: the combining
// thread's record (column c = gtid % 32: head c / 8, row c % 8). The maxima of reduce_page's
// redux.sync.max.f32 (max.f32: +0 > -0, NaN ignored; the four warps' values in the same order).
constexpr int kCp4CombineWarp = kGroupWarps - 1;
__device__ __forceinline__ void reduce_page_cp4(uint8_t *scratch, uint32_t acc, int group, int gw,
                                                int lane, uint32_t buf, uint32_t tag,
                                                uint8_t *rec) {
  constexpr int kCols = int(kScoreMaximaCols);
  static_assert(kCols == 32, "the CP4 page maxima: 32 columns per warp");
  float *const set = reinterpret_cast<float *>(scratch + kScoreMaxima) +
                     (int(buf) * kGroups + group) * kGroupWarps * kCols;
  // The warp's 32 column maxima without 32 warp reductions (redux.sync per column would bound the
  // CP4 SCORE loop): the quadrant's 32 keys as two 16-lane loads (tmem_ld16x256b_x4_pair: thread t
  // holds keys t / 4 + {0, 8, 16, 24} of columns 8 i + 2 (t % 4) + e), their maxima in the thread,
  // then three halving exchange steps over lane bits 4, 3, 2: thread t ends with the maximum over
  // the 32 keys of column 8 (t1 / 2) + 2 t0 + t1 % 2 (t0 = t % 4, t1 = t / 4), one shared-memory
  // store each.
  uint32_t va[16], vb[16];
  tmem_ld16x256b_x4_pair(acc, va, vb);
  float w[8];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int e = 0; e < 2; ++e)
      w[2 * i + e] =
          fmaxf(fmaxf(__uint_as_float(va[4 * i + e]), __uint_as_float(va[4 * i + 2 + e])),
                fmaxf(__uint_as_float(vb[4 * i + e]), __uint_as_float(vb[4 * i + 2 + e])));
  const bool h4 = (lane & 16) != 0, h3 = (lane & 8) != 0, h2 = (lane & 4) != 0;
  float u[4];
#pragma unroll
  for (int j = 0; j < 4; ++j)
    u[j] = fmaxf(h4 ? w[j + 4] : w[j], __shfl_xor_sync(0xffffffffu, h4 ? w[j] : w[j + 4], 16));
  float x[2];
#pragma unroll
  for (int j = 0; j < 2; ++j)
    x[j] = fmaxf(h3 ? u[j + 2] : u[j], __shfl_xor_sync(0xffffffffu, h3 ? u[j] : u[j + 2], 8));
  const float y = fmaxf(h2 ? x[1] : x[0], __shfl_xor_sync(0xffffffffu, h2 ? x[0] : x[1], 4));
  const int t0 = lane & 3, t1 = lane >> 2;
  set[gw * kCols + 8 * (t1 >> 1) + 2 * t0 + (t1 & 1)] = y;
  tc_fence_before();
  group_sync(group);
  if (gw == kCp4CombineWarp) {
    const float m = fmaxf(fmaxf(set[lane], set[kCols + lane]),
                          fmaxf(set[2 * kCols + lane], set[3 * kCols + lane]));
    st_rec64_hint(rec, __float_as_uint(m), tag, l2_evict_last());
  }
}

// The CP4 range (one segment) and the head-sharded ranges run separate copies of the group loop
// (CP4's out of line). The CP4 copy (score_group_impl's loop, specialized to one CP4 segment)
// releases each KI buffer from its decode (decode_page_release).
template <bool kDiag>
__device__ __noinline__ void
score_group_cp4(const Params &p, const Deadline<kDiag> dl, const KiRing ki, uint8_t *scratch,
                uint32_t tmem, const ScoreWork &w, uint32_t dq_ready, uint32_t mma_done,
                uint32_t qi_staged, uint32_t tag, uint64_t px_epoch, int group, int gw, int lane) {
  const int gtid = gw * 32 + lane, tid = group * (kGroupWarps * 32) + gtid;
  const uint32_t quadrant = uint32_t(32 * gw) << 16;
  using L = ScoreTmem<true>;
  const uint32_t operand = tmem + L::kA + uint32_t(64 * group) + quadrant;
  const uint32_t acc = tmem + L::kAcc + uint32_t(2 * L::kCols * group) + quadrant;
  const uint32_t bars = 8u * uint32_t(2 * group);
  const int npages = w.pages;
  uint32_t count = 0u;
  int prev_page = 0;
  bool staged = false;
  // (This thread's four-head QI record address, its Params loads issued now.)
  const uint8_t *const qi_src = cp4_qi_src(p, w.seg[0].request, px_epoch, tid);
  auto stage = [&]() {
    stage_qi_cp4_body<kDiag>(p, dl, scratch, px_epoch, tid, qi_src);
    if (tid == 0)
      mbar_arrive(qi_staged);
    staged = true;
  };
  // The combining threads' (warp kCp4CombineWarp of the group: column lane) score record of local
  // page 0 of the request (row 8 request + lane % 8, head lane / 8); page `page`'s lies `page`
  // records further. The range is one segment at range offset 0, so page k is local page first + k.
  uint8_t *const cp4_rec0 =
      score_rec(p, kRows * w.seg[0].request + (lane & (kRows - 1)), (lane / kRows) * kCp4HeadPages);
  const int cp4_first = w.seg[0].first;
  const bool stage_first = kBatch >= 6 && npages > kKiBufs;
  for (int k = group; k < npages; k += kGroups, ++count) {
    // (At the latest after the group's first decode: at all-long calls the four ranks' records land
    // before the groups' second pages, so a tile staged after those pages would wait for them.)
    if (!staged && (stage_first || count > 0u))
      stage();
    const int b = k % kKiBufs;
    const uint32_t buf = ki.buffer(b);
    mbar_wait<kDiag>(p, dl, 0x31bu, ki.full_bar(b), uint32_t(k / kKiBufs) & 1u);
    const uint32_t k2 = count & 1u;
    decode_page_release(buf, gtid, operand + 32u * k2, ki.empty_bar(b),
                        lane); // (the refill thread may overwrite the buffer)
    tc_fence_before();
    __syncwarp();
    if (lane == 0)
      mbar_arrive(dq_ready + bars + 8u * k2);
    if (count > 0) {
      const uint32_t n = count - 1u, kp = n & 1u;
      mbar_wait<kDiag>(p, dl, 0x730u + uint32_t(group), mma_done + bars + 8u * kp, (n >> 1) & 1u);
      tc_fence_after();
      reduce_page_cp4(scratch, acc + uint32_t(L::kCols) * kp, group, gw, lane, kp, tag,
                      cp4_rec0 + size_t(prev_page) * 8);
    }
    prev_page = cp4_first + k;
  }
  if (!staged)
    stage();
  if (count > 0) {
    const uint32_t n = count - 1u, kp = n & 1u;
    mbar_wait<kDiag>(p, dl, 0x730u + uint32_t(group), mma_done + bars + 8u * kp, (n >> 1) & 1u);
    tc_fence_after();
    reduce_page_cp4(scratch, acc + uint32_t(L::kCols) * kp, group, gw, lane, kp, tag,
                    cp4_rec0 + size_t(prev_page) * 8);
  }
}
template <bool kDiag>
__device__ __forceinline__ void
score_group(const Params &p, const Deadline<kDiag> &dl, const KiRing &ki, uint8_t *scratch,
            uint32_t tmem, const ScoreWork &w, uint32_t dq_ready, uint32_t mma_done,
            uint32_t qi_staged, uint32_t tag, uint64_t px_epoch, uint64_t epoch,
            const int64_t *positions, int group, int gw, int lane) {
  if (w.pages == 0)
    return;
  if (w.cp4) {
    score_group_cp4<kDiag>(p, dl, ki, scratch, tmem, w, dq_ready, mma_done, qi_staged, tag,
                           px_epoch, group, gw, lane);
    return;
  }
  score_group_impl<kDiag>(p, dl, ki, scratch, tmem, w, dq_ready, mma_done, qi_staged, tag, epoch,
                          positions, group, gw, lane);
}

// ---- TOPK ---------------------------------------------------------------------------
// A K / V page (data and scales) into L2: a hint ahead of the TMA / bulk copies of ATTN.
__device__ __forceinline__ void prefetch_kv_page(const Params &p, int physical) {
  prefetch_l2(p.k_data + int64_t(physical) * p.k_data_stride, kPageDataBytes);
  prefetch_l2(p.k_scale + int64_t(physical) * p.k_scale_stride, kPageScaleBytes);
  prefetch_l2(p.v_data + int64_t(physical) * p.v_data_stride, kPageDataBytes);
  prefetch_l2(p.v_scale + int64_t(physical) * p.v_scale_stride, kPageScaleBytes);
}
// r: physical row of the request (0..7); kv: that request's length.
__device__ __forceinline__ int valid_tokens(int kv, int r, int logical) {
  const int last = kv - kRows + r; // position of this row
  const int local = last / kPage;
  return logical == local ? last + 1 - local * kPage : kPage;
}
constexpr uint32_t kTopkScratch = 0;                            // topk::Scratch
constexpr uint32_t kIds = kTopkScratch + sizeof(topk::Scratch); // int [16]
constexpr uint32_t kCp4Ids = kIds + 64; // CP4 rows: int [16], a fallback selection's local pages
constexpr uint32_t kCp4Keys =
    (kCp4Ids + 64 + 15) / 16 * 16; // u64 [2][16] the two local lists' keys, int [2] flags
constexpr uint32_t kCp4End = kCp4Keys + 256 + 16;
static_assert(kCp4End <= kQiTile, "TopK scratch fits before the SCORE scratch");
// The row's page-table entries (logical -> physical, int [visible pages]), copied when the TOPK
// CTA's SCORE starts (topk_table_copy): after the KI side buffers and below SCORE's scratch, a
// region SCORE leaves untouched, so the copy lands during the CTA's SCORE instead of on TOPK's
// path. Read by topk_row before the item list and the Q tile. Entry i lies at kTopkTable +
// table_shift(table) + 4 i (the shift puts the table's first 16-byte-aligned entry on a 16-byte
// boundary of shared memory, for the bulk copy).
constexpr uint32_t kTopkTable = 18432;
static_assert(kIds + 64 <= kTopkTable && kTopkTable >= kKiSideEnd &&
                  kTopkTable + kMaxPages * 4 + 16 <= kQiTile,
              "the TopK page table lies between the KI side buffers and SCORE's scratch");
__device__ __forceinline__ int
table_head(const int *table) { // entries before the first 16-byte-aligned one
  return int((4u - ((uint32_t(reinterpret_cast<uintptr_t>(table)) >> 2) & 3u)) & 3u);
}
__device__ __forceinline__ uint32_t table_shift(const int *table) {
  return (16u - 4u * uint32_t(table_head(table))) & 15u;
}
// One thread: the row's visible page-table entries into shared memory without per-thread copies (at
// long rows the 512 threads' 4-byte cp.async, up to 16 each, fill the SM's miss queue for
// microseconds and every shared-memory access of the selection waits behind them): the
// 16-byte-aligned middle as one bulk copy (TMA engine, completes on bar), at most three 4-byte
// cp.async at each end (waited by the issuing thread's cp.async.wait_all in select, before its last
// worker barrier). Exactly the bytes of entries 0 .. visible - 1 are read.
__device__ __forceinline__ void copy_row_table(const int *table, int visible, uint32_t base,
                                               uint32_t bar) {
  const int head = min(table_head(table), visible);
  const int body = (visible - head) / 4 * 4;
  for (int i = 0; i < head; ++i)
    cp_async_4(base + 4u * uint32_t(i), table + i);
  // The region held the CTA's SCORE buffers (generic-proxy reads, ordered by the worker barrier
  // before TOPK) before the async proxy writes it.
  fence_proxy_async_shared();
  mbar_arrive_expect_tx(bar, 4u * uint32_t(body));
  if (body > 0)
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::
            "r"(base + 4u * uint32_t(head)),
        "l"(table + head), "r"(4u * uint32_t(body)), "r"(bar)
        : "memory");
  for (int i = head + body; i < visible; ++i)
    cp_async_4(base + 4u * uint32_t(i), table + i);
  cp_async_commit();
}
__device__ __forceinline__ const int *topk_table(const Params &p, int row) {
  return p.kv_indices + p.kv_table_stride * (row / kRows);
}
// Rows with more visible pages than this copy their page table with one bulk copy (copy_row_table);
// shorter rows with per-thread 4-byte cp.async (at most two per worker thread). The bulk copy needs
// a proxy fence on its issuing thread (MEMBAR: it waits for that thread's outstanding global
// stores, a head finisher's records), and a short call's TOPK follows its SCORE start at once (no
// SCORE pages at 2K): the fence and the copy sat on TOPK's path there.
constexpr int kBulkTablePages = kLongRowPages;
__device__ __forceinline__ bool bulk_table(int visible) { return visible > kBulkTablePages; }
// The worker threads of a TOPK CTA, when its SCORE starts (the PROJ / finisher scratch is free):
// the TOPK row's page table into kTopkTable (topk_row waits for the bulk copy on bar, select for
// the cp.async before its last worker barrier). lean_call (a row of a head-sharded request): the
// lean rows (topk::lean_table) load their entries in select_lean64, no copy.
__device__ __forceinline__ void topk_table_copy(const Params &p, uint8_t *scratch, int row,
                                                const int (&kvs)[kBatch], uint32_t bar, int tid,
                                                bool lean_call = false) {
  const int *table = topk_table(p, row);
  const int visible = visible_pages(kvs[row / kRows], row % kRows);
  const uint32_t base = smem_u32(scratch + kTopkTable) + table_shift(table);
  if (bulk_table(visible)) {
    if (tid == 0)
      copy_row_table(table, visible, base, bar);
  } else if (lean_call && topk::lean_table(visible)) {
    // (select_lean64 loads the row's entries itself, with the score records.)
  } else {
    for (int i = tid; i < visible; i += kWorkerThreads)
      cp_async_4(base + 4u * uint32_t(i), table + i);
    cp_async_commit();
  }
}
// The two local selections of a CP4 row at once: worker warps 8 t .. 8 t + 7 (team t, named barrier
// 11 + t, 256 threads) select head 2 k + t over its m <= kCp4HeadPages local pages (8 per thread).
// The threshold pass of topk::select_threshold on eight warps: every warp with page-holding lanes
// holds two values >= its second-largest lane maximum, so the smallest of the eight such values, T,
// has at least 16 pages >= it and the top 15 among them; the pages >= T get exact keys (ordered
// score, ~local page: the order of the selection), ranked by counting. Writes the selected keys at
// out[16 t + rank] (rank < 15; 0 = none); returns false on a team whose candidates exceed its 256
// key slots (the caller then runs topk::select for that head).
struct alignas(16) Cp4Scratch {
  uint64_t exact[2][256];
  uint32_t second[kWorkerWarps];
  uint32_t holders[kWorkerWarps];
  uint32_t total[2];
};
static_assert(sizeof(Cp4Scratch) <= sizeof(topk::Scratch),
              "the CP4 team scratch overlays the TopK scratch");
__device__ __forceinline__ void team_sync(int t) {
  asm volatile("bar.sync %0, %1;" ::"r"(11 + t), "n"(kWorkerThreads / 2) : "memory");
}
// dst: the owner's candidate slots of this team's head (slot j at dst + 16 j; src_base: the logical
// page of this rank's local page 0); a ranked list is sent at once by the team (its own barrier,
// then one record per slot from its first 16 threads), without waiting for the other team.
constexpr int kCp4TeamPages4 = 4 * (kWorkerThreads / 2); // 1024
// W: records per team thread (pages ttid + 256 i, i < W): 8 for every CP4 row (2048 local pages per
// head at most), 4 at six and eight requests for rows of at most kCp4TeamPages4 local pages (the
// 384K .. 512K classes), whose upper four records per thread would all be NaN stand-ins: the same
// lane maxima (max.f32 ignores NaN), threshold, candidates and ranks - the same lists - from half
// the polls and conversions.
template <int W = kCp4HeadPages / (kWorkerThreads / 2)>
__device__ __noinline__ bool cp4_team_select(const uint8_t *recs, uint32_t tag, int m,
                                             Cp4Scratch &sc, uint64_t *out, uint8_t *dst,
                                             uint32_t src_base, uint64_t px_epoch) {
  static_assert(W * (kWorkerThreads / 2) <= kCp4HeadPages,
                "a team covers at most a head's records");
  constexpr int kTeam = kWorkerThreads / 2;
  const int tid = int(threadIdx.x), t = tid / kTeam, ttid = tid % kTeam, warp = tid >> 5,
            lane = tid & 31;
  const float kNegInf = __int_as_float(int(0xff800000u));
  // Every record polled at once (as topk::load_scores; pages >= m are not ranked: NaN, never a
  // candidate).
  uint2 r[W];
  const uint64_t policy = l2_evict_last();
#pragma unroll
  for (int i = 0; i < W; ++i) {
    const int page = ttid + i * kTeam;
    r[i] =
        page < m ? ld_rec64_hint(recs + size_t(page) * 8, policy) : make_uint2(topk::kNoScore, tag);
  }
  uint32_t pending = 0u;
#pragma unroll
  for (int i = 0; i < W; ++i)
    if (r[i].y != tag)
      pending |= 1u << i;
  while (__any_sync(0xffffffffu,
                    pending != 0u)) { // (warp-uniform: polls until every lane has its records)
    // (Full rate: the team waits for the long request's last SCORE pages, which are this call's
    // critical path.)
#pragma unroll
    for (int i = 0; i < W; ++i)
      if (pending & (1u << i))
        r[i] = ld_rec64_hint(recs + size_t(ttid + i * kTeam) * 8, policy);
#pragma unroll
    for (int i = 0; i < W; ++i)
      if ((pending & (1u << i)) && r[i].y == tag)
        pending &= ~(1u << i);
  }
  float mx = kNegInf;
#pragma unroll
  for (int i = 0; i < W; ++i)
    mx = fmaxf(mx, __uint_as_float(r[i].x));
  const bool has = ttid < m;
  const uint32_t holders = __ballot_sync(0xffffffffu, has);
  const float first = topk::redux_max_f32(has ? mx : kNegInf);
  const uint32_t tied = __ballot_sync(0xffffffffu, has && mx == first);
  const float below = topk::redux_max_f32((has && mx != first) ? mx : kNegInf);
  const float second = __popc(tied) >= 2 ? first : below;
  if (lane == 0) {
    sc.second[warp] = __float_as_uint(second);
    sc.holders[warp] = __popc(holders) >= 2 ? 1u : 0u;
  }
  if (ttid == 0)
    sc.total[t] = 0u;
  if (ttid < 16)
    out[16 * t + ttid] = 0ull;
  team_sync(t);
  // T: the smallest of the team's eight warp values when all eight warps qualify, else every ranked
  // page.
  const int w8 = 8 * t + (lane & 7);
  const float mine = sc.holders[w8] != 0u ? __uint_as_float(sc.second[w8]) : kNegInf;
  const int qualified = __popc(__ballot_sync(0xffffffffu, lane < 8 && sc.holders[w8] != 0u));
  float threshold = mine;
#pragma unroll
  for (int o = 1; o < 8; o <<= 1)
    threshold = fminf(threshold, __shfl_xor_sync(0xffffffffu, threshold, o));
  if (qualified < 8)
    threshold = kNegInf;
  uint32_t pass = 0u;
#pragma unroll
  for (int i = 0; i < W; ++i)
    pass |= (__uint_as_float(r[i].x) >= threshold ? 1u : 0u) << i;
  if (pass != 0u) {
    uint32_t pos = atomicAdd(&sc.total[t], uint32_t(__popc(pass)));
#pragma unroll 1
    for (uint32_t mk = pass; mk != 0u; mk &= mk - 1u) {
      const int i = __ffs(int(mk)) - 1;
      float x = 0.f;
#pragma unroll
      for (int j = 0; j < W; ++j)
        x = j == i ? __uint_as_float(r[j].x) : x;
      if (pos < uint32_t(kTeam))
        sc.exact[t][pos] =
            (uint64_t(topk::rt::ordered_score(x)) << 32) | uint64_t(~uint32_t(ttid + i * kTeam));
      ++pos;
    }
  }
  team_sync(t);
  const int total = int(sc.total[t]);
  if (total > kTeam)
    return false; // team-uniform
  // The list to its owner straight from the ranking threads: the thread that ranks a key 0 .. 14
  // stores that slot's record, team thread 0 the invalid slot 15 (no team barrier before the
  // cross-rank sends). The keys are unique, so ranks 0 .. min(total, 15) - 1 are each taken by
  // exactly one key; with fewer than 15 candidates (NaN scores never pass the threshold test) team
  // thread s < 15 sends the free slot s >= total as the invalid record (key 0: below every valid
  // key, never selected), so every one of the 16 slots is sent in every call and the owner's wait
  // always completes.
  auto send = [&](int slot, uint64_t key) {
    const uint32_t logical = key != 0ull ? src_base + ~uint32_t(key)
                                         : 0xffffffffu; // (local page ~key of this rank's quarter)
    cp4::st_ll(dst + 16 * slot, (key >> 32) | (uint64_t(logical) << 32), px_epoch);
  };
  if (ttid == 0)
    send(15, 0ull);
  if (ttid >= total && ttid < 15)
    send(ttid, 0ull);
  if (total <= kTeam / 4) {
    const int c = ttid >> 2, q = ttid & 3;
    if ((ttid & ~31) < 4 * total) { // warp-uniform
      const uint64_t key = c < total ? sc.exact[t][c] : 0ull;
      int rank = 0;
#pragma unroll 4
      for (int j = q; j < total; j += 4)
        rank += sc.exact[t][j] > key ? 1 : 0;
      rank += __shfl_xor_sync(0xffffffffu, rank, 1);
      rank += __shfl_xor_sync(0xffffffffu, rank, 2);
      if (c < total && q == 0 && rank < 15) {
        out[16 * t + rank] = key;
        send(rank, key);
      }
    }
  } else if (ttid < total) {
    const uint64_t key = sc.exact[t][ttid];
    int rank = 0;
#pragma unroll 4
    for (int j = 0; j < total; ++j)
      rank += sc.exact[t][j] > key ? 1 : 0;
    if (rank < 15) {
      out[16 * t + rank] = key;
      send(rank, key);
    }
  }
  return true;
}

static_assert(kCp4MinPages + 1 > kBulkTablePages,
              "a CP4 row's page table always takes the bulk copy (table_bar)");
constexpr bool kCp4KvPrefetch = kBatch == 8;
constexpr int kCp4Ptrs =
    kCp4KvPrefetch ? 6
                   : 5; // ([5]: this CTA's SCORE range is a long CP4 range, cp4_kv_prefetch's gate)
constexpr int kCp4KvPrefetchWarp = kWorkerWarps - 1;
constexpr int kCp4KvPrefetchSlots = 5;
template <bool kDiag>
__device__ __noinline__ void
cp4_kv_prefetch(const Params &p, const Deadline<kDiag> dl, int row, int n, const uint8_t *own,
                uint64_t px_epoch, uint32_t table_bar, uint32_t table_base, uint32_t table0) {
  const int lane = int(threadIdx.x) & 31, k = int(blockIdx.x) & 1;
  // Lane l watches slot 2 (l % 8) + k of list l / 8 (source rank).
  const int list = lane >> 3, slot = 2 * (lane & 7) + k;
  bool pending = slot < kCp4KvPrefetchSlots;
  const uint32_t mine = __ballot_sync(0xffffffffu, pending);
  const uint8_t *const a = own + cp4::cand_offset(px_epoch, row, list, slot);
  // The bulk part of the row's page table: entries head .. head + body - 1 (score::copy_row_table;
  // table_shift's inverse).
  const int head = int(((16u - (table_base - table0)) & 15u) >> 2), body = (n + 1 - head) / 4 * 4;
  const CUtensorMap *const tm_k = &p.tm_k;
  uint8_t *const k_scale = p.k_scale;
  uint8_t *const v_data = p.v_data;
  uint8_t *const v_scale = p.v_scale;
  const int64_t ks_stride = p.k_scale_stride, vd_stride = p.v_data_stride,
                vs_stride = p.v_scale_stride;
  for (;;) {
    bool fresh = false;
    uint64_t v = 0ull;
    if (pending) {
      uint64_t e;
      v = cp4::ld_ll(a, e);
      if (e == px_epoch) {
        pending = false;
        fresh = true;
      }
    }
    const uint32_t open = __ballot_sync(0xffffffffu, pending);
    int landed = 0; // lists whose watched records all landed
#pragma unroll
    for (int i = 0; i < kWorld; ++i)
      landed += ((mine >> (8 * i)) & 0xffu) != 0u && ((open >> (8 * i)) & 0xffu) == 0u ? 1 : 0;
    if (landed == kWorld)
      break; // (the last list landed: the publish follows at once)
    if (fresh) {
      const uint32_t logical = uint32_t(v >> 32);
      if (logical != 0xffffffffu && int(logical) >= head && int(logical) < head + body &&
          mbar_test(table_bar, 0u)) {
        const int physical = int(lds_u32(table_base + 4u * logical));
        tma_prefetch_3d(tm_k, 0, 0, physical);
        prefetch_l2(k_scale + int64_t(physical) * ks_stride, kPageScaleBytes);
        prefetch_l2(v_data + int64_t(physical) * vd_stride, kPageDataBytes);
        prefetch_l2(v_scale + int64_t(physical) * vs_stride, kPageScaleBytes);
      }
    }
    if (landed >= kWorld - 1)
      break;
    dl.check(p, 0x638u, uint64_t(open), uint64_t(mine));
  }
}
#if MEGA_ATTENTION_BATCH != 8
// Three to seven requests: the cp4_select below, with the warm-up runs of the four lists' ranking
// and of the publish. Eight requests take the cp4_select of the #else branch, whose ranking has no
// warm-up pass (its publish keeps one, worker warp kWarmWarp) and whose last worker warp, on a long
// CP4 range, prefetches the K / V pages of the four lists' leading candidates as their records land
// (cp4_kv_prefetch, kCp4KvPrefetch). The CP4 publish's arrival and global store, each one
// predicated instruction (see cp4_select's warm-up run).
__device__ __forceinline__ void mbar_arrive_if(uint32_t pred, uint32_t bar) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.u32 p, %0, 0;\n\t@p mbarrier.arrive.shared::cta.b64 "
               "_, [%1];\n\t}" ::"r"(pred),
               "r"(bar)
               : "memory");
}
__device__ __forceinline__ void st_global_if(uint32_t pred, int *a, int v) {
  asm volatile(
      "{\n\t.reg .pred p;\n\tsetp.ne.u32 p, %0, 0;\n\t@p st.global.u32 [%1], %2;\n\t}" ::"r"(pred),
      "l"(a), "r"(v)
      : "memory");
}
// A 64-bit word of shared memory (the kernel's shared copies of parameter values).
__device__ __forceinline__ uint64_t lds_word64(uint32_t a) {
  const uint2 v = lds_64(a);
  return uint64_t(v.x) | (uint64_t(v.y) << 32);
}
// A CP4 row (all 512 worker threads of a row-pair CTA, rank k = cta % 2 of the pair): the exact
// local top-15 of this rank's pages (logical cp4_local_base + i) for index heads 2 k and 2 k + 1
// (the TopK selection over the CP4 score records [head][local page]), each list sent to its head's
// owner as 16 LL records {score, logical page; epoch} (one invalid, page 0xffffffff); then the four
// ranks' lists of this rank's head (64 slots, 60 valid) ranked by the exact key (ordered score,
// lower page first: the order of the selection) into the 15 history pages, plus the local page,
// ascending at ids. The global top-15 is in the union of the local top-15 lists: the result is the
// head-sharded one. The selection is published from here (topk_row's publish, done as soon as the
// row's 16 slots are sorted: the ATTN copies follow topk_done): table_bar / table_base (the row's
// page table in shared memory: topk_table_copy's bulk part on table_bar, its edges by thread 0's
// cp.async), phys_out / ids_out / done_bar (the selection's physical and logical pages, one
// done_bar arrival per slot) and kvbi (the row's kv_block_indexes when this CTA writes them, else
// null: passed in, a parameter read here is a generic load, on the publish's path when cold). ptrs:
// the shared-memory address of the kCp4Ptrs words the MMA warp sets before work_ready (the row's
// score records, the peer-exchange payloads of ranks 2 k, 2 k + 1 and of this rank, p.tp_rank), for
// the same reason.
template <bool kDiag>
__device__ __noinline__ void
cp4_select(const Params &p, const Deadline<kDiag> dl, uint8_t *scratch, int row, int visible,
           int nq, uint32_t tag, uint64_t px_epoch, uint32_t ptrs, uint32_t table_bar,
           uint32_t table_base, int *phys_out, int *ids_out, uint32_t done_bar, int *kvbi) {
  const int tid = int(threadIdx.x);
  int *const ids = reinterpret_cast<int *>(scratch + kIds);
  float *const raw = reinterpret_cast<float *>(scratch - kRingBytes);
  auto &ts = *reinterpret_cast<topk::Scratch *>(scratch + kTopkScratch);
  const int n = visible - 1; // the row's history pages
  const int k = int(blockIdx.x) & 1;
  const uint8_t *const recs = reinterpret_cast<const uint8_t *>(lds_word64(ptrs));
  uint8_t *const peer0 = reinterpret_cast<uint8_t *>(lds_word64(ptrs + 8u));
  uint8_t *const peer1 = reinterpret_cast<uint8_t *>(lds_word64(ptrs + 16u));
  const uint8_t *const own = reinterpret_cast<const uint8_t *>(lds_word64(ptrs + 24u));
  const int rank = int(lds_word64(ptrs + 32u));
  // The quarters are the request's, the same for every row: SCORE split the request's nq =
  // history_pages(kv) pages (local page i of this rank = logical cp4_local_base(nq, rank) + i, its
  // record at index i). A row whose position lies before the request's last page boundary sees n =
  // nq - 1 history pages: it takes this rank's local pages below n only (the last non-empty quarter
  // loses its last page, the row's current page). Never derive the mapping from n: for kv mod 128
  // in 1 .. 7 and nq mod 4 != 0 the per-row base is one page off for the ranks above (nq - 1)
  // mod 4.
  const int lbase = cp4_local_base(
      nq, rank); // the logical page of this rank's local page 0 (contiguous quarters)
  const int m = max(0, min(cp4_local_pages(nq, rank), n - lbase));
  uint64_t *const lkeys =
      reinterpret_cast<uint64_t *>(scratch + kCp4Keys); // [2 heads][16] local keys, 0 = none
  volatile int *const team_ok = reinterpret_cast<volatile int *>(scratch + kCp4Keys + 256);
  // Both heads at once (cp4_team_select); a head whose threshold pass overflows its key slots takes
  // the full selection.
  const int team = tid / (kWorkerThreads / 2);
  // (Six requests, rows of at most kCp4TeamPages4 local pages: the four-record instance,
  // CTA-uniform. Three, four, five and seven requests keep the one instance: a second one shifts
  // their code layout.)
  bool ok;
  if constexpr (kBatch == 6) {
    ok = m <= kCp4TeamPages4
             ? cp4_team_select<4>(recs + size_t(2 * k + team) * kCp4HeadPages * 8, tag, m,
                                  *reinterpret_cast<Cp4Scratch *>(scratch + kTopkScratch), lkeys,
                                  (team ? peer1 : peer0) + cp4::cand_offset(px_epoch, row, rank, 0),
                                  uint32_t(lbase), px_epoch)
             : cp4_team_select(recs + size_t(2 * k + team) * kCp4HeadPages * 8, tag, m,
                               *reinterpret_cast<Cp4Scratch *>(scratch + kTopkScratch), lkeys,
                               (team ? peer1 : peer0) + cp4::cand_offset(px_epoch, row, rank, 0),
                               uint32_t(lbase), px_epoch);
  } else {
    ok = cp4_team_select(recs + size_t(2 * k + team) * kCp4HeadPages * 8, tag, m,
                         *reinterpret_cast<Cp4Scratch *>(scratch + kTopkScratch), lkeys,
                         (team ? peer1 : peer0) + cp4::cand_offset(px_epoch, row, rank, 0),
                         uint32_t(lbase), px_epoch);
  }
  if ((tid & (kWorkerThreads / 2 - 1)) == 0)
    team_ok[tid / (kWorkerThreads / 2)] = ok ? 1 : 0;
  worker_sync();
#pragma unroll 1
  for (int hh = 0; hh < 2; ++hh) {
    if (team_ok[hh] != 0)
      continue; // CTA-uniform
    int *const lids = reinterpret_cast<int *>(scratch + kCp4Ids);
    const uint8_t *hrecs = recs + size_t(2 * k + hh) * kCp4HeadPages * 8;
    topk::select(hrecs, tag, true, m + 1, ts, lids,
                 raw); // (ends with a worker barrier; m: the stand-in page)
    if (tid < 16) {
      const int i = lids[tid];
      lkeys[16 * hh + tid] = i >= 0 && i < m ? (uint64_t(topk::rt::ordered_score(__uint_as_float(
                                                    ld_rec64(hrecs + size_t(i) * 8).x)))
                                                << 32) |
                                                   uint64_t(~uint32_t(i))
                                             : 0ull;
    }
    worker_sync();
    if (tid < 16) {
      // A fallback head's list (the teams sent theirs from cp4_team_select): record {ordered score,
      // logical page; epoch}.
      const uint64_t key = lkeys[16 * hh + tid];
      const uint32_t logical = key != 0ull ? uint32_t(lbase) + ~uint32_t(key) : 0xffffffffu;
      cp4::st_ll((hh ? peer1 : peer0) + cp4::cand_offset(px_epoch, row, rank, tid),
                 (key >> 32) | (uint64_t(logical) << 32), px_epoch);
    }
  }
  // The four ranks' lists of this rank's head (64 slots, 60 valid), on worker warps 0 .. 7 (team 0,
  // named barrier 13): one record per thread of its warps 0 and 1, then all eight rank them by the
  // exact key (four lanes per key, each against a quarter of the 64) and its first warp orders the
  // 15 selected pages and the local page and publishes them. Worker warps 8 .. 15 (team 1, idle
  // since its local selection, named barrier 14) run the same instructions at the same time as a
  // warm-up pass on synthetic keys (slot j: a hash score and page j < n; no record or page-table
  // load, no poll, every store into team 1's own slots - its key region of the team pass,
  // Cp4Scratch::exact[1], free after the teams' selections - and its arrival and global store
  // predicated off): code run once per call is cold in the instruction caches after the wait that
  // precedes it, and team 0, whose warps 0 and 1 poll the peers' lists meanwhile, then finds the
  // ranking and the publish warm.
  constexpr int kSlots = kWorld * cp4::kListSlots; // 64
  constexpr int kRankers = 4 * kSlots;             // 256: one team
  static_assert(kSlots == 64 && 2 * kRankers == kWorkerThreads,
                "each team of eight warps ranks the four lists");
  static_assert(__builtin_offsetof(Cp4Scratch, exact) == 0 &&
                    __builtin_offsetof(topk::Scratch, exact) == 0 && 768 <= 256 * 8 &&
                    __builtin_offsetof(topk::Scratch, selected) >= 512 * 8 && kSlots * 8 <= 256 * 8,
                "team 1's warm-up slots [2048, 2816) lie in Cp4Scratch::exact[1], apart from team "
                "0's keys and ts.selected");
  {
    const int t = tid / kRankers, ttid = tid % kRankers;
    uint32_t real; // team 0 (opaque: one copy of the code for both teams)
    asm volatile("mov.u32 %0, %1;" : "=r"(real) : "r"(uint32_t(t == 0)));
    uint8_t *const warm =
        scratch + kTopkScratch + sizeof(uint64_t) * 256; // Cp4Scratch::exact[1]: 768 bytes used
    uint64_t *const keys =
        real != 0u ? ts.exact
                   : reinterpret_cast<uint64_t *>(warm); // (team 0: the team pass's key slots)
    int *const sel = real != 0u ? ts.selected : reinterpret_cast<int *>(warm + 512);
    const uint32_t bar = 13u + uint32_t(t);
    if (ttid < kSlots) {
      uint64_t key;
      if (real != 0u) {
        const uint8_t *a =
            own + cp4::cand_offset(px_epoch, row, ttid / cp4::kListSlots, ttid % cp4::kListSlots);
        uint64_t e;
        uint64_t v = cp4::ld_ll(a, e);
        while (__any_sync(0xffffffffu,
                          e != px_epoch)) { // (warp-uniform: polls until every lane has its record)
          dl.check(p, 0x630u + uint32_t(ttid / cp4::kListSlots), e, px_epoch);
          if (e != px_epoch)
            v = cp4::ld_ll(a, e);
        }
        const uint32_t logical = uint32_t(v >> 32);
        key = logical != 0xffffffffu ? (v << 32) | uint64_t(~logical)
                                     : 0ull; // valid keys are never 0
      } else {
        key = (uint64_t(0x80000000u | ((uint32_t(ttid) * 0x9e3779b1u) >> 1)) << 32) |
              uint64_t(~uint32_t(ttid));
      }
      keys[ttid] = key;
    }
    // (Thread 0's cp.async of the table's edge entries complete before this barrier: the sort's
    // publish reads them.)
    if (tid == 0)
      cp_async_wait_all();
    asm volatile("bar.sync %0, %1;" ::"r"(bar), "n"(kRankers) : "memory");
    const int c = ttid >> 2, q = ttid & 3;
    const uint64_t key = keys[c];
    int r = 0;
#pragma unroll
    for (int j = q; j < kSlots; j += 4)
      r += keys[j] > key ? 1 : 0;
    r += __shfl_xor_sync(0xffffffffu, r, 1);
    r += __shfl_xor_sync(0xffffffffu, r, 2);
    if (q == 0 && key != 0ull && r < 15)
      sel[r] = int(~uint32_t(key));
    asm volatile("bar.sync %0, %1;" ::"r"(bar), "n"(kRankers) : "memory");
    // The publish (the team's first warp): the 15 selected history pages and the local page n,
    // ascending (as select).
    if (ttid < 32) {
      const int sl = ttid;
      int page = sl == 15 ? n : INT_MAX;
      if (sl < 15)
        page = sel[sl];
      int rr = 0;
#pragma unroll
      for (int j = 0; j < 16; ++j)
        rr += __shfl_sync(0xffffffffu, page, j) < page ? 1 : 0;
      if (sl < 16) {
        // (Team 1's stores go to its own slots, its table load, arrival and global store are
        // predicated off: one instruction stream.)
        int *const o_ids = real != 0u ? ids : reinterpret_cast<int *>(warm + 576);
        int *const o_phys = real != 0u ? phys_out : reinterpret_cast<int *>(warm + 640);
        int *const o_lids = real != 0u ? ids_out : reinterpret_cast<int *>(warm + 704);
        o_ids[rr] = page;
        // The publish of slot rr (topk_row's, for CP4 rows done here): the row's ATTN copies start
        // at topk_done. (Team 1 runs the same wait - the table's copy completes on a local barrier,
        // which it only tests - and the same load instruction with its predicate off: it reads none
        // of the row's entries.)
        mbar_wait<kDiag>(p, dl, 0x312u, table_bar,
                         0u); // the table's bulk part (CP4 rows: always bulk_table)
        const int physical =
            page >= 0 ? int(topk::lds_u32_if(real, table_base + 4u * uint32_t(page))) : -1;
        o_phys[rr] = physical;
        o_lids[rr] = page;
        mbar_arrive_if(real, done_bar);
        st_global_if(real != 0u && kvbi != nullptr ? 1u : 0u, kvbi + rr, page);
      }
    }
  }
  // (No closing worker barrier: the caller's worker barrier before the ATTN list (build_pair_items,
  // the only reader of ids and the published slots besides the producer and the MMA warp, which
  // wait for done_bar) follows topk_row at once, so the other fifteen warps run the return path to
  // it while worker warp 0 publishes, and warp 0 then finds that code warm.)
  cp_async_wait_all(); // (as select) the caller's page-table copies complete before the caller's
                       // barrier
}

#else
__device__ __forceinline__ uint64_t lds_word64(uint32_t a) {
  const uint2 v = lds_64(a);
  return uint64_t(v.x) | (uint64_t(v.y) << 32);
}
template <bool kDiag>
__device__ __noinline__ void
cp4_select(const Params &p, const Deadline<kDiag> dl, uint8_t *scratch, int row, int visible,
           int nq, uint32_t tag, uint64_t px_epoch, uint32_t ptrs, uint32_t table_bar,
           uint32_t table_base, int *phys_out, int *ids_out, uint32_t done_bar, int *kvbi) {
  const int tid = int(threadIdx.x);
  int *const ids = reinterpret_cast<int *>(scratch + kIds);
  float *const raw = reinterpret_cast<float *>(scratch - kRingBytes);
  auto &ts = *reinterpret_cast<topk::Scratch *>(scratch + kTopkScratch);
  const int n = visible - 1; // the row's history pages
  const int k = int(blockIdx.x) & 1;
  const uint8_t *const recs = reinterpret_cast<const uint8_t *>(lds_word64(ptrs));
  uint8_t *const peer0 = reinterpret_cast<uint8_t *>(lds_word64(ptrs + 8u));
  uint8_t *const peer1 = reinterpret_cast<uint8_t *>(lds_word64(ptrs + 16u));
  const uint8_t *const own = reinterpret_cast<const uint8_t *>(lds_word64(ptrs + 24u));
  const int rank = int(lds_word64(ptrs + 32u));
  // The quarters are the request's, the same for every row: SCORE split the request's nq =
  // history_pages(kv) pages (local page i of this rank = logical cp4_local_base(nq, rank) + i, its
  // record at index i). A row whose position lies before the request's last page boundary sees n =
  // nq - 1 history pages: it takes this rank's local pages below n only (the last non-empty quarter
  // loses its last page, the row's current page). Never derive the mapping from n: for kv mod 128
  // in 1 .. 7 and nq mod 4 != 0 the per-row base is one page off for the ranks above (nq - 1)
  // mod 4.
  const int lbase = cp4_local_base(
      nq, rank); // the logical page of this rank's local page 0 (contiguous quarters)
  const int m = max(0, min(cp4_local_pages(nq, rank), n - lbase));
  uint64_t *const lkeys =
      reinterpret_cast<uint64_t *>(scratch + kCp4Keys); // [2 heads][16] local keys, 0 = none
  volatile int *const team_ok = reinterpret_cast<volatile int *>(scratch + kCp4Keys + 256);
  // Both heads at once (cp4_team_select); a head whose threshold pass overflows its key slots takes
  // the full selection.
  const int team = tid / (kWorkerThreads / 2);
  // (Rows of at most kCp4TeamPages4 local pages: the four-record instance, CTA-uniform.)
  const bool ok =
      m <= kCp4TeamPages4
          ? cp4_team_select<4>(recs + size_t(2 * k + team) * kCp4HeadPages * 8, tag, m,
                               *reinterpret_cast<Cp4Scratch *>(scratch + kTopkScratch), lkeys,
                               (team ? peer1 : peer0) + cp4::cand_offset(px_epoch, row, rank, 0),
                               uint32_t(lbase), px_epoch)
          : cp4_team_select(recs + size_t(2 * k + team) * kCp4HeadPages * 8, tag, m,
                            *reinterpret_cast<Cp4Scratch *>(scratch + kTopkScratch), lkeys,
                            (team ? peer1 : peer0) + cp4::cand_offset(px_epoch, row, rank, 0),
                            uint32_t(lbase), px_epoch);
  if ((tid & (kWorkerThreads / 2 - 1)) == 0)
    team_ok[tid / (kWorkerThreads / 2)] = ok ? 1 : 0;
  worker_sync();
#pragma unroll 1
  for (int hh = 0; hh < 2; ++hh) {
    if (team_ok[hh] != 0)
      continue; // CTA-uniform
    int *const lids = reinterpret_cast<int *>(scratch + kCp4Ids);
    const uint8_t *hrecs = recs + size_t(2 * k + hh) * kCp4HeadPages * 8;
    topk::select(hrecs, tag, true, m + 1, ts, lids,
                 raw); // (ends with a worker barrier; m: the stand-in page)
    if (tid < 16) {
      const int i = lids[tid];
      lkeys[16 * hh + tid] = i >= 0 && i < m ? (uint64_t(topk::rt::ordered_score(__uint_as_float(
                                                    ld_rec64(hrecs + size_t(i) * 8).x)))
                                                << 32) |
                                                   uint64_t(~uint32_t(i))
                                             : 0ull;
    }
    worker_sync();
    if (tid < 16) {
      // A fallback head's list (the teams sent theirs from cp4_team_select): record {ordered score,
      // logical page; epoch}.
      const uint64_t key = lkeys[16 * hh + tid];
      const uint32_t logical = key != 0ull ? uint32_t(lbase) + ~uint32_t(key) : 0xffffffffu;
      cp4::st_ll((hh ? peer1 : peer0) + cp4::cand_offset(px_epoch, row, rank, tid),
                 (key >> 32) | (uint64_t(logical) << 32), px_epoch);
    }
  }
  // The four ranks' lists of this rank's head (64 slots, 60 valid): one record per thread of worker
  // warps 0 and 1; worker warps 0 .. 7 then rank them by the exact key (four lanes per key, each
  // against a quarter of the 64, on their own named barrier) and order the 15 selected pages and
  // the local page; the other warps go straight to the closing worker barrier.
  constexpr int kSlots = kWorld * cp4::kListSlots; // 64
  constexpr int kRankers = 4 * kSlots;             // 256: worker warps 0 .. 7
  static_assert(kSlots == 64 && kRankers <= kWorkerThreads, "eight warps rank the four lists");
  if (tid < kRankers) {
    uint64_t *keys = ts.exact; // (the team pass's key slots are free after its last barrier)
    if (tid < kSlots) {
      const uint8_t *a =
          own + cp4::cand_offset(px_epoch, row, tid / cp4::kListSlots, tid % cp4::kListSlots);
      // (Two loads in flight, cp4::ld_ll_wait2: the last list to land gates the publish.)
      const uint64_t v = cp4::ld_ll_wait2(a, px_epoch, [&](uint64_t e) {
        dl.check(p, 0x630u + uint32_t(tid / cp4::kListSlots), e, px_epoch);
      });
      const uint32_t logical = uint32_t(v >> 32);
      keys[tid] =
          logical != 0xffffffffu ? (v << 32) | uint64_t(~logical) : 0ull; // valid keys are never 0
    }
    // (Thread 0's cp.async of the table's edge entries complete before this barrier: the sort's
    // publish reads them.)
    if (tid == 0)
      cp_async_wait_all();
    asm volatile("bar.sync 13, %0;" ::"n"(kRankers) : "memory");
    const int c = tid >> 2, q = tid & 3;
    const uint64_t key = keys[c];
    int r = 0;
#pragma unroll
    for (int j = q; j < kSlots; j += 4)
      r += keys[j] > key ? 1 : 0;
    r += __shfl_xor_sync(0xffffffffu, r, 1);
    r += __shfl_xor_sync(0xffffffffu, r, 2);
    if (q == 0 && key != 0ull && r < 15)
      ts.selected[r] = int(~uint32_t(key));
    asm volatile("bar.sync 13, %0;" ::"n"(kRankers) : "memory");
  }
  // The publish: worker warp 0 once the lists are merged. Worker warp kWarmWarp (idle since its
  // team's selection) runs the same instructions first, while the lists are in flight, as a warmup
  // run without any effect (its shared-memory loads, stores and arrivals are predicated off; it
  // only waits for the table's copy like warp 0): code run once per call is cold in the instruction
  // caches, and the publish follows the merge at once; warp 0 then finds it warm.
  constexpr int kWarmWarp = kRankers / 32; // the first warp of the team that does not rank
  static_assert(kWarmWarp < kWorkerWarps, "an idle worker warp runs the publish ahead");
  if (tid < 32 || (tid >> 5) == kWarmWarp) {
    uint32_t real; // warp 0 (opaque: one copy of the code for both warps)
    asm volatile("mov.u32 %0, %1;" : "=r"(real) : "r"(uint32_t(tid < 32)));
    const int sl = tid & 31;
    // The 15 selected history pages and the local page n, ascending (as select).
    int page = sl == 15 ? n : INT_MAX;
    if (sl < 15 && real != 0u)
      page = ts.selected[sl];
    int rr = 0;
#pragma unroll
    for (int j = 0; j < 16; ++j)
      rr += __shfl_sync(0xffffffffu, page, j) < page ? 1 : 0;
    if (sl < 16) {
      if (real != 0u)
        ids[rr] = page;
      // The publish of slot rr (topk_row's, for CP4 rows done here): the row's ATTN copies start at
      // topk_done.
      mbar_wait<kDiag>(p, dl, 0x312u, table_bar,
                       0u); // the table's bulk part (CP4 rows: always bulk_table)
      const int physical =
          page >= 0 ? int(topk::lds_u32_if(real, table_base + 4u * uint32_t(page))) : -1;
      if (real != 0u) {
        phys_out[rr] = physical;
        ids_out[rr] = page;
        mbar_arrive(done_bar);
        if (kvbi != nullptr)
          kvbi[rr] = page;
      }
    }
  }
  if ((tid >> 5) == kCp4KvPrefetchWarp && lds_word64(ptrs + 40u) != 0ull)
    cp4_kv_prefetch<kDiag>(p, dl, row, n, own, px_epoch, table_bar, table_base,
                           smem_u32(scratch + kTopkTable));
  cp_async_wait_all(); // (as select) the caller's page-table copies complete before the caller's
                       // barrier
}

#endif
// Row pairs: a CTA's first ATTN items (the first kEarlyAttnItems slots of its half of its row's
// selection) are copied by the MMA warp (idle once the row's Q block is staged) as soon as the
// selection exists, beside the producer, which copies the later items (attn::produce_attn_slots
// from kEarlyAttnItems): two threads issue the first round's copies.
constexpr int kEarlyAttnItems = 2;
// One ATTN item's K / V page (codes and scales) into its reserved ring slot, as
// attn::produce_attn_slots (one thread).
template <bool kDiag>
__device__ __forceinline__ void
copy_kv_reserved(const Params &p, const Deadline<kDiag> &dl, const Ring &ring, uint32_t item,
                 uint32_t slot, int physical, bool fresh, uint64_t epoch, uint64_t policy) {
  if (fresh) {
    Counter::at(p.arena, arena::kCntKvReady)
        .spin<kDiag>(p, dl, 0x503u, uint64_t(kKvReadyArrivals) * epoch);
    fence_proxy_async_global();
  }
  ring_expect(ring, item, kKvBytes);
  tma_load_3d(slot + kKvKData, &p.tm_k, 0, 0, physical, ring.full_bar(item), policy);
  bulk_g2s(slot + kKvKScale, p.k_scale + int64_t(physical) * p.k_scale_stride, kPageScaleBytes,
           ring.full_bar(item), policy);
  bulk_g2s(slot + kKvVData, p.v_data + int64_t(physical) * p.v_data_stride, kPageDataBytes,
           ring.full_bar(item), policy);
  bulk_g2s(slot + kKvVScale, p.v_scale + int64_t(physical) * p.v_scale_stride, kPageScaleBytes,
           ring.full_bar(item), policy);
}

// All 512 worker threads: the exact selection over the row's score records, then kv_block_indexes
// and the selected pages' physical pages (from the request's page table). table_bar: the mbarrier
// of topk_table_copy (one arrival; phase 0 completes when the bulk part of the row's page table
// landed, once per call). cp4: the row's request is CP4 in this call (cp4_select, which publishes
// the selection itself and ends without a worker barrier; cp4_ptrs: the shared-memory address of
// the kernel's SharedControl::cp4_ptrs).
template <bool kDiag>
__device__ __forceinline__ void
topk_row(const Params &p, const Deadline<kDiag> &dl, uint8_t *scratch, int row,
         const int (&kvs)[kBatch], uint32_t tag, int tid, int *phys_out, int *ids_out,
         uint32_t done_bar, uint32_t table_bar, bool indexes = true, bool cp4 = false,
         uint64_t px_epoch = 0ull, bool lean_call = false, uint32_t cp4_ptrs = 0u) {
  const int kv = kvs[row / kRows];
  int *ids = reinterpret_cast<int *>(scratch + kIds);
  auto &rt = *reinterpret_cast<topk::Scratch *>(scratch + kTopkScratch);
  const int r = row % kRows, visible = visible_pages(kv, r);
  // (The row's page table is in flight into kTopkTable since the CTA's SCORE started:
  // topk_table_copy.)
  const uint32_t table_base = smem_u32(scratch + kTopkTable) + table_shift(topk_table(p, row));
  // (select waits for this thread's table copies before its last worker barrier: the table and ids
  // are complete after it.) (The threshold pass of long rows stages their scores at the ring's
  // memory: SCORE has left it, ATTN copies into it only after this selection.)
  static_assert(16 * topk::kSelThreads * 4 <= int(kRingBytes), "the staged scores fit the ring");
  // A lean row (head-sharded, topk::lean_table) publishes its selection inside select_lean64
  // (lean_pub), at every request count.
  const bool lean_pub = !(cp4) && lean_call && topk::lean_table(visible);
  // A team row (head-sharded, topk::team_rows: the 32K class) is published by topk::select's team
  // publish (warmed by the warmup-run team); its page-table entries are per-thread copies (not
  // bulk_table), waited in the team pass.
  const bool team_pub =
      topk::kTeamPublish && !(cp4) && lean_call && topk::team_rows(visible) && !bulk_table(visible);
  if (cp4)
    cp4_select<kDiag>(p, dl, scratch, row, visible, history_pages(kv), tag, px_epoch, cp4_ptrs,
                      table_bar, table_base, phys_out, ids_out, done_bar,
                      indexes ? p.kv_block_indexes + row * kTopK : nullptr);
  else
    topk::select<true>(score_rec(p, row, 0), tag, true, visible, rt, ids,
                       reinterpret_cast<float *>(scratch - kRingBytes),
                       lean_call ? topk_table(p, row) : nullptr, table_base, phys_out, ids_out,
                       lean_pub || team_pub ? done_bar : 0u);
  if (lean_pub || team_pub) { // (published by select_lean64 / select's team publish;
                              // kv_block_indexes from its output, this warp's)
    if (tid < kTopK && indexes)
      p.kv_block_indexes[row * kTopK + tid] = ids[tid];
  } else if (tid < kTopK && !cp4) { // (CP4 rows: published by cp4_select)
    const int logical = ids[tid];
    if (indexes)
      p.kv_block_indexes[row * kTopK + tid] = logical;
    // A long row's bulk part of the page table (its edges and a short row's entries: select's last
    // barrier).
    if (bulk_table(visible))
      mbar_wait<kDiag>(p, dl, 0x312u, table_bar, 0u);
    const int physical = logical >= 0 ? int(lds_u32(table_base + 4u * uint32_t(logical))) : -1;
    // The producer copies / prefetches the selected K / V pages (one arrival per slot).
    phys_out[tid] = physical;
    ids_out[tid] = logical;
    mbar_arrive(done_bar);
  }
}

} // namespace mega_attention_b3_8::MEGA_ATTENTION_NS::score
