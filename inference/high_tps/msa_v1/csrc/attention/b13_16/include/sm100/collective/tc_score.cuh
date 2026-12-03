/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// SCORE on the tensor cores and TOPK. A page's score for row r is the maximum over its tokens of
// qi[r] . QMUL4(ki) (the MegaAttention indexer formula, FP32 accumulation); every scored page lies
// before the row's local page, so all its tokens are visible. Per page, one worker group decodes the
// 128 keys (one thread per key) into its tensor-memory operand slot, the issue thread multiplies them
// by the request's QI tile (M128 keys x N8: the 8 rows, no padding) and the group reduces the accumulator
// to tagged score records. TOPK selects the exact FP32 top-15 history pages plus the local page.
#pragma once

#include "../common/math.cuh"
#include "../common/pipe.cuh"
#include "../common/tc_mma.cuh"
#include "op_topk.cuh"

namespace attention_b13_16::ATTENTION_NS::score {

// Byte offset of (token, 16-byte quarter) inside a 128B-swizzled 64-byte-row page.
__device__ __forceinline__ int swizzled_page_offset(int token, int quarter) {
  return (token >> 1) * 128 + ((((token & 1) * 4 + quarter) ^ ((token >> 1) & 7)) * 16);
}
// This warp's quarter of a KI page (keys 32 gw .. 32 gw + 31: 2 KB of codes and 256 B of scales) by cp.async,
// the codes in the 128B-swizzled layout of the TMA copy (swizzled_page_offset), the scales dense.
__device__ __forceinline__ void copy_ki_quarter(const Params &p, uint32_t buf, int physical, int gw, int lane,
                                                uint64_t policy) {
  const uint8_t *data = p.ki_data + int64_t(physical) * p.ki_data_stride + 2048 * gw;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int c = 32 * i + lane;  // 16-byte chunk c of the quarter: key 32 gw + c / 4, quarter c % 4
    cp_async_16_hint(buf + uint32_t(swizzled_page_offset(32 * gw + (c >> 2), c & 3)), data + 16 * c, policy);
  }
  if (lane < 16)
    cp_async_16_hint(buf + uint32_t(kPageDataBytes + 256 * gw + 16 * lane),
                     p.ki_scale + int64_t(physical) * p.ki_scale_stride + 256 * gw + 16 * lane, policy);
}
// The segment of page k of the CTA's range (score_work: at most two, in range order).
__device__ __forceinline__ int page_seg(const ScoreWork &w, int k) { return w.segs > 1 && k >= w.seg[1].local ? 1 : 0; }
// Non-mega: 4-byte FP32 score records (no tag: TOPK reads them once, after the SCORE stage completed at the boundary;
// every record it reads is written in the call). The arena region keeps its 8-byte-per-record size.
__device__ __forceinline__ uint8_t *score_rec(const Params &p, int row, int page) {
  return p.arena + arena::kScoreRec + (size_t(row) * kMaxPages + page) * 4;
}

// The KI page buffers: page k of the CTA's range uses buffer k % kKiBufs (the ring's region, then the side
// buffers in the scratch). The producer's first fill of each buffer (pages 0 .. kKiBufs - 1) completes its full
// barrier (phase 0); later pages are copied by the owning group's warps themselves (cp.async, each warp the
// quarter of the page it decodes), once that warp has decoded the buffer's previous page.
struct KiRing {
  uint32_t ring_base, side_base, full;
  __device__ __forceinline__ uint32_t buffer(int b) const {
    return b < kKiRingBufs ? ring_base + uint32_t(b) * kKiPageStride : side_base + uint32_t(b - kKiRingBufs) * kKiPageStride;
  }
  __device__ __forceinline__ uint32_t full_bar(int b) const { return full + 8u * uint32_t(b); }
};
// One KI page (data by TMA, scales by a bulk copy) into the buffer of range page k.
__device__ __forceinline__ void load_ki_page(const Params &p, const KiRing &ki, int k, int physical, uint64_t policy) {
  const int b = k % kKiBufs;
  const uint32_t dst = ki.buffer(b), bar = ki.full_bar(b);
  mbar_arrive_expect_tx(bar, kKiPageStride);
  tma_load_3d(dst, &p.tm_ki, 0, 0, physical, bar, policy);
  bulk_g2s(dst + kPageDataBytes, p.ki_scale + int64_t(physical) * p.ki_scale_stride, kPageScaleBytes, bar, policy);
}

// The segments' QI tiles (8 rows each: the products run at N = 8) from the QI finishers' tagged records (thread =
// record, at most one per worker thread), then a proxy fence for the tensor cores and the worker barrier. In two
// steps: qi_rec_load issues the thread's record load (a row CTA keeps it in flight across its Q-head finish),
// stage_qi_tiles polls until it carries this call's tag and writes the tile.
constexpr int kQiRecs = kRows * (kHeadDim / 8);  // 128 per request
static_assert(kMaxScoreSegs * kQiRecs <= kWorkerThreads, "one QI record per worker thread");
__device__ __forceinline__ const uint8_t *qi_rec_src(const Params &p, const ScoreWork &w, int tid) {
  const int s = tid / kQiRecs, rec = tid % kQiRecs, r = rec / (kHeadDim / 8), m = rec % (kHeadDim / 8);
  return p.arena + arena::kQiRec + (size_t(kRows * w.seg[s].request + r) * (kHeadDim / 8) + m) * 16;
}
__device__ __forceinline__ uint4 qi_rec_load(const Params &p, const ScoreWork &w, int tid) {
  return tid < w.segs * kQiRecs ? ld_rec(qi_rec_src(p, w, tid)) : make_uint4(0u, 0u, 0u, 0u);
}
template <bool kDiag>
__device__ __forceinline__ void stage_qi_tiles(const Params &p, const Deadline<kDiag> &dl, uint8_t *scratch,
                                               const ScoreWork &w, uint32_t tag, int tid, uint4 v) {
  static_assert(kQiTileBytes == kRows * 128, "the QI tile holds exactly the request's rows");
  if (tid < w.segs * kQiRecs) {
    const int s = tid / kQiRecs, rec = tid % kQiRecs, r = rec / (kHeadDim / 8), m = rec % (kHeadDim / 8);
    // (Non-mega: the FIN stage's records, read once after the caller's griddepcontrol.wait: no tag poll.)
    *reinterpret_cast<uint2 *>(scratch + kQiTile + s * kQiTileBytes + sw128_offset(r, 8 * m)) = make_uint2(v.x, v.y);
  }
  fence_proxy_async_shared();
  worker_sync();
}

// One page of a group: the 128 keys decoded (QMUL4) into the group's operand slot. thread = key.
__device__ __forceinline__ void decode_page(uint32_t page, int key, uint32_t operand) {
  uint4 packed[4];
#pragma unroll
  for (int q = 0; q < 4; ++q) packed[q] = lds_128(page + swizzled_page_offset(key, q));
  const uint2 scales = lds_64(page + kPageDataBytes + key * 8);
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const uint32_t s0 = broadcast_scale_byte(scales, 2 * q), s1 = broadcast_scale_byte(scales, 2 * q + 1);
    const uint32_t w[8] = {qmul4(uint16_t(packed[q].x), s0), qmul4(uint16_t(packed[q].x >> 16), s0),
                           qmul4(uint16_t(packed[q].y), s0), qmul4(uint16_t(packed[q].y >> 16), s0),
                           qmul4(uint16_t(packed[q].z), s1), qmul4(uint16_t(packed[q].z >> 16), s1),
                           qmul4(uint16_t(packed[q].w), s1), qmul4(uint16_t(packed[q].w >> 16), s1)};
    tmem_st8(operand + uint32_t(8 * q), w);
  }
  tmem_wait_st();
}

// Maximum of a float over the warp (redux.sync .f32: sm_100a / sm_100f family; NaN inputs are ignored as by fmaxf).
__device__ __forceinline__ float redux_max_f32(float v) {
  float r;
  asm volatile("redux.sync.max.f32 %0, %1, 0xffffffff;" : "=f"(r) : "f"(v));
  return r;
}

// The accumulator of one page (lane = key, column = row) reduced to the 8 rows' maxima: per warp by
// redux.sync, across the group's four warps through shared memory (maxima buffer buf = the parity of the
// group's page count: the next write of the same buffer follows the group barrier of the group's next
// page, which every reader of this one has passed); one score record per row.
constexpr int kRecordGtid = 2 * 32;  // the record threads: lanes 0..7 of the group's warp 2
constexpr int kRefillWarp = 3;       // the refilling warp of the group (an elected lane)
template <bool kDiag>
__device__ __forceinline__ void reduce_page(const Params &p, uint8_t *scratch, uint32_t acc, int group, int gw,
                                            int lane, int gtid, int request, int page, uint32_t buf, uint32_t tag,
                                            long long &t_bar) {
  uint32_t v[8];
  tmem_ld8(acc, v);
  float *const set =
      reinterpret_cast<float *>(scratch + kScoreMaxima) + (int(buf) * kGroups + group) * kGroupWarps * kRows;
  // The warp's maximum of each row over its 32 keys: one redux.sync per row (exact, fmax semantics), then lane 0
  // writes the warp's 8 maxima.
  float z[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) z[j] = redux_max_f32(__uint_as_float(v[j]));
  if (lane == 0) {
    *reinterpret_cast<float4 *>(set + gw * kRows) = make_float4(z[0], z[1], z[2], z[3]);
    *reinterpret_cast<float4 *>(set + gw * kRows + 4) = make_float4(z[4], z[5], z[6], z[7]);
  }
  tc_fence_before();
  long long t0 = 0;
  if constexpr (kDiag) t0 = clock64();
  group_sync(group);
  if constexpr (kDiag) t_bar += clock64() - t0;
  // The records by warp 2 of the group (lanes 0..7: SM sub-partition 2, which runs no polling issue thread; the refill
  // is warp 3's, on sub-partition 3), so neither extra role shares a sub-partition with the issue / producer warps.
  const int rrow = gtid - kRecordGtid;
  if (rrow >= 0 && rrow < kRows) {
    const float m = fmaxf(fmaxf(set[rrow], set[kRows + rrow]), fmaxf(set[2 * kRows + rrow], set[3 * kRows + rrow]));
    (void)tag;
    asm volatile("st.relaxed.gpu.global.b32 [%0], %1;" ::"l"(score_rec(p, kRows * request + rrow, page)),
                 "r"(__float_as_uint(m))
                 : "memory");
  }
}

// The producer lane: the first kKiBufs pages of the range (the groups refill their buffers). The ring's
// region is first written once PROJ released every slot (ring item next_item + k reuses slot k: its empty phase
// is waited, not advanced), the side buffers once the workers left the PROJ scratch (side_free). Pages that may
// hold rows written by this call wait for every KI finisher.
template <bool kDiag>
__device__ __forceinline__ void produce_score(const Params &p, const Deadline<kDiag> &dl, const Ring &ring,
                                              const KiRing &ki, const ScoreWork &w, const int (&kv)[kBatch],
                                              const int *pages, uint32_t next_item, uint32_t side_free,
                                              uint64_t epoch) {
  if (w.pages == 0) return;
  const uint64_t policy = l2_evict_first();
  for (int s = 0; s < kRingSlots; ++s) {
    const uint32_t reuse = next_item + (uint32_t(s) + kRingSlots - next_item % kRingSlots) % kRingSlots;
    mbar_wait<kDiag>(p, dl, 0x318u, ring.empty_bar(reuse), Ring::phase(reuse) ^ 1u);
  }
  bool ki_ready = false;
  const int n = min(w.pages, kKiBufs);
  for (int k = 0; k < n; ++k) {
    if (k == kKiRingBufs) mbar_wait<kDiag>(p, dl, 0x319u, side_free, 0u);
    const ScoreSeg &sg = w.seg[page_seg(w, k)];
    if (!ki_ready && sg.first + (k - sg.local) >= new_row_page(kv[sg.request])) {
      pdl_wait();  // (non-mega: the FIN stage's KI cache rows, in place of the KiReady counter)
      fence_proxy_async_global();
      ki_ready = true;
    }
    load_ki_page(p, ki, k, pages[k], policy);
  }
}

// An issue thread over two worker groups (g0, g0 + 1), in readiness order: page n of group g (operand and
// accumulator stage n % 2) is multiplied once the group's four warps decoded it (dq_ready), committed to
// mma_done. A group's pages are issued in order; the two groups do not wait for each other.
// A TOPK CTA's issue thread (pt_bytes > 0) also prefetches the row's page table into L2 once at most
// kTopkTableLead of its groups' pages are left: TOPK copies it into shared memory during the selection, and an entry-time
// prefetch is long evicted at long kv (the whole SCORE stream passed through L2 since).
constexpr int kTopkTableLead = 16;
template <bool kDiag>
__device__ __forceinline__ void issue_score(const Params &p, const Deadline<kDiag> &dl, uint32_t tmem,
                                            uint32_t scratch_u32, const ScoreWork &w, uint32_t dq_ready,
                                            uint32_t mma_done, int g0, const void *pt = nullptr,
                                            uint32_t pt_bytes = 0u) {
  int np[2], count[2] = {0, 0};
#pragma unroll
  for (int j = 0; j < 2; ++j) np[j] = w.pages > g0 + j ? (w.pages - (g0 + j) + kGroups - 1) / kGroups : 0;
  bool pt_pending = pt_bytes != 0u;
  auto pt_check = [&]() {
    if (pt_pending && np[0] + np[1] - count[0] - count[1] <= kTopkTableLead) {
      prefetch_l2(pt, pt_bytes);
      pt_pending = false;
    }
  };
  pt_check();
  // The QI tile of page k: segment 0's, or segment 1's from k = boundary on.
  const int boundary = w.segs > 1 ? w.seg[1].local : 0x7fffffff;
  const uint64_t qi0 = sw128_desc(scratch_u32 + kQiTile), qi1 = sw128_desc(scratch_u32 + kQiTile + kQiTileBytes);
  while (count[0] < np[0] || count[1] < np[1]) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int g = g0 + j;
      const uint32_t n = uint32_t(count[j]), k2 = n & 1u, bar = 8u * (2u * uint32_t(g) + k2);
      if (count[j] >= np[j] || !mbar_test(dq_ready + bar, (n >> 1) & 1u)) continue;
      tc_fence_after();
      const uint32_t a = tmem + kTmemScoreA + uint32_t(64 * g) + 32u * k2;
      const uint32_t d = tmem + kTmemScoreAcc + uint32_t(2 * kScoreN * g) + uint32_t(kScoreN) * k2;
      const uint64_t qi = g + kGroups * int(n) >= boundary ? qi1 : qi0;  // page g + kGroups n of the range
#pragma unroll
      for (int k = 0; k < kHeadDim / 32; ++k) mma_f8_ts<kScoreN>(d, a + uint32_t(8 * k), qi + uint64_t(2 * k), k != 0);
      tc_commit(mma_done + bar);
      ++count[j];
    }
    pt_check();
    dl.check(p, 0x720u + uint32_t(g0), uint64_t(count[0]), uint64_t(count[1]));
  }
}

// A worker group (4 warps, 128 threads: thread gtid = key) over its pages (k = group, group + 4, ..): per page
// wait for its data (buffer k % kKiBufs, full barrier phase (k / kKiBufs) & 1), decode into operand stage n % 2
// (n = the group's page count), signal the issue thread (dq_ready), then reduce the previous page (its product ran
// while this one was decoded). The reduce's group barrier follows every warp's decode of page k: one thread
// (warp 1, lane 0) then refills the buffer with page k + kKiBufs (one TMA box + one bulk copy, as the producer's first
// fills; the first page has a barrier of its own). Operand stage n % 2 is rewritten only after page n - 2's product
// was waited (before page n - 2's reduce), accumulator n % 2 only after page n - 2 was reduced (before the decode
// of page n).
template <bool kDiag, typename StageQi>
__device__ __forceinline__ void score_group(const Params &p, const Deadline<kDiag> &dl, const KiRing &ki,
                                            uint8_t *scratch, uint32_t tmem, const ScoreWork &w,
                                            const int (&kv)[kBatch], const int *pages, uint32_t dq_ready, uint32_t mma_done, uint64_t epoch,
                                            uint32_t tag, int group, int gw, int lane, StageQi &&stage_qi) {
  // stage_qi: the segments' QI tiles (every worker thread once: its stores, the proxy fence and the worker barrier),
  // after the group's first page is decoded (the decode overlaps the QI records' round trip) and before its first
  // dq_ready arrival (the products read the tiles); a group without pages stages them at once.
  if (w.pages == 0) {
    stage_qi();
    return;
  }
  const int gtid = gw * 32 + lane;
  const uint32_t quadrant = uint32_t(32 * gw) << 16;
  const uint32_t operand = tmem + kTmemScoreA + uint32_t(64 * group) + quadrant;
  const uint32_t acc = tmem + kTmemScoreAcc + uint32_t(2 * kScoreN * group) + quadrant;
  const uint32_t bars = 8u * uint32_t(2 * group);
  // The range's segments in registers: page k belongs to segment 1 from k = boundary on; its logical page is
  // k + shift, its first page that may hold this call's rows fresh.
  const int boundary = w.segs > 1 ? w.seg[1].local : 0x7fffffff;
  const int request0 = w.seg[0].request, shift0 = w.seg[0].first - w.seg[0].local;
  const int request1 = w.segs > 1 ? w.seg[1].request : request0;
  const int shift1 = w.segs > 1 ? w.seg[1].first - w.seg[1].local : shift0;
  const int npages = w.pages;  // in a register (the loop's asm statements would reload the shared copy)
  // The refilling thread (an elected lane of warp 1 of the group; warp 0's lanes 0..7 write the score records).
  // (Warp 3 of the group refills, warp 2's lanes 0..7 write the score records: the group's warps 0 and 1 share their SM
  // sub-partitions with the polling issue thread (warp 16) and producer (warp 17).)
  const bool refill_warp = gw == kRefillWarp;
  const uint64_t refill_policy = l2_evict_first();  // (once, off the refill's per-page path)
  bool ki_ready = false;
  uint32_t count = 0u;
  int prev_page = 0, prev_request = 0;
  // Diagnostics (thread 0 of the CTA): cycles of the loop, waiting for page data, for the products, at the
  // reduce's group barrier.
  const bool diag_thread = kDiag && gtid == 0 && group == 0;
  long long t_loop = 0, t_data = 0, t_mma = 0, t_bar = 0;
  if constexpr (kDiag) t_loop = clock64();
  int b = group;  // k % kKiBufs, advanced by kGroups per page
  uint32_t parity = 0u;  // (k / kKiBufs) & 1: the buffer's fill of page k
  for (int k = group; k < npages; k += kGroups, ++count) {
    const uint32_t buf = ki.buffer(b);
    long long t0 = 0;
    if constexpr (kDiag) t0 = clock64();
    mbar_wait<kDiag>(p, dl, 0x31bu, ki.full_bar(b), parity);
    if constexpr (kDiag) t_data += clock64() - t0;
    const uint32_t k2 = count & 1u;
    decode_page(buf, gtid, operand + 32u * k2);
    tc_fence_before();
    __syncwarp();
    if (count == 0u) stage_qi();  // (every worker thread exactly once: the first page of every group comes first)
    if (lane == 0) mbar_arrive(dq_ready + bars + 8u * k2);
    if (count > 0) {
      const uint32_t n = count - 1u, kp = n & 1u;
      if constexpr (kDiag) t0 = clock64();
      mbar_wait<kDiag>(p, dl, 0x730u + uint32_t(group), mma_done + bars + 8u * kp, (n >> 1) & 1u);
      if constexpr (kDiag) t_mma += clock64() - t0;
      tc_fence_after();
      reduce_page<kDiag>(p, scratch, acc + uint32_t(kScoreN) * kp, group, gw, lane, gtid, prev_request, prev_page, kp,
                         tag, t_bar);
    } else {
      group_sync(group);  // every warp of the group decoded the first page
    }
    // Every warp of the group has decoded page k (the barrier above): its buffer takes page k + kKiBufs.
    const int kn = k + kKiBufs;
    // The whole refilling warp takes the (warp-uniform) branch and its wait; one elected lane then issues the copies,
    // the elect directly guarding them, so they need no per-copy ELECT / R2UR / BRA.U.ANY loop (with the elect folded
    // into the branch condition the compiler could not prove a single lane and kept one per copy, on every page).
    if (__any_sync(0xffffffffu, refill_warp && kn < npages)) {
      const bool s1 = kn >= boundary;
      if (!ki_ready && kn + (s1 ? shift1 : shift0) >= new_row_page(kv[s1 ? request1 : request0])) {
        pdl_wait();  // (non-mega: the FIN stage's KI cache rows, in place of the KiReady counter)
        fence_proxy_async_global();
        ki_ready = true;
      }
      if (elect_one()) load_ki_page(p, ki, kn, pages[kn], refill_policy);
      __syncwarp();
    }
    const bool s1 = k >= boundary;
    prev_page = k + (s1 ? shift1 : shift0);
    prev_request = s1 ? request1 : request0;
    b += kGroups;
    if (b >= kKiBufs) {
      b -= kKiBufs;
      parity ^= 1u;
    }
  }
  if (count == 0u) stage_qi();  // a group without pages (fewer than kGroups in the range)
  if (count > 0) {
    const uint32_t n = count - 1u, kp = n & 1u;
    long long t0 = 0;
    if constexpr (kDiag) t0 = clock64();
    mbar_wait<kDiag>(p, dl, 0x730u + uint32_t(group), mma_done + bars + 8u * kp, (n >> 1) & 1u);
    if constexpr (kDiag) t_mma += clock64() - t0;
    tc_fence_after();
    reduce_page<kDiag>(p, scratch, acc + uint32_t(kScoreN) * kp, group, gw, lane, gtid, prev_request, prev_page, kp,
                       tag, t_bar);
  }
  (void)diag_thread;
  (void)t_loop;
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
  const int last = kv - kRows + r;  // position of this row
  const int local = last / kPage;
  return logical == local ? last + 1 - local * kPage : kPage;
}
constexpr uint32_t kTopkScratch = 0;  // topk::Scratch
constexpr uint32_t kIds = kTopkScratch + sizeof(topk::Scratch);  // int [16]
static_assert(kIds + 64 <= kQiTile, "TopK scratch fits before the SCORE scratch");
// The row's page-table entries (logical -> physical, int [visible pages]), copied during the selection: free
// once the CTA's SCORE is done (the KI side buffers / PROJ region), before the row's Q tile.
constexpr uint32_t kTopkTable = 8192;
static_assert(kIds + 64 <= kTopkTable && kTopkTable + kMaxPages * 4 <= kQiTile, "the TopK page table fits");
// All 512 worker threads: the exact selection over the row's score records, then kv_block_indexes and the
// selected logical / physical pages in shared memory for this CTA's ATTN (slots ascending, -1 padded: the valid
// slots form a prefix). done_bar: one arrival per slot once its entries are written; then on_slot(slot, logical,
// physical) by the thread that placed the slot.
// The row's page table into shared memory (an input: issued before the stage's griddepcontrol.wait, completed by the
// selection's last barrier or, for a row seeing at most kTopK pages, by the copying thread's own wait in topk_row).
__device__ __forceinline__ void topk_table_copy(const Params &p, uint8_t *scratch, int row, int kv, int tid) {
  const int visible = visible_pages(kv, row % kRows);
  const int *table = p.kv_indices + p.kv_table_stride * (row / kRows);
  const uint32_t dst = smem_u32(scratch + kTopkTable);
  for (int i = tid; i < visible; i += kWorkerThreads) cp_async_4(dst + 4u * uint32_t(i), table + i);
  cp_async_commit();
}
template <bool kDiag, typename OnSlot>
__device__ __forceinline__ void topk_row(const Params &p, uint8_t *scratch, int row, int kv, uint32_t tag, int tid,
                                         int *logical_out, int *phys_out, uint32_t done_bar, OnSlot &&on_slot,
                                         bool table_copied = false) {
  auto &rt = *reinterpret_cast<topk::Scratch *>(scratch + kTopkScratch);
  const int r = row % kRows, visible = visible_pages(kv, r);
  // The row's page table into shared memory while the selection runs (no dependent L2 lookup between the
  // selection and the page copies), unless the caller issued it already (topk_table_copy).
  if (!table_copied) topk_table_copy(p, scratch, row, kv, tid);
  // Slot of each selected page: the 15 history pages ascending (thread i places s.selected[i] after the selected
  // pages below it), the local page last; a row seeing at most kTopK pages selects pages 0 .. visible - 1 (-1 padded).
  int logical, slot;
  if (visible <= kTopK) {
    cp_async_wait_all();  // thread tid < visible copied entry tid itself
    logical = tid < visible ? tid : -1;
    slot = tid;
  } else {
    if (tid == 0) rt.t_dbg[2] = 0;
    // (non-mega: the SCORE stage's records are complete, the caller's griddepcontrol.wait: read once, not polled)
    topk::select(score_rec(p, row, 0), tag, false, visible, rt);  // its last barrier completes the page table
    trace<kDiag>(p, 16, tid);  // diagnostics (row CTAs; rows past them keep the SCORE entry): the selection is made
    // (Non-mega: trace ids 18 / 20 carry the FINAL / OPROJ stage waits; no threshold-pass durations.)
    if (tid < kTopK - 1) {
      logical = rt.selected[tid];
      slot = 0;
#pragma unroll
      for (int k = 0; k < kTopK - 1; ++k) slot += rt.selected[k] < logical ? 1 : 0;
    } else {
      logical = visible - 1;  // the local page (every history page lies below it)
      slot = kTopK - 1;
    }
  }
  if (tid < kTopK) {
    p.kv_block_indexes[row * kTopK + slot] = logical;
    const int phys = logical >= 0 ? reinterpret_cast<const int *>(scratch + kTopkTable)[logical] : -1;
    logical_out[slot] = logical;
    phys_out[slot] = phys;
    mbar_arrive(done_bar);
    on_slot(slot, logical, phys);
  }
}

// ---- The SCORE stage's first KI pages into L2 by the PROJ stage (non-mega): an otherwise idle warp of PROJ CTA proj_cta,
// after its griddepcontrol.wait (the NORM stage completed, so the PROJ weights' copies issued before it are mostly done
// and the HBM is idle until the SCORE CTAs' first fill), prefetches the first kWarmKiPages pages of the balanced ranges
// of SCORE CTAs proj_cta, proj_cta + kProjItems, .. (score_cut; inputs: history pages that hold no row of this call). The
// SCORE CTAs' first fill and first refills then hit L2, also those of the SCORE CTAs that become resident late. (When
// score_work takes request blocks instead, these are still history pages of the call: a hint only.) Inline and short:
// the PROJ kernel keeps its register count (co-residency with the NORM and FIN CTAs). Every prefetch completes long
// before the PROJ CTA exits (its products and partials follow).
constexpr int kWarmKiPages = 8;  // (8 pages per range: less prefetch traffic in flight while the PROJ stage completes)
// In two steps: the pages' physical ids (the page table: an input) before the PROJ stage's griddepcontrol.wait, so the
// prefetches leave right when it returns (their page-table lookups no longer follow it), then the prefetches.
constexpr int kWarmScoreCtas = (kGrid + kProjItems - 1) / kProjItems;  // SCORE CTAs per PROJ CTA (at most)
static_assert(kWarmScoreCtas == 2, "two SCORE CTAs per PROJ CTA at most");
__device__ __forceinline__ void warm_score_resolve(const Params &p, const int *kv, int proj_cta, int lane,
                                                   int (&phys)[kWarmScoreCtas]) {
  int total = 0;
  for (int b = 0; b < kBatch; ++b) total += history_pages(kv[b]);
#pragma unroll
  for (int j = 0; j < kWarmScoreCtas; ++j) {
    phys[j] = -1;
    const int sc = proj_cta + j * kProjItems;
    if (sc >= kGrid) continue;
    const int lo = score_cut(sc, total), hi = score_cut(sc + 1, total);
    if (lane >= hi - lo || lane >= kWarmKiPages) continue;
    int i = lo + lane, b = 0;
    for (; b < kBatch; ++b) {
      const int h = history_pages(kv[b]);
      if (i < h) break;
      i -= h;
    }
    if (b >= kBatch || i >= new_row_page(kv[b])) continue;  // (a page that may hold this call's rows: not before FIN)
    phys[j] = __ldg(p.indexer_table + p.indexer_table_stride * b + i);
  }
}
__device__ __forceinline__ void warm_score_issue(const Params &p, const int (&phys)[kWarmScoreCtas]) {
#pragma unroll
  for (int j = 0; j < kWarmScoreCtas; ++j) {
    if (phys[j] < 0) continue;
    prefetch_l2(p.ki_data + int64_t(phys[j]) * p.ki_data_stride, kPageDataBytes);
    prefetch_l2(p.ki_scale + int64_t(phys[j]) * p.ki_scale_stride, kPageScaleBytes);
  }
}

}  // namespace attention_b13_16::ATTENTION_NS::score
