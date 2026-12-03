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

namespace attention_b25_32::ATTENTION_NS::score {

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
__device__ __forceinline__ uint8_t *score_rec(const Params &p, int row, int page) {
  return p.arena + arena::kScoreRec + (size_t(row) * kMaxPages + page) * 8;
}

// The KI page buffers: page k of the CTA's range uses buffer k % kKiBufs (the ring's region, then the side
// buffers in the scratch), filled by one TMA box (codes) and one bulk copy (scales) on the buffer's full barrier, fill
// k / kKiBufs completing phase (k / kKiBufs) & 1. The producer fills pages 0 .. kKiBufs - 1; a later page is loaded by
// one thread of the owning group once the group's four warps have decoded the buffer's previous page (score_group).
struct KiRing {
  uint32_t ring_base, side_base, full;
  __device__ __forceinline__ uint32_t buffer(int b) const {
    return b < kKiRingBufs ? ring_base + uint32_t(b) * kKiPageStride : side_base + uint32_t(b - kKiRingBufs) * kKiPageStride;
  }
  __device__ __forceinline__ uint32_t full_bar(int b) const { return full + 8u * uint32_t(b); }
};
// SCORE CTA cta's range (score_work_warp: the same pure function of the request lengths) warmed into L2 by one warp of
// the FIN stage kernel before its stage wait (hints of inputs): the range's page-table entries and its first kFinKiWarm
// KI pages (the SCORE producer's first fills and head-start pages), skipping pages that may hold this call's rows (the
// FIN stage writes them).
constexpr int kFinKiWarm = kScoreHeadEntries;
__device__ __forceinline__ void warm_score_range(const Params &p, int cta, int lane) {
  const int kv_lane = lane < kBatch ? __ldg(p.kv_len + lane) : 0;
  const ScoreWork w = score_work_warp(kv_lane, cta, lane);
  if (w.pages == 0) return;
  const ScoreSeg s0 = w.seg[0], s1 = w.segs > 1 ? w.seg[1] : w.seg[0];
  if (lane < w.segs) {
    const ScoreSeg sg = lane == 0 ? s0 : s1;
    const int *src = p.indexer_table + p.indexer_table_stride * sg.request + sg.first;
    const uint64_t a0 = reinterpret_cast<uint64_t>(src) & ~uint64_t(15);
    const uint64_t a1 = (reinterpret_cast<uint64_t>(src + sg.count) + 15) & ~uint64_t(15);
    prefetch_l2(reinterpret_cast<const void *>(a0), uint32_t(a1 - a0));
  }
  const int kv0 = __shfl_sync(0xffffffffu, kv_lane, s0.request), kv1 = __shfl_sync(0xffffffffu, kv_lane, s1.request);
  const int n = min(w.pages, kFinKiWarm);
  for (int k = lane; k < n; k += 32) {
    const bool second = w.segs > 1 && k >= s1.local;
    const ScoreSeg sg = second ? s1 : s0;
    const int logical = sg.first + (k - sg.local);
    if (logical >= new_row_page(second ? kv1 : kv0)) continue;
    const int phys = __ldg(p.indexer_table + p.indexer_table_stride * sg.request + logical);
    prefetch_l2(p.ki_data + int64_t(phys) * p.ki_data_stride, kPageDataBytes);
    prefetch_l2(p.ki_scale + int64_t(phys) * p.ki_scale_stride, kPageScaleBytes);
  }
}
// The KI buffers a CTA's range streams through (page k: buffer k % depth, fill k / depth): a pure function of the range.
__device__ __forceinline__ int ki_depth(const ScoreWork &w) { return w.pages <= kKiDeepMaxPages ? kKiBufs : kKiBufsLong; }
// One KI page (data by TMA, scales by a bulk copy) into the buffer of range page k.
__device__ __forceinline__ void load_ki_page(const Params &p, const KiRing &ki, int k, int physical, uint64_t policy,
                                             int depth) {
  const int b = k % depth;
  const uint32_t dst = ki.buffer(b), bar = ki.full_bar(b);
  mbar_arrive_expect_tx(bar, kKiPageStride);
  tma_load_3d(dst, &p.tm_ki, 0, 0, physical, bar, policy);
  bulk_g2s(dst + kPageDataBytes, p.ki_scale + int64_t(physical) * p.ki_scale_stride, kPageScaleBytes, bar, policy);
}

// The segments' QI tiles (8 rows each: the products run at N = 8) from the arena copy kQi8 of the QI rows (written by
// the FIN stage kernel, complete at this stage's wait: the persistent kernel polled the QI finishers' tagged records,
// whose payload is these bytes), thread = 8-byte piece (dims 8 m .. 8 m + 7 of row r), at most one per worker thread;
// then a proxy fence for the tensor cores and the worker barrier.
constexpr int kQiRecs = kRows * (kHeadDim / 8);  // 128 per request
static_assert(kMaxScoreSegs * kQiRecs <= kWorkerThreads, "one QI piece per worker thread");
template <bool kDiag>
__device__ __forceinline__ void stage_qi_tiles(const Params &p, const Deadline<kDiag> &dl, uint8_t *scratch,
                                               const ScoreWork &w, int tid) {
  static_assert(kQiTileBytes == kRows * 128, "the QI tile holds exactly the request's rows");
  if (tid < w.segs * kQiRecs) {
    const int s = tid / kQiRecs, rec = tid % kQiRecs, r = rec / (kHeadDim / 8), m = rec % (kHeadDim / 8);
    const uint2 v = ld_cg_64(p.arena + arena::kQi8 + size_t(kRows * w.seg[s].request + r) * kHeadDim + 8 * m);
    *reinterpret_cast<uint2 *>(scratch + kQiTile + s * kQiTileBytes + sw128_offset(r, 8 * m)) = v;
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

// The warp's maximum of one FP32 value (exact; NaN inputs are ignored, as fmaxf does).
__device__ __forceinline__ float redux_max_f32(float x) {
  float r;
  asm volatile("redux.sync.max.f32 %0, %1, 0xffffffff;" : "=f"(r) : "f"(x));
  return r;
}

// The group's per-page side duties sit on the warps of sub-partitions 2 and 3 (warp gw of a group runs on
// sub-partition gw): sub-partitions 0 and 1 also run the two SCORE issue threads (MMA warp, producer warp). The
// refill of the KI buffers on warp 2 + (group & 1), the cross-warp combine of the page maxima on the other one.
__device__ __forceinline__ int refill_warp(int group) { return 2 + (group & 1); }
__device__ __forceinline__ int combine_warp(int group) { return 3 - (group & 1); }

// The accumulator of one page (lane = key, column = row) reduced to the 8 rows' maxima: per warp by
// redux.sync, across the group's four warps through shared memory (maxima buffer buf = the parity of the
// group's page count: the next write of the same buffer follows the group barrier of the group's next
// page, which every reader of this one has passed); one score record per row.
template <bool kDiag>
__device__ __forceinline__ void reduce_page(const Params &p, uint8_t *scratch, uint32_t acc, int group, int gw,
                                            int lane, int gtid, int request, int page, uint32_t buf, uint32_t tag,
                                            long long &t_bar) {
  uint32_t v[8];
  tmem_ld8(acc, v);
  float *const set =
      reinterpret_cast<float *>(scratch + kScoreMaxima) + (int(buf) * kGroups + group) * kGroupWarps * kRows;
  // The eight rows' maxima over the warp's 32 keys: eight independent warp reductions (redux.sync.max.f32, exact; the
  // results are warp-uniform), stored by lane 0 as two 16-byte words.
  float r[kRows];
#pragma unroll
  for (int j = 0; j < kRows; ++j) r[j] = redux_max_f32(__uint_as_float(v[j]));
  if (lane == 0) {
    float4 *const mine = reinterpret_cast<float4 *>(set + gw * kRows);
    mine[0] = make_float4(r[0], r[1], r[2], r[3]);
    mine[1] = make_float4(r[4], r[5], r[6], r[7]);
  }
  tc_fence_before();
  long long t0 = 0;
  if constexpr (kDiag) t0 = clock64();
  group_sync(group);
  if constexpr (kDiag) t_bar += clock64() - t0;
  if (gw == combine_warp(group) && lane < kRows) {
    const float m = fmaxf(fmaxf(set[lane], set[kRows + lane]), fmaxf(set[2 * kRows + lane], set[3 * kRows + lane]));
    st_rec64(score_rec(p, kRows * request + lane, page), __float_as_uint(m), tag);
  }
}

// The producer lane: the first kKiBufs pages of the range (the groups refill their buffers); the SCORE stage kernel's
// ring region holds nothing else (the persistent kernel waited for PROJ's ring slots), the side buffers once the
// workers left the scratch (side_free). Pages that may hold rows written by this call wait for the FIN stage kernel
// (stage_wait; the persistent kernel's KiReady acquire); the earlier pages are copied before it.
template <bool kDiag>
__device__ __forceinline__ void produce_score(const Params &p, const Deadline<kDiag> &dl, const KiRing &ki,
                                              const ScoreWork &w, const int (&kv)[kBatch], const int *pages,
                                              uint32_t side_free) {
  if (w.pages == 0) return;
  const uint64_t policy = l2_evict_first();
  // The range's first fills, then its pages depth .. depth + kKiHeadPages - 1 into L2 (the SM's bulk-copy engine
  // takes its requests in order: the hints queue behind the fills the workers wait for, and still precede the groups'
  // first refills). Pages that may hold this call's rows are left to their loads after the stage wait.
  const int depth = ki_depth(w);
  bool ki_ready = false;
  const int n = min(w.pages, depth);
  // (Non-mega: the side buffers' scratch holds nothing else in the SCORE stage kernel: no side_free wait before them.)
  (void)side_free;
  for (int k = 0; k < n; ++k) {
    const ScoreSeg &sg = w.seg[page_seg(w, k)];
    if (!ki_ready && sg.first + (k - sg.local) >= new_row_page(kv[sg.request])) {
      stage_wait();  // the FIN stage's KI rows (generic stores read by the async proxy)
      fence_proxy_async_global();
      ki_ready = true;
    }
    load_ki_page(p, ki, k, pages[k], policy, depth);
  }
  const int nh = w.pages >= kKiHeadMinPages ? min(w.pages, depth + kKiHeadPages) : 0;
  for (int k = depth; k < nh; ++k) {
    const ScoreSeg &sg = w.seg[page_seg(w, k)];
    if (sg.first + (k - sg.local) >= new_row_page(kv[sg.request])) continue;
    prefetch_l2(p.ki_data + int64_t(pages[k]) * p.ki_data_stride, kPageDataBytes);
    prefetch_l2(p.ki_scale + int64_t(pages[k]) * p.ki_scale_stride, kPageScaleBytes);
  }
}

// An issue thread over two worker groups (g0, g0 + 1), in readiness order: page n of group g (operand and
// accumulator stage n % 2) is multiplied once the group's four warps decoded it (dq_ready), committed to
// mma_done. A group's pages are issued in order; the two groups do not wait for each other.
template <bool kDiag>
__device__ __forceinline__ void issue_score(const Params &p, const Deadline<kDiag> &dl, uint32_t tmem,
                                            uint32_t scratch_u32, const ScoreWork &w, uint32_t dq_ready,
                                            uint32_t mma_done, int g0) {
  int np[2], count[2] = {0, 0};
#pragma unroll
  for (int j = 0; j < 2; ++j) np[j] = w.pages > g0 + j ? (w.pages - (g0 + j) + kGroups - 1) / kGroups : 0;
  // The QI tile of page k: segment 0's, or segment 1's from k = boundary on.
  const int boundary = w.segs > 1 ? w.seg[1].local : 0x7fffffff;
  const uint64_t qi0 = sw128_desc(scratch_u32 + kQiTile), qi1 = sw128_desc(scratch_u32 + kQiTile + kQiTileBytes);
  while (count[0] < np[0] || count[1] < np[1]) {
    bool issued = false;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int g = g0 + j;
      const uint32_t n = uint32_t(count[j]), k2 = n & 1u, bar = 8u * (2u * uint32_t(g) + k2);
      if (count[j] >= np[j] || !mbar_test(dq_ready + bar, (n >> 1) & 1u)) continue;
      issued = true;
      tc_fence_after();
      const uint32_t a = tmem + kTmemScoreA + uint32_t(64 * g) + 32u * k2;
      const uint32_t d = tmem + kTmemScoreAcc + uint32_t(2 * kScoreN * g) + uint32_t(kScoreN) * k2;
      const uint64_t qi = g + kGroups * int(n) >= boundary ? qi1 : qi0;  // page g + kGroups n of the range
#pragma unroll
      for (int k = 0; k < kHeadDim / 32; ++k) mma_f8_ts<kScoreN>(d, a + uint32_t(8 * k), qi + uint64_t(2 * k), k != 0);
      tc_commit(mma_done + bar);
      ++count[j];
    }
    // Nothing decoded yet: a short back-off instead of a tight poll (the issue thread shares its sub-partition with one
    // warp of every worker group; a product is waited only after the group's next decode).
    if (!issued) __nanosleep(20);
    dl.check(p, 0x720u + uint32_t(g0), uint64_t(count[0]), uint64_t(count[1]));
  }
}

// A worker group (4 warps, 128 threads: thread gtid = key) over its pages (k = group, group + 4, ..): per page
// wait for its data (buffer k % kKiBufs, phase (k / kKiBufs) & 1), decode into operand stage n % 2 (n = the group's
// page count), signal the issue thread (dq_ready), then reduce the previous page (its product ran while this one was
// decoded). The reduce's group barrier (an explicit one for the group's first page) follows every warp's decode of
// page k: one thread (lane 0 of refill_warp(group)) then refills the buffer with page k + kKiBufs (one TMA box + one
// bulk copy, as the producer's first fills). Operand stage n % 2 is rewritten only after page n - 2's product was
// waited (before page n - 2's reduce), accumulator n % 2 only after page n - 2 was reduced (before the decode of page
// n).
template <bool kDiag>
__device__ __forceinline__ void score_group(const Params &p, const Deadline<kDiag> &dl, const KiRing &ki,
                                            uint8_t *scratch, uint32_t tmem, const ScoreWork &w,
                                            const int (&kv)[kBatch], const int *pages, uint32_t dq_ready, uint32_t mma_done,
                                            uint32_t tag, int group, int gw, int lane, uint32_t table_bar,
                                            uint64_t done_target) {
  if (w.pages == 0) return;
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
  const int fresh0 = new_row_page(kv[request0]), fresh1 = new_row_page(kv[request1]);
  const uint64_t policy = l2_evict_first();
  const int npages = w.pages;  // in a register (the loop's asm statements would reload the shared copy)
  const bool refiller = gw == refill_warp(group) && lane == 0;
  bool ki_ready = false;
  bool table_ready = false;  // the range's whole page table landed (table_bar: the refills read past the head)
  // The stage's tail (non-mega): once half of the SCORE CTAs are done (their arrivals on the SCORE-local counter
  // kCntScoreDone, one per CTA and call: target = the call's base + kGrid / 2), the refill lane of a CTA that is still
  // streaming also brings its group's next page of the same buffer into L2 (a hint behind its refill copy): the late
  // CTAs keep twice the pages in flight while the HBM bandwidth released by the finished CTAs is free.
  const uint64_t *done_word = Counter::at(p.arena, arena::kCntScoreDone).word;
  bool deep = false;
  uint32_t count = 0u;
  int prev_page = 0, prev_request = 0;
  // Diagnostics (thread 0 of the CTA): cycles of the loop, waiting for page data, for the products, at the
  // reduce's group barrier.
  const bool diag_thread = kDiag && gtid == 0 && group == 0;
  long long t_loop = 0, t_data = 0, t_mma = 0, t_bar = 0;
  if constexpr (kDiag) t_loop = clock64();
  const int depth = ki_depth(w);
  int b = group;       // k % depth, advanced by kGroups per page
  uint32_t fill = 0u;  // k / depth
  for (int k = group; k < npages; k += kGroups, ++count) {
    const uint32_t buf = ki.buffer(b);
    long long t0 = 0;
    if constexpr (kDiag) t0 = clock64();
    mbar_wait<kDiag>(p, dl, 0x31bu, ki.full_bar(b), fill & 1u);
    if constexpr (kDiag) t_data += clock64() - t0;
    const uint32_t k2 = count & 1u;
    decode_page(buf, gtid, operand + 32u * k2);
    tc_fence_before();
    __syncwarp();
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
      group_sync(group);  // the group's first page: every warp has decoded it
    }
    // Every warp of the group has decoded page k (the barrier above): its buffer takes page k + kKiBufs.
    const int kn = k + depth;
    if (refiller && kn < npages) {
      if (!table_ready) {
        mbar_wait<kDiag>(p, dl, 0x742u, table_bar, 0u);
        table_ready = true;
      }
      const bool s1 = kn >= boundary;
      if (!ki_ready && kn + (s1 ? shift1 : shift0) >= (s1 ? fresh1 : fresh0)) {
        // Pages that may hold this call's rows: the FIN stage kernel is complete (generic stores read by the async
        // proxy; this worker thread waited before its QI tiles already).
        stage_wait();
        fence_proxy_async_global();
        ki_ready = true;
      }
      load_ki_page(p, ki, kn, pages[kn], policy, depth);
      if (!deep && (count & 7u) == 0u) deep = ld_relaxed_u64(done_word) >= done_target;
      const int kp = kn + depth;
      if (deep && kp < npages) {
        const bool sp = kp >= boundary;
        if (kp + (sp ? shift1 : shift0) < (sp ? fresh1 : fresh0)) {  // (pages that may hold this call's rows: no)
          prefetch_l2(p.ki_data + int64_t(pages[kp]) * p.ki_data_stride, kPageDataBytes);
          prefetch_l2(p.ki_scale + int64_t(pages[kp]) * p.ki_scale_stride, kPageScaleBytes);
        }
      }
    }
    __syncwarp();  // the refill lane rejoins its warp before the next page's tcgen05.st.sync.aligned
    const bool s1 = k >= boundary;
    prev_page = k + (s1 ? shift1 : shift0);
    prev_request = s1 ? request1 : request0;
    b += kGroups;
    if (b >= depth) {
      b -= depth;
      ++fill;
    }
  }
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
  // Diagnostics: group 0's (thread 0) cycles / 2 waiting for KI data (id 20) and for the products (id 21), as
  // durations from the CTA's entry stamp.
  // (ids 20 / 21 stamp the front end: see the kernel)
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
// ---- the selections of the TOPK_ATTN stage kernel (TOPK and ATTN of a row on the CTA that computes the row's splits) --
// A selection's shared memory (sel_*: from its base): the topk::Scratch, the 16 selected ids and, for a row of at most
// kSelShortMax ranked pages, its page-table entries (copied before the stage wait: an input); a longer row gathers its
// selected entries from the page table itself after the selection (one L2 hint for the table before the stage wait).
constexpr uint32_t kSelIds = (uint32_t(sizeof(topk::Scratch)) + 127u) / 128u * 128u;
constexpr uint32_t kSelTable = kSelIds + 128u;
constexpr int kSelShortMax = kWorkerThreads;
constexpr uint32_t kSelBytes = (kSelTable + uint32_t(kSelShortMax + 1) * 4u + 1023u) / 1024u * 1024u;
__host__ __device__ constexpr bool sel_short(int visible) { return visible - 1 <= kSelShortMax; }
__device__ __forceinline__ const int *row_table(const Params &p, int row) {
  return p.kv_indices + p.kv_table_stride * (row / kRows);
}
// Before the stage wait, threads tid of nthreads: a short row's page-table entries into the selection's table (cp.async,
// committed by the caller), a long row's table into L2 (one bulk hint).
__device__ __forceinline__ void sel_table(const Params &p, uint8_t *sel, int row, int visible, int tid, int nthreads) {
  const int *table = row_table(p, row);
  if (sel_short(visible)) {
    const uint32_t dst = smem_u32(sel + kSelTable);
    for (int i = tid; i < visible; i += nthreads) cp_async_4(dst + 4u * uint32_t(i), table + i);
  } else if (tid == 0) {
    const uint64_t a0 = reinterpret_cast<uint64_t>(table) & ~uint64_t(15);
    const uint64_t a1 = (reinterpret_cast<uint64_t>(table + visible) + 15) & ~uint64_t(15);
    prefetch_l2(reinterpret_cast<const void *>(a0), uint32_t(a1 - a0));
  }
}
// The exact selection of one row on kT threads (thread tid of them, named barrier bar) over its score records (written
// by the SCORE stage kernel, complete at the caller's stage wait: no tag polling): the 16 ids (selected logical pages,
// ascending, -1 padded) in the selection's shared memory, visible to the kT threads when this returns.
template <int kT>
__device__ __forceinline__ void sel_row(const Params &p, uint8_t *sel, int row, int visible, int tid, uint32_t bar) {
  topk::select<kT>(score_rec(p, row, 0), 0u, false, visible, *reinterpret_cast<topk::Scratch *>(sel),
                   reinterpret_cast<int *>(sel + kSelIds), tid, bar);
}
// Slot `slot`'s selected page {logical, physical} of a selection (every selecting thread passed its last barrier, and the
// table copies are complete: select waited them).
__device__ __forceinline__ int2 sel_page(const Params &p, const uint8_t *sel, int row, int visible, int slot) {
  const int logical = reinterpret_cast<const int *>(sel + kSelIds)[slot];
  const int physical = logical < 0            ? -1
                       : sel_short(visible) ? reinterpret_cast<const int *>(sel + kSelTable)[logical]
                                            : __ldg(row_table(p, row) + logical);
  return make_int2(logical, physical);
}

}  // namespace attention_b25_32::ATTENTION_NS::score
