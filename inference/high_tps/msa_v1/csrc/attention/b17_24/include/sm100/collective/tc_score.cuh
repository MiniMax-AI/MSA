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

namespace attention_b17_24::ATTENTION_NS::score {

// Byte offset of (token, 16-byte quarter) inside a 128B-swizzled 64-byte-row page.
__device__ __forceinline__ int swizzled_page_offset(int token, int quarter) {
  return (token >> 1) * 128 + ((((token & 1) * 4 + quarter) ^ ((token >> 1) & 7)) * 16);
}
// The segment of page k of the CTA's range (score_work: at most two, in range order).
__device__ __forceinline__ int page_seg(const ScoreWork &w, int k) { return w.segs > 1 && k >= w.seg[1].local ? 1 : 0; }
// Page scores: FP32 [kTokens rows][kMaxPages pages] (the record region's first half), written by SCORE and read by the
// ATTN stage's TOPK after its stage wait (no tag: the SCORE stage kernel completed at the boundary).
__device__ __forceinline__ uint8_t *score_rec(const Params &p, int row, int page) {
  return p.arena + arena::kScoreRec + (size_t(row) * kMaxPages + page) * 4;
}

// The KI page buffers: page k of the CTA's range uses buffer k % span (span = kGroups x the range's depth; the ring's
// region, then the side buffers in the scratch), its fill u = k / span completing phase u of the buffer's full barrier.
// The producer's first fill covers pages 0 .. span - 1 (phase 0); later pages are copied into the buffer by one thread
// of the owning group (TMA data + bulk scales, the same transaction count) once the group's barrier has closed every
// warp's decode of the buffer's previous page.
struct KiRing {
  uint32_t ring_base, side_base, full;
  __device__ __forceinline__ uint32_t buffer(int b) const {
    return b < kKiRingBufs ? ring_base + uint32_t(b) * kKiPageStride : side_base + uint32_t(b - kKiRingBufs) * kKiPageStride;
  }
  __device__ __forceinline__ uint32_t full_bar(int b) const { return full + 8u * uint32_t(b); }
};
// One KI page (data by TMA, scales by a bulk copy) into KI buffer b (one phase of its full barrier).
__device__ __forceinline__ void load_ki_buffer(const Params &p, const KiRing &ki, int b, int physical, uint64_t policy) {
  const uint32_t dst = ki.buffer(b), bar = ki.full_bar(b);
  mbar_arrive_expect_tx(bar, kKiPageStride);
  tma_load_3d(dst, &p.tm_ki, 0, 0, physical, bar, policy);
  bulk_g2s(dst + kPageDataBytes, p.ki_scale + int64_t(physical) * p.ki_scale_stride, kPageScaleBytes, bar, policy);
}
// The producer's first fill: range page k (k below the buffers in use) into buffer k.
__device__ __forceinline__ void load_ki_page(const Params &p, const KiRing &ki, int k, int physical, uint64_t policy) {
  load_ki_buffer(p, ki, k % kKiBufs, physical, policy);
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

// The accumulator of one page (lane = key, column = row) reduced to the 8 rows' maxima: per warp by
// redux.sync (eight independent warp-wide FP32 maxima), across the group's four warps through shared memory (maxima
// buffer buf = the parity of the page's group-local index: the next write of the same buffer follows the group barrier
// of the group's next reduce, which every reader of this one has passed); one score record per row.
__device__ __forceinline__ float warp_max_f32(uint32_t v) {
  float r;
  asm volatile("redux.sync.max.f32 %0, %1, 0xffffffff;" : "=f"(r) : "f"(__uint_as_float(v)));
  return r;
}
template <bool kDiag>
__device__ __forceinline__ void reduce_page(const Params &p, uint8_t *scratch, uint32_t acc, int group, int gw,
                                            int lane, int gtid, int request, int page, uint32_t buf, uint32_t tag,
                                            long long &t_bar) {
  uint32_t v[8];
  tmem_ld8(acc, v);
  float *const set =
      reinterpret_cast<float *>(scratch + kScoreMaxima) + (int(buf) * kGroups + group) * kGroupWarps * kRows;
  // The warp's maximum of each column (row) over its 32 keys; lane 0 stores the eight (32 contiguous bytes).
  float z[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) z[j] = warp_max_f32(v[j]);
  if (lane == 0) {
    float4 *dst = reinterpret_cast<float4 *>(set + gw * kRows);
    dst[0] = make_float4(z[0], z[1], z[2], z[3]);
    dst[1] = make_float4(z[4], z[5], z[6], z[7]);
  }
  tc_fence_before();
  long long t0 = 0;
  if constexpr (kDiag) t0 = clock64();
  group_sync(group);
  if constexpr (kDiag) t_bar += clock64() - t0;
  if (gtid < kRows) {
    const float m = fmaxf(fmaxf(set[gtid], set[kRows + gtid]), fmaxf(set[2 * kRows + gtid], set[3 * kRows + gtid]));
    *reinterpret_cast<float *>(score_rec(p, kRows * request + gtid, page)) = m;
    (void)tag;
  }
}

// The producer lane: the first fill of the range's KI buffers (the groups refill them); the SCORE stage kernel's ring
// region holds nothing else (the persistent kernel waited for PROJ's ring slots), the side buffers once the workers
// left the scratch (side_free). Pages that may hold rows written by this call wait for the FIN stage kernel
// (stage_wait; the persistent kernel's KiReady acquire); the earlier pages are copied before it.
template <bool kDiag>
__device__ __forceinline__ void produce_score(const Params &p, const Deadline<kDiag> &dl, const KiRing &ki,
                                              const ScoreWork &w, const int (&kv)[kBatch], const int *pages,
                                              uint32_t side_free) {
  if (w.pages == 0) return;
  const uint64_t policy = l2_evict_first();
  bool ki_ready = false;
  const int n = min(w.pages, kGroups * (w.pages > kKiLongRangePages ? kKiDepthLong : kKiBufsPerGroup));
  for (int k = 0; k < n; ++k) {
    if (k == kKiRingBufs) mbar_wait_lane<kDiag>(p, dl, 0x319u, side_free, 0u);
    const ScoreSeg &sg = w.seg[page_seg(w, k)];
    if (!ki_ready && sg.first + (k - sg.local) >= new_row_page(kv[sg.request])) {
      stage_wait();  // the FIN stage's KI rows (generic stores read by the async proxy)
      fence_proxy_async_global();
      ki_ready = true;
    }
    load_ki_page(p, ki, k, pages[k], policy);
  }
}

// An issue thread over two worker groups (g0, g0 + 1), in readiness order: page n of group g (operand and
// accumulator stage n % kScoreStages, barrier phase (n / kScoreStages) & 1) is multiplied once the group's four warps
// decoded it (dq_ready), committed to mma_done. A group's pages are issued in order; the two groups do not wait for
// each other.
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
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int g = g0 + j;
      const uint32_t n = uint32_t(count[j]), k2 = n % uint32_t(kScoreStages);
      const uint32_t bar = 8u * (uint32_t(kScoreStages * g) + k2);
      if (count[j] >= np[j] || !mbar_test(dq_ready + bar, (n / uint32_t(kScoreStages)) & 1u)) continue;
      tc_fence_after();
      const uint32_t a = tmem + kTmemScoreA + kTmemScoreGroupA * uint32_t(g) + 32u * k2;
      const uint32_t d = tmem + kTmemScoreAcc + kTmemScoreGroupAcc * uint32_t(g) + uint32_t(kScoreN) * k2;
      const uint64_t qi = g + kGroups * int(n) >= boundary ? qi1 : qi0;  // page g + kGroups n of the range
#pragma unroll
      for (int k = 0; k < kHeadDim / 32; ++k) mma_f8_ts<kScoreN>(d, a + uint32_t(8 * k), qi + uint64_t(2 * k), k != 0);
      tc_commit(mma_done + bar);
      ++count[j];
    }
    dl.check(p, 0x720u + uint32_t(g0), uint64_t(count[0]), uint64_t(count[1]));
  }
}

// A worker group (4 warps, 128 threads: thread gtid = key) over its pages (k = group, group + 4, ..): per page
// wait for its data (buffer k % span, phase k / span), decode into operand stage n % 3 (n = the group's page count),
// signal the issue thread (dq_ready), reduce page n - 2 (its product ran while pages n - 1 and n were decoded), then
// one thread refills the buffer with page k + span: the reduce's group barrier (an explicit one for the first two
// pages) closes every warp's decode of page k. Operand stage n % 3 is rewritten only after page n - 3's product was
// waited (in page n - 1's reduce), accumulator n % 3 only after page n - 3 was reduced (each warp's reduce precedes its
// dq_ready arrival for page n); a stage's barrier phase is waited before the stage is reused, so no phase is ever
// skipped, and a buffer's next fill is issued only after its current phase was waited by every warp of the group.
template <bool kDiag>
__device__ __forceinline__ void score_group(const Params &p, const Deadline<kDiag> &dl, const KiRing &ki,
                                            uint8_t *scratch, uint32_t tmem, const ScoreWork &w,
                                            const int (&kv)[kBatch], const int *pages, uint32_t dq_ready, uint32_t mma_done,
                                            uint32_t tag, int group, int gw, int lane) {
  if (w.pages == 0) return;
  const int gtid = gw * 32 + lane;
  const uint32_t quadrant = uint32_t(32 * gw) << 16;
  const uint32_t operand = tmem + kTmemScoreA + kTmemScoreGroupA * uint32_t(group) + quadrant;
  const uint32_t acc = tmem + kTmemScoreAcc + kTmemScoreGroupAcc * uint32_t(group) + quadrant;
  const uint32_t bars = 8u * uint32_t(kScoreStages * group);
  // The range's segments in registers: page k belongs to segment 1 from k = boundary on; its logical page is
  // k + shift, its first page that may hold this call's rows fresh.
  const int boundary = w.segs > 1 ? w.seg[1].local : 0x7fffffff;
  const int request0 = w.seg[0].request, shift0 = w.seg[0].first - w.seg[0].local;
  const int request1 = w.segs > 1 ? w.seg[1].request : request0;
  const int shift1 = w.segs > 1 ? w.seg[1].first - w.seg[1].local : shift0;
  const int fresh0 = new_row_page(kv[request0]), fresh1 = new_row_page(kv[request1]);
  const uint64_t policy = l2_evict_first();
  const int npages = w.pages;  // in a register (the loop's asm statements would reload the shared copy)
  const int depth = npages > kKiLongRangePages ? kKiDepthLong : kKiBufsPerGroup;  // pages in flight per group
  const int span = kGroups * depth;  // KI buffers in use (as the producer's first fill)
  // The refilling thread: warp 1's lane 0 (warp 0's first eight lanes store the score records).
  const bool refiller = gtid == 32;
  bool ki_ready = false;
  uint32_t count = 0u;
  // The two pages decoded but not yet reduced: [0] the older (n - 2 at iteration n), [1] the newer.
  int lag_page[2] = {0, 0}, lag_request[2] = {0, 0};
  // Diagnostics (thread 0 of the CTA): cycles of the loop, waiting for page data, for the products, at the
  // reduce's group barrier.
  const bool diag_thread = kDiag && gtid == 0 && group == 0;
  long long t_loop = 0, t_data = 0, t_mma = 0, t_bar = 0;
  if constexpr (kDiag) t_loop = clock64();
  // Page n of the group: wait for its product (its stage is decoded into again only after this wait), then reduce it
  // (maxima buffer: the parity of n).
  auto reduce_lagged = [&](uint32_t n, int request, int page) {
    const uint32_t kp = n % uint32_t(kScoreStages);
    long long tw = 0;
    if constexpr (kDiag) tw = clock64();
    mbar_wait<kDiag>(p, dl, 0x730u + uint32_t(group), mma_done + bars + 8u * kp, (n / uint32_t(kScoreStages)) & 1u);
    if constexpr (kDiag) t_mma += clock64() - tw;
    tc_fence_after();
    reduce_page<kDiag>(p, scratch, acc + uint32_t(kScoreN) * kp, group, gw, lane, gtid, request, page, n & 1u, tag,
                       t_bar);
  };
  int b = group;        // k % span, advanced by kGroups per page
  uint32_t fill = 0u;   // k / span: the phase of buffer b's full barrier that page k completes
  for (int k = group; k < npages; k += kGroups, ++count) {
    const uint32_t buf = ki.buffer(b);
    long long t0 = 0;
    if constexpr (kDiag) t0 = clock64();
    mbar_wait<kDiag>(p, dl, 0x31bu, ki.full_bar(b), fill & 1u);
    if constexpr (kDiag) t_data += clock64() - t0;
    const uint32_t k2 = count % uint32_t(kScoreStages);
    decode_page(buf, gtid, operand + 32u * k2);
    tc_fence_before();
    __syncwarp();
    if (lane == 0) mbar_arrive(dq_ready + bars + 8u * k2);
    // Page n - 2 (its product ran while pages n - 1 and n were decoded). Its group barrier also closes every warp's
    // decode of page k (the group's first two pages take an explicit one).
    if (count >= 2u)
      reduce_lagged(count - 2u, lag_request[0], lag_page[0]);
    else
      group_sync(group);
    // Buffer b is read by the whole group: page k + span into it (pages that may hold rows written by this call wait
    // for every KI finisher; their generic stores precede the TMA's async-proxy reads).
    const int kn = k + span;
    if (refiller && kn < npages) {
      const bool s1 = kn >= boundary;
      if (!ki_ready && kn + (s1 ? shift1 : shift0) >= (s1 ? fresh1 : fresh0)) {
        stage_wait();  // the FIN stage's KI rows (this worker thread waited before its QI tiles already)
        fence_proxy_async_global();
        ki_ready = true;
      }
      load_ki_buffer(p, ki, b, pages[kn], policy);
    }
    const bool s1 = k >= boundary;
    lag_page[0] = lag_page[1];
    lag_request[0] = lag_request[1];
    lag_page[1] = k + (s1 ? shift1 : shift0);
    lag_request[1] = s1 ? request1 : request0;
    b += kGroups;
    if (b >= span) {
      b -= span;
      ++fill;
    }
  }
  // The last two pages (or the only one).
  if (count >= 2u) reduce_lagged(count - 2u, lag_request[0], lag_page[0]);
  if (count >= 1u) reduce_lagged(count - 1u, lag_request[1], lag_page[1]);
  // (Diagnostics: id 21 holds FINAL's first observation; its loop timers are unused.)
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
// Rows with more visible pages look their selected physical pages up directly (topk_row).
constexpr int kDirectTablePages = 2048;
static_assert(kIds + 64 <= kTopkTable && kTopkTable + kMaxPages * 4 <= kQiTile, "the TopK page table fits");
// The TopK record of (row, slot): {logical, physical} in the first 8 of its 16 bytes (the TOPK -> ATTN handoff of every
// row: the persistent kernel kept a primary row's selection in shared memory and published an overflow row's as tagged
// records). physical = -1 for a primary row that sees at most kTopK pages: the ATTN stage streams those pages straight
// from the page table (attn::produce_row_pages, direct).
__device__ __forceinline__ uint8_t *topk_record(const Params &p, int row, int slot) {
  return p.arena + arena::kTopkRec + (size_t(row) * kTopK + slot) * 16;
}
__device__ __forceinline__ void put_topk_record(const Params &p, int row, int slot, int logical, int physical) {
  *reinterpret_cast<int2 *>(topk_record(p, row, slot)) = make_int2(logical, physical);
}
// The row's page-table entries (logical -> physical) into shared memory by cp.async (an input: issued before the stage
// wait where its region is free), unless the row takes the short cut (a primary row with at most kTopK visible pages)
// or looks its selected entries up directly (more than kDirectTablePages visible pages). Thread t of n.
__device__ __forceinline__ bool topk_copies_table(int visible, bool primary) {
  return !(primary && visible <= kTopK) && visible <= kDirectTablePages;
}
__device__ __forceinline__ void topk_table(const Params &p, uint8_t *scratch, uint32_t table_off, int row, int kv,
                                           bool primary, int t, int n) {
  const int visible = visible_pages(kv, row % kRows);
  if (!topk_copies_table(visible, primary)) return;
  const int *table = p.kv_indices + p.kv_table_stride * (row / kRows);
  const uint32_t dst = smem_u32(scratch + table_off);
  for (int i = t; i < visible; i += n) cp_async_4(dst + 4u * uint32_t(i), table + i);
  cp_async_commit();
}
// The merged TOPK + ATTN stage's CTA-local handoff of a selection: slots first .. first + n - 1 into logical / physical
// (shared memory, index slot - first) with one `done` arrival per slot; publish: kv_block_indexes and the arena record
// (the row's one publishing CTA). The default (n = 0, publish) is the TOPK stage's form.
struct SelSink {
  int *logical = nullptr, *physical = nullptr;
  int first = 0, n = 0;
  uint32_t done = 0u;
  bool publish = true;
};
__device__ __forceinline__ void sel_out(const Params &p, const SelSink &sk, int row, int slot, int logical, int physical) {
  if (sk.publish) {
    p.kv_block_indexes[row * kTopK + slot] = logical;
    put_topk_record(p, row, slot, logical, physical);
  }
  if (slot >= sk.first && slot < sk.first + sk.n) {
    sk.logical[slot - sk.first] = logical;
    sk.physical[slot - sk.first] = physical;
    mbar_arrive(sk.done);
  }
}
// All 512 worker threads, after the stage wait (the SCORE stage's score records: no tag polling) and the row's
// topk_table: the exact selection over the row's score records, then kv_block_indexes and the selection records (slots
// ascending, -1 padded: the valid slots form a prefix).
template <bool kDiag, bool kPrimary>
__device__ __forceinline__ void topk_row(const Params &p, uint8_t *scratch, int row, int kv, uint32_t tag, int tid,
                                         const SelSink &sk = SelSink{}) {
  int *ids = reinterpret_cast<int *>(scratch + kIds);
  auto &rt = *reinterpret_cast<topk::Scratch *>(scratch + kTopkScratch);
  const int r = row % kRows, visible = visible_pages(kv, r);
  // A primary row that sees at most kTopK pages selects all of them (pages 0 .. visible - 1, -1 padded): no selection
  // (the ATTN stage streams them from the page table).
  if constexpr (kPrimary) {
    if (visible <= kTopK) {
      if (tid < kTopK) sel_out(p, sk, row, tid, tid < visible ? tid : -1, -1);
      return;
    }
  }
  const int *table = p.kv_indices + p.kv_table_stride * (row / kRows);
  const bool direct_table = visible > kDirectTablePages;
  topk::select(score_rec(p, row, 0), tag, false, visible, rt, ids);
  if constexpr (kPrimary) trace<kDiag>(p, 8, tid);  // diagnostics (reported id): the primary row's selection searched
  if (!direct_table) cp_async_wait_all();
  worker_sync();
  if (tid < kTopK) {
    const int logical = ids[tid];
    const int physical = logical < 0 ? -1
                         : direct_table ? int(ldg_nc_u32(table + logical))
                                        : reinterpret_cast<const int *>(scratch + kTopkTable)[logical];
    sel_out(p, sk, row, tid, logical, physical);
  }
}

// ---- Two rows at once (an overflow owner): the primary row on the first half of the worker warps (h = 0), the overflow
// row on the second (h = 1), each with its own scratch, ids and page-table copy and named barrier (kBar): topk_row's
// work on 256 threads (htid = the half's thread index). ----
constexpr int kPairRankedPages = topk::half::kMaxW * topk::half::kThreads;  // 4096 ranked pages a row
constexpr uint32_t kHalfIds = (uint32_t(sizeof(topk::half::Scratch)) + 15u) / 16u * 16u;
constexpr uint32_t kHalfScratch0 = 0, kHalfTable0 = kTopkTable, kHalfTable1 = kTopkTable + kDirectTablePages * 4;
constexpr uint32_t kHalfScratch1 = kHalfTable1 + kDirectTablePages * 4;
static_assert(kHalfScratch0 + kHalfIds + 64 <= kHalfTable0, "half 0's scratch and ids fit before the page tables");
static_assert(kHalfScratch1 % 16 == 0 && kHalfScratch1 + kHalfIds + 64 <= 40960u,
              "half 1's scratch and ids fit below 40960 (the TOPK stage's scratch)");
template <bool kDiag, bool kPrimary, int kBar>
__device__ __forceinline__ void topk_row_half(const Params &p, uint8_t *scratch, int row, int kv, uint32_t tag, int htid,
                                              int h, const SelSink &sk = SelSink{}) {
  const uint32_t base = h == 0 ? kHalfScratch0 : kHalfScratch1, table_off = h == 0 ? kHalfTable0 : kHalfTable1;
  int *ids = reinterpret_cast<int *>(scratch + base + kHalfIds);
  auto &rt = *reinterpret_cast<topk::half::Scratch *>(scratch + base);
  const int r = row % kRows, visible = visible_pages(kv, r);
  if constexpr (kPrimary) {
    if (visible <= kTopK) {  // as topk_row: no selection, the ATTN stage streams the pages directly
      if (htid < kTopK) sel_out(p, sk, row, htid, htid < visible ? htid : -1, -1);
      return;
    }
  }
  const int *table = p.kv_indices + p.kv_table_stride * (row / kRows);
  const bool direct_table = visible > kDirectTablePages;
  topk::half::select<kBar>(score_rec(p, row, 0), tag, false, visible, rt, ids, htid);
  if (!direct_table) cp_async_wait_all();
  topk::half::hsync<kBar>();
  if (htid < kTopK) {
    const int logical = ids[htid];
    const int physical = logical < 0 ? -1
                         : direct_table ? int(ldg_nc_u32(table + logical))
                                        : reinterpret_cast<const int *>(scratch + table_off)[logical];
    sel_out(p, sk, row, htid, logical, physical);
  }
}

// A row that sees more than kDirectTablePages pages looks its selected physical pages up in the page table right after
// the selection (topk_row, direct_table): the row's table (an input) goes into L2 before the stage wait, so that the
// 15 lookups hit L2 instead of HBM. Thread t of n; whole 16-byte pieces of the row only (hints, no completion).
__device__ __forceinline__ void prefetch_row_table(const Params &p, int row, int kv, int t, int n) {
  const int visible = visible_pages(kv, row % kRows);
  if (visible <= kDirectTablePages) return;
  const uintptr_t a0 = reinterpret_cast<uintptr_t>(p.kv_indices + p.kv_table_stride * (row / kRows));
  const uintptr_t lo = (a0 + 15u) & ~uintptr_t(15), hi = (a0 + uintptr_t(visible) * 4u) & ~uintptr_t(15);
  constexpr uintptr_t kPiece = 4096;
  for (uintptr_t a = lo + uintptr_t(t) * kPiece; a < hi; a += uintptr_t(n) * kPiece)
    prefetch_l2(reinterpret_cast<const void *>(a), uint32_t(hi - a < kPiece ? hi - a : kPiece));
}

}  // namespace attention_b17_24::ATTENTION_NS::score
