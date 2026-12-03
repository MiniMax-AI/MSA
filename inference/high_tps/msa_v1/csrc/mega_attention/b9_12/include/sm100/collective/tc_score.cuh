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

#include "../common/math.cuh"
#include "../common/pipe.cuh"
#include "../common/tc_mma.cuh"
#include "op_topk.cuh"

namespace mega_attention_b9_12::MEGA_ATTENTION_NS::score {

// Byte offset of (token, 16-byte quarter) inside a 128B-swizzled 64-byte-row page.
__device__ __forceinline__ int swizzled_page_offset(int token, int quarter) {
  return (token >> 1) * 128 + ((((token & 1) * 4 + quarter) ^ ((token >> 1) & 7)) * 16);
}
__device__ __forceinline__ uint8_t *score_rec(const Params &p, int row, int page) {
  return p.arena + arena::kScoreRec + (size_t(row) * kMaxPages + page) * 8;
}
// The segment of page k of the CTA's range (score_work: at most two, in range order).
__device__ __forceinline__ int page_seg(const ScoreWork &w, int k) {
  return w.segs > 1 && k >= w.seg[1].local ? 1 : 0;
}

// The KI page buffers: page k of the CTA's range uses buffer k % kKiBufs (the ring's region, then
// the side buffers in the scratch). The producer's first fill of each buffer (pages 0 .. kKiBufs -
// 1) completes its full barrier (phase 0); later pages are copied by one thread of the owning group
// (load_ki_buffer: one TMA box and one bulk copy) once every warp of the group has decoded the
// buffer's previous page.
struct KiRing {
  uint32_t ring_base, side_base, full;
  __device__ __forceinline__ uint32_t buffer(int b) const {
    return b < kKiRingBufs ? ring_base + uint32_t(b) * kKiPageStride
                           : side_base + uint32_t(b - kKiRingBufs) * kKiPageStride;
  }
  __device__ __forceinline__ uint32_t full_bar(int b) const { return full + 8u * uint32_t(b); }
};
// Buffers per worker group: 3 for short ranges (at most kKiShortRange pages: a range lies in the
// first fill and its refill rounds, and a first burst of 12 pages per CTA lands sooner than one of
// 16), 4 otherwise (long ranges stream with four copies per group in flight). Page n of group g
// (range page k = g + kGroups n) uses buffer g + kGroups (n % bpg), phase (n / bpg) & 1; the first
// fill (range pages 0 .. kGroups bpg - 1) is buffer k, phase 0.
constexpr int kKiShortRange = 32;
__device__ __forceinline__ int ki_bufs_per_group(const ScoreWork &w) {
  return w.pages <= kKiShortRange ? kKiBufsPerGroup - 1 : kKiBufsPerGroup;
}
// One KI page (data by TMA, scales by a bulk copy) into buffer b.
__device__ __forceinline__ void load_ki_buffer(const Params &p, const KiRing &ki, int b,
                                               int physical, uint64_t policy) {
  const uint32_t dst = ki.buffer(b), bar = ki.full_bar(b);
  mbar_arrive_expect_tx(bar, kKiPageStride);
  tma_load_3d(dst, &p.tm_ki, 0, 0, physical, bar, policy);
  bulk_g2s(dst + kPageDataBytes, p.ki_scale + int64_t(physical) * p.ki_scale_stride,
           kPageScaleBytes, bar, policy);
}
// The first fill's range page k (k < kGroups bpg): buffer k.
__device__ __forceinline__ void load_ki_page(const Params &p, const KiRing &ki, int k, int physical,
                                             uint64_t policy) {
  load_ki_buffer(p, ki, k, physical, policy);
}

// ---- KI pages into L2 ahead of SCORE's copies ----
// The producer hints a short range's pages into L2 once this CTA's PROJ weights have landed (the
// front's own HBM traffic): HBM is otherwise idle until PROJ releases the ring for the KI buffers,
// whose copies then hit L2. Pages that may hold rows written by this call are not hinted (they are
// copied after KiReady). Only ranges of at most kKiHintPages pages are hinted: on longer ones the
// early hints compete with SCORE's own KI stream for HBM.
constexpr int kKiEarlyPages = kKiBufs;
constexpr int kKiHintPages = 8;
__device__ __forceinline__ void prefetch_ki_page(const Params &p, int physical) {
  prefetch_l2(p.ki_data + int64_t(physical) * p.ki_data_stride, kPageDataBytes);
  prefetch_l2(p.ki_scale + int64_t(physical) * p.ki_scale_stride, kPageScaleBytes);
}
__device__ __forceinline__ void prefetch_range(const Params &p, const ScoreWork &w,
                                               const int (&kv)[kBatch], const int *pages) {
  if (w.pages > kKiHintPages)
    return;
  const int n = min(w.pages, kKiEarlyPages);
  for (int k = 0; k < n; ++k) {
    const ScoreSeg &sg = w.seg[page_seg(w, k)];
    if (sg.first + (k - sg.local) < new_row_page(kv[sg.request]))
      prefetch_ki_page(p, pages[k]);
  }
}

// The segments' QI tiles from the QI finishers' tagged records (rows 8..15 zero), staged by one
// warp (the issue warp, idle until SCORE's first products, while the workers still finish their
// head tasks): every lane's record loads in flight at once, then a proxy fence for the tensor
// cores; the caller orders the tiles before the workers' SCORE with a barrier arrival.
template <bool kDiag>
__device__ __forceinline__ void stage_qi_tiles_warp(const Params &p, const Deadline<kDiag> &dl,
                                                    uint8_t *scratch, const ScoreWork &w,
                                                    uint32_t tag, int lane) {
  constexpr int kRecs = kRows * (kHeadDim / 8); // 128 per request
  constexpr int kPerLane = kMaxScoreSegs * kRecs / 32;
  const int n = w.segs * kRecs;
  for (int i = lane; i < w.segs * kQiTileBytes / 16; i += 32) {
    const int s = i / (kQiTileBytes / 16), chunk = i % (kQiTileBytes / 16);
    if (chunk >= kRecs / 2)
      *reinterpret_cast<uint4 *>(scratch + kQiTile + s * kQiTileBytes + chunk * 16) =
          make_uint4(0u, 0u, 0u, 0u); // rows 8..15 (chunks 64..127 cover rows 8..15 in SW128 order)
  }
  auto rec = [&](int i) {
    const int s = i / kRecs, r = (i % kRecs) / (kHeadDim / 8), m = i % (kHeadDim / 8);
    return p.arena + arena::kQiRec +
           (size_t(kRows * w.seg[s].request + r) * (kHeadDim / 8) + m) * 16;
  };
  uint4 v[kPerLane];
  uint32_t pending = 0u;
#pragma unroll
  for (int k = 0; k < kPerLane; ++k) {
    const int i = lane + 32 * k;
    if (i < n) {
      v[k] = ld_rec(rec(i));
      if (v[k].w != tag)
        pending |= 1u << k;
    }
  }
  while (pending) {
    dl.check(p, 0x600u, pending, tag);
#pragma unroll
    for (int k = 0; k < kPerLane; ++k)
      if (pending & (1u << k))
        v[k] = ld_rec(rec(lane + 32 * k));
#pragma unroll
    for (int k = 0; k < kPerLane; ++k)
      if ((pending & (1u << k)) && v[k].w == tag)
        pending &= ~(1u << k);
  }
#pragma unroll
  for (int k = 0; k < kPerLane; ++k) {
    const int i = lane + 32 * k;
    if (i < n) {
      const int s = i / kRecs, r = (i % kRecs) / (kHeadDim / 8), m = i % (kHeadDim / 8);
      *reinterpret_cast<uint2 *>(scratch + kQiTile + s * kQiTileBytes + sw128_offset(r, 8 * m)) =
          make_uint2(v[k].x, v[k].y);
    }
  }
  fence_proxy_async_shared();
}

// One page of a group: the 128 keys decoded (QMUL4) into the group's operand slot. thread = key.
__device__ __forceinline__ void decode_page(uint32_t page, int key, uint32_t operand) {
  uint4 packed[4];
#pragma unroll
  for (int q = 0; q < 4; ++q)
    packed[q] = lds_128(page + swizzled_page_offset(key, q));
  const uint2 scales = lds_64(page + kPageDataBytes + key * 8);
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const uint32_t s0 = broadcast_scale_byte(scales, 2 * q),
                   s1 = broadcast_scale_byte(scales, 2 * q + 1);
    const uint32_t w[8] = {
        qmul4(uint16_t(packed[q].x), s0), qmul4(uint16_t(packed[q].x >> 16), s0),
        qmul4(uint16_t(packed[q].y), s0), qmul4(uint16_t(packed[q].y >> 16), s0),
        qmul4(uint16_t(packed[q].z), s1), qmul4(uint16_t(packed[q].z >> 16), s1),
        qmul4(uint16_t(packed[q].w), s1), qmul4(uint16_t(packed[q].w >> 16), s1)};
    tmem_st8(operand + uint32_t(8 * q), w);
  }
  tmem_wait_st();
}

// The group's first page of the range decoded ahead of the main loop (operand stage 0, signalled on
// dq_ready like the loop's own decodes): workers that still have a head to finish decode it first,
// so its product runs meanwhile. Called after the CTA's PROJ accumulators were read (SCORE's
// operand columns overlap them); score_group(predecoded) then skips that decode.
template <bool kDiag>
__device__ __forceinline__ void score_predecode(const Params &p, const Deadline<kDiag> &dl,
                                                const KiRing &ki, uint32_t tmem, const ScoreWork &w,
                                                uint32_t dq_ready, int group, int gw, int lane) {
  if (group >= w.pages)
    return;
  const uint32_t quadrant = uint32_t(32 * gw) << 16;
  const uint32_t operand = tmem + kTmemScoreA + uint32_t(64 * group) + quadrant;
  tc_fence_after();
  mbar_wait<kDiag>(p, dl, 0x31bu, ki.full_bar(group), 0u); // page `group`: buffer `group`, phase 0
  decode_page(ki.buffer(group), gw * 32 + lane, operand);
  tc_fence_before();
  __syncwarp();
  if (lane == 0)
    mbar_arrive(dq_ready + 8u * uint32_t(2 * group));
}

// The accumulator of one page (lane = key, column = row) reduced to the 8 rows' maxima: per warp by
// redux.sync, across the group's four warps through shared memory (maxima buffer buf = the parity
// of the group's page count: the next write of the same buffer follows the group barrier of the
// group's next page, which every reader of this one has passed); one score record per row, stored
// by lanes 0..7 of the group's warp record_warp. Short SCORE ranges (at most kSplitDutiesPages
// pages: the latency-bound 32K..128K classes) split the duties after the reduce's barrier: the KI
// refill on warp kRefillWarp, the records on warp kRecordWarp, so neither waits behind the other on
// one warp. Longer ranges keep both on warp 0 (refill after the records): their KI stream is
// bandwidth-bound, and an earlier refill only adds copies in flight.
constexpr int kSplitDutiesPages = 128;
constexpr int kRefillWarp = 1;
constexpr int kRecordWarp = kGroupWarps - 1;
__device__ __forceinline__ void reduce_page(const Params &p, uint8_t *scratch, uint32_t acc,
                                            int group, int gw, int lane, int record_warp,
                                            int request, int page, uint32_t buf, uint32_t tag) {
  uint32_t v[8];
  tmem_ld8(acc, v);
  float *const set = reinterpret_cast<float *>(scratch + kScoreMaxima) +
                     (int(buf) * kGroups + group) * kGroupWarps * kRows;
#pragma unroll
  for (int c = 0; c < kRows; ++c) {
    float m = __uint_as_float(v[c]);
    asm volatile("redux.sync.max.f32 %0, %1, 0xffffffff;" : "=f"(m) : "f"(m));
    if (lane == c)
      set[gw * kRows + c] = m;
  }
  tc_fence_before();
  group_sync(group);
  if (gw == record_warp && lane < kRows) {
    const float m = fmaxf(fmaxf(set[lane], set[kRows + lane]),
                          fmaxf(set[2 * kRows + lane], set[3 * kRows + lane]));
    st_rec64(score_rec(p, kRows * request + lane, page), __float_as_uint(m), tag);
  }
}

// The producer lane: the first kKiBufs pages of the range (the groups refill their buffers). The
// ring's region is first written once PROJ released every slot (ring item next_item + k reuses slot
// k: its empty phase is waited, not advanced), the side buffers once the workers left the PROJ
// scratch (side_free). Pages that may hold rows written by this call wait for every KI finisher.
template <bool kDiag>
__device__ __forceinline__ void
produce_score(const Params &p, const Deadline<kDiag> &dl, const Ring &ring, const KiRing &ki,
              const ScoreWork &w, const int (&kv)[kBatch], const int *pages, uint32_t next_item,
              uint32_t side_free, uint64_t epoch) {
  if (w.pages == 0)
    return;
  const uint64_t policy = l2_evict_first();
  for (int s = 0; s < kRingSlots; ++s) {
    const uint32_t reuse =
        next_item + (uint32_t(s) + kRingSlots - next_item % kRingSlots) % kRingSlots;
    mbar_wait<kDiag>(p, dl, 0x318u, ring.empty_bar(reuse), Ring::phase(reuse) ^ 1u);
  }
  bool ki_ready = false;
  const int n = min(w.pages, kGroups * ki_bufs_per_group(w));
  for (int k = 0; k < n; ++k) {
    if (k == kKiRingBufs)
      mbar_wait<kDiag>(p, dl, 0x319u, side_free, 0u);
    const ScoreSeg &sg = w.seg[page_seg(w, k)];
    if (!ki_ready && sg.first + (k - sg.local) >= new_row_page(kv[sg.request])) {
      Counter::at(p.arena, arena::kCntKiReady)
          .spin<kDiag>(p, dl, 0x310u, uint64_t(kKiReadyArrivals) * epoch);
      fence_proxy_async_global();
      ki_ready = true;
    }
    load_ki_page(p, ki, k, pages[k], policy);
  }
}

// An issue thread over two worker groups (g0, g0 + 1), in readiness order: page n of group g
// (operand and accumulator stage n % 2) is multiplied once the group's four warps decoded it
// (dq_ready), committed to mma_done. A group's pages are issued in order; the two groups do not
// wait for each other.
template <bool kDiag>
__device__ __forceinline__ void issue_score(const Params &p, const Deadline<kDiag> &dl,
                                            uint32_t tmem, uint32_t scratch_u32, const ScoreWork &w,
                                            uint32_t dq_ready, uint32_t mma_done, int g0) {
  int np[2], count[2] = {0, 0};
#pragma unroll
  for (int j = 0; j < 2; ++j)
    np[j] = w.pages > g0 + j ? (w.pages - (g0 + j) + kGroups - 1) / kGroups : 0;
  // The QI tile of page k: segment 0's, or segment 1's from k = boundary on.
  const int boundary = w.segs > 1 ? w.seg[1].local : 0x7fffffff;
  const uint64_t qi0 = sw128_desc(scratch_u32 + kQiTile),
                 qi1 = sw128_desc(scratch_u32 + kQiTile + kQiTileBytes);
  while (count[0] < np[0] || count[1] < np[1]) {
    bool issued = false;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int g = g0 + j;
      const uint32_t n = uint32_t(count[j]), k2 = n & 1u, bar = 8u * (2u * uint32_t(g) + k2);
      if (count[j] >= np[j] || !mbar_test(dq_ready + bar, (n >> 1) & 1u))
        continue;
      tc_fence_after();
      const uint32_t a = tmem + kTmemScoreA + uint32_t(64 * g) + 32u * k2;
      const uint32_t d = tmem + kTmemScoreAcc + uint32_t(2 * kScoreN * g) + uint32_t(kScoreN) * k2;
      const uint64_t qi =
          g + kGroups * int(n) >= boundary ? qi1 : qi0; // page g + kGroups n of the range
#pragma unroll
      for (int k = 0; k < kHeadDim / 32; ++k)
        mma_f8_ts<kScoreN>(d, a + uint32_t(8 * k), qi + uint64_t(2 * k), k != 0);
      tc_commit(mma_done + bar);
      ++count[j];
      issued = true;
    }
    if (!issued) {
      // Nothing decoded yet: a suspending wait (bounded) on the group that is behind instead of a
      // full-rate test loop, which would take issue slots from the worker warps of this
      // sub-partition.
      const bool second = count[0] >= np[0] || (count[1] < np[1] && count[1] < count[0]);
      const uint32_t n =
          uint32_t(second ? count[1] : count[0]); // no dynamic index: the counts stay in registers
      mbar_try_hint(dq_ready + 8u * (2u * uint32_t(g0 + (second ? 1 : 0)) + (n & 1u)),
                    (n >> 1) & 1u, kIssueWaitHintNs);
    }
    dl.check(p, 0x720u + uint32_t(g0), uint64_t(count[0]), uint64_t(count[1]));
  }
}

// A worker group (4 warps, 128 threads: thread gtid = key) over its pages (k = group, group + 4,
// ..): per page wait for its data (buffer k % kKiBufs, phase (k / kKiBufs) & 1), decode into
// operand stage n % 2 (n = the group's page count), signal the issue thread (dq_ready), then reduce
// the previous page (its product ran while this one was decoded). The reduce's group barrier
// follows every warp's decode of page k: one thread (refill_gtid, see kSplitDutiesPages) then
// refills the buffer with page k + kKiBufs (one TMA box + one bulk copy, as the producer's first
// fills). Operand stage n % 2 is rewritten only after page n - 2's product was waited (before page
// n - 2's reduce), accumulator n % 2 only after page n - 2 was reduced (before the decode of page
// n).
template <bool kDiag>
__device__ __forceinline__ void
score_group(const Params &p, const Deadline<kDiag> &dl, const KiRing &ki, uint8_t *scratch,
            uint32_t tmem, const ScoreWork &w, const int (&kv)[kBatch], const int *pages,
            uint32_t dq_ready, uint32_t mma_done, uint64_t epoch, uint32_t tag, int group, int gw,
            int lane, bool predecoded) {
  if (w.pages == 0)
    return;
  const int gtid = gw * 32 + lane;
  const uint32_t quadrant = uint32_t(32 * gw) << 16;
  const uint32_t operand = tmem + kTmemScoreA + uint32_t(64 * group) + quadrant;
  const uint32_t acc = tmem + kTmemScoreAcc + uint32_t(2 * kScoreN * group) + quadrant;
  const uint32_t bars = 8u * uint32_t(2 * group);
  // The range's segments in registers: page k belongs to segment 1 from k = boundary on; its
  // logical page is k + shift, its first page that may hold this call's rows fresh.
  const int boundary = w.segs > 1 ? w.seg[1].local : 0x7fffffff;
  const int request0 = w.seg[0].request, shift0 = w.seg[0].first - w.seg[0].local;
  const int request1 = w.segs > 1 ? w.seg[1].request : request0;
  const int shift1 = w.segs > 1 ? w.seg[1].first - w.seg[1].local : shift0;
  const int fresh0 = new_row_page(kv[request0]), fresh1 = new_row_page(kv[request1]);
  const uint64_t policy = l2_evict_first();
  bool ki_ready = false;
  uint32_t count = 0u;
  int prev_page = 0, prev_request = 0;
  const int bpg = ki_bufs_per_group(w);
  const bool split = w.pages <= kSplitDutiesPages; // (see kSplitDutiesPages)
  const int refill_gtid = split ? 32 * kRefillWarp : 0, record_warp = split ? kRecordWarp : 0;
  int slot = 0;        // count % bpg: this page's buffer group + kGroups slot
  uint32_t phase = 0u; // (count / bpg) & 1
  for (int k = group; k < w.pages; k += kGroups, ++count) {
    const int b = group + kGroups * slot;
    const uint32_t k2 = count & 1u;
    if (count != 0u || !predecoded) { // (page `group` may have been decoded by score_predecode)
      mbar_wait<kDiag>(p, dl, 0x31bu, ki.full_bar(b), phase);
      decode_page(ki.buffer(b), gtid, operand + 32u * k2);
      tc_fence_before();
      __syncwarp();
      if (lane == 0)
        mbar_arrive(dq_ready + bars + 8u * k2);
    }
    const int kn = k + kGroups * bpg; // buffer b's next page
    if (count > 0) {
      const uint32_t n = count - 1u, kp = n & 1u;
      mbar_wait<kDiag>(p, dl, 0x730u + uint32_t(group), mma_done + bars + 8u * kp, (n >> 1) & 1u);
      tc_fence_after();
      reduce_page(p, scratch, acc + uint32_t(kScoreN) * kp, group, gw, lane, record_warp,
                  prev_request, prev_page, kp, tag);
    } else if (kn < w.pages) {
      group_sync(group); // every warp has decoded page k
    }
    // Buffer b's next page: every warp of the group has decoded page k (the barrier above).
    if (gtid == refill_gtid && kn < w.pages) {
      const bool sn = kn >= boundary;
      if (!ki_ready && kn + (sn ? shift1 : shift0) >= (sn ? fresh1 : fresh0)) {
        Counter::at(p.arena, arena::kCntKiReady)
            .spin<kDiag>(p, dl, 0x311u, uint64_t(kKiReadyArrivals) * epoch);
        fence_proxy_async_global();
        ki_ready = true;
      }
      load_ki_buffer(p, ki, b, pages[kn], policy);
    }
    if (++slot == bpg) {
      slot = 0;
      phase ^= 1u;
    }
    const bool s1 = k >= boundary;
    prev_page = k + (s1 ? shift1 : shift0);
    prev_request = s1 ? request1 : request0;
  }
  if (count > 0) {
    const uint32_t n = count - 1u, kp = n & 1u;
    mbar_wait<kDiag>(p, dl, 0x730u + uint32_t(group), mma_done + bars + 8u * kp, (n >> 1) & 1u);
    tc_fence_after();
    reduce_page(p, scratch, acc + uint32_t(kScoreN) * kp, group, gw, lane, record_warp,
                prev_request, prev_page, kp, tag);
  }
}

// ---- CP4 SCORE (config.cuh, CP4): ranges holding a CP4 segment run these loops (inline: their
// per-page kernel parameter reads stay constant-bank operands); the head-sharded functions above
// are unchanged ---- A range with a CP4 segment takes all four buffers per group at any length: its
// products wait for the other ranks' QI, so a first burst that lands sooner gains nothing.
constexpr int kCp4BufsPerGroup = kKiBufsPerGroup;
// The CP4 loops' duty warps rotate with the group (warp gw of every group runs on SM sub-partition
// gw): each sub-partition hosts one group's record warp and another group's refill warp.
__device__ __forceinline__ int duty_warp(int base, int group) {
  return (base + group) % kGroupWarps;
}

// The producer lane's first fill of a range with a CP4 segment (produce_score with the segments'
// page sequences).
template <bool kDiag>
__device__ __forceinline__ void
produce_score_cp4(const Params &p, const Deadline<kDiag> &dl, const Ring &ring, const KiRing &ki,
                  const ScoreWork &w, const int (&kv)[kBatch], const int *pages, uint32_t next_item,
                  uint32_t side_free, uint64_t epoch) {
  if (w.pages == 0)
    return;
  const uint64_t policy = l2_evict_first();
  for (int s = 0; s < kRingSlots; ++s) {
    const uint32_t reuse =
        next_item + (uint32_t(s) + kRingSlots - next_item % kRingSlots) % kRingSlots;
    mbar_wait<kDiag>(p, dl, 0x318u, ring.empty_bar(reuse), Ring::phase(reuse) ^ 1u);
  }
  bool ki_ready = false;
  const int n = min(w.pages, kGroups * kCp4BufsPerGroup);
  for (int k = 0; k < n; ++k) {
    if (k == kKiRingBufs)
      mbar_wait<kDiag>(p, dl, 0x319u, side_free, 0u);
    const ScoreSeg &sg = w.seg[page_seg(w, k)];
    if (!ki_ready && seg_logical(sg, sg.first + (k - sg.local), p.tp_rank) >=
                         new_row_page(kv[seg_request(sg)])) {
      Counter::at(p.arena, arena::kCntKiReady)
          .spin<kDiag>(p, dl, 0x310u, uint64_t(kKiReadyArrivals) * epoch);
      fence_proxy_async_global();
      ki_ready = true;
    }
    load_ki_page(p, ki, k, pages[k], policy);
  }
  // A short range's pages past the first fill into L2 behind it: their groups refill them only once
  // the other ranks' QI arrived (score_group_cp4), and those copies then hit L2 instead of waiting
  // one HBM round trip after the all-gather. (Pages that may hold this call's rows are copied after
  // KiReady, as above: not hinted. Long ranges are not hinted.)
  if (w.pages <= kKiShortRange) {
    for (int k = n; k < w.pages; ++k) {
      const ScoreSeg &sg = w.seg[page_seg(w, k)];
      if (seg_logical(sg, sg.first + (k - sg.local), p.tp_rank) < new_row_page(kv[seg_request(sg)]))
        prefetch_ki_page(p, pages[k]);
    }
  }
}

// (B = 9) The QI tiles of a range with a CP4 segment staged by the issue warp (see the kernel's
// cp4_tiles_issue), out of line with its record bases as arguments (own_qi = this rank's QI
// records, arena kQiRec; px_qi = this call's generation of the QI all-gather records in this rank's
// peer-exchange region, cp4::qi_rec of request 0, head 0): the issue warp's code of a call without
// a CP4 range carries only the skipped call, and the polling loops read no kernel parameter through
// a pointer. The same records, tags, epochs, tile layout and proxy fence as
// stage_tiles_cp4_workers.
template <bool kDiag>
__device__ __noinline__ void stage_tiles_cp4_ext(const Params &p, uint8_t *scratch,
                                                 const ScoreWork *wp, uint32_t tag,
                                                 uint64_t px_epoch, int lane, const uint8_t *own_qi,
                                                 const uint8_t *px_qi, int rank) {
  Deadline<kDiag> dl;
  dl.start(p);
  const int segs = wp->segs;
  constexpr int kChunks = kHeadDim / 8;      // 16 records per row
  constexpr int kPer = kRows * kChunks / 32; // 4 records per lane and head
#pragma unroll 1
  for (int s = 0; s < segs; ++s) {
    const ScoreSeg sg = wp->seg[s];
    const int b = seg_request(sg);
    if (seg_cp4(sg)) {
      uint8_t *const tile = scratch + kCp4QiTile + uint32_t(s) * kCp4QiTileBytes;
      auto addr = [&](int q) -> const uint8_t * {
        const int h = q / kPer, i = lane + 32 * (q % kPer);
        return h == rank
                   ? own_qi + (size_t(kRows * b + i / kChunks) * kChunks + i % kChunks) * 16
                   : px_qi + ((size_t(b * kWorld + h) * 8 + i / kChunks) * 16 + i % kChunks) * 16;
      };
      uint32_t pending = (1u << (kWorld * kPer)) - 1u;
      for (;;) {
#pragma unroll 1
        for (int q0 = 0; q0 < kWorld * kPer; q0 += 8) {
          if (((pending >> q0) & 0xffu) == 0u)
            continue;
          uint64_t lo[8], hi[8];
#pragma unroll
          for (int k = 0; k < 8; ++k)
            cp4::ld_ll(addr(q0 + k), lo[k], hi[k]);
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            const int q = q0 + k, h = q / kPer, i = lane + 32 * (q % kPer);
            const bool ok = h == rank ? uint32_t(hi[k] >> 32) == tag : hi[k] == px_epoch;
            if ((pending & (1u << q)) && ok) {
              pending &= ~(1u << q);
              *reinterpret_cast<uint64_t *>(
                  tile + sw128_offset(kRows * h + i / kChunks, 8 * (i % kChunks))) = lo[k];
            }
          }
        }
        if (pending == 0u)
          break;
        dl.check(p, 0x661u, pending, px_epoch);
        __nanosleep(64);
      }
      continue;
    }
    uint8_t *const tile = scratch + kQiTile + uint32_t(s) * kQiTileBytes;
    for (int i = lane; i < kQiTileBytes / 16; i += 32)
      if (i >= kRows * kChunks / 2)
        *reinterpret_cast<uint4 *>(tile + i * 16) = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 1
    for (int i = lane; i < kRows * kChunks; i += 32) {
      const uint8_t *src = own_qi + (size_t(kRows * b + i / kChunks) * kChunks + i % kChunks) * 16;
      uint4 v = ld_rec(src);
      while (v.w != tag) {
        dl.check(p, 0x600u, v.w, tag);
        v = ld_rec(src);
      }
      *reinterpret_cast<uint2 *>(tile + sw128_offset(i / kChunks, 8 * (i % kChunks))) =
          make_uint2(v.x, v.y);
    }
  }
  fence_proxy_async_shared();
}

// The QI tiles of a range with a CP4 segment, staged by the 512 worker threads (one record per
// thread and tile, every thread's load in flight at once: a tile lands one round trip after its
// last record, where the issue warp's 16 records per lane took two batched round trips per poll): a
// CP4 segment's four-head tile (thread t: head t / 128, record t % 128; this rank's head from its
// own QI records, the others from the heads' ranks' all-gather records in this rank's peer-exchange
// region), a head-sharded segment's tile as stage_qi_tiles_warp's (threads 0 .. 127 its records,
// 128 .. 191 rows 8..15 zero), then each thread's proxy fence; the caller's worker barrier and one
// arrival on qi_staged follow. The workers are past their PROJ item, whose region holds the CP4
// tiles.
template <bool kDiag>
__device__ __forceinline__ void stage_tiles_cp4_workers(const Params &p, const Deadline<kDiag> &dl,
                                                        uint8_t *scratch, const ScoreWork &w,
                                                        uint32_t tag, uint64_t px_epoch, int tid) {
  constexpr int kChunks = kHeadDim / 8; // 16 records per row
  const int rank = p.tp_rank;
#pragma unroll 1
  for (int s = 0; s < w.segs; ++s) {
    const int b = seg_request(w.seg[s]);
    const uint8_t *src = nullptr;
    uint8_t *dst = nullptr;
    bool remote = false;
    if (seg_cp4(w.seg[s])) {
      const int h = tid / (kRows * kChunks), i = tid % (kRows * kChunks);
      remote = h != rank;
      src = remote ? cp4::qi_rec(p, rank, px_epoch, b, h, i / kChunks, i % kChunks)
                   : p.arena + arena::kQiRec +
                         (size_t(kRows * b + i / kChunks) * kChunks + i % kChunks) * 16;
      dst = scratch + kCp4QiTile + uint32_t(s) * kCp4QiTileBytes +
            sw128_offset(kRows * h + i / kChunks, 8 * (i % kChunks));
    } else {
      uint8_t *const tile = scratch + kQiTile + uint32_t(s) * kQiTileBytes;
      if (tid < kRows * kChunks) {
        src = p.arena + arena::kQiRec +
              (size_t(kRows * b + tid / kChunks) * kChunks + tid % kChunks) * 16;
        dst = tile + sw128_offset(tid / kChunks, 8 * (tid % kChunks));
      } else if (tid < kRows * kChunks + kQiTileBytes / 32) {
        // rows 8..15 (chunks 64..127 cover rows 8..15 in SW128 order)
        *reinterpret_cast<uint4 *>(tile + (tid - kRows * kChunks + kQiTileBytes / 32) * 16) =
            make_uint4(0u, 0u, 0u, 0u);
      }
    }
    if (src != nullptr) {
#pragma unroll 1
      for (;;) {
        uint64_t lo, hi;
        cp4::ld_ll(src, lo, hi);
        if (remote ? hi == px_epoch : uint32_t(hi >> 32) == tag) {
          *reinterpret_cast<uint64_t *>(dst) = lo;
          break;
        }
        dl.check(p, 0x662u, uint64_t(tid), remote ? px_epoch : uint64_t(tag));
        // (no back-off: the tile lands one poll round trip after its last record, and every CP4
        // product of the call waits for it)
      }
    }
  }
  fence_proxy_async_shared();
}

// The issue thread of a range with a CP4 segment (as issue_score; its tiles are staged before
// qi_staged): a CP4 page is the N = 32 product of its four heads' tile, a head-sharded page the N =
// 16 one, both into score_acc_col.
template <bool kDiag>
__device__ __forceinline__ void
issue_score_cp4(const Params &p, const Deadline<kDiag> &dl, uint32_t tmem, uint32_t scratch_u32,
                const ScoreWork &w, uint32_t dq_ready, uint32_t mma_done, int g0) {
  int np[2], count[2] = {0, 0};
#pragma unroll
  for (int j = 0; j < 2; ++j)
    np[j] = w.pages > g0 + j ? (w.pages - (g0 + j) + kGroups - 1) / kGroups : 0;
  // The QI tile of page k: segment 0's, or segment 1's from k = boundary on.
  const int boundary = w.segs > 1 ? w.seg[1].local : 0x7fffffff;
  const bool cp0 = seg_cp4(w.seg[0]), cp1 = w.segs > 1 && seg_cp4(w.seg[1]);
  const uint64_t qi0 = sw128_desc(scratch_u32 + (cp0 ? kCp4QiTile : kQiTile));
  const uint64_t qi1 =
      sw128_desc(scratch_u32 + (cp1 ? kCp4QiTile + kCp4QiTileBytes : kQiTile + kQiTileBytes));
  while (count[0] < np[0] || count[1] < np[1]) {
    bool issued = false;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int g = g0 + j;
      const uint32_t n = uint32_t(count[j]), k2 = n & 1u, bar = 8u * (2u * uint32_t(g) + k2);
      if (count[j] >= np[j] || !mbar_test(dq_ready + bar, (n >> 1) & 1u))
        continue;
      tc_fence_after();
      const uint32_t a = tmem + kTmemScoreA + uint32_t(64 * g) + 32u * k2;
      const uint32_t d = tmem + score_acc_col(g, k2);
      const bool s1 = g + kGroups * int(n) >= boundary; // page g + kGroups n of the range
      const uint64_t qi = s1 ? qi1 : qi0;
      if (s1 ? cp1 : cp0) {
#pragma unroll
        for (int k = 0; k < kHeadDim / 32; ++k)
          mma_f8_ts<kCp4N>(d, a + uint32_t(8 * k), qi + uint64_t(2 * k), k != 0);
      } else {
#pragma unroll
        for (int k = 0; k < kHeadDim / 32; ++k)
          mma_f8_ts<kScoreN>(d, a + uint32_t(8 * k), qi + uint64_t(2 * k), k != 0);
      }
      tc_commit(mma_done + bar);
      ++count[j];
      issued = true;
    }
    if (!issued) {
      const bool second = count[0] >= np[0] || (count[1] < np[1] && count[1] < count[0]);
      const uint32_t n = uint32_t(second ? count[1] : count[0]);
      mbar_try_hint(dq_ready + 8u * (2u * uint32_t(g0 + (second ? 1 : 0)) + (n & 1u)),
                    (n >> 1) & 1u, kIssueWaitHintNs);
    }
    dl.check(p, 0x720u + uint32_t(g0), uint64_t(count[0]), uint64_t(count[1]));
  }
}

// A CP4 page's accumulator (lane = key, column 8 h + r = row r of index head h) reduced to its 32
// maxima, then forwarded: two 16x256b tensor-memory loads of the warp's quadrant (keys 0..15
// and 16..31: thread (t0, t1) = (lane & 3, lane >> 2) holds keys t1, t1 + 8, t1 + 16, t1 + 24 of
// columns 8 j + 2 t0 + e, j < 4, e < 2, register 4 j + 2 h + e of each load), the maximum of each
// column over the thread's four keys, then a transposing butterfly of max.f32 over the eight
// threads of each t0 (lane bits 4, 3, 2; lane L ends with column 8 (k / 2) + 2 (L & 3) + (k & 1) of
// k = L >> 2: every column once). max.f32 orders +0 > -0 and ignores NaN like redux.sync.max.f32,
// so every column's maximum is the value reduce_page's redux gives, whatever the order. The four
// warps' maxima through shared memory (fmaxf in warp order, as reduce_page), then the record warp's
// even lanes store the scores of rows r, r + 1 of head h as one LL record into rank h's
// peer-exchange region (this rank's head into its own).
__device__ __forceinline__ void reduce_page_cp4(uint8_t *scratch, uint32_t acc, int group, int gw,
                                                int lane, int record_warp, int b, int page,
                                                uint32_t buf, uint64_t px_epoch,
                                                uint8_t *rec_base) {
  float *const set = reinterpret_cast<float *>(scratch + kCp4Maxima) +
                     (int(buf) * kGroups + group) * kGroupWarps * int(kCp4N);
  uint32_t va[16], vb[16];
  tmem_ld_16x256b_x4_nowait(acc, va);
  tmem_ld_16x256b_x4_nowait(acc + (16u << 16), vb);
  tmem_wait_ld();
  float c[8]; // c[2 j + e]: column 8 j + 2 t0 + e
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int e = 0; e < 2; ++e)
      c[2 * j + e] =
          fmaxf(fmaxf(__uint_as_float(va[4 * j + e]), __uint_as_float(va[4 * j + 2 + e])),
                fmaxf(__uint_as_float(vb[4 * j + e]), __uint_as_float(vb[4 * j + 2 + e])));
  float a[4];
  {
    const bool up = (lane & 16) != 0;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      a[i] = fmaxf(up ? c[i + 4] : c[i], __shfl_xor_sync(0xffffffffu, up ? c[i] : c[i + 4], 16));
  }
  {
    const bool up = (lane & 8) != 0;
#pragma unroll
    for (int i = 0; i < 2; ++i)
      a[i] = fmaxf(up ? a[i + 2] : a[i], __shfl_xor_sync(0xffffffffu, up ? a[i] : a[i + 2], 8));
  }
  {
    const bool up = (lane & 4) != 0;
    a[0] = fmaxf(up ? a[1] : a[0], __shfl_xor_sync(0xffffffffu, up ? a[0] : a[1], 4));
  }
  const int k = lane >> 2;
  set[gw * int(kCp4N) + 8 * (k >> 1) + 2 * (lane & 3) + (k & 1)] = a[0];
  tc_fence_before();
  group_sync(group);
  if (gw == record_warp) {
    const float m = fmaxf(fmaxf(set[lane], set[kCp4N + lane]),
                          fmaxf(set[2 * kCp4N + lane], set[3 * kCp4N + lane]));
    const float m1 = __shfl_down_sync(0xffffffffu, m, 1);
    if ((lane & 1) == 0)
      // (rec_base = cp4::sc_rec(p, lane / kRows, px_epoch, 0, 0, (lane % kRows) / 2): the lane's
      // record of request 0 page 0)
      cp4::st_ll(rec_base + size_t(b) * 4 * kMaxPages * 16 + size_t(page) * cp4::kScPageStride,
                 __float_as_uint(m), __float_as_uint(m1), px_epoch);
  }
}

// A worker group over a range with a CP4 segment (score_group's loop; its pages' logical numbers
// follow their segments' sequences, CP4 pages are reduced by reduce_page_cp4, the accumulators sit
// at score_acc_col).
template <bool kDiag>
__device__ __forceinline__ void
score_group_cp4(const Params &p, const Deadline<kDiag> &dl, const KiRing &ki, uint8_t *scratch,
                uint32_t tmem, const ScoreWork &w, const int (&kv)[kBatch], const int *pages,
                uint32_t dq_ready, uint32_t mma_done, uint64_t epoch, uint32_t tag,
                uint64_t px_epoch, int group, int gw, int lane, uint32_t predecoded) {
  if (w.pages == 0)
    return;
  const int gtid = gw * 32 + lane;
  const uint32_t quadrant = uint32_t(32 * gw) << 16;
  const uint32_t operand = tmem + kTmemScoreA + uint32_t(64 * group) + quadrant;
  const uint32_t acc = tmem + score_acc_col(group, 0u) + quadrant; // (stage s at + 32 s)
  const uint32_t bars = 8u * uint32_t(2 * group);
  // Range page k is sequence index k + shift of its segment's request (logical page: seg_logical).
  const int boundary = w.segs > 1 ? w.seg[1].local : 0x7fffffff;
  const ScoreSeg sg0 = w.seg[0], sg1 = w.segs > 1 ? w.seg[1] : w.seg[0];
  const int rank = p.tp_rank;
  const int shift0 = sg0.first - sg0.local, shift1 = sg1.first - sg1.local;
  const int fresh0 = new_row_page(kv[seg_request(sg0)]),
            fresh1 = new_row_page(kv[seg_request(sg1)]);
  const uint64_t policy = l2_evict_first();
  bool ki_ready = false;
  uint32_t count = 0u;
  int prev_page = 0, prev_request = 0;
  bool prev_cp4 = false;
  const int bpg = kCp4BufsPerGroup;
  const bool split = w.pages <= kSplitDutiesPages; // (see kSplitDutiesPages)
  const int refill_gtid = 32 * duty_warp(split ? kRefillWarp : 0, group);
  const int record_warp = duty_warp(split ? kRecordWarp : 0, group);
  int slot = 0;
  uint32_t phase = 0u;
  // (a CP4 page's records go to the other ranks: each remote store holds its warp until the peers
  // took it, so the group's pages rotate the record warp over its four warps instead of queueing
  // every page's stores on one warp ahead of the next page's group barrier) The record lane's
  // forwarded-score record of request 0, page 0 (the peer address and offsets once per range).
  uint8_t *const rec_base = cp4::sc_rec(p, lane / kRows, px_epoch, 0, 0, (lane % kRows) / 2);
  auto reduce = [&](uint32_t kp, uint32_t n) {
    if (prev_cp4)
      reduce_page_cp4(scratch, acc + 32u * kp, group, gw, lane,
                      (record_warp + int(n)) & (kGroupWarps - 1), prev_request, prev_page, kp,
                      px_epoch, rec_base);
    else
      reduce_page(p, scratch, acc + 32u * kp, group, gw, lane, record_warp, prev_request, prev_page,
                  kp, tag);
  };
  for (int k = group; k < w.pages; k += kGroups, ++count) {
    const int b = group + kGroups * slot;
    const uint32_t k2 = count & 1u;
    if (count >= predecoded) { // (the group's first pages may have been decoded ahead:
                               // score_predecode / _cp4_next)
      mbar_wait<kDiag>(p, dl, 0x31bu, ki.full_bar(b), phase);
      decode_page(ki.buffer(b), gtid, operand + 32u * k2);
      tc_fence_before();
      __syncwarp();
      if (lane == 0)
        mbar_arrive(dq_ready + bars + 8u * k2);
    }
    const int kn = k + kGroups * bpg; // buffer b's next page
    if (count > 0) {
      const uint32_t n = count - 1u, kp = n & 1u;
      mbar_wait<kDiag>(p, dl, 0x730u + uint32_t(group), mma_done + bars + 8u * kp, (n >> 1) & 1u);
      tc_fence_after();
      reduce(kp, n);
    } else if (kn < w.pages) {
      group_sync(group); // every warp has decoded page k
    }
    if (gtid == refill_gtid && kn < w.pages) {
      const bool sn = kn >= boundary;
      if (!ki_ready && seg_logical(sn ? sg1 : sg0, kn + (sn ? shift1 : shift0), rank) >=
                           (sn ? fresh1 : fresh0)) {
        Counter::at(p.arena, arena::kCntKiReady)
            .spin<kDiag>(p, dl, 0x311u, uint64_t(kKiReadyArrivals) * epoch);
        fence_proxy_async_global();
        ki_ready = true;
      }
      load_ki_buffer(p, ki, b, pages[kn], policy);
    }
    if (++slot == bpg) {
      slot = 0;
      phase ^= 1u;
    }
    const bool s1 = k >= boundary;
    prev_page = seg_logical(s1 ? sg1 : sg0, k + (s1 ? shift1 : shift0), rank);
    prev_request = seg_request(s1 ? sg1 : sg0);
    prev_cp4 = seg_cp4(s1 ? sg1 : sg0);
  }
  if (count > 0) {
    const uint32_t n = count - 1u, kp = n & 1u;
    mbar_wait<kDiag>(p, dl, 0x730u + uint32_t(group), mma_done + bars + 8u * kp, (n >> 1) & 1u);
    tc_fence_after();
    reduce(kp, n);
  }
}

// The group's second page of a range with a CP4 segment decoded ahead too (operand stage 1,
// signalled on dq_ready like the loop's own decodes), while the workers wait for the other ranks'
// QI (the products wait for the four heads' tile): buffer group + kGroups, phase 0 (the producer's
// first fill). Returns the group's predecoded page count for score_group_cp4 (score_predecode
// decoded its first page).
template <bool kDiag>
__device__ __forceinline__ uint32_t score_predecode_cp4_next(const Params &p,
                                                             const Deadline<kDiag> &dl,
                                                             const KiRing &ki, uint32_t tmem,
                                                             const ScoreWork &w, uint32_t dq_ready,
                                                             int group, int gw, int lane) {
  const int k = group + kGroups;
  if (k >= w.pages)
    return 1u;
  const uint32_t quadrant = uint32_t(32 * gw) << 16;
  const uint32_t operand = tmem + kTmemScoreA + uint32_t(64 * group) + 32u + quadrant;
  mbar_wait<kDiag>(p, dl, 0x31bu, ki.full_bar(k), 0u);
  decode_page(ki.buffer(k), gw * 32 + lane, operand);
  tc_fence_before();
  __syncwarp();
  if (lane == 0)
    mbar_arrive(dq_ready + 8u * uint32_t(2 * group + 1));
  return 2u;
}

// The workers of a range with a CP4 segment, after their head task (a call without a CP4 request
// runs score_group): the groups' second pages decoded (their products wait for the other ranks'
// QI), the range's QI tiles staged by the worker threads (the other ranks' all-gather records
// polled one per thread), the worker barrier and one arrival on qi_staged for the issue threads
// (which wait for it before any product of the range), then the groups' pages. The workers are past
// their PROJ item, whose region holds the CP4 tiles (the MMAs read its operands: side_free).
template <bool kDiag>
__device__ __forceinline__ void
score_workers_cp4(const Params &p, const Deadline<kDiag> &dl, const KiRing &ki, uint8_t *scratch,
                  uint32_t tmem, const ScoreWork &w, const int (&kv)[kBatch], const int *pages,
                  uint32_t dq_ready, uint32_t mma_done, uint32_t qi_staged, uint64_t epoch,
                  uint32_t tag, uint64_t px_epoch, int tid, bool stage) {
  const int warp = tid >> 5, lane = tid & 31, group = warp / kGroupWarps, gw = warp % kGroupWarps;
  const uint32_t predecoded =
      score_predecode_cp4_next<kDiag>(p, dl, ki, tmem, w, dq_ready, group, gw, lane);
  if (stage) { // (B = 9's Q / K / V finisher CTAs: the issue warp stages the tiles, see the
               // kernel's cp4_tiles_issue)
    stage_tiles_cp4_workers<kDiag>(p, dl, scratch, w, tag, px_epoch, tid);
    worker_sync();
    if (tid == 0)
      mbar_arrive(qi_staged);
  }
  score_group_cp4<kDiag>(p, dl, ki, scratch, tmem, w, kv, pages, dq_ready, mma_done, epoch, tag,
                         px_epoch, group, gw, lane, predecoded);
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
constexpr uint32_t kTopkScratch = 0; // topk::Scratch
// (with CP4 the scratch holds the selected pages' exact keys too: topk::ScratchKeys)
constexpr uint32_t kIds =
    kTopkScratch + (kCp4Enabled ? sizeof(topk::ScratchKeys) : sizeof(topk::Scratch)); // int [16]
static_assert(kIds + 64 <= kQiTile, "TopK scratch fits before the SCORE scratch");
// The row's page-table entries (logical -> physical, int [visible pages]), copied during the
// selection: free once the CTA's SCORE is done (the KI side buffers / PROJ region), before the
// row's Q tile.
constexpr uint32_t kTopkTable = 8192;
// Rows past kTopK visible pages (every row that runs a selection) take the bulk-copied table
// (below): warp 0's cp.async copy of a short table during the selection (up to 32 four-byte copies
// per lane at 128K) held its own score loads, and with them the selection's barriers.
constexpr int kTopkCopyPages = kTopK;
static_assert(kIds + 64 <= kTopkTable && kTopkTable + kTopkCopyPages * 4 <= kQiTile,
              "the TopK page table fits");
// A longer row table (more than kTopkCopyPages visible pages) is bulk-copied into the scratch's
// tail by the MMA warp at the CTA start (its 16-byte-aligned span: at most kMaxPages * 4 + 16
// bytes), on the table_full barrier: the region is free from the entry (NORM, PROJ, SCORE and TOPK
// use the scratch below it) until ATTN and OPROJ's Wo scale atoms take it, which follows TOPK's
// lookups (topk_done).
constexpr uint32_t kTopkTableBig = kScratchBytes - (kMaxPages * 4 + 16);
static_assert(kTopkTableBig % 16 == 0 && kTopkTableBig >= kScoreScratchEnd &&
                  kTopkTableBig >= kProjScratchBytes &&
                  kTopkTableBig >= kTopkTable + kTopkCopyPages * 4 &&
                  kTopkTableBig + kMaxPages * 4 + 16 <= kScratchBytes,
              "the long TopK table follows every phase's scratch up to TOPK's lookups");
// Its first byte: the table row's address rounded down to 16 bytes (the copy's source).
__device__ __forceinline__ uintptr_t topk_table_src(const Params &p, int b) {
  return reinterpret_cast<uintptr_t>(p.kv_indices + p.kv_table_stride * b) & ~uintptr_t(15);
}
// All 512 worker threads: the exact selection over the row's score records, then kv_block_indexes
// and the selected logical / physical pages in shared memory for this CTA's ATTN (slots ascending,
// -1 padded: the valid slots form a prefix) with the count of its own ATTN slots (local_out: the
// row's valid slots).
// done_bar: one arrival per slot once its entries are written.
// Pair mode: both CTAs of the row's pair select (the same exact selection); half 0 writes
// kv_block_indexes, and local_out is the count of the half's own slots (kPairSlots half ..). Pair
// rows: both CTAs of the pair select the same pages (the same exact TopK of the same tagged
// records). Each sends its result, {logical, physical} per slot, to the other exactly once
// (st.async into the peer's peer_in, completing the transaction count of its peer_full barrier,
// armed with kPeerTopkBytes at the setup); a CTA whose peer's result has landed when its own SCORE
// ends (use_peer, tested by the caller before its TOPK) takes it instead of selecting and sends it
// back, so every pair CTA receives exactly one result (waited before the exit guard, see the
// kernel).
constexpr uint32_t kPeerTopkBytes = uint32_t(kTopK) * 8u;
__device__ __forceinline__ void st_async_peer_v2(uint32_t addr, uint32_t a, uint32_t b,
                                                 uint32_t remote_bar) {
  asm volatile(
      "st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1,%2}, [%3];" ::"r"(
          addr),
      "r"(a), "r"(b), "r"(remote_bar)
      : "memory");
}
// A CP4 row's owner selection (topk_row's CP4 branch, out of line: the head-sharded rows' TOPK code
// stays compact, and a call without a CP4 request fetches none of this): the row's forwarded LL
// records of this rank's index head, the pair split for the 1M class (cp4_split), into ids (scratch
// kIds) as topk::select writes them. (The kernel parameters it reads are few and read once: the
// records' base and, in the diagnostic binary, the deadline.)
template <bool kDiag>
__device__ __noinline__ void topk_cp4_select(const Params &p, uint8_t *scratch, int row,
                                             int visible, int half, bool cp4_split,
                                             uint64_t px_epoch, int tid, uint32_t peer_in_u32,
                                             uint32_t peer_full, const int2 *peer_in) {
  int *ids = reinterpret_cast<int *>(scratch + kIds);
  auto &rt = *reinterpret_cast<topk::ScratchKeys *>(scratch + kTopkScratch);
  Deadline<kDiag> dl;
  dl.start(p);
  uint64_t dl_end = 0ull;
  if constexpr (kDiag)
    dl_end = dl.end;
  const uint8_t *const recs =
      cp4::sc_rec(p, p.tp_rank, px_epoch, row / kRows, 0, (row % kRows) / 2);
  if (cp4_split) {
    // A pair row's two CTAs split the row's history pages (half 0: 0 .. n0 - 1, half 1: n0 .. n -
    // 1): each polls and ranks only its half's forwarded records (exact top 15 with their exact
    // keys), sends the 15 keys to the other CTA (its one message of the call into the peer's
    // peer_in, see kPeerTopkBytes) and merges both lists: the union of the halves' top 15 holds the
    // row's top 15, and both CTAs rank the same 30 exact keys (the same result).
    const int n = visible - 1, n0 = (n + 1) / 2;
    const int page0 = half != 0 ? n0 : 0;
    topk::select_ll_keys<kDiag>(recs + size_t(page0) * cp4::kScPageStride, px_epoch, row & 1,
                                half != 0 ? n - n0 : n0, page0, rt, dl_end);
    if (tid < 32) {
      if (tid < 16) {
        const uint64_t k = tid < 15 ? rt.selkey[tid] : 0ull;
        st_async_peer_v2(cluster_map(peer_in_u32 + 8u * uint32_t(tid), uint32_t(1 - half)),
                         uint32_t(k), uint32_t(k >> 32),
                         cluster_map(peer_full, uint32_t(1 - half)));
      }
      mbar_wait_cluster<kDiag>(p, dl, 0x664u, peer_full,
                               0u); // (every lane acquires the peer's keys)
      const int2 v = peer_in[tid < 30 && tid >= 15 ? tid - 15 : 0];
      const uint64_t key = tid < 15   ? rt.selkey[tid]
                           : tid < 30 ? (uint64_t(uint32_t(v.y)) << 32) | uint32_t(v.x)
                                      : 0ull;
      int rank = 0;
#pragma unroll 8
      for (int src = 0; src < 32; ++src)
        rank += __shfl_sync(0xffffffffu, key, src) > key ? 1 : 0;
      __syncwarp(); // (every lane read rt.selkey before rt.selected is rewritten below)
      if (tid < 30 && rank < 15)
        rt.selected[rank] = int(~uint32_t(key));
      __syncwarp();
      // (as select_ll's tail: the 15 history pages ascending, then the local page n)
      const int page = tid < 15 ? rt.selected[tid] : INT_MAX;
      int pos = 0;
#pragma unroll
      for (int k = 0; k < 15; ++k)
        pos += __shfl_sync(0xffffffffu, page, k) < page ? 1 : 0;
      if (tid < 15)
        ids[pos] = page;
      if (tid == 15)
        ids[15] = n;
      __syncwarp();
    }
  } else {
    topk::select_ll<kDiag>(recs, px_epoch, row & 1, visible, rt, ids, dl_end);
  }
}
template <bool kDiag>
__device__ __forceinline__ void
topk_row(const Params &p, uint8_t *scratch, int row, int kv, uint32_t tag, int tid, int half,
         bool paired, int *logical_out, int *phys_out, int *local_out, uint32_t done_bar,
         uint32_t table_full, int *kv_block_out, bool use_peer, const int2 *peer_in,
         uint32_t peer_in_u32, uint32_t peer_full, bool cp4, uint64_t px_epoch) {
  int *ids = reinterpret_cast<int *>(scratch + kIds);
  auto &rt = *reinterpret_cast<topk::Scratch *>(scratch + kTopkScratch);
  const int r = row % kRows, visible = visible_pages(kv, r);
  // A short page table goes into shared memory while the selection runs (no dependent L2 lookup
  // between the selection and the page copies); a long one is not copied (its 4-byte copies would
  // occupy the threads' issue for microseconds ahead of the selection): the selected entries are
  // read after it, from L2 (the MMA warp hinted the row's table there at the CTA's start).
  const int *table = p.kv_indices + p.kv_table_stride * (row / kRows);
  const bool copied = visible <= kTopkCopyPages;
  // A row that sees at most kTopK pages selects all of them (slot s = logical page s): its physical
  // pages are not looked up here (the CTA's producer copies them from its own early page-table
  // loads, and no other reader takes phys_out for such a row), so its table is not copied either
  // and warp 0 does not wait one L2 round trip ahead of the worker barrier before ATTN.
  const bool known = visible <= kTopK;
  // CP4 pair rows of more than 8 kSelThreads ranked pages (the 1M class: 16 records per thread)
  // split the owner selection between the pair's two CTAs (topk_cp4_select); shorter CP4 rows rank
  // all of their records on both CTAs and send their result as head-sharded pair rows do.
  const bool cp4_split = cp4 && paired && visible - 1 > 8 * topk::kSelThreads;
  if (!use_peer) {
    // (by warp 0, which alone looks the selected pages up below: its own copies' wait, no worker
    // barrier)
    if (copied && !known && tid < 32) {
      const uint32_t dst = smem_u32(scratch + kTopkTable);
      for (int i = tid; i < visible; i += 32)
        cp_async_4(dst + 4u * uint32_t(i), table + i);
      cp_async_commit();
    }
    bool selected = false;
    if constexpr (kCp4Enabled) {
      if (cp4) { // (a CP4 row: its head's scores forwarded by the four ranks, see reduce_page_cp4;
                 // out of line)
        topk_cp4_select<kDiag>(p, scratch, row, visible, half, cp4_split, px_epoch, tid,
                               peer_in_u32, peer_full, peer_in);
        selected = true;
      }
    }
    if (!selected)
      topk::select(score_rec(p, row, 0), tag, true, visible, rt, ids);
  }
  // Warp 0 (the selection's output is visible to it): the lookups, the outputs and the done
  // arrivals. The other warps go on; the caller's next worker barrier orders these shared-memory
  // results before any other reader.
  if (tid >= 32)
    return;
  if (!use_peer && copied && !known)
    cp_async_wait_all();
  __syncwarp();
  if (tid < kTopK) {
    int logical = -1, physical = -1; // (known rows: not looked up, see above)
    if (use_peer) {
      // The peer's result (its transactions completed: the caller's test; acquired here by each
      // reading lane).
      while (!mbar_test_cluster(peer_full, 0u)) {
      }
      const int2 v = peer_in[tid];
      logical = v.x;
      physical = v.y;
      // (a long row's table copy, issued at the CTA start, is still observed complete before the
      // CTA moves on)
      if (!copied && !known)
        while (!mbar_try(table_full, 0u)) {
        }
    } else if (known) {
      logical = ids[tid];
    } else if (copied) {
      logical = ids[tid];
      if (logical >= 0)
        physical = reinterpret_cast<const int *>(scratch + kTopkTable)[logical];
    } else {
      logical = ids[tid];
      // A long table: its bulk copy (issued at the CTA start from the row's 16-byte-aligned
      // address, topk_table_src) has long landed.
      while (!mbar_try(table_full, 0u)) {
      }
      const int *big = reinterpret_cast<const int *>(
          scratch + kTopkTableBig +
          (reinterpret_cast<uintptr_t>(table) - topk_table_src(p, row / kRows)));
      if (logical >= 0)
        physical = big[logical];
    }
    logical_out[tid] = logical;
    phys_out[tid] = physical;
    const uint32_t valid = __ballot_sync(0x0000ffffu, logical >= 0);
    if (tid == 0)
      *local_out =
          paired ? min(max(__popc(valid) - kPairSlots * half, 0), kPairSlots) : __popc(valid);
    // The CTA's own ATTN (the producer's page copies) waits only for the shared-memory selection:
    // arrive first, then the global output (kv_block_indexes is first touched here, its
    // kernel-parameter line cold this late in the kernel; no reader in this kernel).
    mbar_arrive(done_bar);
    // Pair rows: this CTA's result into the peer's peer_in (one 8-byte asynchronous store per
    // slot); a CP4 pair row of the split selection sent its half's keys instead (both CTAs merged
    // the same lists).
    if (paired && !cp4_split)
      st_async_peer_v2(cluster_map(peer_in_u32 + 8u * uint32_t(tid), uint32_t(1 - half)),
                       uint32_t(logical), uint32_t(physical),
                       cluster_map(peer_full, uint32_t(1 - half)));
    if (half == 0)
      kv_block_out[row * kTopK + tid] = logical; // (p.kv_block_indexes, stashed at the CTA start)
  }
}

} // namespace mega_attention_b9_12::MEGA_ATTENTION_NS::score
