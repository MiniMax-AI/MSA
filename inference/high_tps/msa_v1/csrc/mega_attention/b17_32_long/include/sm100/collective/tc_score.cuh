/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// SCORE on the tensor cores and TOPK. A page's score for row r is the maximum over its tokens of
// qi[r] . QMUL4(ki) (the MegaAttention indexer formula, FP32 accumulation); every scored page lies
// before the row's local page, so all its tokens are visible. Per page, one worker group decodes
// the 128 keys (one thread per key) into its tensor-memory operand slot, the issue thread
// multiplies them by the request's QI tile (M128 keys x N8: the 8 rows, no padding) and the group
// reduces the accumulator to tagged score records. TOPK selects the exact FP32 top-15 history pages
// plus the local page.
#pragma once

#include "../common/cp4.cuh"
#include "../common/math.cuh"
#include "../common/pipe.cuh"
#include "../common/tc_mma.cuh"
#include "op_topk.cuh"

namespace mega_attention_b17_32_long::MEGA_ATTENTION_NS::score {

// Byte offset of (token, 16-byte quarter) inside a 128B-swizzled 64-byte-row page.
__device__ __forceinline__ int swizzled_page_offset(int token, int quarter) {
  return (token >> 1) * 128 + ((((token & 1) * 4 + quarter) ^ ((token >> 1) & 7)) * 16);
}
// The segment of page k of the CTA's range (score_work: at most two, in range order).
__device__ __forceinline__ int page_seg(const ScoreWork &w, int k) {
  return w.segs > 1 && k >= w.seg[1].local ? 1 : 0;
}
__device__ __forceinline__ uint8_t *score_rec(const Params &p, int row, int page) {
  return p.arena + arena::kScoreRec + (size_t(row) * kMaxPages + page) * 8;
}

// The KI page buffers: page k of the CTA's range uses buffer k % kKiBufs (in the ring's region),
// filled by one TMA box (codes) and one bulk copy (scales) on the buffer's full barrier, fill
// k / kKiBufs completing phase (k / kKiBufs) & 1. The producer fills pages 0 .. kKiBufs - 1; a
// later page is loaded by one thread of the owning group once the group's four warps have decoded
// the buffer's previous page (score_group).
struct KiRing {
  uint32_t ring_base, full;
  __device__ __forceinline__ uint32_t buffer(int b) const {
    return ring_base + uint32_t(b) * kKiPageStride;
  }
  __device__ __forceinline__ uint32_t full_bar(int b) const { return full + 8u * uint32_t(b); }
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

// The segments' QI tiles (8 rows each: the products run at N = 8) from the QI finishers' tagged
// records (thread = record, at most one per worker thread), then a proxy fence for the tensor cores
// and the worker barrier. In two steps: qi_rec_load issues the thread's record load (a row CTA
// keeps it in flight across its Q-head finish), stage_qi_tiles polls until it carries this call's
// tag and writes the tile.
constexpr int kQiRecs = kRows * (kHeadDim / 8); // 128 per request
static_assert(kMaxScoreSegs * kQiRecs <= kWorkerThreads, "one QI record per worker thread");
__device__ __forceinline__ const uint8_t *qi_rec_src(const Params &p, const ScoreWork &w, int tid) {
  const int s = tid / kQiRecs, rec = tid % kQiRecs, r = rec / (kHeadDim / 8),
            m = rec % (kHeadDim / 8);
  return p.arena + arena::kQiRec + (size_t(kRows * w.seg[s].request + r) * (kHeadDim / 8) + m) * 16;
}
__device__ __forceinline__ bool has_cp4_seg(const ScoreWork &w) {
  return w.seg[0].cp4 != 0 || (w.segs > 1 && w.seg[1].cp4 != 0);
}
__device__ __forceinline__ uint4 qi_rec_load(const Params &p, const ScoreWork &w, int tid) {
  return tid < w.segs * kQiRecs && !has_cp4_seg(w) ? ld_rec(qi_rec_src(p, w, tid))
                                                   : make_uint4(0u, 0u, 0u, 0u);
}
// A range with a CP4 segment: its tile holds the four index heads' QI (32 rows, head-major), the
// own head's from the local QI records, the others' from their owners' LL records in this rank's
// peer-exchange copy (polled until they carry this call's PX epoch); a head-sharded segment's tile
// as stage_qi_tiles writes it. Records spread over the workers.
template <bool kDiag>
__device__ __noinline__ void cp4_stage_qi(const Params &p, const Deadline<kDiag> &dl,
                                          uint8_t *scratch, const ScoreWork &w, uint32_t tag,
                                          uint64_t px_epoch, int tid) {
  const int rank = p.tp_rank;
  const bool c0 = w.seg[0].cp4 != 0, c1 = w.segs > 1 && w.seg[1].cp4 != 0;
  const int n0 = c0 ? kWorld * kQiRecs : kQiRecs,
            n1 = w.segs > 1 ? (c1 ? kWorld * kQiRecs : kQiRecs) : 0;
  const uint8_t *px = cp4::payload(p, rank);
#pragma unroll 1
  for (int i = tid; i < n0 + n1; i += kWorkerThreads) {
    const int s = i < n0 ? 0 : 1, idx = s ? i - n0 : i;
    const bool c4 = s ? c1 : c0;
    const int h = c4 ? idx / kQiRecs : rank, rec = idx % kQiRecs, r = rec / (kHeadDim / 8),
              m = rec % (kHeadDim / 8);
    const int tok = kRows * w.seg[s].request + r;
    uint32_t lo, hi;
    if (h == rank) {
      const uint8_t *src = p.arena + arena::kQiRec + (size_t(tok) * (kHeadDim / 8) + m) * 16;
      uint4 v = ld_rec(src);
      while (v.w != tag) {
        dl.check(p, 0x608u + uint32_t(s), v.w, tag);
        v = ld_rec(src);
      }
      lo = v.x;
      hi = v.y;
    } else {
      const uint8_t *src = px + cp4::qi_off(px_epoch, h, tok, m);
      uint64_t d, e;
      cp4::ld_ll(src, d, e);
      while (e != px_epoch) {
        dl.check(p, 0x60au + uint32_t(s), e, px_epoch);
        cp4::ld_ll(src, d, e);
      }
      lo = uint32_t(d);
      hi = uint32_t(d >> 32);
    }
    const uint32_t tile =
        c4 ? kCp4QiTile + uint32_t(s) * kCp4QiTileBytes : kQiTile + uint32_t(s) * kQiTileBytes;
    *reinterpret_cast<uint2 *>(scratch + tile + sw128_offset(c4 ? kRows * h + r : r, 8 * m)) =
        make_uint2(lo, hi);
  }
}
template <bool kDiag>
__device__ __forceinline__ void stage_qi_tiles(const Params &p, const Deadline<kDiag> &dl,
                                               uint8_t *scratch, const ScoreWork &w, uint32_t tag,
                                               uint64_t px_epoch, int tid, uint4 v) {
  static_assert(kQiTileBytes == kRows * 128, "the QI tile holds exactly the request's rows");
  if (has_cp4_seg(w)) {
    cp4_stage_qi<kDiag>(p, dl, scratch, w, tag, px_epoch, tid);
  } else if (tid < w.segs * kQiRecs) {
    const int s = tid / kQiRecs, rec = tid % kQiRecs, r = rec / (kHeadDim / 8),
              m = rec % (kHeadDim / 8);
    while (v.w != tag) {
      dl.check(p, 0x600u + uint32_t(s), v.w, tag);
      v = ld_rec(qi_rec_src(p, w, tid));
    }
    *reinterpret_cast<uint2 *>(scratch + kQiTile + s * kQiTileBytes + sw128_offset(r, 8 * m)) =
        make_uint2(v.x, v.y);
  }
  fence_proxy_async_shared();
  worker_sync();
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

// The warp's maximum of one FP32 value (exact; NaN inputs are ignored, as fmaxf does).
__device__ __forceinline__ float redux_max_f32(float x) {
  float r;
  asm volatile("redux.sync.max.f32 %0, %1, 0xffffffff;" : "=f"(r) : "f"(x));
  return r;
}

// The group's per-page side duties sit on the warps of sub-partitions 2 and 3 (warp gw of a group
// runs on sub-partition gw): sub-partitions 0 and 1 also run the two SCORE issue threads (MMA warp,
// producer warp). The refill of the KI buffers on warp 2 + (group & 1), the cross-warp combine of
// the page maxima on the other one.
__device__ __forceinline__ int refill_warp(int group) { return 2 + (group & 1); }
__device__ __forceinline__ int combine_warp(int group) { return 3 - (group & 1); }

// The accumulator of one page (lane = key, column = row) reduced to the 8 rows' maxima: per warp by
// redux.sync, across the group's four warps through shared memory (maxima buffer buf = the parity
// of the group's page count: the next write of the same buffer follows the group barrier of the
// group's next page, which every reader of this one has passed); one score record per row.
__device__ __forceinline__ void reduce_page(const Params &p, uint8_t *scratch, uint32_t acc,
                                            int group, int gw, int lane, int request, int page,
                                            uint32_t buf, uint32_t tag) {
  uint32_t v[8];
  tmem_ld8(acc, v);
  float *const set = reinterpret_cast<float *>(scratch + kScoreMaxima) +
                     (int(buf) * kGroups + group) * kGroupWarps * kRows;
  // The eight rows' maxima over the warp's 32 keys: eight independent warp reductions
  // (redux.sync.max.f32, exact; the results are warp-uniform), stored by lane 0 as two 16-byte
  // words.
  float r[kRows];
#pragma unroll
  for (int j = 0; j < kRows; ++j)
    r[j] = redux_max_f32(__uint_as_float(v[j]));
  if (lane == 0) {
    float4 *const mine = reinterpret_cast<float4 *>(set + gw * kRows);
    mine[0] = make_float4(r[0], r[1], r[2], r[3]);
    mine[1] = make_float4(r[4], r[5], r[6], r[7]);
  }
  tc_fence_before();
  group_sync(group);
  if (gw == combine_warp(group) && lane < kRows) {
    const float m = fmaxf(fmaxf(set[lane], set[kRows + lane]),
                          fmaxf(set[2 * kRows + lane], set[3 * kRows + lane]));
    st_rec64(score_rec(p, kRows * request + lane, page), __float_as_uint(m), tag);
  }
}
// A CP4 page (local page j of request `request`: page 4 j + rank): the accumulator's 32 columns
// (head h, row r: column 8 h + r) reduced the same way; then lane 8 h + r of the combine warp holds
// the page's score of (row r, head h), and the even lanes send it with the odd neighbour's (row r +
// 1) as one LL record to head h's owner (its peer-exchange copy; this rank's own head: its arena),
// stamped with the call's PX epoch.
__device__ __forceinline__ void reduce_page_cp4(const Params &p, uint8_t *scratch, uint32_t acc,
                                                int group, int gw, int lane, int request, int j,
                                                uint32_t buf, uint64_t px_epoch) {
  float *const set = reinterpret_cast<float *>(scratch + kCp4Maxima) +
                     (int(buf) * kGroups + group) * kGroupWarps * 32;
  float4 *const mine = reinterpret_cast<float4 *>(set + gw * 32);
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    uint32_t v[8];
    tmem_ld8(acc + uint32_t(8 * c), v);
    float r[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
      r[i] = redux_max_f32(__uint_as_float(v[i]));
    if (lane == 0) {
      mine[2 * c] = make_float4(r[0], r[1], r[2], r[3]);
      mine[2 * c + 1] = make_float4(r[4], r[5], r[6], r[7]);
    }
  }
  tc_fence_before();
  group_sync(group);
  if (gw == combine_warp(group)) {
    const float m = fmaxf(fmaxf(set[lane], set[32 + lane]), fmaxf(set[64 + lane], set[96 + lane]));
    const uint32_t odd = __shfl_xor_sync(0xffffffffu, __float_as_uint(m), 1);
    if ((lane & 1) == 0) {
      const int h = lane >> 3, q = (lane & (kRows - 1)) >> 1, rank = p.tp_rank;
      uint8_t *const dst = h == rank
                               ? p.arena + arena::kCp4Own +
                                     ((size_t(request) * (kRows / 2) + q) * kCp4Local + j) * 16
                               : cp4::payload(p, h) + cp4::score_off(px_epoch, request, q,
                                                                     cp4::score_slot(rank, h), j);
      cp4::st_ll(dst, uint64_t(__float_as_uint(m)) | (uint64_t(odd) << 32), px_epoch);
    }
  }
}

// The producer lane: the first kKiBufs pages of the range (the groups refill their buffers). The
// ring's region is first written once PROJ released every slot (ring item next_item + k reuses slot
// k: its empty phase is waited, not advanced). Pages that may hold rows written by this call wait
// for every KI finisher.
template <bool kDiag>
__device__ __forceinline__ void
produce_score(const Params &p, const Deadline<kDiag> &dl, const Ring &ring, const KiRing &ki,
              const ScoreWork &w, const int (&kv)[kBatch], const int *pages, uint32_t next_item,
              uint64_t epoch) {
  if (w.pages == 0)
    return;
  const uint64_t policy = l2_evict_first();
  for (int s = 0; s < kRingSlots; ++s) {
    const uint32_t reuse =
        next_item + (uint32_t(s) + kRingSlots - next_item % kRingSlots) % kRingSlots;
    mbar_wait<kDiag>(p, dl, 0x318u, ring.empty_bar(reuse), Ring::phase(reuse) ^ 1u);
  }
  bool ki_ready = false;
  const int n = min(w.pages, kKiBufs);
  for (int k = 0; k < n; ++k) {
    const ScoreSeg &sg = w.seg[page_seg(w, k)];
    if (!ki_ready &&
        sg.first + (k - sg.local) >= fresh_index(kv[sg.request], sg.cp4 != 0, p.tp_rank)) {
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
// wait for each other. A range with a CP4 segment uses ScoreTmem<true> (its CP4 pages at N = 32:
// the four index heads' QI tile); otherwise the head-sharded layout.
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
  const bool c40 = w.seg[0].cp4 != 0, c41 = w.segs > 1 && w.seg[1].cp4 != 0, c4 = c40 || c41;
  const uint64_t qi0 = sw128_desc(scratch_u32 + (c40 ? kCp4QiTile : kQiTile));
  const uint64_t qi1 =
      sw128_desc(scratch_u32 + (c41 ? kCp4QiTile + kCp4QiTileBytes : kQiTile + kQiTileBytes));
  const uint32_t desc0 = ts_desc(c40 ? 4 * kScoreN : kScoreN),
                 desc1 = ts_desc(c41 ? 4 * kScoreN : kScoreN);
  const uint32_t a0 = tmem + (c4 ? ScoreTmem<true>::kA : ScoreTmem<false>::kA);
  const uint32_t d0 = tmem + (c4 ? ScoreTmem<true>::kAcc : ScoreTmem<false>::kAcc);
  const uint32_t dc = c4 ? ScoreTmem<true>::kAccCols : ScoreTmem<false>::kAccCols;
  while (count[0] < np[0] || count[1] < np[1]) {
    bool issued = false;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int g = g0 + j;
      const uint32_t n = uint32_t(count[j]), k2 = n & 1u, bar = 8u * (2u * uint32_t(g) + k2);
      if (count[j] >= np[j] || !mbar_test(dq_ready + bar, (n >> 1) & 1u))
        continue;
      issued = true;
      tc_fence_after();
      const uint32_t a = a0 + uint32_t(64 * g) + 32u * k2;
      const uint32_t d = d0 + 2u * dc * uint32_t(g) + dc * k2;
      const bool s1 = g + kGroups * int(n) >= boundary; // page g + kGroups n of the range
      const uint64_t qi = s1 ? qi1 : qi0;
      const uint32_t desc = s1 ? desc1 : desc0;
#pragma unroll
      for (int k = 0; k < kHeadDim / 32; ++k)
        mma_f8_ts_desc(d, a + uint32_t(8 * k), qi + uint64_t(2 * k), desc, k != 0);
      tc_commit(mma_done + bar);
      ++count[j];
    }
    // Nothing decoded yet: a short back-off instead of a tight poll (the issue thread shares its
    // sub-partition with one warp of every worker group; a product is waited only after the group's
    // next decode).
    if (!issued)
      __nanosleep(20);
    dl.check(p, 0x720u + uint32_t(g0), uint64_t(count[0]), uint64_t(count[1]));
  }
}

// A worker group (4 warps, 128 threads: thread gtid = key) over its pages (k = group, group + 4,
// ..): per page wait for its data (buffer k % kKiBufs, phase (k / kKiBufs) & 1), decode into
// operand stage n % 2 (n = the group's page count), signal the issue thread (dq_ready), then reduce
// the previous page (its product ran while this one was decoded). Once every warp of the group
// decoded page k (the page's dq_ready phase), one thread (lane 0 of refill_warp(group)) refills the
// buffer with page k + kKiBufs (one TMA box + one bulk copy, as the producer's first fills), ahead
// of the reduce. Operand stage n % 2 is rewritten only after page n - 2's product was waited
// (before page n - 2's reduce), accumulator n % 2 only after page n - 2 was reduced (before the
// decode of page n). A CP4 segment's pages: N = 32 (ScoreTmem<true> for the whole range), their
// scores go to the index heads' owners.
template <bool kDiag>
__device__ __forceinline__ void
score_group(const Params &p, const Deadline<kDiag> &dl, const KiRing &ki, uint8_t *scratch,
            uint32_t tmem, const ScoreWork &w, const int (&kv)[kBatch], const int *pages,
            uint32_t dq_ready, uint32_t mma_done, uint64_t epoch, uint32_t tag, uint64_t px_epoch,
            int group, int gw, int lane) {
  if (w.pages == 0)
    return;
  const int gtid = gw * 32 + lane;
  const uint32_t quadrant = uint32_t(32 * gw) << 16;
  const bool c4 = w.seg[0].cp4 != 0 || (w.segs > 1 && w.seg[1].cp4 != 0);
  const uint32_t dc = c4 ? ScoreTmem<true>::kAccCols : ScoreTmem<false>::kAccCols;
  const uint32_t operand =
      tmem + (c4 ? ScoreTmem<true>::kA : ScoreTmem<false>::kA) + uint32_t(64 * group) + quadrant;
  const uint32_t acc = tmem + (c4 ? ScoreTmem<true>::kAcc : ScoreTmem<false>::kAcc) +
                       2u * dc * uint32_t(group) + quadrant;
  const uint32_t bars = 8u * uint32_t(2 * group);
  // The range's segments in registers: page k belongs to segment 1 from k = boundary on; its
  // logical page is k + shift, its first page that may hold this call's rows fresh.
  const int boundary = w.segs > 1 ? w.seg[1].local : 0x7fffffff;
  const int request0 = w.seg[0].request, shift0 = w.seg[0].first - w.seg[0].local;
  const int request1 = w.segs > 1 ? w.seg[1].request : request0;
  const int shift1 = w.segs > 1 ? w.seg[1].first - w.seg[1].local : shift0;
  // A CP4 segment's range index k + shift is this rank's local page index j (page 4 j + rank).
  const bool c40 = w.seg[0].cp4 != 0, c41 = w.segs > 1 ? w.seg[1].cp4 != 0 : c40;
  const int fresh0 = fresh_index(kv[request0], c40, p.tp_rank),
            fresh1 = fresh_index(kv[request1], c41, p.tp_rank);
  const uint64_t policy = l2_evict_first();
  const int npages =
      w.pages; // in a register (the loop's asm statements would reload the shared copy)
  const bool refiller = gw == refill_warp(group) && lane == 0;
  bool ki_ready = false;
  uint32_t count = 0u;
  int prev_page = 0, prev_request = 0;
  bool prev_cp4 = false;
  int b = group;      // k % kKiBufs, advanced by kGroups per page
  uint32_t fill = 0u; // k / kKiBufs
  for (int k = group; k < npages; k += kGroups, ++count) {
    const uint32_t buf = ki.buffer(b);
    mbar_wait<kDiag>(p, dl, 0x31bu, ki.full_bar(b), fill & 1u);
    const uint32_t k2 = count & 1u;
    decode_page(buf, gtid, operand + 32u * k2);
    tc_fence_before();
    __syncwarp();
    if (lane == 0)
      mbar_arrive(dq_ready + bars + 8u * k2);
    // The buffer takes page k + kKiBufs as soon as the group's four warps decoded page k: the
    // refill lane waits for the page's dq_ready phase (the four warps' arrivals right after their
    // decodes, which consumed their buffer loads) instead of the reduce's group barrier, so the
    // refill is requested before the reduce of the previous page (longer in flight). The other
    // warps never wait for the refill lane before arriving, and the phase cannot run ahead: its
    // next completion needs this warp's arrival for page k + 8.
    const int kn = k + kKiBufs;
    if (refiller && kn < npages) {
      mbar_wait<kDiag>(p, dl, 0x31fu, dq_ready + bars + 8u * k2, (count >> 1) & 1u);
      const bool s1 = kn >= boundary;
      if (!ki_ready && kn + (s1 ? shift1 : shift0) >= (s1 ? fresh1 : fresh0)) {
        // Pages that may hold this call's rows: every KI finisher published (generic stores read by
        // the async proxy).
        Counter::at(p.arena, arena::kCntKiReady)
            .spin<kDiag>(p, dl, 0x311u, uint64_t(kKiReadyArrivals) * epoch);
        fence_proxy_async_global();
        ki_ready = true;
      }
      load_ki_page(p, ki, kn, pages[kn], policy);
    }
    __syncwarp(); // the refill lane rejoins its warp before the reduce's tcgen05.ld.sync.aligned
    if (count > 0) {
      const uint32_t n = count - 1u, kp = n & 1u;
      mbar_wait<kDiag>(p, dl, 0x730u + uint32_t(group), mma_done + bars + 8u * kp, (n >> 1) & 1u);
      tc_fence_after();
      if (prev_cp4)
        reduce_page_cp4(p, scratch, acc + dc * kp, group, gw, lane, prev_request, prev_page, kp,
                        px_epoch);
      else
        reduce_page(p, scratch, acc + dc * kp, group, gw, lane, prev_request, prev_page, kp, tag);
    } else {
      group_sync(group); // the group's first page: every warp has decoded it
    }
    __syncwarp(); // the warp converges before the next page's tcgen05.st.sync.aligned
    const bool s1 = k >= boundary;
    prev_page = k + (s1 ? shift1 : shift0);
    prev_request = s1 ? request1 : request0;
    prev_cp4 = s1 ? c41 : c40;
    b += kGroups;
    if (b >= kKiBufs) {
      b -= kKiBufs;
      ++fill;
    }
  }
  if (count > 0) {
    const uint32_t n = count - 1u, kp = n & 1u;
    mbar_wait<kDiag>(p, dl, 0x730u + uint32_t(group), mma_done + bars + 8u * kp, (n >> 1) & 1u);
    tc_fence_after();
    if (prev_cp4)
      reduce_page_cp4(p, scratch, acc + dc * kp, group, gw, lane, prev_request, prev_page, kp,
                      px_epoch);
    else
      reduce_page(p, scratch, acc + dc * kp, group, gw, lane, prev_request, prev_page, kp, tag);
  }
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
static_assert(kIds + 64 <= kQiTile, "TopK scratch fits before the SCORE scratch");
// The row's page-table entries (logical -> physical, int [visible pages]), copied during the
// selection: free once the CTA's SCORE is done (the PROJ region), before the row's Q tile.
constexpr uint32_t kTopkTable = 8192;
static_assert(kIds + 64 <= kTopkTable && kTopkTable + kMaxPages * 4 <= kQiTile,
              "the TopK page table fits");
// A CP4 row's score source (all 512 worker threads, pages tid + 512 i: one residue r = tid % 4 per
// thread, so its pages are local pages j = tid / 4 + 128 i of rank r): this rank's own pages in its
// arena, the others' in its peer-exchange copy.
template <bool kDiag>
__device__ __forceinline__ topk::LlSrc<kDiag>
cp4_score_src(const Params &p, const Deadline<kDiag> &dl, int row, uint64_t px_epoch, int tid) {
  const int rank = p.tp_rank, src = tid & (kWorld - 1), request = row / kRows,
            q = (row % kRows) >> 1;
  const int j = tid >> 2;
  const uint8_t *base =
      src == rank
          ? p.arena + arena::kCp4Own + ((size_t(request) * (kRows / 2) + q) * kCp4Local + j) * 16
          : cp4::payload(p, rank) +
                cp4::score_off(px_epoch, request, q, cp4::score_slot(src, rank), j);
  return topk::LlSrc<kDiag>{base, px_epoch, (row & 1) != 0, &p, dl};
}

// The worker threads: the exact selection over the row's score records (a CP4 row: over the
// gathered CP4 records, topk::select_cp4), then kv_block_indexes and the selected logical /
// physical pages (slots ascending, -1 padded: the valid slots form a prefix) in shared memory for
// this CTA's ATTN (done_bar: one arrival per slot once its entries are written).
template <bool kDiag>
__device__ __forceinline__ void topk_row(const Params &p, const Deadline<kDiag> &dl,
                                         uint8_t *scratch, int row, int kv, uint32_t tag,
                                         uint64_t px_epoch, int tid, int *logical_out,
                                         int *phys_out, uint32_t done_bar) {
  int *ids = reinterpret_cast<int *>(scratch + kIds);
  auto &rt = *reinterpret_cast<topk::Scratch *>(scratch + kTopkScratch);
  const int r = row % kRows, visible = visible_pages(kv, r);
  // The row's page table into shared memory while the selection runs (no dependent L2 lookup
  // between the selection and the page copies).
  {
    const int *table = p.kv_indices + p.kv_table_stride * (row / kRows);
    const uint32_t dst = smem_u32(scratch + kTopkTable);
    for (int i = tid; i < visible; i += kWorkerThreads)
      cp_async_4(dst + 4u * uint32_t(i), table + i);
    cp_async_commit();
  }
  if (cp4_request(kv))
    topk::select_cp4<kDiag>(cp4_score_src<kDiag>(p, dl, row, px_epoch, tid), visible, rt, ids, tid);
  else
    topk::select(score_rec(p, row, 0), tag, visible, rt, ids, tid);
  // (select waited this thread's page-table copies before its last barrier: the entries are
  // visible.)
  if (tid < kTopK) {
    const int logical = ids[tid];
    const int physical =
        logical >= 0 ? reinterpret_cast<const int *>(scratch + kTopkTable)[logical] : -1;
    p.kv_block_indexes[row * kTopK + tid] = logical;
    logical_out[tid] = logical;
    phys_out[tid] = physical;
    mbar_arrive(done_bar);
  }
}

} // namespace mega_attention_b17_32_long::MEGA_ATTENTION_NS::score
