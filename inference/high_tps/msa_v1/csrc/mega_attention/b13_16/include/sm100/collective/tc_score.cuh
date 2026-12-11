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

namespace mega_attention_b13_16::MEGA_ATTENTION_NS::score {

// Byte offset of (token, 16-byte quarter) inside a 128B-swizzled 64-byte-row page.
__device__ __forceinline__ int swizzled_page_offset(int token, int quarter) {
  return (token >> 1) * 128 + ((((token & 1) * 4 + quarter) ^ ((token >> 1) & 7)) * 16);
}
// The segment of page k of the CTA's range (score_work: at most two, in range order).
__device__ __forceinline__ int page_seg(const ScoreWork &w, int k) {
  return w.segs > 1 && k >= w.seg[1].local ? 1 : 0;
}
// The page of a segment's item (CP4, the context-parallel indexer mode of cp4.cuh: a CP4 request's
// item j is this rank's page 4 j + rank).
__device__ __forceinline__ int seg_page(const ScoreSeg &s, int item, int rank) {
  return s.cp4 ? kWorld * item + rank : item;
}
// Whether any segment of the range is CP4.
__device__ __forceinline__ bool range_cp4(const ScoreWork &w) {
  return w.seg[0].cp4 || (w.segs > 1 && w.seg[1].cp4);
}
__device__ __forceinline__ uint8_t *score_rec(const Params &p, int row, int page) {
  return p.arena + arena::kScoreRec + (size_t(row) * kMaxPages + page) * 8;
}

// The KI page buffers: page k of the CTA's range uses buffer k % kKiBufs (in the ring's region).
// The producer's first fill of each buffer (pages 0 .. kKiBufs - 1) completes its full barrier
// (phase 0); later pages are copied by the owning group's warps themselves (cp.async, each warp the
// quarter of the page it decodes), once that warp has decoded the buffer's previous page.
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
__device__ __forceinline__ uint4 qi_rec_load(const Params &p, const ScoreWork &w, int tid) {
  return tid < w.segs * kQiRecs ? ld_rec(qi_rec_src(p, w, tid)) : make_uint4(0u, 0u, 0u, 0u);
}
template <bool kDiag>
__device__ __forceinline__ void stage_qi_tiles(const Params &p, const Deadline<kDiag> &dl,
                                               uint8_t *scratch, const ScoreWork &w, uint32_t tag,
                                               int tid, uint4 v) {
  static_assert(kQiTileBytes >= kRows * 128, "the QI tile holds the request's rows");
  if (tid < w.segs * kQiRecs) {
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
// A range with a CP4 segment (every worker thread): a head-sharded segment's tile as above (rows
// 0..7: this rank's QI); a CP4 segment's tile holds the four index heads' rows (row 8 h + r: head
// h's row r), this rank's from its QI records, the peers' from the records their QI finishers sent
// into this rank's peer-exchange region (epoch-checked). All loads of a thread are in flight at
// once.
template <bool kDiag>
__device__ __noinline__ void stage_qi_tiles_cp4(const Params &p, const Deadline<kDiag> &dl,
                                                uint8_t *scratch, const ScoreWork &w, uint32_t tag,
                                                uint64_t epoch) {
  const int tid = int(threadIdx.x), rank = p.tp_rank;
  const int n0 = w.seg[0].cp4 ? kWorld * kQiRecs : kQiRecs;
  const int n1 = w.segs > 1 ? (w.seg[1].cp4 ? kWorld * kQiRecs : kQiRecs) : 0;
  constexpr int kPer = 2 * kWorld * kQiRecs / kWorkerThreads; // 2
  const uint8_t *src[kPer];
  uint32_t dst[kPer];
  bool ll[kPer], live[kPer];
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    const int i = tid + j * kWorkerThreads;
    live[j] = i < n0 + n1;
    const int s = i < n0 ? 0 : 1, idx = i < n0 ? i : i - n0;
    const ScoreSeg &sg = w.seg[s];
    const int h = sg.cp4 ? idx / kQiRecs : rank, rec = idx % kQiRecs, r = rec / (kHeadDim / 8),
              m = rec % (kHeadDim / 8);
    const int tok = kRows * sg.request + r;
    ll[j] = h != rank;
    src[j] = ll[j] ? p.tp_unicast + cp4::qi_offset(p, epoch, h, tok, m)
                   : p.arena + arena::kQiRec + (size_t(tok) * (kHeadDim / 8) + m) * 16;
    dst[j] = uint32_t(s) * kQiTileBytes + sw128_offset(sg.cp4 ? kRows * h + r : r, 8 * m);
  }
  uint64_t lo[kPer], hi[kPer];
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    lo[j] = 0ull;
    hi[j] = 0ull;
    if (live[j])
      cp4::ld_ll(src[j], lo[j], hi[j]); // a QI record is {8 dims, 0, tag}: its tag is hi >> 32
  }
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    if (!live[j])
      continue;
    while (ll[j] ? hi[j] != epoch : uint32_t(hi[j] >> 32) != tag) {
      dl.check(p, 0x640u + uint32_t(ll[j]), hi[j], ll[j] ? epoch : tag);
      cp4::ld_ll(src[j], lo[j], hi[j]);
    }
    *reinterpret_cast<uint2 *>(scratch + kQiTile + dst[j]) =
        make_uint2(uint32_t(lo[j]), uint32_t(lo[j] >> 32));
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

// Maximum of a float over the warp (redux.sync .f32: sm_100a / sm_100f family; NaN inputs are
// ignored as by fmaxf).
__device__ __forceinline__ float redux_max_f32(float v) {
  float r;
  asm volatile("redux.sync.max.f32 %0, %1, 0xffffffff;" : "=f"(r) : "f"(v));
  return r;
}

// The accumulator of one page (lane = key, column = row) reduced to the 8 rows' maxima: per warp by
// redux.sync, across the group's four warps through shared memory ([chunk][row][warp] maxima sets;
// buffer buf = the parity of the group's page count: the next write of the same buffer follows the
// group barrier of the group's next page, which every reader of this one has passed); one score
// record per row. A CP4 page (chunks = 4: item j of this rank) reduces the accumulator's four
// 8-column chunks (index head c's 8 rows) the same way, one record per (row, head) at the row's
// slot cp4_slot(c, j) (the same FP32 values and max order as a head-sharded page).
__host__ __device__ constexpr int cp4_slot(int head, int item) {
  return (kMaxPages / kWorld) * head + item;
}
// The group warp that writes a page's score records after the group barrier, and the one whose lane
// 0 refills the KI buffers: both off the SM sub-partitions of the SCORE issue threads (warps
// kMmaWarp and kProducerWarp share theirs with the groups' warps 0 and 1, which arrive last at the
// group barrier).
constexpr int kRecordWarp = 3;
constexpr int kRefillWarp = 2;
// kCp4: a range with a CP4 segment (its maxima sets hold four chunks); otherwise chunks == 1 and a
// set is [row][warp].
template <bool kCp4>
__device__ __forceinline__ void reduce_page(const Params &p, uint8_t *scratch, uint32_t acc,
                                            int group, int gw, int lane, int gtid, int request,
                                            int page, uint32_t buf, uint32_t tag, int chunks) {
  if constexpr (!kCp4)
    chunks = 1;
  constexpr int kSetChunks = kCp4 ? kScoreChunks : 1;
  float *const set = reinterpret_cast<float *>(scratch + kScoreMaxima) +
                     (int(buf) * kGroups + group) * kSetChunks * kGroupWarps * kRows;
  if (!kCp4 || chunks == 1) {
    uint32_t v[8];
    tmem_ld8(acc, v);
    // The warp's maximum of each row over its 32 keys: one redux.sync per row (exact, fmax
    // semantics), then lane 0 writes the warp's 8 maxima.
    float z[8];
#pragma unroll
    for (int j = 0; j < 8; ++j)
      z[j] = redux_max_f32(__uint_as_float(v[j]));
    if (lane == 0) {
#pragma unroll
      for (int r = 0; r < kRows; ++r)
        set[r * kGroupWarps + gw] = z[r];
    }
  } else if constexpr (kCp4) {
    // A CP4 page (32 columns: index head c's 8 rows at columns 8 c .. 8 c + 7). Two 16-lane loads
    // give each thread four keys (lanes t / 4, + 8, + 16, + 24 of the warp's quadrant) of eight
    // columns (8 i + 2 (t % 4) + e): their maxima in registers, then three exchange steps over the
    // eight threads sharing those columns (lane bits 4, 3, 2), each step keeping half of the
    // columns, leave every thread the maximum of one column over the warp's 32 keys. Exact and
    // order-free as redux.sync (max.f32: NaN ignored, +0 > -0, as redux.sync.max.f32), without
    // redux.sync, whose per-SM throughput would bound the CP4 pages (32 per warp and page).
    static_assert(kScoreChunks * 8 == 32, "a CP4 accumulator holds 32 columns");
    uint32_t lo[16], hi[16];
    tmem_ld16x256b_x4_nowait(acc, lo);
    tmem_ld16x256b_x4_nowait(acc + (16u << 16), hi);
    tmem_wait_ld();
    float m[8]; // m[2 i + e]: column 8 i + 2 (lane % 4) + e
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int e = 0; e < 2; ++e)
        m[2 * i + e] =
            fmaxf(fmaxf(__uint_as_float(lo[4 * i + e]), __uint_as_float(lo[4 * i + 2 + e])),
                  fmaxf(__uint_as_float(hi[4 * i + e]), __uint_as_float(hi[4 * i + 2 + e])));
    const bool b4 = (lane & 16) != 0, b3 = (lane & 8) != 0, b2 = (lane & 4) != 0;
    float k[4]; // k[j]: i = 2 b4 + j / 2, e = j % 2
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float send = b4 ? m[j] : m[j + 4], keep = b4 ? m[j + 4] : m[j];
      k[j] = fmaxf(keep, __shfl_xor_sync(0xffffffffu, send, 16));
    }
    float l[2]; // l[e]: i = 2 b4 + b3
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const float send = b3 ? k[e] : k[e + 2], keep = b3 ? k[e + 2] : k[e];
      l[e] = fmaxf(keep, __shfl_xor_sync(0xffffffffu, send, 8));
    }
    const float send = b2 ? l[0] : l[1], keep = b2 ? l[1] : l[0];
    const float cmax = fmaxf(
        keep, __shfl_xor_sync(0xffffffffu, send, 4)); // column 8 (2 b4 + b3) + 2 (lane % 4) + b2
    const int head = 2 * int(b4) + int(b3), r = 2 * (lane & 3) + int(b2);
    set[(head * kRows + r) * kGroupWarps + gw] = cmax;
  }
  tc_fence_before();
  group_sync(group);
  // The maxima set is [chunk][row][warp]: record thread rt's four warp maxima are one conflict-free
  // 16-byte load.
  const int rt = gtid - kRecordWarp * 32;
  if (rt >= 0 && rt < kRows * chunks) {
    const int c = rt / kRows, r = rt % kRows;
    const float4 q = *reinterpret_cast<const float4 *>(set + rt * kGroupWarps);
    const float m = fmaxf(fmaxf(q.x, q.y), fmaxf(q.z, q.w));
    st_rec64(score_rec(p, kRows * request + r, page + c * (kMaxPages / kWorld)), __float_as_uint(m),
             tag);
  }
}

// A PROJ CTA's first fill (its range's first kKiBufs pages without rows of this call) into L2,
// issued by the issue warp once every NORM CTA has published (the projection weights are in flight
// or landed), for a range with a CP4 segment only: its SCORE start waits for the peers' Qi records,
// so the fill has time to land and the producer's copies of those pages, after the CTA's PROJ
// chain, hit L2 (a head-sharded range starts with its own QI records: its prefetch would only share
// HBM with the projection weights on the critical path). Ranges of fewer than kPrefetchMinPages
// pages land with the QI records anyway.
constexpr int kPrefetchMinPages = 7;
__device__ __forceinline__ void prefetch_first_fill(const Params &p, const ScoreWork &w,
                                                    const int (&kv)[kBatch], const int *pages,
                                                    int lane) {
  const int n = min(w.pages, kKiBufs);
  if (lane < n) {
    const int k = lane;
    const ScoreSeg &sg = w.seg[page_seg(w, k)];
    if (seg_page(sg, sg.first + (k - sg.local), p.tp_rank) < new_row_page(kv[sg.request])) {
      const int phys = pages[k];
      prefetch_l2(p.ki_data + int64_t(phys) * p.ki_data_stride, kPageDataBytes);
      prefetch_l2(p.ki_scale + int64_t(phys) * p.ki_scale_stride, kPageScaleBytes);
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
        seg_page(sg, sg.first + (k - sg.local), p.tp_rank) >= new_row_page(kv[sg.request])) {
      Counter::at(p.arena, arena::kCntKiReady)
          .spin<kDiag>(p, dl, 0x310u, uint64_t(kKiReadyArrivals) * epoch);
      fence_proxy_async_global();
      ki_ready = true;
    }
    load_ki_page(p, ki, k, pages[k], policy);
  }
}

// An issue thread over two worker groups (g0, g0 + 1), in round order: page n of group g0, then
// page n of group g0 + 1 (operand and accumulator stage n % 2), each multiplied once the group's
// four warps decoded it (dq_ready), committed to mma_done. Each wait is a blocking try_wait: the
// issue thread sleeps in the barrier instead of spinning on test_waits, which would take issue
// slots from the worker warps sharing its SM sub-partition (the groups' warps 0 and 1). The groups
// decode in step (equal page counts, one page per round), so the round order costs them little. A
// TOPK CTA's issue thread (pt_bytes > 0) also prefetches the row's page table into L2 once at most
// kTopkTableLead of its groups' pages are left (an entry-time prefetch is long evicted at long kv:
// the whole SCORE stream passed through L2 since); copy_row_table's copies of the table into shared
// memory are issued before the range.
constexpr int kTopkTableLead = 16;
// qi_staged: the workers staged the range's QI tiles (they decode their first pages before, while
// the QI records travel); the first product waits for it.
template <bool kDiag, bool kCp4>
__device__ __forceinline__ void
issue_score(const Params &p, const Deadline<kDiag> &dl, uint32_t tmem, uint32_t scratch_u32,
            const ScoreWork &w, uint32_t dq_ready, uint32_t mma_done, int g0, uint32_t qi_staged,
            const void *pt = nullptr, uint32_t pt_bytes = 0u) {
  if (w.pages > 0)
    mbar_wait<kDiag>(p, dl, 0x721u, qi_staged, 0u); // (a range without pages stages nothing)
  int np[2], count[2] = {0, 0};
#pragma unroll
  for (int j = 0; j < 2; ++j)
    np[j] = w.pages > g0 + j ? (w.pages - (g0 + j) + kGroups - 1) / kGroups : 0;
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
  const uint64_t qi0 = sw128_desc(scratch_u32 + kQiTile),
                 qi1 = sw128_desc(scratch_u32 + kQiTile + kQiTileBytes);
  // The product's N: 8 rows, or a CP4 segment's 8 rows x 4 index heads.
  const uint32_t id0 = ts_idesc(kCp4 && w.seg[0].cp4 ? kScoreNCp4 : kScoreN);
  const uint32_t id1 = ts_idesc(kCp4 && w.segs > 1 && w.seg[1].cp4 ? kScoreNCp4 : kScoreN);
  const ScoreTmem lay = score_tmem(kCp4);
  // np[0] >= np[1]: group g0 holds pages g0, g0 + 4, .. of the range.
#pragma unroll 1
  for (int round = 0; round < np[0]; ++round) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int g = g0 + j;
      const uint32_t n = uint32_t(count[j]), k2 = n & 1u, bar = 8u * (2u * uint32_t(g) + k2);
      if (count[j] >= np[j])
        continue;
      mbar_wait<kDiag>(p, dl, 0x720u + uint32_t(g), dq_ready + bar, (n >> 1) & 1u);
      tc_fence_after();
      const uint32_t a = tmem + lay.a + uint32_t(64 * g) + 32u * k2;
      const uint32_t d = tmem + lay.acc + lay.acc_group * uint32_t(g) + lay.acc_stage * k2;
      const bool s1 = g + kGroups * int(n) >= boundary; // page g + kGroups n of the range
      const uint64_t qi = s1 ? qi1 : qi0;
      const uint32_t idesc = s1 ? id1 : id0;
#pragma unroll
      if constexpr (kCp4) {
        for (int k = 0; k < kHeadDim / 32; ++k)
          mma_f8_ts_rt(d, a + uint32_t(8 * k), qi + uint64_t(2 * k), idesc, k != 0);
      } else {
        (void)idesc;
        for (int k = 0; k < kHeadDim / 32; ++k)
          mma_f8_ts<kScoreN>(d, a + uint32_t(8 * k), qi + uint64_t(2 * k), k != 0);
      }
      tc_commit(mma_done + bar);
      ++count[j];
      pt_check();
    }
  }
}

// A worker group (4 warps, 128 threads: thread gtid = key) over its pages (k = group, group + 4,
// ..): per page wait for its data (buffer k % kKiBufs, full barrier phase (k / kKiBufs) & 1),
// decode into operand stage n % 2 (n = the group's page count), signal the issue thread (dq_ready),
// then reduce the previous page (its product ran while this one was decoded). The reduce's group
// barrier follows every warp's decode of page k: one thread (warp kRefillWarp, lane 0) then refills
// the buffer with page k + kKiBufs (one TMA box + one bulk copy, as the producer's first fills; the
// first page has a barrier of its own). Operand stage n % 2 is rewritten only after page n - 2's
// product was waited (before page n - 2's reduce), accumulator n % 2 only after page n - 2 was
// reduced (before the decode of page n). stage() (every worker thread once: the range's QI tiles,
// worker barrier, qi_staged) runs once the group decoded its first page, or its first two for a CP4
// range with more (the peers' Qi travel longer), or at once for a group without pages, so the
// decodes overlap the QI records in flight (the first products wait for the staging; a second
// page's decode needs no product).
template <bool kDiag, bool kCp4, typename Stage>
__device__ __forceinline__ void
score_group(const Params &p, const Deadline<kDiag> &dl, const KiRing &ki, uint8_t *scratch,
            uint32_t tmem, const ScoreWork &w, const int (&kv)[kBatch], const int *pages,
            uint32_t dq_ready, uint32_t mma_done, uint64_t epoch, uint32_t tag, int group, int gw,
            int lane, Stage &&stage) {
  if (w.pages == 0)
    return;
  const int gtid = gw * 32 + lane;
  const uint32_t quadrant = uint32_t(32 * gw) << 16;
  const ScoreTmem lay = score_tmem(kCp4);
  const uint32_t operand = tmem + lay.a + uint32_t(64 * group) + quadrant;
  const uint32_t acc = tmem + lay.acc + lay.acc_group * uint32_t(group) + quadrant;
  const uint32_t bars = 8u * uint32_t(2 * group);
  // The range's segments in registers: page k belongs to segment 1 from k = boundary on; its
  // logical page is k + shift, its first page that may hold this call's rows fresh.
  const int boundary = w.segs > 1 ? w.seg[1].local : 0x7fffffff;
  const int request0 = w.seg[0].request, shift0 = w.seg[0].first - w.seg[0].local;
  const int request1 = w.segs > 1 ? w.seg[1].request : request0;
  const int shift1 = w.segs > 1 ? w.seg[1].first - w.seg[1].local : shift0;
  // CP4 segments: item j is page 4 j + rank (records per (row, head), see reduce_page).
  const bool cp40 = kCp4 && w.seg[0].cp4 != 0,
             cp41 = kCp4 && (w.segs > 1 ? w.seg[1].cp4 != 0 : cp40);
  const int rank = p.tp_rank;
  const int npages =
      w.pages; // in a register (the loop's asm statements would reload the shared copy)
  // The group stages the QI tiles once its first page is decoded, so the decode overlaps the QI
  // records in flight; a CP4 range once its first two pages (both operand stages; one for a group
  // with one page) are decoded, since the peers' Qi travel farther. A head-sharded range's QI
  // records come from this rank's finishers: a second decode ahead of the staging barrier would
  // hold every group's first product behind the slowest group's second page.
  const uint32_t stage_at = kCp4 && (npages - group + kGroups - 1) / kGroups > 1 ? 1u : 0u;
  // The refilling thread (warp kRefillWarp of the group, lane 0; warp kRecordWarp writes the score
  // records).
  const bool refiller = gtid == kRefillWarp * 32;
  bool ki_ready = false;
  uint32_t count = 0u;
  int prev_page = 0, prev_request = 0;
  bool prev_cp4 = false;
  int b = group;        // k % kKiBufs, advanced by kGroups per page
  uint32_t parity = 0u; // (k / kKiBufs) & 1: the buffer's fill of page k
  for (int k = group; k < npages; k += kGroups, ++count) {
    const uint32_t buf = ki.buffer(b);
    mbar_wait<kDiag>(p, dl, 0x31bu, ki.full_bar(b), parity);
    const uint32_t k2 = count & 1u;
    decode_page(buf, gtid, operand + 32u * k2);
    tc_fence_before();
    __syncwarp();
    if (lane == 0)
      mbar_arrive(dq_ready + bars + 8u * k2);
    if (count == stage_at) {
      stage(); // the first pages are decoded: the QI tiles (their products wait for them)
    }
    if (count > 0) {
      const uint32_t n = count - 1u, kp = n & 1u;
      mbar_wait<kDiag>(p, dl, 0x730u + uint32_t(group), mma_done + bars + 8u * kp, (n >> 1) & 1u);
      tc_fence_after();
      reduce_page<kCp4>(p, scratch, acc + lay.acc_stage * kp, group, gw, lane, gtid, prev_request,
                        prev_page, kp, tag, kCp4 && prev_cp4 ? kScoreChunks : 1);
    } else if (stage_at != 0u && k + kKiBufs < npages) {
      // Every warp of the group decoded the first page before its buffer takes page k + kKiBufs (a
      // staging at count 0 ended with the worker barrier; without a refill nothing waits for the
      // others' decodes here).
      group_sync(group);
    }
    // Every warp of the group has decoded page k (the barrier above): its buffer takes page k +
    // kKiBufs.
    const int kn = k + kKiBufs;
    if (refiller && kn < npages) {
      const bool s1 = kn >= boundary;
      const int item = kn + (s1 ? shift1 : shift0);
      if (!ki_ready && ((s1 ? cp41 : cp40) ? kWorld * item + rank : item) >=
                           new_row_page(kv[s1 ? request1 : request0])) {
        Counter::at(p.arena, arena::kCntKiReady)
            .spin<kDiag>(p, dl, 0x311u, uint64_t(kKiReadyArrivals) * epoch);
        fence_proxy_async_global();
        ki_ready = true;
      }
      load_ki_page(p, ki, kn, pages[kn], l2_evict_first());
    }
    const bool s1 = k >= boundary;
    prev_page = k + (s1 ? shift1 : shift0); // the item (a CP4 segment's record slot base)
    prev_request = s1 ? request1 : request0;
    if constexpr (kCp4)
      prev_cp4 = s1 ? cp41 : cp40;
    b += kGroups;
    if (b >= kKiBufs) {
      b -= kKiBufs;
      parity ^= 1u;
    }
  }
  if (count == 0)
    stage(); // a group without pages still stages its share of the tiles (worker barrier)
  if (count > 0) {
    const uint32_t n = count - 1u, kp = n & 1u;
    mbar_wait<kDiag>(p, dl, 0x730u + uint32_t(group), mma_done + bars + 8u * kp, (n >> 1) & 1u);
    tc_fence_after();
    reduce_page<kCp4>(p, scratch, acc + lay.acc_stage * kp, group, gw, lane, gtid, prev_request,
                      prev_page, kp, tag, kCp4 && prev_cp4 ? kScoreChunks : 1);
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
constexpr uint32_t kTopkScratch = 0; // topk::Scratch
// The row's page-table entries (logical -> physical, int [visible pages]), copied while SCORE runs
// (copy_row_table): in PROJ's region (free from the end of PROJ's products), before the row's Q
// tile (proj::kQStash).
constexpr uint32_t kTopkTable = 8192;
static_assert(kTopkScratch + sizeof(topk::Scratch) <= kTopkTable &&
                  kTopkTable + kMaxPages * 4 <= kQiTile,
              "the TopK scratch and page table fit before the SCORE scratch");
// ---- CP4 TOPK: the row's local top-15 of each index head over this rank's pages (one worker group
// per head), the lists to the heads' ranks (LL records into their peer-exchange regions), then the
// exact merge of the four lists of this rank's head. ---- Group scratch (after SCORE: the QI tiles'
// region, free once the CTA's SCORE is done; TOPK's page table and the Q stash lie below it).
constexpr int kTeamCand =
    128; // candidates ranked directly (one per group thread); more take the extraction path
struct alignas(16) TeamScratch {
  uint64_t keys[kTeamCand];
  uint64_t top[16];
  uint64_t wbest[2][kGroupWarps];
  uint32_t kth[kGroupWarps], cnt;
};
constexpr uint32_t kTeamScratch = kQiTile;
constexpr uint32_t kMergeKeys = kTeamScratch + kGroups * sizeof(TeamScratch); // u64 [64]
static_assert(kMergeKeys + 64 * 8 <= kAttnScratchBytes &&
                  kTeamScratch >= kTopkTable + kMaxPages * 4,
              "the CP4 TopK scratch lies past TopK's page table and inside the scratch");

// The rare path of team_top15 (more than kTeamCand pages reach the threshold T: many ties at T):
// the 15 largest keys
// >= T, one per round (warp maxima, then the group's), from the records reloaded (all present:
// team_top15 saw every tag). Out of line, so the common path's code stays small (it runs once per
// call, from a cold instruction cache).
__device__ __noinline__ void team_extract15(const uint8_t *recs, int n, uint32_t th, int rank,
                                            TeamScratch &s, int g, int j0) {
  constexpr int W = (kMaxPages / kWorld) / (kGroupWarps * 32);
  const int gtid = int(threadIdx.x) & 127, lane = int(threadIdx.x) & 31, wq = gtid >> 5;
  uint32_t o[W];
#pragma unroll
  for (int i = 0; i < W; ++i) {
    const int j = gtid + 128 * i;
    o[i] = j < n ? topk::rt::ordered_score(__uint_as_float(ld_rec64(recs + size_t(j) * 8).x)) : 0u;
  }
  uint32_t taken = 0u;
#pragma unroll 1
  for (int round = 0; round < 15; ++round) {
    uint64_t best = 0ull;
#pragma unroll
    for (int i = 0; i < W; ++i) {
      const int j = gtid + 128 * i;
      if (j < n && o[i] >= th && !((taken >> i) & 1u))
        best = max(best, (uint64_t(o[i]) << 32) | uint64_t(~uint32_t(kWorld * (j0 + j) + rank)));
    }
    const uint32_t bh = __reduce_max_sync(0xffffffffu, uint32_t(best >> 32));
    const uint32_t bl =
        __reduce_max_sync(0xffffffffu, uint32_t(best >> 32) == bh ? uint32_t(best) : 0u);
    if (lane == 0)
      s.wbest[round & 1][wq] = (uint64_t(bh) << 32) | bl;
    group_sync(g);
    const uint64_t win = max(max(s.wbest[round & 1][0], s.wbest[round & 1][1]),
                             max(s.wbest[round & 1][2], s.wbest[round & 1][3]));
    if (gtid == 0)
      s.top[round] = win;
    const int wj =
        int(~uint32_t(win)) - rank - kWorld * j0; // the winner's record: page 4 (j0 + j) + rank
    if (wj >= 0 && (wj & (kWorld - 1)) == 0 && ((wj >> 2) & 127) == gtid)
      taken |= 1u << ((wj >> 2) >> 7);
  }
}

// Exact top-15 keys (ordered score << 32 | ~page, page = 4 (j0 + j) + rank) of records j < n
// (128 <= n <= 128 W) of one (row, head), on worker group g (128 threads, named barrier 7 + g):
// thread t owns records j = t + 128 i (i < W), all loaded at once and kept as ordered scores in
// registers. The threshold T = the smallest over the four warps of the warp's 4th largest lane
// maximum (16 pages score >= T: every top-15 page scores >= T); the pages >= T are compacted
// through one shared slot counter and ranked against each other (at most kTeamCand), else the 15
// largest keys are extracted one by one (team_extract15). Every key is unique (distinct pages), so
// the result is the exact top 15 (s.top in rank order).
// A CP4 row sees at least kCp4MinPages pages, so every rank holds at least (kCp4MinPages - 1) / 4
// of them: every group thread holds a record.
static_assert((kCp4MinPages - 1) / kWorld >= kGroupWarps * 32,
              "every lane of a CP4 row's TopK group holds a record");
template <bool kDiag, int W>
__device__ __noinline__ void team_top15(const Params &p, const Deadline<kDiag> &dl,
                                        const uint8_t *recs, uint32_t tag, int n, int rank,
                                        TeamScratch &s, int g, int j0) {
  static_assert(W * kGroupWarps * 32 <= kMaxPages / kWorld, "W records per thread, all in flight");
  const int gtid = int(threadIdx.x) & 127, lane = int(threadIdx.x) & 31, wq = gtid >> 5;
  // The thread's ordered scores stay in registers (o[i]: record gtid + 128 i, 0 past n).
  uint32_t o[W];
  uint32_t m = 0u;
  bool has = false;
  {
    uint2 r[W];
#pragma unroll
    for (int i = 0; i < W; ++i) {
      const int j = gtid + 128 * i;
      r[i] = j < n ? ld_rec64(recs + size_t(j) * 8) : make_uint2(0u, tag);
    }
    uint32_t pending = 0u;
#pragma unroll
    for (int i = 0; i < W; ++i)
      pending |= (r[i].y != tag ? 1u : 0u) << i;
    while (pending) {
#pragma unroll
      for (int i = 0; i < W; ++i)
        if (pending & (1u << i))
          r[i] = ld_rec64(recs + size_t(gtid + 128 * i) * 8);
#pragma unroll
      for (int i = 0; i < W; ++i)
        if ((pending & (1u << i)) && r[i].y == tag)
          pending &= ~(1u << i);
      dl.check(p, 0x660u + uint32_t(g), pending, 0u);
    }
#pragma unroll
    for (int i = 0; i < W; ++i) {
      const int j = gtid + 128 * i;
      o[i] = j < n ? topk::rt::ordered_score(__uint_as_float(r[i].x)) : 0u;
      if (j < n) {
        m = has ? max(m, o[i]) : o[i];
        has = true;
      }
    }
  }
  // The warp's 4th largest lane maximum (ties counted; every lane holds records).
  uint32_t alive = __ballot_sync(0xffffffffu, has), kth = 0u;
  int got = 0;
#pragma unroll 1
  for (int round = 0; round < 4 && got < 4; ++round) {
    const bool me = (alive >> lane) & 1u;
    const uint32_t w = __reduce_max_sync(0xffffffffu, me ? m : 0u);
    const uint32_t tie = __ballot_sync(0xffffffffu, me && m == w);
    got += __popc(tie);
    alive &= ~tie;
    kth = w;
  }
  if (lane == 0)
    s.kth[wq] = kth;
  if (gtid == 0)
    s.cnt = 0u; // the compaction's slot counter (its atomics follow group_sync)
  group_sync(g);
  const uint32_t th = min(min(s.kth[0], s.kth[1]), min(s.kth[2], s.kth[3]));
  int c = 0;
#pragma unroll
  for (int i = 0; i < W; ++i) {
    const int j = gtid + 128 * i;
    c += (j < n && o[i] >= th) ? 1 : 0;
  }
  // The pages >= T compacted through one shared slot counter (one atomic per thread holding
  // candidates; the slot order varies, the ranking below does not depend on it). Slots past
  // kTeamCand are not written (the extraction path).
  int pos = c != 0 ? int(atomicAdd(&s.cnt, uint32_t(c))) : 0;
#pragma unroll
  for (int i = 0; i < W; ++i) {
    const int j = gtid + 128 * i;
    if (j < n && o[i] >= th) {
      if (pos < kTeamCand)
        s.keys[pos] = (uint64_t(o[i]) << 32) | uint64_t(~uint32_t(kWorld * (j0 + j) + rank));
      ++pos;
    }
  }
  group_sync(g);
  const int total = int(*reinterpret_cast<const volatile uint32_t *>(&s.cnt));
  if (total <= kTeamCand) { // uniform over the group (every thread read the same count)
    // L lanes per candidate, each counting the larger keys over every L-th candidate.
    const int lg = total <= 32 ? 2 : (total <= 64 ? 1 : 0);
    const int cand = gtid >> lg, part = gtid & ((1 << lg) - 1);
    const uint64_t key = cand < total ? s.keys[cand] : 0ull;
    int rk = 0;
    if (cand < total) {
#pragma unroll 1
      for (int j = part; j < total; j += 1 << lg)
        rk += s.keys[j] > key ? 1 : 0;
    }
    if (lg >= 1)
      rk += __shfl_xor_sync(0xffffffffu, rk, 1);
    if (lg >= 2)
      rk += __shfl_xor_sync(0xffffffffu, rk, 2);
    if (cand < total && part == 0 && rk < 15)
      s.top[rk] = key;
  } else {
    team_extract15(recs, n, th, rank, s, g, j0);
  }
  // The team scratch (generic writes) lies in the scratch that asynchronous copies (OPROJ's pair
  // atoms) rewrite later.
  fence_proxy_async_shared();
  group_sync(g);
}

// All 512 worker threads, a CP4 row (visible pages > 16 * 4): s.selected[0..14] = the row's 15
// selected history pages (rank order), exactly topk::select's. Group g selects head g's local
// top-15 and sends it to rank g (this rank's head: kept in shared memory); then 60 threads gather
// the four lists of this rank's head (the peers' as epoch-checked LL records in this rank's
// peer-exchange region) and 8 lanes per candidate rank them. Ends with the caller's page-table
// copies complete (worker barrier).
template <bool kDiag>
__device__ __noinline__ void cp4_select_row(const Params &p, const Deadline<kDiag> &dl,
                                            uint8_t *scratch, int row, int kv, uint32_t tag,
                                            uint64_t epoch, topk::Scratch &rs) {
  const int tid = int(threadIdx.x), g = tid >> 7, gtid = tid & 127, rank = p.tp_rank;
  const int b = row / kRows, r = row % kRows;
  const int n =
      cp4_items(visible_pages(kv, r) - 1, rank); // this rank's pages below the row's local page
  TeamScratch *teams = reinterpret_cast<TeamScratch *>(scratch + kTeamScratch);
  // One selection over every record of the (row, head): 8 records per thread up to 1024 records
  // (requests up to 512K tokens), 16 past them (n <= kMaxPages / kWorld = 2048): all of the row's
  // records in flight at once, one threshold pass, no second pass and two-list merge on the CP4
  // TopK chain.
  constexpr int kHalf = 8 * kGroupWarps * 32;
  const uint8_t *recs = score_rec(p, row, cp4_slot(g, 0));
  TeamScratch &ts = teams[g];
  if (n <= kHalf)
    team_top15<kDiag, 8>(p, dl, recs, tag, n, rank, ts, g, 0);
  else
    team_top15<kDiag, 16>(p, dl, recs, tag, n, rank, ts, g, 0);
  if (g != rank && gtid < kTopK - 1)
    cp4::st_ll(p.tp_peer[g] + cp4::cand_offset(p, epoch, b, r, rank, gtid), teams[g].top[gtid],
               epoch);
  worker_sync();
  uint64_t *keys = reinterpret_cast<uint64_t *>(scratch + kMergeKeys);
  if (tid < kWorld * (kTopK - 1)) {
    const int src = tid / (kTopK - 1), i = tid % (kTopK - 1);
    uint64_t key;
    if (src == rank) {
      key = teams[rank].top[i];
    } else {
      const uint8_t *a = p.tp_unicast + cp4::cand_offset(p, epoch, b, r, src, i);
      uint64_t e;
      cp4::ld_ll(a, key, e);
      while (e != epoch) {
        dl.check(p, 0x668u + uint32_t(src), e, epoch);
        cp4::ld_ll(a, key, e);
      }
    }
    keys[tid] = key;
  } else if (tid < 64) {
    keys[tid] = 0ull;
  }
  worker_sync();
  const int c = tid >> 3, q = tid & 7;
  const uint64_t key = keys[c];
  int rk = 0;
#pragma unroll
  for (int j = q; j < 64; j += 8)
    rk += keys[j] > key ? 1 : 0;
  rk += __shfl_xor_sync(0xffffffffu, rk, 1);
  rk += __shfl_xor_sync(0xffffffffu, rk, 2);
  rk += __shfl_xor_sync(0xffffffffu, rk, 4);
  if (q == 0 && c < kWorld * (kTopK - 1) && rk < kTopK - 1)
    rs.selected[rk] = int(~uint32_t(key));
  cp_async_wait_all(); // the caller's page-table copies (read after this barrier)
  worker_sync();
}

// The row's page table (logical -> physical, int [visible pages]) into shared memory by every
// worker thread's cp.async (waited by the same threads at the end of the row's selection,
// topk_row), issued before the CTA's SCORE range: the region is free from the end of PROJ's
// products through TOPK, so the copies land while SCORE runs instead of after it.
__device__ __forceinline__ void copy_row_table(const Params &p, uint8_t *scratch, int row, int kv,
                                               int tid) {
  const int visible = visible_pages(kv, row % kRows);
  const int *table = p.kv_indices + p.kv_table_stride * (row / kRows);
  const uint32_t dst = smem_u32(scratch + kTopkTable);
  // Entries 0 .. kTopK - 1 by lane 0 of warps 0 .. kTopK - 1 (topk_row's slot threads: a row seeing
  // at most kTopK pages reads its entries without a barrier), the others by thread i %
  // kWorkerThreads.
  for (int i = tid; i < visible; i += kWorkerThreads)
    if (i >= kTopK)
      cp_async_4(dst + 4u * uint32_t(i), table + i);
  if ((tid & 31) == 0 && (tid >> 5) < kTopK && (tid >> 5) < visible)
    cp_async_4(dst + 4u * uint32_t(tid >> 5), table + (tid >> 5));
  cp_async_commit();
}
// All 512 worker threads: the exact selection over the row's score records, then kv_block_indexes
// and the selected logical / physical pages in shared memory for this CTA's ATTN (slots ascending,
// -1 padded: the valid slots form a prefix). done_bar: one arrival per slot once its entries are
// written; then on_slot(slot, logical, physical) by the thread that placed the slot. A CP4 row
// (cp4) selects through cp4_select_row.
template <bool kDiag, typename OnSlot>
__device__ __forceinline__ void topk_row(const Params &p, const Deadline<kDiag> &dl,
                                         uint8_t *scratch, int row, int kv, uint32_t tag, bool cp4,
                                         uint64_t epoch, int tid, int *logical_out, int *phys_out,
                                         uint32_t done_bar, OnSlot &&on_slot) {
  auto &rt = *reinterpret_cast<topk::Scratch *>(scratch + kTopkScratch);
  const int r = row % kRows, visible = visible_pages(kv, r);
  // (The row's page table is already on its way into shared memory: copy_row_table, issued before
  // the CTA's SCORE range; the selection's last barrier waits for it.) Slot of each selected page:
  // the 15 history pages ascending (thread i places s.selected[i] after the selected pages below
  // it), the local page last; a row seeing at most kTopK pages selects pages 0 .. visible - 1 (-1
  // padded). The slot threads: lane 0 of warp s places candidate s (one warp per slot, so the early
  // K / V copies of on_slot issue from several warps at once instead of in turn from warp 0's
  // lanes).
  static_assert(kWorkerWarps == kTopK, "one slot thread per worker warp");
  const int st = (tid & 31) == 0 ? (tid >> 5) : kTopK;
  int logical, slot;
  if (visible <= kTopK) {
    cp_async_wait_all(); // slot thread s copied entry s itself (copy_row_table)
    logical = st < visible ? st : -1;
    slot = st;
  } else {
    if (cp4)
      cp4_select_row<kDiag>(p, dl, scratch, row, kv, tag, epoch, rt);
    else
      topk::select(score_rec(p, row, 0), tag, visible, rt); // its last barrier completes the table
    if (st < kTopK - 1) {
      logical = rt.selected[st];
      slot = 0;
#pragma unroll
      for (int k = 0; k < kTopK - 1; ++k)
        slot += rt.selected[k] < logical ? 1 : 0;
    } else {
      logical = visible - 1; // the local page (every history page lies below it)
      slot = kTopK - 1;
    }
  }
  if (st < kTopK) {
    p.kv_block_indexes[row * kTopK + slot] = logical;
    const int phys =
        logical >= 0 ? reinterpret_cast<const int *>(scratch + kTopkTable)[logical] : -1;
    logical_out[slot] = logical;
    phys_out[slot] = phys;
    mbar_arrive(done_bar);
    on_slot(slot, logical, phys);
  }
}

} // namespace mega_attention_b13_16::MEGA_ATTENTION_NS::score
