/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// SCORE on the tensor cores and TOPK. A page's score for row r is the maximum over its tokens of
// qi[r] . QMUL4(ki) (the MegaAttention indexer formula, FP32 accumulation); every scored page lies
// before the row's local page, so all its tokens are visible. Per page, one worker group decodes the
// 128 keys (one thread per key) into its tensor-memory operand slot, the issue thread multiplies them
// by the request's QI tile (M128 keys x N16, rows 8..15 zero) and the group reduces the accumulator
// to tagged score records. TOPK selects the exact FP32 top-15 history pages plus the local page.
#pragma once

#include "../common/math.cuh"
#include "../common/pipe.cuh"
#include "../common/tc_mma.cuh"
#include "op_topk.cuh"

namespace attention_b9_12::ATTENTION_NS::score {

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
// Non-mega: one untagged FP32 score per (row, page) (the TOPK reads them once after the SCORE stage completed: no tag to
// poll), half the bytes the row CTAs' selections load.
constexpr size_t kScoreRecBytesPerPage = 4;
__device__ __forceinline__ uint8_t *score_rec(const Params &p, int row, int page) {
  return p.arena + arena::kScoreRec + (size_t(row) * kMaxPages + page) * kScoreRecBytesPerPage;
}
// The segment of page k of the CTA's range (score_work: at most two, in range order).
__device__ __forceinline__ int page_seg(const ScoreWork &w, int k) { return w.segs > 1 && k >= w.seg[1].local ? 1 : 0; }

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
// Buffers per worker group: 3 for short ranges (at most kKiShortRange pages: a range lies in the first fill and its
// refill rounds, and a first burst of 12 pages per CTA lands sooner than 16 at 32K), 4 otherwise (the streaming
// optimum of long ranges). Page n of group g (range page k = g + kGroups n) uses buffer g + kGroups (n % bpg), phase
// (n / bpg) & 1; the first fill (range pages 0 .. kGroups bpg - 1) is buffer k, phase 0.
constexpr int kKiShortRange = 32;
__device__ __forceinline__ int ki_bufs_per_group(const ScoreWork &w) {
  return w.pages <= kKiShortRange ? kKiBufsPerGroup - 1 : kKiBufsPerGroup;
}
// One KI page (data by TMA, scales by a bulk copy) into buffer b.
__device__ __forceinline__ void load_ki_buffer(const Params &p, const KiRing &ki, int b, int physical, uint64_t policy) {
  const uint32_t dst = ki.buffer(b), bar = ki.full_bar(b);
  mbar_arrive_expect_tx(bar, kKiPageStride);
  tma_load_3d(dst, &p.tm_ki, 0, 0, physical, bar, policy);
  bulk_g2s(dst + kPageDataBytes, p.ki_scale + int64_t(physical) * p.ki_scale_stride, kPageScaleBytes, bar, policy);
}
// The first fill's range page k (k < kGroups bpg): buffer k.
__device__ __forceinline__ void load_ki_page(const Params &p, const KiRing &ki, int k, int physical, uint64_t policy) {
  load_ki_buffer(p, ki, k, physical, policy);
}

// ---- KI pages into L2 ahead of SCORE's copies ----
// The producer hints a short range's pages into L2 once this CTA's PROJ weights have landed (the front's own HBM
// traffic): HBM is otherwise idle until PROJ releases the ring for the KI buffers, whose copies then hit L2. Pages
// that may hold rows written by this call are not hinted (they are copied after KiReady). Only ranges of at most
// kKiHintPages pages are hinted: on longer ones the early hints measurably slow SCORE's streaming.
constexpr int kKiEarlyPages = kKiBufs;
constexpr int kKiHintPages = 8;
__device__ __forceinline__ void prefetch_ki_page(const Params &p, int physical) {
  prefetch_l2(p.ki_data + int64_t(physical) * p.ki_data_stride, kPageDataBytes);
  prefetch_l2(p.ki_scale + int64_t(physical) * p.ki_scale_stride, kPageScaleBytes);
}
__device__ __forceinline__ void prefetch_range(const Params &p, const ScoreWork &w, const int (&kv)[kBatch],
                                               const int *pages) {
  if (w.pages > kKiHintPages) return;
  const int n = min(w.pages, kKiEarlyPages);
  for (int k = 0; k < n; ++k) {
    const ScoreSeg &sg = w.seg[page_seg(w, k)];
    if (sg.first + (k - sg.local) < new_row_page(kv[sg.request])) prefetch_ki_page(p, pages[k]);
  }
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

// The group's first page of the range decoded ahead of the main loop (operand stage 0, signalled on dq_ready like the
// loop's own decodes): workers that still have a head to finish decode it first, so its product runs meanwhile.
// Called after the CTA's PROJ accumulators were read (SCORE's operand columns overlap them); score_group(predecoded)
// then skips that decode.
template <bool kDiag>
__device__ __forceinline__ void score_predecode(const Params &p, const Deadline<kDiag> &dl, const KiRing &ki,
                                                uint32_t tmem, const ScoreWork &w, uint32_t dq_ready, int group,
                                                int gw, int lane) {
  if (group >= w.pages) return;
  const uint32_t quadrant = uint32_t(32 * gw) << 16;
  const uint32_t operand = tmem + kTmemScoreA + uint32_t(64 * group) + quadrant;
  tc_fence_after();
  mbar_wait<kDiag>(p, dl, 0x31bu, ki.full_bar(group), 0u);  // page `group`: buffer `group`, phase 0
  decode_page(ki.buffer(group), gw * 32 + lane, operand);
  tc_fence_before();
  __syncwarp();
  if (lane == 0) mbar_arrive(dq_ready + 8u * uint32_t(2 * group));
}

// The accumulator of one page (lane = key, column = row) reduced to the 8 rows' maxima: per warp by
// redux.sync, across the group's four warps through shared memory (maxima buffer buf = the parity of the
// group's page count: the next write of the same buffer follows the group barrier of the group's next
// page, which every reader of this one has passed); one score record per row, stored by lanes 0..7 of the
// group's warp record_warp.
// Short SCORE ranges (at most kSplitDutiesPages pages: the latency-bound 32K..128K classes) split the duties after the
// reduce's barrier: the KI refill on warp kRefillWarp, the records on warp kRecordWarp, so neither waits behind the
// other on one warp (measured -0.3..-0.6 % at 32K / 128K). Longer ranges keep both on warp 0 (refill after the
// records): their sustained KI stream measured 2..4 % slower at 512K / 1M with the refill issued that much earlier.
constexpr int kSplitDutiesPages = 128;
constexpr int kRefillWarp = 1;
constexpr int kRecordWarp = kGroupWarps - 1;
__device__ __forceinline__ void reduce_page(const Params &p, uint8_t *scratch, uint32_t acc, int group, int gw,
                                            int lane, int record_warp, int request, int page, uint32_t buf,
                                            uint32_t tag) {
  uint32_t v[8];
  tmem_ld8(acc, v);
  float *const set =
      reinterpret_cast<float *>(scratch + kScoreMaxima) + (int(buf) * kGroups + group) * kGroupWarps * kRows;
#pragma unroll
  for (int c = 0; c < kRows; ++c) {
    float m = __uint_as_float(v[c]);
    asm volatile("redux.sync.max.f32 %0, %1, 0xffffffff;" : "=f"(m) : "f"(m));
    if (lane == c) set[gw * kRows + c] = m;
  }
  tc_fence_before();
  group_sync(group);
  if (gw == record_warp && lane < kRows) {
    const float m = fmaxf(fmaxf(set[lane], set[kRows + lane]), fmaxf(set[2 * kRows + lane], set[3 * kRows + lane]));
    st_rec32(score_rec(p, kRows * request + lane, page), __float_as_uint(m));
  }
}

// The producer lane: the first kKiBufs pages of the range (the groups refill their buffers). The ring's
// region is first written once PROJ released every slot (ring item next_item + k reuses slot k: its empty phase
// is waited, not advanced), the side buffers once the workers left the PROJ scratch (side_free). A page that may
// hold rows written by this call (the straddled page of a ki_owned request, which only the CTA whose range ends that
// request scores) waits for this CTA's own KI rows (ki_written: its worker warps stored and proxy-fenced them; the
// history pages before it are inputs no stage of the call writes).
template <bool kDiag>
__device__ __forceinline__ void produce_score(const Params &p, const Deadline<kDiag> &dl, const Ring &ring,
                                              const KiRing &ki, const ScoreWork &w, const int (&kv)[kBatch],
                                              const int *pages, uint32_t next_item, uint32_t side_free,
                                              uint32_t ki_written) {
  if (w.pages == 0) return;
  const uint64_t policy = l2_evict_first();
  for (int s = 0; s < kRingSlots; ++s) {
    const uint32_t reuse = next_item + (uint32_t(s) + kRingSlots - next_item % kRingSlots) % kRingSlots;
    mbar_wait<kDiag>(p, dl, 0x318u, ring.empty_bar(reuse), Ring::phase(reuse) ^ 1u);
  }
  bool ki_ready = false;
  const int n = min(w.pages, kGroups * ki_bufs_per_group(w));
  for (int k = 0; k < n; ++k) {
    if (k == kKiRingBufs) mbar_wait<kDiag>(p, dl, 0x319u, side_free, 0u);
    const ScoreSeg &sg = w.seg[page_seg(w, k)];
    if (!ki_ready && sg.first + (k - sg.local) >= new_row_page(kv[sg.request])) {
      mbar_wait<kDiag>(p, dl, 0x750u, ki_written, 0u);
      fence_proxy_async_global();
      ki_ready = true;
    }
    load_ki_page(p, ki, k, pages[k], policy);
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
      tc_fence_after();
      const uint32_t a = tmem + kTmemScoreA + uint32_t(64 * g) + 32u * k2;
      const uint32_t d = tmem + kTmemScoreAcc + uint32_t(2 * kScoreN * g) + uint32_t(kScoreN) * k2;
      const uint64_t qi = g + kGroups * int(n) >= boundary ? qi1 : qi0;  // page g + kGroups n of the range
#pragma unroll
      for (int k = 0; k < kHeadDim / 32; ++k) mma_f8_ts<kScoreN>(d, a + uint32_t(8 * k), qi + uint64_t(2 * k), k != 0);
      tc_commit(mma_done + bar);
      ++count[j];
      issued = true;
    }
    if (!issued) {
      // Nothing decoded yet: a suspending wait (bounded) on the group that is behind instead of a full-rate test
      // loop, which would take issue slots from the worker warps of this sub-partition.
      const bool second = count[0] >= np[0] || (count[1] < np[1] && count[1] < count[0]);
      const uint32_t n = uint32_t(second ? count[1] : count[0]);  // no dynamic index: the counts stay in registers
      mbar_try_hint(dq_ready + 8u * (2u * uint32_t(g0 + (second ? 1 : 0)) + (n & 1u)), (n >> 1) & 1u,
                    kIssueWaitHintNs);
    }
    dl.check(p, 0x720u + uint32_t(g0), uint64_t(count[0]), uint64_t(count[1]));
  }
}

// A worker group (4 warps, 128 threads: thread gtid = key) over its pages (k = group, group + 4, ..): per page
// wait for its data (buffer k % kKiBufs, phase (k / kKiBufs) & 1), decode into operand stage n % 2 (n = the group's
// page count), signal the issue thread (dq_ready), then reduce the previous page (its product ran while this one was
// decoded). The reduce's group barrier follows every warp's decode of page k: one thread (refill_gtid, see
// kSplitDutiesPages) then refills the buffer with page k + kKiBufs (one TMA box + one bulk copy, as the producer's
// first fills). Operand stage n % 2 is
// rewritten only after page n - 2's product was waited (before page n - 2's reduce), accumulator n % 2 only after
// page n - 2 was reduced (before the decode of page n).
template <bool kDiag>
__device__ __forceinline__ void score_group(const Params &p, const Deadline<kDiag> &dl, const KiRing &ki,
                                            uint8_t *scratch, uint32_t tmem, const ScoreWork &w, const int (&kv)[kBatch],
                                            const int *pages, uint32_t dq_ready, uint32_t mma_done, uint32_t ki_written,
                                            uint32_t tag, int group, int gw, int lane, bool predecoded) {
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
  bool ki_ready = false;
  uint32_t count = 0u;
  int prev_page = 0, prev_request = 0;
  const int bpg = ki_bufs_per_group(w);
  const bool split = w.pages <= kSplitDutiesPages;  // (see kSplitDutiesPages)
  const int refill_gtid = split ? 32 * kRefillWarp : 0, record_warp = split ? kRecordWarp : 0;
  int slot = 0;  // count % bpg: this page's buffer group + kGroups slot
  uint32_t phase = 0u;  // (count / bpg) & 1
  for (int k = group; k < w.pages; k += kGroups, ++count) {
    const int b = group + kGroups * slot;
    const uint32_t k2 = count & 1u;
    if (count != 0u || !predecoded) {  // (page `group` may have been decoded by score_predecode)
      mbar_wait<kDiag>(p, dl, 0x31bu, ki.full_bar(b), phase);
      decode_page(ki.buffer(b), gtid, operand + 32u * k2);
      tc_fence_before();
      __syncwarp();
      if (lane == 0) mbar_arrive(dq_ready + bars + 8u * k2);
    }
    const int kn = k + kGroups * bpg;  // buffer b's next page
    if (count > 0) {
      const uint32_t n = count - 1u, kp = n & 1u;
      mbar_wait<kDiag>(p, dl, 0x730u + uint32_t(group), mma_done + bars + 8u * kp, (n >> 1) & 1u);
      tc_fence_after();
      reduce_page(p, scratch, acc + uint32_t(kScoreN) * kp, group, gw, lane, record_warp, prev_request, prev_page, kp,
                  tag);
    } else if (kn < w.pages) {
      group_sync(group);  // every warp has decoded page k
    }
    // Buffer b's next page: every warp of the group has decoded page k (the barrier above).
    if (gtid == refill_gtid && kn < w.pages) {
      const bool sn = kn >= boundary;
      if (!ki_ready && kn + (sn ? shift1 : shift0) >= (sn ? fresh1 : fresh0)) {
        // (the straddled page of a ki_owned request: this CTA's own KI rows, stored and proxy-fenced by its worker warps)
        mbar_wait<kDiag>(p, dl, 0x751u, ki_written, 0u);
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
    reduce_page(p, scratch, acc + uint32_t(kScoreN) * kp, group, gw, lane, record_warp, prev_request, prev_page, kp,
                  tag);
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
// Rows past kTopK visible pages (every row that runs a selection) take the bulk-copied table (below): warp 0's
// cp.async copy of a short table during the selection (up to 32 four-byte copies per lane at 128K) held its own score
// loads, and with them the selection's barriers.
constexpr int kTopkCopyPages = kTopK;
static_assert(kIds + 64 <= kTopkTable && kTopkTable + kTopkCopyPages * 4 <= kQiTile, "the TopK page table fits");
// A longer row table (more than kTopkCopyPages visible pages) is bulk-copied into the scratch's tail by the MMA warp at
// the CTA start (its 16-byte-aligned span: at most kMaxPages * 4 + 16 bytes), on the table_full barrier: the region is
// free from the entry (NORM, PROJ, SCORE and TOPK use the scratch below it) until ATTN and OPROJ's Wo scale atoms take it,
// which follows TOPK's lookups (topk_done).
constexpr uint32_t kTopkTableBig = kScratchBytes - (kMaxPages * 4 + 16);
static_assert(kTopkTableBig % 16 == 0 && kTopkTableBig >= kScoreScratchEnd && kTopkTableBig >= kProjScratchBytes &&
                  kTopkTableBig >= kTopkTable + kTopkCopyPages * 4 && kTopkTableBig + kMaxPages * 4 + 16 <= kScratchBytes,
              "the long TopK table follows every phase's scratch up to TOPK's lookups");
// Its first byte: the table row's address rounded down to 16 bytes (the copy's source).
__device__ __forceinline__ uintptr_t topk_table_src(const Params &p, int b) {
  return reinterpret_cast<uintptr_t>(p.kv_indices + p.kv_table_stride * b) & ~uintptr_t(15);
}
// Record per (row, slot): {logical page, physical page, valid tokens, epoch tag} (read by the row's ATTN helper).
__device__ __forceinline__ uint8_t *topk_record(const Params &p, int row, int slot) {
  return p.arena + arena::kTopkRec + (size_t(row) * kTopK + slot) * 16;
}
// All 512 worker threads: the exact selection over the row's score records, then kv_block_indexes, the TopK records
// and the selected logical / physical pages in shared memory for this CTA's ATTN (slots ascending, -1 padded: the
// valid slots form a prefix) with the count of its own ATTN slots (local_out: the valid slots below kRowSlots).
// done_bar: one arrival per slot once its entries are written.
// Pair mode: both CTAs of the row's pair select (the same exact selection); half 0 writes kv_block_indexes, and local_out
// is the count of the half's own slots (kPairSlots half ..).
// Pair rows: both CTAs of the pair select the same pages (the same exact TopK of the same tagged records). Each sends its
// result, {logical, physical} per slot, to the other exactly once (st.async into the peer's peer_in, completing the
// transaction count of its peer_full barrier, armed with kPeerTopkBytes at the setup); a CTA whose peer's result has
// landed when its own SCORE ends (use_peer, tested by the caller before its TOPK) takes it instead of selecting and
// sends it back, so every pair CTA receives exactly one result (waited before the exit guard, see the kernel).
constexpr uint32_t kPeerTopkBytes = uint32_t(kTopK) * 8u;
__device__ __forceinline__ void st_async_peer_v2(uint32_t addr, uint32_t a, uint32_t b, uint32_t remote_bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1,%2}, [%3];"
               ::"r"(addr), "r"(a), "r"(b), "r"(remote_bar)
               : "memory");
}
template <bool kDiag>
__device__ __forceinline__ void topk_row(const Params &p, uint8_t *scratch, int row, int kv, uint32_t tag, int tid,
                                         int half, bool paired, int *logical_out, int *phys_out, int *local_out,
                                         uint32_t done_bar, uint32_t table_full, int *kv_block_out, bool use_peer,
                                         const int2 *peer_in, uint32_t peer_in_u32, uint32_t peer_full) {
  int *ids = reinterpret_cast<int *>(scratch + kIds);
  auto &rt = *reinterpret_cast<topk::Scratch *>(scratch + kTopkScratch);
  const int r = row % kRows, visible = visible_pages(kv, r);
  // A short page table goes into shared memory while the selection runs (no dependent L2 lookup between the
  // selection and the page copies); a long one is not copied (its 4-byte copies would occupy the threads' issue for
  // microseconds ahead of the selection): the selected entries are read after it, from L2 (the MMA warp hinted the
  // row's table there at the CTA's start).
  const int *table = p.kv_indices + p.kv_table_stride * (row / kRows);
  const bool copied = visible <= kTopkCopyPages;
  // A row that sees at most kTopK pages selects all of them (slot s = logical page s): its physical pages are not looked up
  // here (the CTA's producer copies them from its own early page-table loads, and no other reader takes phys_out for such a
  // row), so its table is not copied either and warp 0 does not wait one L2 round trip ahead of the worker barrier before
  // ATTN.
  const bool known = visible <= kTopK;
  if (!use_peer) {
    // (by warp 0, which alone looks the selected pages up below: its own copies' wait, no worker barrier)
    if (copied && !known && tid < 32) {
      const uint32_t dst = smem_u32(scratch + kTopkTable);
      for (int i = tid; i < visible; i += 32) cp_async_4(dst + 4u * uint32_t(i), table + i);
      cp_async_commit();
    }
    // (diagnostics: the selection's sub-step stamps 16 (loading) / 17 (records present) in the diagnostic binary)
    unsigned long long *stamps = nullptr;  // (diagnostic ids 16..19 carry the SCORE class stamps)
    // (non-mega: the SCORE stage's records are complete, the caller's griddepcontrol.wait: read once, not polled)
    topk::select(score_rec(p, row, 0), tag, false, visible, rt, ids, stamps);
  }
  // Warp 0 (the selection's output is visible to it): the lookups, the outputs and the done arrivals. The other warps
  // go on; the caller's next worker barrier orders these shared-memory results before any other reader.
  if (tid >= 32) return;
  if (!use_peer && copied && !known) cp_async_wait_all();
  __syncwarp();
  if (tid < kTopK) {
    int logical = -1, physical = -1;  // (known rows: not looked up, see above)
    if (use_peer) {
      // The peer's result (its transactions completed: the caller's test; acquired here by each reading lane).
      while (!mbar_test_cluster(peer_full, 0u)) {
      }
      const int2 v = peer_in[tid];
      logical = v.x;
      physical = v.y;
      // (a long row's table copy, issued at the CTA start, is still observed complete before the CTA moves on)
      if (!copied && !known)
        while (!mbar_try(table_full, 0u)) {
        }
    } else if (known) {
      logical = ids[tid];
    } else if (copied) {
      logical = ids[tid];
      if (logical >= 0) physical = reinterpret_cast<const int *>(scratch + kTopkTable)[logical];
    } else {
      logical = ids[tid];
      // A long table: its bulk copy (issued at the CTA start from the row's 16-byte-aligned address, topk_table_src) has
      // long landed.
      while (!mbar_try(table_full, 0u)) {
      }
      const int *big = reinterpret_cast<const int *>(
          scratch + kTopkTableBig + (reinterpret_cast<uintptr_t>(table) - topk_table_src(p, row / kRows)));
      if (logical >= 0) physical = big[logical];
    }
    logical_out[tid] = logical;
    phys_out[tid] = physical;
    const uint32_t valid = __ballot_sync(0x0000ffffu, logical >= 0);
    if (tid == 0)
      *local_out = paired ? min(max(__popc(valid) - kPairSlots * half, 0), kPairSlots) : __popc(valid);
    // The CTA's own ATTN (the producer's page copies) waits only for the shared-memory selection: arrive first, then the
    // global outputs (kv_block_indexes is first touched here, its kernel-parameter line cold this late in the kernel; no
    // reader in this kernel) and the helper's TopK records (polled by the helper CTA, tagged).
    mbar_arrive(done_bar);
    // Pair rows: this CTA's result into the peer's peer_in (one 8-byte asynchronous store per slot).
    if (paired)
      st_async_peer_v2(cluster_map(peer_in_u32 + 8u * uint32_t(tid), uint32_t(1 - half)), uint32_t(logical),
                       uint32_t(physical), cluster_map(peer_full, uint32_t(1 - half)));
    if (half == 0) kv_block_out[row * kTopK + tid] = logical;  // (p.kv_block_indexes, stashed at the CTA start)
  }
}

}  // namespace attention_b9_12::ATTENTION_NS::score
