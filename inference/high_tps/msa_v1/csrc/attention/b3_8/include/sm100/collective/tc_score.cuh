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

namespace attention_b3_8::ATTENTION_NS::score {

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
// Page scores as 4-byte FP32 records [kTokens rows][8192 pages] (in the kScoreRec region): written by SCORE, read once
// by TOPK after the stage boundary (no tag: nothing polls them).
__device__ __forceinline__ uint8_t *score_rec(const Params &p, int row, int page) {
  return p.arena + arena::kScoreRec + (size_t(row) * kMaxPages + page) * 4;
}
__device__ __forceinline__ void st_score_hint(void *a, uint32_t score, uint64_t policy) {
  asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;" ::"l"(a), "r"(score), "l"(policy) : "memory");
}

// The KI page buffers: page k of the CTA's range uses buffer k % kKiBufs (the ring's region, then the side
// buffers in the scratch) and completes its full barrier's phase (k / kKiBufs) & 1. The producer fills each buffer
// first (pages 0 .. kKiBufs - 1); later pages are copied by the owning group's leader (TMA + bulk copy, L2 256 B
// promotion), once the group's four warps have decoded the buffer's previous page.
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

// SCORE's first KI pages into L2 while the front runs (the producer thread). HBM idles between the PROJ weight
// stream and SCORE's start (the head finishers, the QI records and the activation image are L2 traffic), and
// the KI buffers hold only the first kKiBufs pages: the stream then starts from L2. Paced (one page per
// kKiPrefetchPaceNs per CTA, ~6.7 TB/s over the grid) so that no deep HBM queue delays the front's own misses;
// a PROJ CTA starts it once its PROJ copies are issued (gate: an optional mbarrier phase that opens it). Pages
// already requested by a buffer copy are skipped (next moves past them).
constexpr int kKiPrefetchPages = 48;
constexpr unsigned long long kKiPrefetchPaceNs = 200ull;
struct KiPrefetch {
  const int *pages;
  int next, end;
  uint32_t gate;  // mbarrier whose phase 0 opens the prefetch (0: open)
  unsigned long long due;
  __device__ __forceinline__ void step(const Params &p) {
    if (next >= end) return;
    if (gate != 0u) {
      if (!mbar_test(gate, 0u)) return;
      gate = 0u;
    }
    const unsigned long long now = globaltimer();
    if (now < due) return;
    const int physical = pages[next++];
    tma_prefetch_3d(&p.tm_ki, 0, 0, physical);
    prefetch_l2(p.ki_scale + int64_t(physical) * p.ki_scale_stride, kPageScaleBytes);
    due = now + kKiPrefetchPaceNs;
  }
  // Page k is requested by a buffer copy now.
  __device__ __forceinline__ void requested(int k) { next = next > k ? next : k + 1; }
};
// A blocking wait of the producer thread that keeps the prefetch going.
template <bool kDiag>
__device__ __forceinline__ void mbar_wait_pf(const Params &p, const Deadline<kDiag> &dl, uint32_t site, uint32_t bar,
                                             uint32_t parity, KiPrefetch &pf) {
  while (!mbar_test(bar, parity)) {
    pf.step(p);
    dl.check(p, site, parity, bar);
  }
}

// The segments' QI tiles from the QI finishers' tagged records (every worker thread, after the stage kernel's
// griddepcontrol.wait: the FIN stage kernel wrote every record, so each is read once; rows 8..15 zero), then a proxy
// fence for the tensor cores and the worker barrier.
template <bool kDiag>
__device__ __forceinline__ void stage_qi_tiles(const Params &p, const Deadline<kDiag> &dl, uint8_t *scratch,
                                               const ScoreWork &w, uint32_t tag, int tid) {
  constexpr int kRecs = kRows * (kHeadDim / 8);  // 128 per request
  pdl_sync();
  if (stage_cta(p) < kNormCtaBase) trace<kDiag>(p, 1, tid);  // diagnostics: SCORE past its wait (rows without NORM)
  for (int i = tid; i < w.segs * kQiTileBytes / 16; i += kWorkerThreads) {
    const int s = i / (kQiTileBytes / 16), chunk = i % (kQiTileBytes / 16);
    if (chunk >= kRecs / 2) *reinterpret_cast<uint4 *>(scratch + kQiTile + s * kQiTileBytes + chunk * 16) =
        make_uint4(0u, 0u, 0u, 0u);  // rows 8..15 (chunks 64..127 cover rows 8..15 in SW128 order)
  }
  for (int i = tid; i < w.segs * kRecs; i += kWorkerThreads) {
    const int s = i / kRecs, rec = i % kRecs, r = rec / (kHeadDim / 8), m = rec % (kHeadDim / 8);
    const uint8_t *src = p.arena + arena::kQiRec + (size_t(kRows * w.seg[s].request + r) * (kHeadDim / 8) + m) * 16;
    const uint4 v = ld_rec(src);
    *reinterpret_cast<uint2 *>(scratch + kQiTile + s * kQiTileBytes + sw128_offset(r, 8 * m)) = make_uint2(v.x, v.y);
  }
  fence_proxy_async_shared();
  worker_sync();
}

// One page of a group: the 128 keys decoded (QMUL4) into the group's operand slot. thread = key. With row pairs the key's
// 32 columns go out as one tensor-memory store (one tcgen05 instruction instead of four; measured neutral without them).
template <bool kWide = (kBatch >= 6)>
__device__ __forceinline__ void decode_page(uint32_t page, int key, uint32_t operand) {
  uint4 packed[4];
#pragma unroll
  for (int q = 0; q < 4; ++q) packed[q] = lds_128(page + swizzled_page_offset(key, q));
  const uint2 scales = lds_64(page + kPageDataBytes + key * 8);
  if constexpr (kWide) {  // (SCORE at six to eight requests: one 32-column store)
    uint32_t w[32];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const uint32_t s0 = broadcast_scale_byte(scales, 2 * q), s1 = broadcast_scale_byte(scales, 2 * q + 1);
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
  } else {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const uint32_t s0 = broadcast_scale_byte(scales, 2 * q), s1 = broadcast_scale_byte(scales, 2 * q + 1);
      const uint32_t w[8] = {qmul4(uint16_t(packed[q].x), s0), qmul4(uint16_t(packed[q].x >> 16), s0),
                             qmul4(uint16_t(packed[q].y), s0), qmul4(uint16_t(packed[q].y >> 16), s0),
                             qmul4(uint16_t(packed[q].z), s1), qmul4(uint16_t(packed[q].z >> 16), s1),
                             qmul4(uint16_t(packed[q].w), s1), qmul4(uint16_t(packed[q].w >> 16), s1)};
      tmem_st8(operand + uint32_t(8 * q), w);
    }
  }
  tmem_wait_st();
}

// The accumulator of one page (lane = key, column = row) reduced to the 8 rows' maxima: per warp by
// redux.sync, across the group's four warps through shared memory (maxima buffer buf = the parity of the
// group's page count: the next write of the same buffer follows the group barrier of the group's next
// page, which every reader of this one has passed); one score record per row.
__device__ __forceinline__ void reduce_page(const Params &p, uint8_t *scratch, uint32_t acc, int group, int gw,
                                            int lane, int gtid, int request, int page, uint32_t buf, uint32_t tag) {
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
  if (gtid < kRows) {
    const float m = fmaxf(fmaxf(set[gtid], set[kRows + gtid]), fmaxf(set[2 * kRows + gtid], set[3 * kRows + gtid]));
    // (A plain store: the KI stream passes through L2 as evict_first, so the records keep their lines.)
    *reinterpret_cast<uint32_t *>(score_rec(p, kRows * request + gtid, page)) = __float_as_uint(m);
  }
}

constexpr int kFastFillPages = 16;  // ranges up to this many pages issue their first fill without spacing
// The producer lane: the first kKiBufs pages of the range (the issue threads refill the buffers). The ring's
// region is first written once its slots are free (ring item next_item + k reuses slot k: its empty phase is waited,
// not advanced; the SCORE stage kernel starts with fresh barriers), the side buffers once side_free completed. Pages
// that may hold rows written by this call (the FIN stage kernel's cache rows) are copied after griddepcontrol.wait, the
// others before it.
template <bool kDiag>
__device__ __forceinline__ void produce_score(const Params &p, const Deadline<kDiag> &dl, const Ring &ring,
                                              const KiRing &ki, const ScoreWork &w, const int (&kv)[kBatch],
                                              const int *pages, uint32_t next_item, uint32_t side_free,
                                              KiPrefetch &pf) {
  if (w.pages == 0) return;
  const uint64_t policy = l2_evict_first();
  for (int s = 0; s < kRingSlots; ++s) {
    const uint32_t reuse = next_item + (uint32_t(s) + kRingSlots - next_item % kRingSlots) % kRingSlots;
    mbar_wait_pf<kDiag>(p, dl, 0x318u, ring.empty_bar(reuse), Ring::phase(reuse) ^ 1u, pf);
  }
  bool ki_ready = false;
  const int n = min(w.pages, kKiBufs);
  if (w.pages <= kFastFillPages) {
    // A short range (its pages were L2-prefetched during the front): the copies back to back.
    const int fresh = w.fresh;
    for (int k = 0; k < n; ++k) {
      if (k == kKiRingBufs) mbar_wait_pf<kDiag>(p, dl, 0x319u, side_free, 0u, pf);
      if (!ki_ready && k >= fresh) {
        pdl_sync();
        fence_proxy_async_global();
        ki_ready = true;
      }
      pf.requested(k);
      load_ki_page(p, ki, k, pages[k], policy);
    }
    return;
  }
  // A longer range: each copy after its page's segment lookup (issued back to back, the first fill's copies congest
  // the memory system while the QI path's partials and records are in flight).
  int seg = 0;
  for (int k = 0; k < n; ++k) {
    if (k == kKiRingBufs) mbar_wait_pf<kDiag>(p, dl, 0x319u, side_free, 0u, pf);
    seg = score_seg_of(w, k, seg);
    if (!ki_ready && w.seg[seg].first + (k - w.seg[seg].local) >= new_row_page(kv[w.seg[seg].request])) {
      pdl_sync();
      fence_proxy_async_global();
      ki_ready = true;
    }
    pf.requested(k);
    load_ki_page(p, ki, k, pages[k], policy);
  }
}

// An issue thread over two worker groups (g0, g0 + 1), in readiness order: page n of group g (operand and
// accumulator stage n % 2) is multiplied once the group's four warps decoded it (dq_ready), committed to
// mma_done. A group's pages are issued in order; the two groups do not wait for each other. dq_ready also means
// that the four warps have read the page's KI buffer: this thread then refills it with page k + kKiBufs of the range
// (TMA + bulk copy; pages that may hold rows written by this call wait for every KI finisher first), so the groups
// themselves neither join nor issue copies between their decodes. (Fresh pages: after griddepcontrol.wait.)
template <bool kDiag, bool kTwo>
__device__ __forceinline__ void issue_score_impl(const Params &p, const Deadline<kDiag> &dl, uint32_t tmem,
                                            uint32_t scratch_u32, const ScoreWork &w, const KiRing &ki,
                                            const int *pages, const int (&kv)[kBatch], uint32_t dq_ready,
                                            uint32_t mma_done, uint32_t qi_staged, int g0,
                                            KiPrefetch *pf = nullptr) {
  const int npages = w.pages;  // in a register (the loop's asm statements would reload it from shared memory)
  int np[2], count[2] = {0, 0};
#pragma unroll
  for (int j = 0; j < 2; ++j) np[j] = npages > g0 + j ? (npages - (g0 + j) + kGroups - 1) / kGroups : 0;
  const uint64_t policy = l2_evict_first();
  const int segs = w.segs;
  bool ki_ready = false, qi_ok = false;
  // Each group's segment cursors: its next product's page (QI tile) and its next refill's page (fresh-page bound).
  int pseg[2] = {0, 0}, rseg[2] = {0, 0};
  // kTwo (exactly two segments): the second segment's first page and both segments' first fresh pages in registers
  // (a cursor's shared-memory loads per page would sit on this thread's path).
  auto fresh_from = [&](int s) {
    const int f = new_row_page(kv[w.seg[s].request]) - w.seg[s].first;  // segment-relative
    return f < w.seg[s].count ? w.seg[s].local + (f > 0 ? f : 0) : npages;
  };
  const int split1 = kTwo ? w.seg[1].local : npages;
  const int fresh0 = kTwo ? fresh_from(0) : npages, fresh1 = kTwo ? fresh_from(1) : npages;
  // The physical page of each group's next refill, read one refill ahead (the copy waits on no shared-memory load).
  int next_phys[2];
#pragma unroll
  for (int j = 0; j < 2; ++j) next_phys[j] = g0 + j + kKiBufs < npages ? pages[g0 + j + kKiBufs] : 0;
  while (count[0] < np[0] || count[1] < np[1]) {
    bool issued = false;
    uint32_t refill = 0u;  // bit j: the buffer of group g0 + j's issued page is refilled after both groups' products
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int g = g0 + j;
      const uint32_t n = uint32_t(count[j]), k2 = n & 1u, bar = 8u * (2u * uint32_t(g) + k2);
      if (count[j] >= np[j] || !mbar_test(dq_ready + bar, (n >> 1) & 1u)) continue;
      if (!qi_ok) {  // the groups decode their first pages before the QI tile is staged
        if (pf != nullptr) {
          mbar_wait_pf<kDiag>(p, dl, 0x721u, qi_staged, 0u, *pf);
        } else {
          mbar_wait<kDiag>(p, dl, 0x721u, qi_staged, 0u);
        }
        qi_ok = true;
      }
      issued = true;
      if (kTwo) {
        pseg[j] = int(g + kGroups * int(n) >= split1);
      } else if (segs > 1) {
        pseg[j] = score_seg_of(w, g + kGroups * int(n), pseg[j]);
      }
      const uint64_t qi = sw128_desc(scratch_u32 + kQiTile + uint32_t(pseg[j]) * kQiTileBytes);
      tc_fence_after();
      const uint32_t a = tmem + kTmemScoreA + uint32_t(64 * g) + 32u * k2;
      const uint32_t d = tmem + kTmemScoreAcc + uint32_t(2 * kScoreN * g) + uint32_t(kScoreN) * k2;
#pragma unroll
      for (int k = 0; k < kHeadDim / 32; ++k) mma_f8_ts<kScoreN>(d, a + uint32_t(8 * k), qi + uint64_t(2 * k), k != 0);
      tc_commit(mma_done + bar);
      ++count[j];
      if (g + kGroups * int(n) + kKiBufs < npages) refill |= 1u << j;
    }
    // The copies after the products: a group's product does not wait for the other group's copy.
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      if (!(refill & (1u << j))) continue;
      const int kn = g0 + j + kGroups * (count[j] - 1) + kKiBufs;  // the page that reuses the issued page's buffer
      bool fresh;
      if (kTwo) {
        fresh = !ki_ready && kn >= (kn >= split1 ? fresh1 : fresh0);
      } else {
        if (segs > 1) rseg[j] = score_seg_of(w, kn, rseg[j]);
        const ScoreSeg &rs = w.seg[rseg[j]];
        fresh = !ki_ready && rs.first + (kn - rs.local) >= new_row_page(kv[rs.request]);
      }
      if (fresh) {
        pdl_sync();
        fence_proxy_async_global();
        ki_ready = true;
      }
      if (pf != nullptr) pf->requested(kn);
      load_ki_page(p, ki, kn, next_phys[j], policy);
      next_phys[j] = kn + kGroups < npages ? pages[kn + kGroups] : 0;
    }
    // Until the first product (the groups decode their first pages during the front), the producer thread keeps the
    // front's KI prefetch going; afterwards only the buffer refills stream KI (extra L2 prefetches in the
    // HBM-saturated streaming phase slow it).
    if (pf != nullptr && !issued && !qi_ok) pf->step(p);
    dl.check(p, 0x720u + uint32_t(g0), uint64_t(count[0]), uint64_t(count[1]));
  }
}
template <bool kDiag>
__device__ __forceinline__ void issue_score(const Params &p, const Deadline<kDiag> &dl, uint32_t tmem,
                                            uint32_t scratch_u32, const ScoreWork &w, const KiRing &ki,
                                            const int *pages, const int (&kv)[kBatch], uint32_t dq_ready,
                                            uint32_t mma_done, uint32_t qi_staged, int g0,
                                            KiPrefetch *pf = nullptr) {
  // Two-segment ranges (the even split crosses one request boundary): the register fast path.
  if (w.segs == 2) {
    issue_score_impl<kDiag, true>(p, dl, tmem, scratch_u32, w, ki, pages, kv, dq_ready, mma_done, qi_staged, g0, pf);
    return;
  }
  issue_score_impl<kDiag, false>(p, dl, tmem, scratch_u32, w, ki, pages, kv, dq_ready, mma_done, qi_staged, g0, pf);
}

// A worker group (4 warps, 128 threads: thread gtid = key) over its pages (k = group, group + 4, ..): per page
// wait for its data (the buffer's full barrier, phase (k / kKiBufs) & 1), decode into operand stage n % 2 (n = the
// group's page count) and signal the issue thread (dq_ready; it also refills the buffer), then reduce the previous
// page (its product ran while this one was decoded). Operand stage n % 2 is rewritten only after page n - 2's product
// was waited (before page n - 2's reduce), accumulator n % 2 only after page n - 2 was reduced (before the decode of
// page n).
template <bool kDiag>
__device__ __forceinline__ void score_group(const Params &p, const Deadline<kDiag> &dl, const KiRing &ki,
                                            uint8_t *scratch, uint32_t tmem, const ScoreWork &w, uint32_t dq_ready,
                                            uint32_t mma_done, uint32_t qi_staged, uint32_t tag, int group, int gw,
                                            int lane) {
  if (w.pages == 0) return;
  const int gtid = gw * 32 + lane, tid = group * (kGroupWarps * 32) + gtid;
  const uint32_t quadrant = uint32_t(32 * gw) << 16;
  const uint32_t operand = tmem + kTmemScoreA + uint32_t(64 * group) + quadrant;
  const uint32_t acc = tmem + kTmemScoreAcc + uint32_t(2 * kScoreN * group) + quadrant;
  const uint32_t bars = 8u * uint32_t(2 * group);
  const int npages = w.pages;
  uint32_t count = 0u;
  int prev_page = 0, prev_request = 0, seg = 0;
  // The QI tile (every worker thread, once; the issue threads wait for qi_staged before their first product) is
  // staged after this group decoded its first two pages: their decodes need no QI and overlap the QI finishers.
  bool staged = false;
  auto stage = [&]() {
    stage_qi_tiles<kDiag>(p, dl, scratch, w, tag, tid);
    if (tid == 0) mbar_arrive(qi_staged);
    staged = true;
  };
  for (int k = group; k < npages; k += kGroups, ++count) {
    const int b = k % kKiBufs;
    const uint32_t buf = ki.buffer(b);
    mbar_wait<kDiag>(p, dl, 0x31bu, ki.full_bar(b), uint32_t(k / kKiBufs) & 1u);
    const uint32_t k2 = count & 1u;
    decode_page(buf, gtid, operand + 32u * k2);
    tc_fence_before();
    __syncwarp();
    if (lane == 0) mbar_arrive(dq_ready + bars + 8u * k2);
    if (count == 1u) stage();
    if (count > 0) {
      const uint32_t n = count - 1u, kp = n & 1u;
      mbar_wait<kDiag>(p, dl, 0x730u + uint32_t(group), mma_done + bars + 8u * kp, (n >> 1) & 1u);
      tc_fence_after();
      reduce_page(p, scratch, acc + uint32_t(kScoreN) * kp, group, gw, lane, gtid, prev_request, prev_page, kp, tag);
    }
    seg = score_seg_of(w, k, seg);
    prev_page = w.seg[seg].first + (k - w.seg[seg].local);
    prev_request = w.seg[seg].request;
  }
  if (!staged) stage();
  if (count > 0) {
    const uint32_t n = count - 1u, kp = n & 1u;
    mbar_wait<kDiag>(p, dl, 0x730u + uint32_t(group), mma_done + bars + 8u * kp, (n >> 1) & 1u);
    tc_fence_after();
    reduce_page(p, scratch, acc + uint32_t(kScoreN) * kp, group, gw, lane, gtid, prev_request, prev_page, kp, tag);
  }
}

// ---- TOPK ---------------------------------------------------------------------------
// Record per (row, slot): {logical page, physical page, valid tokens, epoch tag}.
__device__ __forceinline__ uint8_t *topk_record(const Params &p, int row, int slot) {
  return p.arena + arena::kTopkRec + (size_t(row) * kTopK + slot) * 16;
}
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
// The row's page-table entries (logical -> physical, int [visible pages]), copied during the selection: free
// once the CTA's SCORE is done (the KI side buffers / PROJ region), before the item list and the Q tile.
constexpr uint32_t kTopkTable = 8192;
static_assert(kIds + 64 <= kTopkTable && kTopkTable + kMaxPages * 4 + 16 <= kAttnScratchBytes, "the TopK page table fits");
// All 512 worker threads: the exact selection over the row's score records, then the TopK records
// (with the physical pages of the request's page table) and kv_block_indexes.
// The row's page table (input, not written by this call) in shared memory: the stage kernels issue the copy before
// their griddepcontrol.wait, so it lands during the stage boundary (select waits for it before its last worker
// barrier). Entry i sits at int index i + shift (shift = the global row's misalignment in entries, 0..3), so the body
// moves in 16-byte copies (a 1M-token row: 2048 copies instead of 8192 four-byte ones, which delayed the selection's
// final wait by microseconds); the head and the tail (at most 3 entries each) move in 4-byte copies.
__device__ __forceinline__ const int *topk_table_row(const Params &p, int row) {
  return p.kv_indices + p.kv_table_stride * (row / kRows);
}
__device__ __forceinline__ int topk_table_shift(const int *table) {
  return int((reinterpret_cast<uintptr_t>(table) >> 2) & 3u);
}
__device__ __forceinline__ void topk_table_copy(const Params &p, uint8_t *scratch, int row, const int (&kvs)[kBatch],
                                                int tid) {
  const int visible = visible_pages(kvs[row / kRows], row % kRows);
  const int *table = topk_table_row(p, row);
  const int shift = topk_table_shift(table);
  const uint32_t dst = smem_u32(scratch + kTopkTable) + 4u * uint32_t(shift);  // entry i at dst + 4 i
  const int head = min((4 - shift) & 3, visible);  // entries before the row's first 16-byte boundary
  const int chunks = (visible - head) >> 2;         // whole 16-byte chunks
  const int tail = head + 4 * chunks;               // the remaining entries tail .. visible - 1
  if (tid < head) cp_async_4(dst + 4u * uint32_t(tid), table + tid);
  for (int c = tid; c < chunks; c += kWorkerThreads)
    cp_async_16(dst + 4u * uint32_t(head + 4 * c), table + head + 4 * c);
  if (tid < visible - tail) cp_async_4(dst + 4u * uint32_t(tail + tid), table + tail + tid);
  cp_async_commit();
}
template <bool kDiag>
__device__ __forceinline__ void topk_row(const Params &p, uint8_t *scratch, int row, const int (&kvs)[kBatch],
                                         uint32_t tag, int tid, int *phys_out, int *ids_out, uint32_t done_bar,
                                         bool indexes = true, bool empties = true) {
  const int kv = kvs[row / kRows];
  int *ids = reinterpret_cast<int *>(scratch + kIds);
  auto &rt = *reinterpret_cast<topk::Scratch *>(scratch + kTopkScratch);
  const int r = row % kRows, visible = visible_pages(kv, r);
  // (The row's page table is in flight into shared memory: topk_table_copy before the stage's wait.)
  if constexpr (kDiag) {
    if (tid == 0) rt.t_loaded = 0ull;
  }
  // (select waits for this thread's table copies before its last worker barrier: the table and ids are complete after it.)
  // The SCORE stage kernel wrote every score record before this stage's griddepcontrol.wait: no polling (poll = false).
  topk::select<kDiag>(score_rec(p, row, 0), tag, false, visible, rt, ids);
  if constexpr (kDiag) {
    if (tid == 0 && p.trace != nullptr && rt.t_loaded != 0ull) p.trace[stage_cta(p) * 32 + 5] = globaltimer();  // selection done
  }
  if (tid < kTopK) {
    const int logical = ids[tid];
    if (indexes) p.kv_block_indexes[row * kTopK + tid] = logical;
    const int physical =
        logical >= 0 ? reinterpret_cast<const int *>(scratch + kTopkTable)[logical + topk_table_shift(topk_table_row(p, row))]
                     : -1;
    // (Row pairs hand the selection to the pair's rank 1 through distributed shared memory instead.)
    if constexpr (!kRowPair && !kRowAligned)  // row-aligned groups select their rows themselves (no records)
      st_rec(topk_record(p, row, tid), uint32_t(logical), uint32_t(physical),
             uint32_t(logical >= 0 ? valid_tokens(kv, r, logical) : 0), tag);
    // The producer copies / prefetches the selected K / V pages (one arrival per slot).
    phys_out[tid] = physical;
    ids_out[tid] = logical;
    mbar_arrive(done_bar);
  }
  // The split records of empty slots (rows that see fewer than 16 pages: the selection is pages 0 .. visible - 1, so
  // the empty slots are visible .. 15; a longer row has none): COMBINE reads every split (row pairs merge locally).
  if constexpr (kRowPair) return;
  if (!empties) return;  // row-aligned groups: one CTA of the row writes them
  for (int slot = visible; slot < kTopK; ++slot) {
      for (int i = tid; i < kHeads * (kHeadDim / 2); i += kWorkerThreads)
        st_rec64(p.arena + arena::kSplitORec + (((size_t(row) * kTopK + slot) * kHeads + i / (kHeadDim / 2)) *
                                                    (kHeadDim / 2) + i % (kHeadDim / 2)) * 8,
                 0u, tag);
      if (tid < kHeads)
        st_rec(p.arena + arena::kSplitStatRec + ((size_t(row) * kTopK + slot) * kHeads + tid) * 16,
               __float_as_uint(-3.402823466e+38f), 0u, 0u, tag);
    }
}

}  // namespace attention_b3_8::ATTENTION_NS::score
