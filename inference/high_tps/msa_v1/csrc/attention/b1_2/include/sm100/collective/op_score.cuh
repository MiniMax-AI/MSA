/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// SCORE + TOPK. A page's score for row r is the maximum over its causally visible tokens
// of qi[r] . QMUL4(ki), computed exactly as the MegaAttention indexer
// (sm100_m3_decode_indexer_score_pipeline.hpp). TOPK selects the exact FP32 top-15
// historical pages plus the local page (sm100_m3_decode_topk_runtime.hpp).
#pragma once

#include "../common/math.cuh"
#include "../common/pipe.cuh"
#include "op_topk.cuh"

namespace attention_b1_2::ATTENTION_NS::score {

constexpr uint32_t kPartial = 0;  // f32 [local page][8 rows of its request][8 warps] (SCORE), then TopK scratch
constexpr uint32_t kTopkScratch = 0;  // topk::Scratch (after the SCORE fold)
constexpr uint32_t kIds = kTopkScratch + sizeof(topk::Scratch);  // int [16]

// Byte offset of (token, 16-byte quarter) inside a 128B-swizzled 64-byte-row page.
__device__ __forceinline__ int swizzled_page_offset(int token, int quarter) {
  return (token >> 1) * 128 + ((((token & 1) * 4 + quarter) ^ ((token >> 1) & 7)) * 16);
}

// S^T tile of 16 page tokens (rows) x 8 queries (cols): A = QMUL4-dequantized K rows,
// B = E4M3 queries [8][128] given as per-lane uint2 fragments q[kc].
struct PageFrag {
  uint4 a, b;
  uint2 sa, sb;
};
__device__ __forceinline__ void load_page_frag(uint32_t page, int token_begin, int lane, PageFrag &f) {
  f.a = ldsm_x4(page + swizzled_page_offset(token_begin + (lane & 7), lane >> 3));
  f.b = ldsm_x4(page + swizzled_page_offset(token_begin + 8 + (lane & 7), lane >> 3));
  const uint32_t scales = page + kPageDataBytes + (token_begin + (lane >> 2)) * 8;
  f.sa = lds_64(scales);
  f.sb = lds_64(scales + 64);
}
// Dequantized A fragments of one 16-token page tile (QMUL4), shared by several query tiles.
__device__ __forceinline__ void page_a_frags(const PageFrag &f, int lane, uint4 (&a)[4]) {
  const uint32_t ra[4] = {f.a.x, f.a.y, f.a.z, f.a.w};
  const uint32_t rb[4] = {f.b.x, f.b.y, f.b.z, f.b.w};
  const int tg = lane & 3;
#pragma unroll
  for (int kc = 0; kc < 4; ++kc) {
    const uint32_t scale_a = broadcast_scale_byte(f.sa, 2 * kc + (tg >> 1));
    const uint32_t scale_b = broadcast_scale_byte(f.sb, 2 * kc + (tg >> 1));
    a[kc].x = qmul4(uint16_t(ra[kc]), scale_a);
    a[kc].z = qmul4(uint16_t(ra[kc] >> 16), scale_a);
    a[kc].y = qmul4(uint16_t(rb[kc]), scale_b);
    a[kc].w = qmul4(uint16_t(rb[kc] >> 16), scale_b);
  }
}
__device__ __forceinline__ void page_mma_frags(const uint4 (&a)[4], const uint2 (&q)[4], float (&acc)[4]) {
  acc[0] = acc[1] = acc[2] = acc[3] = 0.f;
#pragma unroll
  for (int kc = 0; kc < 4; ++kc) qmma(acc, a[kc], q[kc].x, q[kc].y);
}
// One 16-token page tile x 8 queries: QMUL4 dequant, then the e4m3 dot product as explicit f16
// HMMA pairs chained through the FP32 accumulator (qh = the query B fragments unpacked once).
// The FP32 dot product is accumulated in two independent HMMA chains (K dims 0..63 and 64..127) that
// are added at the end: half the dependent-HMMA latency per page (FP32 reassociation inside one dot
// product).
__device__ __forceinline__ void page_mma(const PageFrag &f, const HalfB (&qh)[4], int lane,
                                         float (&acc)[4]) {
  float part[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  const uint32_t ra[4] = {f.a.x, f.a.y, f.a.z, f.a.w};
  const uint32_t rb[4] = {f.b.x, f.b.y, f.b.z, f.b.w};
  const int tg = lane & 3;
#pragma unroll
  for (int kc = 0; kc < 4; ++kc) {
    const uint32_t scale_a = broadcast_scale_byte(f.sa, 2 * kc + (tg >> 1));
    const uint32_t scale_b = broadcast_scale_byte(f.sb, 2 * kc + (tg >> 1));
    uint4 a;
    a.x = qmul4(uint16_t(ra[kc]), scale_a);
    a.z = qmul4(uint16_t(ra[kc] >> 16), scale_a);
    a.y = qmul4(uint16_t(rb[kc]), scale_b);
    a.w = qmul4(uint16_t(rb[kc] >> 16), scale_b);
    qmma_h(part[kc >> 1], a, qh[kc]);
  }
#pragma unroll
  for (int e = 0; e < 4; ++e) acc[e] = __fadd_rn(part[0][e], part[1][e]);
}

// The QMUL4-dequantized A fragments of one 16-token page tile, unpacked to the f16 halves of both
// HMMAs of every K32 chunk (exactly the conversions page_mma performs). Built before the queries
// arrive; page_mma_pre then issues the same HMMA pairs in the same order.
struct PageA {
  uint32_t lo[4][4], hi[4][4];
};
__device__ __forceinline__ void page_a_half(const PageFrag &f, int lane, PageA &h) {
  uint4 a[4];
  page_a_frags(f, lane, a);
#pragma unroll
  for (int kc = 0; kc < 4; ++kc) {
    h.lo[kc][0] = f16_lo(a[kc].x);
    h.lo[kc][1] = f16_lo(a[kc].y);
    h.lo[kc][2] = f16_lo(a[kc].z);
    h.lo[kc][3] = f16_lo(a[kc].w);
    h.hi[kc][0] = f16_hi(a[kc].x);
    h.hi[kc][1] = f16_hi(a[kc].y);
    h.hi[kc][2] = f16_hi(a[kc].z);
    h.hi[kc][3] = f16_hi(a[kc].w);
  }
}
__device__ __forceinline__ void page_mma_pre(const PageA &h, const HalfB (&qh)[4], float (&acc)[4]) {
  float part[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
  for (int kc = 0; kc < 4; ++kc) {
    hmma16816(part[kc >> 1], h.lo[kc][0], h.lo[kc][1], h.lo[kc][2], h.lo[kc][3], qh[kc].lo[0], qh[kc].lo[1]);
    hmma16816(part[kc >> 1], h.hi[kc][0], h.hi[kc][1], h.hi[kc][2], h.hi[kc][3], qh[kc].hi[0], qh[kc].hi[1]);
  }
#pragma unroll
  for (int e = 0; e < 4; ++e) acc[e] = __fadd_rn(part[0][e], part[1][e]);
}

constexpr uint32_t kPartialPage = kRows * kConsumerWarps;  // floats per local page

// E4M3 queries [rows][128] as m16n8k32 B fragments for this lane (row = n0 + lane / 4).
__device__ __forceinline__ void load_query_frag(const uint8_t *q, int n0, int lane, uint2 (&f)[4]) {
#pragma unroll
  for (int kc = 0; kc < 4; ++kc)
    f[kc] = ld_cg_64(q + (n0 + (lane >> 2)) * kHeadDim + 32 * kc + 8 * (lane & 3));
}

// Score the <= 3 pages of one ring item; warp w covers page tokens 16w .. 16w+15 and keeps
// its per-(page, row) maximum in shared memory: partial[local page][row][warp]. No barrier per
// item; score_fold reduces the whole range once after the last item.
static_assert(kMaxScorePagesPerCta * kPartialPage * 4 <= kScratchBytes, "SCORE partials fit the scratch");
__device__ __forceinline__ void score_pages(uint8_t *scratch, uint32_t slot, int first_page, int first_local,
                                            int pages, int kv, const HalfB (&q)[4], int warp, int lane) {
  float *partial = reinterpret_cast<float *>(scratch + kPartial);
  const int mask_page = new_row_page(kv);
  const int token_begin = warp * 16;
  if (pages < kKiPagesPerItem) {
    // Partial item (the last of a range): one page at a time.
#pragma unroll 1
    for (int j = 0; j < pages; ++j) {
      PageFrag f;
      load_page_frag(slot + j * kKiPageStride, token_begin, lane, f);
      float acc[4];
      page_mma(f, q, lane, acc);
      const int lp = first_page + j;
      if (lp >= mask_page) {
        const int token = lp * kPage + token_begin + (lane >> 2);
        const int query = kv - kRows + 2 * (lane & 3);
        if (token > query) acc[0] = -1.0e30f;
        if (token > query + 1) acc[1] = -1.0e30f;
        if (token + 8 > query) acc[2] = -1.0e30f;
        if (token + 8 > query + 1) acc[3] = -1.0e30f;
      }
      float m0 = fmaxf(acc[0], acc[2]), m1 = fmaxf(acc[1], acc[3]);
#pragma unroll
      for (int o = 4; o <= 16; o <<= 1) {
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, o));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, o));
      }
      if (lane < 4) {
        float *dst = partial + (first_local + j) * kPartialPage + warp;
        dst[(2 * lane) * kConsumerWarps] = m0;
        dst[(2 * lane + 1) * kConsumerWarps] = m1;
      }
    }
    return;
  }
  // A full item: the three pages are independent chains (ldmatrix -> QMUL4 -> MMA -> shuffles)
  // and are interleaved.
  PageFrag f[kKiPagesPerItem];
  float acc[kKiPagesPerItem][4];
#pragma unroll
  for (int j = 0; j < kKiPagesPerItem; ++j) load_page_frag(slot + j * kKiPageStride, token_begin, lane, f[j]);
#pragma unroll
  for (int j = 0; j < kKiPagesPerItem; ++j) page_mma(f[j], q, lane, acc[j]);
  float m0[kKiPagesPerItem], m1[kKiPagesPerItem];
#pragma unroll
  for (int j = 0; j < kKiPagesPerItem; ++j) {
    const int lp = first_page + j;
    if (lp >= mask_page) {
      const int token = lp * kPage + token_begin + (lane >> 2);
      const int query = kv - kRows + 2 * (lane & 3);
      if (token > query) acc[j][0] = -1.0e30f;
      if (token > query + 1) acc[j][1] = -1.0e30f;
      if (token + 8 > query) acc[j][2] = -1.0e30f;
      if (token + 8 > query + 1) acc[j][3] = -1.0e30f;
    }
    m0[j] = fmaxf(acc[j][0], acc[j][2]);
    m1[j] = fmaxf(acc[j][1], acc[j][3]);
  }
#pragma unroll
  for (int o = 4; o <= 16; o <<= 1) {
#pragma unroll
    for (int j = 0; j < kKiPagesPerItem; ++j) {
      m0[j] = fmaxf(m0[j], __shfl_xor_sync(0xffffffffu, m0[j], o));
      m1[j] = fmaxf(m1[j], __shfl_xor_sync(0xffffffffu, m1[j], o));
    }
  }
  if (lane < 4) {
#pragma unroll
    for (int j = 0; j < kKiPagesPerItem; ++j) {
      float *dst = partial + (first_local + j) * kPartialPage + warp;
      dst[(2 * lane) * kConsumerWarps] = m0[j];
      dst[(2 * lane + 1) * kConsumerWarps] = m1[j];
    }
  }
}
// Full items without this call's rows (three pages, no causal mask) in two halves, so that the kernel can
// overlap consecutive items: item_max (QMUL4 + HMMA of one item, then the in-lane maxima of tokens g and
// g + 8) and item_store (the cross-lane maxima and partial stores of an earlier item). Per page the
// arithmetic and order are those of score_pages.
__device__ __forceinline__ void load_item(uint32_t slot, int warp, int lane, PageFrag (&f)[kKiPagesPerItem]) {
#pragma unroll
  for (int j = 0; j < kKiPagesPerItem; ++j) load_page_frag(slot + j * kKiPageStride, warp * 16, lane, f[j]);
}
__device__ __forceinline__ void item_max(const PageFrag (&f)[kKiPagesPerItem], const HalfB (&q)[4], int lane,
                                         float (&m)[kKiPagesPerItem][2]) {
  float acc[kKiPagesPerItem][4];
#pragma unroll
  for (int j = 0; j < kKiPagesPerItem; ++j) page_mma(f[j], q, lane, acc[j]);
#pragma unroll
  for (int j = 0; j < kKiPagesPerItem; ++j) {
    m[j][0] = fmaxf(acc[j][0], acc[j][2]);
    m[j][1] = fmaxf(acc[j][1], acc[j][3]);
  }
}
// valid = false: shuffles only (the pipeline's first round has no earlier item).
__device__ __forceinline__ void item_store(uint8_t *scratch, float (&m)[kKiPagesPerItem][2], int first_local,
                                           bool valid, int warp, int lane) {
#pragma unroll
  for (int o = 4; o <= 16; o <<= 1) {
#pragma unroll
    for (int j = 0; j < kKiPagesPerItem; ++j) {
      m[j][0] = fmaxf(m[j][0], __shfl_xor_sync(0xffffffffu, m[j][0], o));
      m[j][1] = fmaxf(m[j][1], __shfl_xor_sync(0xffffffffu, m[j][1], o));
    }
  }
  if (valid && lane < 4) {
    float *partial = reinterpret_cast<float *>(scratch + kPartial);
#pragma unroll
    for (int j = 0; j < kKiPagesPerItem; ++j) {
      float *dst = partial + (first_local + j) * kPartialPage + warp;
      dst[(2 * lane) * kConsumerWarps] = m[j][0];
      dst[(2 * lane + 1) * kConsumerWarps] = m[j][1];
    }
  }
}

// The first item of a SCORE range with its A fragments pre-converted (pa[j] for pages j < pages):
// the same per-page MMA, causal mask, maximum and partial store as score_pages.
__device__ __forceinline__ void score_item_pre(uint8_t *scratch, const PageA (&pa)[kKiPagesPerItem], int first_page,
                                               int first_local, int pages, int kv, const HalfB (&q)[4], int warp,
                                               int lane) {
  float *partial = reinterpret_cast<float *>(scratch + kPartial);
  const int mask_page = new_row_page(kv);
  const int token_begin = warp * 16;
  float acc[kKiPagesPerItem][4];
#pragma unroll
  for (int j = 0; j < kKiPagesPerItem; ++j)
    if (j < pages) page_mma_pre(pa[j], q, acc[j]);
  float m0[kKiPagesPerItem], m1[kKiPagesPerItem];
#pragma unroll
  for (int j = 0; j < kKiPagesPerItem; ++j) {
    if (j >= pages) {
      m0[j] = m1[j] = 0.f;
      continue;
    }
    const int lp = first_page + j;
    if (lp >= mask_page) {
      const int token = lp * kPage + token_begin + (lane >> 2);
      const int query = kv - kRows + 2 * (lane & 3);
      if (token > query) acc[j][0] = -1.0e30f;
      if (token > query + 1) acc[j][1] = -1.0e30f;
      if (token + 8 > query) acc[j][2] = -1.0e30f;
      if (token + 8 > query + 1) acc[j][3] = -1.0e30f;
    }
    m0[j] = fmaxf(acc[j][0], acc[j][2]);
    m1[j] = fmaxf(acc[j][1], acc[j][3]);
  }
#pragma unroll
  for (int o = 4; o <= 16; o <<= 1) {
#pragma unroll
    for (int j = 0; j < kKiPagesPerItem; ++j) {
      m0[j] = fmaxf(m0[j], __shfl_xor_sync(0xffffffffu, m0[j], o));
      m1[j] = fmaxf(m1[j], __shfl_xor_sync(0xffffffffu, m1[j], o));
    }
  }
  if (lane < 4) {
#pragma unroll
    for (int j = 0; j < kKiPagesPerItem; ++j) {
      if (j >= pages) continue;
      float *dst = partial + (first_local + j) * kPartialPage + warp;
      dst[(2 * lane) * kConsumerWarps] = m0[j];
      dst[(2 * lane + 1) * kConsumerWarps] = m1[j];
    }
  }
}

// score_pages with the ring slot released as soon as the item's fragments are in registers: the compute
// below no longer holds the slot, so the producer refills it one item earlier (one more item of KI pages in
// flight per CTA while SCORE streams). Per page the same fragments, MMA, mask, maximum and partial store.
// A full item keeps score_pages' unconditional form (the three pages' chains interleave).
__device__ __forceinline__ void score_pages_rel(uint8_t *scratch, const Ring &ring, uint32_t item, uint32_t slot,
                                                int first_page, int first_local, int pages, int kv,
                                                const HalfB (&q)[4], int warp, int lane) {
  if (pages < kKiPagesPerItem) {
    // Partial item (the last of a range): one page at a time, read from the slot before its release.
    score_pages(scratch, slot, first_page, first_local, pages, kv, q, warp, lane);
    ring_release(ring, item, lane);
    return;
  }
  float *partial = reinterpret_cast<float *>(scratch + kPartial);
  const int mask_page = new_row_page(kv);
  const int token_begin = warp * 16;
  PageFrag f[kKiPagesPerItem];
#pragma unroll
  for (int j = 0; j < kKiPagesPerItem; ++j) load_page_frag(slot + j * kKiPageStride, token_begin, lane, f[j]);
  ring_release(ring, item, lane);  // the fragments are in registers: the slot is free for the producer
  float acc[kKiPagesPerItem][4];
#pragma unroll
  for (int j = 0; j < kKiPagesPerItem; ++j) page_mma(f[j], q, lane, acc[j]);
  float m0[kKiPagesPerItem], m1[kKiPagesPerItem];
#pragma unroll
  for (int j = 0; j < kKiPagesPerItem; ++j) {
    const int lp = first_page + j;
    if (lp >= mask_page) {
      const int token = lp * kPage + token_begin + (lane >> 2);
      const int query = kv - kRows + 2 * (lane & 3);
      if (token > query) acc[j][0] = -1.0e30f;
      if (token > query + 1) acc[j][1] = -1.0e30f;
      if (token + 8 > query) acc[j][2] = -1.0e30f;
      if (token + 8 > query + 1) acc[j][3] = -1.0e30f;
    }
    m0[j] = fmaxf(acc[j][0], acc[j][2]);
    m1[j] = fmaxf(acc[j][1], acc[j][3]);
  }
#pragma unroll
  for (int o = 4; o <= 16; o <<= 1) {
#pragma unroll
    for (int j = 0; j < kKiPagesPerItem; ++j) {
      m0[j] = fmaxf(m0[j], __shfl_xor_sync(0xffffffffu, m0[j], o));
      m1[j] = fmaxf(m1[j], __shfl_xor_sync(0xffffffffu, m1[j], o));
    }
  }
  if (lane < 4) {
#pragma unroll
    for (int j = 0; j < kKiPagesPerItem; ++j) {
      float *dst = partial + (first_local + j) * kPartialPage + warp;
      dst[(2 * lane) * kConsumerWarps] = m0[j];
      dst[(2 * lane + 1) * kConsumerWarps] = m1[j];
    }
  }
}
// Tagged 8 B score record of (global row, request-local page).
__device__ __forceinline__ uint8_t *score_rec(const Params &p, int row, int page) {
  return p.arena + arena::kScoreRec + (size_t(row) * kMaxPages + page) * 8;
}
// One whole page on one warp (the items after a CTA's pre-converted first item, when its range is long):
// the eight 16-token tiles with exactly page_mma's arithmetic and causal mask, the maximum over the page's
// tokens kept in registers (elementwise across tiles, then one shuffle reduction per page instead of one
// per tile), and the page's eight row scores stored right away as tagged records (no partial in shared
// memory, no fold). Tiles go in pairs (four independent HMMA chains); every warp owns whole pages, so
// the eight warps run desynchronized instead of in lockstep on every page.
__device__ __forceinline__ void score_page_warp(const Params &p, uint32_t page, int lp, int row0, int kv,
                                                const HalfB (&q)[4], uint32_t tag, int lane) {
  const bool masked = lp >= new_row_page(kv);
  const int query = kv - kRows + 2 * (lane & 3);
  float best[4];
#pragma unroll
  for (int t = 0; t < kPage / 16; t += 2) {
    PageFrag f0, f1;
    load_page_frag(page, 16 * t, lane, f0);
    load_page_frag(page, 16 * t + 16, lane, f1);
    float a0[4], a1[4];
    page_mma(f0, q, lane, a0);
    page_mma(f1, q, lane, a1);
    if (masked) {
      const int token = lp * kPage + 16 * t + (lane >> 2);
      if (token > query) a0[0] = -1.0e30f;
      if (token > query + 1) a0[1] = -1.0e30f;
      if (token + 8 > query) a0[2] = -1.0e30f;
      if (token + 8 > query + 1) a0[3] = -1.0e30f;
      if (token + 16 > query) a1[0] = -1.0e30f;
      if (token + 16 > query + 1) a1[1] = -1.0e30f;
      if (token + 24 > query) a1[2] = -1.0e30f;
      if (token + 24 > query + 1) a1[3] = -1.0e30f;
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float v = fmaxf(a0[e], a1[e]);
      best[e] = t == 0 ? v : fmaxf(best[e], v);
    }
  }
  float m0 = fmaxf(best[0], best[2]), m1 = fmaxf(best[1], best[3]);
#pragma unroll
  for (int o = 4; o <= 16; o <<= 1) {
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, o));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, o));
  }
  if (lane < 4) {
    st_rec64(score_rec(p, row0 + 2 * lane, lp), __float_as_uint(m0), tag);
    st_rec64(score_rec(p, row0 + 2 * lane + 1, lp), __float_as_uint(m1), tag);
  }
}
// Page score = max over the eight warps' token slices, for every page of [begin, begin + count) of
// `request` (local pages local .. local + count - 1 of this CTA's range); rows are global (8 request + r).
__device__ __forceinline__ void score_fold(const Params &p, uint8_t *scratch, int request, int begin, int local,
                                           int count, uint32_t tag, int tid) {
  const float *partial = reinterpret_cast<const float *>(scratch + kPartial) + local * kPartialPage;
  for (int idx = tid; idx < count * kRows; idx += kConsumerThreads) {
    const int j = idx / kRows, row = idx % kRows;
    const float4 lo = *reinterpret_cast<const float4 *>(partial + j * kPartialPage + row * kConsumerWarps);
    const float4 hi = *reinterpret_cast<const float4 *>(partial + j * kPartialPage + row * kConsumerWarps + 4);
    const float s = fmaxf(fmaxf(fmaxf(lo.x, lo.y), fmaxf(lo.z, lo.w)),
                          fmaxf(fmaxf(hi.x, hi.y), fmaxf(hi.z, hi.w)));
    // A tagged record (value and tag in one single-copy-atomic store), read by the TOPK stage.
    st_rec64(score_rec(p, request * kRows + row, begin + j), __float_as_uint(s), tag);
  }
}

// ---- SCORE on the 5th-generation tensor core --------------------------------------------
// One KI page is D[token][row] = A[token][dim] . B[dim][row] with A = the QMUL4-dequantized E4M3 page in
// tensor memory (lane = token, 4 dims per 32-bit column) and B = the E4M3 queries of the segment's request in
// shared memory (K-major, 128B swizzle; rows 8..15 zero): tcgen05.mma kind::f8f6f4, M = 128, N = 16, K = 4 x 32,
// FP32 accumulation in tensor memory. Consumer warp w dequantizes tokens 32 (w % 4) .. + 31 (its tensor memory
// lane quarter) x dims 64 (w / 4) .. + 63 of every page of an item and reads back query rows 4 (w / 4) .. + 3.
// Three item buffers: item i is dequantized into buffer i % 3 (each warp then arrives on a_full[i % 3]), one thread
// of producer warp 9 issues its MMAs and commits them to d_full[i % 3], and the warps read item i back after
// dequantizing item i + 2. No CTA barrier per item.
namespace tc {
__device__ __forceinline__ void alloc(uint32_t dst_smem, uint32_t cols) {
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(dst_smem), "r"(cols)
               : "memory");
}
__device__ __forceinline__ void relinquish() {
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ void dealloc(uint32_t taddr, uint32_t cols) {
  asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(taddr), "r"(cols) : "memory");
}
__device__ __forceinline__ void fence_before() { asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void fence_after() { asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void wait_st() { asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory"); }
// 16 consecutive 32-bit columns of this warp's 32 lanes.
__device__ __forceinline__ void st16(uint32_t taddr, const uint32_t (&v)[16]) {
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, "
      "%15, %16};" ::"r"(taddr),
      "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]), "r"(v[6]), "r"(v[7]), "r"(v[8]), "r"(v[9]),
      "r"(v[10]), "r"(v[11]), "r"(v[12]), "r"(v[13]), "r"(v[14]), "r"(v[15])
      : "memory");
}
// Columns c .. c + 3, c + s .. c + s + 3 and c + 2 s .. c + 2 s + 3 of this warp's 32 lanes, then the wait (in one
// statement: no use of the destination registers can be scheduled before the loads complete).
template <int kStride>
__device__ __forceinline__ void ld3x4(uint32_t taddr, float (&v)[12]) {
  uint32_t r[12];
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x4.b32 {%0, %1, %2, %3}, [%12];\n\t"
      "tcgen05.ld.sync.aligned.32x32b.x4.b32 {%4, %5, %6, %7}, [%13];\n\t"
      "tcgen05.ld.sync.aligned.32x32b.x4.b32 {%8, %9, %10, %11}, [%14];\n\t"
      "tcgen05.wait::ld.sync.aligned;"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]), "=r"(r[8]),
        "=r"(r[9]), "=r"(r[10]), "=r"(r[11])
      : "r"(taddr), "r"(taddr + kStride), "r"(taddr + 2 * kStride)
      : "memory");
#pragma unroll
  for (int i = 0; i < 12; ++i) v[i] = __uint_as_float(r[i]);
}
// D (+)= A . B: A in tensor memory, B by shared-memory descriptor.
__device__ __forceinline__ void mma_f8(uint32_t d_tmem, uint32_t a_tmem, uint64_t b_desc, uint32_t idesc,
                                       uint32_t accumulate) {
  asm volatile(
      "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
      "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [%1], %2, %3, {%5, %5, %5, %5}, p;\n\t}" ::"r"(d_tmem),
      "r"(a_tmem), "l"(b_desc), "r"(idesc), "r"(accumulate), "r"(0u)
      : "memory");
}
// The mbarrier tracks the completion of every prior tcgen05.mma of this thread.
__device__ __forceinline__ void commit(uint32_t bar) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(bar) : "memory");
}
// Warp-issued forms: every lane of a converged warp executes them with warp-uniform operands; one elected lane issues
// the MMA / commit. (Issued from a single-lane branch instead, every instruction is wrapped in a serialization loop
// of about 45 cycles.)
__device__ __forceinline__ void mma_f8_warp(uint32_t d_tmem, uint32_t a_tmem, uint64_t b_desc, uint32_t idesc,
                                            uint32_t accumulate) {
  asm volatile(
      "{\n\t.reg .pred p, e;\n\tsetp.ne.b32 p, %4, 0;\n\telect.sync _|e, 0xffffffff;\n\t"
      "@e tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [%1], %2, %3, {%5, %5, %5, %5}, p;\n\t}" ::"r"(d_tmem),
      "r"(a_tmem), "l"(b_desc), "r"(idesc), "r"(accumulate), "r"(0u)
      : "memory");
}
// D (+)= A . B with both operands by shared-memory descriptor, warp-issued like mma_f8_warp.
__device__ __forceinline__ void mma_f8_ss_warp(uint32_t d_tmem, uint64_t a_desc, uint64_t b_desc, uint32_t idesc,
                                               uint32_t accumulate) {
  asm volatile(
      "{\n\t.reg .pred p, e;\n\tsetp.ne.b32 p, %4, 0;\n\telect.sync _|e, 0xffffffff;\n\t"
      "@e tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, p;\n\t}" ::"r"(d_tmem),
      "l"(a_desc), "l"(b_desc), "r"(idesc), "r"(accumulate)
      : "memory");
}
__device__ __forceinline__ void commit_warp(uint32_t bar) {
  asm volatile(
      "{\n\t.reg .pred e;\n\telect.sync _|e, 0xffffffff;\n\t"
      "@e tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n\t}" ::"r"(bar)
      : "memory");
}
}  // namespace tc

constexpr int kScoreBufs = 3;
constexpr uint32_t kTmemCols = 512;
// Buffer b: A of page j at columns 96 b + 32 j (32 columns = 128 E4M3 dims), D of page j at 288 + 48 b + 16 j.
__host__ __device__ constexpr uint32_t a_col(int buf) { return uint32_t(buf) * 96u; }
__host__ __device__ constexpr uint32_t d_col(int buf) { return 288u + uint32_t(buf) * 48u; }
static_assert(d_col(kScoreBufs - 1) + 48u <= kTmemCols, "SCORE item buffers fit the tensor memory allocation");
// Named barrier 10: the MMA issuer warp (9) initialized the item barriers and allocated the tensor memory (it
// arrives, the consumer warps wait). Named barrier 5: the consumers read back every item (they arrive, warp 9 waits
// and frees the tensor memory).
// One MMA issuer warp (9) takes part in both barriers.
constexpr int kScoreIssuers = 1;
__device__ __forceinline__ void score_start_arrive() {
  asm volatile("bar.arrive 10, %0;" ::"n"(kConsumerThreads + 32 * kScoreIssuers) : "memory");
}
__device__ __forceinline__ void score_start_sync() {
  asm volatile("bar.sync 10, %0;" ::"n"(kConsumerThreads + 32 * kScoreIssuers) : "memory");
}
// Named barrier 14: the consumer warps arrive at the start of SCORE (past PROJ: the QI tiles' scratch, which PROJ's
// activation staging overlaps, is free); the MMA issuer waits there before staging the QI tiles it read.
__device__ __forceinline__ void qi_tiles_free_arrive() {
  asm volatile("bar.arrive 14, %0;" ::"n"(kConsumerThreads + 32 * kScoreIssuers) : "memory");
}
__device__ __forceinline__ void qi_tiles_free_sync() {
  asm volatile("bar.sync 14, %0;" ::"n"(kConsumerThreads + 32 * kScoreIssuers) : "memory");
}
__device__ __forceinline__ void score_end_arrive() {
  asm volatile("bar.arrive 11, %0;" ::"n"(kConsumerThreads + 32 * kScoreIssuers) : "memory");
}
__device__ __forceinline__ void score_end_sync() {
  asm volatile("bar.sync 11, %0;" ::"n"(kConsumerThreads + 32 * kScoreIssuers) : "memory");
}
// kind::f8f6f4: D F32 (bits 4-5 = 1), A / B E4M3 (0), both K-major, N = 16 (bits 17-22: N >> 3), M = 128 (bits
// 24-28: M >> 4).
constexpr uint32_t kScoreIdesc = (1u << 4) | ((16u >> 3) << 17) | ((128u >> 4) << 24);
// K-major 128B-swizzled B tile at smem_addr (1024-byte aligned pattern): LBO unused (1), SBO = 1024 (next 8 rows),
// version 1 (bit 46), swizzle mode 2 = 128B (bits 61-63).
__device__ __forceinline__ uint64_t b_desc(uint32_t smem_addr) {
  return uint64_t((smem_addr & 0x3FFFFu) >> 4) | (uint64_t(1) << 16) | (uint64_t(1024 >> 4) << 32) |
         (uint64_t(1) << 46) | (uint64_t(2) << 61);
}

// Partial page maxima: f32 [local page][8 rows][4 lane quarters] (SCORE), then TopK scratch.
constexpr uint32_t kTcPartialPage = kRows * 4;  // floats per local page
static_assert(kMaxScorePagesPerCta * kTcPartialPage * 4 <= kScratchBytes, "SCORE partials fit the scratch");
// B tiles (E4M3 queries, 16 rows x 128 B, 128B swizzle), one per segment, 1024-byte aligned after the partials.
constexpr uint32_t kQiTile = (kMaxScorePagesPerCta * kTcPartialPage * 4 + 1023) / 1024 * 1024;
constexpr uint32_t kQiTileBytes = 2048;
static_assert(kQiTile + kBatch * kQiTileBytes <= kScratchBytes, "QI tiles fit the scratch after the SCORE partials");

// One warp writes the B tile of a segment from its query fragments (lane: row t = lane / 4, dims 8 m .. 8 m + 7 for
// m = 4 kc + lane % 4): row t at 128 t, 16-byte chunk c at (c ^ t); rows 8..15 zero. Then the cross-proxy fence:
// the tile is read by tcgen05.mma (async proxy) after the next CTA barrier.
__device__ __forceinline__ void stage_query_tile(uint32_t tile, const uint2 (&f)[4], int lane) {
  const int t = lane >> 2;
#pragma unroll
  for (int kc = 0; kc < 4; ++kc) {
    const int m = 4 * kc + (lane & 3);
    const uint32_t a = tile + uint32_t(t) * 128u + (uint32_t((m >> 1) ^ t) << 4) + uint32_t(m & 1) * 8u;
    asm volatile("st.shared.v2.u32 [%0], {%1, %2};" ::"r"(a), "r"(f[kc].x), "r"(f[kc].y) : "memory");
  }
  sts_128(tile + 1024u + uint32_t(lane) * 32u, make_uint4(0u, 0u, 0u, 0u));
  sts_128(tile + 1024u + uint32_t(lane) * 32u + 16u, make_uint4(0u, 0u, 0u, 0u));
  fence_proxy_async_shared();
}

// QMUL4 of this thread's slice of every page of an item (token 32 (warp % 4) + lane, dims 64 (warp / 4) .. + 63)
// into the A columns of tensor memory (a_tmem: buffer base including this warp's lane quarter). Page layout: token t
// at row t / 2, half t % 2 of the 128B-swizzled data; E4M3 scales [128][8] after it. Split in two: dequant_load reads every page's data and scales into registers (one shared-memory round trip for the
// item; the caller then hands the slot back to the producer at once), dequant_store converts and stores them.
struct ItemRegs {
  uint4 c0[kKiPagesPerItem], c1[kKiPagesPerItem];
  uint32_t sc[kKiPagesPerItem];
};
// A page past `pages` reads the slot's stale bytes, which are never stored.
__device__ __forceinline__ void dequant_load(uint32_t slot, ItemRegs &r, int warp, int lane) {
  const int token = 32 * (warp & 3) + lane, h = warp >> 2;
#pragma unroll
  for (int j = 0; j < kKiPagesPerItem; ++j) {
    const uint32_t page = slot + j * kKiPageStride;
    r.c0[j] = lds_128(page + swizzled_page_offset(token, 2 * h));
    r.c1[j] = lds_128(page + swizzled_page_offset(token, 2 * h + 1));
    r.sc[j] = lds_u32(page + kPageDataBytes + token * 8 + 4 * h);
  }
}
// Every page's sixteen E4M3 words in their own registers (no store waits for the previous page's source registers),
// then the stores back to back; the caller waits for them (tc::wait_st) before handing the item to the MMA issuer.
__device__ __forceinline__ void dequant_store(const ItemRegs &r, int pages, uint32_t a_tmem, int warp) {
  const int h = warp >> 2;
  uint32_t o[kKiPagesPerItem][16];
#pragma unroll
  for (int j = 0; j < kKiPagesPerItem; ++j) {
    const uint32_t w[8] = {r.c0[j].x, r.c0[j].y, r.c0[j].z, r.c0[j].w, r.c1[j].x, r.c1[j].y, r.c1[j].z, r.c1[j].w};
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const uint32_t s = __byte_perm(r.sc[j], 0, g * 0x1111);  // the scale of dims 64 h + 16 g .. + 15
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const uint32_t word = w[2 * g + (k >> 1)];
        o[j][4 * g + k] = qmul4(uint16_t((k & 1) ? (word >> 16) : word), s);
      }
    }
  }
#pragma unroll
  for (int j = 0; j < kKiPagesPerItem; ++j)
    if (j < pages) tc::st16(a_tmem + uint32_t(32 * j + 16 * h), o[j]);
}

// The MMAs of one item, issued by the whole (converged) warp: one elected lane issues every MMA and the commit, so
// their warp-uniform operands need no per-instruction serialization loop. Pages 0..pages-1 of buffer buf against the
// B tile, then the commit.
__device__ __forceinline__ void issue_item(uint32_t tmem, int buf, int pages, uint32_t tile, uint32_t bar) {
  tc::fence_after();
#pragma unroll
  for (int j = 0; j < kKiPagesPerItem; ++j) {
    if (j < pages) {
#pragma unroll
      for (int s = 0; s < 4; ++s)
        tc::mma_f8_warp(tmem + d_col(buf) + uint32_t(16 * j), tmem + a_col(buf) + uint32_t(32 * j + 8 * s),
                        b_desc(tile + uint32_t(32 * s)), kScoreIdesc, s > 0 ? 1u : 0u);
    }
  }
  tc::commit_warp(bar);
}

// A SCORE item: pages first .. first + pages - 1 of its request (kv), local index `local` of the first page.
struct ScoreItem {
  int first, local, pages, kv, buf;
};
// Read back one item once its MMAs completed (bar, parity): this warp's rows 4 h .. 4 h + 3 of every page for its
// 32 tokens, the causal mask, the maximum over the tokens, partial[local page][row][lane quarter].
template <bool kDiag>
__device__ __forceinline__ void readout_item(const Params &p, const Deadline<kDiag> &dl, uint8_t *scratch,
                                             uint32_t tmem_lanes, const ScoreItem &it, uint32_t bar, uint32_t parity,
                                             int warp, int lane) {
  mbar_wait<kDiag>(p, dl, 0x900u, bar, parity);
  tc::fence_after();
  const int q = warp & 3, h = warp >> 2;
  float v[12];  // v[4 j + i]: page j, row 4 h + i
  tc::ld3x4<16>(tmem_lanes + d_col(it.buf) + uint32_t(4 * h), v);
  const int mask_page = new_row_page(it.kv);
#pragma unroll
  for (int j = 0; j < kKiPagesPerItem; ++j) {
    const int lp = it.first + j;
    if (lp >= mask_page) {
      const int token = lp * kPage + 32 * q + lane;
#pragma unroll
      for (int i = 0; i < 4; ++i)
        if (token > it.kv - kRows + 4 * h + i) v[4 * j + i] = -1.0e30f;
    }
  }
  // Maximum over the 32 lanes of each of the 12 values: one warp-wide reduction each (redux.sync max, exact; NaNs are
  // ignored as by fmaxf), independent of each other. Lane l < 12 stores value l: page l / 4, row 4 h + l % 4.
  float m[12];
#pragma unroll
  for (int i = 0; i < 12; ++i) asm("redux.sync.max.f32 %0, %1, 0xffffffff;" : "=f"(m[i]) : "f"(v[i]));
  if (lane < 12) {
    float mine = m[0];
#pragma unroll
    for (int i = 1; i < 12; ++i) mine = lane == i ? m[i] : mine;
    const int j = lane >> 2, row = 4 * h + (lane & 3);
    if (j < it.pages) reinterpret_cast<float *>(scratch + kPartial)[(it.local + j) * kTcPartialPage + row * 4 + q] = mine;
  }
}

// A SCORE CTA uses the tensor-core path when it has at least kTcMinItems items (long ranges: throughput); fewer
// items (small and medium kv) take the HMMA paths, whose per-item latency is lower (no MMA issue / commit round trip).
constexpr int kTcMinItems = 1;
__host__ __device__ inline bool use_tc(const ScoreWork &w) { return w.items >= kTcMinItems; }

// Page score = max over the four lane quarters, for every page of [begin, begin + count) of
// `request` (local pages local .. local + count - 1 of this CTA's range); rows are global (8 request + r).
__device__ __forceinline__ void tc_score_fold(const Params &p, uint8_t *scratch, int request, int begin, int local,
                                           int count, uint32_t tag, int tid) {
  const float *partial = reinterpret_cast<const float *>(scratch + kPartial) + local * kTcPartialPage;
  for (int idx = tid; idx < count * kRows; idx += kConsumerThreads) {
    const int j = idx / kRows, row = idx % kRows;
    const float4 v = *reinterpret_cast<const float4 *>(partial + j * kTcPartialPage + row * 4);
    const float s = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
    // A tagged record (value and tag in one single-copy-atomic store), read by the TOPK stage.
    st_rec64(score_rec(p, request * kRows + row, begin + j), __float_as_uint(s), tag);
  }
}

// ---- TOPK ---------------------------------------------------------------------------
// Record per (row, slot): {logical page, physical page, valid tokens, epoch tag}.
__device__ __forceinline__ uint8_t *topk_record(const Params &p, int row, int slot) {
  return p.arena + arena::kTopkRec + (size_t(row) * kTopK + slot) * 16;
}
// row: physical row of the request (0..7); kv: that request's length.
__device__ __forceinline__ int valid_tokens(int kv, int row, int logical) {
  const int last = kv - kRows + row;  // position of this row
  const int local = last / kPage;
  return logical == local ? last + 1 - local * kPage : kPage;
}

// The row's page table staged in shared memory for the post-selection lookups: one bulk copy (thread 0; completion
// on mbarrier `bar`, phase 0 of this call) for its 16-byte-aligned body, plain loads for the at most three unaligned
// entries at either end (CTA-visible after the selection's barriers). Entry j lands at base[j]; the body starts
// 16-byte aligned (a misaligned table may run 12 bytes past the slot, into the next ring slot, which a TOPK CTA
// no longer uses). Replaces up to kMaxPages four-byte cp.async copies per row.
__device__ __forceinline__ int *stage_table_bulk(uint8_t *dst_slot, const int *table, int visible, uint32_t bar,
                                                 int tid) {
  const uint32_t mis = uint32_t(reinterpret_cast<uintptr_t>(table) & 15u);
  const int h = min(int(((16u - mis) & 15u) >> 2), visible);  // entries before the first 16-byte boundary
  const int body = (visible - h) & ~3;                          // entries in whole 16-byte chunks
  const int rest = visible - h - body;                          // 0..3 trailing entries
  int *base = reinterpret_cast<int *>(dst_slot + (h ? 16 - 4 * h : 0));
  if (tid == 0) {
    if (body > 0) {
      mbar_arrive_expect_tx(bar, uint32_t(body) * 4u);
      bulk_g2s(smem_u32(base + h), table + h, uint32_t(body) * 4u, bar, l2_evict_first());
    } else {
      mbar_arrive(bar);
    }
  } else if (tid >= 32 && tid < 32 + h) {
    base[tid - 32] = __ldg(table + (tid - 32));
  } else if (tid >= 64 && tid < 64 + rest) {
    base[h + body + (tid - 64)] = __ldg(table + (h + body + (tid - 64)));
  }
  return base;
}

// All 256 consumer threads call; runtime_topk uses named barrier 2 for them. The score records are read once:
// the TOPK stage runs after the SCORE stage kernel (griddepcontrol.wait in the caller).
// row: global row; r: its row in the request.
__device__ __forceinline__ void topk_row(const Params &p, uint8_t *scratch, const int *kv_table, uint32_t table_bar,
                                         int row, int r, int kv, uint32_t tag, int tid) {
  auto &rt = *reinterpret_cast<topk::Scratch *>(scratch + kTopkScratch);
  static_assert(kIds + 64 <= kScratchBytes, "TopK scratch fits");
  const int visible = visible_pages(kv, r);
  int page = -1, pos = 0;
  topk::select(score_rec(p, row, 0), tag, visible, rt, page, pos);
  // Thread t < 16 writes its own entry (position pos, logical page `page`): no barrier after the selection. The
  // staged table's end entries are CTA-visible (written before the barrier that precedes the selection).
  if (tid < kTopK) {
    while (!mbar_try(table_bar, 0u)) {
    }
    const int logical = page;
    p.kv_block_indexes[row * kTopK + pos] = logical;
    const int physical = logical >= 0 ? kv_table[logical] : -1;
    st_rec(topk_record(p, row, pos), uint32_t(logical), uint32_t(physical),
           uint32_t(logical >= 0 ? valid_tokens(kv, r, logical) : 0), tag);
  }
}

}  // namespace attention_b1_2::ATTENTION_NS::score
