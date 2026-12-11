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

#include "../common/cp4.cuh"
#include "../common/math.cuh"
#include "../common/pipe.cuh"
#include "op_topk.cuh"

namespace mega_attention_b1_2::MEGA_ATTENTION_NS::score {

constexpr uint32_t kPartial =
    0; // f32 [local page][8 rows of its request][8 warps] (SCORE), then TopK scratch
constexpr uint32_t kTopkScratch = 0; // topk::Scratch (after the SCORE fold)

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
__device__ __forceinline__ void load_page_frag(uint32_t page, int token_begin, int lane,
                                               PageFrag &f) {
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
// One 16-token page tile x 8 queries: QMUL4 dequant, then the e4m3 dot product as explicit f16
// HMMA pairs chained through the FP32 accumulator (qh = the query B fragments unpacked once).
// The FP32 dot product is accumulated in two independent HMMA chains (K dims 0..63 and 64..127)
// that are added at the end: half the dependent-HMMA latency per page (FP32 reassociation inside
// one dot product).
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
  for (int e = 0; e < 4; ++e)
    acc[e] = __fadd_rn(part[0][e], part[1][e]);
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
__device__ __forceinline__ void page_mma_pre(const PageA &h, const HalfB (&qh)[4],
                                             float (&acc)[4]) {
  float part[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
  for (int kc = 0; kc < 4; ++kc) {
    hmma16816(part[kc >> 1], h.lo[kc][0], h.lo[kc][1], h.lo[kc][2], h.lo[kc][3], qh[kc].lo[0],
              qh[kc].lo[1]);
    hmma16816(part[kc >> 1], h.hi[kc][0], h.hi[kc][1], h.hi[kc][2], h.hi[kc][3], qh[kc].hi[0],
              qh[kc].hi[1]);
  }
#pragma unroll
  for (int e = 0; e < 4; ++e)
    acc[e] = __fadd_rn(part[0][e], part[1][e]);
}

// QI B fragments from the finisher's records: lane (row t = lane / 4, s = lane % 4) needs record
// (t, 4 kc + s) for kc = 0..3. Polls until every record carries this call's tag.
constexpr uint32_t kPartialPage = kRows * kConsumerWarps; // floats per local page
constexpr uint32_t kQiStage =
    kMaxScorePagesPerCta * kPartialPage * 4; // uint2 [request][32 lanes][4]
static_assert(kQiStage + kBatch * 1024 <= kScratchBytes,
              "QI staging fits the scratch after the SCORE partials");
// recs: records of 8 consecutive query rows (16 per row), e.g. QI or the Q heads 0..7 / 8..15 of
// one token.
template <bool kDiag>
__device__ __forceinline__ void poll_query_frag(const Params &p, const Deadline<kDiag> &dl,
                                                const uint8_t *recs, uint32_t tag, int lane,
                                                uint2 (&f)[4]) {
  uint32_t pending = 0xfu;
  while (pending) {
    uint4 r[4];
#pragma unroll
    for (int kc = 0; kc < 4; ++kc)
      if (pending & (1u << kc))
        r[kc] = ld_rec(recs + (size_t(lane >> 2) * (kHeadDim / 8) + 4 * kc + (lane & 3)) * 16);
#pragma unroll
    for (int kc = 0; kc < 4; ++kc)
      if ((pending & (1u << kc)) && r[kc].w == tag) {
        f[kc] = make_uint2(r[kc].x, r[kc].y);
        pending &= ~(1u << kc);
      }
    if (pending) {
      dl.check(p, 0x10u, pending, tag);
    }
  }
}

// poll_query_frag for an idle producer warp that polls ahead of need (QI prefetch): the same
// records and fragments, with a short back-off between rounds (the records are polled long before
// they land).
template <bool kDiag>
__device__ __forceinline__ void poll_query_frag_ahead(const Params &p, const Deadline<kDiag> &dl,
                                                      const uint8_t *recs, uint32_t tag, int lane,
                                                      uint2 (&f)[4]) {
  uint32_t pending = 0xfu;
  while (true) {
    uint4 r[4];
#pragma unroll
    for (int kc = 0; kc < 4; ++kc)
      if (pending & (1u << kc))
        r[kc] = ld_rec(recs + (size_t(lane >> 2) * (kHeadDim / 8) + 4 * kc + (lane & 3)) * 16);
#pragma unroll
    for (int kc = 0; kc < 4; ++kc)
      if ((pending & (1u << kc)) && r[kc].w == tag) {
        f[kc] = make_uint2(r[kc].x, r[kc].y);
        pending &= ~(1u << kc);
      }
    if (__all_sync(0xffffffffu, pending == 0u))
      break;
    dl.check(p, 0x11u, pending, tag);
    __nanosleep(64);
  }
}

// Score the <= 3 pages of one ring item; warp w covers page tokens 16w .. 16w+15 and keeps
// its per-(page, row) maximum in shared memory: partial[local page][row][warp]. No barrier per
// item; score_fold reduces the whole range once after the last item.
static_assert(kMaxScorePagesPerCta * kPartialPage * 4 <= kScratchBytes,
              "SCORE partials fit the scratch");
__device__ __forceinline__ void score_pages(uint8_t *scratch, uint32_t slot, int first_page,
                                            int first_local, int pages, int kv, const HalfB (&q)[4],
                                            int warp, int lane) {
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
        if (token > query)
          acc[0] = -1.0e30f;
        if (token > query + 1)
          acc[1] = -1.0e30f;
        if (token + 8 > query)
          acc[2] = -1.0e30f;
        if (token + 8 > query + 1)
          acc[3] = -1.0e30f;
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
  for (int j = 0; j < kKiPagesPerItem; ++j)
    load_page_frag(slot + j * kKiPageStride, token_begin, lane, f[j]);
#pragma unroll
  for (int j = 0; j < kKiPagesPerItem; ++j)
    page_mma(f[j], q, lane, acc[j]);
  float m0[kKiPagesPerItem], m1[kKiPagesPerItem];
#pragma unroll
  for (int j = 0; j < kKiPagesPerItem; ++j) {
    const int lp = first_page + j;
    if (lp >= mask_page) {
      const int token = lp * kPage + token_begin + (lane >> 2);
      const int query = kv - kRows + 2 * (lane & 3);
      if (token > query)
        acc[j][0] = -1.0e30f;
      if (token > query + 1)
        acc[j][1] = -1.0e30f;
      if (token + 8 > query)
        acc[j][2] = -1.0e30f;
      if (token + 8 > query + 1)
        acc[j][3] = -1.0e30f;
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
// Full items without this call's rows (three pages, no causal mask) in two halves, so that the
// kernel can overlap consecutive items: item_max (QMUL4 + HMMA of one item, then the in-lane maxima
// of tokens g and g + 8) and item_store (the cross-lane maxima and partial stores of an earlier
// item). Per page the arithmetic and order are those of score_pages.
__device__ __forceinline__ void load_item(uint32_t slot, int warp, int lane,
                                          PageFrag (&f)[kKiPagesPerItem]) {
#pragma unroll
  for (int j = 0; j < kKiPagesPerItem; ++j)
    load_page_frag(slot + j * kKiPageStride, warp * 16, lane, f[j]);
}
__device__ __forceinline__ void item_max(const PageFrag (&f)[kKiPagesPerItem], const HalfB (&q)[4],
                                         int lane, float (&m)[kKiPagesPerItem][2]) {
  float acc[kKiPagesPerItem][4];
#pragma unroll
  for (int j = 0; j < kKiPagesPerItem; ++j)
    page_mma(f[j], q, lane, acc[j]);
#pragma unroll
  for (int j = 0; j < kKiPagesPerItem; ++j) {
    m[j][0] = fmaxf(acc[j][0], acc[j][2]);
    m[j][1] = fmaxf(acc[j][1], acc[j][3]);
  }
}
// valid = false: shuffles only (the pipeline's first round has no earlier item).
__device__ __forceinline__ void item_store(uint8_t *scratch, float (&m)[kKiPagesPerItem][2],
                                           int first_local, bool valid, int warp, int lane) {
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
__device__ __forceinline__ void score_item_pre(uint8_t *scratch, const PageA (&pa)[kKiPagesPerItem],
                                               int first_page, int first_local, int pages, int kv,
                                               const HalfB (&q)[4], int warp, int lane) {
  float *partial = reinterpret_cast<float *>(scratch + kPartial);
  const int mask_page = new_row_page(kv);
  const int token_begin = warp * 16;
  float acc[kKiPagesPerItem][4];
#pragma unroll
  for (int j = 0; j < kKiPagesPerItem; ++j)
    if (j < pages)
      page_mma_pre(pa[j], q, acc[j]);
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
      if (token > query)
        acc[j][0] = -1.0e30f;
      if (token > query + 1)
        acc[j][1] = -1.0e30f;
      if (token + 8 > query)
        acc[j][2] = -1.0e30f;
      if (token + 8 > query + 1)
        acc[j][3] = -1.0e30f;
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
      if (j >= pages)
        continue;
      float *dst = partial + (first_local + j) * kPartialPage + warp;
      dst[(2 * lane) * kConsumerWarps] = m0[j];
      dst[(2 * lane + 1) * kConsumerWarps] = m1[j];
    }
  }
}

// score_pages with the ring slot released as soon as the item's fragments are in registers: the
// compute below no longer holds the slot, so the producer refills it one item earlier (one more
// item of KI pages in flight per CTA while SCORE streams). Per page the same fragments, MMA, mask,
// maximum and partial store. A full item keeps score_pages' unconditional form (the three pages'
// chains interleave).
__device__ __forceinline__ void score_pages_rel(uint8_t *scratch, const Ring &ring, uint32_t item,
                                                uint32_t slot, int first_page, int first_local,
                                                int pages, int kv, const HalfB (&q)[4], int warp,
                                                int lane) {
  if (pages < kKiPagesPerItem) {
    // Partial item (the last of a range): one page at a time, read from the slot before its
    // release.
    score_pages(scratch, slot, first_page, first_local, pages, kv, q, warp, lane);
    ring_release(ring, item, lane);
    return;
  }
  float *partial = reinterpret_cast<float *>(scratch + kPartial);
  const int mask_page = new_row_page(kv);
  const int token_begin = warp * 16;
  PageFrag f[kKiPagesPerItem];
#pragma unroll
  for (int j = 0; j < kKiPagesPerItem; ++j)
    load_page_frag(slot + j * kKiPageStride, token_begin, lane, f[j]);
  ring_release(ring, item,
               lane); // the fragments are in registers: the slot is free for the producer
  float acc[kKiPagesPerItem][4];
#pragma unroll
  for (int j = 0; j < kKiPagesPerItem; ++j)
    page_mma(f[j], q, lane, acc[j]);
  float m0[kKiPagesPerItem], m1[kKiPagesPerItem];
#pragma unroll
  for (int j = 0; j < kKiPagesPerItem; ++j) {
    const int lp = first_page + j;
    if (lp >= mask_page) {
      const int token = lp * kPage + token_begin + (lane >> 2);
      const int query = kv - kRows + 2 * (lane & 3);
      if (token > query)
        acc[j][0] = -1.0e30f;
      if (token > query + 1)
        acc[j][1] = -1.0e30f;
      if (token + 8 > query)
        acc[j][2] = -1.0e30f;
      if (token + 8 > query + 1)
        acc[j][3] = -1.0e30f;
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
// Page score = max over the eight warps' token slices, for every page of [begin, begin + count) of
// `request` (local pages local .. local + count - 1 of this CTA's range); rows are global (8
// request + r).
__device__ __forceinline__ void score_fold(const Params &p, uint8_t *scratch, int request,
                                           int begin, int local, int count, uint32_t tag, int tid) {
  const float *partial = reinterpret_cast<const float *>(scratch + kPartial) + local * kPartialPage;
  for (int idx = tid; idx < count * kRows; idx += kConsumerThreads) {
    const int j = idx / kRows, row = idx % kRows;
    const float4 lo =
        *reinterpret_cast<const float4 *>(partial + j * kPartialPage + row * kConsumerWarps);
    const float4 hi =
        *reinterpret_cast<const float4 *>(partial + j * kPartialPage + row * kConsumerWarps + 4);
    const float s = fmaxf(fmaxf(fmaxf(lo.x, lo.y), fmaxf(lo.z, lo.w)),
                          fmaxf(fmaxf(hi.x, hi.y), fmaxf(hi.z, hi.w)));
    // A tagged record (value and tag in one single-copy-atomic store), polled directly by TOPK.
    st_rec64(score_rec(p, request * kRows + row, begin + j), __float_as_uint(s), tag);
  }
}

// ---- CP4 (the context-parallel indexer mode): SCORE of this rank's local pages for all four index
// heads ----------- A local page i (the request's page p = 4 i + rank) is scored against the four
// index heads' queries of the request (the QI all-gather): B = 32 rows, row 8 head + t = query row
// t of index head `head`, so D[token][8 head + t] = qi_head[t] . QMUL4(ki): kind::f8f6f4, M = 128
// tokens, N = 32, K = 4 x 32, FP32 accumulation in tensor memory (the two-request instance's SCORE
// arithmetic). The consumer warps dequantize every item into tensor memory (A, three item buffers)
// as soon as its KI pages land, independent of QI (up to three items before the QI wait); producer
// warp 9 issues the MMAs once the B tile is staged; the warps read D back two items behind (two D
// buffers).
namespace tc {
__device__ __forceinline__ void alloc(uint32_t dst_smem, uint32_t cols) {
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(dst_smem),
               "r"(cols)
               : "memory");
}
__device__ __forceinline__ void relinquish() {
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ void dealloc(uint32_t taddr, uint32_t cols) {
  asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(taddr), "r"(cols)
               : "memory");
}
__device__ __forceinline__ void fence_before() {
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}
__device__ __forceinline__ void fence_after() {
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}
__device__ __forceinline__ void wait_st() {
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
}
// 16 consecutive 32-bit columns of this warp's 32 lanes.
__device__ __forceinline__ void st16(uint32_t taddr, const uint32_t (&v)[16]) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, "
               "%10, %11, %12, %13, %14, "
               "%15, %16};" ::"r"(taddr),
               "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]), "r"(v[6]),
               "r"(v[7]), "r"(v[8]), "r"(v[9]), "r"(v[10]), "r"(v[11]), "r"(v[12]), "r"(v[13]),
               "r"(v[14]), "r"(v[15])
               : "memory");
}
// D (+)= A . B, A in tensor memory, B by shared-memory descriptor, issued by a converged warp: one
// elected lane issues the MMA / commit (warp-uniform operands, no per-instruction serialization
// loop).
__device__ __forceinline__ void mma_f8_warp(uint32_t d_tmem, uint32_t a_tmem, uint64_t b_desc,
                                            uint32_t idesc, uint32_t accumulate) {
  asm volatile(
      "{\n\t.reg .pred p, e;\n\tsetp.ne.b32 p, %4, 0;\n\telect.sync _|e, 0xffffffff;\n\t"
      "@e tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [%1], %2, %3, {%5, %5, %5, %5}, p;\n\t}" ::
          "r"(d_tmem),
      "r"(a_tmem), "l"(b_desc), "r"(idesc), "r"(accumulate), "r"(0u)
      : "memory");
}
// The mbarrier tracks the completion of every prior tcgen05.mma of the issuing thread.
__device__ __forceinline__ void commit_warp(uint32_t bar) {
  asm volatile(
      "{\n\t.reg .pred e;\n\telect.sync _|e, 0xffffffff;\n\t"
      "@e tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n\t}" ::"r"(
          bar)
      : "memory");
}
// 16x256b.x2: v[16 j + 8 s + R], R = register of the fragment (lane l: token 16 s + l / 4 + 8 ((R
// >> 1) & 1), column 2 (l % 4) + (R & 1) + 8 (R >> 2)), then the wait (in one statement: no use of
// the destination registers can be scheduled before the loads complete).
__device__ __forceinline__ void ld3x2x16x256(uint32_t taddr, float (&v)[48]) {
  uint32_t r[48];
  asm volatile(
      "tcgen05.ld.sync.aligned.16x256b.x2.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%48];\n\t"
      "tcgen05.ld.sync.aligned.16x256b.x2.b32 {%8, %9, %10, %11, %12, %13, %14, %15}, [%49];\n\t"
      "tcgen05.ld.sync.aligned.16x256b.x2.b32 {%16, %17, %18, %19, %20, %21, %22, %23}, [%50];\n\t"
      "tcgen05.ld.sync.aligned.16x256b.x2.b32 {%24, %25, %26, %27, %28, %29, %30, %31}, [%51];\n\t"
      "tcgen05.ld.sync.aligned.16x256b.x2.b32 {%32, %33, %34, %35, %36, %37, %38, %39}, [%52];\n\t"
      "tcgen05.ld.sync.aligned.16x256b.x2.b32 {%40, %41, %42, %43, %44, %45, %46, %47}, [%53];\n\t"
      "tcgen05.wait::ld.sync.aligned;"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]),
        "=r"(r[7]), "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]),
        "=r"(r[14]), "=r"(r[15]), "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]), "=r"(r[20]),
        "=r"(r[21]), "=r"(r[22]), "=r"(r[23]), "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]),
        "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31]), "=r"(r[32]), "=r"(r[33]), "=r"(r[34]),
        "=r"(r[35]), "=r"(r[36]), "=r"(r[37]), "=r"(r[38]), "=r"(r[39]), "=r"(r[40]), "=r"(r[41]),
        "=r"(r[42]), "=r"(r[43]), "=r"(r[44]), "=r"(r[45]), "=r"(r[46]), "=r"(r[47])
      : "r"(taddr), "r"(taddr + (16u << 16)), "r"(taddr + 32u), "r"(taddr + 32u + (16u << 16)),
        "r"(taddr + 64u), "r"(taddr + 64u + (16u << 16))
      : "memory");
#pragma unroll
  for (int i = 0; i < 48; ++i)
    v[i] = __uint_as_float(r[i]);
}
} // namespace tc

constexpr int kCpBufs = 3; // A item buffers (D: two buffers)
constexpr uint32_t kCpTmemCols = 512;
// A of item buffer b, page j at columns 96 b + 32 j (32 columns = 128 E4M3 dims); D of item it,
// page j at 288 + 96 (it & 1) + 32 j (32 FP32 columns: 8 head + query row).
__host__ __device__ constexpr uint32_t cp_a_col(int buf) { return uint32_t(buf) * 96u; }
__host__ __device__ constexpr uint32_t cp_d_col(int it) { return 288u + uint32_t(it & 1) * 96u; }
static_assert(cp_d_col(1) + 96u <= kCpTmemCols,
              "the CP4 SCORE buffers fit the tensor memory allocation");
// kind::f8f6f4: D F32 (bits 4-5 = 1), A / B E4M3 (0), both K-major, N = 32 (bits 17-22: N >> 3), M
// = 128 (bits 24-28).
constexpr uint32_t kCpIdesc = (1u << 4) | ((32u >> 3) << 17) | ((128u >> 4) << 24);
// K-major 128B-swizzled B tile at smem_addr (1024-byte aligned pattern): LBO unused (1), SBO = 1024
// (next 8 rows), version 1 (bit 46), swizzle mode 2 = 128B (bits 61-63).
__device__ __forceinline__ uint64_t b_desc(uint32_t smem_addr) {
  return uint64_t((smem_addr & 0x3FFFFu) >> 4) | (uint64_t(1) << 16) | (uint64_t(1024 >> 4) << 32) |
         (uint64_t(1) << 46) | (uint64_t(2) << 61);
}
// Named barriers of the CP4 SCORE (consumers + MMA issuer warp 9): 10 = tensor memory allocated and
// item barriers initialized (the issuer arrives), 12 = the B tile staged (the consumers arrive), 11
// = every item read back (the consumers arrive; the issuer then frees the tensor memory).
constexpr int kCpBarThreads = kConsumerThreads + 32;
__device__ __forceinline__ void cp_bar_arrive(int id) {
  asm volatile("bar.arrive %0, %1;" ::"r"(id), "n"(kCpBarThreads) : "memory");
}
__device__ __forceinline__ void cp_bar_sync(int id) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "n"(kCpBarThreads) : "memory");
}
constexpr int kCpBarStart = 10, kCpBarEnd = 11, kCpBarTile = 12;

// Partial page maxima: f32 [local page][4 lane quarters][32 columns] + 4 pad floats (the fold's
// page-major reads stay conflict-free, bank 4 page + column); then the B tile (32 rows x 128 B,
// 128B swizzle).
constexpr uint32_t kCpPartialPage = 4 * 32 + 4;
constexpr int kCpMaxPagesPerCta = 16;
static_assert(kBatch == 1, "the CP4 SCORE of this instance serves one request");
static_assert((kMaxPages / kWorld + kScoreCtas - 1) / kScoreCtas <= kCpMaxPagesPerCta,
              "a CP4 SCORE range holds at most kCpMaxPagesPerCta local pages");
constexpr uint32_t kCpTile = (kCpMaxPagesPerCta * kCpPartialPage * 4 + 1023) / 1024 * 1024;
constexpr uint32_t kCpTileBytes = 4096;
static_assert(kCpTile + kCpTileBytes <= kScratchBytes,
              "the CP4 B tile fits the scratch after the partials");

// One index head's QI B fragments of this lane from the QI all-gather records in this rank's
// peer-exchange region (lane: row t = lane / 4, records m = 4 kc + lane % 4, as poll_query_frag),
// polled with all four loads in flight until each carries this call's epoch (warp-uniform rounds).
template <bool kDiag>
__device__ __forceinline__ void cp4_poll_qi(const Params &p, const Deadline<kDiag> &dl, uint64_t e,
                                            int head, int lane, uint2 (&f)[4]) {
  const uint8_t *qi = cp4::payload(p, p.tp_rank) + cp4::kQi + (e & 1ull) * cp4::kQiGen +
                      ((size_t(head) * kTokens + (lane >> 2)) * (kHeadDim / 8) + (lane & 3)) * 16;
  uint32_t pending = 0xfu;
  while (true) {
    uint4 r[4];
#pragma unroll
    for (int kc = 0; kc < 4; ++kc)
      if (pending & (1u << kc))
        r[kc] = cp4::ld_ll(qi + kc * 4 * 16);
#pragma unroll
    for (int kc = 0; kc < 4; ++kc)
      if ((pending & (1u << kc)) && cp4::ll_ok(r[kc], e)) {
        f[kc] = make_uint2(r[kc].x, r[kc].y);
        pending &= ~(1u << kc);
      }
    if (__all_sync(0xffffffffu, pending == 0u))
      break;
    dl.check(p, 0xC10u + uint32_t(head), pending, e);
  }
}

// QMUL4 of this thread's slice of every page of an item (token 32 (warp % 4) + lane, dims 64 (warp
// / 4) .. + 63) into the A columns of tensor memory. dequant_load reads every page's data and
// scales into registers (the caller then hands the slot back to the producer at once),
// dequant_store_all converts and stores them (pages past the item's count: stale slot bytes, never
// read by its MMAs nor stored by its readout).
struct ItemRegs {
  uint4 c0[kKiPagesPerItem], c1[kKiPagesPerItem];
  uint32_t sc[kKiPagesPerItem];
};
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
__device__ __forceinline__ void dequant_store_all(const ItemRegs &r, uint32_t a_tmem) {
  uint32_t o[kKiPagesPerItem][16];
#pragma unroll
  for (int j = 0; j < kKiPagesPerItem; ++j) {
    const uint32_t w[8] = {r.c0[j].x, r.c0[j].y, r.c0[j].z, r.c0[j].w,
                           r.c1[j].x, r.c1[j].y, r.c1[j].z, r.c1[j].w};
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const uint32_t s =
          __byte_perm(r.sc[j], 0, g * 0x1111); // the scale of dims 64 h + 16 g .. + 15
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const uint32_t word = w[2 * g + (k >> 1)];
        o[j][4 * g + k] = qmul4(uint16_t((k & 1) ? (word >> 16) : word), s);
      }
    }
  }
#pragma unroll
  for (int j = 0; j < kKiPagesPerItem; ++j)
    tc::st16(a_tmem + uint32_t(32 * j), o[j]);
}

// The MMAs of one CP4 item (the converged issuer warp): pages 0..pages-1 of A buffer buf against
// the 32-row B tile into D at dcol, then the commit to bar.
__device__ __forceinline__ void issue_item_cp4(uint32_t tmem, int buf, uint32_t dcol, int pages,
                                               uint32_t tile, uint32_t bar) {
  tc::fence_after();
#pragma unroll
  for (int j = 0; j < kKiPagesPerItem; ++j) {
    if (j < pages) {
#pragma unroll
      for (int s = 0; s < 4; ++s)
        tc::mma_f8_warp(tmem + dcol + uint32_t(32 * j),
                        tmem + cp_a_col(buf) + uint32_t(32 * j + 8 * s),
                        b_desc(tile + uint32_t(32 * s)), kCpIdesc, s > 0 ? 1u : 0u);
    }
  }
  tc::commit_warp(bar);
}

// A CP4 item: local pages first .. first + pages - 1, CTA-local index `local` of the first; its D
// buffer column and the parity of its completion barrier.
struct CpItem {
  int first, local, pages, it;
};
// Read back one CP4 item once its MMAs completed: this warp's columns 16 h .. 16 h + 15 (index
// heads 2 h, 2 h + 1, query rows 0..7) of every page for its 32 tokens, the causal mask, the
// maximum over the tokens (exact; NaNs ignored as by fmaxf) and the stores of each page's sixteen
// maxima to partial[local page][lane quarter][column].
template <bool kDiag>
__device__ __forceinline__ void
readout_item_cp4(const Params &p, const Deadline<kDiag> &dl, uint8_t *scratch, uint32_t tmem_lanes,
                 const CpItem &it, uint32_t d_full, int kv, int rank, int warp, int lane) {
  mbar_wait<kDiag>(p, dl, 0x940u, d_full + uint32_t(it.it % kCpBufs) * 8u,
                   uint32_t((it.it / kCpBufs) & 1));
  tc::fence_after();
  const int q = warp & 3, h = warp >> 2;
  // 16x256b fragments: each lane holds 4 tokens x 4 columns per page, so the token maximum is 3
  // in-lane maxima per column plus a reduction over the 8 lanes of equal lane % 4 (12 shuffles per
  // item instead of 48 warp reductions).
  float v[48]; // v[16 j + 8 s + R]: see ld3x2x16x256
  tc::ld3x2x16x256(tmem_lanes + cp_d_col(it.it) + uint32_t(16 * h), v);
  const int mask_page = new_row_page(kv);
  if (4 * (it.first + kKiPagesPerItem - 1) + rank >= mask_page) {
#pragma unroll
    for (int j = 0; j < kKiPagesPerItem; ++j) {
      const int lp = 4 * (it.first + j) + rank;
      if (lp >= mask_page) {
        const int token0 = lp * kPage + 32 * q + (lane >> 2);
#pragma unroll
        for (int s = 0; s < 2; ++s)
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            const int token = token0 + 16 * s + 8 * ((r >> 1) & 1);
            const int row = 2 * (lane & 3) +
                            (r & 1); // column 16 h + 2 (lane % 4) + (r & 1) + 8 (r >> 2): row c & 7
            if (token > kv - kRows + row)
              v[16 * j + 8 * s + r] = -1.0e30f;
          }
      }
    }
  }
  // a[4 j + cc]: page j, column 16 h + 2 (lane % 4) + (cc & 1) + 8 (cc >> 1), the maximum over this
  // lane's 4 tokens.
  float a[12];
#pragma unroll
  for (int j = 0; j < kKiPagesPerItem; ++j)
#pragma unroll
    for (int cc = 0; cc < 4; ++cc) {
      const int r = (cc & 1) | ((cc >> 1) << 2);
      a[4 * j + cc] = fmaxf(fmaxf(v[16 * j + r], v[16 * j + r + 2]),
                            fmaxf(v[16 * j + 8 + r], v[16 * j + 8 + r + 2]));
    }
  // The maximum over the 8 lanes of equal lane % 4 (lane bits 2..4), scattered: after the xor-16
  // and xor-8 steps a lane keeps values 6 b4 + 3 b3 .. + 2 of its lane % 4 group, the xor-4 step
  // completes them (exact: max is order-free).
  const bool b4 = (lane & 16) != 0, b3 = (lane & 8) != 0;
  float b[6];
#pragma unroll
  for (int k = 0; k < 6; ++k) {
    const float send = b4 ? a[k] : a[k + 6];
    const float keep = b4 ? a[k + 6] : a[k];
    b[k] = fmaxf(keep, __shfl_xor_sync(0xffffffffu, send, 16));
  }
  float c[3];
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    const float send = b3 ? b[k] : b[k + 3];
    const float keep = b3 ? b[k + 3] : b[k];
    c[k] = fmaxf(keep, __shfl_xor_sync(0xffffffffu, send, 8));
  }
#pragma unroll
  for (int k = 0; k < 3; ++k)
    c[k] = fmaxf(c[k], __shfl_xor_sync(0xffffffffu, c[k], 4));
  if ((lane & 4) == 0) {
    float *partial = reinterpret_cast<float *>(scratch + kPartial) + it.local * kCpPartialPage +
                     q * 32 + 16 * h + 2 * (lane & 3);
    const int i0 = 6 * int(b4) + 3 * int(b3);
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const int i = i0 + k, j = i >> 2, cc = i & 3;
      if (j < it.pages)
        partial[j * kCpPartialPage + (cc & 1) + 8 * (cc >> 1)] = c[k];
    }
  }
}

// The four heads' QI into the B tile (consumer warps 0..3: warp h stages rows 8 h .. 8 h + 7; row 8
// h + t at 128 (8 h + t), 16-byte chunk c at (c ^ t)), then the cross-proxy fence and the arrival
// on barrier 12 (every consumer warp).
template <bool kDiag>
__device__ __forceinline__ void cp4_stage_tile(const Params &p, const Deadline<kDiag> &dl,
                                               uint8_t *scratch, uint64_t e, int warp, int lane) {
  if (warp < kWorld) {
    uint2 q[4];
    cp4_poll_qi<kDiag>(p, dl, e, warp, lane, q);
    const int t = lane >> 2;
    const uint32_t row = smem_u32(scratch + kCpTile) + uint32_t(8 * warp + t) * 128u;
#pragma unroll
    for (int kc = 0; kc < 4; ++kc) {
      const int m = 4 * kc + (lane & 3);
      const uint32_t a = row + (uint32_t((m >> 1) ^ t) << 4) + uint32_t(m & 1) * 8u;
      asm volatile("st.shared.v2.u32 [%0], {%1, %2};" ::"r"(a), "r"(q[kc].x), "r"(q[kc].y)
                   : "memory");
    }
    fence_proxy_async_shared();
  }
  cp_bar_arrive(kCpBarTile);
}

// CP4 SCORE consumers (all 256 threads; calls with ctl.cp4): every item of this CTA's local range
// dequantized into tensor memory (item it: A buffer it % 3) and handed to the issuer (a_full); the
// B tile staged after the third item (or the last, for fewer items), before the first readout: the
// dequantization of up to three items never waits for QI. Item it - 2 is read back before this warp
// arrives on a_full of item it (its MMAs reuse that D buffer). Then the fold: page score = max over
// the four lane quarters, each pair of local pages' scores sent to the head's owner.
template <bool kDiag>
__device__ __forceinline__ void score_cp4(const Params &p, const Deadline<kDiag> &dl,
                                          const Ring &ring, const ScoreWork &sw, uint8_t *scratch,
                                          uint32_t tmem_slot, uint32_t a_full, uint32_t d_full,
                                          int kv, uint32_t i_score, uint64_t e, int tid) {
  const int warp = tid >> 5, lane = tid & 31, rank = p.tp_rank, h = warp >> 2;
  cp_bar_sync(
      kCpBarStart); // the issuer allocated the tensor memory and initialized the item barriers
  tc::fence_after();
  const uint32_t tmem_lanes = lds_u32(tmem_slot) + (uint32_t(32 * (warp & 3)) << 16);
  const ScoreSeg g = sw.seg[0];
  const int items = (g.end - g.begin + kKiPagesPerItem - 1) / kKiPagesPerItem;
  const int stage_at = min(kCpBufs - 1, items - 1);
  // items + 2 rounds with one readout site (item it - 2 in round it; rounds < items also dequantize
  // item it): one copy of the readout code. Per item: dequantize it, stage the B tile once, read
  // back it - 2, arrive on a_full of it.
#pragma unroll 1
  for (int it = 0; it < items + 2; ++it) {
    if (it < items) {
      const uint32_t slot = ring_acquire<kDiag>(p, dl, ring, i_score + uint32_t(it));
      ItemRegs regs;
      dequant_load(slot, regs, warp, lane);
      ring_release(ring, i_score + uint32_t(it),
                   lane); // the item is in registers: the producer may refill the slot
      dequant_store_all(regs, tmem_lanes + cp_a_col(it % kCpBufs) + uint32_t(16 * h));
      if (it == stage_at)
        cp4_stage_tile<kDiag>(p, dl, scratch, e, warp, lane);
    }
    if (it >= 2) {
      const int r = it - 2, first = g.begin + r * kKiPagesPerItem;
      readout_item_cp4<kDiag>(
          p, dl, scratch, tmem_lanes,
          CpItem{first, g.local + r * kKiPagesPerItem, min(kKiPagesPerItem, g.end - first), r},
          d_full, kv, rank, warp, lane);
    }
    if (it < items) {
      tc::wait_st();
      tc::fence_before();
      __syncwarp();
      if (lane == 0)
        mbar_arrive(a_full + uint32_t(it % kCpBufs) * 8u);
    }
  }
  tc::fence_before();
  cp_bar_arrive(kCpBarEnd); // every item read back: the issuer frees the tensor memory
  consumer_sync();
  // Each (head, row) score of a pair of local pages (2 m, 2 m + 1; the range starts at an even
  // page) as one LL record into the head owner's region (own head: this rank's); the owner selects
  // over every page.
  const float *partial =
      reinterpret_cast<const float *>(scratch + kPartial) + g.local * kCpPartialPage;
  const int count = g.end - g.begin, pairs = (count + 1) >> 1;
  const uint64_t gen = (e & 1ull) * cp4::kScoresGen;
  for (int idx = tid; idx < pairs * 32; idx += kConsumerThreads) {
    // col = 8 head + row; consecutive threads: consecutive records
    const int m = idx % pairs, col = idx / pairs;
    // lane quarters 0..3 at v[0], v[32], v[64], v[96]
    const float *v = partial + (2 * m) * kCpPartialPage + col;
    const float s0 = fmaxf(fmaxf(v[0], v[32]), fmaxf(v[64], v[96]));
    float s1 = 0.f; // (a range's odd last page: never ranked by the owner)
    if (2 * m + 1 < count) {
      const float *w = v + kCpPartialPage;
      s1 = fmaxf(fmaxf(w[0], w[32]), fmaxf(w[64], w[96]));
    }
    cp4::st_ll(cp4::payload(p, col >> 3) + cp4::kScores + gen +
                   ((uint64_t(rank) * kTokens + uint64_t(col & 7)) * cp4::kScorePairs +
                    uint64_t((g.begin >> 1) + m)) *
                       16,
               __float_as_uint(s0), __float_as_uint(s1), e);
  }
  consumer_sync();
}

// CP4 MMA issuer (producer warp 9, every lane, calls with ctl.cp4 and SCORE items): the item
// barriers and the tensor memory (barrier 10), the B tile (barrier 12), then the MMAs of every item
// once its A buffer is complete (a_full), each committed to d_full; after the consumers' last
// readout (barrier 11) it frees the tensor memory.
template <bool kDiag>
__device__ __forceinline__ void
score_issuer_cp4(const Params &p, const Deadline<kDiag> &dl, const ScoreWork &sw, uint8_t *scratch,
                 uint32_t tmem_slot, uint32_t a_full, uint32_t d_full, int lane) {
  if (lane == 0) {
    for (int b = 0; b < kCpBufs; ++b) {
      mbar_init(a_full + uint32_t(b) * 8u, kConsumerWarps);
      mbar_init(d_full + uint32_t(b) * 8u, 1);
    }
    mbar_fence_init();
  }
  __syncwarp();
  tc::alloc(tmem_slot, kCpTmemCols);
  tc::relinquish();
  tc::fence_before();
  __syncwarp();
  cp_bar_arrive(kCpBarStart);
  const int span = __shfl_sync(0xffffffffu, sw.seg[0].end - sw.seg[0].begin, 0);
  const int items = (span + kKiPagesPerItem - 1) / kKiPagesPerItem;
  cp_bar_sync(kCpBarTile); // the B tile is staged (fenced for the async proxy)
  tc::fence_after();
  const uint32_t tmem = lds_u32(tmem_slot), tile = smem_u32(scratch + kCpTile);
  for (int it = 0; it < items; ++it) {
    mbar_wait<kDiag>(p, dl, 0x980u, a_full + uint32_t(it % kCpBufs) * 8u,
                     uint32_t((it / kCpBufs) & 1));
    __syncwarp();
    issue_item_cp4(tmem, it % kCpBufs, cp_d_col(it),
                   min(kKiPagesPerItem, span - it * kKiPagesPerItem), tile,
                   d_full + uint32_t(it % kCpBufs) * 8u);
  }
  __syncwarp();
  cp_bar_sync(kCpBarEnd);
  tc::fence_after();
  tc::dealloc(tmem, kCpTmemCols);
}

// ---- TOPK ---------------------------------------------------------------------------
// Record per (row, slot): {logical page, physical page, valid tokens, epoch tag}.
__device__ __forceinline__ uint8_t *topk_record(const Params &p, int row, int slot) {
  return p.arena + arena::kTopkRec + (size_t(row) * kTopK + slot) * 16;
}
// row: physical row of the request (0..7); kv: that request's length.
__device__ __forceinline__ int valid_tokens(int kv, int row, int logical) {
  const int last = kv - kRows + row; // position of this row
  const int local = last / kPage;
  return logical == local ? last + 1 - local * kPage : kPage;
}

// The row's page table staged in shared memory for the post-selection lookups: one bulk copy
// (thread 0; completion on mbarrier `bar`, phase 0 of this call) for its 16-byte-aligned body,
// plain loads for the at most three unaligned entries at either end (CTA-visible after the
// selection's barriers). Entry j lands at base[j]; the body starts 16-byte aligned (a misaligned
// table may run 12 bytes past the slot, into the next ring slot, which a TOPK CTA no longer uses).
// Replaces up to kMaxPages four-byte cp.async copies per row.
__device__ __forceinline__ int *stage_table_bulk(uint8_t *dst_slot, const int *table, int visible,
                                                 uint32_t bar, int tid) {
  const uint32_t mis = uint32_t(reinterpret_cast<uintptr_t>(table) & 15u);
  const int h =
      min(int(((16u - mis) & 15u) >> 2), visible); // entries before the first 16-byte boundary
  const int body = (visible - h) & ~3;             // entries in whole 16-byte chunks
  const int rest = visible - h - body;             // 0..3 trailing entries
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

// All 256 consumer threads call; the selection (topk::select) synchronizes them on named barrier 1
// and polls the score records until they carry this call's tag. row: global row; r: its row in the
// request.
__device__ __forceinline__ void topk_row(const Params &p, uint8_t *scratch, const int *kv_table,
                                         uint32_t table_bar, int row, int r, int kv, uint32_t tag,
                                         int tid) {
  auto &rt = *reinterpret_cast<topk::Scratch *>(scratch + kTopkScratch);
  static_assert(kTopkScratch + sizeof(topk::Scratch) <= kScratchBytes, "TopK scratch fits");
  const int visible = visible_pages(kv, r);
  int page = -1, pos = 0;
  topk::select(score_rec(p, row, 0), tag, true, visible, rt, page, pos);
  // Thread t < 16 writes its own entry (position pos, logical page `page`): no barrier after the
  // selection. The staged table's end entries are CTA-visible (written before the barrier that
  // precedes the selection).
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

// ---- CP4: the owner's selection over every history page ------------------------------------
// Value i (i < 8 K) of thread t: source rank src = i / (2 K), its pair m = t + 256 k (k = (i / 2) %
// K), local page 2 m + (i & 1), page p = 4 (2 m + (i & 1)) + src. Records of row `row` at recs +
// (src kTokens kScorePairs + m) 16.
template <int K> __device__ __forceinline__ int owner_page(int tid, int i) {
  const int src = i / (2 * K), k = (i / 2) % K;
  return kWorld * (2 * (tid + kConsumerThreads * k) + (i & 1)) + src;
}
// The exact top 15 (ordered FP32 score, then lower page) of pages 0 .. n - 1 into s.selected: the
// threshold pass of select_threshold_big over the four sources' polled LL records (T = the smallest
// over the warps of the warp's second-largest lane maximum: every lane holds ranked pages, n > 4 *
// 2 * 255 + 3); the pages >= T are compacted (exact keys) and ranked by counting the larger keys;
// more than kMaxCandidates candidates take an exact fallback (15 rounds of the block maximum below
// the previous round's). All 256 consumer threads call.
template <int K, bool kDiag>
__device__ __noinline__ void cp4_owner_select(const Params &p, const Deadline<kDiag> dl,
                                              const uint8_t *recs, uint64_t e, int n,
                                              topk::Scratch &s) {
  constexpr int W = 8 * K, R = 4 * K;
  const int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  if (tid == 0)
    s.count[0] = 0u; // compaction counter (read only after the first barrier)
  uint4 rec[R];
  // Record j = src K + k is polled when its first page is a ranked page (n > 4 (2 m) + src).
  auto ranked = [&](int i) { return owner_page<K>(tid, i) < n; };
  auto at = [&](int j) {
    const int src = j / K, k = j % K;
    return recs +
           (uint64_t(src) * kTokens * cp4::kScorePairs + uint64_t(tid + kConsumerThreads * k)) * 16;
  };
  uint32_t pending = 0u;
#pragma unroll
  for (int j = 0; j < R; ++j) {
    rec[j] = make_uint4(0u, 0u, uint32_t(e), uint32_t(e >> 32));
    if (ranked(2 * j)) {
      rec[j] = cp4::ld_ll(at(j));
      pending |= 1u << j;
    }
  }
  while (true) { // warp-uniform rounds
#pragma unroll
    for (int j = 0; j < R; ++j)
      if ((pending & (1u << j)) && cp4::ll_ok(rec[j], e))
        pending &= ~(1u << j);
    if (!__any_sync(0xffffffffu, pending != 0u))
      break;
    dl.check(p, 0xC40u, pending, e);
#pragma unroll
    for (int j = 0; j < R; ++j)
      if (pending & (1u << j))
        rec[j] = cp4::ld_ll(at(j));
  }
  uint32_t o[W];
  uint32_t m = 0u;
#pragma unroll
  for (int i = 0; i < W; ++i) {
    o[i] = ranked(i)
               ? topk::rt::ordered_score(__uint_as_float((i & 1) ? rec[i >> 1].y : rec[i >> 1].x))
               : 0u;
    m = max(m, o[i]);
  }
  const uint32_t first = __reduce_max_sync(0xffffffffu, m);
  const uint32_t tied = __ballot_sync(0xffffffffu, m == first);
  const uint32_t second =
      __popc(tied) >= 2 ? first : __reduce_max_sync(0xffffffffu, m != first ? m : 0u);
  if (lane == 0)
    s.lo[warp] = second;
  consumer_sync();
  uint32_t threshold = 0xffffffffu;
#pragma unroll
  for (int w = 0; w < kConsumerWarps; ++w)
    threshold = min(threshold, s.lo[w]);
  int c = 0;
#pragma unroll
  for (int i = 0; i < W; ++i)
    c += (ranked(i) && o[i] >= threshold) ? 1 : 0;
  int pos = c ? int(atomicAdd(&s.count[0], uint32_t(c))) : 0;
  if (pos + c <= topk::kMaxCandidates) {
#pragma unroll
    for (int i = 0; i < W; ++i) {
      if (ranked(i) && o[i] >= threshold) {
        s.exact[pos] = (uint64_t(o[i]) << 32) | uint64_t(~uint32_t(owner_page<K>(tid, i)));
        ++pos;
      }
    }
  }
  consumer_sync();
  const int total = int(s.count[0]);
  if (total > topk::kMaxCandidates) {
    // Exact fallback (heavily tied scores): 15 rounds of the block maximum below the previous
    // round's key.
    uint64_t prev = ~0ull;
    uint64_t *best = reinterpret_cast<uint64_t *>(&s.cand[0][0]);
#pragma unroll 1
    for (int round = 0; round < kTopK - 1; ++round) {
      uint64_t b = 0ull;
#pragma unroll
      for (int i = 0; i < W; ++i) {
        const uint64_t key = (uint64_t(o[i]) << 32) | uint64_t(~uint32_t(owner_page<K>(tid, i)));
        if (ranked(i) && key < prev && key > b)
          b = key;
      }
#pragma unroll
      for (int d = 16; d > 0; d >>= 1) {
        const uint64_t x = __shfl_xor_sync(0xffffffffu, b, d);
        b = x > b ? x : b;
      }
      if (lane == 0)
        best[warp] = b;
      consumer_sync();
      b = 0ull;
#pragma unroll
      for (int w = 0; w < kConsumerWarps; ++w)
        b = best[w] > b ? best[w] : b;
      if (tid == 0)
        s.selected[round] = int(~uint32_t(b));
      prev = b;
      consumer_sync();
    }
    return;
  }
  if (total <= kConsumerThreads / 4) {
    const int t = tid >> 2, q = tid & 3;
    const uint64_t key = t < total ? s.exact[t] : 0ull;
    int rank = 0;
#pragma unroll 4
    for (int j = q; j < total; j += 4)
      rank += s.exact[j] > key ? 1 : 0;
    rank += __shfl_xor_sync(0xffffffffu, rank, 1);
    rank += __shfl_xor_sync(0xffffffffu, rank, 2);
    if (t < total && q == 0 && rank < kTopK - 1)
      s.selected[rank] = int(~uint32_t(key));
  } else if (total <= kConsumerThreads / 2) {
    const int t = tid >> 1, q = tid & 1;
    const uint64_t key = t < total ? s.exact[t] : 0ull;
    int rank = 0;
#pragma unroll 4
    for (int j = q; j < total; j += 2)
      rank += s.exact[j] > key ? 1 : 0;
    rank += __shfl_xor_sync(0xffffffffu, rank, 1);
    if (t < total && q == 0 && rank < kTopK - 1)
      s.selected[rank] = int(~uint32_t(key));
  } else {
    for (int t = tid; t < total; t += kConsumerThreads) {
      const uint64_t key = s.exact[t];
      int rank = 0;
#pragma unroll 4
      for (int j = 0; j < total; ++j)
        rank += s.exact[j] > key ? 1 : 0;
      if (rank < kTopK - 1)
        s.selected[rank] = int(~uint32_t(key));
    }
  }
  consumer_sync();
}

// The owner's selection in CP4 calls (TOPK CTA of `row`; this rank owns index head tp_rank) over
// every history page of the row from the four ranks' page scores of this head in this rank's region
// (cp4_owner_select): the exact top 15 in the frozen key order plus the local page, ascending; then
// the same outputs as topk_row. All 256 consumer threads call.
template <bool kDiag>
__device__ __noinline__ void
cp4_owner_row(const Params &p, const Deadline<kDiag> dl, uint8_t *scratch, const int *kv_table,
              uint32_t table_bar, int row, int r, int kv, uint32_t tag, uint64_t e,
              const uint8_t *own, uint8_t *arena, int *kv_block_indexes) {
  const int tid = int(threadIdx.x);
  auto &s = *reinterpret_cast<topk::Scratch *>(scratch + kTopkScratch);
  const int visible = visible_pages(kv, r);
  int page = -1, pos = tid;
  if (visible > kTopK) {
    const int n = visible - 1;
    const uint8_t *recs =
        own + cp4::kScores + (e & 1ull) * cp4::kScoresGen + uint64_t(row) * cp4::kScorePairs * 16;
    // Pairs per thread and source: source 0 has the most local pages, (n + 3) / 4 (n <= 8191, so at
    // most four pairs per thread and source; n >= kCp4MinPages - 1, so every thread holds ranked
    // pages of every source).
    static_assert(cp4::kScorePairs <= 4 * kConsumerThreads &&
                      kMaxPages - 1 <= 8 * cp4::kScorePairs &&
                      kCp4MinPages - 1 > kWorld * 2 * (kConsumerThreads - 1) + kWorld - 1,
                  "CP4: one, two or four pairs per thread and source, every thread with ranked "
                  "pages");
    const int pairs = ((n + 3) / 4 + 1) / 2;
    if (pairs <= kConsumerThreads)
      cp4_owner_select<1, kDiag>(p, dl, recs, e, n, s);
    else if (pairs <= 2 * kConsumerThreads)
      cp4_owner_select<2, kDiag>(p, dl, recs, e, n, s);
    else
      cp4_owner_select<4, kDiag>(p, dl, recs, e, n, s);
    if (tid < kTopK) {
      // Ascending order of the 15 selected pages and the local page n (as topk::select).
      page = tid < kTopK - 1 ? s.selected[tid] : n;
      pos = 0;
#pragma unroll
      for (int k = 0; k < kTopK - 1; ++k)
        pos += s.selected[k] < page ? 1 : 0;
      pos += n < page ? 1 : 0;
    }
  } else {
    page = tid < visible ? tid : -1;
  }
  if (tid < kTopK) {
    while (!mbar_try(table_bar, 0u)) {
    }
    const int logical = page;
    kv_block_indexes[row * kTopK + pos] = logical;
    const int physical = logical >= 0 ? kv_table[logical] : -1;
    st_rec(arena + arena::kTopkRec + (size_t(row) * kTopK + pos) * 16, uint32_t(logical),
           uint32_t(physical), uint32_t(logical >= 0 ? valid_tokens(kv, r, logical) : 0), tag);
  }
}

} // namespace mega_attention_b1_2::MEGA_ATTENTION_NS::score
