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

// QI / Q B fragments from the finishers' records: lane (row t = lane / 4, s = lane % 4) needs
// record (t, 4 kc + s) for kc = 0..3, polled until every record carries this call's tag. recs:
// records of 8 consecutive query rows (16 per row), e.g. QI or the Q heads 0..7 / 8..15 of one
// token. The B fragments of two record sets (e.g. the Q heads 0..7 and 8..15 of one token) polled
// in one loop: both sets' records are in flight together (one round trip when both are ready, not
// two).
template <bool kDiag>
__device__ __forceinline__ void
poll_query_frag2(const Params &p, const Deadline<kDiag> &dl, const uint8_t *recs0,
                 const uint8_t *recs1, uint32_t tag, int lane, uint2 (&f0)[4], uint2 (&f1)[4]) {
  uint32_t pending = 0xffu;
  while (__any_sync(0xffffffffu, pending != 0u)) { // warp-uniform rounds (no divergent spin)
    uint4 r[8];
#pragma unroll
    for (int k = 0; k < 8; ++k)
      if (pending & (1u << k))
        r[k] = ld_rec((k < 4 ? recs0 : recs1) +
                      (size_t(lane >> 2) * (kHeadDim / 8) + 4 * (k & 3) + (lane & 3)) * 16);
#pragma unroll
    for (int k = 0; k < 8; ++k)
      if ((pending & (1u << k)) && r[k].w == tag) {
        if (k < 4)
          f0[k & 3] = make_uint2(r[k].x, r[k].y);
        else
          f1[k & 3] = make_uint2(r[k].x, r[k].y);
        pending &= ~(1u << k);
      }
    if (pending) {
      dl.check(p, 0x10u, pending, tag);
    }
  }
}

// One record set's B fragments for a warp polling ahead of its use (the SCORE MMA issuer during
// PROJ): the whole warp leaves the loop together, and it sleeps briefly between rounds (no consumer
// waits on this warp while it polls).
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

// Tagged 8 B score record of (global row, request-local page).
__device__ __forceinline__ uint8_t *score_rec(const Params &p, int row, int page) {
  return p.arena + arena::kScoreRec + (size_t(row) * kMaxPages + page) * 8;
}

// ---- SCORE on the 5th-generation tensor core --------------------------------------------
// One KI page is D[token][row] = A[token][dim] . B[dim][row] with A = the QMUL4-dequantized E4M3
// page in tensor memory (lane = token, 4 dims per 32-bit column) and B = the E4M3 queries of the
// segment's request in shared memory (K-major, 128B swizzle; rows 8..15 zero): tcgen05.mma
// kind::f8f6f4, M = 128, N = 16, K = 4 x 32, FP32 accumulation in tensor memory. Consumer warp w
// dequantizes tokens 32 (w % 4) .. + 31 (its tensor memory lane quarter) x dims 64 (w / 4) .. + 63
// of every page of an item and reads back query rows 4 (w / 4) .. + 3. Three item buffers: item i
// is dequantized into buffer i % 3 (each warp then arrives on a_full[i % 3]), one thread of
// producer warp 9 issues its MMAs and commits them to d_full[i % 3], and the warps read item i back
// after dequantizing item i + 2. No CTA barrier per item.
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
// Columns c .. c + 3, c + s .. c + s + 3 and c + 2 s .. c + 2 s + 3 of this warp's 32 lanes, then
// the wait (in one statement: no use of the destination registers can be scheduled before the loads
// complete).
template <int kStride> __device__ __forceinline__ void ld3x4(uint32_t taddr, float (&v)[12]) {
  uint32_t r[12];
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x4.b32 {%0, %1, %2, %3}, [%12];\n\t"
               "tcgen05.ld.sync.aligned.32x32b.x4.b32 {%4, %5, %6, %7}, [%13];\n\t"
               "tcgen05.ld.sync.aligned.32x32b.x4.b32 {%8, %9, %10, %11}, [%14];\n\t"
               "tcgen05.wait::ld.sync.aligned;"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]),
                 "=r"(r[7]), "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11])
               : "r"(taddr), "r"(taddr + kStride), "r"(taddr + 2 * kStride)
               : "memory");
#pragma unroll
  for (int i = 0; i < 12; ++i)
    v[i] = __uint_as_float(r[i]);
}
// Pages j = 0..2 at taddr + 32 j, lane halves s = 0, 1 (lanes +16 s of this warp's quarter), 16
// columns each as 16x256b.x2: v[16 j + 8 s + R], R = register of the fragment (lane l: token 16 s +
// l / 4 + 8 ((R >> 1) & 1), column 2 (l % 4) + (R & 1) + 8 (R >> 2)), then the wait (one statement,
// as ld3x4).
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
// D (+)= A . B (A in tensor memory, B by shared-memory descriptor) and the commit that makes an
// mbarrier track the completion of every prior tcgen05.mma of the issuing thread, warp-issued:
// every lane of a converged warp executes them with warp-uniform operands; one elected lane issues
// the MMA / commit. (Issued from a single-lane branch instead, every instruction is wrapped in a
// serialization loop of about 45 cycles.)
__device__ __forceinline__ void mma_f8_warp(uint32_t d_tmem, uint32_t a_tmem, uint64_t b_desc,
                                            uint32_t idesc, uint32_t accumulate) {
  asm volatile(
      "{\n\t.reg .pred p, e;\n\tsetp.ne.b32 p, %4, 0;\n\telect.sync _|e, 0xffffffff;\n\t"
      "@e tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [%1], %2, %3, {%5, %5, %5, %5}, p;\n\t}" ::
          "r"(d_tmem),
      "r"(a_tmem), "l"(b_desc), "r"(idesc), "r"(accumulate), "r"(0u)
      : "memory");
}
// D (+)= A . B with both operands by shared-memory descriptor, warp-issued like mma_f8_warp.
__device__ __forceinline__ void mma_f8_ss_warp(uint32_t d_tmem, uint64_t a_desc, uint64_t b_desc,
                                               uint32_t idesc, uint32_t accumulate) {
  asm volatile("{\n\t.reg .pred p, e;\n\tsetp.ne.b32 p, %4, 0;\n\telect.sync _|e, 0xffffffff;\n\t"
               "@e tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, p;\n\t}" ::"r"(d_tmem),
               "l"(a_desc), "l"(b_desc), "r"(idesc), "r"(accumulate)
               : "memory");
}
__device__ __forceinline__ void commit_warp(uint32_t bar) {
  asm volatile(
      "{\n\t.reg .pred e;\n\telect.sync _|e, 0xffffffff;\n\t"
      "@e tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n\t}" ::"r"(
          bar)
      : "memory");
}
} // namespace tc

constexpr int kScoreBufs = 3;
constexpr uint32_t kTmemCols = 512;
// Buffer b: A of page j at columns 96 b + 32 j (32 columns = 128 E4M3 dims), D of page j at 288 +
// 48 b + 16 j.
__host__ __device__ constexpr uint32_t a_col(int buf) { return uint32_t(buf) * 96u; }
__host__ __device__ constexpr uint32_t d_col(int buf) { return 288u + uint32_t(buf) * 48u; }
static_assert(d_col(kScoreBufs - 1) + 48u <= kTmemCols,
              "SCORE item buffers fit the tensor memory allocation");
// Named barrier 10: the MMA issuer warp (9) initialized the item barriers and allocated the tensor
// memory (it arrives, the consumer warps wait). Named barrier 5: the consumers read back every item
// (they arrive, warp 9 waits and frees the tensor memory). One MMA issuer warp (9) takes part in
// both barriers.
constexpr int kScoreIssuers = 1;
__device__ __forceinline__ void score_start_arrive() {
  asm volatile("bar.arrive 10, %0;" ::"n"(kConsumerThreads + 32 * kScoreIssuers) : "memory");
}
__device__ __forceinline__ void score_start_sync() {
  asm volatile("bar.sync 10, %0;" ::"n"(kConsumerThreads + 32 * kScoreIssuers) : "memory");
}
// Named barrier 14: the consumer warps arrive at the start of SCORE (past PROJ: the QI tiles'
// scratch, which PROJ's activation staging overlaps, is free); the MMA issuer waits there before
// staging the QI tiles it polled ahead.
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
// kind::f8f6f4: D F32 (bits 4-5 = 1), A / B E4M3 (0), both K-major, N = 16 (bits 17-22: N >> 3), M
// = 128 (bits 24-28: M >> 4).
constexpr uint32_t kScoreIdesc = (1u << 4) | ((16u >> 3) << 17) | ((128u >> 4) << 24);
// K-major 128B-swizzled B tile at smem_addr (1024-byte aligned pattern): LBO unused (1), SBO = 1024
// (next 8 rows), version 1 (bit 46), swizzle mode 2 = 128B (bits 61-63).
__device__ __forceinline__ uint64_t b_desc(uint32_t smem_addr) {
  return uint64_t((smem_addr & 0x3FFFFu) >> 4) | (uint64_t(1) << 16) | (uint64_t(1024 >> 4) << 32) |
         (uint64_t(1) << 46) | (uint64_t(2) << 61);
}

// Partial page maxima: f32 [local page][4 lane quarters][8 rows] (SCORE), then TopK scratch.
constexpr uint32_t kTcPartialPage = kRows * 4; // floats per local page
static_assert(kMaxScorePagesPerCta * kTcPartialPage * 4 <= kScratchBytes,
              "SCORE partials fit the scratch");
// B tiles (E4M3 queries, 16 rows x 128 B, 128B swizzle), one per segment, 1024-byte aligned after
// the partials.
constexpr uint32_t kQiTile = (kMaxScorePagesPerCta * kTcPartialPage * 4 + 1023) / 1024 * 1024;
constexpr uint32_t kQiTileBytes = 2048;
static_assert(kQiTile + kBatch * kQiTileBytes <= kScratchBytes,
              "QI tiles fit the scratch after the SCORE partials");

// One warp writes the B tile of a segment from its query fragments (lane: row t = lane / 4, dims 8
// m .. 8 m + 7 for m = 4 kc + lane % 4): row t at 128 t, 16-byte chunk c at (c ^ t); rows 8..15
// zero. Then the cross-proxy fence: the tile is read by tcgen05.mma (async proxy) after the next
// CTA barrier.
__device__ __forceinline__ void stage_query_tile(uint32_t tile, const uint2 (&f)[4], int lane) {
  const int t = lane >> 2;
#pragma unroll
  for (int kc = 0; kc < 4; ++kc) {
    const int m = 4 * kc + (lane & 3);
    const uint32_t a =
        tile + uint32_t(t) * 128u + (uint32_t((m >> 1) ^ t) << 4) + uint32_t(m & 1) * 8u;
    asm volatile("st.shared.v2.u32 [%0], {%1, %2};" ::"r"(a), "r"(f[kc].x), "r"(f[kc].y)
                 : "memory");
  }
  sts_128(tile + 1024u + uint32_t(lane) * 32u, make_uint4(0u, 0u, 0u, 0u));
  sts_128(tile + 1024u + uint32_t(lane) * 32u + 16u, make_uint4(0u, 0u, 0u, 0u));
  fence_proxy_async_shared();
}

// QMUL4 of this thread's slice of every page of an item (token 32 (warp % 4) + lane, dims 64 (warp
// / 4) .. + 63) into the A columns of tensor memory (a_tmem: buffer base including this warp's lane
// quarter). Page layout: token t at row t / 2, half t % 2 of the 128B-swizzled data; E4M3 scales
// [128][8] after it. Split in two: dequant_load reads every page's data and scales into registers
// (one shared-memory round trip for the item; the caller then hands the slot back to the producer
// at once), dequant_store_all converts and stores them.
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
// Every page's sixteen E4M3 words in their own registers (no store waits for the previous page's
// source registers), then the stores back to back for every page slot of the item, without
// page-count branches: the columns of pages past the item's count (stale slot bytes) are never read
// by its MMAs (issue_item) nor stored by its readout. The caller waits for the stores (tc::wait_st)
// before handing the item to the MMA issuer.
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

// The MMAs of one item, issued by the whole (converged) warp: one elected lane issues every MMA and
// the commit, so their warp-uniform operands need no per-instruction serialization loop. Pages
// 0..pages-1 of buffer buf against the B tile, then the commit.
__device__ __forceinline__ void issue_item(uint32_t tmem, int buf, int pages, uint32_t tile,
                                           uint32_t bar) {
  tc::fence_after();
#pragma unroll
  for (int j = 0; j < kKiPagesPerItem; ++j) {
    if (j < pages) {
#pragma unroll
      for (int s = 0; s < 4; ++s)
        tc::mma_f8_warp(tmem + d_col(buf) + uint32_t(16 * j),
                        tmem + a_col(buf) + uint32_t(32 * j + 8 * s),
                        b_desc(tile + uint32_t(32 * s)), kScoreIdesc, s > 0 ? 1u : 0u);
    }
  }
  tc::commit_warp(bar);
}

// A SCORE item: pages first .. first + pages - 1 of its request (kv), local index `local` of the
// first page.
struct ScoreItem {
  int first, local, pages, kv, buf;
  uint32_t parity; // phase parity of d_full[buf] for this item
};
// Read back one item once its MMAs completed (d_full[it.buf], it.parity): this warp's rows 4 h .. 4
// h + 3 of every page for its 32 tokens, the causal mask, the maximum over the tokens (redux.sync
// max: exact, NaNs ignored as by fmaxf), and lane 0's 16-byte store of each page's four maxima to
// partial[local page][lane quarter][row]. Only an item reaching this call's rows (the last items of
// a request) masks: it takes its own copy of the reduction, so the common path reduces the loaded
// registers directly.
__device__ __forceinline__ void readout_store(uint8_t *scratch, const ScoreItem &it,
                                              const float (&v)[12], int q, int h, int lane) {
  float m[12];
#pragma unroll
  for (int i = 0; i < 12; ++i)
    asm volatile("redux.sync.max.f32 %0, %1, 0xffffffff;" : "=f"(m[i]) : "f"(v[i]));
  if (lane == 0) {
    float *partial = reinterpret_cast<float *>(scratch + kPartial) + it.local * kTcPartialPage +
                     q * kRows + 4 * h;
#pragma unroll
    for (int j = 0; j < kKiPagesPerItem; ++j)
      if (j < it.pages)
        *reinterpret_cast<float4 *>(partial + j * kTcPartialPage) =
            make_float4(m[4 * j], m[4 * j + 1], m[4 * j + 2], m[4 * j + 3]);
  }
}
template <bool kDiag>
__device__ __forceinline__ void
readout_item(const Params &p, const Deadline<kDiag> &dl, uint8_t *scratch, uint32_t tmem_lanes,
             const ScoreItem &it, uint32_t bar, int warp, int lane) {
  mbar_wait<kDiag>(p, dl, 0x900u, bar, it.parity);
  tc::fence_after();
  const int q = warp & 3, h = warp >> 2;
  float v[12]; // v[4 j + i]: page j, row 4 h + i
  tc::ld3x4<16>(tmem_lanes + d_col(it.buf) + uint32_t(4 * h), v);
  const int mask_page = new_row_page(it.kv);
  if (it.first + kKiPagesPerItem - 1 < mask_page) {
    readout_store(scratch, it, v, q, h, lane);
  } else {
#pragma unroll
    for (int j = 0; j < kKiPagesPerItem; ++j) {
      const int lp = it.first + j;
      if (lp >= mask_page) {
        const int token = lp * kPage + 32 * q + lane;
#pragma unroll
        for (int i = 0; i < 4; ++i)
          if (token > it.kv - kRows + 4 * h + i)
            v[4 * j + i] = -1.0e30f;
      }
    }
    readout_store(scratch, it, v, q, h, lane);
  }
}

// kTcMinItems = 1: every SCORE CTA with items takes the tensor-core path (the kernel static_asserts
// it); use_tc gates the producer warps' SCORE roles (the MMA issuer, the CP4 QI helpers) on the CTA
// having items.
constexpr int kTcMinItems = 1;
__host__ __device__ inline bool use_tc(const ScoreWork &w) { return w.items >= kTcMinItems; }

// Page score = max over the four lane quarters, for every page of [begin, begin + count) of
// `request` (local pages local .. local + count - 1 of this CTA's range); rows are global (8
// request + r).
__device__ __forceinline__ void tc_score_fold(const Params &p, uint8_t *scratch, int request,
                                              int begin, int local, int count, uint32_t tag,
                                              int tid) {
  const float *partial =
      reinterpret_cast<const float *>(scratch + kPartial) + local * kTcPartialPage;
  for (int idx = tid; idx < count * kRows; idx += kConsumerThreads) {
    const int j = idx / kRows, row = idx % kRows;
    const float *v =
        partial + j * kTcPartialPage + row; // lane quarters 0..3 at v[0], v[8], v[16], v[24]
    const float s = fmaxf(fmaxf(v[0], v[kRows]), fmaxf(v[2 * kRows], v[3 * kRows]));
    // A tagged record (value and tag in one single-copy-atomic store), polled directly by TOPK.
    st_rec64(score_rec(p, request * kRows + row, begin + j), __float_as_uint(s), tag);
  }
}

// ---- CP4 (the context-parallel indexer mode): SCORE of this rank's local pages for all four index
// heads ----------- A local page (p = 4 i + rank of its request) against the four heads' queries of
// that request: B = 32 rows, row 8 head + t = query row t of index head `head` (the QI all-gather),
// so D[token][8 head + t] = qi_head[t] . QMUL4(ki): kind::f8f6f4, M = 128, N = 32, K = 4 x 32, FP32
// accumulation in tensor memory. The same dequantized A columns, item buffers and barriers as the
// head-sharded path; D of item it at cp_d_col(it) + 32 j. Two D buffers suffice: item it's MMAs are
// issued after every warp arrived on a_full, which each warp does only after reading item it - 2
// back.
constexpr uint32_t kCpTile =
    53248; // B tiles (one per segment), between PROJ's activation staging and fin_stage
constexpr uint32_t kCpTileBytes = 4096;
static_assert(
    kCpTile % 1024 == 0 && kCpTile + kBatch * kCpTileBytes <= kScratchBytes - 4096,
    "the CP4 query tiles sit between PROJ's activation staging and the finishers' staged inputs");
// floats per local page: [4 lane quarters][32 columns] + 4 pad floats (the fold's page-major reads
// stay conflict-free, bank 4 page + column)
constexpr uint32_t kCpPartialPage = 4 * 32 + 4;
constexpr int kCpMaxPagesPerCta =
    32; // 2 x 2048 local pages over the 128 attention CTAs (late CTAs take none)
static_assert(kBatch * ((kMaxPages + kWorld - 1) / kWorld) <= kCpMaxPagesPerCta * kAttnCtas,
              "a CP4 SCORE range holds at most kCpMaxPagesPerCta pages");
static_assert(kCpMaxPagesPerCta * kCpPartialPage * 4 <= kCpTile,
              "CP4 SCORE partials fit below the query tiles");
constexpr uint32_t kCpIdesc = (1u << 4) | ((32u >> 3) << 17) | ((128u >> 4) << 24);
__host__ __device__ constexpr uint32_t cp_d_col(int it) { return 288u + uint32_t(it & 1) * 96u; }
static_assert(cp_d_col(1) + 96u <= kTmemCols, "CP4 D buffers fit the tensor memory allocation");

// Score record of (row, index head, local page): [row][head][kMaxPages / 4] inside the head-sharded
// [row][kMaxPages].
__device__ __forceinline__ uint8_t *score_rec_cp4(const Params &p, int row, int head, int local) {
  return p.arena + arena::kScoreRec +
         (size_t(row) * kMaxPages + size_t(head) * (kMaxPages / kWorld) + local) * 8;
}

// The MMAs of one CP4 item (as issue_item): pages 0..pages-1 of buffer buf against the 32-row B
// tile into D at dcol.
__device__ __forceinline__ void issue_item_cp4(uint32_t tmem, int buf, uint32_t dcol, int pages,
                                               uint32_t tile, uint32_t bar) {
  tc::fence_after();
#pragma unroll
  for (int j = 0; j < kKiPagesPerItem; ++j) {
    if (j < pages) {
#pragma unroll
      for (int s = 0; s < 4; ++s)
        tc::mma_f8_warp(tmem + dcol + uint32_t(32 * j),
                        tmem + a_col(buf) + uint32_t(32 * j + 8 * s),
                        b_desc(tile + uint32_t(32 * s)), kCpIdesc, s > 0 ? 1u : 0u);
    }
  }
  tc::commit_warp(bar);
}

// A CP4 item: local pages first .. first + pages - 1 of its request (kv), local index `local` in
// this CTA's range.
struct CpItem {
  int first, local, pages, kv, buf;
  uint32_t parity, dcol;
};
// Read back one CP4 item (as readout_item): this warp's columns 16 h .. 16 h + 15 (index heads 2 h,
// 2 h + 1, query rows 0..7) of every page for its 32 tokens, the causal mask, the maximum over the
// tokens, and the stores of each page's sixteen maxima to partial[local page][lane
// quarter][column].
template <bool kDiag>
__device__ __forceinline__ void
readout_item_cp4(const Params &p, const Deadline<kDiag> &dl, uint8_t *scratch, uint32_t tmem_lanes,
                 const CpItem &it, uint32_t bar, int rank, int warp, int lane) {
  mbar_wait<kDiag>(p, dl, 0x940u, bar, it.parity);
  tc::fence_after();
  const int q = warp & 3, h = warp >> 2;
  // 16x256b fragments: each lane holds 4 tokens x 4 columns per page, so the token maximum is 3
  // in-lane maxima per column plus a reduction over the 8 lanes of equal lane % 4 (12 shuffles per
  // item instead of 48 warp reductions).
  float v[48]; // v[16 j + 8 s + R]: see ld3x2x16x256
  tc::ld3x2x16x256(tmem_lanes + it.dcol + uint32_t(16 * h), v);
  const int mask_page = new_row_page(it.kv);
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
            if (token > it.kv - kRows + row)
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
// Page score = max over the four lane quarters, for every (local page, row, index head) of [begin,
// begin + count) of `request` (local pages local .. local + count - 1 of this CTA's range). Direct
// CP4 calls: each (head, row) score of a pair of local pages (2 m, 2 m + 1; begin is even) as one
// LL record into the head owner's region (own head: this rank's).
__device__ __forceinline__ void cp4_score_fold_direct(const Params &p, uint8_t *scratch,
                                                      int request, int begin, int local, int count,
                                                      uint64_t e, int rank, int tid) {
  const float *partial =
      reinterpret_cast<const float *>(scratch + kPartial) + local * kCpPartialPage;
  const int pairs = (count + 1) >> 1;
  const uint64_t gen = (e & 1ull) * cp4::kScoresGen;
  for (int idx = tid; idx < pairs * 32; idx += kConsumerThreads) {
    const int m = idx % pairs,
              col = idx / pairs; // col = 8 head + row; consecutive threads: consecutive records
    const float *v =
        partial + (2 * m) * kCpPartialPage + col; // lane quarters 0..3 at v[0], v[32], v[64], v[96]
    const float s0 = fmaxf(fmaxf(v[0], v[32]), fmaxf(v[64], v[96]));
    float s1 = 0.f; // (a segment's odd last page: never ranked by the owner)
    if (2 * m + 1 < count) {
      const float *w = v + kCpPartialPage;
      s1 = fmaxf(fmaxf(w[0], w[32]), fmaxf(w[64], w[96]));
    }
    cp4::st_ll(
        cp4::payload(p, col >> 3) + cp4::kScores + gen +
            ((uint64_t(rank) * kTokens + uint64_t(request * kRows + (col & 7))) * cp4::kScorePairs +
             uint64_t((begin >> 1) + m)) *
                16,
        __float_as_uint(s0), __float_as_uint(s1), e);
  }
}
__device__ __forceinline__ void cp4_score_fold(uint8_t *arena, uint8_t *scratch, int request,
                                               int begin, int local, int count, uint32_t tag,
                                               int tid) {
  // Warp tile t: columns 4 (t & 7) .. + 3 (four rows of one index head) x local pages 8 (t >> 3) ..
  // + 7, lane (page
  // + lane % 8, column + lane / 8): every warp store writes four runs of eight consecutive records
  // (one run per (row, head) array) instead of 32 records of 32 arrays.
  const float *partial =
      reinterpret_cast<const float *>(scratch + kPartial) + local * kCpPartialPage;
  const int warp = tid >> 5, lane = tid & 31;
#pragma unroll 1
  for (int t = warp; t < ((count + 7) >> 3) * 8; t += kConsumerWarps) {
    const int j = 8 * (t >> 3) + (lane & 7), col = 4 * (t & 7) + (lane >> 3);
    if (j < count) {
      const float *v =
          partial + j * kCpPartialPage + col; // lane quarters 0..3 at v[0], v[32], v[64], v[96]
      const float s = fmaxf(fmaxf(v[0], v[32]), fmaxf(v[64], v[96]));
      st_rec64(arena + arena::kScoreRec +
                   (size_t(request * kRows + (col & 7)) * kMaxPages +
                    size_t(col >> 3) * (kMaxPages / kWorld) + begin + j) *
                       8,
               __float_as_uint(s), tag);
    }
  }
}

// Poll the QI records of the units (segment s, index head) with (4 s + head) % 3 == part from this
// rank's region and stage them as rows 8 head + t of segment s's B tile (lane: row t = lane / 4,
// records m = 4 kc + lane % 4, at the swizzled chunk position of stage_query_tile), then the
// cross-proxy fence. One producer warp per part (warps 9..11). Units u and u + 3 are polled
// together (every pending record load of both in flight in each warp-uniform round): a one-segment
// range costs one round trip per part once its records are in, not one per unit.
template <bool kDiag>
__device__ __forceinline__ void cp4_stage_qi(const Params &p, const Deadline<kDiag> &dl,
                                             const ScoreWork &sw, uint64_t e, uint8_t *scratch,
                                             int part, int lane) {
  const int segs = score_segs(sw), t = lane >> 2;
  const uint8_t *qi = cp4::payload(p, p.tp_rank) + cp4::kQi + (e & 1ull) * cp4::kQiGen;
#pragma unroll 1
  for (int u0 = part; u0 < 4 * segs; u0 += 6) {
    const uint8_t *recs[2];
    uint32_t rows[2];
    uint32_t pending = 0u; // bit 4 j + kc: record kc of unit u0 + 3 j
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int u = u0 + 3 * j, s = u >> 2, head = u & 3;
      const int request = u < 4 * segs ? seg_request(sw.seg[s]) : 0;
      recs[j] = qi + ((size_t(head) * kTokens + request * kRows + t) * (kHeadDim / 8)) * 16;
      rows[j] = smem_u32(scratch + kCpTile + s * kCpTileBytes) + uint32_t(8 * head + t) * 128u;
      if (u < 4 * segs)
        pending |= 0xfu << (4 * j);
    }
    while (true) {
      uint4 r[2][4];
#pragma unroll
      for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int kc = 0; kc < 4; ++kc)
          if (pending & (1u << (4 * j + kc)))
            r[j][kc] = cp4::ld_ll(recs[j] + (4 * kc + (lane & 3)) * 16);
#pragma unroll
      for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int kc = 0; kc < 4; ++kc)
          if ((pending & (1u << (4 * j + kc))) && cp4::ll_ok(r[j][kc], e)) {
            const int m = 4 * kc + (lane & 3);
            const uint32_t a = rows[j] + (uint32_t((m >> 1) ^ t) << 4) + uint32_t(m & 1) * 8u;
            asm volatile("st.shared.v2.u32 [%0], {%1, %2};" ::"r"(a), "r"(r[j][kc].x),
                         "r"(r[j][kc].y)
                         : "memory");
            pending &= ~(1u << (4 * j + kc));
          }
      if (__all_sync(0xffffffffu, pending == 0u))
        break;
      dl.check(p, 0xC10u, pending, e);
      __nanosleep(32);
    }
  }
  fence_proxy_async_shared();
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

// CP4 list slot `slot` of (row, index head) from this rank: local page i (-1: none) as {ordered
// score, page}, the score read (polled) from the page's record (recs), one LL record into the head
// owner's region (dst).
template <bool kDiag>
__device__ __noinline__ void cp4_send(const Params &p, const Deadline<kDiag> dl,
                                      const uint8_t *recs, int i, int row, uint32_t tag, uint64_t e,
                                      int slot, int rank, uint8_t *dst) {
  uint32_t score = 0u, logical = 0xffffffffu;
  if (i >= 0) {
    uint2 v = ld_rec64(recs + size_t(i) * 8);
    while (v.y != tag) {
      dl.check(p, 0xC20u, v.y, tag);
      v = ld_rec64(recs + size_t(i) * 8);
    }
    score = topk::rt::ordered_score(__uint_as_float(v.x));
    logical = uint32_t(kWorld * i + rank);
  }
  cp4::st_ll(dst + cp4::kList + (e & 1ull) * cp4::kListGen +
                 ((uint64_t(row) * kWorld + uint64_t(rank)) * cp4::kListSlots + uint64_t(slot)) *
                     16,
             score, logical, e);
}

// Head-sharded calls: the selection of one row from its tagged score records (arguments as
// topk_row_cp4 below).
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

// All 256 consumer threads call; the selection (topk::select) synchronizes them on named barrier 1
// and polls the score records until they carry this call's tag. row: global row; r: its row in the
// request. kv_table: the row's page table staged by stage_table_bulk (its bulk part complete once
// table_bar's phase 0 is). cp4_head >= 0 (CP4 calls, CTA c < kCp4Selectors: index head c % 4): the
// local list instead, through the same selection (one call site of the selection functions): the
// exact top 15 (FP32 score descending, lower page first) of this rank's pages p = 4 i + rank among
// the row's history pages, sent as 15 LL records {ordered score, page} (page 0xffffffff: none) to
// the head's owner rank; rows of at most 16 visible pages send nothing (the owner takes them all).
template <bool kDiag>
__device__ __forceinline__ void topk_row_cp4(const Params &p, const Deadline<kDiag> &dl,
                                             uint8_t *scratch, const int *kv_table,
                                             uint32_t table_bar, int row, int r, int kv,
                                             uint32_t tag, int tid, int cp4_head, uint64_t e) {
  auto &rt = *reinterpret_cast<topk::Scratch *>(scratch + kTopkScratch);
  static_assert(kTopkScratch + sizeof(topk::Scratch) <= kScratchBytes, "TopK scratch fits");
  int visible = visible_pages(kv, r), count = 0;
  const uint8_t *recs = score_rec(p, row, 0);
  if (cp4_head >= 0) {
    if (visible <= kTopK)
      return; // (uniform over the CTA)
    count = cp4_local_pages(visible - 1, p.tp_rank);
    recs = score_rec_cp4(p, row, cp4_head, 0);
    visible =
        count +
        1; // the selection ranks local pages 0 .. count - 1 (every one of them while count <= 15)
  }
  int page = -1, pos = 0;
  // The threshold paths' ranking lanes send the common case's records themselves (rt.ll_dst;
  // sel_hist 2).
  if (tid == 0) {
    rt.ll_dst = cp4_head >= 0
                    ? cp4::payload(p, cp4_head) + cp4::kList + (e & 1ull) * cp4::kListGen +
                          (uint64_t(row) * kWorld + uint64_t(p.tp_rank)) * cp4::kListSlots * 16
                    : nullptr;
    rt.ll_e = e;
    rt.ll_rank = p.tp_rank;
  }
  topk::select<true>(recs, tag, true, visible, rt, page, pos);
  if (cp4_head >= 0) {
    // (sel_hist is reset by the selection only for count >= kTopK: shorter rows never take the
    // threshold paths)
    if (tid < kTopK - 1 && !(count >= kTopK && rt.sel_hist == 2u)) {
      const int i = page >= 0 && page < count ? page : -1;
      const int rank = p.tp_rank;
      if (count >= kTopK && rt.sel_hist == 0u) {
        // The common path inline: the selection's ordered score of local page i as one LL record.
        cp4::st_ll(
            cp4::payload(p, cp4_head) + cp4::kList + (e & 1ull) * cp4::kListGen +
                ((uint64_t(row) * kWorld + uint64_t(rank)) * cp4::kListSlots + uint64_t(tid)) * 16,
            i >= 0 ? rt.sel_ord[tid] : 0u, i >= 0 ? uint32_t(kWorld * i + rank) : 0xffffffffu, e);
      } else {
        cp4_send(p, dl, recs, i, row, tag, e, tid, rank, cp4::payload(p, cp4_head)); // (polls)
      }
    }
    return;
  }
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

// ---- CP4: local lists and the owner's merge
// --------------------------------------------------------------- The owner's merge (TOPK CTA of
// `row`; this rank owns index head tp_rank): the exact top 15 of the four ranks' local lists (each
// holds the top 15 of a disjoint page set, so their union holds the row's top 15) in the frozen
// order (ordered FP32 score, then lower page), plus the local page, ascending; then the same
// outputs as topk_row. All 256 consumer threads call.
template <bool kDiag>
__device__ __noinline__ void
cp4_merge_row(const Params &p, const Deadline<kDiag> dl, uint8_t *scratch, const int *kv_table,
              uint32_t table_bar, int row, int r, int kv, uint32_t tag, uint64_t e,
              const uint8_t *own, uint8_t *arena, int *kv_block_indexes) {
  const int tid = int(threadIdx.x);
  auto &s = *reinterpret_cast<topk::Scratch *>(scratch + kTopkScratch);
  const int visible = visible_pages(kv, r);
  int page = -1, pos = tid;
  constexpr int kSlots = kWorld * int(cp4::kListSlots); // 64: [source rank][slot]
  if (visible > kTopK) {
    const int n = visible - 1;
    if (tid < kSlots) {
      // Warp-uniform polling rounds over the 15 records of each source (slot 15 is unused).
      const uint8_t *rec = own + cp4::kList + (e & 1ull) * cp4::kListGen +
                           (uint64_t(row) * kSlots + uint64_t(tid)) * 16;
      const bool used = (tid & 15) < kTopK - 1;
      uint4 v = make_uint4(0u, 0xffffffffu, 0u, 0u);
      bool done = !used;
      while (true) {
        if (!done) {
          v = cp4::ld_ll(rec);
          done = cp4::ll_ok(v, e);
        }
        if (__all_sync(0xffffffffu, done))
          break;
        dl.check(p, 0xC30u, v.z, e);
      }
      // {ordered score, page}: the frozen key (ordered score, then lower page), as
      // topk::rt::exact_key.
      s.exact[tid] = (used && v.y != 0xffffffffu) ? (uint64_t(v.x) << 32) | uint64_t(~v.y) : 0ull;
    }
    consumer_sync();
    {
      // Four consecutive lanes rank one slot's key, each over a quarter of the 64 keys (as
      // select_direct64).
      const int t = tid >> 2, q = tid & 3;
      const uint64_t key = s.exact[t];
      int rank = 0;
#pragma unroll
      for (int j = q; j < kSlots; j += 4)
        rank += s.exact[j] > key ? 1 : 0;
      rank += __shfl_xor_sync(0xffffffffu, rank, 1);
      rank += __shfl_xor_sync(0xffffffffu, rank, 2);
      if (q == 0 && key != 0ull && rank < kTopK - 1)
        s.selected[rank] = int(~uint32_t(key));
    }
    consumer_sync();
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

// ---- CP4 direct calls: the owner's selection over every history page
// ------------------------------------------ Value i (i < 8 K) of thread t: source rank src = i /
// (2 K), its pair m = t + 256 k (k = (i / 2) % K), local page 2 m + (i & 1), page p = 4 (2 m + (i &
// 1)) + src. Records of row `row` at recs + (src kTokens kScorePairs + m) 16.
template <int K> __device__ __forceinline__ int owner_page(int tid, int i) {
  const int src = i / (2 * K), k = (i / 2) % K;
  return kWorld * (2 * (tid + kConsumerThreads * k) + (i & 1)) + src;
}
// The exact top 15 (ordered FP32 score, then lower page) of pages 0 .. n - 1 into s.selected: the
// threshold pass of select_threshold_big over the four sources' polled LL records (T = the smallest
// over the warps of the warp's second-largest lane maximum: every lane holds ranked pages, n > 4 *
// 2 * 255 + 3); the pages >= T are compacted (exact keys) and ranked by counting the larger keys;
// more than kMaxCandidates candidates take an exact fallback (15 rounds of the block maximum below
// the previous round's). All 256 consumer threads call. dry: an instruction-cache warm-up pass on
// an owner CTA that waits anyway (as FINAL's dry pass): no global load, store or poll; distinct
// synthetic scores (the common threshold path), results in the TopK scratch only.
template <int K, bool kDiag>
__device__ __noinline__ void cp4_owner_select(const Params &p, const Deadline<kDiag> dl,
                                              const uint8_t *recs, uint64_t e, int n,
                                              topk::Scratch &s, bool dry = false) {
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
    if (dry) {
      uint32_t h = (uint32_t(tid) * 0x9E3779B1u) ^ (uint32_t(j + 1) * 0x85EBCA77u);
      h ^= h >> 15;
      h *= 0x2C1B3C6Du;
      rec[j].x = 0x3F800000u | (h >> 9);
      rec[j].y = 0x3F800000u | (h & 0x7FFFFFu);
    } else if (ranked(2 * j)) {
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

// The instruction-cache warm-up of cp4_owner_row's selection (the variant the row's real selection
// takes), run by the owner's TOPK CTA while the page scores are still in flight. All 256 consumer
// threads call.
template <bool kDiag>
__device__ __noinline__ void cp4_owner_warm(const Params &p, const Deadline<kDiag> dl,
                                            uint8_t *scratch, int r, int kv, uint64_t e) {
  auto &s = *reinterpret_cast<topk::Scratch *>(scratch + kTopkScratch);
  const int visible = visible_pages(kv, r);
  if (visible <= kTopK)
    return; // (uniform over the CTA)
  const int n = visible - 1, pairs = ((n + 3) / 4 + 1) / 2;
  if (pairs <= kConsumerThreads)
    cp4_owner_select<1, kDiag>(p, dl, nullptr, e, n, s, true);
  else if (pairs <= 2 * kConsumerThreads)
    cp4_owner_select<2, kDiag>(p, dl, nullptr, e, n, s, true);
  else
    cp4_owner_select<4, kDiag>(p, dl, nullptr, e, n, s, true);
}

// The owner's selection in direct CP4 calls (TOPK CTA of `row`; this rank owns index head tp_rank)
// over every history page of the row from the four ranks' page scores of this head in this rank's
// region (cp4_owner_select): the exact top 15 in the frozen key order plus the local page,
// ascending; then the same outputs as topk_row. All 256 consumer threads call.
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
    // Pairs per thread and source: source 0 has the most local pages, (n + 3) / 4 (direct calls: n
    // <= 8191, so at most four pairs per thread and source; CP4: n >= 2047, so every thread holds
    // ranked pages of every source).
    static_assert(cp4::kScorePairs <= 4 * kConsumerThreads &&
                      kMaxPages - 1 <= 8 * cp4::kScorePairs &&
                      kCp4DirectMinPages - 1 > kWorld * 2 * (kConsumerThreads - 1) + kWorld - 1,
                  "direct CP4: one, two or four pairs per thread and source, every thread holding "
                  "ranked pages");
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
