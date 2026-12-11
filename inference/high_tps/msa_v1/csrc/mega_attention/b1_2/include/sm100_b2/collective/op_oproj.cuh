/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// OPROJ + FINAL. Attention CTAs multiply three 16-channel Wo tiles by the MXFP8 attention
// output and publish BF16 rows into the TP4 multicast mailbox shared with MegaAttention
// (sm100_m3_decode_tp4_mailbox.hpp: 0x8000 empty sentinel, three generations, rank-local
// publish/consume generation words). One FINAL CTA per token sums the four ranks in rank
// order, adds the residual and applies the post-attention RMSNorm.
#pragma once

#include "op_proj.cuh"
#include "op_score.cuh"

namespace mega_attention_b1_2::MEGA_ATTENTION_NS::oproj {

constexpr uint32_t kOut = 0;         // bf16 [3 tiles][kTokens][16 channels]
constexpr uint32_t kWarpSq = 1536;   // f32 [8 warps]
constexpr uint32_t kPayload = 26624; // see kScale
// kScale = kPayload + kTokens * kPayStride = 59904 is the offset of the O scales; kPayload and
// kPayStride place nothing else. The O image itself is built in a ring slot (otc::image_word), not
// in the scratch.
constexpr uint32_t kPayStride = kAttnK + 32;
constexpr uint32_t kScale = kPayload + kTokens * kPayStride; // u8 [kTokens][64]
static_assert(kOut + kWoTilesPerCta * kTokens * kTileRows * 2 <= kWarpSq &&
                  kWarpSq + 32 <= kPayload && kScale + kTokens * (kAttnK / 32) <= kScratchBytes,
              "OPROJ scratch regions are disjoint and fit");
constexpr uint32_t kEmptyPair = (uint32_t(mailbox::kEmpty) << 16) | mailbox::kEmpty;

// This extension's multi-token mailbox (tokens stride kMtTokens; generation = this CTA's call count
// modulo 3, see params.cuh).
__device__ __forceinline__ uint64_t mailbox_offset(const Params &p, int stage, int rank, int token,
                                                   int channel) {
  return p.tp_mt_payload_offset +
         (uint64_t((stage * kWorld + rank) * mailbox::kMtTokens + token) * kHidden + channel) * 2u;
}
__device__ __forceinline__ uint32_t *mt_epoch_word(const Params &p, int cta) {
  return reinterpret_cast<uint32_t *>(p.tp_unicast + p.tp_mt_epoch_offset) + cta;
}
__device__ __forceinline__ uint32_t sanitize(uint32_t w) {
  if ((w & 0xffffu) == mailbox::kEmpty)
    w &= 0xffff0000u;
  if ((w >> 16) == mailbox::kEmpty)
    w &= 0x0000ffffu;
  return w;
}
__device__ __forceinline__ void multicast_store(uint64_t address, uint4 v) {
  asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};" ::"l"(address),
               "r"(sanitize(v.x)), "r"(sanitize(v.y)), "r"(sanitize(v.z)), "r"(sanitize(v.w))
               : "memory");
}
__device__ __forceinline__ uint4 ld_volatile_128(uint64_t address) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.b32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(address)
               : "memory");
  return v;
}

// ---- OPROJ on the 5th-generation tensor core (block-scaled MXFP8)
// --------------------------------------------------- One accumulation chain of 32 tcgen05.mma
// kind::mxf8f6f4 (UE8M0 block32 scales of both operands applied per K32 group by the MMA, FP32
// accumulation in tensor memory), M = 128, N = 2 kTokens, K = 32 per instruction, A from tensor
// memory, B from shared memory. The K = 2048 sum of every output splits into two halves, packed
// side by side:
//   A (tensor memory, lane = row): lane 32 t + r = Wo tile t's row r over K half 0, lane 32 t + 16
//   + r = the same row
//     over K half 1 (r < 16, t < 3; lane quarter 3 unused), K-step j of the half at columns kA + 8
//     j (4 E4M3 per column).
//   B (shared memory, K-major, 128B swizzle): row n < kTokens = token n over K half 0, row kTokens
//   + n = token n over
//     K half 1: the O image [8 K chunks of 128][2 kTokens rows][128 B].
//   D (lane = A row, column = B row): output (tile t, row r, token n) = D[32 t + r][n] + D[32 t +
//   16 + r][kTokens + n]
//     (the other row / column pairs mix the halves and are discarded).
// Scales (4-column windows at 4-aligned columns, one per K chunk of 128 = four K-steps; byte b of a
// word is the scale of K-step 4 w + b, the instruction's scale ID; every lane quarter holds the
// same copy): Wo rows at sfa_col(w) (column + q: lanes 32 q .. + 31 of A), O tokens at sfb_col(w)
// (first column: the 2 kTokens B rows).
namespace otc {
constexpr uint32_t kCols = 512;
constexpr int kN = 2 * kTokens; // B rows: the tokens over both K halves
constexpr uint32_t kD = 0;      // D: columns [0, kN)
__host__ __device__ constexpr uint32_t sfa_col(int w) { return 64u + 4u * uint32_t(w); }
__host__ __device__ constexpr uint32_t sfb_col(int w) { return 96u + 4u * uint32_t(w); }
constexpr uint32_t kA = 256; // A: columns [256, 512)
static_assert(kD + kN <= sfa_col(0) && sfa_col(7) + 4 <= sfb_col(0) && sfb_col(7) + 4 <= kA &&
                  kA + 256 <= kCols && kN <= 32 && kWoTilesPerCta == 3 && kAttnK == 2048 &&
                  kTileRows == 16,
              "OPROJ tensor-memory regions are disjoint and fit the allocation");
constexpr uint32_t kImageChunk = uint32_t(kN) * 128u; // one K chunk of 128 of the O image
static_assert(8u * kImageChunk <= kSlotBytes && kN % 8 == 0,
              "the O image fits a ring slot in whole 8-row atoms");
// kind::mxf8f6f4: A / B E4M3 (0), both K-major, N = kN (bits 17-22: N >> 3), UE8M0 scales (bit 23),
// M = 128 (bits 27-28: M >> 7); the scale byte of K-step j inside its 4-step word: bits 4-5 (B) and
// 29-30 (A).
constexpr uint32_t kIdesc = ((uint32_t(kN) >> 3) << 17) | (1u << 23) | (1u << 27);
// D (+)= A . B, A in tensor memory, warp-issued (every lane, warp-uniform operands; one elected
// lane issues).
__device__ __forceinline__ void mma_mx_ts_warp(uint32_t d_tmem, uint32_t a_tmem, uint64_t b_desc,
                                               uint32_t idesc, uint32_t sfa_tmem, uint32_t sfb_tmem,
                                               uint32_t accumulate) {
  asm volatile("{\n\t.reg .pred p, e;\n\tsetp.ne.b32 p, %6, 0;\n\telect.sync _|e, 0xffffffff;\n\t"
               "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.block32 [%0], [%1], %2, %3, "
               "[%4], [%5], p;\n\t}" ::"r"(d_tmem),
               "r"(a_tmem), "l"(b_desc), "r"(idesc), "r"(sfa_tmem), "r"(sfb_tmem), "r"(accumulate)
               : "memory");
}
// The Wo scale words of A lane `lane` (row lane % 16, K half lane / 16) for the eight K chunks w of
// its half, every tile (128x4-swizzled scale layout, see proj::load_weight_scales).
__device__ __forceinline__ void load_sfa(const uint8_t *sf, int cta, int lane,
                                         uint32_t (&w)[kWoTilesPerCta][8]) {
  constexpr int kBlockBytes = (kAttnK / 128) * 512; // one 128-row block
  const int half = lane >> 4;
#pragma unroll
  for (int t = 0; t < kWoTilesPerCta; ++t) {
    const int m = (cta * kWoTilesPerCta + t) * kTileRows + (lane & (kTileRows - 1));
    const uint8_t *base =
        sf + size_t(m >> 7) * kBlockBytes + (m & 31) * 16 + ((m & 127) >> 5) * 4 + 8 * half * 512;
#pragma unroll
    for (int c = 0; c < 8; ++c)
      w[t][c] = ldg_nc_u32(base + c * 512);
  }
}
// SFA windows of this warp's lane quarter: window c's column t = tile t's word, column 3 zero (two
// 16-column stores).
__device__ __forceinline__ void st_sfa(uint32_t taddr, const uint32_t (&w)[kWoTilesPerCta][8]) {
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    uint32_t v[16];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
#pragma unroll
      for (int t = 0; t < 3; ++t)
        v[4 * c + t] = w[t][4 * j + c];
      v[4 * c + 3] = 0u;
    }
    score::tc::st16(taddr + sfa_col(4 * j), v);
  }
}
// SFB windows of this warp's lane quarter: lane n < kN holds the O scale word of token n % kTokens,
// K half n / kTokens, chunk c (head 8 half + c); lanes past kN zero.
__device__ __forceinline__ void st_sfb(uint32_t taddr, const uint8_t *oscale, int lane) {
  const int tok = lane % kTokens, half = (lane / kTokens) & 1;
  const uint8_t *src = oscale + tok * (kAttnK / 32) + 4 * 8 * half;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    uint32_t v[16];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      v[4 * c] = lane < kN ? *reinterpret_cast<const uint32_t *>(src + 4 * (4 * j + c)) : 0u;
      v[4 * c + 1] = v[4 * c + 2] = v[4 * c + 3] = 0u;
    }
    score::tc::st16(taddr + sfb_col(4 * j), v);
  }
}
// A: this warp's half (wh = warp / 4: K chunks 4 wh .. 4 wh + 3 of each half) of the lanes of tile
// `slot` (its ring slot: the TMA image [16 K chunks][16 rows][128 B], 16-byte unit u of row r at u
// ^ (r & 7)) into its lane quarter: lane l takes row l % 16 over K half l / 16, two 16-column
// stores per K chunk.
__device__ __forceinline__ void st_a(uint32_t taddr, uint32_t slot, int wh, int lane) {
  const int r = lane & 15, half = lane >> 4;
#pragma unroll 1
  for (int c = 0; c < 8; ++c) {
    const int kc = 8 * half + 4 * wh + (c >> 1); // K chunk of the row; c & 1: its 64-byte half
    const uint32_t row = slot + uint32_t(kc) * 2048u + uint32_t(r) * 128u;
    uint32_t v[16];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const uint4 q = lds_128(row + (uint32_t((4 * (c & 1) + u) ^ (r & 7)) << 4));
      v[4 * u] = q.x;
      v[4 * u + 1] = q.y;
      v[4 * u + 2] = q.z;
      v[4 * u + 3] = q.w;
    }
    score::tc::st16(taddr + kA + 16u * uint32_t(8 * wh + c), v);
  }
}
// O record word wd (0..31, fragment order: K 32 g + 16 half + 4 sub .. + 3 is word 8 g + 2 sub +
// half) of (token, head): its byte address in the O image (B row token + kTokens (head / 8), K
// chunk head % 8, natural K order, 16-byte unit u of a row at u ^ (row & 7)).
__device__ __forceinline__ uint32_t image_word(uint32_t image, int token, int head, int wd) {
  const int k =
      (wd >> 3) * 32 + (wd & 1) * 16 + ((wd >> 1) & 3) * 4; // byte (dim) offset inside the head
  const int row = token + kTokens * (head >> 3);
  return image + uint32_t(head & 7) * kImageChunk + uint32_t(row) * 128u +
         (uint32_t((k >> 4) ^ (row & 7)) << 4) + uint32_t(k & 15);
}
// The 32 MMAs, committed to `bar`. One warp, converged, after tcgen05.fence::after_thread_sync.
__device__ __forceinline__ void issue(uint32_t tmem, uint32_t image, uint32_t bar) {
#pragma unroll 8
  for (int j = 0; j < 32; ++j)
    mma_mx_ts_warp(tmem + kD, tmem + kA + 8u * uint32_t(j),
                   score::b_desc(image + uint32_t(j >> 2) * kImageChunk + uint32_t(j & 3) * 32u),
                   kIdesc | (uint32_t(j & 3) << 4) | (uint32_t(j & 3) << 29),
                   tmem + sfa_col(j >> 2), tmem + sfb_col(j >> 2), j > 0 ? 1u : 0u);
  score::tc::commit_warp(bar);
}
// Read-back by the warp of lane quarter t < 3: output (tile t, row r, token n) = D[32 t + r][n] +
// D[32 t + 16 + r][kTokens + n] in FP32, staged as BF16 out[t][n][r].
__device__ __forceinline__ void read_back(uint32_t tmem, uint8_t *scratch_out, int t, int lane) {
  __nv_bfloat16 *out = reinterpret_cast<__nv_bfloat16 *>(scratch_out);
  const uint32_t taddr = tmem + (uint32_t(32 * t) << 16) + kD;
#pragma unroll
  for (int c = 0; c < kTokens / 8; ++c) {
    uint32_t lo[8], hi[8];
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%16];\n\t"
        "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%8, %9, %10, %11, %12, %13, %14, %15}, [%17];\n\t"
        "tcgen05.wait::ld.sync.aligned;"
        : "=r"(lo[0]), "=r"(lo[1]), "=r"(lo[2]), "=r"(lo[3]), "=r"(lo[4]), "=r"(lo[5]), "=r"(lo[6]),
          "=r"(lo[7]), "=r"(hi[0]), "=r"(hi[1]), "=r"(hi[2]), "=r"(hi[3]), "=r"(hi[4]), "=r"(hi[5]),
          "=r"(hi[6]), "=r"(hi[7])
        : "r"(taddr + 8u * uint32_t(c)), "r"(taddr + uint32_t(kTokens) + 8u * uint32_t(c))
        : "memory");
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float h = __shfl_down_sync(0xffffffffu, __uint_as_float(hi[i]), 16);
      if (lane < kTileRows)
        out[(t * kTokens + 8 * c + i) * kTileRows + lane] =
            __float2bfloat16_rn(__fadd_rn(__uint_as_float(lo[i]), h));
    }
  }
}
} // namespace otc

// The staged BF16 tile outputs out[t][token][16 rows] (written by the tensor-core OPROJ's
// read-back) into the mailbox: eight threads per token, the first six storing its 3 tiles x 2
// halves (a warp stores four tokens' 96 contiguous bytes each). The caller's barrier orders the
// staging before it. stage[g]: publish generation of 128-channel group g of this CTA's channels
// (first, last); one generation for both groups with the multi-token mailbox.
__device__ __forceinline__ void publish_staged(const Params &p, const uint8_t *scratch, int cta,
                                               const int (&stage)[2], int tid) {
  const __nv_bfloat16 *out = reinterpret_cast<const __nv_bfloat16 *>(scratch + kOut);
  const int token = tid >> 3, c = tid & 7;
  if (token < kTokens && c < kWoTilesPerCta * 2) {
    const int t = c >> 1, half = c & 1;
    const int tile = cta * kWoTilesPerCta + t;
    const int channel = tile * kTileRows + half * 8;
    const int first_group = (cta * kWoTilesPerCta * kTileRows) / mailbox::kOutputTileChannels;
    const int st = stage[channel / mailbox::kOutputTileChannels == first_group ? 0 : 1];
    const uint4 value =
        *reinterpret_cast<const uint4 *>(out + (t * kTokens + token) * kTileRows + half * 8);
    multicast_store(reinterpret_cast<uint64_t>(p.tp_multicast) +
                        mailbox_offset(p, st, p.tp_rank, token, channel),
                    value);
  }
}

// ---- FINAL ---------------------------------------------------------------------------
// FP32 a + b / FP32 a * a + b with a BF16 operand taken directly from one half of a packed word
// (exact conversion, one IEEE RN rounding: the same result as unpacking to FP32 first, without the
// unpack).
__device__ __forceinline__ float add_bf16_lo(uint32_t w, float c) {
  float d;
  asm("{\n\t.reg .b16 l, h;\n\tmov.b32 {l, h}, %1;\n\tadd.rn.f32.bf16 %0, l, %2;\n\t}"
      : "=f"(d)
      : "r"(w), "f"(c));
  return d;
}
__device__ __forceinline__ float add_bf16_hi(uint32_t w, float c) {
  float d;
  asm("{\n\t.reg .b16 l, h;\n\tmov.b32 {l, h}, %1;\n\tadd.rn.f32.bf16 %0, h, %2;\n\t}"
      : "=f"(d)
      : "r"(w), "f"(c));
  return d;
}
__device__ __forceinline__ float sq_bf16_lo(uint32_t w, float c) {
  float d;
  asm("{\n\t.reg .b16 l, h;\n\tmov.b32 {l, h}, %1;\n\tfma.rn.f32.bf16 %0, l, l, %2;\n\t}"
      : "=f"(d)
      : "r"(w), "f"(c));
  return d;
}
__device__ __forceinline__ float sq_bf16_hi(uint32_t w, float c) {
  float d;
  asm("{\n\t.reg .b16 l, h;\n\tmov.b32 {l, h}, %1;\n\tfma.rn.f32.bf16 %0, h, h, %2;\n\t}"
      : "=f"(d)
      : "r"(w), "f"(c));
  return d;
}

// The body runs twice (one rolled copy of the code): a dry pass right away (no polling, no global
// stores, its results unused) brings the post-poll code into the instruction cache while the CTA
// would only wait for the peers' rows; the real pass then runs its residual / norm code warm the
// moment the last row lands.
template <bool kDiag>
__device__ __forceinline__ void final_token(const Params &p, const Deadline<kDiag> &dl,
                                            uint8_t *scratch, int token, int stage, int tid,
                                            int warp, int lane) {
  float *warp_sq = reinterpret_cast<float *>(scratch + kWarpSq);
  constexpr int kVec = kHidden / 8;             // 768 vectors per token
  constexpr int kPer = kVec / kConsumerThreads; // 3
  const uint64_t unicast = reinterpret_cast<uint64_t>(p.tp_unicast);
  // This thread's mailbox vectors: rank r, channel group i at vbase + r * kRankBytes + i *
  // kGroupBytes (mailbox_offset with channel (tid + i * kConsumerThreads) * 8).
  constexpr uint64_t kRankBytes = uint64_t(mailbox::kMtTokens) * kHidden * 2;
  constexpr uint64_t kGroupBytes = uint64_t(kConsumerThreads) * 8 * 2;
  const uint64_t vbase = unicast + mailbox_offset(p, stage, 0, token, tid * 8);
  // Inputs first (they do not depend on any rank), then poll all 3 x 4 mailbox vectors at
  // once so a slow peer costs one wait, not one per vector.
  uint4 res[kPer], peer[kPer][kWorld];
  float g1[kPer][8]; // 1 + gamma of the post-attention norm, ready before any rank lands
#pragma unroll
  for (int i = 0; i < kPer; ++i) {
    const int channel = (tid + i * kConsumerThreads) * 8;
    res[i] = ldg_nc_128(p.layer_input + size_t(token) * kHidden + channel);
    const uint4 gam = ldg_nc_128(p.post_norm + channel);
    const uint32_t gw[4] = {gam.x, gam.y, gam.z, gam.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      g1[i][2 * j] = add_bf16_lo(gw[j], 1.f);
      g1[i][2 * j + 1] = add_bf16_hi(gw[j], 1.f);
    }
#pragma unroll
    for (int r = 0; r < kWorld; ++r)
      peer[i][r] = make_uint4(0u, 0u, 0u, 0u);
  }
#pragma unroll 1
  for (int pass = 0; pass < 2; ++pass) {
    const bool real = pass != 0;
    if (real) {
      // Phase 1: each round re-reads only the vectors still empty (a landed vector never reverts:
      // only this thread clears it, after the loop), so the rounds after the first ranks land carry
      // only the missing ranks' vectors and come back sooner; a vector is taken as landed once its
      // first word is not the empty pair. Phase 2: all four words verified once, and a vector still
      // holding an empty word (its store raced the load) re-polled until complete. Every 32-bit
      // word is single-copy atomic, a published word never holds the 0x8000 sentinel in either half
      // (sanitized) and a cleared word is exactly the pair, so one compare per word decides.
      uint32_t waiting = (1u << (kPer * kWorld)) - 1u;
      while (true) { // warp-uniform rounds
#pragma unroll
        for (int i = 0; i < kPer; ++i)
#pragma unroll
          for (int r = 0; r < kWorld; ++r)
            if (waiting & (1u << (i * kWorld + r)))
              peer[i][r] =
                  ld_volatile_128(vbase + uint64_t(r) * kRankBytes + uint64_t(i) * kGroupBytes);
#pragma unroll
        for (int i = 0; i < kPer; ++i)
#pragma unroll
          for (int r = 0; r < kWorld; ++r)
            if (peer[i][r].x != kEmptyPair)
              waiting &= ~(1u << (i * kWorld + r));
        if (!__any_sync(0xffffffffu, waiting != 0u))
          break;
        dl.check(p, 0x600u + token, uint64_t(waiting), uint64_t(stage));
      }
    }
    // Phase 2 (both passes: the dry pass runs it on its zero vectors, so this once-per-call code is
    // warm when the last rank lands): the other three words of every vector at once; only a vector
    // caught mid-store (some word still the empty pair) builds the pending mask and is re-polled
    // until complete.
    bool complete = true;
#pragma unroll
    for (int i = 0; i < kPer; ++i)
#pragma unroll
      for (int r = 0; r < kWorld; ++r)
        complete = complete && peer[i][r].y != kEmptyPair && peer[i][r].z != kEmptyPair &&
                   peer[i][r].w != kEmptyPair;
    if (!__all_sync(0xffffffffu, complete)) {
      uint32_t pending = 0u;
#pragma unroll
      for (int i = 0; i < kPer; ++i)
#pragma unroll
        for (int r = 0; r < kWorld; ++r) {
          const uint4 v = peer[i][r];
          if (v.x == kEmptyPair || v.y == kEmptyPair || v.z == kEmptyPair || v.w == kEmptyPair)
            pending |= 1u << (i * kWorld + r);
        }
      while (__any_sync(0xffffffffu, pending != 0u)) {
#pragma unroll
        for (int i = 0; i < kPer; ++i)
#pragma unroll
          for (int r = 0; r < kWorld; ++r)
            if (pending & (1u << (i * kWorld + r)))
              peer[i][r] =
                  ld_volatile_128(vbase + uint64_t(r) * kRankBytes + uint64_t(i) * kGroupBytes);
#pragma unroll
        for (int i = 0; i < kPer; ++i)
#pragma unroll
          for (int r = 0; r < kWorld; ++r) {
            const uint4 v = peer[i][r];
            if (v.x != kEmptyPair && v.y != kEmptyPair && v.z != kEmptyPair && v.w != kEmptyPair)
              pending &= ~(1u << (i * kWorld + r));
          }
        if (pending)
          dl.check(p, 0x600u + token, uint64_t(pending), uint64_t(stage));
      }
    }
    // Clear only the local copies (the data is in registers): issued first so these stores drain
    // under the residual / norm arithmetic; three generations separate reuse from a peer's publish,
    // and the consume word advances only after the final barrier. Weak stores: only a later call
    // (after this kernel's end) reads the cleared words, so no system-scope ordering is needed
    // here.
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
#pragma unroll
      for (int r = 0; r < kWorld; ++r)
        if (real)
          asm volatile("st.global.v4.u32 [%0], {%1,%1,%1,%1};" ::"l"(
                           vbase + uint64_t(r) * kRankBytes + uint64_t(i) * kGroupBytes),
                       "r"(kEmptyPair)
                       : "memory");
    }
    // Per element: ((((0 + rank 0) + rank 1) + rank 2) + rank 3) + residual in FP32 (RN), rounded
    // to BF16 (x), and sq += x * x; the BF16 operands are read straight from their packed words
    // (add / fma .f32.bf16).
    uint32_t xw[kPer][4]; // x as BF16 pairs
    float sq = 0.f;
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
      const int channel = (tid + i * kConsumerThreads) * 8;
      const uint32_t rw[4] = {res[i].x, res[i].y, res[i].z, res[i].w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float lo = 0.f, hi = 0.f;
#pragma unroll
        for (int r = 0; r < kWorld; ++r) {
          const uint32_t w = j == 0   ? peer[i][r].x
                             : j == 1 ? peer[i][r].y
                             : j == 2 ? peer[i][r].z
                                      : peer[i][r].w;
          lo = add_bf16_lo(w, lo);
          hi = add_bf16_hi(w, hi);
        }
        const __nv_bfloat162 pre =
            __floats2bfloat162_rn(add_bf16_lo(rw[j], lo), add_bf16_hi(rw[j], hi));
        xw[i][j] = *reinterpret_cast<const uint32_t *>(&pre);
        sq = sq_bf16_lo(xw[i][j], sq);
        sq = sq_bf16_hi(xw[i][j], sq);
      }
      if (real)
        *reinterpret_cast<uint4 *>(p.attention_residual + size_t(token) * kHidden + channel) =
            make_uint4(xw[i][0], xw[i][1], xw[i][2], xw[i][3]);
    }
    sq = warp_sum(sq);
    if (lane == 0)
      warp_sq[warp] = sq;
    consumer_sync();
    float total = 0.f;
#pragma unroll
    for (int w = 0; w < kConsumerWarps; ++w)
      total = __fadd_rn(total, warp_sq[w]);
    const float inv = rsqrtf(__fadd_rn(__fdiv_rn(total, float(kHidden)), p.post_eps));
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
      const int channel = (tid + i * kConsumerThreads) * 8;
      uint32_t outw[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        // (x * inv) * (1 + g) per element with RN products, both halves of the word in packed f32x2
        // multiplies
        float lo, hi;
        asm("{\n\t.reg .b64 x, v, g;\n\t"
            "mov.b64 x, {%2, %3};\n\t"
            "mov.b64 v, {%4, %4};\n\t"
            "mul.rn.f32x2 x, x, v;\n\t"
            "mov.b64 g, {%5, %6};\n\t"
            "mul.rn.f32x2 x, x, g;\n\t"
            "mov.b64 {%0, %1}, x;\n\t}"
            : "=f"(lo), "=f"(hi)
            : "f"(bf16_lo(xw[i][j])), "f"(bf16_hi(xw[i][j])), "f"(inv), "f"(g1[i][2 * j]),
              "f"(g1[i][2 * j + 1]));
        const __nv_bfloat162 n = __floats2bfloat162_rn(lo, hi);
        outw[j] = *reinterpret_cast<const uint32_t *>(&n);
      }
      if (real)
        *reinterpret_cast<uint4 *>(p.post_attention_norm + size_t(token) * kHidden + channel) =
            make_uint4(outw[0], outw[1], outw[2], outw[3]);
    }
    consumer_sync();
  }
}

} // namespace mega_attention_b1_2::MEGA_ATTENTION_NS::oproj
