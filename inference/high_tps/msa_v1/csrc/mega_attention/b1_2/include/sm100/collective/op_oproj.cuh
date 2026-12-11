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

namespace mega_attention_b1_2::MEGA_ATTENTION_NS::oproj {

constexpr uint32_t kOut = 0;         // bf16 [3 tiles][kTokens][16 channels]
constexpr uint32_t kWarpSq = 1024;   // f32 [8 warps]
constexpr uint32_t kFold = 2048;     // f32 [3 tiles][8 warps][16 rows][kTokens]
constexpr uint32_t kPayload = 16384; // e4m3 [kTokens][2048] fragment order
// The O payload rows are padded by 32 bytes: the eight tokens a warp's B-fragment load touches
// start in different bank groups (a 2048-byte row stride would put all of them on the same eight
// banks: 8-way conflicts).
constexpr uint32_t kPayStride = kAttnK + 32;
constexpr uint32_t kScale = kPayload + kTokens * kPayStride; // u8 [kTokens][64]
static_assert(kOut + kWoTilesPerCta * kTokens * kTileRows * 2 <= kWarpSq && kWarpSq + 32 <= kFold &&
                  kFold + kWoTilesPerCta * kConsumerWarps * kTileRows * kTokens * 4 <= kPayload &&
                  kScale + kTokens * (kAttnK / 32) <= kScratchBytes,
              "OPROJ scratch regions are disjoint and fit");
constexpr uint32_t kEmptyPair = (uint32_t(mailbox::kEmpty) << 16) | mailbox::kEmpty;

__device__ __forceinline__ uint32_t *publish_words(const Params &p) {
  return reinterpret_cast<uint32_t *>(p.tp_unicast + p.tp_publish_offset);
}
__device__ __forceinline__ uint32_t *consume_words(const Params &p) {
  return reinterpret_cast<uint32_t *>(p.tp_unicast + p.tp_consume_offset);
}
// One request: the mailbox shared with MegaAttention.
__device__ __forceinline__ uint64_t mailbox_offset(const Params &p, int stage, int rank, int token,
                                                   int channel) {
  return p.tp_payload_offset +
         uint64_t((stage * kWorld + rank) * (kTokens * kHidden) + token * kHidden + channel) * 2u;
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

// Per-warp partials of tile t: fold[t][warp][row][token] (token block nb: tokens 8 nb .. 8 nb + 7).
template <int NB>
__device__ __forceinline__ void stage_tile(uint8_t *scratch, int t, const float (&run)[NB][4],
                                           int warp, int lane) {
  constexpr int kTileValues = kTileRows * kTokens;
  float *w = reinterpret_cast<float *>(scratch + kFold) + (t * kConsumerWarps + warp) * kTileValues;
  const int g = lane >> 2, t2 = (lane & 3) * 2;
#pragma unroll
  for (int nb = 0; nb < NB; ++nb) {
    w[g * kTokens + 8 * nb + t2] = run[nb][0];
    w[g * kTokens + 8 * nb + t2 + 1] = run[nb][1];
    w[(g + 8) * kTokens + 8 * nb + t2] = run[nb][2];
    w[(g + 8) * kTokens + 8 * nb + t2 + 1] = run[nb][3];
  }
}

// Fold the three tiles' per-warp partials in warp order, round to BF16 and publish the
// 6 kTokens output vectors (3 tiles x kTokens x 2 halves of 8 channels) with one barrier pair.
// stage[g]: publish generation of 128-channel group g of this CTA's channels (first, last).
__device__ __forceinline__ void publish_tiles(const Params &p, uint8_t *scratch, int cta,
                                              const int (&stage)[2], int tid) {
  float *fold = reinterpret_cast<float *>(scratch + kFold);
  __nv_bfloat16 *out = reinterpret_cast<__nv_bfloat16 *>(scratch + kOut);
  constexpr int kTileValues = kTileRows * kTokens;
  consumer_sync();
  for (int v = tid; v < kWoTilesPerCta * kTileValues; v += kConsumerThreads) {
    const int t = v / kTileValues, idx = v % kTileValues; // idx = row * kTokens + token
    float sum = 0.f;
#pragma unroll
    for (int k = 0; k < kConsumerWarps; ++k)
      sum = __fadd_rn(sum, fold[(t * kConsumerWarps + k) * kTileValues + idx]);
    out[(t * kTokens + idx % kTokens) * kTileRows + idx / kTokens] = __float2bfloat16_rn(sum);
  }
  consumer_sync();
  if (tid < kWoTilesPerCta * kTokens * 2) {
    const int t = tid / (kTokens * 2), token = (tid / 2) % kTokens, half = tid & 1;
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
  constexpr uint64_t kRankBytes = uint64_t(kTokens) * kHidden * 2;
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
  // The shared mailbox's consume generations.
  if (tid < mailbox::kOwnersPerToken)
    consume_words(p)[token * mailbox::kOwnersPerToken + tid] =
        uint32_t((stage + 1) % mailbox::kGenerations);
}

} // namespace mega_attention_b1_2::MEGA_ATTENTION_NS::oproj
