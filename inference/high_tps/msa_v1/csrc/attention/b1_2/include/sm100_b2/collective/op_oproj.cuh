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

namespace attention_b1_2::ATTENTION_NS::oproj {

constexpr uint32_t kOut = 0;       // bf16 [3 tiles][kTokens][16 channels]
constexpr uint32_t kWarpSq = kBatch == 1 ? 1024 : 1536;  // f32 [8 warps]
constexpr uint32_t kFold = 2048;   // f32 [3 tiles][8 warps][16 rows][kTokens]
constexpr uint32_t kPayload = kBatch == 1 ? 16384 : 26624;  // e4m3 [kTokens][2048] fragment order
// The O payload rows are padded by 32 bytes: the eight tokens a warp's B-fragment load touches start in
// different bank groups (a 2048-byte row stride put all of them on the same eight banks: 8-way conflicts).
constexpr uint32_t kPayStride = kAttnK + 32;
constexpr uint32_t kScale = kPayload + kTokens * kPayStride;  // u8 [kTokens][64]
static_assert(kOut + kWoTilesPerCta * kTokens * kTileRows * 2 <= kWarpSq && kWarpSq + 32 <= kFold &&
                  kFold + kWoTilesPerCta * kConsumerWarps * kTileRows * kTokens * 4 <= kPayload &&
                  kScale + kTokens * (kAttnK / 32) <= kScratchBytes,
              "OPROJ scratch regions are disjoint and fit");
constexpr uint32_t kEmptyPair = (uint32_t(mailbox::kEmpty) << 16) | mailbox::kEmpty;
// FINAL: one CTA per token, one thread per 8-channel vector of the token (kHidden / 8 = 768 threads, 24 warps): each
// thread polls one vector per rank, so a round of the poll and the residual / norm arithmetic after the last vector
// lands are a third of the 256-thread form's.
constexpr int kFinalThreads = kHidden / 8;
constexpr int kFinalWarps = kFinalThreads / 32;
__device__ __forceinline__ void final_sync() { asm volatile("bar.sync 1, %0;" ::"n"(kFinalThreads) : "memory"); }

__device__ __forceinline__ uint32_t *publish_words(const Params &p) {
  return reinterpret_cast<uint32_t *>(p.tp_unicast + p.tp_publish_offset);
}
__device__ __forceinline__ uint32_t *consume_words(const Params &p) {
  return reinterpret_cast<uint32_t *>(p.tp_unicast + p.tp_consume_offset);
}
// One request: the mailbox shared with MegaAttention. Two or more: the ring's multi-token mailbox
// (tokens stride kMtTokens; generation = this CTA's call count modulo 3, see params.cuh).
__device__ __forceinline__ uint64_t mailbox_offset(const Params &p, int stage, int rank, int token,
                                                   int channel) {
  if constexpr (kBatch == 1)
    return p.tp_payload_offset +
           uint64_t((stage * kWorld + rank) * (kTokens * kHidden) + token * kHidden + channel) * 2u;
  else
    return p.tp_mt_payload_offset +
           (uint64_t((stage * kWorld + rank) * mailbox::kMtTokens + token) * kHidden + channel) * 2u;
}
__device__ __forceinline__ uint32_t *mt_epoch_word(const Params &p, int cta) {
  return reinterpret_cast<uint32_t *>(p.tp_unicast + p.tp_mt_epoch_offset) + cta;
}
__device__ __forceinline__ uint32_t sanitize(uint32_t w) {
  if ((w & 0xffffu) == mailbox::kEmpty) w &= 0xffff0000u;
  if ((w >> 16) == mailbox::kEmpty) w &= 0x0000ffffu;
  return w;
}
__device__ __forceinline__ bool incomplete(uint32_t w) {
  return (w & 0xffffu) == mailbox::kEmpty || (w >> 16) == mailbox::kEmpty;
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
__device__ __forceinline__ void stage_tile(uint8_t *scratch, int t, const float (&run)[NB][4], int warp, int lane) {
  constexpr int kTileValues = kTileRows * kTokens;
  float *w = reinterpret_cast<float *>(scratch + kFold) + (t * kConsumerWarps + warp) * kTileValues;
  const int g = lane >> 2, t2 = (lane & 3) * 2, sw = proj::fold_swizzle(g);
#pragma unroll
  for (int nb = 0; nb < NB; ++nb) {
    *reinterpret_cast<float2 *>(w + g * kTokens + ((8 * nb + t2) ^ sw)) = make_float2(run[nb][0], run[nb][1]);
    *reinterpret_cast<float2 *>(w + (g + 8) * kTokens + ((8 * nb + t2) ^ sw)) = make_float2(run[nb][2], run[nb][3]);
  }
}

// Fold the three tiles' per-warp partials in warp order, round to BF16 and publish the
// 6 kTokens output vectors (3 tiles x kTokens x 2 halves of 8 channels) with one barrier pair.
// stage[g]: publish generation of 128-channel group g of this CTA's channels (first, last); one
// generation for both groups with the multi-token mailbox.
__device__ __forceinline__ void publish_tiles(const Params &p, uint8_t *scratch, int cta,
                                              const int (&stage)[2], int tid) {
  float *fold = reinterpret_cast<float *>(scratch + kFold);
  __nv_bfloat16 *out = reinterpret_cast<__nv_bfloat16 *>(scratch + kOut);
  constexpr int kTileValues = kTileRows * kTokens;
  consumer_sync();
  for (int v = tid; v < kWoTilesPerCta * kTileValues; v += kConsumerThreads) {
    const int t = v / kTileValues, idx = v % kTileValues;  // idx = row * kTokens + token
    const int row = idx / kTokens, at = row * kTokens + ((idx % kTokens) ^ proj::fold_swizzle(row));
    float sum = 0.f;
#pragma unroll
    for (int k = 0; k < kConsumerWarps; ++k) sum = __fadd_rn(sum, fold[(t * kConsumerWarps + k) * kTileValues + at]);
    out[(t * kTokens + idx % kTokens) * kTileRows + idx / kTokens] = __float2bfloat16_rn(sum);
  }
  consumer_sync();
  // Eight threads per token, the first six storing its 3 tiles x 2 halves: a warp stores four tokens' 96 contiguous
  // bytes each (the six 16-byte vectors of one token are adjacent in its mailbox row).
  const int token = tid >> 3, c = tid & 7;
  if (token < kTokens && c < kWoTilesPerCta * 2) {
    const int t = c >> 1, half = c & 1;
    const int tile = cta * kWoTilesPerCta + t;
    const int channel = tile * kTileRows + half * 8;
    const int first_group = (cta * kWoTilesPerCta * kTileRows) / mailbox::kOutputTileChannels;
    const int st = stage[channel / mailbox::kOutputTileChannels == first_group ? 0 : 1];
    const uint4 value = *reinterpret_cast<const uint4 *>(out + (t * kTokens + token) * kTileRows + half * 8);
    multicast_store(reinterpret_cast<uint64_t>(p.tp_multicast) +
                        mailbox_offset(p, st, p.tp_rank, token, channel),
                    value);
    // The store pushed out at system scope right away (instead of at the grid's completion flush), so the OPROJ
    // stage completes as soon as its last CTA exits and FINAL's wait returns without that flush.
    asm volatile("fence.acq_rel.sys;" ::: "memory");
  }
}

// ---- FINAL ---------------------------------------------------------------------------
// FP32 a + b / FP32 a * a + b with a BF16 operand taken directly from one half of a packed word (exact
// conversion, one IEEE RN rounding: the same result as unpacking to FP32 first, without the unpack).
__device__ __forceinline__ float add_bf16_lo(uint32_t w, float c) {
  float d;
  asm("{\n\t.reg .b16 l, h;\n\tmov.b32 {l, h}, %1;\n\tadd.rn.f32.bf16 %0, l, %2;\n\t}" : "=f"(d) : "r"(w), "f"(c));
  return d;
}
__device__ __forceinline__ float add_bf16_hi(uint32_t w, float c) {
  float d;
  asm("{\n\t.reg .b16 l, h;\n\tmov.b32 {l, h}, %1;\n\tadd.rn.f32.bf16 %0, h, %2;\n\t}" : "=f"(d) : "r"(w), "f"(c));
  return d;
}
__device__ __forceinline__ float sq_bf16_lo(uint32_t w, float c) {
  float d;
  asm("{\n\t.reg .b16 l, h;\n\tmov.b32 {l, h}, %1;\n\tfma.rn.f32.bf16 %0, l, l, %2;\n\t}" : "=f"(d) : "r"(w), "f"(c));
  return d;
}
__device__ __forceinline__ float sq_bf16_hi(uint32_t w, float c) {
  float d;
  asm("{\n\t.reg .b16 l, h;\n\tmov.b32 {l, h}, %1;\n\tfma.rn.f32.bf16 %0, h, h, %2;\n\t}" : "=f"(d) : "r"(w), "f"(c));
  return d;
}

// The body runs twice (one rolled copy of the code): a dry pass right away (no polling, no global stores, its
// results unused) brings the post-poll code into the instruction cache while the CTA would only wait for the
// peers' rows; the real pass then runs its residual / norm code warm the moment the last row lands.
// FINAL stage kernel: the dry pass (inputs only) runs before griddepcontrol.wait, the real pass after it (the
// local OPROJ stage kernel has completed; the poll then waits only for the other ranks' rows).
// Per-call state words one FINAL thread advances right after the stage's griddepcontrol.wait (every reader of this
// call has completed then), their new values computed from loads issued before the wait (the words are written only
// by FINAL stages, the last of the previous call completed before this call's first stage): a generation / publish
// word and, on one thread, the call epoch. No dependent load-store chain at the stage's tail.
struct StateAdvance {
  uint32_t *word = nullptr;
  uint32_t value = 0u;
  uint64_t *epoch = nullptr;
  uint64_t epoch_value = 0ull;
  __device__ __forceinline__ void store() const {
    if (word != nullptr) *word = value;
    if (epoch != nullptr) *epoch = epoch_value;
  }
};

template <bool kDiag>
__device__ __forceinline__ void final_token(const Params &p, const Deadline<kDiag> &dl, uint8_t *scratch,
                                            int token, int stage, int tid, int warp, int lane,
                                            const StateAdvance &adv) {
  float *warp_sq = reinterpret_cast<float *>(scratch + kWarpSq);
  constexpr int kVec = kHidden / 8;                       // 768 vectors per token
  constexpr int kPer = kVec / kFinalThreads;             // 1
  static_assert(kVec % kFinalThreads == 0, "whole vectors per FINAL thread");
  const uint64_t unicast = reinterpret_cast<uint64_t>(p.tp_unicast);
  // Inputs first (they do not depend on any rank), then poll all 3 x 4 mailbox vectors at
  // once so a slow peer costs one wait, not one per vector.
  uint4 res[kPer], peer[kPer][kWorld];
  float g1[kPer][8];  // 1 + gamma of the post-attention norm, ready before any rank lands
#pragma unroll
  for (int i = 0; i < kPer; ++i) {
    const int channel = (tid + i * kFinalThreads) * 8;
    res[i] = ldg_nc_128(p.layer_input + size_t(token) * kHidden + channel);
    const uint4 gam = ldg_nc_128(p.post_norm + channel);
    const uint32_t gw[4] = {gam.x, gam.y, gam.z, gam.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      g1[i][2 * j] = add_bf16_lo(gw[j], 1.f);
      g1[i][2 * j + 1] = add_bf16_hi(gw[j], 1.f);
    }
#pragma unroll
    for (int r = 0; r < kWorld; ++r) peer[i][r] = make_uint4(0u, 0u, 0u, 0u);
  }
#pragma unroll 1
  for (int pass = 0; pass < 2; ++pass) {
    const bool real = pass != 0;
    if (real) {
      griddep_sync();  // after the OPROJ stage of this call (and every earlier stage)
      trace<kDiag>(p, 15, tid);  // diag: FINAL past griddepcontrol.wait (printed as combine_math, rows 128..)
      adv.store();     // this thread's share of the per-call state advance
    }
    uint32_t pending = real ? (1u << (kPer * kWorld)) - 1u : 0u;
    while (__any_sync(0xffffffffu, pending != 0u)) {  // warp-uniform rounds (no divergent spin)
#pragma unroll
      for (int i = 0; i < kPer; ++i)
#pragma unroll
        for (int r = 0; r < kWorld; ++r)
          if (pending & (1u << (i * kWorld + r)))
            peer[i][r] = ld_volatile_128(unicast + mailbox_offset(p, stage, r, token,
                                                                  (tid + i * kFinalThreads) * 8));
      // A vector has landed when none of its four words is still the empty pair: every 32-bit word is single-copy
      // atomic (the multicast store and this load are four 32-bit accesses), a published word never holds the 0x8000
      // sentinel in either half (sanitized), and a cleared word is exactly the pair; so one compare per word.
#pragma unroll
      for (int i = 0; i < kPer; ++i)
#pragma unroll
        for (int r = 0; r < kWorld; ++r) {
          const uint4 v = peer[i][r];
          if (v.x != kEmptyPair && v.y != kEmptyPair && v.z != kEmptyPair && v.w != kEmptyPair)
            pending &= ~(1u << (i * kWorld + r));
        }
      if (pending) dl.check(p, 0x600u + token, uint64_t(pending), uint64_t(stage));
    }
    if (real) trace<kDiag>(p, 26, tid);  // diag: every rank's vectors of this thread arrived (printed as oproj_ready)
    // Clear only the local copies (the data is in registers): issued first so these stores drain under
    // the residual / norm arithmetic; three generations separate reuse from a peer's publish, and the
    // consume word advances only after the final barrier.
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
      const int channel = (tid + i * kFinalThreads) * 8;
#pragma unroll
      for (int r = 0; r < kWorld; ++r)
        if (real)
          asm volatile("st.volatile.global.v4.u32 [%0], {%1,%1,%1,%1};" ::"l"(
                           unicast + mailbox_offset(p, stage, r, token, channel)),
                       "r"(kEmptyPair)
                       : "memory");
    }
    // Per element: ((((0 + rank 0) + rank 1) + rank 2) + rank 3) + residual in FP32 (RN), rounded to BF16 (x),
    // and sq += x * x; the BF16 operands are read straight from their packed words (add / fma .f32.bf16).
    uint32_t xw[kPer][4];  // x as BF16 pairs
    float sq = 0.f;
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
      const int channel = (tid + i * kFinalThreads) * 8;
      const uint32_t rw[4] = {res[i].x, res[i].y, res[i].z, res[i].w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float lo = 0.f, hi = 0.f;
#pragma unroll
        for (int r = 0; r < kWorld; ++r) {
          const uint32_t w = j == 0 ? peer[i][r].x : j == 1 ? peer[i][r].y : j == 2 ? peer[i][r].z : peer[i][r].w;
          lo = add_bf16_lo(w, lo);
          hi = add_bf16_hi(w, hi);
        }
        const __nv_bfloat162 pre = __floats2bfloat162_rn(add_bf16_lo(rw[j], lo), add_bf16_hi(rw[j], hi));
        xw[i][j] = *reinterpret_cast<const uint32_t *>(&pre);
        sq = sq_bf16_lo(xw[i][j], sq);
        sq = sq_bf16_hi(xw[i][j], sq);
      }
      if (real)
        *reinterpret_cast<uint4 *>(p.attention_residual + size_t(token) * kHidden + channel) =
            make_uint4(xw[i][0], xw[i][1], xw[i][2], xw[i][3]);
    }
    sq = warp_sum(sq);
    if (lane == 0) warp_sq[warp] = sq;
    final_sync();
    float total = 0.f;
#pragma unroll
    for (int w = 0; w < kFinalWarps; ++w) total = __fadd_rn(total, warp_sq[w]);
    const float inv = rsqrtf(__fadd_rn(__fdiv_rn(total, float(kHidden)), p.post_eps));
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
      const int channel = (tid + i * kFinalThreads) * 8;
      uint32_t outw[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const __nv_bfloat162 n = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(bf16_lo(xw[i][j]), inv), g1[i][2 * j]),
                                                       __fmul_rn(__fmul_rn(bf16_hi(xw[i][j]), inv), g1[i][2 * j + 1]));
        outw[j] = *reinterpret_cast<const uint32_t *>(&n);
      }
      if (real)
        *reinterpret_cast<uint4 *>(p.post_attention_norm + size_t(token) * kHidden + channel) =
            make_uint4(outw[0], outw[1], outw[2], outw[3]);
    }
    final_sync();
  }
  // The shared mailbox's consume generations (the multi-token mailbox has none).
  if constexpr (kBatch == 1) {
    if (tid < mailbox::kOwnersPerToken)
      consume_words(p)[token * mailbox::kOwnersPerToken + tid] = uint32_t((stage + 1) % mailbox::kGenerations);
  }
}

}  // namespace attention_b1_2::ATTENTION_NS::oproj
