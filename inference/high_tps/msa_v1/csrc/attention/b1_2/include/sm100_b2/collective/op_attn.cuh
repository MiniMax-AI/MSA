/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// ATTN + COMBINE. CTA (row, slot) computes one selected page for the 16 local heads:
// S^T = QMUL4(K) . Q^T, P = exp2(s c - m c + log2 448) -> E4M3, l = sum of FP32 P,
// O = P . QMUL4(V), and publishes the unnormalized BF16(O * scale_v) with (m, l). The
// last of a row's 16 splits merges them in slot order and writes the MXFP8 output
// (MegaAttention numerics: sm100_m3_decode_attention_softmax.hpp, ..._output_epilogue.hpp).
#pragma once

#include "op_score.cuh"

namespace attention_b1_2::ATTENTION_NS::attn {

constexpr uint32_t kWarpMax = 0;    // f32 [8 warps][16 heads]
constexpr uint32_t kWarpSum = 512;  // f32 [8 warps][16 heads]
constexpr uint32_t kP = 2048;       // e4m3 [16 heads][128 keys], 16-byte chunks XOR head & 7
constexpr uint32_t kV = 4096;       // e4m3 [128 keys][128 dims], 16-byte chunks XOR key & 7
constexpr uint32_t kFlags = kV + 16384;  // u32 [4]
constexpr uint32_t kQStage = 24576;  // uint2 [32 lanes][8]: Q fragments handed over by warp 0
static_assert(kQStage >= kFlags + 16 && kQStage + 2048 <= kScratchBytes, "Q staging fits the scratch");
constexpr uint32_t kCombineW = 0;  // f32 [2][16 slots]: (m, l) of the merged head
constexpr uint32_t kCombineO = 20480;  // uint4 [16 splits][16 dim groups]: polled split partials of one head
constexpr uint32_t kOBlock = 1024;     // u32 [33]: this head's O image block (fragment order + scales)
static_assert(kCombineO >= kV + 16384 && kCombineO + 4096 <= kQStage, "combine staging is free during COMBINE");

// Two requests: the split of request h runs on warps 4 h .. 4 h + 3 with its own staging, concurrently
// with the other request's split (offsets inside the half's block of kHalfBytes at h * kHalfBytes).
constexpr uint32_t kHalfMax = 0;      // f32 [8 key blocks][16 heads]
constexpr uint32_t kHalfSum = 512;    // f32 [8 key blocks][16 heads]
constexpr uint32_t kHalfP = 1024;     // e4m3 [16 heads][128 keys], 16-byte chunks XOR head & 7
constexpr uint32_t kHalfV = 3072;     // e4m3 [128 keys][128 dims], 16-byte chunks XOR key & 7
constexpr uint32_t kHalfQ = 19456;    // uint2 [32 lanes][8]: Q fragments handed over by the half's warp 0
constexpr uint32_t kHalfBytes = 21504;  // 128-byte multiple: the swizzled rows keep their bank pattern
static_assert(kBatch == 1 || 2 * kHalfBytes <= kScratchBytes, "both halves' staging fits the scratch");
// Two requests: COMBINE merges head s of row r of both requests at once (request b's staging below).
constexpr uint32_t kPairW = 0;       // f32 [2][2][16]: (m, l) of request b's splits at kPairW + 128 b
constexpr uint32_t kPairBlock = 1024;  // u32 [2][64]: request b's O image block at kPairBlock + 256 b
constexpr uint32_t kPairO = 4096;    // uint4 [2][16 splits][16 dim groups] at kPairO + 4096 b
static_assert(kBatch == 1 || kPairO + 2 * 4096 <= kScratchBytes, "pair staging fits the scratch");
// TAC: a split's unnormalized BF16 partials [16 heads][128 dims] and (m, l) [16 heads] (at kImgStats) stay in this
// CTA's shared memory (the split image, kSplitsPerCta per CTA at kImgStride); the row's cluster merges the 16 images
// through DSMEM.
constexpr uint32_t kImgStats = kHeads * kHeadDim * 2;
constexpr uint32_t kImgBytes = kImgStats + kHeads * 8;
constexpr uint32_t kImgStride = (kImgBytes + 127u) / 128u * 128u;
constexpr int kSplitsPerCta = 4;

// Named barrier of request h's four warps (8 + h; 6 / 7 are the COMBINE merge groups).
__device__ __forceinline__ void half_sync(int h) {
  asm volatile("bar.sync %0, %1;" ::"r"(8 + h), "n"(4 * 32) : "memory");
}

struct KvInfo {
  int logical;
  int valid;
};

__device__ __forceinline__ __nv_bfloat16 *part_o(const Params &p, int row, int slot) {
  return reinterpret_cast<__nv_bfloat16 *>(p.arena + arena::kAttnO) +
         (size_t(row) * kTopK + slot) * (kHeads * kHeadDim);
}
__device__ __forceinline__ float2 *part_stats(const Params &p, int row, int slot) {
  return reinterpret_cast<float2 *>(p.arena + arena::kAttnStats) + (size_t(row) * kTopK + slot) * kHeads;
}
__device__ __forceinline__ uint8_t *rec_o(const Params &p, int row, int split, int head, int pair) {
  return p.arena + arena::kSplitORec + (((size_t(row) * kTopK + split) * kHeads + head) * (kHeadDim / 2) + pair) * 8;
}
__device__ __forceinline__ uint8_t *rec_stat(const Params &p, int row, int split, int head) {
  return p.arena + arena::kSplitStatRec + ((size_t(row) * kTopK + split) * kHeads + head) * 16;
}

// Logical page of (row, slot) when it is known without TopK: every slot of a row that sees
// at most 16 pages, and slot 15 (the local page) otherwise. Returns false when TopK decides.
__device__ __forceinline__ bool static_page(int kv, int row, int slot, int &logical) {
  const int visible = visible_pages(kv, row);
  if (visible <= kTopK) {
    logical = slot < visible ? slot : -1;
    return true;
  }
  if (slot == kTopK - 1) {
    logical = visible - 1;
    return true;
  }
  return false;
}

// V page (128 keys x 64 packed bytes + 8 scale bytes per key) -> E4M3 [key][128] in smem.
__device__ __forceinline__ void dequant_v(uint32_t slot, uint32_t v_smem, int tid) {
  const int key = tid >> 1, half = tid & 1;
  const uint32_t src = slot + kKvVData + key * 64 + half * 32;
  const uint4 lo = lds_128(src), hi = lds_128(src + 16);
  const uint2 sc = lds_64(slot + kKvVScale + key * 8);
  const uint32_t packed[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t s = broadcast_scale_byte(sc, 4 * half + j);
    uint4 out;
    out.x = qmul4(uint16_t(packed[2 * j]), s);
    out.y = qmul4(uint16_t(packed[2 * j] >> 16), s);
    out.z = qmul4(uint16_t(packed[2 * j + 1]), s);
    out.w = qmul4(uint16_t(packed[2 * j + 1] >> 16), s);
    const int chunk = 4 * half + j;
    sts_128(v_smem + key * 128 + (uint32_t(chunk ^ (key & 7)) << 4), out);
  }
}

// One split. q: Q[row] B fragments for heads 0..7 (q0) and 8..15 (q1).
__device__ __forceinline__ void split_compute(const Params &p, uint8_t *scratch, uint32_t slot,
                                              const KvInfo &info, int row, int split,
                                              const uint2 (&q0)[4], const uint2 (&q1)[4], int tid,
                                              int warp, int lane, uint32_t tag) {
  float *warp_max_s = reinterpret_cast<float *>(scratch + kWarpMax);
  float *warp_sum_s = reinterpret_cast<float *>(scratch + kWarpSum);
  const uint32_t p_smem = smem_u32(scratch + kP), v_smem = smem_u32(scratch + kV);
  const float c = p.softmax_log2_scale;
  dequant_v(slot, v_smem, tid);

  // S^T: warp w owns keys 16w .. 16w+15; acc[nt] covers heads 8nt .. 8nt+7.
  score::PageFrag f;
  score::load_page_frag(slot + kKvKData, warp * 16, lane, f);
  float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  uint4 kfrag[4];
  score::page_a_frags(f, lane, kfrag);
  {
    // Explicit f16 HMMA pairs (the lowering of the e4m3 MMA) chained through the FP32 accumulator;
    // the K fragments are unpacked once for both query tiles.
    HalfB qh0[4], qh1[4];
#pragma unroll
    for (int kc = 0; kc < 4; ++kc) {
      qh0[kc] = half_b(q0[kc].x, q0[kc].y);
      qh1[kc] = half_b(q1[kc].x, q1[kc].y);
    }
#pragma unroll
    for (int kc = 0; kc < 4; ++kc) {
      qmma_h(acc[0], kfrag[kc], qh0[kc]);
      qmma_h(acc[1], kfrag[kc], qh1[kc]);
    }
  }
  const int key0 = warp * 16 + (lane >> 2), key1 = key0 + 8;
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    if (key0 >= info.valid) acc[nt][0] = acc[nt][1] = -3.402823466e+38f;
    if (key1 >= info.valid) acc[nt][2] = acc[nt][3] = -3.402823466e+38f;
  }
  // Per-head maximum: lanes with equal lane & 3 share heads.
  float mx[2][2];
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      float m = fmaxf(acc[nt][e], acc[nt][e + 2]);
#pragma unroll
      for (int o = 4; o <= 16; o <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
      mx[nt][e] = m;
    }
  }
  if (lane < 4) {
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      warp_max_s[warp * kHeads + 8 * nt + 2 * lane] = mx[nt][0];
      warp_max_s[warp * kHeads + 8 * nt + 2 * lane + 1] = mx[nt][1];
    }
  }
  consumer_sync();
  float head_max[2][2];
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int h = 8 * nt + 2 * (lane & 3) + e;
      float m = warp_max_s[h];
#pragma unroll
      for (int w = 1; w < kConsumerWarps; ++w) m = fmaxf(m, warp_max_s[w * kHeads + h]);
      head_max[nt][e] = m;
    }
  }
  // P (FP32 for the sum, E4M3 for the PV MMA).
  float sum[2][2];
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const float bias = __fmaf_rn(head_max[nt][e], -c, 8.807354922057604f);
      const float p0 = ex2_approx(__fmaf_rn(acc[nt][e], c, bias));
      const float p1 = ex2_approx(__fmaf_rn(acc[nt][e + 2], c, bias));
      const int h = 8 * nt + 2 * (lane & 3) + e;
      const uint16_t pk = f32x2_to_e4m3x2(p0, p1);
      const uint32_t rowbase = p_smem + h * 128;
      sts_u8(rowbase + (uint32_t(((key0 >> 4) ^ (h & 7)) << 4) | (key0 & 15)), pk & 0xffu);
      sts_u8(rowbase + (uint32_t(((key1 >> 4) ^ (h & 7)) << 4) | (key1 & 15)), pk >> 8);
      float s = __fadd_rn(p0, p1);
#pragma unroll
      for (int o = 4; o <= 16; o <<= 1) s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, o));
      sum[nt][e] = s;
    }
  }
  if (lane < 4) {
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      warp_sum_s[warp * kHeads + 8 * nt + 2 * lane] = sum[nt][0];
      warp_sum_s[warp * kHeads + 8 * nt + 2 * lane + 1] = sum[nt][1];
    }
  }
  consumer_sync();  // P image, V image and the per-warp sums are complete

  // O = P . V: warp w owns dims 16w .. 16w+15 (two n8 tiles), K = 128 keys.
  float o[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
  for (int kc = 0; kc < 4; ++kc) {
    const int prow = (lane & 7) + 8 * ((lane >> 3) & 1);
    const int pchunk = 2 * kc + (lane >> 4);
    const uint4 a = ldsm_x4(p_smem + prow * 128 + (uint32_t(pchunk ^ (prow & 7)) << 4));
    const int key = 32 * kc + lane;
    const uint4 b = ldsm_32x16_trans_b8(v_smem + key * 128 + (uint32_t(warp ^ (key & 7)) << 4));
    qmma_h(o[0], a, half_b(b.x, b.z));
    qmma_h(o[1], a, half_b(b.y, b.w));
  }
  // Unnormalized BF16 partials and (m, l) as tagged records (value and tag in one atomic store).
  const int g = lane >> 2, t2 = (lane & 3) * 2;
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    const int d = warp * 16 + nt * 8 + t2;
    const __nv_bfloat162 lo = __floats2bfloat162_rn(__fmul_rn(o[nt][0], p.v_out_scale), __fmul_rn(o[nt][1], p.v_out_scale));
    const __nv_bfloat162 hi = __floats2bfloat162_rn(__fmul_rn(o[nt][2], p.v_out_scale), __fmul_rn(o[nt][3], p.v_out_scale));
    st_rec64(rec_o(p, row, split, g, d / 2), *reinterpret_cast<const uint32_t *>(&lo), tag);
    st_rec64(rec_o(p, row, split, g + 8, d / 2), *reinterpret_cast<const uint32_t *>(&hi), tag);
  }
  if (tid < kHeads) {
    float l = 0.f;
#pragma unroll
    for (int w = 0; w < kConsumerWarps; ++w) l = __fadd_rn(l, warp_sum_s[w * kHeads + tid]);
    float m = warp_max_s[tid];
#pragma unroll
    for (int w = 1; w < kConsumerWarps; ++w) m = fmaxf(m, warp_max_s[w * kHeads + tid]);
    st_rec(rec_stat(p, row, split, tid), __float_as_uint(m), __float_as_uint(l), 0u, tag);
  }
}

// An empty split publishes m = -FLT_MAX, l = 0 and zero partials (the COMBINE reads every record).
__device__ __forceinline__ void split_empty(const Params &p, int row, int split, int tid, uint32_t tag) {
  for (int i = tid; i < kHeads * (kHeadDim / 2); i += kConsumerThreads)
    st_rec64(rec_o(p, row, split, i / (kHeadDim / 2), i % (kHeadDim / 2)), 0u, tag);
  if (tid < kHeads) st_rec(rec_stat(p, row, split, tid), __float_as_uint(-3.402823466e+38f), 0u, 0u, tag);
}

// Two requests: one split on the four warps of request h (ht = thread in the half, hw = warp in the
// half), concurrently with the other request's split. Per element the arithmetic of split_compute:
// warp hw covers the 16-key blocks 2 hw and 2 hw + 1 (split_compute's warps 2 hw, 2 hw + 1) and the
// dims 32 hw .. 32 hw + 31; the per-block maxima / sums are folded over the eight blocks in the
// same order, so the partials and (m, l) are those of split_compute.
__device__ __forceinline__ void split_compute_half(const Params &p, uint8_t *hs, uint32_t slot, const KvInfo &info,
                                                   int row, int split, const uint2 (&q0)[4], const uint2 (&q1)[4],
                                                   int ht, int hw, int lane, int h, uint32_t tag) {
  float *warp_max_s = reinterpret_cast<float *>(hs + kHalfMax);
  float *warp_sum_s = reinterpret_cast<float *>(hs + kHalfSum);
  const uint32_t p_smem = smem_u32(hs + kHalfP), v_smem = smem_u32(hs + kHalfV);
  const float c = p.softmax_log2_scale;
  {
    // V dequant: thread ht owns key ht (both 64-dim halves of dequant_v).
    const int key = ht;
    const uint2 sc = lds_64(slot + kKvVScale + key * 8);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const uint32_t src = slot + kKvVData + key * 64 + half * 32;
      const uint4 lo = lds_128(src), hi = lds_128(src + 16);
      const uint32_t packed[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t s = broadcast_scale_byte(sc, 4 * half + j);
        uint4 out;
        out.x = qmul4(uint16_t(packed[2 * j]), s);
        out.y = qmul4(uint16_t(packed[2 * j] >> 16), s);
        out.z = qmul4(uint16_t(packed[2 * j + 1]), s);
        out.w = qmul4(uint16_t(packed[2 * j + 1] >> 16), s);
        const int chunk = 4 * half + j;
        sts_128(v_smem + key * 128 + (uint32_t(chunk ^ (key & 7)) << 4), out);
      }
    }
  }
  HalfB qh0[4], qh1[4];
#pragma unroll
  for (int kc = 0; kc < 4; ++kc) {
    qh0[kc] = half_b(q0[kc].x, q0[kc].y);
    qh1[kc] = half_b(q1[kc].x, q1[kc].y);
  }
  // S^T of key blocks 2 hw + kt; acc[kt][nt] covers heads 8 nt .. 8 nt + 7.
  float acc[2][2][4];
#pragma unroll
  for (int kt = 0; kt < 2; ++kt) {
    score::PageFrag f;
    score::load_page_frag(slot + kKvKData, (2 * hw + kt) * 16, lane, f);
    uint4 kfrag[4];
    score::page_a_frags(f, lane, kfrag);
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) acc[kt][nt][0] = acc[kt][nt][1] = acc[kt][nt][2] = acc[kt][nt][3] = 0.f;
#pragma unroll
    for (int kc = 0; kc < 4; ++kc) {
      qmma_h(acc[kt][0], kfrag[kc], qh0[kc]);
      qmma_h(acc[kt][1], kfrag[kc], qh1[kc]);
    }
  }
#pragma unroll
  for (int kt = 0; kt < 2; ++kt) {
    const int key0 = (2 * hw + kt) * 16 + (lane >> 2), key1 = key0 + 8;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      if (key0 >= info.valid) acc[kt][nt][0] = acc[kt][nt][1] = -3.402823466e+38f;
      if (key1 >= info.valid) acc[kt][nt][2] = acc[kt][nt][3] = -3.402823466e+38f;
    }
  }
  // Per-block, per-head maximum: lanes with equal lane & 3 share heads.
#pragma unroll
  for (int kt = 0; kt < 2; ++kt) {
    float mx[2][2];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        float m = fmaxf(acc[kt][nt][e], acc[kt][nt][e + 2]);
#pragma unroll
        for (int o = 4; o <= 16; o <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        mx[nt][e] = m;
      }
    }
    if (lane < 4) {
      const int blk = 2 * hw + kt;
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        warp_max_s[blk * kHeads + 8 * nt + 2 * lane] = mx[nt][0];
        warp_max_s[blk * kHeads + 8 * nt + 2 * lane + 1] = mx[nt][1];
      }
    }
  }
  half_sync(h);
  float head_max[2][2];
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int hd = 8 * nt + 2 * (lane & 3) + e;
      float m = warp_max_s[hd];
#pragma unroll
      for (int w = 1; w < kConsumerWarps; ++w) m = fmaxf(m, warp_max_s[w * kHeads + hd]);
      head_max[nt][e] = m;
    }
  }
  // P (FP32 for the sum, E4M3 for the PV MMA).
#pragma unroll
  for (int kt = 0; kt < 2; ++kt) {
    const int blk = 2 * hw + kt;
    const int key0 = blk * 16 + (lane >> 2), key1 = key0 + 8;
    float sum[2][2];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const float bias = __fmaf_rn(head_max[nt][e], -c, 8.807354922057604f);
        const float p0 = ex2_approx(__fmaf_rn(acc[kt][nt][e], c, bias));
        const float p1 = ex2_approx(__fmaf_rn(acc[kt][nt][e + 2], c, bias));
        const int hd = 8 * nt + 2 * (lane & 3) + e;
        const uint16_t pk = f32x2_to_e4m3x2(p0, p1);
        const uint32_t rowbase = p_smem + hd * 128;
        sts_u8(rowbase + (uint32_t(((key0 >> 4) ^ (hd & 7)) << 4) | (key0 & 15)), pk & 0xffu);
        sts_u8(rowbase + (uint32_t(((key1 >> 4) ^ (hd & 7)) << 4) | (key1 & 15)), pk >> 8);
        float s = __fadd_rn(p0, p1);
#pragma unroll
        for (int o = 4; o <= 16; o <<= 1) s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, o));
        sum[nt][e] = s;
      }
    }
    if (lane < 4) {
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        warp_sum_s[blk * kHeads + 8 * nt + 2 * lane] = sum[nt][0];
        warp_sum_s[blk * kHeads + 8 * nt + 2 * lane + 1] = sum[nt][1];
      }
    }
  }
  half_sync(h);  // P image, V image and the per-block sums are complete

  // O = P . V: warp hw owns the 16-dim chunks 2 hw and 2 hw + 1 (two n8 tiles each), K = 128 keys.
  float o[2][2][4];
#pragma unroll
  for (int cc = 0; cc < 2; ++cc)
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) o[cc][nt][0] = o[cc][nt][1] = o[cc][nt][2] = o[cc][nt][3] = 0.f;
#pragma unroll
  for (int kc = 0; kc < 4; ++kc) {
    const int prow = (lane & 7) + 8 * ((lane >> 3) & 1);
    const int pchunk = 2 * kc + (lane >> 4);
    const uint4 a = ldsm_x4(p_smem + prow * 128 + (uint32_t(pchunk ^ (prow & 7)) << 4));
    const int key = 32 * kc + lane;
#pragma unroll
    for (int cc = 0; cc < 2; ++cc) {
      const uint4 b = ldsm_32x16_trans_b8(v_smem + key * 128 + (uint32_t((2 * hw + cc) ^ (key & 7)) << 4));
      qmma_h(o[cc][0], a, half_b(b.x, b.z));
      qmma_h(o[cc][1], a, half_b(b.y, b.w));
    }
  }
  const int g = lane >> 2, t2 = (lane & 3) * 2;
#pragma unroll
  for (int cc = 0; cc < 2; ++cc) {
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int d = (2 * hw + cc) * 16 + nt * 8 + t2;
      const __nv_bfloat162 lo =
          __floats2bfloat162_rn(__fmul_rn(o[cc][nt][0], p.v_out_scale), __fmul_rn(o[cc][nt][1], p.v_out_scale));
      const __nv_bfloat162 hi =
          __floats2bfloat162_rn(__fmul_rn(o[cc][nt][2], p.v_out_scale), __fmul_rn(o[cc][nt][3], p.v_out_scale));
      st_rec64(rec_o(p, row, split, g, d / 2), *reinterpret_cast<const uint32_t *>(&lo), tag);
      st_rec64(rec_o(p, row, split, g + 8, d / 2), *reinterpret_cast<const uint32_t *>(&hi), tag);
    }
  }
  if (ht < kHeads) {
    float l = 0.f;
#pragma unroll
    for (int w = 0; w < kConsumerWarps; ++w) l = __fadd_rn(l, warp_sum_s[w * kHeads + ht]);
    float m = warp_max_s[ht];
#pragma unroll
    for (int w = 1; w < kConsumerWarps; ++w) m = fmaxf(m, warp_max_s[w * kHeads + ht]);
    st_rec(rec_stat(p, row, split, ht), __float_as_uint(m), __float_as_uint(l), 0u, tag);
  }
}

// ---- Two requests, S^T = K . Q^T on the tensor core (kind::f8f6f4, FP32 accumulation) -------------------------
// Half h's K operand (QMUL4 E4M3 of the page, 128 dims = 32 columns) at TMEM column 64 h, its S^T accumulator
// (128 keys x 16 heads) at 64 h + 32; the Q of the half's row as a 16-row 128B-swizzled B tile at kHalfQ.
constexpr uint32_t kAttnTmemCols = 128;
__host__ __device__ constexpr uint32_t attn_a_col(int h) { return uint32_t(h) * 64u; }
__host__ __device__ constexpr uint32_t attn_d_col(int h) { return uint32_t(h) * 64u + 32u; }
__host__ __device__ constexpr uint32_t attn_o_col(int h) { return uint32_t(h) * 64u + 48u; }
// PV: kind::f8f6f4, D F32 (bits 4-5 = 1), A / B E4M3, A MN-major (transpose A, bit 15), B K-major, N = 16 (bits 17-22:
// N >> 3), M = 128 (bits 24-28: M >> 4).
constexpr uint32_t kPvIdesc = score::kScoreIdesc | (1u << 15);
// The V image [128 keys][128 dims] (128-byte rows, 16-byte chunk c at c ^ (key & 7), 1024-byte aligned atoms) as the
// MN-major 128B-swizzled A operand: dims contiguous within a row (LBO: next 128 dims, unused at M = 128), SBO = 1024
// (next 8 keys); version 1 (bit 46), swizzle mode 2 = 128B (bits 61-63).
__device__ __forceinline__ uint64_t v_desc(uint32_t smem_addr) {
  return uint64_t((smem_addr & 0x3FFFFu) >> 4) | (uint64_t(8192 >> 4) << 16) | (uint64_t(1024 >> 4) << 32) |
         (uint64_t(1) << 46) | (uint64_t(2) << 61);
}
static_assert(kHalfQ % 1024 == 0 && kHalfBytes % 1024 == 0, "the Q tiles keep the 1024-byte swizzle pattern");

// Q of a row as the B tile: q0 = heads 0..7, q1 = heads 8..15 as m16n8k32 B fragments (lane: head lane / 4, dims
// 8 m .. 8 m + 7 for m = 4 kc + lane % 4); head t at 128 t, 16-byte chunk c at c ^ (t & 7). Then the cross-proxy
// fence (tcgen05.mma reads the tile after the half's barrier).
__device__ __forceinline__ void stage_q_tile(uint32_t tile, const uint2 (&q0)[4], const uint2 (&q1)[4], int lane) {
  const int t = lane >> 2;
#pragma unroll
  for (int kc = 0; kc < 4; ++kc) {
    const int m = 4 * kc + (lane & 3);
    const uint32_t a = tile + uint32_t(t) * 128u + (uint32_t((m >> 1) ^ t) << 4) + uint32_t(m & 1) * 8u;
    asm volatile("st.shared.v2.u32 [%0], {%1, %2};" ::"r"(a), "r"(q0[kc].x), "r"(q0[kc].y) : "memory");
    asm volatile("st.shared.v2.u32 [%0], {%1, %2};" ::"r"(a + 1024u), "r"(q1[kc].x), "r"(q1[kc].y) : "memory");
  }
  fence_proxy_async_shared();
}

// 16 consecutive 32-bit columns of this warp's 32 lanes, then the wait.
__device__ __forceinline__ void tmem_ld16(uint32_t taddr, float (&v)[16]) {
  uint32_t r[16];
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, "
      "[%16];\n\ttcgen05.wait::ld.sync.aligned;"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]), "=r"(r[8]),
        "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15])
      : "r"(taddr)
      : "memory");
#pragma unroll
  for (int i = 0; i < 16; ++i) v[i] = __uint_as_float(r[i]);
}

// Reduce 16 per-lane values (one per head) over the warp's 32 lanes: halve the set across lane bits 4..1, then
// combine across bit 0. Lane l ends with the reduction of head head_of_lane(l) (lanes l and l ^ 1 agree).
template <bool kMax>
__device__ __forceinline__ float warp_reduce_heads(const float (&v)[16], int lane) {
  const bool b4 = (lane & 16) != 0, b3 = (lane & 8) != 0, b2 = (lane & 4) != 0, b1 = (lane & 2) != 0;
  auto op = [](float a, float b) { return kMax ? fmaxf(a, b) : __fadd_rn(a, b); };
  float a8[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float send = b4 ? v[i] : v[i + 8], keep = b4 ? v[i + 8] : v[i];
    a8[i] = op(keep, __shfl_xor_sync(0xffffffffu, send, 16));
  }
  float a4[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float send = b3 ? a8[i] : a8[i + 4], keep = b3 ? a8[i + 4] : a8[i];
    a4[i] = op(keep, __shfl_xor_sync(0xffffffffu, send, 8));
  }
  float a2[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const float send = b2 ? a4[i] : a4[i + 2], keep = b2 ? a4[i + 2] : a4[i];
    a2[i] = op(keep, __shfl_xor_sync(0xffffffffu, send, 4));
  }
  const float send = b1 ? a2[0] : a2[1], keep = b1 ? a2[1] : a2[0];
  const float a1 = op(keep, __shfl_xor_sync(0xffffffffu, send, 2));
  return op(a1, __shfl_xor_sync(0xffffffffu, a1, 1));
}
__device__ __forceinline__ int head_of_lane(int lane) {
  return ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 + ((lane >> 1) & 1);
}

// split_compute_half with S^T on the tensor core: every warp of the half dequantizes its 32 keys (QMUL4) into the K
// operand columns, one thread issues the four K32 MMAs against the Q tile (staged at kHalfQ by the half's warp 0)
// and commits them to `bar`; V is dequantized while they run. Each lane then holds the 16 head scores of key
// 32 hw + lane; the softmax (split maximum per head, P = exp2 against it, E4M3 P image, FP32 l) and PV follow as in
// split_compute_half.
template <bool kDiag>
__device__ __forceinline__ void split_compute_half_tc(const Params &p, const Deadline<kDiag> &dl, uint8_t *hs,
                                                      uint32_t slot, const KvInfo &info, uint32_t tmem, uint32_t bar,
                                                      int ht, int hw, int lane, int h, uint32_t img_o,
                                                      uint32_t img_stats) {
  float *warp_max_s = reinterpret_cast<float *>(hs + kHalfMax);
  float *warp_sum_s = reinterpret_cast<float *>(hs + kHalfSum);
  const uint32_t p_smem = smem_u32(hs + kHalfP), v_smem = smem_u32(hs + kHalfV), q_tile = smem_u32(hs + kHalfQ);
  const float c = p.softmax_log2_scale;
  const uint32_t tmem_lanes = tmem + (uint32_t(32 * hw) << 16);
  const int key = 32 * hw + lane;
  {
    // K: key `key`, dims 64 dh .. 64 dh + 63 per pass (the SCORE dequantization of one page row).
#pragma unroll
    for (int dh = 0; dh < 2; ++dh) {
      const uint4 c0 = lds_128(slot + kKvKData + uint32_t(score::swizzled_page_offset(key, 2 * dh)));
      const uint4 c1 = lds_128(slot + kKvKData + uint32_t(score::swizzled_page_offset(key, 2 * dh + 1)));
      const uint32_t sc = lds_u32(slot + kKvKScale + uint32_t(key) * 8u + 4u * uint32_t(dh));
      const uint32_t w[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
      uint32_t o[16];
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const uint32_t s = __byte_perm(sc, 0, g * 0x1111);  // the scale of dims 64 dh + 16 g .. + 15
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const uint32_t word = w[2 * g + (k >> 1)];
          o[4 * g + k] = qmul4(uint16_t((k & 1) ? (word >> 16) : word), s);
        }
      }
      score::tc::st16(tmem_lanes + attn_a_col(h) + uint32_t(16 * dh), o);
    }
    score::tc::wait_st();
  }
  score::tc::fence_before();
  half_sync(h);  // the half's K columns and its Q tile are written
  if (hw == 0) {
    // The half's first warp issues (one elected lane, warp-uniform operands: no per-MMA serialization loop).
    const uint32_t t = __shfl_sync(0xffffffffu, tmem, 0);
    score::tc::fence_after();
#pragma unroll
    for (int s = 0; s < 4; ++s)
      score::tc::mma_f8_warp(t + attn_d_col(h), t + attn_a_col(h) + uint32_t(8 * s),
                             score::b_desc(q_tile + uint32_t(32 * s)), score::kScoreIdesc, s > 0 ? 1u : 0u);
    score::tc::commit_warp(bar);
  }
  {
    // V dequant: thread ht owns key ht (both 64-dim halves of dequant_v), while the MMAs run.
    const int vkey = ht;
    const uint2 sc = lds_64(slot + kKvVScale + vkey * 8);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const uint32_t src = slot + kKvVData + vkey * 64 + half * 32;
      const uint4 lo = lds_128(src), hi = lds_128(src + 16);
      const uint32_t packed[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t s = broadcast_scale_byte(sc, 4 * half + j);
        uint4 out;
        out.x = qmul4(uint16_t(packed[2 * j]), s);
        out.y = qmul4(uint16_t(packed[2 * j] >> 16), s);
        out.z = qmul4(uint16_t(packed[2 * j + 1]), s);
        out.w = qmul4(uint16_t(packed[2 * j + 1] >> 16), s);
        const int chunk = 4 * half + j;
        sts_128(v_smem + vkey * 128 + (uint32_t(chunk ^ (vkey & 7)) << 4), out);
      }
    }
  }
  mbar_wait<kDiag>(p, dl, 0xa00u + uint32_t(h), bar, 0u);
  score::tc::fence_after();
  float sv[16];  // S of key `key`, heads 0..15
  tmem_ld16(tmem_lanes + attn_d_col(h), sv);
  if (key >= info.valid) {
#pragma unroll
    for (int i = 0; i < 16; ++i) sv[i] = -3.402823466e+38f;
  }
  const int hd = head_of_lane(lane);
  {
    // Per-head maximum over the warp's 32 keys: one warp reduction per head (independent, no shuffle tree; the same
    // maximum as fmaxf: NaN inputs ignored, +0 > -0). Lane k < 16 stores head k.
    float m = 0.f;
#pragma unroll
    for (int k = 0; k < kHeads; ++k) {
      float r;
      asm("redux.sync.max.f32 %0, %1, 0xffffffff;" : "=f"(r) : "f"(sv[k]));
      if (lane == k) m = r;
    }
    if (lane < kHeads) warp_max_s[hw * kHeads + lane] = m;
  }
  half_sync(h);
  float pf[16];
  {
    const float4 *wm = reinterpret_cast<const float4 *>(warp_max_s);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float4 m0 = wm[j], m1 = wm[4 + j], m2 = wm[8 + j], m3 = wm[12 + j];
      const float hm[4] = {fmaxf(fmaxf(m0.x, m1.x), fmaxf(m2.x, m3.x)), fmaxf(fmaxf(m0.y, m1.y), fmaxf(m2.y, m3.y)),
                           fmaxf(fmaxf(m0.z, m1.z), fmaxf(m2.z, m3.z)), fmaxf(fmaxf(m0.w, m1.w), fmaxf(m2.w, m3.w))};
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float bias = __fmaf_rn(hm[e], -c, 8.807354922057604f);
        pf[4 * j + e] = ex2_approx(__fmaf_rn(sv[4 * j + e], c, bias));
      }
    }
  }
  // P image (E4M3 [head][key], 16-byte chunks XOR head & 7), then the FP32 l of this warp's keys per head.
#pragma unroll
  for (int i = 0; i < 16; i += 2) {
    const uint16_t pk = f32x2_to_e4m3x2(pf[i], pf[i + 1]);
    sts_u8(p_smem + uint32_t(i) * 128u + ((uint32_t((key >> 4) ^ (i & 7)) << 4) | uint32_t(key & 15)), pk & 0xffu);
    sts_u8(p_smem + uint32_t(i + 1) * 128u + ((uint32_t((key >> 4) ^ ((i + 1) & 7)) << 4) | uint32_t(key & 15)),
           pk >> 8);
  }
  {
    const float l = warp_reduce_heads<false>(pf, lane);
    if ((lane & 1) == 0) warp_sum_s[hw * kHeads + hd] = l;
  }
  // P image and V image as tensor-core operands (generic stores -> async proxy), then the half's barrier.
  fence_proxy_async_shared();
  half_sync(h);  // P image, V image and the per-warp sums are complete
  // O^T = V^T . P^T on the tensor core: A = the V image read MN-major (dims contiguous, 8 keys per 1024-byte atom),
  // B = the P image (K-major heads x keys, like the Q tile); D at column 64 h + 48 (128 dims x 16 heads, FP32). The
  // half's first warp issues (one elected lane, warp-uniform operands).
  if (hw == 0) {
    const uint32_t t = __shfl_sync(0xffffffffu, tmem, 0);
    score::tc::fence_after();
#pragma unroll
    for (int s = 0; s < 4; ++s)
      score::tc::mma_f8_ss_warp(t + attn_o_col(h), v_desc(v_smem + uint32_t(4096 * s)),
                                score::b_desc(p_smem + uint32_t(32 * s)), kPvIdesc, s > 0 ? 1u : 0u);
    score::tc::commit_warp(bar);
  }
  if (ht < kHeads) {
    // (m, l) of the split: the four warps' maxima and sums of head ht (warp order).
    float l = 0.f;
#pragma unroll
    for (int w = 0; w < 4; ++w) l = __fadd_rn(l, warp_sum_s[w * kHeads + ht]);
    float m = warp_max_s[ht];
#pragma unroll
    for (int w = 1; w < 4; ++w) m = fmaxf(m, warp_max_s[w * kHeads + ht]);
    sts_64(img_stats + uint32_t(ht) * 8u, __float_as_uint(m), __float_as_uint(l));
  }
  mbar_wait<kDiag>(p, dl, 0xa10u + uint32_t(h), bar, 1u);
  score::tc::fence_after();
  float ov[16];  // O of dim `dim` (= key index of this lane), heads 0..15
  tmem_ld16(tmem_lanes + attn_o_col(h), ov);
  // Split partials into the image: bf16x2 of dims (2 j, 2 j + 1) per head; an even lane stores heads 0..7 of its
  // dim pair, the odd lane heads 8..15.
  const int dim = key;
  const bool odd = (lane & 1) != 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float send = odd ? ov[i] : ov[i + 8];
    const float recv = __shfl_xor_sync(0xffffffffu, send, 1);
    const float lo = odd ? recv : ov[i], hi = odd ? ov[i + 8] : recv;
    const int head = odd ? i + 8 : i;
    const __nv_bfloat162 v2 = __floats2bfloat162_rn(__fmul_rn(lo, p.v_out_scale), __fmul_rn(hi, p.v_out_scale));
    sts_u32(img_o + uint32_t(head * kHeadDim + (dim & ~1)) * 2u, *reinterpret_cast<const uint32_t *>(&v2));
  }
}

// Two requests: an empty split on the four warps of its request (zero partials, m = -FLT_MAX, l = 0 in its image).
__device__ __forceinline__ void split_empty_half(uint32_t img_o, uint32_t img_stats, int ht) {
  for (int i = ht; i < int(kImgStats / 16); i += 4 * 32) sts_128(img_o + uint32_t(i) * 16u, make_uint4(0u, 0u, 0u, 0u));
  if (ht < kHeads) sts_64(img_stats + uint32_t(ht) * 8u, __float_as_uint(-3.402823466e+38f), 0u);
}

// Heads head0 .. head0 + 3 of `row`: merge the 16 splits in slot order (FP32), then the MXFP8 output of each head.
// All 256 consumer threads call after the cluster barrier that completes every split image of the row; split s is
// image s % kSplitsPerCta of the cluster's CTA s / kSplitsPerCta (DSMEM). Thread (split s = tid / 16, dims
// 8q .. 8q + 7, q = tid % 16) stages those dims of the four heads, threads 0..63 the (m, l) of head head0 + tid / 16
// of split tid % 16 (one round of image reads; each thread then arrives on the next cluster barrier, which the
// caller waits on before the CTA exits); then two passes, pass j: threads 128 b .. 128 b + 127 merge head
// head0 + 2 j + b exactly as the mega kernel's COMBINE (same staging layout, arithmetic and split order).
constexpr int kMergeHeads = 4;
__device__ __forceinline__ void combine_heads_cluster(const Params &p, uint8_t *scratch, uint32_t img, int row,
                                                      int head0, uint32_t tag, int tid) {
  const float c = p.softmax_log2_scale;
  {
    const int s = tid >> 4, q = tid & 15;
    const uint32_t src = cluster_map(img + uint32_t(s % kSplitsPerCta) * kImgStride, uint32_t(s / kSplitsPerCta));
    uint4 *staged = reinterpret_cast<uint4 *>(scratch + kPairO);
    uint4 v[kMergeHeads];
#pragma unroll
    for (int hh = 0; hh < kMergeHeads; ++hh)
      v[hh] = ld_cluster_128(src + uint32_t((head0 + hh) * kHeadDim * 2 + q * 16));
    if (tid < kMergeHeads * kTopK) {
      const int hh = tid >> 4, sp = tid & (kTopK - 1);
      const uint2 ml = ld_cluster_64(cluster_map(img + uint32_t(sp % kSplitsPerCta) * kImgStride,
                                                 uint32_t(sp / kSplitsPerCta)) +
                                     kImgStats + uint32_t(head0 + hh) * 8u);
      float *stats = reinterpret_cast<float *>(scratch + kPairW) + hh * 2 * kTopK;
      stats[sp] = __uint_as_float(ml.x);
      stats[kTopK + sp] = __uint_as_float(ml.y);
    }
#pragma unroll
    for (int hh = 0; hh < kMergeHeads; ++hh) staged[hh * 256 + s * 16 + q] = v[hh];
  }
  cluster_arrive();  // this thread's image reads are complete (the values are staged)
  consumer_sync();
#pragma unroll 1
  for (int pass = 0; pass < kMergeHeads / 2; ++pass) {
    const int b = 2 * pass + (tid >> 7), head = head0 + b;  // b: the head of the four this thread merges
    const int d = tid & (kHeadDim - 1), lane = tid & 31;
    const float *m = reinterpret_cast<const float *>(scratch + kPairW) + b * 2 * kTopK, *l = m + kTopK;
    float M = -3.402823466e+38f;
#pragma unroll
    for (int s = 0; s < kTopK; ++s)
      if (l[s] > 0.f) M = fmaxf(M, m[s]);
    const int sl = lane & (kTopK - 1);
    const float w_mine = l[sl] > 0.f ? ex2_approx(__fmul_rn(c, __fsub_rn(m[sl], M))) : 0.f;
    float L = 0.f, w[kTopK];
#pragma unroll
    for (int s = 0; s < kTopK; ++s) {
      w[s] = __shfl_sync(0xffffffffu, w_mine, s);
      L = l[s] > 0.f ? __fmaf_rn(l[s], w[s], L) : L;
    }
    const float inv_l = L > 0.f ? __frcp_rn(L) : 0.f;
    const uint32_t *words = reinterpret_cast<const uint32_t *>(scratch + kPairO) + b * 1024;  // [split][16][4]
    const int widx = (d >> 3) * 4 + ((d & 7) >> 1);
    float acc = 0.f;
#pragma unroll
    for (int s = 0; s < kTopK; ++s) {
      const uint32_t wd = words[s * 64 + widx];
      const float o = (d & 1) ? bf16_hi(wd) : bf16_lo(wd);
      acc = l[s] > 0.f ? __fmaf_rn(o, w[s], acc) : acc;
    }
    acc = __fmul_rn(acc, inv_l);
    float amax;
    asm("redux.sync.max.abs.f32 %0, %1, 0xffffffff;" : "=f"(amax) : "f"(acc));
    uint32_t code;
    float inv;
    attn_out_scale(amax, code, inv);
    const uint32_t qv = uint32_t(f32x2_to_e4m3x2(__fmul_rn(acc, inv), 0.f) & 0xffu);
    const uint32_t q1 = __shfl_down_sync(0xffffffffu, qv, 1), q2 = __shfl_down_sync(0xffffffffu, qv, 2),
                   q3 = __shfl_down_sync(0xffffffffu, qv, 3);
    const uint32_t word = qv | (q1 << 8) | (q2 << 16) | (q3 << 24);
    uint32_t *block = reinterpret_cast<uint32_t *>(scratch + kPairBlock) + b * 64;
    if ((d & 3) == 0) {
      *reinterpret_cast<uint32_t *>(p.o_out + (size_t(row) * kHeads + head) * kHeadDim + d) = word;
      const int g = d >> 5, k = d & 31;
      block[g * 8 + 2 * ((k & 15) >> 2) + (k >> 4)] = word;
    }
    if (lane == 0) {
      p.o_sf_out[head * 512 + row * 16 + (d >> 5)] = uint8_t(code);
      reinterpret_cast<uint8_t *>(block + 32)[d >> 5] = uint8_t(code);
    }
    asm volatile("bar.sync %0, %1;" ::"r"(6 + (tid >> 7)), "n"(kHeadDim) : "memory");  // this head's four warps
    // The head's block into the plain O image (read by the OPROJ stage with bulk copies): 128 payload bytes at
    // (row, head) of the [token][2048] image, the four group codes at (row, head) of the [token][64] scale image.
    if (d < 8)
      *reinterpret_cast<uint4 *>(p.arena + arena::kOImg + (size_t(row) * kHeads + head) * kHeadDim + d * 16) =
          make_uint4(block[4 * d], block[4 * d + 1], block[4 * d + 2], block[4 * d + 3]);
    else if (d == 8)
      *reinterpret_cast<uint32_t *>(p.arena + arena::kOImgSc + size_t(row) * (kAttnK / 32) + head * 4) = block[32];
    (void)tag;
  }
}
static_assert(kPairW + kMergeHeads * 2 * kTopK * 4 <= kPairBlock && kPairBlock + kMergeHeads * 64 * 4 <= kPairO &&
                  kPairO + kMergeHeads * 4096 <= 2 * kHalfBytes,
              "four heads' merge staging fits the scratch before the split images");

}  // namespace attention_b1_2::ATTENTION_NS::attn
