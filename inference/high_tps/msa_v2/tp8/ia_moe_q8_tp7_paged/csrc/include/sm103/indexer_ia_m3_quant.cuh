#pragma once
#include "indexer_ia_m3_abi.h"
#include <cuda_fp16.h>

namespace m3idx {

__device__ __forceinline__ float bf16_bits_to_f32(uint32_t bits16) {
  return __uint_as_float(bits16 << 16);
}
__device__ __forceinline__ float bf16_lo(uint32_t packed) { return __uint_as_float(packed << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t packed) {
  return __uint_as_float(packed & 0xffff0000u);
}
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  uint32_t r;
  asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ uint16_t f32_to_bf16_bits(float v) {
  return uint16_t(pack_bf16x2(v, 0.f) & 0xffffu);
}
__device__ __forceinline__ float round_bf16(float v) { return bf16_lo(pack_bf16x2(v, 0.f)); }

__device__ __forceinline__ uint32_t e4m3x2_from_f32(float lo, float hi) {
  uint16_t r;
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ uint32_t e4m3_from_f32(float v) {
  return e4m3x2_from_f32(v, 0.f) & 0xffu;
}
__device__ __forceinline__ float e4m3_to_f32(uint32_t byte) {
  uint32_t bf;
  asm volatile("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(bf) : "h"(uint16_t(byte & 0xffu)));
  return __uint_as_float(bf << 16);
}

__device__ __forceinline__ void e4m3x4_to_f32(uint32_t v, float (&f)[4]) {
  uint32_t lo, hi;
  asm volatile("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(lo) : "h"(uint16_t(v & 0xffffu)));
  asm volatile("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(hi) : "h"(uint16_t(v >> 16)));
  f[0] = bf16_lo(lo);
  f[1] = bf16_hi(lo);
  f[2] = bf16_lo(hi);
  f[3] = bf16_hi(hi);
}
__device__ __forceinline__ float ue8m0_f32(uint32_t s) {
  return __uint_as_float(s ? (s << 23) : 0x00400000u);
}
__device__ __forceinline__ float pow2i(int e) {
  return e >= -126 ? __uint_as_float(uint32_t(e + 127) << 23)
                   : __uint_as_float(0x00400000u >> (-126 - e));
}

__device__ __forceinline__ int mx_exponent(float amax) {
  if (amax == 0.f)
    return -127;
  const float a = __fdiv_rn(amax, 448.f);
  int ex;
  const float m = frexpf(a, &ex);
  int e = ex - (m == 0.5f ? 1 : 0);
  return e < -127 ? -127 : (e > 127 ? 127 : e);
}

__device__ __forceinline__ int mx_exponent_bf16_value(float amax) {
  const uint32_t b = __float_as_uint(amax) >> 16;
  const int be = int((b >> 7) & 0xffu);
  if (be == 0)
    return -127;
  int e = (be - 127) - 8 + int((b & 0x7fu) > 0x60u);
  return e < -127 ? -127 : (e > 127 ? 127 : e);
}

__device__ __forceinline__ float mx_scale_mul(int e) { return pow2i(-e); }
__device__ __forceinline__ uint32_t mx_scale_byte(int e) { return uint32_t(e + 127); }

__device__ __forceinline__ uint32_t qmx_payload_mask(int e) { return e == -127 ? 0u : 0xffffffffu; }

__device__ __forceinline__ void qmx_group32_bf16(const uint4 (&v)[4], uint8_t *payload,
                                                 uint8_t *scale) {
  float f[32];
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t xw[4] = {v[i].x, v[i].y, v[i].z, v[i].w};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      f[8 * i + 2 * q] = bf16_lo(xw[q]);
      f[8 * i + 2 * q + 1] = bf16_hi(xw[q]);
      amax = fmaxf(amax, fmaxf(fabsf(f[8 * i + 2 * q]), fabsf(f[8 * i + 2 * q + 1])));
    }
  }
  const int e = mx_exponent(amax);
  const float mul = mx_scale_mul(e);
  uint32_t words[8];
#pragma unroll
  for (int q = 0; q < 8; ++q) {
    const uint32_t p01 = e4m3x2_from_f32(__fmul_rn(f[4 * q], mul), __fmul_rn(f[4 * q + 1], mul));
    const uint32_t p23 =
        e4m3x2_from_f32(__fmul_rn(f[4 * q + 2], mul), __fmul_rn(f[4 * q + 3], mul));
    words[q] = p01 | (p23 << 16);
  }
  uint4 *dst = reinterpret_cast<uint4 *>(payload);
  dst[0] = make_uint4(words[0], words[1], words[2], words[3]);
  dst[1] = make_uint4(words[4], words[5], words[6], words[7]);
  *scale = uint8_t(mx_scale_byte(e));
}

__host__ __device__ constexpr int torch_reduce_bw(int n_outputs, int d) {
  const int nvec = d / 4;
  int dim0 = 1;
  while (dim0 * 2 <= nvec)
    dim0 *= 2;
  if (dim0 > 512)
    dim0 = 512;
  int dim1 = 1;
  while (dim1 * 2 <= n_outputs)
    dim1 *= 2;
  if (dim1 > 512)
    dim1 = 512;
  int bw = dim0 < 32 ? dim0 : 32;
  const int bh = dim1 < 512 / bw ? dim1 : 512 / bw;
  bw = dim0 < 512 / bh ? dim0 : 512 / bh;
  return bw;
}

template <int D, int BW, class Q4>
__device__ __forceinline__ float torch_lane_sumsq(Q4 q4, int torch_lane) {
  constexpr int kVpt = (D / 4) / BW;
  static_assert((D / 4) % BW == 0 && D % 4 == 0, "torch reduce: no tail handling");
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
  for (int i = 0; i < kVpt; ++i) {
    const float4 v = q4(torch_lane + BW * i);
    a0 = __fadd_rn(a0, v.x);
    a1 = __fadd_rn(a1, v.y);
    a2 = __fadd_rn(a2, v.z);
    a3 = __fadd_rn(a3, v.w);
  }
  return __fadd_rn(__fadd_rn(__fadd_rn(a0, a1), a2), a3);
}

// xor butterfly: every lane forms lane 0's shfl_down tree (same pairs at every level, only commuted
// operands), so the broadcast shuffle is gone and every lane holds the same bits.
template <int D> __device__ __forceinline__ float torch_tree_mean(float val, int lane) {
  (void)lane;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    val = __fadd_rn(val, __shfl_xor_sync(0xffffffffu, val, off));
  constexpr float kInvD = 1.0f / float(D);
  return __fmul_rn(val, kInvD);
}

template <int D, int BW, class Q4>
__device__ __forceinline__ float torch_mean_sq_warp(Q4 q4, int lane) {
  static_assert(BW == 32 || BW == 64, "torch reduce: BW is 32 or 64 for our shapes");
  float val = torch_lane_sumsq<D, BW>(q4, lane);
  if constexpr (BW == 64)
    val = __fadd_rn(val, torch_lane_sumsq<D, BW>(q4, lane + 32));
  return torch_tree_mean<D>(val, lane);
}

__device__ __forceinline__ float gemma_rs_mean(float mean, float eps) {
  return rsqrtf(__fadd_rn(mean, eps));
}

struct ZSqBf16Add {
  const __nv_bfloat16 *x;
  const __nv_bfloat16 *r;
  __device__ __forceinline__ float4 operator()(int vec) const {
    const uint2 a = *reinterpret_cast<const uint2 *>(x + 4 * vec),
                b = *reinterpret_cast<const uint2 *>(r + 4 * vec);
    const float z0 = __fadd_rn(bf16_lo(a.x), bf16_lo(b.x)),
                z1 = __fadd_rn(bf16_hi(a.x), bf16_hi(b.x));
    const float z2 = __fadd_rn(bf16_lo(a.y), bf16_lo(b.y)),
                z3 = __fadd_rn(bf16_hi(a.y), bf16_hi(b.y));
    return make_float4(__fmul_rn(z0, z0), __fmul_rn(z1, z1), __fmul_rn(z2, z2), __fmul_rn(z3, z3));
  }
};

struct ZSqBf16 {
  const __nv_bfloat16 *v;
  __device__ __forceinline__ float4 operator()(int vec) const {
    const uint2 a = *reinterpret_cast<const uint2 *>(v + 4 * vec);
    const float z0 = bf16_lo(a.x), z1 = bf16_hi(a.x), z2 = bf16_lo(a.y), z3 = bf16_hi(a.y);
    return make_float4(__fmul_rn(z0, z0), __fmul_rn(z1, z1), __fmul_rn(z2, z2), __fmul_rn(z3, z3));
  }
};

__device__ __forceinline__ float gemma_apply(float z, float rs, float g) {
  return round_bf16(__fmul_rn(__fmul_rn(z, rs), __fadd_rn(1.f, g)));
}

__device__ __forceinline__ void rope_pair(float a, float b, float c, float s, float &out_a,
                                          float &out_b) {
  out_a = round_bf16(__fsub_rn(__fmul_rn(a, c), __fmul_rn(b, s)));
  out_b = round_bf16(__fadd_rn(__fmul_rn(a, s), __fmul_rn(b, c)));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
  return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x)));
}

__device__ __forceinline__ uint16_t f32_to_f16_bits(float v) {
  return __half_as_ushort(__float2half_rn(v));
}
__device__ __forceinline__ float f16_bits_to_f32(uint16_t b) {
  return __half2float(__ushort_as_half(b));
}

__device__ __forceinline__ uint32_t f16_desc_key(uint16_t b) {
  if (b == 0x8000u)
    b = 0;
  return (b & 0x8000u) ? uint32_t(~b & 0xffffu) : uint32_t(b | 0x8000u);
}

} // namespace m3idx
