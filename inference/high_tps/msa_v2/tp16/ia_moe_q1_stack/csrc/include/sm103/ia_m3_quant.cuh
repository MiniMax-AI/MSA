#pragma once
#include "ia_m3_abi.h"

namespace m3ia {

__device__ __forceinline__ float bf16_lo(uint32_t packed) { return __uint_as_float(packed << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t packed) { return __uint_as_float(packed & 0xffff0000u); }
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
// Packed FP32 pairs (two independent IEEE round-to-nearest operations, bitwise equal to the scalar ones).
__device__ __forceinline__ void add2_rn(float a0, float a1, float b0, float b1, float &d0, float &d1) {
  uint32_t u0, u1;
  asm("{\n\t.reg .b64 pa, pb, pd;\n\tmov.b64 pa, {%2, %3};\n\tmov.b64 pb, {%4, %5};\n\t"
      "add.rn.f32x2 pd, pa, pb;\n\tmov.b64 {%0, %1}, pd;\n\t}"
      : "=r"(u0), "=r"(u1)
      : "r"(__float_as_uint(a0)), "r"(__float_as_uint(a1)), "r"(__float_as_uint(b0)), "r"(__float_as_uint(b1)));
  d0 = __uint_as_float(u0);
  d1 = __uint_as_float(u1);
}
__device__ __forceinline__ void mul2_rn(float a0, float a1, float b0, float b1, float &d0, float &d1) {
  uint32_t u0, u1;
  asm("{\n\t.reg .b64 pa, pb, pd;\n\tmov.b64 pa, {%2, %3};\n\tmov.b64 pb, {%4, %5};\n\t"
      "mul.rn.f32x2 pd, pa, pb;\n\tmov.b64 {%0, %1}, pd;\n\t}"
      : "=r"(u0), "=r"(u1)
      : "r"(__float_as_uint(a0)), "r"(__float_as_uint(a1)), "r"(__float_as_uint(b0)), "r"(__float_as_uint(b1)));
  d0 = __uint_as_float(u0);
  d1 = __uint_as_float(u1);
}
__device__ __forceinline__ uint32_t max_u16x2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("max.u16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ uint16_t f32_to_bf16_bits(float v) { return uint16_t(pack_bf16x2(v, 0.f) & 0xffffu); }
__device__ __forceinline__ float round_bf16(float v) { return bf16_lo(pack_bf16x2(v, 0.f)); }

__device__ __forceinline__ uint32_t e4m3x2_from_f32(float lo, float hi) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ uint32_t e4m3_from_f32(float v) { return e4m3x2_from_f32(v, 0.f) & 0xffu; }
__device__ __forceinline__ float e4m3_to_f32(uint32_t byte) {
  uint32_t bf;
  asm volatile("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(bf) : "h"(uint16_t(byte & 0xffu)));
  return __uint_as_float(bf << 16);
}

__device__ __forceinline__ float pow2i(int e) {
  return e >= -126 ? __uint_as_float(uint32_t(e + 127) << 23) : __uint_as_float(0x00400000u >> (-126 - e));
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

template <int D, int BW, class Q4> __device__ __forceinline__ float torch_lane_sumsq(Q4 q4, int torch_lane) {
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

template <int D> __device__ __forceinline__ float torch_tree_mean(float val, int lane) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float o = __shfl_down_sync(0xffffffffu, val, off);
    val = __fadd_rn(val, o);
  }
  val = __shfl_sync(0xffffffffu, val, 0);
  constexpr float kInvD = 1.0f / float(D);
  return __fmul_rn(val, kInvD);
}

template <int D, int BW, class Q4> __device__ __forceinline__ float torch_mean_sq_warp(Q4 q4, int lane) {
  static_assert(BW == 32 || BW == 64, "torch reduce: BW is 32 or 64 for our shapes");
  float val = torch_lane_sumsq<D, BW>(q4, lane);
  if constexpr (BW == 64)
    val = __fadd_rn(val, torch_lane_sumsq<D, BW>(q4, lane + 32));
  return torch_tree_mean<D>(val, lane);
}

__device__ __forceinline__ float gemma_rs_mean(float mean, float eps) { return rsqrtf(__fadd_rn(mean, eps)); }

struct ZSqBf16Add {
  const __nv_bfloat16 *x;
  const __nv_bfloat16 *r;
  __device__ __forceinline__ float4 operator()(int vec) const {
    const uint2 a = *reinterpret_cast<const uint2 *>(x + 4 * vec), b = *reinterpret_cast<const uint2 *>(r + 4 * vec);
    float z0, z1, z2, z3;
    add2_rn(bf16_lo(a.x), bf16_hi(a.x), bf16_lo(b.x), bf16_hi(b.x), z0, z1);
    add2_rn(bf16_lo(a.y), bf16_hi(a.y), bf16_lo(b.y), bf16_hi(b.y), z2, z3);
    float4 q;
    mul2_rn(z0, z1, z0, z1, q.x, q.y);
    mul2_rn(z2, z3, z2, z3, q.z, q.w);
    return q;
  }
};

struct ZSqBf16 {
  const __nv_bfloat16 *v;
  __device__ __forceinline__ float4 operator()(int vec) const {
    const uint2 a = *reinterpret_cast<const uint2 *>(v + 4 * vec);
    const float z0 = bf16_lo(a.x), z1 = bf16_hi(a.x), z2 = bf16_lo(a.y), z3 = bf16_hi(a.y);
    float4 q;
    mul2_rn(z0, z1, z0, z1, q.x, q.y);
    mul2_rn(z2, z3, z2, z3, q.z, q.w);
    return q;
  }
};

__device__ __forceinline__ float gemma_apply(float z, float rs, float g) {
  return round_bf16(__fmul_rn(__fmul_rn(z, rs), __fadd_rn(1.f, g)));
}

__device__ __forceinline__ void rope_pair(float a, float b, float c, float s, float &out_a, float &out_b) {
  out_a = round_bf16(__fsub_rn(__fmul_rn(a, c), __fmul_rn(b, s)));
  out_b = round_bf16(__fadd_rn(__fmul_rn(a, s), __fmul_rn(b, c)));
}

// Two FP32 quotients -> one packed E2M1 byte: RN-even onto {0,.5,1,1.5,2,3,4,6} (exact midpoints
// .25/1.25/2.5/5 go down, .75/1.75/3.5 up), |q| > 6 saturates to +-6, -0 -> 0x8; `lo` (even dim 2j)
// lands in bits [0,4), `hi` (dim 2j+1) in bits [4,8) = the public row layout. Arguments are finite
// (index rows are finite BF16).
__device__ __forceinline__ uint32_t e2m1x2_from_f32(float lo, float hi) {
  uint32_t r;
  asm("{\n\t.reg .b8 b0;\n\tcvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n\tmov.b32 %0, {b0, "
      "b0, b0, b0};\n\t}"
      : "=r"(r)
      : "f"(lo), "f"(hi));
  return r & 0xffu;
}

} // namespace m3ia
