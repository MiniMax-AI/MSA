#pragma once

// BF16 / E4M3 conversions, the UE8M0 scale of an MXFP8 group and the FP32 pair ops of the OPs.

#include "common/layout.h"
#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace dspark_draft {
namespace {

// Packed FP32 pair ops as two IEEE round-to-nearest scalar ops (the same bits as the sm_100 f32x2
// instructions).
__device__ __forceinline__ float2 f2_add(float2 a, float2 b) {
  return make_float2(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y));
}
__device__ __forceinline__ float2 f2_mul(float2 a, float2 b) {
  return make_float2(__fmul_rn(a.x, b.x), __fmul_rn(a.y, b.y));
}
__device__ __forceinline__ float bf2f(uint16_t v) { return __uint_as_float(uint32_t(v) << 16); }
__device__ __forceinline__ uint16_t f2bf(float x) {
  return __bfloat16_as_ushort(__float2bfloat16_rn(x));
}
__device__ __forceinline__ float bf16r(float x) { return bf2f(f2bf(x)); }
// A bf16 pair (lo: bits 0-15, hi: bits 16-31) as an FP32 pair.
__device__ __forceinline__ float2 bf2x2(uint32_t v) {
  return make_float2(__uint_as_float(v << 16), __uint_as_float(v & 0xffff0000u));
}
// Two FP32 values rounded to bf16 (RNE, each as __float2bfloat16_rn) in one instruction: lo in bits
// 0-15.
__device__ __forceinline__ uint32_t f2bf2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
// One packed conversion (the same RNE bits as two __float2bfloat16_rn).
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) { return f2bf2(lo, hi); }

// MXFP8 scale of a 32-value group: the smallest power of two that brings
// amax within 448.
__device__ __forceinline__ int e8m0_from_amax(float amax, float *inv) {
  int const bits = __float_as_int(amax);
  int const e0 = ((bits >> 23) & 0xff) - 135;
  float const threshold = __int_as_float(((e0 + 135) << 23) | 0x600000);
  int e = e0 + (amax > threshold ? 1 : 0);
  e = e < -127 ? -127 : e;
  *inv = __int_as_float((127 - e) << 23);
  return e + 127;
}
// Two values to e4m3 (RNE, saturating) in one instruction: lo in bits 0-7,
// hi in bits 8-15.
__device__ __forceinline__ uint32_t to_e4m3x2(float lo, float hi) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}

} // namespace
} // namespace dspark_draft
