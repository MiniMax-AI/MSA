/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// Exact conversions and packed FP32 arithmetic. The NVFP4/MXFP8 conversions reproduce the
// msa_v1 MegaAttention contract (sm100_m3_decode_attention_projection_numeric.hpp,
// ..._indexer_config.hpp, ..._attention_output_epilogue.hpp).
#pragma once

#include <cuda_fp16.h>

#include "sync.cuh"

namespace mega_attention_b9_12::MEGA_ATTENTION_NS {

// ---- E4M3 / E2M1 / UE8M0 conversions -----------------------------------------------
__device__ __forceinline__ uint16_t f32x2_to_e4m3x2(float lo, float hi) {
  uint16_t r;
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(r) : "f"(lo), "f"(hi));
  return r;
}
__device__ __forceinline__ uint32_t f32x4_to_e4m3x4(float a, float b, float c, float d) {
  return uint32_t(f32x2_to_e4m3x2(a, b)) | (uint32_t(f32x2_to_e4m3x2(c, d)) << 16);
}
__device__ __forceinline__ float e4m3_to_f32(uint32_t byte) {
  uint32_t packed;
  asm volatile("{\n\t.reg .b16 v;\n\tmov.b16 v, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, v;\n\t}"
               : "=r"(packed)
               : "h"(uint16_t(byte & 0xffu)));
  return __half2float(__ushort_as_half(uint16_t(packed & 0xffffu)));
}
// Four FP32 values -> four E2M1 codes (low nibble first), round-to-nearest-even.
__device__ __forceinline__ uint16_t f32x4_to_e2m1x4(float a, float b, float c, float d) {
  uint16_t r;
  asm volatile("{\n\t.reg .b8 lo, hi;\n\t"
               "cvt.rn.satfinite.e2m1x2.f32 lo, %2, %1;\n\t"
               "cvt.rn.satfinite.e2m1x2.f32 hi, %4, %3;\n\t"
               "mov.b16 %0, {lo, hi};\n\t}"
               : "=h"(r)
               : "f"(a), "f"(b), "f"(c), "f"(d));
  return r;
}
// QMUL4: four E2M1 codes times a broadcast E4M3 scale -> four E4M3 bytes (RN, satfinite).
__device__ __forceinline__ uint32_t qmul4(uint16_t packed, uint32_t broadcast_scale) {
  uint32_t out;
  asm volatile("{ .reg .b16 value;\n  mov.b16 value, %1;\n"
               "  mul.rn.satfinite.e4m3x4.e2m1x4.e4m3x4 %0, value, %2; }\n"
               : "=r"(out)
               : "h"(packed), "r"(broadcast_scale));
  return out;
}
__device__ __forceinline__ uint32_t broadcast_scale_byte(uint2 scales, int index) {
  const uint32_t word = index < 4 ? scales.x : scales.y;
  return __byte_perm(word, 0, (index & 3) * 0x1111);
}

// Dynamic MXFP8 scale code: UE8M0 round-up of amax / 448 with the frozen subnormal rule.
__device__ __forceinline__ uint32_t ue8m0_round_up(float value) {
  if (!(value > 0.f))
    return 0u;
  const uint32_t bits = __float_as_uint(value);
  const uint32_t exponent = (bits >> 23) & 0xffu, mantissa = bits & 0x7fffffu;
  uint32_t bump = mantissa != 0u ? 1u : 0u;
  if (exponent == 0u && mantissa <= 0x400000u)
    bump = 0u;
  const uint32_t code = exponent + bump;
  return code > 254u ? 254u : code;
}
// 2^(127 - code); code 0 gives +0 (an all-zero group).
__device__ __forceinline__ float ue8m0_inverse(uint32_t code) {
  if (code == 0u)
    return 0.f;
  const int e = 254 - int(code);
  return __uint_as_float(uint32_t(e > 0 ? e : 0) << 23);
}
// Attention-output MXFP8: scale = trunc_pow2(amax) / 256, stored exactly; inverse is exact.
__device__ __forceinline__ void attn_out_scale(float amax, uint32_t &code, float &inverse) {
  const float pow2 = __uint_as_float(__float_as_uint(amax) & 0x7f800000u);
  const float sf = pow2 * (1.f / 256.f);
  const uint32_t e = (__float_as_uint(sf) >> 23) & 0xffu;
  code = sf != 0.f ? e : 0u;
  inverse = sf != 0.f ? __uint_as_float(0x7f000000u - __float_as_uint(sf)) : 0.f;
}

// 2^x as the MegaAttention softmax evaluates it (ex2.approx.ftz).
__device__ __forceinline__ float ex2_approx(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float bf16_round(float v) {
  return __bfloat162float(__float2bfloat16_rn(v));
}
__device__ __forceinline__ float bf16_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }

// Packed FP32 pairs (two lanes of one 64-bit register, low lane first): the sm_100 f32x2 forms of
// add / mul / fma. Each lane is rounded exactly as the scalar .rn instruction (no flush, no fusion
// change), so the values are bitwise those of the two scalar operations; one instruction issues
// both.
__device__ __forceinline__ uint64_t f2_pack(float lo, float hi) {
  uint64_t r;
  asm("mov.b64 %0, {%1, %2};" : "=l"(r) : "f"(lo), "f"(hi));
  return r;
}
__device__ __forceinline__ float2 f2_unpack(uint64_t v) {
  float2 r;
  asm("mov.b64 {%0, %1}, %2;" : "=f"(r.x), "=f"(r.y) : "l"(v));
  return r;
}
__device__ __forceinline__ uint64_t f2_fma(uint64_t a, uint64_t b, uint64_t c) {
  uint64_t d;
  asm("fma.rn.f32x2 %0, %1, %2, %3;" : "=l"(d) : "l"(a), "l"(b), "l"(c));
  return d;
}
__device__ __forceinline__ uint64_t f2_mul(uint64_t a, uint64_t b) {
  uint64_t d;
  asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(d) : "l"(a), "l"(b));
  return d;
}
__device__ __forceinline__ uint64_t f2_add(uint64_t a, uint64_t b) {
  uint64_t d;
  asm("add.rn.f32x2 %0, %1, %2;" : "=l"(d) : "l"(a), "l"(b));
  return d;
}
__device__ __forceinline__ uint64_t f2_sub(uint64_t a, uint64_t b) {
  uint64_t d;
  asm("sub.rn.f32x2 %0, %1, %2;" : "=l"(d) : "l"(a), "l"(b));
  return d;
}
// A BF16 pair word (low value first) as an FP32 pair.
__device__ __forceinline__ uint64_t f2_from_bf16x2(uint32_t w) {
  return f2_pack(bf16_lo(w), bf16_hi(w));
}
// An FP32 pair rounded to a BF16 pair word (low value first; each RN, as __float2bfloat16_rn).
__device__ __forceinline__ uint32_t f2_to_bf16x2(uint64_t v) {
  const float2 f = f2_unpack(v);
  const __nv_bfloat162 b = __floats2bfloat162_rn(f.x, f.y);
  return *reinterpret_cast<const uint32_t *>(&b);
}

} // namespace mega_attention_b9_12::MEGA_ATTENTION_NS
