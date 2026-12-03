#pragma once
#include "moe_m3_abi.h"

namespace m3moe {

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
// Two IEEE round-to-nearest FP32 products in one instruction (mul.rn.f32x2, subnormals kept: no
// .ftz): lane k's result is __fmul_rn(a_k, b_k), bit for bit.
__device__ __forceinline__ void mul2_rn(float &o0, float &o1, float a0, float a1, float b0,
                                        float b1) {
  asm("{ .reg .b64 va, vb;\n\t"
      "mov.b64 va, {%2, %3};\n\t"
      "mov.b64 vb, {%4, %5};\n\t"
      "mul.rn.f32x2 va, va, vb;\n\t"
      "mov.b64 {%0, %1}, va;\n\t}"
      : "=f"(o0), "=f"(o1)
      : "f"(a0), "f"(a1), "f"(b0), "f"(b1));
}
// add.rn.f32x2 (no .ftz): lane k = __fadd_rn(a_k, b_k), bit for bit.
__device__ __forceinline__ void add2_rn(float &o0, float &o1, float a0, float a1, float b0,
                                        float b1) {
  asm("{ .reg .b64 va, vb;\n\t"
      "mov.b64 va, {%2, %3};\n\t"
      "mov.b64 vb, {%4, %5};\n\t"
      "add.rn.f32x2 va, va, vb;\n\t"
      "mov.b64 {%0, %1}, va;\n\t}"
      : "=f"(o0), "=f"(o1)
      : "f"(a0), "f"(a1), "f"(b0), "f"(b1));
}
// Four FP32 values -> four E4M3 codes (RN, satfinite), v0 in the low byte: the bytes of
// e4m3x2_from_f32(v0, v1) | e4m3x2_from_f32(v2, v3) << 16, packed by one mov.
__device__ __forceinline__ uint32_t e4m3x4_from_f32(float v0, float v1, float v2, float v3) {
  uint32_t r;
  asm("{ .reg .b16 h0, h1;\n\t"
      "cvt.rn.satfinite.e4m3x2.f32 h0, %2, %1;\n\t"
      "cvt.rn.satfinite.e4m3x2.f32 h1, %4, %3;\n\t"
      "mov.b32 %0, {h0, h1};\n\t}"
      : "=r"(r)
      : "f"(v0), "f"(v1), "f"(v2), "f"(v3));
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

__device__ __forceinline__ float pow2i(int e) {
  return e >= -126 ? __uint_as_float(uint32_t(e + 127) << 23)
                   : __uint_as_float(0x00400000u >> (-126 - e));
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

__device__ __forceinline__ float gemma_rs_mean(float mean, float eps) {
  return rsqrtf(__fadd_rn(mean, eps));
}

// Out of line: the GU epilogues call it per channel; one shared copy keeps their unrolled loops
// small in the instruction caches (same arithmetic, bitwise identical).
__device__ __noinline__ float sigmoid_f32(float x) {
  return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x)));
}

} // namespace m3moe
