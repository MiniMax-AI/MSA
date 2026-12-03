#pragma once
#include "ia_m3_abi.h"

namespace m3ia {

__device__ __forceinline__ float bf16_bits_to_f32(uint32_t bits16) {
  return __uint_as_float(bits16 << 16);
}
__device__ __forceinline__ float bf16_lo(uint32_t packed) { return __uint_as_float(packed << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t packed) {
  return __uint_as_float(packed & 0xffff0000u);
}
// RN(f32(bf16 half of w) + c) by one mixed-precision add (add.rn.f32.bf16, sm_100+: the BF16
// operand widened to FP32 exactly, then one IEEE round-to-nearest addition): bit for bit
// __fadd_rn(c, bf16_lo(w)) / __fadd_rn(c, bf16_hi(w)) (the sum commutes), one SASS instruction (the
// half selected by an operand modifier) instead of an unpack and an add
__device__ __forceinline__ float add_f32_bf16_lo(uint32_t w, float c) {
  float d;
  asm("{\n\t.reg .b16 l, h;\n\tmov.b32 {l, h}, %1;\n\tadd.rn.f32.bf16 %0, l, %2;\n\t}"
      : "=f"(d)
      : "r"(w), "f"(c));
  return d;
}
__device__ __forceinline__ float add_f32_bf16_hi(uint32_t w, float c) {
  float d;
  asm("{\n\t.reg .b16 l, h;\n\tmov.b32 {l, h}, %1;\n\tadd.rn.f32.bf16 %0, h, %2;\n\t}"
      : "=f"(d)
      : "r"(w), "f"(c));
  return d;
}
// RN(f32(bf16 half of w) x f32(bf16 m)) by one mixed-precision fma with c = -0 (fma.rn.f32.bf16,
// sm_100+: the exact product, plus -0, rounded once): bit for bit __fmul_rn(bf16_lo(w) /
// bf16_hi(w), m) when m is a BF16 value (x + -0 == x for every x, signed zeros included); mb = the
// BF16 bits of m in its low half
__device__ __forceinline__ float mul_bf16_lo_bf16(uint32_t w, uint32_t mb) {
  float d;
  asm("{\n\t.reg .b16 l, h, m, n;\n\tmov.b32 {l, h}, %1;\n\tmov.b32 {m, n}, %2;\n\tfma.rn.f32.bf16 "
      "%0, l, m, %3;\n\t}"
      : "=f"(d)
      : "r"(w), "r"(mb), "f"(-0.0f));
  return d;
}
__device__ __forceinline__ float mul_bf16_hi_bf16(uint32_t w, uint32_t mb) {
  float d;
  asm("{\n\t.reg .b16 l, h, m, n;\n\tmov.b32 {l, h}, %1;\n\tmov.b32 {m, n}, %2;\n\tfma.rn.f32.bf16 "
      "%0, h, m, %3;\n\t}"
      : "=f"(d)
      : "r"(w), "r"(mb), "f"(-0.0f));
  return d;
}
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ uint16_t f32_to_bf16_bits(float v) {
  return uint16_t(pack_bf16x2(v, 0.f) & 0xffffu);
}
__device__ __forceinline__ float round_bf16(float v) { return bf16_lo(pack_bf16x2(v, 0.f)); }

__device__ __forceinline__ uint32_t e4m3x2_from_f32(float lo, float hi) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ uint32_t e4m3_from_f32(float v) {
  return e4m3x2_from_f32(v, 0.f) & 0xffu;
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

// xor butterfly: every lane forms lane 0's shfl_down tree (same pairs at every level, only commuted
// operands), so every lane holds the same bits without a broadcast shuffle.
template <int D> __device__ __forceinline__ float torch_tree_mean(float val, int lane) {
  (void)lane;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    val = __fadd_rn(val, __shfl_xor_sync(0xffffffffu, val, off));
  constexpr float kInvD = 1.0f / float(D);
  return __fmul_rn(val, kInvD);
}

__device__ __forceinline__ float gemma_rs_mean(float mean, float eps) {
  return rsqrtf(__fadd_rn(mean, eps));
}

} // namespace m3ia
