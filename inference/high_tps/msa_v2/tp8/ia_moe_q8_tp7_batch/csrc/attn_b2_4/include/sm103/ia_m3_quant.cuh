#pragma once
#include "ia_m3_abi.h"

namespace m3ia {

__device__ __forceinline__ float bf16_lo(uint32_t packed) { return __uint_as_float(packed << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t packed) {
  return __uint_as_float(packed & 0xffff0000u);
}
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ uint16_t f32_to_bf16_bits(float v) {
  return uint16_t(pack_bf16x2(v, 0.f) & 0xffffu);
}

// Packed FP32 pairs (sm_100: mul / fma .rn.f32x2, two independent IEEE round-to-nearest operations,
// no flush): element x is the low half, y the high half; each element is the scalar __fmul_rn /
// __fmaf_rn bit for bit.
__device__ __forceinline__ float2 fmul2_rn(float2 a, float2 b) {
  float2 d;
  asm("{\n\t.reg .b64 ra, rb, rd;\n\tmov.b64 ra, {%2, %3};\n\tmov.b64 rb, {%4, %5};\n\t"
      "mul.rn.f32x2 rd, ra, rb;\n\tmov.b64 {%0, %1}, rd;\n\t}"
      : "=f"(d.x), "=f"(d.y)
      : "f"(a.x), "f"(a.y), "f"(b.x), "f"(b.y));
  return d;
}
__device__ __forceinline__ float2 fadd2_rn(float2 a, float2 b) {
  float2 d;
  asm("{\n\t.reg .b64 ra, rb, rd;\n\tmov.b64 ra, {%2, %3};\n\tmov.b64 rb, {%4, %5};\n\t"
      "add.rn.f32x2 rd, ra, rb;\n\tmov.b64 {%0, %1}, rd;\n\t}"
      : "=f"(d.x), "=f"(d.y)
      : "f"(a.x), "f"(a.y), "f"(b.x), "f"(b.y));
  return d;
}
__device__ __forceinline__ float2 ffma2_rn(float2 a, float2 b, float2 c) {
  float2 d;
  asm("{\n\t.reg .b64 ra, rb, rc, rd;\n\tmov.b64 ra, {%2, %3};\n\tmov.b64 rb, {%4, %5};\n\t"
      "mov.b64 rc, {%6, %7};\n\tfma.rn.f32x2 rd, ra, rb, rc;\n\tmov.b64 {%0, %1}, rd;\n\t}"
      : "=f"(d.x), "=f"(d.y)
      : "f"(a.x), "f"(a.y), "f"(b.x), "f"(b.y), "f"(c.x), "f"(c.y));
  return d;
}

__device__ __forceinline__ uint32_t e4m3x2_from_f32(float lo, float hi) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
// Fma.rn.f32.bf16 (PTX ISA 8.6, sm_100+): RN(bf16 a x bf16 b + c) with the product exact; a is the
// low (lo) or high (hi) bf16 half of the packed word w, b the low half of wb.
__device__ __forceinline__ float fma_bf16_lo(uint32_t w, uint32_t wb, float c) {
  float d;
  asm("{\n\t.reg .b16 a, b, x, y;\n\tmov.b32 {a, x}, %1;\n\tmov.b32 {b, y}, %2;\n\tfma.rn.f32.bf16 "
      "%0, a, b, %3;\n\t}"
      : "=f"(d)
      : "r"(w), "r"(wb), "f"(c));
  return d;
}
__device__ __forceinline__ float fma_bf16_hi(uint32_t w, uint32_t wb, float c) {
  float d;
  asm("{\n\t.reg .b16 a, b, x, y;\n\tmov.b32 {x, a}, %1;\n\tmov.b32 {b, y}, %2;\n\tfma.rn.f32.bf16 "
      "%0, a, b, %3;\n\t}"
      : "=f"(d)
      : "r"(w), "r"(wb), "f"(c));
  return d;
}
// The E4M3 codes of a packed bf16 pair scaled by an MX scale mulb (the low bf16 half of mulb: a
// power of two, exact in bf16): each half's product as one fma.rn.f32.bf16 with a -0 addend (the
// product of a bf16 value and a power of two is exact in FP32 unless it underflows, and RN(x + -0)
// == RN(x) keeps the sign of a zero product), so the values are bit for bit RN(f32(bf16) x mul) of
// the unpacked form, without its bf16 -> f32 unpack; then one cvt.rn.satfinite.e4m3x2.f32 (byte 0
// from the low half).
__device__ __forceinline__ uint32_t e4m3x2_from_bf16x2_scaled(uint32_t p, uint32_t mulb) {
  return e4m3x2_from_f32(fma_bf16_lo(p, mulb, -0.0f), fma_bf16_hi(p, mulb, -0.0f));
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
