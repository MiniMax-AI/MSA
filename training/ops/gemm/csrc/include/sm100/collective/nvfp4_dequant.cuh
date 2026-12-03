#pragma once

// Exact NVFP4 -> BF16 dequantization of expert weights, the first step of the NVFP4 expert dgrad.
//
// Element (r, c) of an expert's weight: w = BF16_RN( fp32(E2M1(code)) * s ),
//   s = ( fp32(E4M3(scales[r, c / 16])) * amax ) * factor   (FP32, round to nearest at each step)
//   amax = amax[0] (tensor scale) or amax[r] (row_scaled);  factor = float(1 / (6 * E4M3_MAX)).
// E2M1 -> FP16 -> FP32 is exact; the product with the FP32 scale is rounded once to BF16. These are
// the operations of Transformer Engine's NVFP4 dequantization, in the same order.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace minimax::training::ops::gemm::sm100 {
// One expert of a dequantization. packed [K, N/2] uint8 (row stride ldp bytes), scales [K, >= N/16]
// uint8 E4M3 (row stride lds bytes), amax fp32 [1] or [K] (row_scaled), out [K, N] BF16 contiguous.
struct DequantExpert {
  const uint8_t *packed;
  const uint8_t *scales;
  const float *amax;
  __nv_bfloat16 *out;
  int64_t ldp, lds;
  int32_t row_scaled;
  float factor; // float(1 / (6 * E4M3_MAX))
};

__device__ __forceinline__ float e4m3_to_float(uint32_t v) {
  return __half2float(__nv_cvt_fp8_to_halfraw(uint8_t(v), __NV_E4M3));
}
// Four E2M1 bytes (8 codes, low nibble = even column) -> eight BF16 (16 bytes, column order). Per
// byte: the exact E2M1 -> FP16 decode, FP16 -> FP32 (exact), one FP32 multiply by s (mul.rn.f32x2:
// two round-to-nearest FP32 products, the same values as two __fmul_rn), then one BF16
// round-to-nearest of each product.
__device__ __forceinline__ uint4 quad_bf16(uint32_t q, uint64_t s2) {
  uint4 o;
  asm("{\n\t"
      ".reg .b8 b0, b1, b2, b3;\n\t"
      ".reg .b32 h0, h1, h2, h3;\n\t"
      ".reg .b16 l0, l1, l2, l3, u0, u1, u2, u3;\n\t"
      ".reg .f32 fl0, fl1, fl2, fl3, fu0, fu1, fu2, fu3, pl0, pl1, pl2, pl3, pu0, pu1, pu2, "
      "pu3;\n\t"
      ".reg .b64 v0, v1, v2, v3, r0, r1, r2, r3;\n\t"
      "mov.b32 {b0, b1, b2, b3}, %4;\n\t"
      "cvt.rn.f16x2.e2m1x2 h0, b0;\n\t"
      "cvt.rn.f16x2.e2m1x2 h1, b1;\n\t"
      "cvt.rn.f16x2.e2m1x2 h2, b2;\n\t"
      "cvt.rn.f16x2.e2m1x2 h3, b3;\n\t"
      "mov.b32 {l0, u0}, h0;\n\t"
      "mov.b32 {l1, u1}, h1;\n\t"
      "mov.b32 {l2, u2}, h2;\n\t"
      "mov.b32 {l3, u3}, h3;\n\t"
      "cvt.f32.f16 fl0, l0;\n\t"
      "cvt.f32.f16 fu0, u0;\n\t"
      "cvt.f32.f16 fl1, l1;\n\t"
      "cvt.f32.f16 fu1, u1;\n\t"
      "cvt.f32.f16 fl2, l2;\n\t"
      "cvt.f32.f16 fu2, u2;\n\t"
      "cvt.f32.f16 fl3, l3;\n\t"
      "cvt.f32.f16 fu3, u3;\n\t"
      "mov.b64 v0, {fl0, fu0};\n\t"
      "mov.b64 v1, {fl1, fu1};\n\t"
      "mov.b64 v2, {fl2, fu2};\n\t"
      "mov.b64 v3, {fl3, fu3};\n\t"
      "mul.rn.f32x2 r0, v0, %5;\n\t"
      "mul.rn.f32x2 r1, v1, %5;\n\t"
      "mul.rn.f32x2 r2, v2, %5;\n\t"
      "mul.rn.f32x2 r3, v3, %5;\n\t"
      "mov.b64 {pl0, pu0}, r0;\n\t"
      "mov.b64 {pl1, pu1}, r1;\n\t"
      "mov.b64 {pl2, pu2}, r2;\n\t"
      "mov.b64 {pl3, pu3}, r3;\n\t"
      "cvt.rn.bf16x2.f32 %0, pu0, pl0;\n\t"
      "cvt.rn.bf16x2.f32 %1, pu1, pl1;\n\t"
      "cvt.rn.bf16x2.f32 %2, pu2, pl2;\n\t"
      "cvt.rn.bf16x2.f32 %3, pu3, pl3;\n\t"
      "}"
      : "=r"(o.x), "=r"(o.y), "=r"(o.z), "=r"(o.w)
      : "r"(q), "l"(s2));
  return o;
}

// floor(i / d) for i < 2^32 and 2 <= d < 2^32 with the 64-bit magic m = ceil(2^64 / d) = (mhi,
// mlo): the high 64 bits of i * m, formed from two 32 x 32 -> 64 products. Exact because i * (m -
// 2^64 / d) / 2^64 < 2^-32 < 1 / d.
__device__ __forceinline__ uint32_t div_magic(uint32_t i, uint32_t mlo, uint32_t mhi) {
  const uint64_t t = (uint64_t)i * mhi + (((uint64_t)i * mlo) >> 32);
  return (uint32_t)(t >> 32);
}

// Dequantize kUnroll 16-byte output chunks of one expert: chunk i = base + j * kStride (j <
// kUnroll) covers columns [8c, 8c + 8) of row r = i / cpr (cpr = N / 8 chunks per row; (mlo, mhi) =
// ceil(2^64 / cpr)). Chunks at or beyond `total` are skipped. vec: packed rows are 4-byte aligned
// (word loads). All loads are issued before the first store.
template <int kUnroll, int kStride>
__device__ __forceinline__ void dequant_chunks(const DequantExpert &e, uint32_t cpr, uint32_t mlo,
                                               uint32_t mhi, uint32_t total, uint32_t base,
                                               int vec) {
  const float tensor_amax = e.row_scaled ? 0.0f : __ldg(e.amax);
  uint32_t q[kUnroll], sc[kUnroll];
  float am[kUnroll];
#pragma unroll
  for (int j = 0; j < kUnroll; ++j) {
    const uint32_t i = base + uint32_t(j * kStride);
    q[j] = 0;
    sc[j] = 0;
    am[j] = tensor_amax;
    if (i < total) {
      const uint32_t r = div_magic(i, mlo, mhi), c = i - r * cpr;
      const uint8_t *src = e.packed + int64_t(r) * e.ldp + 4 * c;
      if (vec)
        q[j] = __ldg(reinterpret_cast<const uint32_t *>(src));
      else
        q[j] = uint32_t(src[0]) | (uint32_t(src[1]) << 8) | (uint32_t(src[2]) << 16) |
               (uint32_t(src[3]) << 24);
      sc[j] = __ldg(e.scales + int64_t(r) * e.lds + (c >> 1));
      if (e.row_scaled)
        am[j] = __ldg(e.amax + r);
    }
  }
#pragma unroll
  for (int j = 0; j < kUnroll; ++j) {
    const uint32_t i = base + uint32_t(j * kStride);
    if (i < total) {
      const float s = __fmul_rn(__fmul_rn(e4m3_to_float(sc[j]), am[j]), e.factor);
      const uint32_t sb = __float_as_uint(s);
      *reinterpret_cast<uint4 *>(e.out + int64_t(i) * 8) =
          quad_bf16(q[j], ((uint64_t)sb << 32) | sb);
    }
  }
}

// One task of the die-local dequantization (nvfp4_slot_dequant_kernel): kUnroll x kStride
// consecutive 16-byte chunks of one weight slot, chunk c = base + j * kStride. A slot holds 64
// weight rows from row0 on, restricted to one N half; its chunk c is row row0 + c / cps (cps = N /
// 16 chunks per slot row) and the 8 columns that start 8 (c mod cps) columns into the half, i.e.
// packed bytes pk0 + 4 (c mod cps) and scale column sc0 + (c mod cps) / 2 of that row (pk0 = h N /
// 4, sc0 = h N / 32 for half h). The chunk is stored at chunk c of the slot (`out`). Every chunk of
// a task lies inside the slot (the host makes the slot a whole number of tasks). Loads and
// arithmetic are those of dequant_chunks; all loads are issued before the first store.
// kAnyRowScaled: some expert of the call has a per-row amax; false keeps the single tensor amax in
// one register instead of a per-chunk array. The row of each chunk is advanced incrementally from
// the first chunk's (one division per task instead of one per chunk), so the kernel needs few
// registers and more blocks stay resident per SM: more die-local slot stores in flight on each die.
template <int kUnroll, int kStride, bool kAnyRowScaled>
__device__ __forceinline__ void
dequant_slot_task(const DequantExpert &e, int64_t row0, uint32_t pk0, uint32_t sc0, uint32_t cps,
                  uint32_t mlo, uint32_t mhi, uint32_t base, int vec, __nv_bfloat16 *out) {
  const bool rs = kAnyRowScaled && e.row_scaled;
  const float tensor_amax = rs ? 0.0f : __ldg(e.amax);
  uint32_t q[kUnroll], sc[kUnroll];
  float am[kAnyRowScaled ? kUnroll : 1];
  uint32_t r = div_magic(base, mlo, mhi),
           cc = base - r * cps; // row / chunk-in-row of the first chunk
  const uint8_t *prow = e.packed + (row0 + int64_t(r)) * e.ldp + pk0;
  const uint8_t *srow = e.scales + (row0 + int64_t(r)) * e.lds + sc0;
#pragma unroll
  for (int j = 0; j < kUnroll; ++j) {
    if (j > 0) { // chunk base + j * kStride: advance by kStride chunks
      cc += uint32_t(kStride);
      while (cc >= cps) {
        cc -= cps;
        ++r;
        prow += e.ldp;
        srow += e.lds;
      }
    }
    const uint8_t *src = prow + 4 * cc;
    if (vec)
      q[j] = __ldg(reinterpret_cast<const uint32_t *>(src));
    else
      q[j] = uint32_t(src[0]) | (uint32_t(src[1]) << 8) | (uint32_t(src[2]) << 16) |
             (uint32_t(src[3]) << 24);
    sc[j] = __ldg(srow + (cc >> 1));
    if constexpr (kAnyRowScaled)
      am[j] = rs ? __ldg(e.amax + row0 + int64_t(r)) : tensor_amax;
  }
#pragma unroll
  for (int j = 0; j < kUnroll; ++j) {
    float a = tensor_amax;
    if constexpr (kAnyRowScaled)
      a = am[j];
    const float s = __fmul_rn(__fmul_rn(e4m3_to_float(sc[j]), a), e.factor);
    const uint32_t sb = __float_as_uint(s);
    *reinterpret_cast<uint4 *>(out + (int64_t(base) + int64_t(j) * kStride) * 8) =
        quad_bf16(q[j], ((uint64_t)sb << 32) | sb);
  }
}

} // namespace minimax::training::ops::gemm::sm100
