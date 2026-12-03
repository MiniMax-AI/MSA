// layer_numerics.cuh -- shared FP32 numerics of the sparse layer (BF16 / E4M3 / E2M1 codecs, the
// KV4 group-16 codec, the fixed-order warp sum and the centroid pooling scale), one explicit IEEE
// RN-even operation per rounding the layer numerics write as RN(.). Pure
// __host__ __device__ inline functions: no kernels, no shared memory, no protocol.
//
// Rounding discipline: on device the *_rn intrinsics forbid FMA contraction; the host fallbacks of
// LNUM_ADD .. LNUM_DIV are plain operators and need -ffp-contract=off. Non-finite inputs are
// outside the input domain everywhere; the functions do not trap on them.
#pragma once
#include <math.h>
#include <stdint.h>
#include <string.h>

#if defined(__CUDACC__)
#define LNUM_HD __host__ __device__ __forceinline__
#else
#define LNUM_HD static inline
#endif

#if defined(__CUDA_ARCH__)
#define LNUM_ADD(a, b) __fadd_rn((a), (b))
#define LNUM_SUB(a, b) __fsub_rn((a), (b))
#define LNUM_MUL(a, b) __fmul_rn((a), (b))
#define LNUM_DIV(a, b) __fdiv_rn((a), (b))
#else
#define LNUM_ADD(a, b) ((a) + (b))
#define LNUM_SUB(a, b) ((a) - (b))
#define LNUM_MUL(a, b) ((a) * (b))
#define LNUM_DIV(a, b) ((a) / (b))
#endif

// ------------------------------------------------------------------------------------------------
// bit casts
LNUM_HD uint32_t lnum_f2u(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  return u;
}
LNUM_HD float lnum_u2f(uint32_t u) {
  float f;
  memcpy(&f, &u, 4);
  return f;
}

// ------------------------------------------------------------------------------------------------
// BF16 (`B`) B(v): RN-even FP32 -> BF16. Finite domain; NaN would keep a quiet payload.
// Equivalent to __float2bfloat16_rn.
LNUM_HD uint16_t lnum_bf16_bits_rn(float v) {
  uint32_t u = lnum_f2u(v);
  uint32_t lsb = (u >> 16) & 1u;
  return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
}
LNUM_HD float lnum_bf16_to_f32(uint16_t b) { return lnum_u2f((uint32_t)b << 16); }
LNUM_HD float lnum_round_bf16(float v) { return lnum_bf16_to_f32(lnum_bf16_bits_rn(v)); }

// ------------------------------------------------------------------------------------------------
// E4M3fn E4M3(v): RN-even onto the finite E4M3fn grid, saturating: |v| > 448 -> +-448 (0x7E), |v|
// <= 2^-10 -> +-0 (2^-10 is a tie to the even code zero), 2^-10 < |v| < 2^-9 -> +-2^-9 (subnormal
// 0x01). Sign preserved. Q8(v) = E4M3(FP32(v)) (attention Q/K8). Equivalent to the reference's
// clamp(-448, 448).to(float8_e4m3fn) and to cvt.rn.satfinite.e4m3x2.f32 on finite inputs.
LNUM_HD uint8_t lnum_e4m3_encode(float v) {
  uint32_t u = lnum_f2u(v);
  uint8_t sign = (uint8_t)((u >> 31) << 7);
  uint32_t a = u & 0x7FFFFFFFu; // |v| bits
  if (a > 0x43E00000u)
    return (uint8_t)(sign | 0x7E); // |v| > 448 (NaN also lands here: outside the domain)
  if (a < 0x3C800000u) { // |v| < 2^-6: subnormal range, value = m * 2^-9, m = RN-even(|v| * 512)
    float m = rintf(lnum_u2f(a) *
                    512.0f); // exact scaling; rintf = RN-even to integer; 2^-10 * 512 = 0.5 -> 0
    return (uint8_t)(sign | (uint8_t)m); // m in [0, 8]; m == 8 is exactly 2^-6 = code 0x08
  }
  uint32_t e32 = (a >> 23) - 127u + 7u; // E4M3 exponent field (1..15 after rounding)
  uint32_t m23 = a & 0x7FFFFFu;
  uint32_t m3 = m23 >> 20;
  uint32_t lsb = m3 & 1u, rnd = (m23 >> 19) & 1u, sticky = (m23 & 0x7FFFFu) != 0u;
  m3 += (rnd & (sticky | lsb)); // RN-even on the dropped 20 bits
  if (m3 == 8u) {
    m3 = 0u;
    e32 += 1u;
  } // mantissa carry (a <= 448 so the result stays <= 448 = 0x7E)
  return (uint8_t)(sign | (e32 << 3) | m3);
}
// Exact decode. 0x7F / 0xFF (NaN) are outside the domain and decode to NaN.
LNUM_HD float lnum_e4m3_decode(uint8_t c) {
  uint32_t e = (c >> 3) & 0xFu, m = c & 7u;
  float s = (c & 0x80u) ? -1.0f : 1.0f;
  if ((c & 0x7Fu) == 0x7Fu)
    return lnum_u2f(0x7FC00000u);
  if (e == 0u)
    return s * (float)m * 0.001953125f; // m * 2^-9 (exact)
  return s * ldexpf(1.0f + (float)m * 0.125f, (int)e - 7);
}
// U(s): UE4M3 scale byte -> FP32, U(0) = 0; sign-set bytes, 0x7F and 0xFF are outside the domain
// (KV4 scale bytes).
LNUM_HD float lnum_ue4m3_decode(uint8_t s) { return lnum_e4m3_decode((uint8_t)(s & 0x7Fu)); }

// ------------------------------------------------------------------------------------------------
// E2M1 (Common notation) E2M1rne(v): RN-even onto {0, .5, 1, 1.5, 2, 3, 4, 6}; |v| > 6 saturates;
// exact midpoints .25, 1.25, 2.5, 5 round down and .75, 1.75, 3.5 round up (even code); sign bit
// 0x8 = signbit(v) (so -0.0 and tiny negatives encode as 0x8; the sign of a zero code carries no
// value). The code is the 4-bit nibble; packing: even element low nibble, odd element high nibble.
LNUM_HD uint8_t lnum_e2m1_rne(float v) {
  float m = fabsf(v);
  m = m > 6.0f ? 6.0f : m;
  const float b[7] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f};
  uint32_t c = 0;
  for (int i = 0; i < 7; ++i) {
    if (m > b[i]) {
      c = (uint32_t)i + 1u;
      continue;
    }
    if (m == b[i]) {
      c = (uint32_t)i + ((((uint32_t)i + 1u) & 1u) == 0u ? 1u : 0u);
    } // upper bin even -> up, else down
    break;
  }
  return (uint8_t)(c | ((lnum_f2u(v) >> 31) << 3));
}
LNUM_HD uint8_t lnum_e2m1_pack(uint8_t even_code, uint8_t odd_code) {
  return (uint8_t)((even_code & 0xFu) | ((odd_code & 0xFu) << 4));
}

// ------------------------------------------------------------------------------------------------
// KV4 group-16 codec on a BF16-valued index row (values passed as FP32, BF16-exact): the rotated
// index-K centroid and the rotated index-Q row of every head, global scale 1, groups of 16
// consecutive dims:
//   amax exact; scale_byte = E4M3(RN(amax / 6)) -- the reference's exact quotient is the correctly
//   rounded FP32 division; scale_byte == 0 (amax == 0 or amax / 6 <= 2^-10) -> every code 0 (the
//   group decodes to +-0, nibbles not compared); else code[d] = E2M1rne(RN(k[d] / U(scale_byte))),
//   sign = sign of the quotient. Row = 64 packed bytes + 8 scale bytes. An element decodes to
//   E2M1(code) * U(scale_byte), exact in FP32 (<= 2 x <= 4 significant bits, range 2^-10 .. 2688);
//   the scorer multiplies the decoded index-Q and centroid values exactly and accumulates the 128
//   products in FP32 (association unspecified).
LNUM_HD uint8_t lnum_kv4_scale_byte(float amax) { return lnum_e4m3_encode(LNUM_DIV(amax, 6.0f)); }
LNUM_HD uint8_t lnum_kv4_code(float k, float u_scale) {
  return lnum_e2m1_rne(LNUM_DIV(k, u_scale));
}
// k[16] (BF16-exact FP32) -> packed[8], returns the scale byte.
LNUM_HD uint8_t lnum_kv4_encode_group16(const float *k, uint8_t *packed) {
  float a = 0.0f;
  for (int d = 0; d < 16; ++d) {
    float m = fabsf(k[d]);
    a = m > a ? m : a;
  }
  uint8_t sf = lnum_kv4_scale_byte(a);
  if (sf == 0u) {
    for (int j = 0; j < 8; ++j)
      packed[j] = 0u;
    return 0u;
  }
  float u = lnum_ue4m3_decode(sf);
  for (int j = 0; j < 8; ++j)
    packed[j] = lnum_e2m1_pack(lnum_kv4_code(k[2 * j], u), lnum_kv4_code(k[2 * j + 1], u));
  return sf;
}

// ------------------------------------------------------------------------------------------------
// Fixed-order warp sum (the pool logits of layer_numerics_cidx.cuh): the 32 lane partials are
// summed by the xor butterfly s = 16, 8, 4, 2, 1 (all lanes hold the same value). Device-only
// (the full warp must participate). Guarded by __CUDACC__ (not __CUDA_ARCH__) so that nvcc's
// HOST compilation pass still sees the declaration.
#if defined(__CUDACC__)
__device__ __forceinline__ float lnum_warp_sum_xor(float v) {
  for (int s = 16; s >= 1; s >>= 1)
    v = LNUM_ADD(v, __shfl_xor_sync(0xFFFFFFFFu, v, s));
  return v;
}
#endif

// ------------------------------------------------------------------------------------------------
// Centroid pooling scale
#define LNUM_SM_SCALE_BITS 0x3DB504F3u // 1/sqrt(128) as FP32 (bit-equal)
LNUM_HD float lnum_sm_scale() { return lnum_u2f(LNUM_SM_SCALE_BITS); }
