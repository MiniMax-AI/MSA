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

LNUM_HD uint16_t lnum_bf16_bits_rn(float v) {
  uint32_t u = lnum_f2u(v);
  uint32_t lsb = (u >> 16) & 1u;
  return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
}
LNUM_HD float lnum_bf16_to_f32(uint16_t b) { return lnum_u2f((uint32_t)b << 16); }
LNUM_HD float lnum_round_bf16(float v) { return lnum_bf16_to_f32(lnum_bf16_bits_rn(v)); }

LNUM_HD uint8_t lnum_e4m3_encode(float v) {
  uint32_t u = lnum_f2u(v);
  uint8_t sign = (uint8_t)((u >> 31) << 7);
  uint32_t a = u & 0x7FFFFFFFu;
  if (a > 0x43E00000u)
    return (uint8_t)(sign | 0x7E);
  if (a < 0x3C800000u) {
    float m = rintf(lnum_u2f(a) * 512.0f);
    return (uint8_t)(sign | (uint8_t)m);
  }
  uint32_t e32 = (a >> 23) - 127u + 7u;
  uint32_t m23 = a & 0x7FFFFFu;
  uint32_t m3 = m23 >> 20;
  uint32_t lsb = m3 & 1u, rnd = (m23 >> 19) & 1u, sticky = (m23 & 0x7FFFFu) != 0u;
  m3 += (rnd & (sticky | lsb));
  if (m3 == 8u) {
    m3 = 0u;
    e32 += 1u;
  }
  return (uint8_t)(sign | (e32 << 3) | m3);
}

LNUM_HD float lnum_e4m3_decode(uint8_t c) {
  uint32_t e = (c >> 3) & 0xFu, m = c & 7u;
  float s = (c & 0x80u) ? -1.0f : 1.0f;
  if ((c & 0x7Fu) == 0x7Fu)
    return lnum_u2f(0x7FC00000u);
  if (e == 0u)
    return s * (float)m * 0.001953125f;
  return s * ldexpf(1.0f + (float)m * 0.125f, (int)e - 7);
}

LNUM_HD float lnum_ue4m3_decode(uint8_t s) { return lnum_e4m3_decode((uint8_t)(s & 0x7Fu)); }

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
    }
    break;
  }
  return (uint8_t)(c | ((lnum_f2u(v) >> 31) << 3));
}
LNUM_HD uint8_t lnum_e2m1_pack(uint8_t even_code, uint8_t odd_code) {
  return (uint8_t)((even_code & 0xFu) | ((odd_code & 0xFu) << 4));
}

LNUM_HD uint8_t lnum_kv4_scale_byte(float amax) { return lnum_e4m3_encode(LNUM_DIV(amax, 6.0f)); }
LNUM_HD uint8_t lnum_kv4_code(float k, float u_scale) {
  return lnum_e2m1_rne(LNUM_DIV(k, u_scale));
}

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

#if defined(__CUDACC__)

__device__ __forceinline__ float lnum_warp_sum_xor(float v) {
  for (int s = 16; s >= 1; s >>= 1)
    v = LNUM_ADD(v, __shfl_xor_sync(0xFFFFFFFFu, v, s));
  return v;
}
#endif

#define LNUM_SM_SCALE_BITS 0x3DB504F3u
LNUM_HD float lnum_sm_scale() { return lnum_u2f(LNUM_SM_SCALE_BITS); }
