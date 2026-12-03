#pragma once
#include "indexer_ia_layer_numerics.cuh"

#define LNUM_POOL_NC 4
#define LNUM_POOL_WT 4
#define LNUM_POOL_BLOCK 16
#define LNUM_POOL_DIM 128
#define LNUM_POOL_RING 32

LNUM_HD int lnum_pool_completes_block(int P, int Q) {
  return ((P & (LNUM_POOL_BLOCK - 1)) >= (LNUM_POOL_BLOCK - Q)) ? 1 : 0;
}
LNUM_HD int lnum_pool_completed_block(int P) { return P >> 4; }
LNUM_HD int lnum_pool_ring_slot(int pos) { return pos & (LNUM_POOL_RING - 1); }
LNUM_HD int lnum_pool_bs(int P, int i) { return (P + i) >> 4; }
LNUM_HD int lnum_pool_nbc(int cap) { return (cap + LNUM_POOL_BLOCK - 1) >> 4; }

LNUM_HD float lnum_pool_dot_lane(const float *k, const float *u, int lane) {
  float acc = 0.0f;
  for (int d = lane; d < LNUM_POOL_DIM; d += 32)
    acc = LNUM_ADD(acc, LNUM_MUL(k[d], u[d]));
  return acc;
}
LNUM_HD float lnum_pool_butterfly32_host(const float *p) {
  float v[32], nv[32];
  for (int l = 0; l < 32; ++l)
    v[l] = p[l];
  for (int s = 16; s >= 1; s >>= 1) {
    for (int l = 0; l < 32; ++l)
      nv[l] = LNUM_ADD(v[l], v[l ^ s]);
    for (int l = 0; l < 32; ++l)
      v[l] = nv[l];
  }
  return v[0];
}
LNUM_HD float lnum_pool_logit_from_dot(float dot) { return LNUM_MUL(dot, lnum_sm_scale()); }
LNUM_HD float lnum_pool_logit(const float *k, const float *u) {
  float p[32];
  for (int l = 0; l < 32; ++l)
    p[l] = lnum_pool_dot_lane(k, u, l);
  return lnum_pool_logit_from_dot(lnum_pool_butterfly32_host(p));
}
LNUM_HD float lnum_pool_logit_host(const float *k, const float *u) { return lnum_pool_logit(k, u); }
#if defined(__CUDACC__)
__device__ __forceinline__ float lnum_pool_logit_warp(const float *k, const float *u, int lane) {
  return lnum_pool_logit_from_dot(lnum_warp_sum_xor(lnum_pool_dot_lane(k, u, lane)));
}
#endif

#define LNUM_POOL_LOG2E_BITS 0x3FB8AA3Bu
#define LNUM_POOL_LN2_HI_BITS 0x3F317200u
#define LNUM_POOL_LN2_LO_BITS 0x35BFBE8Eu

LNUM_HD float lnum_pool_exp_fixed(float x) {
  x = x < -104.0f ? -104.0f : (x > 88.0f ? 88.0f : x);
  float n = rintf(LNUM_MUL(x, lnum_u2f(LNUM_POOL_LOG2E_BITS)));
  float r = LNUM_SUB(LNUM_SUB(x, LNUM_MUL(n, lnum_u2f(LNUM_POOL_LN2_HI_BITS))),
                     LNUM_MUL(n, lnum_u2f(LNUM_POOL_LN2_LO_BITS)));
  const uint32_t c[8] = {0x39500D01u, 0x3AB60B61u, 0x3C088889u, 0x3D2AAAABu,
                         0x3E2AAAABu, 0x3F000000u, 0x3F800000u, 0x3F800000u};
  float p = lnum_u2f(c[0]);
  for (int i = 1; i < 8; ++i)
    p = LNUM_ADD(LNUM_MUL(p, r), lnum_u2f(c[i]));
  int ni = (int)n, n1 = ni / 2, n2 = ni - n1;
  return ldexpf(ldexpf(p, n1), n2);
}
LNUM_HD float lnum_pool_exp_libm(float x) { return expf(x); }
template <bool kFixedExp> LNUM_HD void lnum_pool_softmax4(const float *t, float *w) {
  float mx = t[0];
  for (int j = 1; j < LNUM_POOL_WT; ++j)
    mx = t[j] > mx ? t[j] : mx;
  float e[LNUM_POOL_WT];
  for (int j = 0; j < LNUM_POOL_WT; ++j) {
    float a = LNUM_SUB(t[j], mx);
    e[j] = kFixedExp ? lnum_pool_exp_fixed(a) : lnum_pool_exp_libm(a);
  }
  float Z = LNUM_ADD(LNUM_ADD(LNUM_ADD(e[0], e[1]), e[2]), e[3]);
  for (int j = 0; j < LNUM_POOL_WT; ++j)
    w[j] = LNUM_DIV(e[j], Z);
}

LNUM_HD float lnum_pool_centroid_dim(const float *w, float k0, float k1, float k2, float k3) {
  float acc = LNUM_MUL(w[0], k0);
  acc = LNUM_ADD(acc, LNUM_MUL(w[1], k1));
  acc = LNUM_ADD(acc, LNUM_MUL(w[2], k2));
  return LNUM_ADD(acc, LNUM_MUL(w[3], k3));
}
LNUM_HD void lnum_pool_centroid(const float *w, const float *const *k, float *c) {
  for (int d = 0; d < LNUM_POOL_DIM; ++d)
    c[d] = lnum_pool_centroid_dim(w, k[0][d], k[1][d], k[2][d], k[3][d]);
}

LNUM_HD uint16_t lnum_pool_bf16(float c) { return lnum_bf16_bits_rn(c); }

template <bool kFixedExp>
LNUM_HD void lnum_pool_window(const float *const *k, const float *u, uint16_t *cb_bits,
                              uint8_t *packed, uint8_t *scales) {
  float t[LNUM_POOL_WT], w[LNUM_POOL_WT], c[LNUM_POOL_DIM];
  for (int j = 0; j < LNUM_POOL_WT; ++j)
    t[j] = lnum_pool_logit(k[j], u);
  lnum_pool_softmax4<kFixedExp>(t, w);
  lnum_pool_centroid(w, k, c);
  for (int d = 0; d < LNUM_POOL_DIM; ++d) {
    cb_bits[d] = lnum_pool_bf16(c[d]);
    c[d] = lnum_bf16_to_f32(cb_bits[d]);
  }
  for (int g = 0; g < LNUM_POOL_DIM / 16; ++g)
    scales[g] = lnum_kv4_encode_group16(&c[16 * g], &packed[8 * g]);
}

LNUM_HD float lnum_zerolse_v(float m) { return LNUM_MUL(lnum_sm_scale(), m); }
