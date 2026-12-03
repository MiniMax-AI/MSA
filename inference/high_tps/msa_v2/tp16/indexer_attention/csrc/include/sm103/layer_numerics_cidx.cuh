// layer_numerics_cidx.cuh -- compressed-index additions to layer_numerics.cuh (which it includes
// and does NOT modify): Index-K compression (softmax_pool, steps 1-5 below) in ONE FIXED FP32
// ORDER and the integer trigger / domain helpers. Pure LNUM_HD helpers: no
// kernels, no shared memory, no protocol, no mega code. An FP64 reference defines the
// mathematics; a bit-exact torch-CPU twin of THIS header follows the same operation order, so the
// FP32 form can be run on the host at scale and the bands "cent_scale" / "cent_code" (+-1 code
// step) calibrated against the FP64 reference without a GPU. Kernels may use ANY association
// (band-judged); this order is the reference order of the host twin.
//
// FIXED ORDER (the python twin reproduces every step bit for bit; the only platform point is EXP,
// see step 2):
//   step 1  logit t_j = RN(dot_j * SM_SCALE), dot_j = <k_j, u> with k_j, u BF16-exact FP32 [128]:
//           lane l of 32 accumulates d = l, l+32, l+64, l+96 in increasing d: acc = RN(acc +
//           RN(k[d] * u[d]))   (no FMA: LNUM_MUL / LNUM_ADD), then the 32 lane partials are summed
//           by the xor butterfly s = 16, 8, 4, 2, 1 (lnum_warp_sum_xor on device -- every lane ends
//           with the same bits; lnum_pool_butterfly32_host emulates it on host). The 1/sqrt(128)
//           realisation of this header = the SM_SCALE multiply (0x3DB504F3); the reference divides
//           by the FP64 sqrt(128) -- the band covers either (not pinned).
//   step 2  softmax over the window's 4 logits: mx = max(max(max(t0, t1), t2), t3); e_j =
//   EXP(RN(t_j - mx)); Z = RN(RN(RN(e0 + e1) + e2) + e3);
//           w_j = RN(e_j / Z) (IEEE division; __fdiv_rn on device). EXP = expf (LIBM FORM:
//           full-precision libm expf, <= 2 ulp; never __expf, never fast-math) or
//           lnum_pool_exp_fixed (deterministic FP32 Cody-Waite reduction + degree-7 Taylor in RN
//           ops: bit-exact host / device / twin; ~1-2 ulp). The twin reproduces expf only to libm
//           accuracy (device expf
//           != glibc expf bitwise); with kFixedExp it is bitwise.
//   step 3  centroid c[d] = RN(RN(RN(RN(w0 * k0[d]) + RN(w1 * k1[d])) + RN(w2 * k2[d])) + RN(w3 *
//   k3[d]))   (j = 0..3 sequential, no FMA). step 4  cb[d] = B(c[d]) = lnum_bf16_bits_rn(c[d])  --
//   the ONE BF16 rounding of the centre (FP32 pool -> one BF16 rounding -> KV4; no
//           variant).
//   step 5  KV4(cb) = lnum_kv4_encode_group16 on the 8 groups of 16 dims (scale E4M3(RN(amax / 6)),
//   E2M1rne codes, zero-scale -> codes 0;
//           the NVFP4 group-16 quantisation of the BF16-valued input).
#pragma once
#include "layer_numerics.cuh"

#define LNUM_POOL_NC 4 // centroids per 16-token block (R = 4; model config value)
#define LNUM_POOL_WT 4 // tokens per window = 16 / NC
#define LNUM_POOL_BLOCK 16
#define LNUM_POOL_DIM 128
#define LNUM_POOL_RING 32 // idx_tail slots; slot = pos mod 32

// ------------------------------------------------------------------------------------------------
// trigger and domain (integers; P = past_dev[0]) Call (P, Q) completes block b iff P < 16 (b + 1)
// <= P + Q; for 1 <= Q <= 16 at most one block, a = P / 16, iff (P mod 16) >= 16 - Q (Q = 8 <=> P
// mod 16 >= 8; Q = 1 <=> P mod 16 == 15).
LNUM_HD int lnum_pool_completes_block(int P, int Q) {
  return ((P & (LNUM_POOL_BLOCK - 1)) >= (LNUM_POOL_BLOCK - Q)) ? 1 : 0;
}
LNUM_HD int lnum_pool_completed_block(int P) {
  return P >> 4;
} // the block a = P / 16 the call may complete
LNUM_HD int lnum_pool_ring_slot(int pos) {
  return pos & (LNUM_POOL_RING - 1);
} // idx_tail slot of a position
LNUM_HD int lnum_pool_bs(int P, int i) {
  return (P + i) >> 4;
} // Bs_i: token i scores compact rows < 4 * Bs_i
LNUM_HD int lnum_pool_nbc(int cap) {
  return (cap + LNUM_POOL_BLOCK - 1) >> 4;
} // NBC = ceil(CAP / 16)

// ------------------------------------------------------------------------------------------------
// step 1: logit
LNUM_HD float lnum_pool_dot_lane(const float *k, const float *u,
                                 int lane) { // lane-strided partial, increasing d, no FMA
  float acc = 0.0f;
  for (int d = lane; d < LNUM_POOL_DIM; d += 32)
    acc = LNUM_ADD(acc, LNUM_MUL(k[d], u[d]));
  return acc;
}
LNUM_HD float lnum_pool_butterfly32_host(
    const float *p) { // host emulation of the xor butterfly (all lanes equal)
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
LNUM_HD float lnum_pool_logit_from_dot(float dot) {
  return LNUM_MUL(dot, lnum_sm_scale());
} // t = RN(dot * SM_SCALE)
LNUM_HD float lnum_pool_logit(const float *k,
                              const float *u) { // lnum_pool_logit(k, u): step 1, serial form
  float p[32];
  for (int l = 0; l < 32; ++l)
    p[l] = lnum_pool_dot_lane(k, u, l);
  return lnum_pool_logit_from_dot(lnum_pool_butterfly32_host(p));
}
LNUM_HD float lnum_pool_logit_host(const float *k, const float *u) {
  return lnum_pool_logit(k, u);
} // alias (older name)
#if defined(__CUDACC__)
__device__ __forceinline__ float lnum_pool_logit_warp(const float *k, const float *u,
                                                      int lane) { // the full warp must participate
  return lnum_pool_logit_from_dot(lnum_warp_sum_xor(lnum_pool_dot_lane(k, u, lane)));
}
#endif

// ------------------------------------------------------------------------------------------------
// step 2: softmax over 4 logits
#define LNUM_POOL_LOG2E_BITS 0x3FB8AA3Bu // 1/ln 2
#define LNUM_POOL_LN2_HI_BITS                                                                      \
  0x3F317200u // 0.693145751953125 (15 significant bits: n * LN2_HI exact for |n| <= 2^9)
#define LNUM_POOL_LN2_LO_BITS 0x35BFBE8Eu // ln 2 - LN2_HI
// Deterministic exp: x clamped to [-104, 88]; n = rint(RN(x * LOG2E)); r = RN(RN(x - RN(n *
// LN2_HI)) - RN(n * LN2_LO)); p = Horner degree-7 Taylor (coefficients 1/7! .. 1/2!, 1, 1 as FP32
// bits) with p = RN(RN(p * r) + c); result = ldexp(ldexp(p, n/2), n - n/2) (two exact power-of-two
// scalings, the second may round into the subnormal range exactly as the twin's two multiplies do).
// ~1-2 ulp on the softmax argument domain (<= 0).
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
  int ni = (int)n, n1 = ni / 2, n2 = ni - n1; // C truncation toward zero (twin: trunc)
  return ldexpf(ldexpf(p, n1), n2);
}
LNUM_HD float lnum_pool_exp_libm(float x) { return expf(x); } // libm form (no __expf, no fast-math)
template <bool kFixedExp>
LNUM_HD void lnum_pool_softmax4(const float *t, float *w) { // t[4] -> w[4]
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

// ------------------------------------------------------------------------------------------------
// step 3: centroid (one dimension / whole row) No FMA on purpose: the twin (torch) has no fused
// multiply-add, and bit-exact host reproduction is the point of this fixed order (kernels
// may fuse into an FMA chain -- the band absorbs it -- but the reference order is
// the unfused one).
LNUM_HD float lnum_pool_centroid_dim(const float *w, float k0, float k1, float k2, float k3) {
  float acc = LNUM_MUL(w[0], k0);
  acc = LNUM_ADD(acc, LNUM_MUL(w[1], k1));
  acc = LNUM_ADD(acc, LNUM_MUL(w[2], k2));
  return LNUM_ADD(acc, LNUM_MUL(w[3], k3));
}
LNUM_HD void lnum_pool_centroid(const float *w, const float *const *k,
                                float *c) { // lnum_pool_centroid(w[4], k[4][128]) -> c[128]
  for (int d = 0; d < LNUM_POOL_DIM; ++d)
    c[d] = lnum_pool_centroid_dim(w, k[0][d], k[1][d], k[2][d], k[3][d]);
}
// ------------------------------------------------------------------------------------------------
// step 4: the one BF16 rounding of the centre
LNUM_HD uint16_t lnum_pool_bf16(float c) {
  return lnum_bf16_bits_rn(c);
} // lnum_pool_bf16 (= lnum_round_bf16 as bits)

// ------------------------------------------------------------------------------------------------
// steps 1-5 for ONE window (serial host / twin form) k[j] = member j (BF16-exact FP32 [128], j
// = 0..3 = positions 16 b + 4 r + j), u [128] -> cb_bits [128] (BF16 bits of the centre, step 4),
// packed [64] + scales [8] (the compact row (b, r), step 5 on the BF16-valued centre).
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
