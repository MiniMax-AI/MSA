// Numerics helpers matching the M4 reference numerics: BF16
// boundaries, portable MXFP8 quantizer (Qmx with the zero-group payload flush), unit-scale E4M3
// encoders, Gemma norm, RoPE, KV4 (E2M1 RN-even codes + E4M3(amax/6) group16 scales, encoded
// from the BF16 K) encode/decode.
#pragma once
#include "m3_abi.h"
#include <cuda_fp16.h>

namespace m3 {

__device__ __forceinline__ float bf16_bits_to_f32(uint32_t bits16) {
  return __uint_as_float(bits16 << 16);
}
__device__ __forceinline__ float bf16_lo(uint32_t packed) { return __uint_as_float(packed << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t packed) {
  return __uint_as_float(packed & 0xffff0000u);
}
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) { // RN-even, lo in bits 15:0
  uint32_t r;
  asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ uint16_t f32_to_bf16_bits(float v) {
  return uint16_t(pack_bf16x2(v, 0.f) & 0xffffu);
}
__device__ __forceinline__ float round_bf16(float v) { return bf16_lo(pack_bf16x2(v, 0.f)); }

// E4M3 <-> FP32
__device__ __forceinline__ uint32_t
e4m3x2_from_f32(float lo, float hi) { // RN, saturate to +-448, lo in byte 0
  uint16_t r;
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ uint32_t e4m3_from_f32(float v) {
  return e4m3x2_from_f32(v, 0.f) & 0xffu;
}
__device__ __forceinline__ float e4m3_to_f32(uint32_t byte) {
  uint32_t bf;
  asm volatile("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(bf) : "h"(uint16_t(byte & 0xffu))); // exact
  return __uint_as_float(bf << 16);
}
// Four e4m3 bytes (u32) -> four floats.
__device__ __forceinline__ void e4m3x4_to_f32(uint32_t v, float (&f)[4]) {
  uint32_t lo, hi;
  asm volatile("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(lo) : "h"(uint16_t(v & 0xffffu)));
  asm volatile("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(hi) : "h"(uint16_t(v >> 16)));
  f[0] = bf16_lo(lo);
  f[1] = bf16_hi(lo);
  f[2] = bf16_lo(hi);
  f[3] = bf16_hi(hi);
}
__device__ __forceinline__ float ue8m0_f32(uint32_t s) {
  return __uint_as_float(s ? (s << 23) : 0x00400000u);
}
__device__ __forceinline__ float
pow2i(int e) { // 2^e for e in [-127, 127] (subnormal for e=-127..-149 handled to -127)
  return e >= -126 ? __uint_as_float(uint32_t(e + 127) << 23)
                   : __uint_as_float(0x00400000u >> (-126 - e));
}

// Portable MXFP8 exponent decision (Qmx rule): e = clamp(ceil(log2(amax/448)), -127, 127), zero
// group -> -127. FP32 IEEE division then frexp: exact for BF16-valued amax and
// mirrors the reference's frexp form.
__device__ __forceinline__ int mx_exponent(float amax) {
  if (amax == 0.f)
    return -127;
  const float a = __fdiv_rn(amax, 448.f);
  int ex;
  const float m = frexpf(a, &ex); // a = m * 2^ex, m in [0.5,1)
  int e = ex - (m == 0.5f ? 1 : 0);
  return e < -127 ? -127 : (e > 127 ? 127 : e);
}
// Bit-exact specialization when amax is an exact, finite, non-negative BF16
// value represented in FP32.  Since 448 = 1.75 * 2^8, the covering exponent
// is the BF16 unbiased exponent minus eight, plus one exactly when the BF16
// significand exceeds 1.75.  This is the same proven rule used by the sliced NORM.
__device__ __forceinline__ int mx_exponent_bf16_value(float amax) {
  const uint32_t b = __float_as_uint(amax) >> 16;
  const int be = int((b >> 7) & 0xffu);
  if (be == 0)
    return -127;
  int e = (be - 127) - 8 + int((b & 0x7fu) > 0x60u);
  return e < -127 ? -127 : (e > 127 ? 127 : e);
}
// Quantize one value of a group with exponent e: payload = e4m3_rn_sat(v * 2^-e).
__device__ __forceinline__ float mx_scale_mul(int e) { return pow2i(-e); }
__device__ __forceinline__ uint32_t mx_scale_byte(int e) { return uint32_t(e + 127); }
// Qmx zero group: scale byte 0, i.e. e == -127 after clamping <=> amax <= 448 *
// 2^-127 (the all-zero group included), carries an all-zero payload (+0 bytes, not E4M3(v *
// 2^127)). Callers AND their packed E4M3 payload words with this mask; every nonzero group (e >
// -127) is untouched.
__device__ __forceinline__ uint32_t qmx_payload_mask(int e) { return e == -127 ? 0u : 0xffffffffu; }

// Exact Qmx of one group32 held as four uint4 values containing 32 BF16s.
// `payload` points at 32 contiguous bytes and `scale` at the associated UE8M0 byte;
// both may be shared- or global-memory generic pointers.
__device__ __forceinline__ void qmx_group32_bf16(const uint4 (&v)[4], uint8_t *payload,
                                                 uint8_t *scale) {
  float f[32];
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t xw[4] = {v[i].x, v[i].y, v[i].z, v[i].w};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      f[8 * i + 2 * q] = bf16_lo(xw[q]);
      f[8 * i + 2 * q + 1] = bf16_hi(xw[q]);
      amax = fmaxf(amax, fmaxf(fabsf(f[8 * i + 2 * q]), fabsf(f[8 * i + 2 * q + 1])));
    }
  }
  const int e = mx_exponent(amax);
  const float mul = mx_scale_mul(e);
  uint32_t words[8];
#pragma unroll
  for (int q = 0; q < 8; ++q) {
    const uint32_t p01 = e4m3x2_from_f32(__fmul_rn(f[4 * q], mul), __fmul_rn(f[4 * q + 1], mul));
    const uint32_t p23 =
        e4m3x2_from_f32(__fmul_rn(f[4 * q + 2], mul), __fmul_rn(f[4 * q + 3], mul));
    words[q] =
        p01 |
        (p23 << 16); // MoE DOWN Qmx: the zero-group payload flush is applied by the MoE kernel
  }
  uint4 *dst = reinterpret_cast<uint4 *>(payload);
  dst[0] = make_uint4(words[0], words[1], words[2], words[3]);
  dst[1] = make_uint4(words[4], words[5], words[6], words[7]);
  *scale = uint8_t(mx_scale_byte(e));
}

// Gemma norm coefficient: rs = 1/sqrt(mean + eps) with IEEE sqrt/div (prec-div/sqrt on).
// ---- Gemma-norm statistics = torch's (z*z).mean(-1) bit for bit
// ------------------------------------------------- ATen Reduce.cuh (vectorized-input path,
// verified bit-exact against torch 2.14 on GB300 for [8,7168], [72,256], [64,256], [8,256],
// [128,128], [8,128]): the reduce block has BW lanes per output row (32, or 64 when the outputs are
// few); torch lane l takes float4 vectors l + BW*i into 4 accumulators (RN adds from 0), combines
// ((a0+a1)+a2)+a3, lane l and l+32 are added (BW == 64), then a shfl_down tree with offsets
// 16,8,4,2,1; mean = RN(sum * RN(1/D)). The squares are separate RN products (torch runs z*z as its
// own kernel). rs = rsqrt.approx.f32(RN(mean + eps)), the instruction torch.rsqrt uses. Any other
// order/FMA use flips ~1 BF16 element per call and thus E4M3 bytes.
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
// one torch lane's partial; q4(vec) returns the 4 RN squares of float4 vector `vec` (elements 4*vec
// .. 4*vec+3)
template <int D, int BW, class Q4>
__device__ __forceinline__ float torch_lane_sumsq(Q4 q4, int torch_lane) {
  constexpr int kVpt = (D / 4) / BW;
  static_assert((D / 4) % BW == 0 && D % 4 == 0, "torch reduce: no tail handling");
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
  for (int i = 0; i < kVpt; ++i) {
    const float4 v = q4(torch_lane + BW * i);
    a0 = __fadd_rn(a0, v.x);
    a1 = __fadd_rn(a1, v.y);
    a2 = __fadd_rn(a2, v.z);
    a3 = __fadd_rn(a3, v.w);
  }
  return __fadd_rn(__fadd_rn(__fadd_rn(a0, a1), a2), a3);
}
// warp tree (all 32 lanes call with their lane's value); returns RN(sum * RN(1/D)), uniform over
// the warp
template <int D> __device__ __forceinline__ float torch_tree_mean(float val, int lane) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float o = __shfl_down_sync(0xffffffffu, val, off);
    val = __fadd_rn(val, o);
  }
  val = __shfl_sync(0xffffffffu, val, 0);
  constexpr float kInvD = 1.0f / float(D);
  return __fmul_rn(val, kInvD);
}
// whole statistic for one row computed by one warp
template <int D, int BW, class Q4>
__device__ __forceinline__ float torch_mean_sq_warp(Q4 q4, int lane) {
  static_assert(BW == 32 || BW == 64, "torch reduce: BW is 32 or 64 for our shapes");
  float val = torch_lane_sumsq<D, BW>(q4, lane);
  if constexpr (BW == 64)
    val = __fadd_rn(val, torch_lane_sumsq<D, BW>(q4, lane + 32));
  return torch_tree_mean<D>(val, lane);
}
// rs from the mean: rsqrt.approx.f32 (MUFU.RSQ), the same instruction torch.rsqrt uses on CUDA
__device__ __forceinline__ float gemma_rs_mean(float mean, float eps) {
  return rsqrtf(__fadd_rn(mean, eps));
}
// z-loaders for the input norm: 4 consecutive elements at 4*vec of token row `xrow`/`rrow` (BF16 x
// + BF16 residual)
struct ZSqBf16Add {
  const __nv_bfloat16 *x;
  const __nv_bfloat16 *r;
  __device__ __forceinline__ float4 operator()(int vec) const {
    const uint2 a = *reinterpret_cast<const uint2 *>(x + 4 * vec),
                b = *reinterpret_cast<const uint2 *>(r + 4 * vec);
    const float z0 = __fadd_rn(bf16_lo(a.x), bf16_lo(b.x)),
                z1 = __fadd_rn(bf16_hi(a.x), bf16_hi(b.x));
    const float z2 = __fadd_rn(bf16_lo(a.y), bf16_lo(b.y)),
                z3 = __fadd_rn(bf16_hi(a.y), bf16_hi(b.y));
    return make_float4(__fmul_rn(z0, z0), __fmul_rn(z1, z1), __fmul_rn(z2, z2), __fmul_rn(z3, z3));
  }
};
// squares of 4 consecutive BF16 values (projection rows for the Q/K norms)
struct ZSqBf16 {
  const __nv_bfloat16 *v;
  __device__ __forceinline__ float4 operator()(int vec) const {
    const uint2 a = *reinterpret_cast<const uint2 *>(v + 4 * vec);
    const float z0 = bf16_lo(a.x), z1 = bf16_hi(a.x), z2 = bf16_lo(a.y), z3 = bf16_hi(a.y);
    return make_float4(__fmul_rn(z0, z0), __fmul_rn(z1, z1), __fmul_rn(z2, z2), __fmul_rn(z3, z3));
  }
};
// n = B(z * rs * (1 + g))
__device__ __forceinline__ float gemma_apply(float z, float rs, float g) {
  return round_bf16(__fmul_rn(__fmul_rn(z, rs), __fadd_rn(1.f, g)));
}

// RoPE on a half-split pair (a = x[d], b = x[d+32]) with FP32 cos/sin -> BF16 results.
__device__ __forceinline__ void rope_pair(float a, float b, float c, float s, float &out_a,
                                          float &out_b) {
  out_a = round_bf16(__fsub_rn(__fmul_rn(a, c), __fmul_rn(b, s)));
  out_b = round_bf16(__fadd_rn(__fmul_rn(a, s), __fmul_rn(b, c)));
}
// ---- KV4 (indexer K cache)
// ------------------------------------------------------------ Two FP32 quotients -> one packed
// E2M1 byte: RN-even onto {0,.5,1,1.5,2,3,4,6} (exact midpoints .25/1.25/2.5/5 go down,
// .75/1.75/3.5 up), |q| > 6 saturates to +-6, -0 -> 0x8; `lo` (even dim 2j) lands in bits [0,4),
// `hi` (dim 2j+1) in bits [4,8) = the public row layout. Arguments are finite (K rows
// are finite BF16).
__device__ __forceinline__ uint32_t e2m1x2_from_f32(float lo, float hi) {
  uint32_t r;
  asm volatile("{\n\t.reg .b8 e2m1_pair;\n\t"
               "cvt.rn.satfinite.e2m1x2.f32 e2m1_pair, %1, %2;\n\t"
               "cvt.u32.u8 %0, e2m1_pair;\n\t}"
               : "=r"(r)
               : "f"(hi), "f"(lo));
  return r & 0xffu;
}
__device__ __forceinline__ float e2m1_value(uint32_t nib) {
  const float mag = (nib & 7) == 0   ? 0.f
                    : (nib & 7) == 1 ? 0.5f
                    : (nib & 7) == 2 ? 1.f
                    : (nib & 7) == 3 ? 1.5f
                    : (nib & 7) == 4 ? 2.f
                    : (nib & 7) == 5 ? 3.f
                    : (nib & 7) == 6 ? 4.f
                                     : 6.f;
  return (nib & 8) ? -mag : mag;
}
// Group16 scale byte from the BF16 K amax: E4M3(amax / 6) with the IEEE quotient (RN-even,
// saturating), always in [0x00, 0x7E] for finite non-negative amax. 0x00 (amax = 0, or amax/6 <=
// 2^-10) means "zero group": the codes are 0 and the scorer decodes Keff = +-0 through U(0) = 0. No
// unit-scale substitute and no 1/64 floor is used.
__device__ __forceinline__ uint32_t kv4_scale_byte(float amax) {
  return e4m3_from_f32(__fdiv_rn(amax, 6.0f));
}
// Effective K8 used by the scorer: e4m3_rn_sat(E2M1(code) * scale).
__device__ __forceinline__ uint32_t kv4_effective_byte(uint32_t nib, uint32_t scale_byte) {
  return e4m3_from_f32(__fmul_rn(e2m1_value(nib), e4m3_to_f32(scale_byte)));
}

// Sigmoid in FP32 via exp (the reference sigmoid is FP32; no fast-math substitution).
__device__ __forceinline__ float sigmoid_f32(float x) {
  return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x)));
}

// FP16 helpers for indexer scores.
__device__ __forceinline__ uint16_t f32_to_f16_bits(float v) {
  return __half_as_ushort(__float2half_rn(v));
}
__device__ __forceinline__ float f16_bits_to_f32(uint16_t b) {
  return __half2float(__ushort_as_half(b));
}
// Monotone 16-bit key for descending FP16 order (no NaN inputs; signed zeros compare equal by
// mapping -0 -> +0).
__device__ __forceinline__ uint32_t f16_desc_key(uint16_t b) {
  if (b == 0x8000u)
    b = 0;
  return (b & 0x8000u) ? uint32_t(~b & 0xffffu) : uint32_t(b | 0x8000u);
}

// ---- NVFP4 activation quantizers (input and activation quantizer building blocks) ----
// E2M1 magnitude code of q >= 0: magnitudes 0,.5,1,1.5,2,3,4,6; boundaries
// [.25,.75,1.25,1.75,2.5,3.5,5], an exact boundary -> lower bin (E2M1tz). (The KV4 path of the
// indexer uses the hardware cvt.rn e2m1x2.)
__device__ __forceinline__ uint32_t e2m1_encode_mag(float q) {
  uint32_t n = 0;
  n += (q > 0.25f);
  n += (q > 0.75f);
  n += (q > 1.25f);
  n += (q > 1.75f);
  n += (q > 2.5f);
  n += (q > 3.5f);
  n += (q > 5.0f);
  return n;
}
// E2M1tz code of v: nearest E2M1 magnitude of min(|v|, 6) with exact midpoints rounded toward zero
// (the `e2m1_encode_mag` boundary rule), sign bit only when the magnitude code is nonzero (the
// zero-sign rule).
__device__ __forceinline__ uint32_t e2m1_tz_code(float v) {
  const uint32_t mag = e2m1_encode_mag(fabsf(v));
  return mag | ((v < 0.f && mag != 0u) ? 8u : 0u);
}
// Exact product split for the Qin denominators: d = u * p with u a UE4M3 value (4 significant bits)
// or 6.0 and p the FP32 per-token scale; the 28-bit product is held exactly as dh + dl.
struct ProdSplit {
  float dh, dl, inv;
};
__device__ __forceinline__ ProdSplit prod_split(float u, float p) {
  ProdSplit d;
  d.dh = __fmul_rn(u, p);
  d.dl = fmaf(u, p, -d.dh); // exact residue (u*p has at most 28 significant bits)
  d.inv = __fdiv_rn(1.f, d.dh);
  return d;
}
// RN(n / (u*p)) as the reference evaluates it (one rounding of the exact quotient): q0 = RN(n/dh),
// the exact FP32-representable remainder n - q0*dh, its correction by the residue -q0*dl, and one
// correctly rounded add of the tiny correction term (its own relative error of 2^-24 is far below
// the rounding decision).
__device__ __forceinline__ float div_rn_by_product(float n, const ProdSplit &d) {
  const float q0 = __fdiv_rn(n, d.dh);
  const float r0 = fmaf(-q0, d.dh, n);
  const float r = fmaf(-q0, d.dl, r0);
  return __fadd_rn(q0, __fmul_rn(r, d.inv));
}

} // namespace m3
