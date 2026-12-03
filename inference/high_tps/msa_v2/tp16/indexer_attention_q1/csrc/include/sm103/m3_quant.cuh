// Numerics helpers matching the M4 reference numerics: BF16 boundaries, portable
// MXFP8 quantizer (Qmx with the zero-group payload flush), unit-scale E4M3 encoders, Gemma norm,
// RoPE, KV4 (E2M1 RN-even codes + E4M3(amax/6) group16 scales, encoded from the BF16 index K / Q
// rows) encode.
#pragma once
#include "m3_abi.h"

namespace m3 {

__device__ __forceinline__ float bf16_lo(uint32_t packed) { return __uint_as_float(packed << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t packed) { return __uint_as_float(packed & 0xffff0000u); }
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {   // RN-even, lo in bits 15:0
  uint32_t r; asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ uint16_t f32_to_bf16_bits(float v) { return uint16_t(pack_bf16x2(v, 0.f) & 0xffffu); }
__device__ __forceinline__ float round_bf16(float v) { return bf16_lo(pack_bf16x2(v, 0.f)); }

// E4M3 <-> FP32
__device__ __forceinline__ uint32_t e4m3x2_from_f32(float lo, float hi) {   // RN, saturate to +-448, lo in byte 0
  uint16_t r; asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ uint32_t e4m3_from_f32(float v) { return e4m3x2_from_f32(v, 0.f) & 0xffu; }
__device__ __forceinline__ float e4m3_to_f32(uint32_t byte) {
  uint32_t bf; asm volatile("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(bf) : "h"(uint16_t(byte & 0xffu)));   // exact
  return __uint_as_float(bf << 16);
}
// Four e4m3 bytes (u32) -> four floats.
__device__ __forceinline__ void e4m3x4_to_f32(uint32_t v, float (&f)[4]) {
  uint32_t lo, hi;
  asm volatile("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(lo) : "h"(uint16_t(v & 0xffffu)));
  asm volatile("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(hi) : "h"(uint16_t(v >> 16)));
  f[0] = bf16_lo(lo); f[1] = bf16_hi(lo); f[2] = bf16_lo(hi); f[3] = bf16_hi(hi);
}
__device__ __forceinline__ float ue8m0_f32(uint32_t s) { return __uint_as_float(s ? (s << 23) : 0x00400000u); }
__device__ __forceinline__ float pow2i(int e) {          // 2^e for e in [-127, 127] (subnormal for e=-127..-149 handled to -127)
  return e >= -126 ? __uint_as_float(uint32_t(e + 127) << 23) : __uint_as_float(0x00400000u >> (-126 - e));
}

// Portable MXFP8 exponent decision (Qmx rule): e = clamp(ceil(log2(amax/448)), -127, 127), zero group -> -127.
// FP32 IEEE division then frexp: exact for BF16-valued amax and mirrors the reference's frexp form.
__device__ __forceinline__ int mx_exponent(float amax) {
  if (amax == 0.f) return -127;
  const float a = __fdiv_rn(amax, 448.f);
  int ex; const float m = frexpf(a, &ex);        // a = m * 2^ex, m in [0.5,1)
  int e = ex - (m == 0.5f ? 1 : 0);
  return e < -127 ? -127 : (e > 127 ? 127 : e);
}
// Bit-exact specialization when amax is an exact, finite, non-negative BF16
// value represented in FP32.  Since 448 = 1.75 * 2^8, the covering exponent
// is the BF16 unbiased exponent minus eight, plus one exactly when the BF16
// significand exceeds 1.75.  This is the rule the sliced NORM (mx_exponent_bf16_bits) uses.
__device__ __forceinline__ int mx_exponent_bf16_value(float amax) {
  const uint32_t b = __float_as_uint(amax) >> 16;
  const int be = int((b >> 7) & 0xffu);
  if (be == 0) return -127;
  int e = (be - 127) - 8 + int((b & 0x7fu) > 0x60u);
  return e < -127 ? -127 : (e > 127 ? 127 : e);
}
// Quantize one value of a group with exponent e: payload = e4m3_rn_sat(v * 2^-e).
__device__ __forceinline__ float mx_scale_mul(int e) { return pow2i(-e); }
__device__ __forceinline__ uint32_t mx_scale_byte(int e) { return uint32_t(e + 127); }
// Qmx zero group: scale byte 0, i.e. e == -127 after clamping <=> amax <= 448 * 2^-127 (the all-zero
// group included), carries an all-zero payload (+0 bytes, not E4M3(v * 2^127)). Callers AND their packed E4M3 payload
// words with this mask; every nonzero group (e > -127) is untouched.
__device__ __forceinline__ uint32_t qmx_payload_mask(int e) { return e == -127 ? 0u : 0xffffffffu; }

// ---- Gemma-norm statistics = torch's (z*z).mean(-1) bit for bit -------------------------------------------------
// ATen Reduce.cuh (vectorized-input path): the reduce block has BW lanes per output row (32, or 64 when the outputs
// are few); torch lane l takes float4 vectors l + BW*i into 4 accumulators (RN adds from 0), combines ((a0+a1)+a2)+a3,
// lane l and l+32 are added (BW == 64), then a shfl_down tree with offsets 16,8,4,2,1; mean = RN(sum * RN(1/D)).
// The squares are separate RN products (torch runs z*z as its own kernel). rs = rsqrt.approx.f32(RN(mean + eps)),
// the instruction torch.rsqrt uses. Any other order/FMA use flips ~1 BF16 element per call and thus E4M3 bytes.
__host__ __device__ constexpr int torch_reduce_bw(int n_outputs, int d) {
  const int nvec = d / 4;
  int dim0 = 1; while (dim0 * 2 <= nvec) dim0 *= 2; if (dim0 > 512) dim0 = 512;
  int dim1 = 1; while (dim1 * 2 <= n_outputs) dim1 *= 2; if (dim1 > 512) dim1 = 512;
  int bw = dim0 < 32 ? dim0 : 32;
  const int bh = dim1 < 512 / bw ? dim1 : 512 / bw;
  bw = dim0 < 512 / bh ? dim0 : 512 / bh;
  return bw;
}
// one torch lane's partial; q4(vec) returns the 4 RN squares of float4 vector `vec` (elements 4*vec .. 4*vec+3)
template <int D, int BW, class Q4>
__device__ __forceinline__ float torch_lane_sumsq(Q4 q4, int torch_lane) {
  constexpr int kVpt = (D / 4) / BW;
  static_assert((D / 4) % BW == 0 && D % 4 == 0, "torch reduce: no tail handling");
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
  for (int i = 0; i < kVpt; ++i) {
    const float4 v = q4(torch_lane + BW * i);
    a0 = __fadd_rn(a0, v.x); a1 = __fadd_rn(a1, v.y); a2 = __fadd_rn(a2, v.z); a3 = __fadd_rn(a3, v.w);
  }
  return __fadd_rn(__fadd_rn(__fadd_rn(a0, a1), a2), a3);
}
// warp tree (all 32 lanes call with their lane's value); returns RN(sum * RN(1/D)), uniform over the warp
template <int D>
__device__ __forceinline__ float torch_tree_mean(float val, int lane) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) { const float o = __shfl_down_sync(0xffffffffu, val, off); val = __fadd_rn(val, o); }
  val = __shfl_sync(0xffffffffu, val, 0);
  constexpr float kInvD = 1.0f / float(D);
  return __fmul_rn(val, kInvD);
}
// whole statistic for one row computed by one warp
template <int D, int BW, class Q4>
__device__ __forceinline__ float torch_mean_sq_warp(Q4 q4, int lane) {
  static_assert(BW == 32 || BW == 64, "torch reduce: BW is 32 or 64 for our shapes");
  float val = torch_lane_sumsq<D, BW>(q4, lane);
  if constexpr (BW == 64) val = __fadd_rn(val, torch_lane_sumsq<D, BW>(q4, lane + 32));
  return torch_tree_mean<D>(val, lane);
}
// rs from the mean: rsqrt.approx.f32 (MUFU.RSQ), the same instruction torch.rsqrt uses on CUDA
__device__ __forceinline__ float gemma_rs_mean(float mean, float eps) { return rsqrtf(__fadd_rn(mean, eps)); }
// z-loaders for the input norm: 4 consecutive elements at 4*vec of token row `xrow`/`rrow` (BF16 x + BF16 residual)
struct ZSqBf16Add {
  const __nv_bfloat16* x; const __nv_bfloat16* r;
  __device__ __forceinline__ float4 operator()(int vec) const {
    const uint2 a = *reinterpret_cast<const uint2*>(x + 4 * vec), b = *reinterpret_cast<const uint2*>(r + 4 * vec);
    const float z0 = __fadd_rn(bf16_lo(a.x), bf16_lo(b.x)), z1 = __fadd_rn(bf16_hi(a.x), bf16_hi(b.x));
    const float z2 = __fadd_rn(bf16_lo(a.y), bf16_lo(b.y)), z3 = __fadd_rn(bf16_hi(a.y), bf16_hi(b.y));
    return make_float4(__fmul_rn(z0, z0), __fmul_rn(z1, z1), __fmul_rn(z2, z2), __fmul_rn(z3, z3));
  }
};
// squares of 4 consecutive BF16 values (projection rows for the Q/K norms)
struct ZSqBf16 {
  const __nv_bfloat16* v;
  __device__ __forceinline__ float4 operator()(int vec) const {
    const uint2 a = *reinterpret_cast<const uint2*>(v + 4 * vec);
    const float z0 = bf16_lo(a.x), z1 = bf16_hi(a.x), z2 = bf16_lo(a.y), z3 = bf16_hi(a.y);
    return make_float4(__fmul_rn(z0, z0), __fmul_rn(z1, z1), __fmul_rn(z2, z2), __fmul_rn(z3, z3));
  }
};
// n = B(z * rs * (1 + g))
__device__ __forceinline__ float gemma_apply(float z, float rs, float g) { return round_bf16(__fmul_rn(__fmul_rn(z, rs), __fadd_rn(1.f, g))); }

// RoPE on a half-split pair (a = x[d], b = x[d+32]) with FP32 cos/sin -> BF16 results.
__device__ __forceinline__ void rope_pair(float a, float b, float c, float s, float& out_a, float& out_b) {
  out_a = round_bf16(__fsub_rn(__fmul_rn(a, c), __fmul_rn(b, s)));
  out_b = round_bf16(__fadd_rn(__fmul_rn(a, s), __fmul_rn(b, c)));
}
// ---- KV4 (index K centroids and index Q) ----
// Two FP32 quotients -> one packed E2M1 byte: RN-even onto {0,.5,1,1.5,2,3,4,6} (exact midpoints
// .25/1.25/2.5/5 go down, .75/1.75/3.5 up), |q| > 6 saturates to +-6, -0 -> 0x8; `lo` (even dim 2j)
// lands in bits [0,4), `hi` (dim 2j+1) in bits [4,8) = the public row layout. Arguments are finite
// (index rows are finite BF16).
__device__ __forceinline__ uint32_t e2m1x2_from_f32(float lo, float hi) {
  uint32_t r;
  asm("{\n\t.reg .b8 b0;\n\tcvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n\tmov.b32 %0, {b0, b0, b0, "
      "b0};\n\t}"
      : "=r"(r)
      : "f"(lo), "f"(hi));
  return r & 0xffu;
}

}  // namespace m3
