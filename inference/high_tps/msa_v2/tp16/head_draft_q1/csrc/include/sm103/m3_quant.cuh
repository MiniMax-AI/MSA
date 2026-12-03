// Numerics helpers: BF16 boundaries and the torch-order norm statistic.
#pragma once
#include "m3_abi.h"

namespace m3 {

__device__ __forceinline__ float bf16_lo(uint32_t packed) { return __uint_as_float(packed << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t packed) { return __uint_as_float(packed & 0xffff0000u); }
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {   // RN-even, lo in bits 15:0
  uint32_t r; asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ float round_bf16(float v) { return bf16_lo(pack_bf16x2(v, 0.f)); }

// ---- Gemma-norm statistics = torch's (z*z).mean(-1) bit for bit -------------------------------------------------
// ATen Reduce.cuh (vectorized-input path, verified bit-exact against torch 2.14 on GB300 for [8,7168], [1,7168],
// [72,256], [64,256], [8,256], [128,128], [8,128]): the reduce block has BW lanes per output row (32, 64 when the
// outputs are few, 512 for one row); torch lane l takes float4 vectors l + BW*i into 4 accumulators (RN adds from 0),
// combines ((a0+a1)+a2)+a3, lanes l and l+32 are added (BW == 64), then a shfl_down tree with offsets 16,8,4,2,1;
// mean = RN(sum * RN(1/D)). The squares are separate RN products (torch runs z*z as its own kernel). Any other
// order / FMA use flips ~1 BF16 element per call; the x^-1/2 of RN(mean + eps) is formed by the caller (head_rs).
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
// whole statistic for one row computed by one warp (the 32- / 64-lane forms; the eight-row verify body of the
// shared norm source uses it, the draft form's 512-lane statistic is assembled in head_ops.cuh)
template <int D, int BW, class Q4>
__device__ __forceinline__ float torch_mean_sq_warp(Q4 q4, int lane) {
  static_assert(BW == 32 || BW == 64, "torch reduce: BW is 32 or 64 for our shapes");
  float val = torch_lane_sumsq<D, BW>(q4, lane);
  if constexpr (BW == 64) val = __fadd_rn(val, torch_lane_sumsq<D, BW>(q4, lane + 32));
  return torch_tree_mean<D>(val, lane);
}
// z-loader of the norm statistic: the 4 RN squares of z = RN(x + residual) at elements 4*vec .. 4*vec+3
struct ZSqBf16Add {
  const __nv_bfloat16* x; const __nv_bfloat16* r;
  __device__ __forceinline__ float4 operator()(int vec) const {
    const uint2 a = *reinterpret_cast<const uint2*>(x + 4 * vec), b = *reinterpret_cast<const uint2*>(r + 4 * vec);
    const float z0 = __fadd_rn(bf16_lo(a.x), bf16_lo(b.x)), z1 = __fadd_rn(bf16_hi(a.x), bf16_hi(b.x));
    const float z2 = __fadd_rn(bf16_lo(a.y), bf16_lo(b.y)), z3 = __fadd_rn(bf16_hi(a.y), bf16_hi(b.y));
    return make_float4(__fmul_rn(z0, z0), __fmul_rn(z1, z1), __fmul_rn(z2, z2), __fmul_rn(z3, z3));
  }
};

}  // namespace m3
