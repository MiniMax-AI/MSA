// Numerics helpers: BF16 boundaries and the Gemma norm statistic.
#pragma once
#include "m3_abi.h"

namespace m3 {

__device__ __forceinline__ float bf16_lo(uint32_t packed) { return __uint_as_float(packed << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t packed) { return __uint_as_float(packed & 0xffff0000u); }
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {   // RN-even, lo in bits 15:0
  uint32_t r; asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}

// Warp tree of the norm statistic (all 32 lanes call with their lane's partial): a shfl_down tree with offsets
// 16, 8, 4, 2, 1 of RN adds, then RN(sum * RN(1/D)); the result is uniform over the warp.
template <int D>
__device__ __forceinline__ float torch_tree_mean(float val, int lane) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) { const float o = __shfl_down_sync(0xffffffffu, val, off); val = __fadd_rn(val, o); }
  val = __shfl_sync(0xffffffffu, val, 0);
  constexpr float kInvD = 1.0f / float(D);
  return __fmul_rn(val, kInvD);
}
// rs from the mean: rsqrt.approx.f32 (MUFU.RSQ) of RN(mean + eps), inside the layer's 2^-20 relative budget.
__device__ __forceinline__ float gemma_rs_mean(float mean, float eps) { return rsqrtf(__fadd_rn(mean, eps)); }

}  // namespace m3
