// Numerics helpers: BF16 boundaries and the torch-order norm statistic.
#pragma once
#include "m3_abi.h"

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
__device__ __forceinline__ float round_bf16(float v) { return bf16_lo(pack_bf16x2(v, 0.f)); }

// ---- Gemma-norm statistics in the order of torch's (z*z).mean(-1) -------------------------------
// The order of ATen's vectorized reduction (Reduce.cuh): the reduce block has BW lanes per output
// row (32, or 64 when the outputs are few); torch lane l takes float4 vectors l + BW*i into 4
// accumulators (RN adds from 0), combines ((a0+a1)+a2)+a3, lane l and l+32 are added (BW == 64),
// then a shfl_down tree with offsets 16,8,4,2,1; mean = RN(sum * RN(1/D)). The squares are separate
// RN products (torch runs z*z as its own kernel). Any other order or an FMA changes about one BF16
// element per call. torch_tree_mean is the final shfl_down tree: all 32 lanes call it with their
// lane's value; it returns RN(sum * RN(1/D)), uniform over the warp. The caller forms the x^-1/2 of
// RN(mean + eps).
template <int D> __device__ __forceinline__ float torch_tree_mean(float val) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float o = __shfl_down_sync(0xffffffffu, val, off);
    val = __fadd_rn(val, o);
  }
  val = __shfl_sync(0xffffffffu, val, 0);
  constexpr float kInvD = 1.0f / float(D);
  return __fmul_rn(val, kInvD);
}

} // namespace m3
