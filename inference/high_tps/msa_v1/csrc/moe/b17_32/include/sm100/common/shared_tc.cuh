#pragma once

#include "include/sm100/common/m3_numeric.cuh"
#include <cstdint>
#include <cuda_runtime.h>

// Native tcgen05 primitives of the MXFP8 shared expert. Scales remain
// independent raw UE8M0 operands of the block-scaled tensor instruction;
// multiplying scale factors in FP32 would lose valid extreme-scale inputs.

namespace moe_b17_32::shared_tc {

__device__ __forceinline__ uint32_t smem_addr(void const *p) {
  return uint32_t(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ uint64_t desc_encode(uint64_t x) { return (x & 0x3ffffull) >> 4; }

__device__ __forceinline__ uint64_t value_desc(void const *p) {
  // K-major E4M3 rows with 128-byte swizzle, identically for A and B.
  return desc_encode(smem_addr(p)) | (desc_encode(16) << 16) | (desc_encode(8 * 128) << 32) |
         (1ull << 46) | (2ull << 61);
}

__device__ __forceinline__ uint64_t scale_desc(void const *p) {
  return desc_encode(smem_addr(p)) | (desc_encode(16) << 16) | (desc_encode(8 * 16) << 32) |
         (1ull << 46);
}

// Release the tensor-memory allocation permit with one complete warp.
// MMA/copy/commit are instead issued by one elected consumer thread.
__device__ __forceinline__ void tmem_relinquish() {
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void commit(uint32_t barrier) {
  asm volatile(
      "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(barrier)
      : "memory");
}

__device__ __forceinline__ void copy_scales(uint32_t destination, uint64_t descriptor) {
  asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(destination),
               "l"(descriptor)
               : "memory");
}
// The same instructions, executed only if `enable` (a warm-up pass runs its
// loop body once with every tensor instruction and commit disabled, so the
// code is resident before the first operands land).
__device__ __forceinline__ void commit_if(uint32_t barrier, bool enable) {
  asm volatile(
      "{ .reg .pred en; setp.ne.b32 en,%1,0; "
      "@en tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0]; }" ::"r"(
          barrier),
      "r"(int(enable))
      : "memory");
}
__device__ __forceinline__ void copy_scales_if(uint32_t destination, uint64_t descriptor,
                                               bool enable) {
  asm volatile("{ .reg .pred en; setp.ne.b32 en,%2,0; "
               "@en tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1; }" ::"r"(destination),
               "l"(descriptor), "r"(int(enable))
               : "memory");
}

__device__ __forceinline__ float mul_ftz(float x, float y) {
  float z;
  asm("mul.ftz.f32 %0,%1,%2;" : "=f"(z) : "f"(x), "f"(y));
  return z;
}
// Shared-expert activation, in fast-math semantics: BF16-rounded
// gate/up, clamped, approximate sigmoid reciprocal, flush-to-zero products,
// and a BF16-rounded result before MXFP8 quantization.
__device__ __forceinline__ float activation(float gate, float up) {
  gate = fminf(m3::bf16_round(gate), 7.f);
  up = fminf(fmaxf(m3::bf16_round(up), -7.f), 7.f);
  float const sigmoid = __fdividef(1.f, 1.f + __expf(-1.702f * gate));
  return m3::bf16_round(mul_ftz(mul_ftz(gate, sigmoid), up + 1.f));
}

__device__ __forceinline__ void quantize(float value, uint8_t *output, uint8_t *scales,
                                         int channel) {
  // The group amax follows fmaxf semantics for exceptional values too.
  int const magnitude = __float_as_int(fabsf(value));
  int const ordered = magnitude > 0x7f800000 ? -1 : magnitude;
  float const amax = __int_as_float(__reduce_max_sync(0xffffffffu, ordered));
  uint8_t const scale = m3::ue8m0_up(amax * (1.f / 448.f));
  output[channel] = m3::to_e4m3(value * m3::input_inv_scale(scale));
  if (!(channel & 31))
    scales[channel / 32] = scale;
}

} // namespace moe_b17_32::shared_tc
