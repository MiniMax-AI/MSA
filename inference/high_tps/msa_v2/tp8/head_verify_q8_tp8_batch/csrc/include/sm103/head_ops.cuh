// HEAD pieces shared by the kernels of head_gemm_kernel.cu (head_norm -> head_gemm ->
// head_finish_pdl): the FINISH shared-memory layout, the private-key format (packed_local_top1) and
// the norm's rs rule (head_rs).
#pragma once
#include "m3_sync.cuh"

#include "m3_quant.cuh"

namespace m3 {
namespace head {

// ---- FINISH dynamic shared-memory layout (bytes from the dynamic smem base) ---------------------
// FINISH reads and writes two arrays, at kFoldOff and kPredOff; the FINISH launch reserves
// kScratchBytes of dynamic shared memory (part of its launch configuration).
constexpr uint32_t kFoldPlaneWords = uint32_t(kQ) * 16 * kConsumerWarps; // 1024
constexpr uint32_t kFoldPlanes = 2;
constexpr uint32_t kFoldOff = 0; // u32 [kQ] the rank's winner per row of the request
constexpr uint32_t kFoldBytes = kFoldPlanes * kFoldPlaneWords * 4; // 8192
constexpr uint32_t kPredOff = kFoldOff + kFoldBytes; // u32 [8] final gids of a request
constexpr uint32_t kRedOff = kPredOff + 32;
constexpr uint32_t kBestOff = kRedOff + 264 * 4;
constexpr uint32_t kScratchBytes =
    (kBestOff + uint32_t(kRowsCap) * 4 + 127) / 128 * 128; // 11392 at 64 requests

// ---- Top-1 order: (value descending, gid ascending). -0.0 == +0.0 compare equal -> the smaller
// gid (torch.argmax). ----
// Key = [order of the BF16 value][kLocalIdMask - local row][negative zero]: larger value, then
// smaller id, then +0 over -0.
__device__ __forceinline__ uint32_t packed_local_top1(float v, uint32_t g, int rank) {
  uint32_t b = __float_as_uint(v) >> 16;
  const uint32_t neg_zero = b == 0x8000u;
  if ((b & 0x7fffu) == 0u)
    b = 0u;
  const uint32_t order = (b & 0x8000u) ? (~b & 0xffffu) : (b ^ 0x8000u);
  const uint32_t local = g - uint32_t(rank) * uint32_t(kV16);
  return (order << (kLocalIdBits + 1)) | ((kLocalIdMask - local) << 1) | neg_zero;
}

// ---- NORM statistics ----------------------------------------------------------------------------
// Non-FTZ rsqrt.approx.f32 has maximum relative error 2^-22.9, tighter than the NORM budget of
// 2^-20.
__device__ __forceinline__ float head_rs(float mean) {
  const float m = __fadd_rn(mean, kRmsNormEps);
  float r;
  asm volatile("rsqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(m));
  return r;
}

} // namespace head
} // namespace m3
