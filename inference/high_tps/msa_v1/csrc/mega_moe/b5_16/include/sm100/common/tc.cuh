#pragma once
#include <cstdint>
#include <cuda_runtime.h>

#include "include/sm100/common/shared_tc.cuh"
#include "include/sm100/common/sync.cuh"

// Descriptors and native tcgen05 operations with a runtime N.
namespace mega_moe_b5_16::kernels {
using shared_tc::commit;
using shared_tc::copy_scales;
using shared_tc::desc_encode;
using shared_tc::scale_desc;
using shared_tc::value_desc;

// K-major SW128 rows with an explicit stride between eight-row atoms.
__device__ __forceinline__ uint64_t value_desc_sbo(void const *p, uint32_t sbo) {
  uint64_t const d = value_desc(p);
  return (d & ~(0x3fffull << 32)) | (desc_encode(sbo) << 32);
}
// K-major SW64 rows (64-byte rows, eight-row atoms 512 bytes apart): the
// K128 panel of a routed FC2 page.
__device__ __forceinline__ uint64_t value_desc_sw64(void const *p) {
  return desc_encode(smem_address(p)) | (desc_encode(16) << 16) | (desc_encode(8 * 64) << 32) |
         (1ull << 46) | (4ull << 61);
}
// K-major, non-swizzled N8 operand: 16-byte chunk c of column n at c*128+n*16.
__device__ __forceinline__ uint64_t column_desc(void const *p) {
  return desc_encode(smem_address(p)) | (desc_encode(128) << 16) | (desc_encode(1024) << 32) |
         (1ull << 46);
}
// The same layout for N8 column blocks `block` bytes apart (N16 = two blocks):
// the leading offset steps K chunks, the stride offset steps eight columns.
__device__ __forceinline__ uint64_t column_desc_blocks(void const *p, uint32_t block) {
  return desc_encode(smem_address(p)) | (desc_encode(128) << 16) | (desc_encode(block) << 32) |
         (1ull << 46);
}

// NVFP4 x NVFP4, UE4M3 block16 scales, M128 x N x K64 (N = 8 or 16, a
// runtime field of the instruction descriptor), FP32 D.
__device__ __forceinline__ void mma_nvf4(uint32_t d, uint64_t a, uint64_t b, uint32_t sfa,
                                         uint32_t sfb, bool accumulate, int n) {
  uint32_t const descriptor = (1u << 7) | (1u << 10) | (uint32_t(n >> 3) << 17) | (1u << 27);
  asm volatile("{ .reg .pred acc; setp.ne.b32 acc,%6,0; "
               "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 "
               "[%0],%1,%2,%3,[%4],[%5],acc; }" ::"r"(d),
               "l"(a), "l"(b), "r"(descriptor), "r"(sfa), "r"(sfb), "r"(int(accumulate))
               : "memory");
}
// E4M3 x E4M3, UE8M0 scales, M128 x N x K32, FP32 D. The scale byte selects
// the K32 phase within each four-scale TMEM word.
__device__ __forceinline__ void mma_mxf8(uint32_t d, uint64_t a, uint64_t b, uint32_t sfa,
                                         uint32_t sfb, bool accumulate, uint32_t scale_byte,
                                         int n) {
  uint32_t const descriptor =
      (uint32_t(n >> 3) << 17) | (1u << 23) | (1u << 27) | (scale_byte << 29) | (scale_byte << 4);
  asm volatile("{ .reg .pred p; setp.ne.b32 p, %6, 0; "
               "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale "
               "[%0], %1, %2, %3, [%4], [%5], p; }" ::"r"(d),
               "l"(a), "l"(b), "r"(descriptor), "r"(sfa), "r"(sfb), "r"(int(accumulate))
               : "memory");
}

__device__ __forceinline__ void fence_after() {
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}
__device__ __forceinline__ void fence_before() {
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}
__device__ __forceinline__ uint32_t lane_base(int warp) { return uint32_t(warp & 3) << 21; }

__device__ __forceinline__ void tmem_load8(uint32_t address, float (&v)[8]) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
               : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]),
                 "=f"(v[7])
               : "r"(address)
               : "memory");
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ void tmem_load4(uint32_t address, float (&v)[4]) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x4.b32 {%0,%1,%2,%3}, [%4];"
               : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3])
               : "r"(address)
               : "memory");
}
__device__ __forceinline__ void tmem_wait_load() {
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ void tmem_store4(uint32_t address, uint32_t x, uint32_t y, uint32_t z,
                                            uint32_t w) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x4.b32 [%0], {%1,%2,%3,%4};" ::"r"(address), "r"(x),
               "r"(y), "r"(z), "r"(w)
               : "memory");
}
// Eight N8 scale words at the two-column spacing: {w0,0,w1,0,...,w7,0}.
__device__ __forceinline__ void tmem_store_spaced8(uint32_t address, uint32_t const (&w)[8]) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x16.b32 [%0],"
               "{%1,%9,%2,%9,%3,%9,%4,%9,%5,%9,%6,%9,%7,%9,%8,%9};" ::"r"(address),
               "r"(w[0]), "r"(w[1]), "r"(w[2]), "r"(w[3]), "r"(w[4]), "r"(w[5]), "r"(w[6]),
               "r"(w[7]), "r"(0)
               : "memory");
}
// Four N8 scale words at the two-column spacing: {w0,0,w1,0,w2,0,w3,0}.
__device__ __forceinline__ void tmem_store_spaced4(uint32_t address, uint32_t const (&w)[4]) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0],"
               "{%1,%5,%2,%5,%3,%5,%4,%5};" ::"r"(address),
               "r"(w[0]), "r"(w[1]), "r"(w[2]), "r"(w[3]), "r"(0)
               : "memory");
}
__device__ __forceinline__ void tmem_wait_store() {
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
}
} // namespace mega_moe_b5_16::kernels
