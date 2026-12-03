#pragma once

// tcgen05 primitives of the batched draft: tensor-memory allocation, the MMA kinds the kernels use
// (kind::f16 with BF16 operands, kind::mxf8f6f4 with UE8M0 block scales), commits, loads / stores
// and the shared-memory descriptors of 64-byte swizzled operands.

#include "common/layout.h"

namespace dspark_draft {
namespace {

// One lane of a converged warp, elected by elect.sync (it waits for every lane of the mask, then
// elects the lowest one, lane 0): the compiler knows a single thread issues the guarded code (no
// per-lane issue loop around each tcgen05 instruction).
__device__ __forceinline__ bool elect_one_sync() {
  uint32_t pred = 0;
  asm volatile("{\n\t.reg .pred p;\n\telect.sync _|p, 0xffffffff;\n\tselp.u32 %0, 1, 0, p;\n\t}"
               : "=r"(pred));
  return pred != 0;
}

constexpr uint32_t kTmemCols = 512;

__device__ __forceinline__ void tc_fence_after() {
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}
__device__ __forceinline__ void tc_fence_before() {
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}
// One warp: all 512 columns to *dst_s (shared), the allocation permit relinquished.
__device__ __forceinline__ void tc_tmem_alloc(uint32_t dst_s) {
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(dst_s),
               "r"(kTmemCols)
               : "memory");
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
  tc_fence_before();
}
__device__ __forceinline__ void tc_tmem_dealloc(uint32_t taddr) {
  asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(taddr), "r"(kTmemCols)
               : "memory");
}
// The mbarrier (count 1) completes its phase when every tcgen05 async op issued so far by this
// thread has completed.
__device__ __forceinline__ void tc_commit(uint32_t bar_s) {
  asm volatile(
      "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(bar_s)
      : "memory");
}
// D (tensor memory) (+)= A (shared) x B (shared), BF16 operands, FP32 accumulation, K = 16.
__device__ __forceinline__ void tc_mma_bf16(uint32_t d_tmem, uint64_t adesc, uint64_t bdesc,
                                            uint32_t idesc, bool acc) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
               "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n\t}" ::"r"(d_tmem),
               "l"(adesc), "l"(bdesc), "r"(idesc), "r"(uint32_t(acc))
               : "memory");
}
// The same with the A operand in tensor memory ([M = 128 lanes][K = 16 bf16 = 8 columns] at
// a_tmem).
__device__ __forceinline__ void tc_mma_bf16_ta(uint32_t d_tmem, uint32_t a_tmem, uint64_t bdesc,
                                               uint32_t idesc, bool acc) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
               "tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, p;\n\t}" ::"r"(d_tmem),
               "r"(a_tmem), "l"(bdesc), "r"(idesc), "r"(uint32_t(acc))
               : "memory");
}
// D (+)= (A x 2^sfa) x (B x 2^sfb): E4M3 operands, one UE8M0 scale per row of A / column of B per K
// = 32 step, the scale bytes read from tensor memory at sfa / sfb (the byte within the word
// selected by the descriptor's SFA / SFB id).
__device__ __forceinline__ void tc_mma_mx(uint32_t d_tmem, uint64_t adesc, uint64_t bdesc,
                                          uint32_t idesc, uint32_t sfa, uint32_t sfb, bool acc) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %6, 0;\n\t"
               "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X [%0], %1, %2, "
               "%3, [%4], [%5], p;\n\t}" ::"r"(d_tmem),
               "l"(adesc), "l"(bdesc), "r"(idesc), "r"(sfa), "r"(sfb), "r"(uint32_t(acc))
               : "memory");
}
// Instruction descriptors. kind::f16, BF16 A / B, FP32 D, K-major A and B (bits 15, 16 clear), N >>
// 3 at bit 17, M >> 4 at 24.
__host__ __device__ constexpr uint32_t idesc_bf16(int n, int m, bool b_mn_major) {
  return (1u << 4) | (1u << 7) | (1u << 10) | (b_mn_major ? (1u << 16) : 0u) |
         (uint32_t(n >> 3) << 17) | (uint32_t(m >> 4) << 24);
}
// kind::mxf8f6f4: E4M3 A / B (type codes 0), UE8M0 scales (bit 23), M >> 7 at bit 27, N >> 3 at bit
// 17, the scale byte ids of A (bits 29-30) and B (bits 4-5).
__host__ __device__ constexpr uint32_t idesc_mx(int n, int sf_id) {
  return (uint32_t(sf_id) << 4) | (uint32_t(n >> 3) << 17) | (1u << 23) | (1u << 27) |
         (uint32_t(sf_id) << 29);
}
// Shared memory descriptors, 64-byte swizzle (bits 61-63 = 4), version bit 46. K-major: rows of 64
// bytes, SBO = 8 rows x 64 B, LBO unused (1). MN-major: regions of [rows][64 B] along MN, LBO = the
// region stride, SBO = 8 K-rows x 64 B.
__device__ __forceinline__ uint64_t desc_k64(uint32_t addr) {
  return uint64_t((addr & 0x3FFFFu) >> 4) | (uint64_t(1) << 16) | (uint64_t(512u >> 4) << 32) |
         (uint64_t(1) << 46) | (uint64_t(4) << 61);
}
__device__ __forceinline__ uint64_t desc_mn64(uint32_t addr, uint32_t region_bytes) {
  return uint64_t((addr & 0x3FFFFu) >> 4) | (uint64_t((region_bytes & 0x3FFFFu) >> 4) << 16) |
         (uint64_t(512u >> 4) << 32) | (uint64_t(1) << 46) | (uint64_t(4) << 61);
}
// The GEMM descriptors as two words, so a stage loop can carry the low word and advance it by the
// slot stride (16-byte units; an address below 256 KiB never carries out of the field): the low
// word (desc_lo) is the start-address field and the leading byte offset 1, the high word the form's
// constant fields. kDescK128Hi: K-major, 128-byte swizzle (bits 61-63 = 2), rows of 128 bytes, SBO
// = 8 rows x 128 B, LBO unused; the region base is 1024-byte aligned and a K step of 32 bytes
// advances the start address inside the swizzle atom. kDescSfAtomHi: the source of a scale-factor
// atom (32 lanes x 16 B, no swizzle: core matrices of 8 lanes x 16 B, SBO = 128 B).
constexpr uint32_t kDescK128Hi =
    uint32_t(((uint64_t(1024u >> 4) << 32) | (uint64_t(1) << 46) | (uint64_t(2) << 61)) >> 32);
constexpr uint32_t kDescSfAtomHi =
    uint32_t(((uint64_t(128u >> 4) << 32) | (uint64_t(1) << 46)) >> 32);
__device__ __forceinline__ uint32_t desc_lo(uint32_t addr) {
  return ((addr & 0x3FFFFu) >> 4) | (1u << 16);
}
__device__ __forceinline__ uint64_t desc_join(uint32_t hi, uint32_t lo) {
  return (uint64_t(hi) << 32) | lo;
}
// Copy a scale-factor atom (shared memory) into tensor memory: 32 lanes x 128 bits into the four
// lane quarters (columns taddr .. taddr + 3 of every lane).
__device__ __forceinline__ void tc_cp_sf(uint32_t taddr, uint64_t sdesc) {
  asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(taddr), "l"(sdesc)
               : "memory");
}
// Byte offset of 16-byte chunk c16 (0..3) of row r inside a 64-byte-swizzled K-major region of
// 64-byte rows.
__host__ __device__ constexpr uint32_t swz64_off(int r, int c16) {
  return uint32_t(r) * 64u + uint32_t((c16 ^ ((r >> 1) & 3)) << 4);
}

__device__ __forceinline__ void tc_ld32(uint32_t taddr, float (&r)[32]) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
               "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
               : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]), "=f"(r[4]), "=f"(r[5]), "=f"(r[6]),
                 "=f"(r[7]), "=f"(r[8]), "=f"(r[9]), "=f"(r[10]), "=f"(r[11]), "=f"(r[12]),
                 "=f"(r[13]), "=f"(r[14]), "=f"(r[15]), "=f"(r[16]), "=f"(r[17]), "=f"(r[18]),
                 "=f"(r[19]), "=f"(r[20]), "=f"(r[21]), "=f"(r[22]), "=f"(r[23]), "=f"(r[24]),
                 "=f"(r[25]), "=f"(r[26]), "=f"(r[27]), "=f"(r[28]), "=f"(r[29]), "=f"(r[30]),
                 "=f"(r[31])
               : "r"(taddr));
}
__device__ __forceinline__ void tc_ld16(uint32_t taddr, float (&r)[16]) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
               : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]), "=f"(r[4]), "=f"(r[5]), "=f"(r[6]),
                 "=f"(r[7]), "=f"(r[8]), "=f"(r[9]), "=f"(r[10]), "=f"(r[11]), "=f"(r[12]),
                 "=f"(r[13]), "=f"(r[14]), "=f"(r[15])
               : "r"(taddr));
}
__device__ __forceinline__ void tc_ld_wait() {
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ void tc_st_wait() {
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ void tc_st32(uint32_t taddr, uint32_t const (&v)[32]) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], "
               "{%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,"
               "%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32};" ::"r"(taddr),
               "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]), "r"(v[6]),
               "r"(v[7]), "r"(v[8]), "r"(v[9]), "r"(v[10]), "r"(v[11]), "r"(v[12]), "r"(v[13]),
               "r"(v[14]), "r"(v[15]), "r"(v[16]), "r"(v[17]), "r"(v[18]), "r"(v[19]), "r"(v[20]),
               "r"(v[21]), "r"(v[22]), "r"(v[23]), "r"(v[24]), "r"(v[25]), "r"(v[26]), "r"(v[27]),
               "r"(v[28]), "r"(v[29]), "r"(v[30]), "r"(v[31])
               : "memory");
}
// The maximum over 32 columns of the lane's row and the values.
__device__ __forceinline__ float tc_ld32_max(uint32_t taddr, float (&r)[32]) {
  float m;
  asm volatile("tcgen05.ld.red.sync.aligned.32x32b.x32.max.f32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
               "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, [%33];"
               : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]), "=f"(r[4]), "=f"(r[5]), "=f"(r[6]),
                 "=f"(r[7]), "=f"(r[8]), "=f"(r[9]), "=f"(r[10]), "=f"(r[11]), "=f"(r[12]),
                 "=f"(r[13]), "=f"(r[14]), "=f"(r[15]), "=f"(r[16]), "=f"(r[17]), "=f"(r[18]),
                 "=f"(r[19]), "=f"(r[20]), "=f"(r[21]), "=f"(r[22]), "=f"(r[23]), "=f"(r[24]),
                 "=f"(r[25]), "=f"(r[26]), "=f"(r[27]), "=f"(r[28]), "=f"(r[29]), "=f"(r[30]),
                 "=f"(r[31]), "=f"(m)
               : "r"(taddr));
  return m;
}

} // namespace
} // namespace dspark_draft
