#pragma once
// tcgen05 primitives shared by the projection unit engine (ia_attn_unit.cuh) and the transposed
// attention item (ia_tp7m_item.cuh): fences, the CTA's one tensor memory allocation, commits,
// tensor memory loads / stores, the polling barrier wait and the zero-filling 16-B cp.async; and
// tc_exp2, the MUFU ex2.approx.ftz.f32 of the softmax's p and the merge coefficients.
#include "ia_m3_ring.cuh"

namespace m3ia {
namespace attn {

constexpr uint32_t kTcTmemCols =
    512; // every CTA allocates the whole tensor memory once (entry) and frees it after its last
         // tcgen05 use (the layer kernel: warp kTmemWarp right after the OPROJ -> OWNER barrier,
         // ia_tp7m_body.cuh)

__device__ __forceinline__ void tc_fence_after() {
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}
__device__ __forceinline__ void tc_fence_before() {
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}
// One warp: kTcTmemCols columns to *dst_s (shared). Called once per CTA: an allocation after
// relinquishing the permit traps, so the CTA keeps its columns from entry until the same warp
// releases them (the layer kernel: after the OPROJ -> OWNER barrier; ia_tp7m_body.cuh).
__device__ __forceinline__ void tc_tmem_alloc(uint32_t dst_s) {
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(dst_s),
               "r"(kTcTmemCols)
               : "memory");
  tc_fence_before();
}
__device__ __forceinline__ void tc_tmem_dealloc(uint32_t taddr) {
  asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(taddr),
               "r"(kTcTmemCols)
               : "memory");
}
__device__ __forceinline__ void tc_ld_wait() {
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ void tc_st_wait() {
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
}
// Wait for an mbarrier phase: a tight poll of mbarrier.try_wait (no __nanosleep back-off; the
// try_wait itself suspends the thread for a system-dependent time while the phase is incomplete).
__device__ __forceinline__ void tc_bar_wait(uint32_t bar, uint32_t parity) {
  while (!mbar_try(bar, parity)) {
  }
}
// cp.async of 16 B with zero fill: src_bytes = 16 copies, 0 writes zeros (src is still an address
// operand).
__device__ __forceinline__ void cp_async_16_zfill(uint32_t dst_smem, const void *src,
                                                  uint32_t src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst_smem), "l"(src),
               "r"(src_bytes)
               : "memory");
}
__device__ __forceinline__ void cp_async_wait_0() {
  asm volatile("cp.async.wait_group 0;" ::: "memory");
}
// Generic-proxy shared memory writes of this thread (st.shared, completed cp.async) before later
// async-proxy reads.
__device__ __forceinline__ void fence_proxy_async_smem() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
// Generic-proxy global memory writes of this thread before later async-proxy (bulk / TMA) reads of
// them: made by the writing thread itself, before the barrier / release that publishes the data
// (the readers' acquire-side fences stay as well).
__device__ __forceinline__ void fence_proxy_async_global() {
  asm volatile("fence.proxy.async.global;" ::: "memory");
}
__device__ __forceinline__ float tc_exp2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

// ---- tensor memory loads / stores (32x32b: lane = TMEM lane of the warp's quarter, register i =
// column + i) ----
__device__ __forceinline__ void tmem_ld_x16(uint32_t taddr, float (&r)[16]) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
               : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]), "=f"(r[4]), "=f"(r[5]), "=f"(r[6]),
                 "=f"(r[7]), "=f"(r[8]), "=f"(r[9]), "=f"(r[10]), "=f"(r[11]), "=f"(r[12]),
                 "=f"(r[13]), "=f"(r[14]), "=f"(r[15])
               : "r"(taddr));
}
__device__ __forceinline__ void tmem_ld_x32(uint32_t taddr, float (&r)[32]) {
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
__device__ __forceinline__ void tmem_st_x8(uint32_t taddr, const uint32_t (&v)[8]) {
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};" ::"r"(taddr),
      "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]), "r"(v[6]), "r"(v[7])
      : "memory");
}
__device__ __forceinline__ void tmem_ld_x4(uint32_t taddr, float (&r)[4]) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x4.b32 {%0,%1,%2,%3}, [%4];"
               : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3])
               : "r"(taddr));
}
// Width-generic forms (W = 4 or 16 columns).
template <int W> __device__ __forceinline__ void tmem_ld_w(uint32_t taddr, float (&r)[W]) {
  static_assert(W == 4 || W == 16, "x4 / x16");
  if constexpr (W == 16)
    tmem_ld_x16(taddr, r);
  else
    tmem_ld_x4(taddr, r);
}
// 16x64b: the warp's 16 TMEM lanes base .. base + 15; thread t holds lane base + 8 (t & 1) + (t >>
// 2), register r = column 2 r + ((t >> 1) & 1) (CUTLASS SM100_TMEM_LOAD_16dp64b*x).
__device__ __forceinline__ void tmem_ld_16x64b_x8(uint32_t taddr, float *r) {
  asm volatile("tcgen05.ld.sync.aligned.16x64b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
               : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]), "=f"(r[4]), "=f"(r[5]), "=f"(r[6]),
                 "=f"(r[7])
               : "r"(taddr));
}
__device__ __forceinline__ void tmem_ld_16x64b_x2(uint32_t taddr, float *r) {
  asm volatile("tcgen05.ld.sync.aligned.16x64b.x2.b32 {%0,%1}, [%2];"
               : "=f"(r[0]), "=f"(r[1])
               : "r"(taddr));
}
// Tensor memory address of (lane quarter q, column c).
__device__ __forceinline__ uint32_t tmem_at(uint32_t base, int quarter, uint32_t col) {
  return base + ((uint32_t(quarter) * 32u) << 16) + col;
}

} // namespace attn
} // namespace m3ia
