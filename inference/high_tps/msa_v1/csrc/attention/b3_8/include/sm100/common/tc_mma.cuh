/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// Fifth-generation tensor core (tcgen05) primitives of the tensor-core Attention OPs: tensor-memory
// allocation, operand descriptors, block-scaled MXFP8 MMA, scale-factor copies, commits and
// tensor-memory loads. Tensor memory addresses: lane in bits 31..16, column in bits 15..0.
#pragma once

#include "sync.cuh"

namespace attention_b3_8::ATTENTION_NS {

__device__ __forceinline__ uint64_t desc_encode(uint64_t x) { return (x & 0x3ffffull) >> 4; }
// K-major E4M3 operand rows of 128 bytes with 128-byte swizzle (8-row core groups 1024 B apart).
__device__ __forceinline__ uint64_t sw128_desc(uint32_t smem) {
  return desc_encode(smem) | (desc_encode(16) << 16) | (desc_encode(8 * 128) << 32) | (1ull << 46) | (2ull << 61);
}
// One 128-row x 4-K32 UE8M0 scale atom (32 rows of 16 B, no swizzle) for tcgen05.cp.
__device__ __forceinline__ uint64_t sf_desc(uint32_t smem) {
  return desc_encode(smem) | (desc_encode(16) << 16) | (desc_encode(8 * 16) << 32) | (1ull << 46);
}
// Byte offset of (row, K byte) in a K-major SW128 operand image of one K128 block.
__host__ __device__ constexpr uint32_t sw128_offset(int row, int kbyte) {
  return uint32_t(row * 128 + ((((kbyte >> 4) ^ (row & 7)) << 4) | (kbyte & 15)));
}
// Byte offset of the scale of (row, K32 group k) in a 128x4 scale atom.
__host__ __device__ constexpr uint32_t sf_atom_offset(int row, int k) {
  return uint32_t((row & 31) * 16 + (row >> 5) * 4 + k);
}

// Allocation by one complete warp; the permit is relinquished at once (one allocation per CTA).
__device__ __forceinline__ void tmem_alloc(uint32_t smem_dst, uint32_t cols) {
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(smem_dst), "r"(cols)
               : "memory");
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ void tmem_free(uint32_t base, uint32_t cols) {
  asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(base), "r"(cols) : "memory");
}
__device__ __forceinline__ void tc_fence_before() { asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void tc_fence_after() { asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory"); }
// Arrives on the mbarrier once every earlier tcgen05 operation of this thread has completed.
__device__ __forceinline__ void tc_commit(uint32_t bar) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(bar) : "memory");
}
// One scale atom into 4 tensor-memory columns of every 32-lane quadrant.
__device__ __forceinline__ void tc_copy_sf(uint32_t tmem, uint32_t smem) {
  asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(tmem), "l"(sf_desc(smem)) : "memory");
}
// D[128 x N] (+)= A[128 x K32] x B[N x K32]^T, E4M3 operands from shared memory, independent UE8M0
// scales from tensor memory (byte k of each scale column), FP32 accumulation.
template <int N>
__device__ __forceinline__ void mma_mxf8(uint32_t d, uint64_t a, uint64_t b, uint32_t sfa, uint32_t sfb, bool acc,
                                         uint32_t k) {
  static_assert(N % 8 == 0 && N >= 8 && N <= 256, "M128 block-scaled MMA: N in 8..256, multiple of 8");
  constexpr uint32_t kDesc = (uint32_t(N >> 3) << 17) | (1u << 23) | (uint32_t(128 >> 4) << 24);
  const uint32_t desc = kDesc | (k << 29) | (k << 4);
  asm volatile(
      "{ .reg .pred p; setp.ne.b32 p, %6, 0; "
      "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%4], [%5], p; }" ::"r"(d),
      "l"(a), "l"(b), "r"(desc), "r"(sfa), "r"(sfb), "r"(int(acc))
      : "memory");
}
// The same with A (E4M3, K-major: four K-consecutive values per 32-bit column, lane = row) in tensor memory.
template <int N>
__device__ __forceinline__ void mma_mxf8_ts(uint32_t d, uint32_t a, uint64_t b, uint32_t sfa, uint32_t sfb, bool acc,
                                            uint32_t k) {
  static_assert(N % 8 == 0 && N >= 8 && N <= 256, "M128 block-scaled MMA: N in 8..256, multiple of 8");
  constexpr uint32_t kDesc = (uint32_t(N >> 3) << 17) | (1u << 23) | (uint32_t(128 >> 4) << 24);
  const uint32_t desc = kDesc | (k << 29) | (k << 4);
  asm volatile(
      "{ .reg .pred p; setp.ne.b32 p, %6, 0; "
      "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], [%1], %2, %3, [%4], [%5], p; }" ::"r"(d),
      "r"(a), "l"(b), "r"(desc), "r"(sfa), "r"(sfb), "r"(int(acc))
      : "memory");
}
// D[128 x N] (+)= A[128 x K32] x B[N x K32]^T with A (E4M3, four values per 32-bit column) in tensor
// memory and B (E4M3, K-major SW128) in shared memory, FP32 accumulation (.kind::f8f6f4, TS form:
// N % 16 == 0 at M = 128).
template <int N>
__device__ __forceinline__ void mma_f8_ts(uint32_t d, uint32_t a, uint64_t b, bool acc) {
  static_assert(N % 16 == 0 && N >= 16 && N <= 256, "M128 TS MMA: N in 16..256, multiple of 16");
  constexpr uint32_t kDesc = (1u << 4) | (uint32_t(N >> 3) << 17) | (uint32_t(128 >> 4) << 24);
  asm volatile(
      "{ .reg .pred p; setp.ne.b32 p, %4, 0; "
      "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [%1], %2, %3, {%5, %5, %5, %5}, p; }" ::"r"(d),
      "r"(a), "l"(b), "r"(kDesc), "r"(int(acc)), "r"(0u)
      : "memory");
}
// D[128 x N] (+)= A[128 x K32] x B[N x K32]^T, E4M3 operands from shared memory (A K-major; B K-major,
// or MN-major when kTransposeB), FP32 accumulation (.kind::f8f6f4, SS form).
template <int N, bool kTransposeB>
__device__ __forceinline__ void mma_f8_ss(uint32_t d, uint64_t a, uint64_t b, bool acc) {
  static_assert(N % 16 == 0 && N >= 16 && N <= 256, "M128 MMA with an 8-bit transposed B: N in 16..256, step 16");
  constexpr uint32_t kDesc =
      (1u << 4) | (uint32_t(kTransposeB) << 16) | (uint32_t(N >> 3) << 17) | (uint32_t(128 >> 4) << 24);
  asm volatile(
      "{ .reg .pred p; setp.ne.b32 p, %4, 0; "
      "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, p; }" ::"r"(d),
      "l"(a), "l"(b), "r"(kDesc), "r"(int(acc))
      : "memory");
}
// The same with an MN-major A as well (kTransposeA: A rows of 128 bytes along M, one per K index).
template <int N, bool kTransposeA, bool kTransposeB>
__device__ __forceinline__ void mma_f8_ss_t(uint32_t d, uint64_t a, uint64_t b, bool acc) {
  static_assert(N % 16 == 0 && N >= 16 && N <= 256, "M128 MMA with 8-bit transposed operands: N in 16..256, step 16");
  constexpr uint32_t kDesc = (1u << 4) | (uint32_t(kTransposeA) << 15) | (uint32_t(kTransposeB) << 16) |
                             (uint32_t(N >> 3) << 17) | (uint32_t(128 >> 4) << 24);
  asm volatile(
      "{ .reg .pred p; setp.ne.b32 p, %4, 0; "
      "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, p; }" ::"r"(d),
      "l"(a), "l"(b), "r"(kDesc), "r"(int(acc))
      : "memory");
}
// MN-major E4M3 operand (8-bit, 128B swizzle): rows of 128 bytes along MN (one 128-element atom wide),
// 8 rows per 1024-byte core group along K.
__device__ __forceinline__ uint64_t sw128_mn_desc(uint32_t smem) {
  return desc_encode(smem) | (desc_encode(1024) << 16) | (desc_encode(1024) << 32) | (1ull << 46) | (2ull << 61);
}
// MN-major E4M3 operand without swizzle, 16 MN elements (one 16-byte row per K index): K rows 16 bytes
// apart, 8-row core matrices 128 bytes apart (LBO); a single MN group (SBO unused). A K32 step is 512 bytes.
__device__ __forceinline__ uint64_t mn16_desc(uint32_t smem) {
  return desc_encode(smem) | (desc_encode(128) << 16) | (desc_encode(128) << 32) | (1ull << 46);
}
// 32 lanes x 32 columns of 32 bits (this warp's lane quadrant), then wait.
__device__ __forceinline__ void tmem_ld32(uint32_t addr, uint32_t (&v)[32]) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,"
      "%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
      : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7]), "=r"(v[8]),
        "=r"(v[9]), "=r"(v[10]), "=r"(v[11]), "=r"(v[12]), "=r"(v[13]), "=r"(v[14]), "=r"(v[15]), "=r"(v[16]),
        "=r"(v[17]), "=r"(v[18]), "=r"(v[19]), "=r"(v[20]), "=r"(v[21]), "=r"(v[22]), "=r"(v[23]), "=r"(v[24]),
        "=r"(v[25]), "=r"(v[26]), "=r"(v[27]), "=r"(v[28]), "=r"(v[29]), "=r"(v[30]), "=r"(v[31])
      : "r"(addr)
      : "memory");
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}
// 32 lanes x 16 columns of 32 bits (this warp's lane quadrant), then wait.
__device__ __forceinline__ void tmem_ld16(uint32_t addr, uint32_t (&v)[16]) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
      : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7]), "=r"(v[8]),
        "=r"(v[9]), "=r"(v[10]), "=r"(v[11]), "=r"(v[12]), "=r"(v[13]), "=r"(v[14]), "=r"(v[15])
      : "r"(addr)
      : "memory");
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}
// The same without the wait (several loads in flight; tmem_wait_ld before use).
__device__ __forceinline__ void tmem_ld16_nowait(uint32_t addr, uint32_t (&v)[16]) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
      : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7]), "=r"(v[8]),
        "=r"(v[9]), "=r"(v[10]), "=r"(v[11]), "=r"(v[12]), "=r"(v[13]), "=r"(v[14]), "=r"(v[15])
      : "r"(addr)
      : "memory");
}
__device__ __forceinline__ void tmem_wait_ld() { asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory"); }
// 32 lanes x 8 columns of 32 bits without the wait (tmem_wait_ld, then tmem_pin8, before use).
__device__ __forceinline__ void tmem_ld8_nowait(uint32_t addr, uint32_t (&v)[8]) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
               : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7])
               : "r"(addr)
               : "memory");
}
// Orders every use of v after the preceding (volatile) tcgen05.wait::ld.
__device__ __forceinline__ void tmem_pin8(uint32_t (&v)[8]) {
  asm volatile("" : "+r"(v[0]), "+r"(v[1]), "+r"(v[2]), "+r"(v[3]), "+r"(v[4]), "+r"(v[5]), "+r"(v[6]), "+r"(v[7]));
}
// 32 lanes x 8 columns of 32 bits into this warp's lane quadrant (completes before the next
// tcgen05.wait::st).
__device__ __forceinline__ void tmem_st8(uint32_t addr, const uint32_t (&v)[8]) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};" ::"r"(addr), "r"(v[0]),
               "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]), "r"(v[6]), "r"(v[7])
               : "memory");
}
__device__ __forceinline__ void tmem_wait_st() { asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory"); }
// 32 lanes x 32 columns of 32 bits into this warp's lane quadrant (completes before the next tcgen05.wait::st).
__device__ __forceinline__ void tmem_st32(uint32_t addr, const uint32_t (&v)[32]) {
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,"
      "%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32};" ::"r"(addr),
      "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]), "r"(v[6]), "r"(v[7]), "r"(v[8]), "r"(v[9]),
      "r"(v[10]), "r"(v[11]), "r"(v[12]), "r"(v[13]), "r"(v[14]), "r"(v[15]), "r"(v[16]), "r"(v[17]), "r"(v[18]),
      "r"(v[19]), "r"(v[20]), "r"(v[21]), "r"(v[22]), "r"(v[23]), "r"(v[24]), "r"(v[25]), "r"(v[26]), "r"(v[27]),
      "r"(v[28]), "r"(v[29]), "r"(v[30]), "r"(v[31])
      : "memory");
}
// 32 lanes x 8 columns of 32 bits (this warp's lane quadrant), then wait.
__device__ __forceinline__ void tmem_ld8(uint32_t addr, uint32_t (&v)[8]) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
               : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7])
               : "r"(addr)
               : "memory");
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ bool elect_one() {
  uint32_t s;
  asm volatile("{ .reg .pred p; elect.sync _|p, 0xffffffff; selp.u32 %0, 1, 0, p; }" : "=r"(s)::"memory");
  return s != 0;
}
// The four warps of worker group g (named barriers 7 .. 10).
__device__ __forceinline__ void group_sync(int group) {
  asm volatile("bar.sync %0, %1;" ::"r"(7 + group), "n"(kGroupWarps * 32) : "memory");
}
// All 512 worker threads (named barrier 6; 0 = CTA, 1 = consumers, 2 = TopK, 3 = producers).
__device__ __forceinline__ void worker_sync() { asm volatile("bar.sync 6, %0;" ::"n"(kWorkerThreads) : "memory"); }

// ---- the CTA pair (cluster of two: CTAs 2 t and 2 t + 1) ----------------------------------
// Every thread arrives and waits in pairs; a relaxed arrival after fence.mbarrier_init publishes the
// barrier initialization to the peer CTA.
__device__ __forceinline__ void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
__device__ __forceinline__ void cluster_arrive_release() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
__device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
// The shared::cluster address of a shared::cta address in the CTA of the given cluster rank.
__device__ __forceinline__ uint32_t mapa_shared(uint32_t addr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
// 16 bytes into the peer CTA's shared memory, completing 16 transaction bytes on its mbarrier.
__device__ __forceinline__ void st_async_128(uint32_t remote, uint4 v, uint32_t remote_bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];" ::"r"(remote),
               "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(remote_bar)
               : "memory");
}
// Loads from a shared::cluster address (this CTA's or the peer's shared memory, see mapa_shared).
__device__ __forceinline__ uint32_t ld_cluster_u32(uint32_t addr) {
  uint32_t v;
  asm volatile("ld.shared::cluster.u32 %0, [%1];" : "=r"(v) : "r"(addr) : "memory");
  return v;
}
__device__ __forceinline__ uint2 ld_cluster_64(uint32_t addr) {
  uint2 v;
  asm volatile("ld.shared::cluster.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(addr) : "memory");
  return v;
}
// One arrival on an mbarrier of a CTA of the cluster, releasing (cluster scope) the writes ordered before it.
__device__ __forceinline__ void mbar_arrive_cluster(uint32_t cluster_bar) {
  asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" ::"r"(cluster_bar) : "memory");
}
// One arrival on an mbarrier of a CTA of the cluster, without ordering (a signal that carries no data).
__device__ __forceinline__ void mbar_arrive_cluster_relaxed(uint32_t cluster_bar) {
  asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];" ::"r"(cluster_bar) : "memory");
}
// A phase test that acquires (cluster scope) the writes a peer CTA released with its arrival.
__device__ __forceinline__ bool mbar_try_cluster(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n\t.reg .pred P1;\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%1], %2;\n\t"
               "selp.u32 %0, 1, 0, P1;\n\t}"
               : "=r"(ok)
               : "r"(bar), "r"(parity)
               : "memory");
  return ok != 0;
}

}  // namespace attention_b3_8::ATTENTION_NS
