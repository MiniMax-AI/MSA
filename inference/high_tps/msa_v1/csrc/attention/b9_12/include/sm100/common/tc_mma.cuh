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

namespace attention_b9_12::ATTENTION_NS {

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
// One K32 slice (128 rows x 32 bytes) of a K-major SW128 operand block, addressed by the MMA's descriptor of that slice,
// into 8 tensor-memory columns (lane = row, column c = bytes 4c .. 4c + 3 of the slice): the A-operand layout of a TS MMA.
__device__ __forceinline__ void tc_copy_k32(uint32_t tmem, uint64_t desc) {
  asm volatile("tcgen05.cp.cta_group::1.128x256b [%0], %1;" ::"r"(tmem), "l"(desc) : "memory");
}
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
// The same with A (E4M3, lane = row, column c = K bytes 4c .. 4c + 3 of the K32 step's 8 columns) in tensor memory.
template <int N>
__device__ __forceinline__ void mma_mxf8_ta(uint32_t d, uint32_t a, uint64_t b, uint32_t sfa, uint32_t sfb, bool acc,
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
// 16 lanes x 256 bits, twice along the columns (16 columns), no wait (tmem_wait_ld before use). Thread (t0, t1) =
// (lane & 3, lane >> 2) gets lanes t1, t1 + 8 (from the address lane) and columns 2 t0, 2 t0 + 1, 2 t0 + 8, 2 t0 + 9:
// v[0] (t1, 2 t0), v[1] (t1, 2 t0 + 1), v[2] (t1 + 8, 2 t0), v[3] (t1 + 8, 2 t0 + 1), v[4..7] the same at columns + 8.
__device__ __forceinline__ void tmem_ld_16x256b_x2_nowait(uint32_t addr, uint32_t (&v)[8]) {
  asm volatile("tcgen05.ld.sync.aligned.16x256b.x2.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
               : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7])
               : "r"(addr)
               : "memory");
}
// 32 lanes x 8 columns of 32 bits into this warp's lane quadrant (completes before the next
// tcgen05.wait::st).
__device__ __forceinline__ void tmem_st8(uint32_t addr, const uint32_t (&v)[8]) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};" ::"r"(addr), "r"(v[0]),
               "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]), "r"(v[6]), "r"(v[7])
               : "memory");
}
// 32 lanes x 32 columns of 32 bits into this warp's lane quadrant (completes before the next tcgen05.wait::st).
__device__ __forceinline__ void tmem_st32(uint32_t addr, const uint32_t (&v)[32]) {
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,"
      "%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32};" ::"r"(addr),
      "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]), "r"(v[6]), "r"(v[7]), "r"(v[8]), "r"(v[9]),
      "r"(v[10]), "r"(v[11]), "r"(v[12]), "r"(v[13]), "r"(v[14]), "r"(v[15]), "r"(v[16]), "r"(v[17]), "r"(v[18]),
      "r"(v[19]), "r"(v[20]), "r"(v[21]), "r"(v[22]), "r"(v[23]), "r"(v[24]), "r"(v[25]), "r"(v[26]), "r"(v[27]),
      "r"(v[28]), "r"(v[29]), "r"(v[30]), "r"(v[31])
      : "memory");
}
__device__ __forceinline__ void tmem_wait_st() { asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory"); }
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
// The value of lane 0 (a warp-uniform copy: tensor-core operands derived from it go straight to uniform registers, so
// an elected lane issues them without a per-instruction election loop).
__device__ __forceinline__ uint32_t warp_uniform(uint32_t v) { return __shfl_sync(0xffffffffu, v, 0); }
// The four warps of worker group g (named barriers 7 .. 10).
__device__ __forceinline__ void group_sync(int group) {
  asm volatile("bar.sync %0, %1;" ::"r"(7 + group), "n"(kGroupWarps * 32) : "memory");
}
// All 512 worker threads (named barrier 6; 0 = CTA, 1 = consumers, 2 = TopK, 3 = producers).
__device__ __forceinline__ void worker_sync() { asm volatile("bar.sync 6, %0;" ::"n"(kWorkerThreads) : "memory"); }

}  // namespace attention_b9_12::ATTENTION_NS
