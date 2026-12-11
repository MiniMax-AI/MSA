#pragma once
#include <cstdint>
#include <cuda_runtime.h>

#include "include/sm100/common/layout.hpp"

namespace moe_b33_63::kernels {
__device__ __forceinline__ uint8_t *dynamic_smem() {
  extern __shared__ __align__(1024) uint8_t dynamic_smem_base[];
  return dynamic_smem_base;
}
__device__ __forceinline__ uint32_t smem_address(void const *p) {
  return uint32_t(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ uint32_t bar(int offset) {
  return smem_address(dynamic_smem() + offset);
}
template <class T> __device__ __forceinline__ T *smem_at(int offset) {
  return reinterpret_cast<T *>(dynamic_smem() + offset);
}

// ---- CTA-scope mbarriers ----
__device__ inline void init_bar(uint32_t p, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;" ::"r"(p), "r"(count) : "memory");
}
__device__ inline void wait_bar(uint32_t p, uint32_t phase) {
  asm volatile("{ .reg .pred done; again: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 "
               "done,[%0],%1; @!done bra again; }" ::"r"(p),
               "r"(phase)
               : "memory");
}
__device__ inline void arrive_bar(uint32_t p, int count = 1) {
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _,[%0],%1;" ::"r"(p), "r"(count)
               : "memory");
}
__device__ inline void expect_bytes(uint32_t barrier, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _,[%0],%1;" ::"r"(barrier),
               "r"(bytes)
               : "memory");
}
__device__ __forceinline__ bool elect_one() {
  uint32_t one;
  asm volatile("{\n\t.reg .pred p;\n\telect.sync _|p, 0xffffffff;\n\t"
               "selp.u32 %0,1,0,p;\n\t}"
               : "=r"(one)::"memory");
  return one != 0;
}
// Programmatic dependent launch (the FC1, FC2 and combine kernels; the route
// kernel, a cooperative launch, starts after all earlier work): the route
// kernel's builder CTA lets the FC1 kernel launch once the groups are built
// (its other CTAs by exiting), the FC1 kernel's threads let the FC2 kernel
// launch only after their own pdl_wait(), an FC2 CTA the combine kernel once
// its weight stream (or its shared down jobs) has ended, and the combine
// kernel its successor at entry. A thread executes pdl_wait() before it
// reads anything its predecessor kernel wrote (the wait returns once the
// predecessor grid, and hence every earlier kernel of the call, has completed
// and its memory is visible). The FC2 kernel may read the route kernel's
// outputs before it: the FC2 kernel launches only after every FC1 thread has
// waited, i.e. after the route kernel has completed.
__device__ __forceinline__ void pdl_trigger() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
// Named barriers: all consumer warps, all producer warps, and the four
// epilogue warps of a routed CTA.
__device__ inline void consumer_sync() { asm volatile("bar.sync 1,256;" ::: "memory"); }
__device__ inline void producer_sync() { asm volatile("bar.sync 2,128;" ::: "memory"); }
__device__ inline void epilogue_sync() { asm volatile("bar.sync 3,128;" ::: "memory"); }

// ---- GPU-scope flags and records in the private arenas ----
__device__ inline uint8_t *arena(Args const &a) { return a.arena[a.rank]; }
__device__ inline uint32_t *flag(Args const &a, size_t base, int index) {
  return reinterpret_cast<uint32_t *>(arena(a) + base + size_t(index) * 16);
}
// Packed-input flag of call token t: a token of this rank's group has its own
// line (group g's tokens at lines kMaxGroupTokens g + (t - its first), written
// by this rank's packers); the peer group's tokens share the peer group's
// packed-rows flag (kPackedFlags), written by the peer rank's last packer.
// Every line has one writer in every call, whatever the layout.
__device__ inline uint32_t *input_flag(Args const &a, int t) {
  int const g = t >= a.split ? 1 : 0;
  if (g != a.rank / GROUP_RANKS)
    return reinterpret_cast<uint32_t *>(arena(a) + kPackedFlags + size_t(g) * kLine);
  int const line = g ? kMaxGroupTokens + (t - a.split) : t;
  return reinterpret_cast<uint32_t *>(arena(a) + kInputLines + size_t(line) * kLine);
}
// Drop a dead 128-byte line of this call's scratch from L2 without writing it
// back to HBM (the write-back would compete with the weight stream). Only
// lines whose every reader in this call has consumed them are dropped. The
// slot's readiness is its generation word: a later call's reader polls it
// until it carries that call's (newer) generation, which only that call's
// write stores, so it never adopts the dropped or any older contents.
__device__ __forceinline__ void discard_line(void const *p) {
  asm volatile("discard.global.L2 [%0], 128;" ::"l"(p) : "memory");
}
// Streaming (evict-first, ld.cs) loads of single-use caller data, volatile so
// they keep their program position (issued early, ahead of the polls and
// barriers their latency overlaps).
__device__ __forceinline__ uint32_t load_cs_u32(void const *p) {
  uint32_t v;
  asm volatile("ld.global.cs.u32 %0,[%1];" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ uint2 load_cs_v2(void const *p) {
  uint2 v;
  asm volatile("ld.global.cs.v2.u32 {%0,%1},[%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}
// Single-copy-atomic 16-byte records; the generation word is the readiness.
__device__ __forceinline__ void record_store(void *p, uint32_t w0, uint32_t w1, uint32_t w2,
                                             uint32_t w3) {
  uint64_t const lo = uint64_t(w0) | (uint64_t(w1) << 32);
  uint64_t const hi = uint64_t(w2) | (uint64_t(w3) << 32);
  asm volatile(
      "{\n\t.reg .b128 r;\n\tmov.b128 r,{%1,%2};\n\tst.relaxed.gpu.global.b128 [%0],r;\n\t}" ::"l"(
          p),
      "l"(lo), "l"(hi)
      : "memory");
}
// Four records {w[i][0..2], generation} of columns c0 .. c0 + 3 of a group at
// base + route * stride, route = lane c of `lane_route` (shuffled inside, so no
// route is live outside), each stored only if c < size. The four shuffles
// issue together, then the four stores back to back (no branch, no
// shared-memory lookup per record).
__device__ __forceinline__ void record_store4_routed(void *base, int lane_route, int c0, int size,
                                                     uint32_t stride, uint32_t const (&w)[4][3],
                                                     uint32_t generation) {
  asm volatile(
      "{\n\t.reg .b32 r0,r1,r2,r3,c;\n\t.reg .b64 a0,a1,a2,a3;\n\t.reg .pred q0,q1,q2,q3;\n\t"
      ".reg .b128 d0,d1,d2,d3;\n\t"
      "shfl.sync.idx.b32 r0,%1,%2,0x1f,0xffffffff;\n\t"
      "add.s32 c,%2,1;\n\tshfl.sync.idx.b32 r1,%1,c,0x1f,0xffffffff;\n\tsetp.lt.s32 q1,c,%3;\n\t"
      "add.s32 c,%2,2;\n\tshfl.sync.idx.b32 r2,%1,c,0x1f,0xffffffff;\n\tsetp.lt.s32 q2,c,%3;\n\t"
      "add.s32 c,%2,3;\n\tshfl.sync.idx.b32 r3,%1,c,0x1f,0xffffffff;\n\tsetp.lt.s32 q3,c,%3;\n\t"
      "setp.lt.s32 q0,%2,%3;\n\t"
      "mul.wide.u32 a0,r0,%4;\n\tadd.s64 a0,a0,%0;\n\tmov.b128 d0,{%5,%6};\n\t"
      "mul.wide.u32 a1,r1,%4;\n\tadd.s64 a1,a1,%0;\n\tmov.b128 d1,{%7,%8};\n\t"
      "mul.wide.u32 a2,r2,%4;\n\tadd.s64 a2,a2,%0;\n\tmov.b128 d2,{%9,%10};\n\t"
      "mul.wide.u32 a3,r3,%4;\n\tadd.s64 a3,a3,%0;\n\tmov.b128 d3,{%11,%12};\n\t"
      "@q0 st.relaxed.gpu.global.b128 [a0],d0;\n\t"
      "@q1 st.relaxed.gpu.global.b128 [a1],d1;\n\t"
      "@q2 st.relaxed.gpu.global.b128 [a2],d2;\n\t"
      "@q3 st.relaxed.gpu.global.b128 [a3],d3;\n\t}" ::"l"(base),
      "r"(lane_route), "r"(c0), "r"(size), "r"(stride),
      "l"(uint64_t(w[0][0]) | (uint64_t(w[0][1]) << 32)),
      "l"(uint64_t(w[0][2]) | (uint64_t(generation) << 32)),
      "l"(uint64_t(w[1][0]) | (uint64_t(w[1][1]) << 32)),
      "l"(uint64_t(w[1][2]) | (uint64_t(generation) << 32)),
      "l"(uint64_t(w[2][0]) | (uint64_t(w[2][1]) << 32)),
      "l"(uint64_t(w[2][2]) | (uint64_t(generation) << 32)),
      "l"(uint64_t(w[3][0]) | (uint64_t(w[3][1]) << 32)),
      "l"(uint64_t(w[3][2]) | (uint64_t(generation) << 32))
      : "memory");
}
__device__ __forceinline__ uint4 record_load(void const *p) {
  uint64_t lo, hi;
  asm volatile(
      "{\n\t.reg .b128 r;\n\tld.relaxed.gpu.global.b128 r,[%2];\n\tmov.b128 {%0,%1},r;\n\t}"
      : "=l"(lo), "=l"(hi)
      : "l"(p)
      : "memory");
  return make_uint4(uint32_t(lo), uint32_t(lo >> 32), uint32_t(hi), uint32_t(hi >> 32));
}
__device__ __forceinline__ uint4 record_wait(void const *p, uint32_t generation) {
  uint4 value = record_load(p);
  for (int spins = 0; value.w != generation; ++spins) {
    if (spins > 4)
      __nanosleep(32);
    value = record_load(p);
  }
  return value;
}
// System-scope records of the cross-rank hand-offs (route records, combine):
// written into a peer's arena, polled in the local one.
__device__ __forceinline__ void record_store_sys(void *p, uint32_t w0, uint32_t w1, uint32_t w2,
                                                 uint32_t w3) {
  uint64_t const lo = uint64_t(w0) | (uint64_t(w1) << 32), hi = uint64_t(w2) | (uint64_t(w3) << 32);
  asm volatile("{\n\t.reg .b128 r;\n\tmov.b128 r,{%1,%2};\n\t"
               "st.relaxed.sys.global.b128 [%0],r;\n\t}" ::"l"(p),
               "l"(lo), "l"(hi)
               : "memory");
}
__device__ __forceinline__ uint4 record_load_sys(void const *p) {
  uint64_t lo, hi;
  asm volatile("{\n\t.reg .b128 r;\n\tld.relaxed.sys.global.b128 r,[%2];\n\t"
               "mov.b128 {%0,%1},r;\n\t}"
               : "=l"(lo), "=l"(hi)
               : "l"(p)
               : "memory");
  return make_uint4(uint32_t(lo), uint32_t(lo >> 32), uint32_t(hi), uint32_t(hi >> 32));
}
} // namespace moe_b33_63::kernels
