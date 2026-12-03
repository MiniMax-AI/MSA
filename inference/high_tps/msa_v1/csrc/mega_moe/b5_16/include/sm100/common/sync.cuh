#pragma once
#include <cstdint>
#include <cuda_runtime.h>

#include "include/sm100/common/layout.hpp"

namespace mega_moe_b5_16::kernels {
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
__device__ inline uint32_t load_acquire(uint32_t const *p) {
  uint32_t value;
  asm volatile("ld.acquire.gpu.global.u32 %0,[%1];" : "=r"(value) : "l"(p) : "memory");
  return value;
}
__device__ inline void store_release(uint32_t *p, uint32_t value) {
  asm volatile("st.release.gpu.global.u32 [%0],%1;" ::"l"(p), "r"(value) : "memory");
}
// Flags only ever advance to the current generation.
__device__ inline void wait_flag(uint32_t const *p, uint32_t generation) {
  while (int32_t(load_acquire(p) - generation) < 0)
    __nanosleep(64);
}
// Shared up/gate and down flags of shared CTA s (one line each).
__device__ inline uint32_t *gu_flag(Args const &a, int s) {
  return reinterpret_cast<uint32_t *>(arena(a) + kGuLines + size_t(s) * kLine);
}
__device__ inline uint32_t *down_flag(Args const &a, int s) {
  return reinterpret_cast<uint32_t *>(arena(a) + kDownLines + size_t(s) * kLine);
}
// Packed-input counter of the call parity (kPackedCount).
__device__ inline uint32_t *packed_count(Args const &a, uint32_t parity) {
  return reinterpret_cast<uint32_t *>(arena(a) + kPackedCount + 16 * size_t(parity));
}
// Wait until every call token's input is packed (the call's tokens are each
// packed exactly once): one thread polls the counter with acquire semantics;
// every pack's release add precedes the read through the counter's chain of
// atomic adds.
__device__ inline void wait_packed(Args const &a, uint32_t generation) {
  uint32_t const *const count = packed_count(a, generation & 1u);
  while (int32_t(load_acquire(count)) < a.tokens)
    __nanosleep(96);
}
// bar.sync orders every participant's prior global writes into the leader's
// causality chain; the leader's GPU-scope release publishes that chain.
__device__ inline void publish_consumers_at(uint32_t *p, uint32_t generation) {
  consumer_sync();
  if (threadIdx.x == 0)
    store_release(p, generation);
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
// Last reads of this rank's single-use inputs of the call (its group's hidden
// rows in the input pack, its residual rows in the combine receive), at
// evict_first priority, as are the L2 prefetches that bring them in: the
// caller's dead rows of every call (a new buffer each layer) do not accumulate
// in L2 at the default priority and shrink the share of the evict_first
// weight stream.
__device__ __forceinline__ uint64_t last_use_policy() {
  uint64_t policy;
  asm("createpolicy.fractional.L2::evict_first.b64 %0;" : "=l"(policy));
  return policy;
}
__device__ __forceinline__ uint4 load_last_v4(void const *p) {
  uint4 v;
  asm("ld.global.L2::cache_hint.v4.b32 {%0,%1,%2,%3},[%4],%5;"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(p), "l"(last_use_policy()));
  return v;
}
__device__ __forceinline__ uint16_t load_last_u16(uint16_t const *p) {
  uint16_t v;
  asm("ld.global.L2::cache_hint.b16 %0,[%1],%2;" : "=h"(v) : "l"(p), "l"(last_use_policy()));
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
__device__ __forceinline__ uint4 record_load(void const *p) {
  uint64_t lo, hi;
  asm volatile(
      "{\n\t.reg .b128 r;\n\tld.relaxed.gpu.global.b128 r,[%2];\n\tmov.b128 {%0,%1},r;\n\t}"
      : "=l"(lo), "=l"(hi)
      : "l"(p)
      : "memory");
  return make_uint4(uint32_t(lo), uint32_t(lo >> 32), uint32_t(hi), uint32_t(hi >> 32));
}
// System-scope records of the cross-rank hand-offs (entry gather, combine):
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
__device__ __forceinline__ uint4 record_wait_sys(void const *p, uint32_t generation) {
  uint4 value = record_load_sys(p);
  for (int spins = 0; value.w != generation; ++spins) {
    if (spins > 4)
      __nanosleep(32);
    value = record_load_sys(p);
  }
  return value;
}
} // namespace mega_moe_b5_16::kernels
