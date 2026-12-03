// Synchronisation primitives of the head kernel: the monotonic arrival counter, the consumer named barrier,
// mbarrier + bulk-copy helpers and the ldmatrix A-fragment load.
#pragma once
#include "m3_abi.h"

namespace m3 {

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

// ---- consumer named barrier (256 threads, id 1); producers never join ----------------------------
__device__ __forceinline__ void consumer_sync() { asm volatile("bar.sync 1, %0;" :: "n"(kConsumerThreads) : "memory"); }

// ---- monotonic arrival counter ---------------------------------------------------------------------
// Every epoch adds exactly kGrid arrivals (one acq_rel add per CTA, issued in head_ops.cuh); never reset.
struct Counter {
  uint32_t* word;
  __device__ __forceinline__ static Counter at(uint8_t* arena, int id) {
    return Counter{reinterpret_cast<uint32_t*>(arena + arena::kCounters + size_t(id) * arena::kCounterLine)};
  }
};

// ---- mbarrier / bulk copy ------------------------------------------------------------------------
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_fence_init() {
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_arrive_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ uint64_t l2_evict_first() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ void bulk_g2s_hint(uint32_t dst_smem, const void* src, uint32_t bytes, uint32_t bar, uint64_t policy) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst_smem), "l"(src), "r"(bytes), "r"(bar), "l"(policy) : "memory");
}

// Four row-major 8x8 BF16 matrices encode one complete 16x16 A tile: lanes 8 q .. 8 q + 7 supply the row addresses
// of matrix q (byte offset 128 q of the 512-B step); register i of lane L receives row L >> 2 of matrix i,
// elements 2 (L & 3), +1 = {a0, a1, a2, a3} of mma.m16n8k16.row.col.
__device__ __forceinline__ uint4 ldsm_16x16_a_b16(uint32_t step_s, int lane) {
  const uint32_t a = step_s + uint32_t(lane >> 3) * 128u + uint32_t(lane & 7) * 16u;
  uint4 v;
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared::cta.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}

}  // namespace m3
