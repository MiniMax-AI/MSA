#pragma once
#include <cuda.h>
#include <cuda_runtime.h>

#include "include/sm100/common/sync.cuh"

namespace moe_b7_16::kernels {
// Single-use weight streams are evict_first: they must not displace the L2
// working set of the surrounding layer.
__device__ __forceinline__ uint64_t evict_first_policy() {
  uint64_t policy;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0;" : "=l"(policy));
  return policy;
}
__device__ inline void bulk_load(void *dst, void const *src, uint32_t bytes, uint32_t barrier) {
  asm volatile(
      "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];" ::"r"(
          smem_address(dst)),
      "l"(src), "r"(bytes), "r"(barrier)
      : "memory");
}
__device__ inline void bulk_load_ef(void *dst, void const *src, uint32_t bytes, uint32_t barrier) {
  asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
               "[%0],[%1],%2,[%3],%4;" ::"r"(smem_address(dst)),
               "l"(src), "r"(bytes), "r"(barrier), "l"(evict_first_policy())
               : "memory");
}
__device__ inline void tensor_load2(void *dst, CUtensorMap const *map, int c0, int c1,
                                    uint32_t barrier) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes."
               "L2::cache_hint [%0],[%1,{%2,%3}],[%4],%5;" ::"r"(smem_address(dst)),
               "l"(map), "r"(c0), "r"(c1), "r"(barrier), "l"(evict_first_policy())
               : "memory");
}
__device__ inline void tensor_load3(void *dst, CUtensorMap const *map, int c0, int c1, int c2,
                                    uint32_t barrier) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::"
               "bytes [%0],[%1,{%2,%3,%4}],[%5];" ::"r"(smem_address(dst)),
               "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(barrier)
               : "memory");
}
// Default L2 policy (the packed shared input is read by the three waves' parts).
__device__ inline void tensor_load4(void *dst, CUtensorMap const *map, int c0, int c1, int c2,
                                    int c3, uint32_t barrier) {
  asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.tile.mbarrier::complete_tx::"
               "bytes [%0],[%1,{%2,%3,%4,%5}],[%6];" ::"r"(smem_address(dst)),
               "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(barrier)
               : "memory");
}
__device__ inline void tensor_load5(void *dst, CUtensorMap const *map, int c0, int c1, int c2,
                                    int c3, int c4, uint32_t barrier) {
  asm volatile("cp.async.bulk.tensor.5d.shared::cluster.global.tile.mbarrier::complete_tx::bytes."
               "L2::cache_hint [%0],[%1,{%2,%3,%4,%5,%6}],[%7],%8;" ::"r"(smem_address(dst)),
               "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(c4), "r"(barrier),
               "l"(evict_first_policy())
               : "memory");
}
// Predicated forms of the routed FC1 page requests: the TMA producer's
// warm-up pass (routed_produce) runs the same instructions with `on` false,
// issuing no copy and touching no barrier.
__device__ inline void expect_bytes_if(uint32_t barrier, uint32_t bytes, bool on) {
  asm volatile(
      "{ .reg .pred q; setp.ne.u32 q, %2, 0; "
      "@q mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _,[%0],%1; }" ::"r"(barrier),
      "r"(bytes), "r"(uint32_t(on))
      : "memory");
}
__device__ inline void arrive_bar_if(uint32_t barrier, bool on) {
  asm volatile("{ .reg .pred q; setp.ne.u32 q, %1, 0; "
               "@q mbarrier.arrive.release.cta.shared::cta.b64 _,[%0],1; }" ::"r"(barrier),
               "r"(uint32_t(on))
               : "memory");
}
__device__ inline void tensor_load4_ef_if(void *dst, CUtensorMap const *map, int c0, int c1, int c2,
                                          int c3, uint32_t barrier, bool on) {
  asm volatile(
      "{ .reg .pred q; setp.ne.u32 q, %8, 0; "
      "@q cp.async.bulk.tensor.4d.shared::cluster.global.tile.mbarrier::complete_tx::bytes."
      "L2::cache_hint [%0],[%1,{%2,%3,%4,%5}],[%6],%7; }" ::"r"(smem_address(dst)),
      "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(barrier), "l"(evict_first_policy()),
      "r"(uint32_t(on))
      : "memory");
}
__device__ inline void tensor_load5_if(void *dst, CUtensorMap const *map, int c0, int c1, int c2,
                                       int c3, int c4, uint32_t barrier, bool on) {
  asm volatile(
      "{ .reg .pred q; setp.ne.u32 q, %9, 0; "
      "@q cp.async.bulk.tensor.5d.shared::cluster.global.tile.mbarrier::complete_tx::bytes."
      "L2::cache_hint [%0],[%1,{%2,%3,%4,%5,%6}],[%7],%8; }" ::"r"(smem_address(dst)),
      "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(c4), "r"(barrier),
      "l"(evict_first_policy()), "r"(uint32_t(on))
      : "memory");
}
__device__ __forceinline__ void prefetch_map(CUtensorMap const *map) {
  asm volatile("prefetch.tensormap [%0];" ::"l"(map) : "memory");
}
} // namespace moe_b7_16::kernels
