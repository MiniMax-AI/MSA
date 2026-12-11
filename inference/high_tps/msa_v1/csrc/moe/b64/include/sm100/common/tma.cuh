#pragma once
#include <cuda.h>
#include <cuda_runtime.h>

#include "include/sm100/common/sync.cuh"

namespace moe_b64::kernels {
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
__device__ inline void tensor_load3(void *dst, CUtensorMap const *map, int c0, int c1, int c2,
                                    uint32_t barrier, bool evict_first) {
  if (evict_first)
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes."
                 "L2::cache_hint [%0],[%1,{%2,%3,%4}],[%5],%6;" ::"r"(smem_address(dst)),
                 "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(barrier), "l"(evict_first_policy())
                 : "memory");
  else
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::"
                 "bytes [%0],[%1,{%2,%3,%4}],[%5];" ::"r"(smem_address(dst)),
                 "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(barrier)
                 : "memory");
}
// A 4D load with the evict-first policy (the routed FC1 weight scales).
__device__ inline void tensor_load4_ef(void *dst, CUtensorMap const *map, int c0, int c1, int c2,
                                       int c3, uint32_t barrier) {
  asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.tile.mbarrier::complete_tx::bytes."
               "L2::cache_hint [%0],[%1,{%2,%3,%4,%5}],[%6],%7;" ::"r"(smem_address(dst)),
               "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(barrier), "l"(evict_first_policy())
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
// The same 5D load with the default L2 policy: for operands that are read
// again later in the call (the shared expert's weights: each 64-channel block
// is read by its three token parts in every wave), which an evict_first fill
// would leave as the first victims of the routed weight stream.
__device__ inline void tensor_load5_keep(void *dst, CUtensorMap const *map, int c0, int c1, int c2,
                                         int c3, int c4, uint32_t barrier) {
  asm volatile("cp.async.bulk.tensor.5d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
               "[%0],[%1,{%2,%3,%4,%5,%6}],[%7];" ::"r"(smem_address(dst)),
               "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(c4), "r"(barrier)
               : "memory");
}
// Four rows {r0..r3} of a 2D map, the box's inner extent of each from column
// c0, landing as four consecutive box rows (a row past the tensor reads as
// zeros); default L2 policy.
__device__ inline void tensor_gather4(void *dst, CUtensorMap const *map, int c0, int r0, int r1,
                                      int r2, int r3, uint32_t barrier) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::"
               "bytes [%0],[%1,{%2,%3,%4,%5,%6}],[%7];" ::"r"(smem_address(dst)),
               "l"(map), "r"(c0), "r"(r0), "r"(r1), "r"(r2), "r"(r3), "r"(barrier)
               : "memory");
}
__device__ __forceinline__ void prefetch_map(CUtensorMap const *map) {
  asm volatile("prefetch.tensormap [%0];" ::"l"(map) : "memory");
}
} // namespace moe_b64::kernels
