#pragma once

#include <cstdint>

constexpr int idx1_kFusedRegs = 168;
static_assert(idx1_kFusedRegs % 8 == 0 && idx1_kFusedRegs * 384 <= 65536, "uniform launch budget");
constexpr int idx1_kFusedThreads = 384;

constexpr int idx1_kIaEarlyCtas = 40;

__device__ __forceinline__ void idx1_pdl_wait() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}

__device__ __forceinline__ void idx1_pdl_launch_dependents() { asm volatile("" ::: "memory"); }

__device__ __forceinline__ void idx1_fused_pred_wait() {
  idx1_pdl_wait();
  asm volatile("fence.proxy.async.global;" ::: "memory");
}
