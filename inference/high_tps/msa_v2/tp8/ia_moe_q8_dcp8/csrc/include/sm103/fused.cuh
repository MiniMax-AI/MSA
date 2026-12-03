#pragma once

#include <cstdint>

constexpr int kFusedRegs = 168;
static_assert(kFusedRegs % 8 == 0 && kFusedRegs * 384 <= 65536, "uniform launch budget");
constexpr int kFusedThreads = 384;

constexpr int kIaEarlyCtas = 36;

__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }

__device__ __forceinline__ void pdl_launch_dependents() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

__device__ __forceinline__ void fused_pred_wait() {
  pdl_wait();
  asm volatile("fence.proxy.async.global;" ::: "memory");
}
