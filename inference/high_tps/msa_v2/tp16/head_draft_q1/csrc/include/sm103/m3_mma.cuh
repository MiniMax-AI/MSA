// Tensor-core building block: BF16 HMMA m16n8k16 with FP32 accumulation.
#pragma once
#include "m3_sync.cuh"

namespace m3 {

// BF16 m16n8k16 (C = D). A: 4 regs, B: 2 regs.
__device__ __forceinline__ void hmma_bf16(float (&d)[4], const uint4& a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

}  // namespace m3
