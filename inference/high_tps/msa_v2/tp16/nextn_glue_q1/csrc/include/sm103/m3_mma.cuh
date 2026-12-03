// Tensor-core building blocks: BF16 HMMA m16n8k16 with FP32 accumulation and its two operand loads.
#pragma once
#include "m3_sync.cuh"

namespace m3 {

// BF16 m16n8k16, FP32 accumulate (C = D). A: 4 regs, B: 2 regs.
__device__ __forceinline__ void hmma_bf16(float (&d)[4], const uint4& a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

// A fragment of k16 step `kstep` of one weight page in shared memory: the page holds [k16 step][lane][16 B] with the
// lane's 16 B = {a0 = (row g8, k 2t..2t+1), a1 = (g8 + 8, same k), a2 = (g8, k 2t+8..9), a3 = (g8 + 8, k 2t+8..9)}.
__device__ __forceinline__ uint4 router_a_frag(uint32_t page_s, int kstep, int lane) {
  return lds_128(page_s + uint32_t(kstep) * 512u + uint32_t(lane) * 16u);
}
// B fragment of the BF16 row window staged [tok][row_stride bytes]: b0 = the pair at (tok = lane >> 2,
// k = k0 + 2 (lane & 3)), b1 = the pair eight elements further.
__device__ __forceinline__ void bf16_act_frag(uint32_t act_s, uint32_t row_stride, int k0, int lane, uint32_t& b0, uint32_t& b1) {
  const uint32_t a = act_s + uint32_t(lane >> 2) * row_stride + uint32_t(k0 + 2 * (lane & 3)) * 2u;
  b0 = lds_u32(a);
  b1 = lds_u32(a + 16u);
}

}  // namespace m3
