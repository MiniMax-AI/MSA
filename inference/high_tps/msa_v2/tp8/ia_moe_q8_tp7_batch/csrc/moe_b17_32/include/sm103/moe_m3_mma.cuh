#pragma once
#include "moe_m3_sync.cuh"

namespace m3moe {

__device__ __forceinline__ void hmma_bf16(float (&d)[4], const uint4 &a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
               "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void act_frag(uint32_t act_s, uint32_t row_stride, uint32_t kbyte,
                                         int lane, uint32_t &b0, uint32_t &b1) {
  const uint32_t a = act_s + uint32_t(lane >> 2) * row_stride + kbyte + uint32_t(lane & 3) * 4u;
  b0 = lds_u32(a);
  b1 = lds_u32(a + 16u);
}

__device__ __forceinline__ void store_partial(float *buf, int rows_per_cta, int warp, int tile,
                                              int lane, const float (&run)[4]) {
  const int g8 = lane >> 2, t2 = (lane & 3) * 2;
  float *w = buf + size_t(warp) * kQ * rows_per_cta;
  w[(t2)*rows_per_cta + tile * 16 + g8] = run[0];
  w[(t2 + 1) * rows_per_cta + tile * 16 + g8] = run[1];
  w[(t2)*rows_per_cta + tile * 16 + g8 + 8] = run[2];
  w[(t2 + 1) * rows_per_cta + tile * 16 + g8 + 8] = run[3];
}

__device__ __forceinline__ uint4 router_a_frag(uint32_t page_s, int kstep, int lane) {
  return lds_128(page_s + uint32_t(kstep) * 512u + uint32_t(lane) * 16u);
}

// Two FP32 values -> one byte of two E2M1 codes, round to nearest even with saturation to +-6
// (lo -> low nibble).
__device__ __forceinline__ uint32_t e2m1x2_from_f32_rne(float lo, float hi) {
  uint32_t r;
  asm volatile("{\n\t.reg .b8 b0;\n\tcvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n\tmov.b32 %0, {b0, "
               "b0, b0, b0};\n\t}"
               : "=r"(r)
               : "f"(lo), "f"(hi));
  return r & 0xffu;
}

} // namespace m3moe
