#pragma once
#include "moe_m3_sync.cuh"

namespace m3moe {

// The e4m3 m16n8k32 MMA written out as its sm_103a expansion (the f16 mirror of the instruction):
// the f16x2 widening of the low and high 16-bit halves of every operand word, HMMA.16816.F32 of the
// low halves from zero, HMMA.16816.F32 of the high halves chained on it -- without the
// instruction's last step, the FADD of the zero accumulator. 0 + c equals c except for the sign of
// a zero c, and every caller feeds d only into its scaled accumulation r + d s (fma, r starting at
// +0 and never -0: an exact cancellation rounds to +0), so the callers' values are bitwise the
// instruction's.
__device__ __forceinline__ uint32_t f16x2_of_e4m3_half(uint32_t w, int half) {
  uint32_t r;
  const uint16_t v = uint16_t(half ? (w >> 16) : (w & 0xffffu));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(v));
  return r;
}
__device__ __forceinline__ void qmma_zero_h(float (&d)[4], const uint4 &a, uint32_t b0,
                                            uint32_t b1) {
  const float z = 0.f;
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(f16x2_of_e4m3_half(a.x, 0)), "r"(f16x2_of_e4m3_half(a.y, 0)),
        "r"(f16x2_of_e4m3_half(a.z, 0)), "r"(f16x2_of_e4m3_half(a.w, 0)),
        "r"(f16x2_of_e4m3_half(b0, 0)), "r"(f16x2_of_e4m3_half(b1, 0)), "f"(z));
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(f16x2_of_e4m3_half(a.x, 1)), "r"(f16x2_of_e4m3_half(a.y, 1)),
        "r"(f16x2_of_e4m3_half(a.z, 1)), "r"(f16x2_of_e4m3_half(a.w, 1)),
        "r"(f16x2_of_e4m3_half(b0, 1)), "r"(f16x2_of_e4m3_half(b1, 1)));
}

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
