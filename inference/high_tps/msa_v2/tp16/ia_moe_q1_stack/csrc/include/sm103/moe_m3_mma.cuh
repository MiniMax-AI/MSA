#pragma once
#include "moe_m3_sync.cuh"

namespace m3moe {

__device__ __forceinline__ void qmma_zero(float (&d)[4], const uint4 &a, uint32_t b0, uint32_t b1) {
  const float z = 0.f;
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
               "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
               : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "f"(z));
}

__device__ __forceinline__ void qmma(float (&d)[4], const uint4 &a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
               "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void hmma_bf16(float (&d)[4], const uint4 &a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
               "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float ue8m0_to_f32(uint32_t s) { return __uint_as_float(s ? (s << 23) : 0x00400000u); }

__device__ __forceinline__ void act_frag(uint32_t act_s, uint32_t row_stride, uint32_t kbyte, int lane, uint32_t &b0,
                                         uint32_t &b1) {
  const uint32_t a = act_s + uint32_t(lane >> 2) * row_stride + kbyte + uint32_t(lane & 3) * 4u;
  b0 = lds_u32(a);
  b1 = lds_u32(a + 16u);
}

__device__ __forceinline__ void act_scale_pair(uint32_t scl_s, int group, int lane, float &sb_lo, float &sb_hi) {
  const uint32_t v = lds_u16(scl_s + uint32_t(group) * 8u + uint32_t(lane & 3) * 2u);
  sb_lo = ue8m0_to_f32(v & 0xffu);
  sb_hi = ue8m0_to_f32(v >> 8);
}

__device__ __forceinline__ void wt_scale_pair(uint32_t page_s, uint32_t scale_off, int tile_group, int lane,
                                              float &sa_lo, float &sa_hi) {
  const uint32_t v = lds_u16(page_s + scale_off + uint32_t(tile_group) * 16u + uint32_t(lane >> 2) * 2u);
  sa_lo = ue8m0_to_f32(v & 0xffu);
  sa_hi = ue8m0_to_f32(v >> 8);
}





__device__ __forceinline__ void store_partial(float *buf, int rows_per_cta, int warp, int tile, int lane,
                                              const float (&run)[4]) {
  const int g8 = lane >> 2, t2 = (lane & 3) * 2;
  float *w = buf + size_t(warp) * kQ * rows_per_cta;
  w[(t2)*rows_per_cta + tile * 16 + g8] = run[0];
  w[(t2 + 1) * rows_per_cta + tile * 16 + g8] = run[1];
  w[(t2)*rows_per_cta + tile * 16 + g8 + 8] = run[2];
  w[(t2 + 1) * rows_per_cta + tile * 16 + g8 + 8] = run[3];
}

__device__ __forceinline__ float fold_partials(const float *buf, int rows_per_cta, int tok, int row) {
  float s = 0.f;
#pragma unroll
  for (int w = 0; w < kConsumerWarps; ++w)
    s = __fadd_rn(s, buf[(size_t(w) * kQ + tok) * rows_per_cta + row]);
  return s;
}








// ---- NVFP4 (E2M1 codes + E4M3 block scales of 16) on mma.sync.m16n8k16 f16 ----------------------
// Zero-C f16 MMA: with B = the E2M1 activation codes times their (shared) E4M3 block scale (exact in
// f16, |v| <= 2688) and A = the raw E2M1 weight codes, every product and every partial sum of the K16
// block is a multiple of B's scale quantum (sum of 16 E2M1 products <= 576), so the block dot is exact
// in FP32; the weight block scale is applied afterwards with one FP32 FMA per row.
__device__ __forceinline__ void hmma_f16_zero(float (&d)[4], const uint4 &a, uint32_t b0,
                                              uint32_t b1) {
  const float z = 0.f;
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
               : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "f"(z));
}
// Accumulating form (C = D) for a chain of block MMAs whose B fragments are non-zero in pairwise
// disjoint columns (the GU and Down callers put block j of a group in column j, even and odd
// blocks in two chains): a D column holds at most one block dot and the other MMAs of the chain
// add exact +-0 to it, so the block dot keeps the exactness above; lane (g, q) applies the E4M3
// weight scales of its columns 2q (d[0], d[2]) and 2q + 1 (d[1], d[3]) afterwards with one FP32
// FMA per row. A column the lane reads that no block feeds holds exact 0 and meets a zero scale
// byte.
__device__ __forceinline__ void hmma_f16_acc(float (&d)[4], const uint4 &a, uint32_t b0,
                                             uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
// Four E4M3 weight scales in one word -> FP32, byte j to s[j]: two cvt.rn.f16x2.e4m3x2 (bytes
// 0-1, bytes 2-3) and four cvt.f32.f16, both steps exact (every E4M3 value is an f16, every f16
// an FP32). The callers pair s[0], s[1] with D rows g, g + 8 of column 2q and s[2], s[3] with rows
// g, g + 8 of column 2q + 1: the GU page's two scale words and the Down panel words hold a lane's
// four bytes in this order; a lane whose two columns hold no block of a group gets a zero word:
// the GU page's pad word (q = 3 of the second group) or the Down caller's 0u in place of a panel
// read (q >= 2 of the last group).
__device__ __forceinline__ void e4m3x4_to_f32(uint32_t w, float (&s)[4]) {
  uint32_t lo, hi;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(lo) : "h"(uint16_t(w & 0xffffu)));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(hi) : "h"(uint16_t(w >> 16)));
  asm("cvt.f32.f16 %0, %1;" : "=f"(s[0]) : "h"(uint16_t(lo & 0xffffu)));
  asm("cvt.f32.f16 %0, %1;" : "=f"(s[1]) : "h"(uint16_t(lo >> 16)));
  asm("cvt.f32.f16 %0, %1;" : "=f"(s[2]) : "h"(uint16_t(hi & 0xffffu)));
  asm("cvt.f32.f16 %0, %1;" : "=f"(s[3]) : "h"(uint16_t(hi >> 16)));
}
// Four bytes of two E2M1 codes each (low nibble = lower element) -> four f16x2 registers, byte j to
// register j (exact: every E2M1 value is an f16). Plain asm: the compiler schedules the decode freely
// among the loads and MMAs of its caller (the GU page weights).
__device__ __forceinline__ uint4 e2m1x8_to_f16x2x4(uint32_t w) {
  uint4 r;
  asm("{\n\t.reg .b8 b0, b1, b2, b3;\n\tmov.b32 {b0, b1, b2, b3}, %4;\n\t"
      "cvt.rn.f16x2.e2m1x2 %0, b0;\n\tcvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
      "cvt.rn.f16x2.e2m1x2 %2, b2;\n\tcvt.rn.f16x2.e2m1x2 %3, b3;\n\t}"
      : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
      : "r"(w));
  return r;
}
// The same decode as volatile asm: it stays in program order with the other volatile asm of its
// caller (the Down tile weights are decoded ahead of the activation poll that follows them).
__device__ __forceinline__ uint4 e2m1x8_to_f16x2x4_ordered(uint32_t w) {
  uint4 r;
  asm volatile("{\n\t.reg .b8 b0, b1, b2, b3;\n\tmov.b32 {b0, b1, b2, b3}, %4;\n\t"
               "cvt.rn.f16x2.e2m1x2 %0, b0;\n\tcvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
               "cvt.rn.f16x2.e2m1x2 %2, b2;\n\tcvt.rn.f16x2.e2m1x2 %3, b3;\n\t}"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "r"(w));
  return r;
}
// The low byte of w (two E2M1 codes) -> one f16x2 register.
__device__ __forceinline__ uint32_t e2m1x2_to_f16x2(uint32_t w) {
  uint32_t r;
  asm volatile("{\n\t.reg .b8 b0, b1, b2, b3;\n\tmov.b32 {b0, b1, b2, b3}, %1;\n\t"
               "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t}"
               : "=r"(r)
               : "r"(w));
  return r;
}
// Both words of v times the FP32 factor pair f in one mul.rn.f32x2, f = (1, 1) to keep or (0, 0)
// to zero: the GU masks the token's B fragment per MMA with it (lanes 4 c .. 4 c + 3 keep it for
// MMA c, so MMA c has non-zero B in column c only). Exact for every finite FP32 view (x * 1 = x
// incl. subnormals, x * 0 = +-0); a word of two finite f16 values never has an all-ones FP32
// exponent field.
__device__ __forceinline__ uint2 mask2_f32x2(uint2 v, uint64_t f) {
  uint2 r;
  asm("{\n\t.reg .b64 a, d;\n\tmov.b64 a, {%2, %3};\n\tmul.rn.f32x2 d, a, %4;\n\tmov.b64 {%0, %1}, d;\n\t}"
      : "=r"(r.x), "=r"(r.y)
      : "r"(v.x), "r"(v.y), "l"(f));
  return r;
}
// One E4M3 byte -> the f16x2 pair {v, v} (exact).
__device__ __forceinline__ uint32_t e4m3_to_f16x2_dup(uint32_t byte) {
  uint32_t r;
  const uint16_t pair = uint16_t((byte & 0xffu) | ((byte & 0xffu) << 8));
  asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(pair));
  return r;
}
__device__ __forceinline__ uint32_t hmul2_f16(uint32_t a, uint32_t b) {
  uint32_t r;
  asm volatile("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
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
