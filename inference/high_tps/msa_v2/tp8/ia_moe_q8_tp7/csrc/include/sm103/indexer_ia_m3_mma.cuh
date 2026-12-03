#pragma once
#include "indexer_ia_m3_sync.cuh"

namespace m3idx {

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

// UE8M0 byte s (0..255) -> f32 2^(s - 127): s << 23, and 2^-127 (0x00400000) for s = 0; one
// unsigned max instead of a compare + select (s >= 1 gives s << 23 >= 0x00800000), the same bits
// for every byte.
__device__ __forceinline__ float ue8m0_to_f32(uint32_t s) {
  return __uint_as_float(max(s << 23, 0x00400000u));
}

// run[i] += d[i] * (sa_row(i) * sb_col(i)) for one m16n8 tile: one f32 product and one fma per
// element, the pairs taken along the MMA quad ({d0, d1}, {d2, d3}) so that no operand MOVs are
// needed.
__device__ __forceinline__ void ia_scaled_accumulate_quad(float (&r)[4], const float (&d)[4],
                                                          float sa_lo, float sa_hi, float sb_lo,
                                                          float sb_hi) {
  asm volatile("{\n"
               " .reg .b64 vr0, vr1, vd0, vd1, vb, va0, va1;\n"
               " mov.b64 vr0, {%0, %1};\n"
               " mov.b64 vr1, {%2, %3};\n"
               " mov.b64 vd0, {%4, %5};\n"
               " mov.b64 vd1, {%6, %7};\n"
               " mov.b64 vb, {%10, %11};\n"
               " mov.b64 va0, {%8, %8};\n"
               " mov.b64 va1, {%9, %9};\n"
               " mul.rn.f32x2 va0, va0, vb;\n"
               " mul.rn.f32x2 va1, va1, vb;\n"
               " fma.rn.f32x2 vr0, vd0, va0, vr0;\n"
               " fma.rn.f32x2 vr1, vd1, va1, vr1;\n"
               " mov.b64 {%0, %1}, vr0;\n"
               " mov.b64 {%2, %3}, vr1;\n"
               "}"
               : "+f"(r[0]), "+f"(r[1]), "+f"(r[2]), "+f"(r[3])
               : "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]), "f"(sa_lo), "f"(sa_hi), "f"(sb_lo),
                 "f"(sb_hi));
}

__device__ __forceinline__ void act_frag(uint32_t act_s, uint32_t row_stride, uint32_t kbyte,
                                         int lane, uint32_t &b0, uint32_t &b1) {
  const uint32_t a = act_s + uint32_t(lane >> 2) * row_stride + kbyte + uint32_t(lane & 3) * 4u;
  b0 = lds_u32(a);
  b1 = lds_u32(a + 16u);
}

__device__ __forceinline__ void act_scale_pair(uint32_t scl_s, int group, int lane, float &sb_lo,
                                               float &sb_hi) {
  const uint32_t v = lds_u16(scl_s + uint32_t(group) * 8u + uint32_t(lane & 3) * 2u);
  sb_lo = ue8m0_to_f32(v & 0xffu);
  sb_hi = ue8m0_to_f32(v >> 8);
}

__device__ __forceinline__ void wt_scale_pair(uint32_t page_s, uint32_t scale_off, int tile_group,
                                              int lane, float &sa_lo, float &sa_hi) {
  const uint32_t v =
      lds_u16(page_s + scale_off + uint32_t(tile_group) * 16u + uint32_t(lane >> 2) * 2u);
  sa_lo = ue8m0_to_f32(v & 0xffu);
  sa_hi = ue8m0_to_f32(v >> 8);
}

__device__ __forceinline__ void mx_step(uint32_t page_s, uint32_t scale_off, int tile,
                                        int groups_in_page, int g, uint32_t act_s,
                                        uint32_t act_stride, uint32_t scl_s, int act_group,
                                        int lane, float (&run)[4]) {
  const int tg = tile * groups_in_page + g;
  const uint4 a = lds_128(page_s + uint32_t(tg) * kFragBytes + uint32_t(lane) * 16u);
  uint32_t b0, b1;
  act_frag(act_s, act_stride, uint32_t(act_group) * 32u, lane, b0, b1);
  float sa_lo, sa_hi, sb_lo, sb_hi;
  wt_scale_pair(page_s, scale_off, tg, lane, sa_lo, sa_hi);
  act_scale_pair(scl_s, act_group, lane, sb_lo, sb_hi);
  float d[4];
  qmma_zero(d, a, b0, b1);
  ia_scaled_accumulate_quad(run, d, sa_lo, sa_hi, sb_lo, sb_hi);
}

__device__ __forceinline__ void wt_scale_pair_bf(uint32_t page_s, uint32_t scale_off,
                                                 int tile_group, int lane, float &sa_lo,
                                                 float &sa_hi) {
  const uint32_t v =
      lds_u32(page_s + scale_off + uint32_t(tile_group) * 32u + uint32_t(lane >> 2) * 4u);
  sa_lo = __uint_as_float(v << 16);
  sa_hi = __uint_as_float(v & 0xffff0000u);
}

__device__ __forceinline__ void act_scale_pair_bf(uint32_t scl_s, int group, int lane, float &sb_lo,
                                                  float &sb_hi) {
  const uint32_t v = lds_u32(scl_s + uint32_t(group) * 16u + uint32_t(lane & 3) * 4u);
  sb_lo = __uint_as_float(v << 16);
  sb_hi = __uint_as_float(v & 0xffff0000u);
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

__device__ __forceinline__ void ia_add_pair(float &s0, float &s1, float v0, float v1) {
  asm volatile("{ .reg .b64 a, b;\n"
               " mov.b64 a, {%0, %1};\n"
               " mov.b64 b, {%2, %3};\n"
               " add.rn.f32x2 a, a, b;\n"
               " mov.b64 {%0, %1}, a; }"
               : "+f"(s0), "+f"(s1)
               : "f"(v0), "f"(v1));
}

__device__ __forceinline__ float fold_partials(const float *buf, int rows_per_cta, int tok,
                                               int row) {
  float s = 0.f;
#pragma unroll
  for (int w = 0; w < kConsumerWarps; ++w)
    s = __fadd_rn(s, buf[(size_t(w) * kQ + tok) * rows_per_cta + row]);
  return s;
}

__device__ __forceinline__ uint4 router_a_frag(uint32_t page_s, int kstep, int lane) {
  return lds_128(page_s + uint32_t(kstep) * 512u + uint32_t(lane) * 16u);
}

__device__ __forceinline__ void bf16_act_frag(uint32_t act_s, uint32_t row_stride, int k0, int lane,
                                              uint32_t &b0, uint32_t &b1) {
  const uint32_t a = act_s + uint32_t(lane >> 2) * row_stride + uint32_t(k0 + 2 * (lane & 3)) * 2u;
  b0 = lds_u32(a);
  b1 = lds_u32(a + 16u);
}

} // namespace m3idx
