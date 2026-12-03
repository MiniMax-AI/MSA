// Tensor-core building blocks: MXFP8 W8A8 GEMV pages via mma.sync.m16n8k32 e4m3 with per-group
// UE8M0 scaling, BF16 HMMA m16n8k16 for the router, and the 8-warp split-K fold.
#pragma once
#include "m3_sync.cuh"

namespace m3 {

// mma.sync m16n8k32 row.col f32 += e4m3 x e4m3 with zero C (per-group fresh accumulator).
__device__ __forceinline__ void qmma_zero(float (&d)[4], const uint4 &a, uint32_t b0, uint32_t b1) {
  const float z = 0.f;
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
               "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
               : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "f"(z));
}
// Accumulating form (C = D).
__device__ __forceinline__ void qmma(float (&d)[4], const uint4 &a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
               "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
// BF16 m16n8k16 (router). A: 4 regs, B: 2 regs.
__device__ __forceinline__ void hmma_bf16(float (&d)[4], const uint4 &a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
               "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

// UE8M0 byte -> FP32 power of two (byte 0 = 2^-127, a subnormal float; FTZ is off in this build).
__device__ __forceinline__ float ue8m0_to_f32(uint32_t s) {
  return __uint_as_float(s ? (s << 23) : 0x00400000u);
}

// B fragment of one 32-wide K group for e4m3 activations stored [8 tok][row_stride bytes]:
//   b0 = 4 bytes at (tok = lane>>2, k = kbyte + (lane&3)*4), b1 = +16.
__device__ __forceinline__ void act_frag(uint32_t act_s, uint32_t row_stride, uint32_t kbyte,
                                         int lane, uint32_t &b0, uint32_t &b1) {
  const uint32_t a = act_s + uint32_t(lane >> 2) * row_stride + kbyte + uint32_t(lane & 3) * 4u;
  b0 = lds_u32(a);
  b1 = lds_u32(a + 16u);
}
// Activation scales stored [group][8 tok] u8: lane needs tokens (lane&3)*2 and +1.
__device__ __forceinline__ void act_scale_pair(uint32_t scl_s, int group, int lane, float &sb_lo,
                                               float &sb_hi) {
  const uint32_t v = lds_u16(scl_s + uint32_t(group) * 8u + uint32_t(lane & 3) * 2u);
  sb_lo = ue8m0_to_f32(v & 0xffu);
  sb_hi = ue8m0_to_f32(v >> 8);
}
// Weight scales of (tile, group) inside a page: lane needs rows g8 and g8+8 (stored as adjacent
// pair).
__device__ __forceinline__ void wt_scale_pair(uint32_t page_s, uint32_t scale_off, int tile_group,
                                              int lane, float &sa_lo, float &sa_hi) {
  const uint32_t v =
      lds_u16(page_s + scale_off + uint32_t(tile_group) * 16u + uint32_t(lane >> 2) * 2u);
  sa_lo = ue8m0_to_f32(v & 0xffu);
  sa_hi = ue8m0_to_f32(v >> 8);
}
// One (tile, group) step: A from the page, B from the staged activation, both scales, FMA into run.
// run[0]=(row g8, tok 2t) run[1]=(g8, 2t+1) run[2]=(g8+8, 2t) run[3]=(g8+8, 2t+1).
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
  run[0] = fmaf(d[0], sa_lo * sb_lo, run[0]);
  run[1] = fmaf(d[1], sa_lo * sb_hi, run[1]);
  run[2] = fmaf(d[2], sa_hi * sb_lo, run[2]);
  run[3] = fmaf(d[3], sa_hi * sb_hi, run[3]);
}

// BF16-encoded scale pairs (packer mode 2 / the GU act-scale staging): each u16 holds the bf16 bits
// of the exact power of two 2^(e-127) (byte 0 -> the f32 subnormal 2^-127 = 0x0040, byte 255 ->
// +inf = 0x7f80), so one shift recovers the identical f32 the u8 path produced via ue8m0_to_f32 —
// the compare/select chain leaves the hot loop.
__device__ __forceinline__ void wt_scale_pair_bf(uint32_t page_s, uint32_t scale_off,
                                                 int tile_group, int lane, float &sa_lo,
                                                 float &sa_hi) {
  const uint32_t v =
      lds_u32(page_s + scale_off + uint32_t(tile_group) * 32u + uint32_t(lane >> 2) * 4u);
  sa_lo = __uint_as_float(v << 16);
  sa_hi = __uint_as_float(v & 0xffff0000u);
}
// Activation scales staged as bf16 bits [group][8 tok] u16: lane needs tokens (lane&3)*2 and +1
// (adjacent u16s).
__device__ __forceinline__ void act_scale_pair_bf(uint32_t scl_s, int group, int lane, float &sb_lo,
                                                  float &sb_hi) {
  const uint32_t v = lds_u32(scl_s + uint32_t(group) * 16u + uint32_t(lane & 3) * 4u);
  sb_lo = __uint_as_float(v << 16);
  sb_hi = __uint_as_float(v & 0xffff0000u);
}
// mx_step for mode-2 pages and bf16-staged act scales. Identical FP sequence and values to mx_step:
// per-group zero-C QMMA, then fmaf(d, sa * sb, run) in the same operand order (the scales are the
// same exact powers of two).
__device__ __forceinline__ void mx_step_bf(uint32_t page_s, uint32_t scale_off, int tile,
                                           int groups_in_page, int g, uint32_t act_s,
                                           uint32_t act_stride, uint32_t scl_s, int act_group,
                                           int lane, float (&run)[4]) {
  const int tg = tile * groups_in_page + g;
  const uint4 a = lds_128(page_s + uint32_t(tg) * kFragBytes + uint32_t(lane) * 16u);
  uint32_t b0, b1;
  act_frag(act_s, act_stride, uint32_t(act_group) * 32u, lane, b0, b1);
  float sa_lo, sa_hi, sb_lo, sb_hi;
  wt_scale_pair_bf(page_s, scale_off, tg, lane, sa_lo, sa_hi);
  act_scale_pair_bf(scl_s, act_group, lane, sb_lo, sb_hi);
  float d[4];
  qmma_zero(d, a, b0, b1);
  run[0] = fmaf(d[0], sa_lo * sb_lo, run[0]);
  run[1] = fmaf(d[1], sa_lo * sb_hi, run[1]);
  run[2] = fmaf(d[2], sa_hi * sb_lo, run[2]);
  run[3] = fmaf(d[3], sa_hi * sb_hi, run[3]);
}

// Split-K fold buffer: f32 [8 warps][8 tok][rows_per_cta]. Store this warp's accumulator of row
// tile `tile`.
__device__ __forceinline__ void store_partial(float *buf, int rows_per_cta, int warp, int tile,
                                              int lane, const float (&run)[4]) {
  const int g8 = lane >> 2, t2 = (lane & 3) * 2;
  float *w = buf + size_t(warp) * kQ * rows_per_cta;
  w[(t2)*rows_per_cta + tile * 16 + g8] = run[0];
  w[(t2 + 1) * rows_per_cta + tile * 16 + g8] = run[1];
  w[(t2)*rows_per_cta + tile * 16 + g8 + 8] = run[2];
  w[(t2 + 1) * rows_per_cta + tile * 16 + g8 + 8] = run[3];
}
// Ordered fold 0 + p0 + ... + p7 for (tok, row).
__device__ __forceinline__ float fold_partials(const float *buf, int rows_per_cta, int tok,
                                               int row) {
  float s = 0.f;
#pragma unroll
  for (int w = 0; w < kConsumerWarps; ++w)
    s = __fadd_rn(s, buf[(size_t(w) * kQ + tok) * rows_per_cta + row]);
  return s;
}

// BF16 router page: [k16 step][lane][8 B] per 16-expert tile (single tile per page).
// A fragment of m16n8k16 bf16: a0=(row g8, k 2t..2t+1) a1=(g8+8) a2=(k+8) a3=(g8+8,k+8) -> 4 u32 =
// 16 B... stored as two 8-byte halves: we store per lane 16 B = {a0,a1,a2,a3}.
__device__ __forceinline__ uint4 router_a_frag(uint32_t page_s, int kstep, int lane) {
  return lds_128(page_s + uint32_t(kstep) * 512u + uint32_t(lane) * 16u);
}
// BF16 activation B fragment: [8 tok][row_stride bytes] bf16 rows; b0 = pair at (tok=lane>>2,
// k=k0+2*(lane&3)), b1 = +8 elements.
__device__ __forceinline__ void bf16_act_frag(uint32_t act_s, uint32_t row_stride, int k0, int lane,
                                              uint32_t &b0, uint32_t &b1) {
  const uint32_t a = act_s + uint32_t(lane >> 2) * row_stride + uint32_t(k0 + 2 * (lane & 3)) * 2u;
  b0 = lds_u32(a);
  b1 = lds_u32(a + 16u);
}

// ---- NVFP4 (E2M1 + UE4M3) operands expanded exactly to f16 for mma.sync.m16n8k16
// ----------- f16 m16n8k16 with zero C: one exact K16 block dot (E2M1 x E2M1 products are multiples
// of 1/4 and <= 36, the 16-term sum <= 576 is exact in FP32), scaled afterwards by the FP32 product
// of the two UE4M3 block scales.
__device__ __forceinline__ void hmma_f16_zero(float (&d)[4], const uint4 &a, uint32_t b0,
                                              uint32_t b1) {
  const float z = 0.f;
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
               : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "f"(z));
}
// Four packed E2M1 pairs (byte j = elements 2j low nibble / 2j+1 high nibble) -> four f16x2
// registers (lower element in the low half). Exact: every E2M1 value is an f16. Byte j of `w` maps
// to out.{x,y,z,w}[j].
__device__ __forceinline__ uint4 e2m1x8_to_f16x2x4(uint32_t w) {
  uint4 r;
  asm volatile("{\n\t.reg .b8 b0, b1, b2, b3;\n\tmov.b32 {b0, b1, b2, b3}, %4;\n\t"
               "cvt.rn.f16x2.e2m1x2 %0, b0;\n\tcvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
               "cvt.rn.f16x2.e2m1x2 %2, b2;\n\tcvt.rn.f16x2.e2m1x2 %3, b3;\n\t}"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "r"(w));
  return r;
}
// Low byte of `w` (two E2M1 codes) -> one f16x2 register.
__device__ __forceinline__ uint32_t e2m1x2_to_f16x2(uint32_t w) {
  uint32_t r;
  asm volatile("{\n\t.reg .b8 b0, b1, b2, b3;\n\tmov.b32 {b0, b1, b2, b3}, "
               "%1;\n\tcvt.rn.f16x2.e2m1x2 %0, b0;\n\t}"
               : "=r"(r)
               : "r"(w));
  return r;
}
// Two UE4M3 scale bytes (byte 0 -> lo, byte 1 -> hi) -> exact FP32 values through the exact bf16x2
// conversion.
__device__ __forceinline__ void ue4m3x2_to_f32(uint32_t v16, float &lo, float &hi) {
  uint32_t bf;
  asm volatile("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(bf) : "h"(uint16_t(v16 & 0xffffu)));
  lo = __uint_as_float(bf << 16);
  hi = __uint_as_float(bf & 0xffff0000u);
}
// Two FP32 values -> one byte of two E2M1 codes (RN-even, saturate to +-6, sign kept for -0 / tiny
// values): the E2M1rne rule. lo -> low nibble, hi -> high nibble.
__device__ __forceinline__ uint32_t e2m1x2_from_f32_rne(float lo, float hi) {
  uint32_t r;
  asm volatile("{\n\t.reg .b8 b0;\n\tcvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n\tmov.b32 %0, {b0, "
               "b0, b0, b0};\n\t}"
               : "=r"(r)
               : "f"(lo), "f"(hi));
  return r & 0xffu;
}

} // namespace m3
