// Tensor-core building blocks: MXFP8 W8A8 GEMV pages via mma.sync.m16n8k32 e4m3 with per-group
// UE8M0 scaling, and the 8-warp split-K fold.
#pragma once
#include "m3_sync.cuh"

namespace m3 {

// Two independent live-row chains. Keep the scale multiply rounded before
// the fused accumulation, exactly as in the scalar projection path.
// f32x2 is two FP32 lanes (SM100+); no FTZ or precision narrowing.
__device__ __forceinline__ void mx_fma_pair(float d0, float d1, float sa0, float sa1, float sb,
                                            float &r0, float &r1) {
  asm volatile("{ .reg .b64 dd, ss, bb, rr;\n"
               "  mov.b64 dd, {%2, %3};\n"
               "  mov.b64 ss, {%4, %5};\n"
               "  mov.b64 bb, {%6, %6};\n"
               "  mov.b64 rr, {%0, %1};\n"
               "  mul.rn.f32x2 ss, ss, bb;\n"
               "  fma.rn.f32x2 rr, dd, ss, rr;\n"
               "  mov.b64 {%0, %1}, rr;\n"
               "}"
               : "+f"(r0), "+f"(r1)
               : "f"(d0), "f"(d1), "f"(sa0), "f"(sa1), "f"(sb));
}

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
// Weight scales of (tile, group): rows g8 and g8+8 as a packed pair of exact
// BF16 powers of two. Bit widening reproduces the original FP32 scale values.
__device__ __forceinline__ void wt_scale_pair(uint32_t page_s, uint32_t scale_off, int tile_group,
                                              int lane, float &sa_lo, float &sa_hi) {
  const uint32_t v = lds_u32(page_s + scale_off + uint32_t(tile_group) * kTileScaleBytes +
                             uint32_t(lane >> 2) * 4u);
  sa_lo = __uint_as_float(v << 16);
  sa_hi = __uint_as_float(v & 0xffff0000u);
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

// Split-K fold buffer: f32 [8 warps][8 tok][rows_per_cta]. Store this warp's accumulator of row
// tile `tile`.
__device__ __forceinline__ void store_partial(float *buf, int rows_per_cta, int warp, int tile,
                                              int lane, const float (&run)[4]) {
  const int g8 = lane >> 2, t2 = (lane & 3) * 2;
  float *w = buf + size_t(warp) * kQCap * rows_per_cta;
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

} // namespace m3
