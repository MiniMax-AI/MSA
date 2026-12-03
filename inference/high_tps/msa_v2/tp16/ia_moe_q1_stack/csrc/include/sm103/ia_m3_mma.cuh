#pragma once
#include "ia_m3_sync.cuh"

namespace m3ia {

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
  float *w = buf + size_t(warp) * kMmaTok * rows_per_cta;
  if (t2 < kQ) {
    w[t2 * rows_per_cta + tile * 16 + g8] = run[0];
    w[t2 * rows_per_cta + tile * 16 + g8 + 8] = run[2];
  }
  if (t2 + 1 < kQ) {
    w[(t2 + 1) * rows_per_cta + tile * 16 + g8] = run[1];
    w[(t2 + 1) * rows_per_cta + tile * 16 + g8 + 8] = run[3];
  }
}

__device__ __forceinline__ float fold_partials(const float *buf, int rows_per_cta, int tok, int row) {
  float s = 0.f;
#pragma unroll
  for (int w = 0; w < kConsumerWarps; ++w)
    s = __fadd_rn(s, buf[(size_t(w) * kMmaTok + tok) * rows_per_cta + row]);
  return s;
}



} // namespace m3ia
