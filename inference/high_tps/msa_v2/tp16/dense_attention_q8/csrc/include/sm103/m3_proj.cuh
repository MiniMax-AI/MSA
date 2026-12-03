// Dense attention NORM: residual add + Gemma norm + portable MXFP8 quantization of the 8 hidden rows, in
// the sliced TMA-staged form (64 CTAs = 8 tokens x 8 slices of 28 Qmx groups; every slice repeats the exact
// torch-order statistic and publishes its disjoint residual / xq segment).
// Consumer warps only (256 threads). Scratch layout (bytes from the op scratch base), shared with the PROJ CTA body:
//   [0, 57472)        act e4m3 [8 tok][7184]           (row stride 7168+16) -- PROJ staging of the xq K slices
//   [57472, 59264)    act scales u8 [224 group][8 tok]
//   [59264, 59392)    f32 misc (qk_arrive_last word)
//   [59392, 67584)    f32 fold [8 warp][8 tok][32 rows] (PROJ split-K fold; 64-row form used by qk_flush4)
//   NORM CTAs stage x / residual / gamma rows in [0, 30464) and use the fold region for the statistic.
#pragma once
#include "m3_ring.cuh"
#include "m3_mma.cuh"
#include "m3_quant.cuh"

namespace m3 {
namespace proj {

constexpr uint32_t kActStride = kH + 16;                     // 7184 B
constexpr uint32_t kActOff = 0;
constexpr uint32_t kActScaleOff = kQ * kActStride;           // 57472
constexpr uint32_t kRedOff = kActScaleOff + kG * kMmaTok;    // 59264
constexpr uint32_t kFoldOff = kRedOff + 128;                 // 59392
constexpr int kProjRowsPerCta = 32;                          // pitch of the 2-tile fold
constexpr uint32_t kPublishOff = kFoldOff + kConsumerWarps * kMmaTok * kProjRowsPerCta * 4;   // 67584
constexpr uint32_t kScratchBytes = kPublishOff + kQ * kProjRowsPerCta * 2;                     // 68096
static_assert(kScratchBytes <= kOpScratchBytes, "proj scratch fits");
static_assert(kFoldOff + kConsumerWarps * kMmaTok * 64 * 4 <= kOpScratchBytes, "four-tile projection fold fits op scratch");

// ---- Sliced NORM form: eight CTAs per token duplicate the exact statistic and own 28 Qmx groups each. ----------------
constexpr int kNormSlices = 8;
constexpr int kNormGroupsPerSlice = kG / kNormSlices;            // 28
static_assert(kNormGroupsPerSlice * kNormSlices == kG, "NORM groups divide evenly across slices");

// Qmx exponent from a finite, non-negative BF16 amax.  448 = 1.75 * 2^8, so a normal value's covering
// exponent is unbiased_exp - 8, plus one exactly when its significand is greater than 1.75.  Subnormal
// BF16 values clamp to the minimum exponent.  Bit-identical to mx_exponent for BF16 inputs.
__device__ __forceinline__ int mx_exponent_bf16_bits(uint32_t b) {
  const int be = int((b >> 7) & 0xffu);
  if (be == 0) return -127;
  int e = (be - 127) - 8 + int((b & 0x7fu) > 0x60u);
  return e < -127 ? -127 : (e > 127 ? 127 : e);
}

// ---- TMA-staged NORM. Thread 0 of every NORM CTA issues bulk copies at kernel entry (x row 14336 B -> kNormXOff,
// residual row 14336 B -> kNormROff, the slice's 28-group gamma segment 1792 B -> kNormGOff) on two smem mbarriers.
// The statistics warps 0..1 run the torch-order 64-lane chain on the staged bytes while warps 2..6 pre-load their
// apply segment; the apply / quantize math is bit-exact against torch.
constexpr uint32_t kNormXOff = 0;
constexpr uint32_t kNormROff = uint32_t(kH) * 2;                             // 14336
constexpr uint32_t kNormGOff = uint32_t(kH) * 4;                             // 28672
constexpr uint32_t kNormGammaBytes = uint32_t(kNormGroupsPerSlice) * 32 * 2;   // 1792
constexpr uint32_t kNormStageBytes = kNormGOff + kNormGammaBytes;                // 30464
static_assert(kNormStageBytes <= kFoldOff, "NORM staged rows fit below the red scratch");

// Two-chunk issue: barrier A covers the first half of both rows (torch-lane iterations 0..13), barrier B the
// second half plus gamma, so the statistic chain starts while the tail is still in flight.
constexpr uint32_t kNormHalfBytes = uint32_t(kH);   // half a BF16 row: (kH / 2) * 2 bytes
__device__ __forceinline__ void norm_stage_issue(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ residual,
                                               const __nv_bfloat16* __restrict__ gamma, int tok, int slice,
                                               uint8_t* smem, uint32_t barA, uint32_t barB) {
  const __nv_bfloat16* xr = x + size_t(tok) * kH;
  const __nv_bfloat16* rr = residual + size_t(tok) * kH;
  mbar_arrive_expect_tx(barA, 2 * kNormHalfBytes);
  bulk_g2s(smem_u32(smem + kNormXOff), xr, kNormHalfBytes, barA);
  bulk_g2s(smem_u32(smem + kNormROff), rr, kNormHalfBytes, barA);
  mbar_arrive_expect_tx(barB, 2 * kNormHalfBytes + kNormGammaBytes);
  bulk_g2s(smem_u32(smem + kNormXOff + kNormHalfBytes), xr + kH / 2, kNormHalfBytes, barB);
  bulk_g2s(smem_u32(smem + kNormROff + kNormHalfBytes), rr + kH / 2, kNormHalfBytes, barB);
  bulk_g2s(smem_u32(smem + kNormGOff), gamma + size_t(slice) * (kNormGroupsPerSlice * 32), kNormGammaBytes, barB);
}

// `xq_out` / `xq_scales_out` (nullable, uniform): the public copy of xq, written with the same bytes as the arena
// publish; the scale table is token-major there ([8][224]) and group-major in the arena ([224][8]).
__device__ __forceinline__ void norm_quant_publish_attn_staged(float eps, int tok, int slice, uint8_t* arena,
                                                             __nv_bfloat16* __restrict__ residual_out,
                                                             uint8_t* __restrict__ xq_out, uint8_t* __restrict__ xq_scales_out,
                                                             uint8_t* smem, uint32_t barA, uint32_t barB, int tid, int lane, int warp) {
  static_assert(torch_reduce_bw(kQ, kH) == 64 && (kH / 4) % 64 == 0, "input norm reduce layout");
  float* red = reinterpret_cast<float*>(smem + kFoldOff);   // 65 floats, disjoint from the staged rows
  const __nv_bfloat16* x_s = reinterpret_cast<const __nv_bfloat16*>(smem + kNormXOff);
  const __nv_bfloat16* r_s = reinterpret_cast<const __nv_bfloat16*>(smem + kNormROff);
  const bool active = tid < kNormGroupsPerSlice * 8;          // 224 apply lanes (warps 0..6)
  const int local_g = tid >> 3, qlane = tid & 7, q = 4 * qlane;
  const int g = slice * kNormGroupsPerSlice + local_g;
  float z0, z1, z2, z3, w0, w1, w2, w3;
  const auto prep = [&]() {   // z = RN(x + r) (identical RN adds), residual publish, gamma weights
    const uint2 a = *reinterpret_cast<const uint2*>(x_s + g * 32 + q);
    const uint2 b = *reinterpret_cast<const uint2*>(r_s + g * 32 + q);
    z0 = __fadd_rn(bf16_lo(a.x), bf16_lo(b.x));
    z1 = __fadd_rn(bf16_hi(a.x), bf16_hi(b.x));
    z2 = __fadd_rn(bf16_lo(a.y), bf16_lo(b.y));
    z3 = __fadd_rn(bf16_hi(a.y), bf16_hi(b.y));
    *reinterpret_cast<uint2*>(residual_out + size_t(tok) * kH + g * 32 + q) =
        make_uint2(pack_bf16x2(z0, z1), pack_bf16x2(z2, z3));
    const uint2 gg = *reinterpret_cast<const uint2*>(smem + kNormGOff + (uint32_t(local_g) * 32 + q) * 2);
    w0 = __fadd_rn(1.f, bf16_lo(gg.x)); w1 = __fadd_rn(1.f, bf16_hi(gg.x));
    w2 = __fadd_rn(1.f, bf16_lo(gg.y)); w3 = __fadd_rn(1.f, bf16_hi(gg.y));
  };
  if (warp < 2) {
    // torch_lane_sumsq<kH, 64> split at iteration 14 (elements [0, 3584) live in chunk A): the accumulator
    // set, add order and final combine are identical, so the sums stay bit-exact.
    const ZSqBf16Add q4{x_s, r_s};
    constexpr int kVpt = (kH / 4) / 64, kSplit = kVpt / 2;
    static_assert(64 * kSplit * 4 == kH / 2, "chunk A covers exactly the first half row");
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    mbar_wait(barA, 0);
#pragma unroll
    for (int i = 0; i < kSplit; ++i) {
      const float4 v = q4(tid + 64 * i);
      a0 = __fadd_rn(a0, v.x); a1 = __fadd_rn(a1, v.y); a2 = __fadd_rn(a2, v.z); a3 = __fadd_rn(a3, v.w);
    }
    mbar_wait(barB, 0);
#pragma unroll
    for (int i = kSplit; i < kVpt; ++i) {
      const float4 v = q4(tid + 64 * i);
      a0 = __fadd_rn(a0, v.x); a1 = __fadd_rn(a1, v.y); a2 = __fadd_rn(a2, v.z); a3 = __fadd_rn(a3, v.w);
    }
    red[tid] = __fadd_rn(__fadd_rn(__fadd_rn(a0, a1), a2), a3);
  } else if (active) {
    mbar_wait(barA, 0);
    mbar_wait(barB, 0);
    prep();                   // overlaps the statistic chain
  }
  consumer_sync();
  if (warp == 0) {
    const float mean = torch_tree_mean<kH>(__fadd_rn(red[lane], red[lane + 32]), lane);
    if (lane == 0) red[64] = gemma_rs_mean(mean, eps);
  }
  consumer_sync();
  const float rs = red[64];
  if (active) {
    if (warp < 2) prep();     // the statistics warps' own apply segment
    const float y0 = __fmul_rn(__fmul_rn(z0, rs), w0);
    const float y1 = __fmul_rn(__fmul_rn(z1, rs), w1);
    const float y2 = __fmul_rn(__fmul_rn(z2, rs), w2);
    const float y3 = __fmul_rn(__fmul_rn(z3, rs), w3);
    const uint32_t n01 = pack_bf16x2(y0, y1), n23 = pack_bf16x2(y2, y3);
    uint32_t amax_bf = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t b = i < 2 ? (n01 >> (16 * i)) & 0x7fffu : (n23 >> (16 * (i - 2))) & 0x7fffu;
      amax_bf = amax_bf > b ? amax_bf : b;
    }
    uint32_t other = __shfl_xor_sync(0xffffffffu, amax_bf, 1);
    amax_bf = amax_bf > other ? amax_bf : other;
    other = __shfl_xor_sync(0xffffffffu, amax_bf, 2);
    amax_bf = amax_bf > other ? amax_bf : other;
    other = __shfl_xor_sync(0xffffffffu, amax_bf, 4);
    amax_bf = amax_bf > other ? amax_bf : other;
    const int e = mx_exponent_bf16_bits(amax_bf);
    const float mul = mx_scale_mul(e);
    const uint32_t p01 = e4m3x2_from_f32(__fmul_rn(bf16_lo(n01), mul), __fmul_rn(bf16_hi(n01), mul));
    const uint32_t p23 = e4m3x2_from_f32(__fmul_rn(bf16_lo(n23), mul), __fmul_rn(bf16_hi(n23), mul));
    const uint32_t word = (p01 | (p23 << 16)) & qmx_payload_mask(e);
    const uint8_t sbyte = uint8_t(mx_scale_byte(e));
    *reinterpret_cast<uint32_t*>(arena + arena::kXqAttn + size_t(tok) * kH + g * 32 + q) = word;
    if (qlane == 0) arena[arena::kXqAttnScales + size_t(g) * kMmaTok + tok] = sbyte;
    if (xq_out != nullptr) {   // public xq outputs (same bytes; token-major scale table)
      *reinterpret_cast<uint32_t*>(xq_out + size_t(tok) * kH + g * 32 + q) = word;
      if (qlane == 0) xq_scales_out[size_t(tok) * kG + g] = sbyte;
    }
  }
  consumer_sync();
}

}  // namespace proj
}  // namespace m3
