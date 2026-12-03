#pragma once
#include "ia_m3_mma.cuh"
#include "ia_m3_quant.cuh"
#include "ia_m3_ring.cuh"

namespace m3ia {
namespace proj {

constexpr uint32_t kActStride = kH + 16;
constexpr uint32_t kActOff = 0;
constexpr uint32_t kActScaleOff = kQ * kActStride;
constexpr uint32_t kRedOff = kActScaleOff + kG * kQ;
constexpr uint32_t kFoldOff = kRedOff + 128;
constexpr uint32_t kPublishOff = kFoldOff + kConsumerWarps * kQ * kProjRowsPerCta * 4;
constexpr uint32_t kScratchBytes = kPublishOff + kQ * kProjRowsPerCta * 2;
static_assert(kScratchBytes <= kOpScratchBytes, "proj scratch fits");

constexpr int kNormSlices = 8;
constexpr int kNormGroupsPerSlice = kG / kNormSlices;
static_assert(kNormGroupsPerSlice * kNormSlices == kG, "NORM groups divide evenly across slices");
constexpr int kNormZPitch = kNormGroupsPerSlice + 1;
constexpr int kNormZFloats = 32 * kNormZPitch;
static_assert(kNormZFloats * int(sizeof(float)) <= int(kFoldOff),
              "norm z scratch fits before fold");

__device__ __forceinline__ int mx_exponent_bf16_bits(uint32_t b) {
  const int be = int((b >> 7) & 0xffu);
  if (be == 0)
    return -127;
  int e = (be - 127) - 8 + int((b & 0x7fu) > 0x60u);
  return e < -127 ? -127 : (e > 127 ? 127 : e);
}

constexpr uint32_t kNormXOff = 0;
constexpr uint32_t kNormROff = uint32_t(kH) * 2;
constexpr uint32_t kNormGOff = uint32_t(kH) * 4;
constexpr uint32_t kNormGammaBytes = uint32_t(kNormGroupsPerSlice) * 32 * 2;
constexpr uint32_t kNormStageBytes = kNormGOff + kNormGammaBytes;
static_assert(kNormStageBytes <= kFoldOff, "NORM staged rows fit below the red scratch");

constexpr uint32_t kNormHalfBytes = uint32_t(kH);
__device__ __forceinline__ void norm_stage_issue(const __nv_bfloat16 *__restrict__ x,
                                                 const __nv_bfloat16 *__restrict__ residual,
                                                 const __nv_bfloat16 *__restrict__ gamma, int tok,
                                                 int slice, uint8_t *smem, uint32_t barA,
                                                 uint32_t barB) {
  const __nv_bfloat16 *xr = x + size_t(tok) * kH;
  const __nv_bfloat16 *rr = residual + size_t(tok) * kH;
  mbar_arrive_expect_tx(barA, 2 * kNormHalfBytes);
  bulk_g2s(smem_u32(smem + kNormXOff), xr, kNormHalfBytes, barA);
  bulk_g2s(smem_u32(smem + kNormROff), rr, kNormHalfBytes, barA);
  mbar_arrive_expect_tx(barB, 2 * kNormHalfBytes + kNormGammaBytes);
  bulk_g2s(smem_u32(smem + kNormXOff + kNormHalfBytes), xr + kH / 2, kNormHalfBytes, barB);
  bulk_g2s(smem_u32(smem + kNormROff + kNormHalfBytes), rr + kH / 2, kNormHalfBytes, barB);
  bulk_g2s(smem_u32(smem + kNormGOff), gamma + size_t(slice) * (kNormGroupsPerSlice * 32),
           kNormGammaBytes, barB);
}

__device__ __forceinline__ void norm_gamma_issue(const __nv_bfloat16 *__restrict__ gamma, int slice,
                                                 uint8_t *smem, uint32_t barB) {
  mbar_expect_tx(barB, kNormGammaBytes);
  bulk_g2s(smem_u32(smem + kNormGOff), gamma + size_t(slice) * (kNormGroupsPerSlice * 32),
           kNormGammaBytes, barB);
}
__device__ __forceinline__ void norm_rows_issue(const __nv_bfloat16 *__restrict__ x,
                                                const __nv_bfloat16 *__restrict__ residual, int tok,
                                                uint8_t *smem, uint32_t barA, uint32_t barB,
                                                bool x_rows) {
  const __nv_bfloat16 *xr = x + size_t(tok) * kH;
  const __nv_bfloat16 *rr = residual + size_t(tok) * kH;
  const uint32_t half = x_rows ? 2 * kNormHalfBytes : kNormHalfBytes;
  mbar_arrive_expect_tx(barA, half);
  if (x_rows)
    bulk_g2s(smem_u32(smem + kNormXOff), xr, kNormHalfBytes, barA);
  bulk_g2s(smem_u32(smem + kNormROff), rr, kNormHalfBytes, barA);
  mbar_arrive_expect_tx(barB, half);
  if (x_rows)
    bulk_g2s(smem_u32(smem + kNormXOff + kNormHalfBytes), xr + kH / 2, kNormHalfBytes, barB);
  bulk_g2s(smem_u32(smem + kNormROff + kNormHalfBytes), rr + kH / 2, kNormHalfBytes, barB);
}

// Attention NORM (kQ x kNormAttnSlices CTAs, CTA = (token, slice)): the full x and residual rows at
// kNormXOff / kNormROff, the slice's gamma (kNormAttnGroupsPerSlice groups) at kNormGOff.
constexpr int kNormAttnSlices = 2;
constexpr int kNormAttnGroupsPerSlice = kG / kNormAttnSlices;
static_assert(kNormAttnGroupsPerSlice * kNormAttnSlices == kG &&
                  2 * kNormAttnGroupsPerSlice <= kConsumerThreads,
              "the attention NORM quantizes one 32-group per pair of consumer threads");
constexpr uint32_t kNormAttnGammaBytes = uint32_t(kNormAttnGroupsPerSlice) * 32 * 2;
constexpr uint32_t kNormAttnStageBytes = kNormGOff + kNormAttnGammaBytes;
static_assert(kNormAttnStageBytes <= kFoldOff,
              "attention NORM staged rows fit below the red scratch");
constexpr uint32_t kNormXIdxOff =
    kNormAttnStageBytes > kNormStageBytes ? kNormAttnStageBytes : kNormStageBytes;
constexpr uint32_t kNormLookaheadStageBytes = kNormXIdxOff + uint32_t(kH) * 2;
static_assert(kNormLookaheadStageBytes <= kFoldOff,
              "NORM staged rows plus the x_idx row fit below the red scratch");

constexpr uint32_t kNormGIdxOff = kNormLookaheadStageBytes;
static_assert(kNormGIdxOff % 16 == 0 && kNormGIdxOff + kNormGammaBytes <= kFoldOff,
              "the index gamma slice fits below the red scratch");
__device__ __forceinline__ void norm_stage_issue_idx(const __nv_bfloat16 *__restrict__ x_idx,
                                                     const __nv_bfloat16 *__restrict__ gamma,
                                                     int tok, int slice, uint8_t *smem,
                                                     uint32_t barA, uint32_t barB) {
  const __nv_bfloat16 *ir = x_idx + size_t(tok) * kH;
  mbar_arrive_expect_tx(barA, kNormHalfBytes);
  bulk_g2s(smem_u32(smem + kNormXIdxOff), ir, kNormHalfBytes, barA);
  mbar_arrive_expect_tx(barB, kNormHalfBytes + kNormGammaBytes);
  bulk_g2s(smem_u32(smem + kNormXIdxOff + kNormHalfBytes), ir + kH / 2, kNormHalfBytes, barB);
  bulk_g2s(smem_u32(smem + kNormGIdxOff), gamma + size_t(slice) * (kNormGroupsPerSlice * 32),
           kNormGammaBytes, barB);
}

__device__ __forceinline__ void norm_sumsq_pair(float &s0, float &s1, uint32_t x, uint32_t r) {
  const float x0 = bf16_lo(x), x1 = bf16_hi(x);
  const float r0 = bf16_lo(r), r1 = bf16_hi(r);
  asm volatile("{\n"
               " .reg .b64 vs, vx, vr, vz;\n"
               " mov.b64 vs, {%0, %1};\n"
               " mov.b64 vx, {%2, %3};\n"
               " mov.b64 vr, {%4, %5};\n"
               " add.rn.f32x2 vz, vx, vr;\n"
               " mul.rn.f32x2 vz, vz, vz;\n"
               " add.rn.f32x2 vs, vs, vz;\n"
               " mov.b64 {%0, %1}, vs;\n"
               "}"
               : "+f"(s0), "+f"(s1)
               : "f"(x0), "f"(x1), "f"(r0), "f"(r1));
}

__device__ __forceinline__ void norm_sumsq_pair_x(float &s0, float &s1, uint32_t x) {
  const float x0 = bf16_lo(x), x1 = bf16_hi(x);
  s0 = __fadd_rn(s0, __fmul_rn(x0, x0));
  s1 = __fadd_rn(s1, __fmul_rn(x1, x1));
}

template <bool kResidualAdd, uint32_t kGOff = kNormGOff, bool kPacked = false>
__device__ __forceinline__ void norm_quant_image_attn_staged(
    float eps, int tok, int slice, uint8_t *arena, __nv_bfloat16 *__restrict__ residual_out,
    uint8_t *smem, uint32_t x_off, uint32_t barA, uint32_t barB, int tid, int lane, int warp) {
  static_assert(torch_reduce_bw(kQ, kH) == 64 && (kH / 4) % 64 == 0, "input norm reduce layout");
  float *red = reinterpret_cast<float *>(smem + kFoldOff);
  const __nv_bfloat16 *x_s = reinterpret_cast<const __nv_bfloat16 *>(smem + x_off);
  const __nv_bfloat16 *r_s = reinterpret_cast<const __nv_bfloat16 *>(smem + kNormROff);
  const bool active = tid < kNormGroupsPerSlice * 8;
  const int local_g = tid >> 3, qlane = tid & 7, q = 4 * qlane;
  const int g = slice * kNormGroupsPerSlice + local_g;
  float z0, z1, z2, z3, w0, w1, w2, w3;
  const auto prep = [&]() {
    const uint2 a = *reinterpret_cast<const uint2 *>(x_s + g * 32 + q);
    if constexpr (kResidualAdd) {
      const uint2 b = *reinterpret_cast<const uint2 *>(r_s + g * 32 + q);
      z0 = __fadd_rn(bf16_lo(a.x), bf16_lo(b.x));
      z1 = __fadd_rn(bf16_hi(a.x), bf16_hi(b.x));
      z2 = __fadd_rn(bf16_lo(a.y), bf16_lo(b.y));
      z3 = __fadd_rn(bf16_hi(a.y), bf16_hi(b.y));
    } else {
      z0 = bf16_lo(a.x);
      z1 = bf16_hi(a.x);
      z2 = bf16_lo(a.y);
      z3 = bf16_hi(a.y);
    }
    if (residual_out != nullptr)
      *reinterpret_cast<uint2 *>(residual_out + size_t(tok) * kH + g * 32 + q) =
          make_uint2(pack_bf16x2(z0, z1), pack_bf16x2(z2, z3));
    const uint2 gg =
        *reinterpret_cast<const uint2 *>(smem + kGOff + (uint32_t(local_g) * 32 + q) * 2);
    w0 = __fadd_rn(1.f, bf16_lo(gg.x));
    w1 = __fadd_rn(1.f, bf16_hi(gg.x));
    w2 = __fadd_rn(1.f, bf16_lo(gg.y));
    w3 = __fadd_rn(1.f, bf16_hi(gg.y));
  };
  if (warp < 4) {
    // The 64-lane torch reduce on four warps (one per SM sub-partition): lane vt of half h owns
    // accumulators 2h, 2h + 1 of vt (elements 4 vec + 2h, + 1), the same chains in the same order;
    // red[vt] = ((a0 + a1) + a2) + a3 is formed below.
    constexpr int kVpt = (kH / 4) / 64, kSplit = kVpt / 2;
    static_assert(64 * kSplit * 4 == kH / 2, "chunk A covers exactly the first half row");
    const int vt = tid & 63, h = tid >> 6;
    float s0 = 0.f, s1 = 0.f;
    const auto chain = [&](int i) {
      const int e = 4 * (vt + 64 * i) + 2 * h;
      const uint32_t x = *reinterpret_cast<const uint32_t *>(x_s + e);
      if constexpr (kResidualAdd)
        norm_sumsq_pair(s0, s1, x, *reinterpret_cast<const uint32_t *>(r_s + e));
      else
        norm_sumsq_pair_x(s0, s1, x);
    };
    mbar_wait(barA, 0);
#pragma unroll
    for (int i = 0; i < kSplit; ++i)
      chain(i);
    mbar_wait(barB, 0);
    prep();
#pragma unroll
    for (int i = kSplit; i < kVpt; ++i)
      chain(i);
    if (h == 0)
      red[vt] = __fadd_rn(s0, s1);
    else {
      red[64 + vt] = s0;
      red[128 + vt] = s1;
    }
  } else if (active) {
    mbar_wait(barA, 0);
    mbar_wait(barB, 0);
    prep();
  }
  consumer_sync();
  static_assert(kFoldOff + 192 * 4 <= kPublishOff, "three 64-float red rows fit the fold region");
  const auto red_of = [&](int v) {
    return __fadd_rn(__fadd_rn(red[v], red[64 + v]), red[128 + v]);
  };
  const float rs =
      gemma_rs_mean(torch_tree_mean<kH>(__fadd_rn(red_of(lane), red_of(lane + 32)), lane), eps);
  if (active) {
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
    const uint32_t p01 =
        e4m3x2_from_f32(__fmul_rn(bf16_lo(n01), mul), __fmul_rn(bf16_hi(n01), mul));
    const uint32_t p23 =
        e4m3x2_from_f32(__fmul_rn(bf16_lo(n23), mul), __fmul_rn(bf16_hi(n23), mul));
    const uint32_t word = (p01 | (p23 << 16)) & qmx_payload_mask(e);
    const uint8_t sbyte = uint8_t(mx_scale_byte(e));
    if (arena != nullptr) {
      if constexpr (kPacked) {
        uint8_t *page = arena + arena::kXqAttnPk + size_t(g >> 5) * arena::kXqPkPage;
        // word qlane at slot 2 (qlane & 3) + (qlane >> 2) (kXqPkRow)
        *reinterpret_cast<uint32_t *>(page + tok * arena::kXqPkRow + (g & 31) * 32 +
                                      8 * (qlane & 3) + 4 * (qlane >> 2)) = word;
        if (qlane ==
            0) // bf16 bits of the UE8M0 scale (PROJ decodes a token pair with one shift + one mask)
          reinterpret_cast<uint16_t *>(page + arena::kXqPkScaleOff)[(g & 31) * kQ + tok] =
              uint16_t(sbyte ? uint32_t(sbyte) << 7 : 0x40u);
      } else {
        *reinterpret_cast<uint32_t *>(arena + arena::kXqAttn + size_t(tok) * kH + g * 32 + q) =
            word;
        if (qlane == 0)
          arena[arena::kXqAttnScales + size_t(g) * kQ + tok] = sbyte;
      }
    }
  }
  consumer_sync();
}

__device__ __forceinline__ void norm_attn_gamma_issue(const __nv_bfloat16 *__restrict__ gamma,
                                                      int slice, uint8_t *smem, uint32_t barB) {
  mbar_expect_tx(barB, kNormAttnGammaBytes);
  bulk_g2s(smem_u32(smem + kNormGOff), gamma + size_t(slice) * (kNormAttnGroupsPerSlice * 32),
           kNormAttnGammaBytes, barB);
}

// Attention NORM of CTA (tok, slice): the torch reduce of the full row z = x + residual (FP32 sums,
// the 64-lane torch_lane_sumsq order on warps 0..3, chunk A behind barA, chunk B behind barB), then
// two consumer threads per 32-group of the slice: the bf16 residual row z, y = (z x rs) x (1 +
// gamma) rounded to bf16, the group's MXFP8 exponent from the bf16 amax, E4M3 codes into the packed
// image (kXqAttnPk: words w0 w4 w1 w5 w2 w6 w3 w7 of the group, the scale as bf16 bits). Element
// for element the arithmetic of norm_quant_image_attn_staged<true, _, true>. warm: a pass over the
// same code on whatever the staging rows hold, without the barrier waits and with every global
// store predicated off, run while the CTA waits for its inputs so that the instruction stream of
// the real pass is in the SM's instruction caches (the pass costs the CTA about two microseconds of
// otherwise idle time).
__device__ __forceinline__ void norm_attn_publish(float eps, int tok, int slice, uint8_t *arena,
                                                  __nv_bfloat16 *__restrict__ residual_out,
                                                  uint8_t *smem, uint32_t barA, uint32_t barB,
                                                  int tid, int lane, int warp, bool warm = false) {
  static_assert(torch_reduce_bw(kQ, kH) == 64 && (kH / 4) % 64 == 0, "input norm reduce layout");
  float *red = reinterpret_cast<float *>(smem + kFoldOff);
  const __nv_bfloat16 *x_s = reinterpret_cast<const __nv_bfloat16 *>(smem + kNormXOff);
  const __nv_bfloat16 *r_s = reinterpret_cast<const __nv_bfloat16 *>(smem + kNormROff);
  if (warp < 4) {
    // lane vt of half h owns accumulators 2h, 2h + 1 of torch lane vt (elements 4 vec + 2h, + 1);
    // red[vt] = ((a0 + a1) + a2) + a3 is formed below.
    constexpr int kVpt = (kH / 4) / 64, kSplit = kVpt / 2;
    static_assert(64 * kSplit * 4 == kH / 2, "chunk A covers exactly the first half row");
    const int vt = tid & 63, h = tid >> 6;
    float s0 = 0.f, s1 = 0.f;
    const auto chain = [&](int i) {
      const int e = 4 * (vt + 64 * i) + 2 * h;
      norm_sumsq_pair(s0, s1, *reinterpret_cast<const uint32_t *>(x_s + e),
                      *reinterpret_cast<const uint32_t *>(r_s + e));
    };
    if (!warm)
      mbar_wait(barA, 0);
#pragma unroll 4
    for (int i = 0; i < kSplit; ++i)
      chain(i);
    if (!warm)
      mbar_wait(barB, 0);
#pragma unroll 4
    for (int i = kSplit; i < kVpt; ++i)
      chain(i);
    if (h == 0)
      red[vt] = __fadd_rn(s0, s1);
    else {
      red[64 + vt] = s0;
      red[128 + vt] = s1;
    }
  } else if (!warm) {
    mbar_wait(barA, 0);
    mbar_wait(barB, 0);
  }
  consumer_sync();
  static_assert(kFoldOff + 192 * 4 <= kPublishOff, "three 64-float red rows fit the fold region");
  const auto red_of = [&](int v) {
    return __fadd_rn(__fadd_rn(red[v], red[64 + v]), red[128 + v]);
  };
  const float rs =
      gemma_rs_mean(torch_tree_mean<kH>(__fadd_rn(red_of(lane), red_of(lane + 32)), lane), eps);
  if (tid < 2 * kNormAttnGroupsPerSlice) {
    // Two threads per group: thread pair (g, half) handles elements 16 half .. 16 half + 15 of
    // group g; the group's amax and the image words cross the pair with one shuffle each.
    const int half = tid & 1, g = slice * kNormAttnGroupsPerSlice + (tid >> 1);
    const uint4 *xv = reinterpret_cast<const uint4 *>(x_s + g * 32 + 16 * half);
    const uint4 *rv = reinterpret_cast<const uint4 *>(r_s + g * 32 + 16 * half);
    const uint4 *gv = reinterpret_cast<const uint4 *>(smem + kNormGOff + uint32_t(tid >> 1) * 64u +
                                                      uint32_t(half) * 32u);
    uint4 *ov =
        residual_out != nullptr && !warm
            ? reinterpret_cast<uint4 *>(residual_out + size_t(tok) * kH + g * 32 + 16 * half)
            : nullptr;
    uint32_t n[8];
    uint32_t amax_bf = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const uint4 a = xv[i], b = rv[i], gg = gv[i];
      const uint32_t aw[4] = {a.x, a.y, a.z, a.w}, bw[4] = {b.x, b.y, b.z, b.w},
                     gw[4] = {gg.x, gg.y, gg.z, gg.w};
      uint32_t ow[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float z0 = __fadd_rn(bf16_lo(aw[j]), bf16_lo(bw[j]));
        const float z1 = __fadd_rn(bf16_hi(aw[j]), bf16_hi(bw[j]));
        ow[j] = pack_bf16x2(z0, z1);
        const float w0 = __fadd_rn(1.f, bf16_lo(gw[j])), w1 = __fadd_rn(1.f, bf16_hi(gw[j]));
        const float y0 = __fmul_rn(__fmul_rn(z0, rs), w0);
        const float y1 = __fmul_rn(__fmul_rn(z1, rs), w1);
        const uint32_t nn = pack_bf16x2(y0, y1);
        n[4 * i + j] = nn;
        const uint32_t b0 = nn & 0x7fffu, b1 = (nn >> 16) & 0x7fffu;
        amax_bf = amax_bf > b0 ? amax_bf : b0;
        amax_bf = amax_bf > b1 ? amax_bf : b1;
      }
      if (ov != nullptr)
        ov[i] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    }
    const uint32_t other = __shfl_xor_sync(0xffffffffu, amax_bf, 1);
    amax_bf = amax_bf > other ? amax_bf : other;
    const int e = mx_exponent_bf16_bits(amax_bf);
    const float mul = mx_scale_mul(e);
    const uint32_t mask = qmx_payload_mask(e);
    uint32_t words[4]; // group words 4 half .. 4 half + 3
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint32_t p01 =
          e4m3x2_from_f32(__fmul_rn(bf16_lo(n[2 * k]), mul), __fmul_rn(bf16_hi(n[2 * k]), mul));
      const uint32_t p23 = e4m3x2_from_f32(__fmul_rn(bf16_lo(n[2 * k + 1]), mul),
                                           __fmul_rn(bf16_hi(n[2 * k + 1]), mul));
      words[k] = (p01 | (p23 << 16)) & mask;
    }
    // packed layout w0 w4 w1 w5 | w2 w6 w3 w7: half 0 stores the first 16 B (needs w4, w5), half 1
    // the second (w2, w3)
    const uint32_t sa = __shfl_xor_sync(0xffffffffu, half ? words[0] : words[2], 1);
    const uint32_t sb = __shfl_xor_sync(0xffffffffu, half ? words[1] : words[3], 1);
    const uint8_t sbyte = uint8_t(mx_scale_byte(e));
    if (!warm) {
      uint8_t *page = arena + arena::kXqAttnPk + size_t(g >> 5) * arena::kXqPkPage;
      uint4 *dst = reinterpret_cast<uint4 *>(page + tok * arena::kXqPkRow + (g & 31) * 32);
      dst[half] =
          half ? make_uint4(sa, words[2], sb, words[3]) : make_uint4(words[0], sa, words[1], sb);
      if (half == 0)
        reinterpret_cast<uint16_t *>(page + arena::kXqPkScaleOff)[(g & 31) * kQ + tok] =
            uint16_t(sbyte ? uint32_t(sbyte) << 7 : 0x40u);
    }
  }
  consumer_sync();
}

constexpr uint32_t kNormRedIdxOff = kFoldOff;
static_assert(kNormRedIdxOff + 65 * 4 <= kPublishOff, "the NORM red row fits the fold region");

__device__ __forceinline__ float norm_stat_chain(const __nv_bfloat16 *x_s, int ltid, uint32_t barA,
                                                 uint32_t barB) {
  constexpr int kVpt = (kH / 4) / 64;
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
  mbar_wait(barA, 0);
  mbar_wait(barB, 0);
#pragma unroll
  for (int i = 0; i < kVpt; ++i) {
    const uint2 x = *reinterpret_cast<const uint2 *>(x_s + 4 * (ltid + 64 * i));
    norm_sumsq_pair_x(a0, a1, x.x);
    norm_sumsq_pair_x(a2, a3, x.y);
  }
  return __fadd_rn(__fadd_rn(__fadd_rn(a0, a1), a2), a3);
}

__device__ __forceinline__ void norm_apply_store(float z0, float z1, float z2, float z3, float w0,
                                                 float w1, float w2, float w3, float rs, int tok,
                                                 int g, int q, int qlane, uint8_t *arena) {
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
  *reinterpret_cast<uint32_t *>(arena + arena::kXqAttn + size_t(tok) * kH + g * 32 + q) = word;
  if (qlane == 0)
    arena[arena::kXqAttnScales + size_t(g) * kQ + tok] = sbyte;
}

__device__ __forceinline__ void norm_quant_lookahead_a0_phase1(float eps, int tok, int slice,
                                                               uint8_t *arena, uint8_t *smem,
                                                               uint32_t barA, uint32_t barB,
                                                               int tid, int lane, int warp) {
  static_assert(torch_reduce_bw(kQ, kH) == 64 && (kH / 4) % 64 == 0, "input norm reduce layout");
  float *red_i = reinterpret_cast<float *>(smem + kNormRedIdxOff);
  const __nv_bfloat16 *xi_s = reinterpret_cast<const __nv_bfloat16 *>(smem + kNormXIdxOff);
  const bool active = tid < kNormGroupsPerSlice * 8;
  const int local_g = tid >> 3, qlane = tid & 7, q = 4 * qlane;
  const int g = slice * kNormGroupsPerSlice + local_g;
  float z0, z1, z2, z3, w0, w1, w2, w3;
  const auto prep_idx = [&]() {
    const uint2 a = *reinterpret_cast<const uint2 *>(xi_s + g * 32 + q);
    z0 = bf16_lo(a.x);
    z1 = bf16_hi(a.x);
    z2 = bf16_lo(a.y);
    z3 = bf16_hi(a.y);
    const uint2 gg =
        *reinterpret_cast<const uint2 *>(smem + kNormGOff + (uint32_t(local_g) * 32 + q) * 2);
    w0 = __fadd_rn(1.f, bf16_lo(gg.x));
    w1 = __fadd_rn(1.f, bf16_hi(gg.x));
    w2 = __fadd_rn(1.f, bf16_lo(gg.y));
    w3 = __fadd_rn(1.f, bf16_hi(gg.y));
  };
  if (warp < 2) {
    red_i[tid] = norm_stat_chain(xi_s, tid, barA, barB);
  } else if (active) {
    mbar_wait(barA, 0);
    mbar_wait(barB, 0);
    prep_idx();
  }
  consumer_sync();
  if (warp == 0) {
    const float mean = torch_tree_mean<kH>(__fadd_rn(red_i[lane], red_i[lane + 32]), lane);
    if (lane == 0)
      red_i[64] = gemma_rs_mean(mean, eps);
  }
  consumer_sync();
  if (active) {
    if (warp < 2)
      prep_idx();
    norm_apply_store(z0, z1, z2, z3, w0, w1, w2, w3, red_i[64], tok, g, q, qlane, arena);
  }
  consumer_sync();
}

// Lookahead NORM phase 2 (after the index image's kCntXqReady release): the X row slice
// (x + residual) of the staged rows.
__device__ __forceinline__ void
norm_quant_lookahead_a0_phase2(int tok, int slice, __nv_bfloat16 *__restrict__ residual_out,
                               uint8_t *smem, int tid) {
  const __nv_bfloat16 *x_s = reinterpret_cast<const __nv_bfloat16 *>(smem + kNormXOff);
  const __nv_bfloat16 *r_s = reinterpret_cast<const __nv_bfloat16 *>(smem + kNormROff);
  if (tid < kNormGroupsPerSlice * 8) {
    const int local_g = tid >> 3, q = 4 * (tid & 7);
    const int g = slice * kNormGroupsPerSlice + local_g;
    const uint2 a = *reinterpret_cast<const uint2 *>(x_s + g * 32 + q);
    const uint2 b = *reinterpret_cast<const uint2 *>(r_s + g * 32 + q);
    const float z0 = __fadd_rn(bf16_lo(a.x), bf16_lo(b.x));
    const float z1 = __fadd_rn(bf16_hi(a.x), bf16_hi(b.x));
    const float z2 = __fadd_rn(bf16_lo(a.y), bf16_lo(b.y));
    const float z3 = __fadd_rn(bf16_hi(a.y), bf16_hi(b.y));
    *reinterpret_cast<uint2 *>(residual_out + size_t(tok) * kH + g * 32 + q) =
        make_uint2(pack_bf16x2(z0, z1), pack_bf16x2(z2, z3));
  }
  consumer_sync();
}

constexpr uint32_t kIdxNormGammaBytes = uint32_t(kH) * 2;
constexpr uint32_t kIdxNormStageBytes = kNormGOff + kIdxNormGammaBytes;
static_assert(kIdxNormStageBytes <= kFoldOff, "indexer NORM staged rows fit below the red scratch");

__device__ __forceinline__ void
idx_norm_quant_publish_staged(float eps, int tok, uint8_t *arena,
                              __nv_bfloat16 *__restrict__ residual_out, uint8_t *smem,
                              uint32_t barA, uint32_t barB, int tid, int lane, int warp) {
  static_assert(torch_reduce_bw(kQ, kH) == 64 && (kH / 4) % 64 == 0, "input norm reduce layout");
  float *red = reinterpret_cast<float *>(smem + kFoldOff);
  const __nv_bfloat16 *x_s = reinterpret_cast<const __nv_bfloat16 *>(smem + kNormXOff);
  const __nv_bfloat16 *r_s = reinterpret_cast<const __nv_bfloat16 *>(smem + kNormROff);
  const bool active = tid < kG;
  const int g = tid;
  float z[32];
  const auto prep = [&]() {
    const uint4 *xv = reinterpret_cast<const uint4 *>(x_s + g * 32);
    const uint4 *rv = reinterpret_cast<const uint4 *>(r_s + g * 32);
    uint4 *ov = reinterpret_cast<uint4 *>(residual_out + size_t(tok) * kH + g * 32);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint4 a = xv[i], b = rv[i];
      const uint32_t aw[4] = {a.x, a.y, a.z, a.w}, bw[4] = {b.x, b.y, b.z, b.w};
      uint32_t ow[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float z0 = __fadd_rn(bf16_lo(aw[j]), bf16_lo(bw[j]));
        const float z1 = __fadd_rn(bf16_hi(aw[j]), bf16_hi(bw[j]));
        z[i * 8 + 2 * j] = z0;
        z[i * 8 + 2 * j + 1] = z1;
        ow[j] = pack_bf16x2(z0, z1);
      }
      ov[i] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    }
  };
  if (warp < 2) {

    const ZSqBf16Add q4{x_s, r_s};
    constexpr int kVpt = (kH / 4) / 64, kSplit = kVpt / 2;
    static_assert(64 * kSplit * 4 == kH / 2, "chunk A covers exactly the first half row");
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    mbar_wait(barA, 0);
#pragma unroll
    for (int i = 0; i < kSplit; ++i) {
      const float4 v = q4(tid + 64 * i);
      a0 = __fadd_rn(a0, v.x);
      a1 = __fadd_rn(a1, v.y);
      a2 = __fadd_rn(a2, v.z);
      a3 = __fadd_rn(a3, v.w);
    }
    mbar_wait(barB, 0);
#pragma unroll
    for (int i = kSplit; i < kVpt; ++i) {
      const float4 v = q4(tid + 64 * i);
      a0 = __fadd_rn(a0, v.x);
      a1 = __fadd_rn(a1, v.y);
      a2 = __fadd_rn(a2, v.z);
      a3 = __fadd_rn(a3, v.w);
    }
    red[tid] = __fadd_rn(__fadd_rn(__fadd_rn(a0, a1), a2), a3);
  } else if (active) {
    mbar_wait(barA, 0);
    mbar_wait(barB, 0);
    prep();
  }
  consumer_sync();
  if (warp == 0) {
    const float mean = torch_tree_mean<kH>(__fadd_rn(red[lane], red[lane + 32]), lane);
    if (lane == 0)
      red[64] = gemma_rs_mean(mean, eps);
  }
  consumer_sync();
  const float rs = red[64];
  if (active) {
    if (warp < 2)
      prep();
    const uint4 *gg = reinterpret_cast<const uint4 *>(
        reinterpret_cast<const __nv_bfloat16 *>(smem + kNormGOff) + g * 32);
    float n[32];
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint4 a = gg[i];
      const uint32_t aw[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        n[i * 8 + 2 * j] = gemma_apply(z[i * 8 + 2 * j], rs, bf16_lo(aw[j]));
        n[i * 8 + 2 * j + 1] = gemma_apply(z[i * 8 + 2 * j + 1], rs, bf16_hi(aw[j]));
        amax = fmaxf(amax, fmaxf(fabsf(n[i * 8 + 2 * j]), fabsf(n[i * 8 + 2 * j + 1])));
      }
    }
    const int e = mx_exponent(amax);
    const float mul = mx_scale_mul(e);
    const uint32_t pmask = qmx_payload_mask(e);
    uint32_t words[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const uint32_t p01 = e4m3x2_from_f32(__fmul_rn(n[4 * j], mul), __fmul_rn(n[4 * j + 1], mul));
      const uint32_t p23 =
          e4m3x2_from_f32(__fmul_rn(n[4 * j + 2], mul), __fmul_rn(n[4 * j + 3], mul));
      words[j] = (p01 | (p23 << 16)) & pmask;
    }
    uint4 *dst = reinterpret_cast<uint4 *>(arena + arena::kXqAttn + size_t(tok) * kH + g * 32);
    dst[0] = make_uint4(words[0], words[1], words[2], words[3]);
    dst[1] = make_uint4(words[4], words[5], words[6], words[7]);
    arena[arena::kXqAttnScales + size_t(g) * kQ + tok] = uint8_t(mx_scale_byte(e));
  }
  consumer_sync();
}

__device__ __forceinline__ void stage_xq(const uint8_t *arena, uint8_t *smem, int tid) {
  const uint4 *src = reinterpret_cast<const uint4 *>(arena + arena::kXqAttn);
  constexpr int kVecPerRow = kH / 16;
  for (int i = tid; i < kQ * kVecPerRow; i += kConsumerThreads) {
    const int t = i / kVecPerRow, v = i - t * kVecPerRow;
    *reinterpret_cast<uint4 *>(smem + kActOff + size_t(t) * kActStride + v * 16) = src[i];
  }
  const uint4 *ssrc = reinterpret_cast<const uint4 *>(arena + arena::kXqAttnScales);
  for (int i = tid; i < kG * kQ / 16; i += kConsumerThreads)
    reinterpret_cast<uint4 *>(smem + kActScaleOff)[i] = ssrc[i];
  consumer_sync();
}

} // namespace proj
} // namespace m3ia
