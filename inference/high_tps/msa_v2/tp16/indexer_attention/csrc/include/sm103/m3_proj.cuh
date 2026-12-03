// Shared OP bodies for the first phase of the Indexer and Attention kernels:
//   NORM: residual add + Gemma norm + portable MXFP8 quantization of the 8 hidden rows (recomputed
//   per CTA); PROJ: 32-row x 7168-K MXFP8 GEMV over 7 ring pages, split-K across 8 warps, ordered
//   fold, BF16 publish
// Consumer warps only (256 threads). Scratch layout (bytes from the op scratch base):
//   [0, 57472)        act e4m3 [8 tok][7184]           (row stride 7168+16)
//   [57472, 59264)    act scales u8 [224 group][8 tok]
//   [59264, 59392)    f32 misc (unused)
//   [59392, 67584)    f32 fold [8 warp][8 tok][32 rows]
//   [67584, 68096)    bf16 publish [8 tok][32]
#pragma once
#include "m3_mma.cuh"
#include "m3_quant.cuh"
#include "m3_ring.cuh"

namespace m3 {
namespace proj {

constexpr uint32_t kActStride = kH + 16; // 7184 B
constexpr uint32_t kActOff = 0;
constexpr uint32_t kActScaleOff = kQ * kActStride;                                     // 57472
constexpr uint32_t kRedOff = kActScaleOff + kG * kQ;                                   // 59264
constexpr uint32_t kFoldOff = kRedOff + 128;                                           // 59392
constexpr uint32_t kPublishOff = kFoldOff + kConsumerWarps * kQ * kProjRowsPerCta * 4; // 67584
constexpr uint32_t kScratchBytes = kPublishOff + kQ * kProjRowsPerCta * 2;             // 68096
static_assert(kScratchBytes <= kOpScratchBytes, "proj scratch fits");

// ---- Input norm of the indexer NORM OP (unsliced form).
// ------------------------------------------------------------ The indexer keeps this form; the
// sliced, bulk-copy-staged attention form follows below.
template <class Q4>
__device__ __forceinline__ float torch_rs_input_cta(Q4 q4, float eps, float *red, int tid, int lane,
                                                    int warp) {
  static_assert(torch_reduce_bw(kQ, kH) == 64, "input norm reduce layout");
  if (tid < 64)
    red[tid] = torch_lane_sumsq<kH, 64>(q4, tid);
  consumer_sync();
  if (warp == 0) {
    const float mean = torch_tree_mean<kH>(__fadd_rn(red[lane], red[lane + 32]), lane);
    if (lane == 0)
      red[64] = gemma_rs_mean(mean, eps);
  }
  consumer_sync();
  return red[64];
}

// ---- input-norm preparation for one token, preserving torch's exact 64-lane statistic order.
// ------------------- Warps 0..1 run the fixed statistic chains while warps 2..7 concurrently
// materialize the unrounded residual sum, publish B(x+r), and place z in a bank-friendly transposed
// scratch layout.  The +1 group pitch makes both the strided four-value staging stores and the
// later group-parallel loads conflict-free.  Two consumer barriers, as before: the first joins the
// statistic/staging work and the second publishes rs.
constexpr int kNormSlices = 8;
constexpr int kNormGroupsPerSlice = kG / kNormSlices;
static_assert(kNormGroupsPerSlice * kNormSlices == kG, "NORM groups divide evenly across slices");
constexpr int kNormZPitch = kNormGroupsPerSlice + 1;
constexpr int kNormZFloats = 32 * kNormZPitch;
static_assert(kNormZFloats * int(sizeof(float)) <= int(kFoldOff),
              "norm z scratch fits before fold");

__device__ __forceinline__ float torch_rs_input_stage(const __nv_bfloat16 *__restrict__ x,
                                                      const __nv_bfloat16 *__restrict__ residual,
                                                      __nv_bfloat16 *__restrict__ residual_out,
                                                      float eps, float *z_s, float *red, int slice,
                                                      int tid, int lane, int warp) {
  static_assert(torch_reduce_bw(kQ, kH) == 64, "input norm reduce layout");
  if (warp < 2) {
    red[tid] = torch_lane_sumsq<kH, 64>(ZSqBf16Add{x, residual}, tid);
  } else {
    constexpr int kStagers = kConsumerThreads - 64;
    const int stid = tid - 64;
    const uint2 *xv = reinterpret_cast<const uint2 *>(x);
    const uint2 *rv = reinterpret_cast<const uint2 *>(residual);
    uint2 *ov = reinterpret_cast<uint2 *>(residual_out);
    // Every slice stages and publishes its disjoint 28-group / 896-element segment, balancing the
    // residual work.
    constexpr int kVecsPerSlice = kNormGroupsPerSlice * 8;
    const int vec0 = slice * kVecsPerSlice;
    for (int local_vec = stid; local_vec < kVecsPerSlice; local_vec += kStagers) {
      const int vec = vec0 + local_vec;
      const uint2 a = xv[vec], b = rv[vec];
      const float z0 = __fadd_rn(bf16_lo(a.x), bf16_lo(b.x));
      const float z1 = __fadd_rn(bf16_hi(a.x), bf16_hi(b.x));
      const float z2 = __fadd_rn(bf16_lo(a.y), bf16_lo(b.y));
      const float z3 = __fadd_rn(bf16_hi(a.y), bf16_hi(b.y));
      const int within = (4 * local_vec) & 31;
      const int group = local_vec >> 3;
      z_s[(within + 0) * kNormZPitch + group] = z0;
      z_s[(within + 1) * kNormZPitch + group] = z1;
      z_s[(within + 2) * kNormZPitch + group] = z2;
      z_s[(within + 3) * kNormZPitch + group] = z3;
      ov[vec] = make_uint2(pack_bf16x2(z0, z1), pack_bf16x2(z2, z3));
    }
  }
  consumer_sync();
  if (warp == 0) {
    const float mean = torch_tree_mean<kH>(__fadd_rn(red[lane], red[lane + 32]), lane);
    if (lane == 0)
      red[64] = gemma_rs_mean(mean, eps);
  }
  consumer_sync();
  return red[64];
}

// Qmx exponent from a finite, non-negative BF16 amax.  448 = 1.75 * 2^8, so a normal value's
// covering exponent is unbiased_exp - 8, plus one exactly when its significand is greater
// than 1.75.  Subnormal BF16 values clamp to the minimum exponent -127.  This is
// bit-identical to mx_exponent for BF16 inputs.
__device__ __forceinline__ int mx_exponent_bf16_bits(uint32_t b) {
  const int be = int((b >> 7) & 0xffu);
  if (be == 0)
    return -127;
  int e = (be - 127) - 8 + int((b & 0x7fu) > 0x60u);
  return e < -127 ? -127 : (e > 127 ? 127 : e);
}

// ---- Sliced NORM form: eight CTAs per token duplicate the exact statistic and own 28 Qmx groups
// each.  Within a CTA, eight lanes cooperate on each group (four values/lane), cutting the serial
// apply/amax/encode path by 8x.  Each slice publishes its disjoint residual segment.  The 64 CTAs
// each release-arrive kCntXqReady once.
__device__ __forceinline__ void norm_quant_publish_attn(const __nv_bfloat16 *__restrict__ x,
                                                        const __nv_bfloat16 *__restrict__ residual,
                                                        const __nv_bfloat16 *__restrict__ gamma,
                                                        float eps, int tok, uint8_t *arena,
                                                        __nv_bfloat16 *__restrict__ residual_out,
                                                        uint8_t *smem, int slice, int tid, int lane,
                                                        int warp) {
  float *z_s = reinterpret_cast<float *>(smem);
  float *red =
      reinterpret_cast<float *>(smem + kFoldOff); // 65 floats (fold region is unused by NORM CTAs)
  const size_t row = size_t(tok) * kH;
  // Statistics remain byte-for-byte ordered; per-slice staging overlaps their serial chains.
  const float rs = torch_rs_input_stage(x + row, residual + row, residual_out + row, eps, z_s, red,
                                        slice, tid, lane, warp);
  const bool active = tid < kNormGroupsPerSlice * 8;
  if (active) {
    const int local_g = tid >> 3, qlane = tid & 7;
    const int g = slice * kNormGroupsPerSlice + local_g;
    const int q = 4 * qlane;
    const uint2 gg = *reinterpret_cast<const uint2 *>(gamma + g * 32 + q);
    const float y0 = __fmul_rn(__fmul_rn(z_s[(q + 0) * kNormZPitch + local_g], rs),
                               __fadd_rn(1.f, bf16_lo(gg.x)));
    const float y1 = __fmul_rn(__fmul_rn(z_s[(q + 1) * kNormZPitch + local_g], rs),
                               __fadd_rn(1.f, bf16_hi(gg.x)));
    const float y2 = __fmul_rn(__fmul_rn(z_s[(q + 2) * kNormZPitch + local_g], rs),
                               __fadd_rn(1.f, bf16_lo(gg.y)));
    const float y3 = __fmul_rn(__fmul_rn(z_s[(q + 3) * kNormZPitch + local_g], rs),
                               __fadd_rn(1.f, bf16_hi(gg.y)));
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
    *reinterpret_cast<uint32_t *>(arena + arena::kXqAttn + size_t(tok) * kH + g * 32 + q) =
        (p01 | (p23 << 16)) & qmx_payload_mask(e);
    if (qlane == 0)
      arena[arena::kXqAttnScales + size_t(g) * kQ + tok] = uint8_t(mx_scale_byte(e));
  }
  consumer_sync();
}

// ---- TMA-staged NORM form (attention kernel only).
// ------------------------------------------------------------------- Thread 0 of every NORM CTA
// issues three bulk copies at kernel entry (x row 14336 B -> kNormXOff, residual row 14336 B ->
// kNormROff, the slice's 28-group gamma segment 1792 B -> kNormGOff), completing on one smem
// mbarrier. The statistics warps 0..1 then run the identical torch-order 64-lane chain on the
// staged bytes (bit-equal BF16 inputs -> the same RN sums), while warps 2..6 publish their residual
// segment and pre-load gamma before rs is known.  The apply/quantize math is byte-for-byte the
// sliced form above; only the operand transport changed.
constexpr uint32_t kNormXOff = 0;
constexpr uint32_t kNormROff = uint32_t(kH) * 2;                             // 14336
constexpr uint32_t kNormGOff = uint32_t(kH) * 4;                             // 28672
constexpr uint32_t kNormGammaBytes = uint32_t(kNormGroupsPerSlice) * 32 * 2; // 1792
constexpr uint32_t kNormStageBytes = kNormGOff + kNormGammaBytes;            // 30464
static_assert(kNormStageBytes <= kFoldOff, "NORM staged rows fit below the red scratch");

// Two-chunk issue: barrier A covers the first half of both rows (torch-lane iterations 0..13),
// barrier B the second half plus gamma, so the statistic chain starts while the tail is still in
// flight.
constexpr uint32_t kNormHalfBytes = uint32_t(kH); // half a BF16 row: (kH / 2) * 2 bytes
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
// Indexer lookahead form (rank-0 NORM CTAs with idx_lookahead != 0): the staged rows above plus the
// indexer input carrier x_idx (the complete BF16 row of the token) at kNormXIdxOff. Its bytes join
// barrier B's expected transaction count, so the two-barrier protocol of the NORM CTA is unchanged
// (A: the first halves of x / residual; B: their second halves, the gamma slice and the whole x_idx
// row). The norm of that image is Norm(FP32(x_idx), gamma) with no residual add.
constexpr uint32_t kNormXIdxOff = kNormStageBytes;                             // 30464
constexpr uint32_t kNormLookaheadStageBytes = kNormXIdxOff + uint32_t(kH) * 2; // 44800
static_assert(kNormLookaheadStageBytes <= kFoldOff,
              "NORM staged rows plus the x_idx row fit below the red scratch");
__device__ __forceinline__ void norm_stage_issue_lookahead(
    const __nv_bfloat16 *__restrict__ x, const __nv_bfloat16 *__restrict__ residual,
    const __nv_bfloat16 *__restrict__ x_idx, const __nv_bfloat16 *__restrict__ gamma, int tok,
    int slice, uint8_t *smem, uint32_t barA, uint32_t barB) {
  const __nv_bfloat16 *xr = x + size_t(tok) * kH;
  const __nv_bfloat16 *rr = residual + size_t(tok) * kH;
  const __nv_bfloat16 *ir = x_idx + size_t(tok) * kH;
  mbar_arrive_expect_tx(barA, 2 * kNormHalfBytes);
  bulk_g2s(smem_u32(smem + kNormXOff), xr, kNormHalfBytes, barA);
  bulk_g2s(smem_u32(smem + kNormROff), rr, kNormHalfBytes, barA);
  mbar_arrive_expect_tx(barB, 4 * kNormHalfBytes + kNormGammaBytes);
  bulk_g2s(smem_u32(smem + kNormXOff + kNormHalfBytes), xr + kH / 2, kNormHalfBytes, barB);
  bulk_g2s(smem_u32(smem + kNormROff + kNormHalfBytes), rr + kH / 2, kNormHalfBytes, barB);
  bulk_g2s(smem_u32(smem + kNormGOff), gamma + size_t(slice) * (kNormGroupsPerSlice * 32),
           kNormGammaBytes, barB);
  bulk_g2s(smem_u32(smem + kNormXIdxOff), ir, 2 * kNormHalfBytes, barB);
}

// Two independent torch-order sum-of-squares chains. Keep residual addition,
// squaring and accumulation as separate RN operations; there is no FMA or FTZ.
// The BF16 words are decoded exactly before pairing, including subnormals.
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
// The same two chains without a residual add (the indexer image z = FP32(x_idx): exact widening,
// then the RN square).
__device__ __forceinline__ void norm_sumsq_pair_x(float &s0, float &s1, uint32_t x) {
  const float x0 = bf16_lo(x), x1 = bf16_hi(x);
  s0 = __fadd_rn(s0, __fmul_rn(x0, x0));
  s1 = __fadd_rn(s1, __fmul_rn(x1, x1));
}

// One NORM image of this (token, slice) on the staged rows.
//   kResidualAdd = true : z = RN(FP32(x) + FP32(residual)) from the rows at `x_off` (= kNormXOff)
//   and kNormROff: the shared image
//                         of the attention path;
//   kResidualAdd = false: z = FP32(x) from the row at `x_off` alone (the indexer image
//   Norm(FP32(x_idx), gamma)); residual_out
//                         must be nullptr.
// Every public pointer is optional (nullptr = not written): `arena` (the arena::kXqAttn operand of
// the projections, with the group-major scale table), `residual_out`, the public xq pair (`xq_out`,
// `xq_scales_out`; token-major scales) and a second public copy of the same bytes (`xq2_out`,
// `xq2_scales_out`: the indexer operand output when the index projections consume the shared
// image). All public bytes come from the same register image. A second image of the same CTA may
// wait the two barriers again: a wait on an already completed phase returns at once.
template <bool kResidualAdd>
__device__ __forceinline__ void
norm_quant_image_attn_staged(float eps, int tok, int slice, uint8_t *arena,
                             __nv_bfloat16 *__restrict__ residual_out, uint8_t *__restrict__ xq_out,
                             uint8_t *__restrict__ xq_scales_out, uint8_t *__restrict__ xq2_out,
                             uint8_t *__restrict__ xq2_scales_out, uint8_t *smem, uint32_t x_off,
                             uint32_t barA, uint32_t barB, int tid, int lane, int warp) {
  static_assert(torch_reduce_bw(kQ, kH) == 64 && (kH / 4) % 64 == 0, "input norm reduce layout");
  float *red =
      reinterpret_cast<float *>(smem + kFoldOff); // 65 floats, disjoint from the staged rows
  const __nv_bfloat16 *x_s = reinterpret_cast<const __nv_bfloat16 *>(smem + x_off);
  const __nv_bfloat16 *r_s = reinterpret_cast<const __nv_bfloat16 *>(smem + kNormROff);
  const bool active = tid < kNormGroupsPerSlice * 8; // 224 apply lanes (warps 0..6)
  const int local_g = tid >> 3, qlane = tid & 7, q = 4 * qlane;
  const int g = slice * kNormGroupsPerSlice + local_g;
  float z0, z1, z2, z3, w0, w1, w2, w3;
  const auto prep =
      [&]() { // z = RN(x + r) (identical RN adds) or z = FP32(x), residual publish, gamma weights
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
          z3 = bf16_hi(a.y); // exact widening, no residual add
        }
        if (residual_out != nullptr)
          *reinterpret_cast<uint2 *>(residual_out + size_t(tok) * kH + g * 32 + q) =
              make_uint2(pack_bf16x2(z0, z1), pack_bf16x2(z2, z3));
        const uint2 gg =
            *reinterpret_cast<const uint2 *>(smem + kNormGOff + (uint32_t(local_g) * 32 + q) * 2);
        w0 = __fadd_rn(1.f, bf16_lo(gg.x));
        w1 = __fadd_rn(1.f, bf16_hi(gg.x));
        w2 = __fadd_rn(1.f, bf16_lo(gg.y));
        w3 = __fadd_rn(1.f, bf16_hi(gg.y));
      };
  if (warp < 2) {
    // torch_lane_sumsq<kH, 64> split at iteration 14 (elements [0, 3584) live in chunk A): the
    // accumulator set, add order and final combine are identical, so the sums stay bit-exact.
    constexpr int kVpt = (kH / 4) / 64, kSplit = kVpt / 2;
    static_assert(64 * kSplit * 4 == kH / 2, "chunk A covers exactly the first half row");
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    mbar_wait(barA, 0);
#pragma unroll
    for (int i = 0; i < kSplit; ++i) {
      const int vec = tid + 64 * i;
      const uint2 x = *reinterpret_cast<const uint2 *>(x_s + 4 * vec);
      if constexpr (kResidualAdd) {
        const uint2 r = *reinterpret_cast<const uint2 *>(r_s + 4 * vec);
        norm_sumsq_pair(a0, a1, x.x, r.x);
        norm_sumsq_pair(a2, a3, x.y, r.y);
      } else {
        norm_sumsq_pair_x(a0, a1, x.x);
        norm_sumsq_pair_x(a2, a3, x.y);
      }
    }
    mbar_wait(barB, 0);
#pragma unroll
    for (int i = kSplit; i < kVpt; ++i) {
      const int vec = tid + 64 * i;
      const uint2 x = *reinterpret_cast<const uint2 *>(x_s + 4 * vec);
      if constexpr (kResidualAdd) {
        const uint2 r = *reinterpret_cast<const uint2 *>(r_s + 4 * vec);
        norm_sumsq_pair(a0, a1, x.x, r.x);
        norm_sumsq_pair(a2, a3, x.y, r.y);
      } else {
        norm_sumsq_pair_x(a0, a1, x.x);
        norm_sumsq_pair_x(a2, a3, x.y);
      }
    }
    red[tid] = __fadd_rn(__fadd_rn(__fadd_rn(a0, a1), a2), a3);
  } else if (active) {
    mbar_wait(barA, 0);
    mbar_wait(barB, 0);
    prep(); // overlaps the statistic chain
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
      prep(); // the statistics warps' own apply segment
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
    if (arena != nullptr) { // the projection operand (group-major scale table)
      *reinterpret_cast<uint32_t *>(arena + arena::kXqAttn + size_t(tok) * kH + g * 32 + q) = word;
      if (qlane == 0)
        arena[arena::kXqAttnScales + size_t(g) * kQ + tok] = sbyte;
    }
    if (xq_out != nullptr) { // public outputs (same bytes; token-major scale table)
      *reinterpret_cast<uint32_t *>(xq_out + size_t(tok) * kH + g * 32 + q) = word;
      if (qlane == 0)
        xq_scales_out[size_t(tok) * kG + g] = sbyte;
    }
    if (xq2_out != nullptr) {
      *reinterpret_cast<uint32_t *>(xq2_out + size_t(tok) * kH + g * 32 + q) = word;
      if (qlane == 0)
        xq2_scales_out[size_t(tok) * kG + g] = sbyte;
    }
  }
  consumer_sync();
}

// The shared-image form with the arena operand, the residual publish and the optional public xq
// pair (`xq_out` / `xq_scales_out`, nullable, uniform): written with the same bytes as the arena
// publish; the scale table is token-major there
// ([8][224]) and group-major in the arena. The attention kernel's NORM CTAs use this form
// unchanged.
__device__ __forceinline__ void norm_quant_publish_attn_staged(
    float eps, int tok, int slice, uint8_t *arena, __nv_bfloat16 *__restrict__ residual_out,
    uint8_t *__restrict__ xq_out, uint8_t *__restrict__ xq_scales_out, uint8_t *smem, uint32_t barA,
    uint32_t barB, int tid, int lane, int warp) {
  norm_quant_image_attn_staged<true>(eps, tok, slice, arena, residual_out, xq_out, xq_scales_out,
                                     nullptr, nullptr, smem, kNormXOff, barA, barB, tid, lane,
                                     warp);
}

// ---- TMA-staged NORM form (indexer kernel): one CTA per token stages its x/residual rows and the
// full gamma row with entry-issued bulk copies, then runs the byte-identical torch-order statistic
// and apply/quantize math of norm_quant_publish below on the staged bytes. Only the operand
// transport changes: the statistic chain is the staged split of the attention NORM (bit-equal BF16
// inputs -> the same RN sums), and the 224 apply threads keep the original per-group element order,
// amax chain, Qmx exponent and store layout.
constexpr uint32_t kIdxNormGammaBytes = uint32_t(kH) * 2;               // 14336 (full row)
constexpr uint32_t kIdxNormStageBytes = kNormGOff + kIdxNormGammaBytes; // 43008
static_assert(kIdxNormStageBytes <= kFoldOff, "indexer NORM staged rows fit below the red scratch");

__device__ __forceinline__ void idx_norm_stage_issue(const __nv_bfloat16 *__restrict__ x,
                                                     const __nv_bfloat16 *__restrict__ residual,
                                                     const __nv_bfloat16 *__restrict__ gamma,
                                                     int tok, uint8_t *smem, uint32_t barA,
                                                     uint32_t barB) {
  const __nv_bfloat16 *xr = x + size_t(tok) * kH;
  const __nv_bfloat16 *rr = residual + size_t(tok) * kH;
  mbar_arrive_expect_tx(barA, 2 * kNormHalfBytes);
  bulk_g2s(smem_u32(smem + kNormXOff), xr, kNormHalfBytes, barA);
  bulk_g2s(smem_u32(smem + kNormROff), rr, kNormHalfBytes, barA);
  mbar_arrive_expect_tx(barB, 2 * kNormHalfBytes + kIdxNormGammaBytes);
  bulk_g2s(smem_u32(smem + kNormXOff + kNormHalfBytes), xr + kH / 2, kNormHalfBytes, barB);
  bulk_g2s(smem_u32(smem + kNormROff + kNormHalfBytes), rr + kH / 2, kNormHalfBytes, barB);
  bulk_g2s(smem_u32(smem + kNormGOff), gamma, kIdxNormGammaBytes, barB);
}

__device__ __forceinline__ void
idx_norm_quant_publish_staged(float eps, int tok, uint8_t *arena,
                              __nv_bfloat16 *__restrict__ residual_out, uint8_t *smem,
                              uint32_t barA, uint32_t barB, int tid, int lane, int warp) {
  static_assert(torch_reduce_bw(kQ, kH) == 64 && (kH / 4) % 64 == 0, "input norm reduce layout");
  float *red =
      reinterpret_cast<float *>(smem + kFoldOff); // 65 floats, disjoint from the staged rows
  const __nv_bfloat16 *x_s = reinterpret_cast<const __nv_bfloat16 *>(smem + kNormXOff);
  const __nv_bfloat16 *r_s = reinterpret_cast<const __nv_bfloat16 *>(smem + kNormROff);
  const bool active = tid < kG;
  const int g = tid;
  float z[32];
  const auto prep =
      [&]() { // z = RN(x + r) (identical RN adds) and the residual publish, from staged bytes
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
    // torch_lane_sumsq<kH, 64> split at iteration 14 (elements [0, 3584) live in chunk A): the
    // accumulator set, add order and final combine are identical, so the sums stay bit-exact.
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
    prep(); // overlaps the statistic chain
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
      prep(); // the statistics warps' own apply group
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
    const uint32_t pmask = qmx_payload_mask(e); // Qmx: zero group -> all-zero payload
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

// Indexer NORM path, separate from the attention NORM forms.
__device__ __forceinline__ void norm_quant_publish(const __nv_bfloat16 *__restrict__ x,
                                                   const __nv_bfloat16 *__restrict__ residual,
                                                   const __nv_bfloat16 *__restrict__ gamma,
                                                   float eps, int tok, uint8_t *arena,
                                                   __nv_bfloat16 *__restrict__ residual_out,
                                                   uint8_t *smem, int tid, int lane, int warp) {
  float *red =
      reinterpret_cast<float *>(smem + kFoldOff); // 65 floats (fold region is unused by NORM CTAs)
  const bool active = tid < kG;
  const int g = tid;
  float z[32];
  if (active) {
    const uint4 *xv = reinterpret_cast<const uint4 *>(x + size_t(tok) * kH + g * 32);
    const uint4 *rv = reinterpret_cast<const uint4 *>(residual + size_t(tok) * kH + g * 32);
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
  }
  const float rs = torch_rs_input_cta(ZSqBf16Add{x + size_t(tok) * kH, residual + size_t(tok) * kH},
                                      eps, red, tid, lane, warp);
  if (active) {
    const uint4 *gg = reinterpret_cast<const uint4 *>(gamma + g * 32);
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
    const uint32_t pmask = qmx_payload_mask(e); // Qmx: zero group -> all-zero payload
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

// PROJ CTA: stage the published xq (e4m3 [8][7168] -> smem [8][7184]) and scales ([224][8] as is)
// after kCntXqReady.
__device__ __forceinline__ void stage_xq(const uint8_t *arena, uint8_t *smem, int tid) {
  const uint4 *src = reinterpret_cast<const uint4 *>(arena + arena::kXqAttn);
  constexpr int kVecPerRow = kH / 16; // 448
  for (int i = tid; i < kQ * kVecPerRow; i += kConsumerThreads) {
    const int t = i / kVecPerRow, v = i - t * kVecPerRow;
    *reinterpret_cast<uint4 *>(smem + kActOff + size_t(t) * kActStride + v * 16) = src[i];
  }
  const uint4 *ssrc = reinterpret_cast<const uint4 *>(arena + arena::kXqAttnScales);
  for (int i = tid; i < kG * kQ / 16; i += kConsumerThreads)
    reinterpret_cast<uint4 *>(smem + kActScaleOff)[i] = ssrc[i];
  consumer_sync();
}

// ---- RESID: attn_residual_out[t] = B(x + residual) for one token (one CTA per token).
// ----------------
__device__ __forceinline__ void residual_out_row(const __nv_bfloat16 *__restrict__ x,
                                                 const __nv_bfloat16 *__restrict__ residual,
                                                 __nv_bfloat16 *__restrict__ out, int tok,
                                                 int tid) {
  const uint4 *xv = reinterpret_cast<const uint4 *>(x + size_t(tok) * kH);
  const uint4 *rv = reinterpret_cast<const uint4 *>(residual + size_t(tok) * kH);
  uint4 *ov = reinterpret_cast<uint4 *>(out + size_t(tok) * kH);
  for (int i = tid; i < kH / 8; i += kConsumerThreads) {
    const uint4 a = xv[i], b = rv[i];
    uint4 o;
    o.x = pack_bf16x2(__fadd_rn(bf16_lo(a.x), bf16_lo(b.x)), __fadd_rn(bf16_hi(a.x), bf16_hi(b.x)));
    o.y = pack_bf16x2(__fadd_rn(bf16_lo(a.y), bf16_lo(b.y)), __fadd_rn(bf16_hi(a.y), bf16_hi(b.y)));
    o.z = pack_bf16x2(__fadd_rn(bf16_lo(a.z), bf16_lo(b.z)), __fadd_rn(bf16_hi(a.z), bf16_hi(b.z)));
    o.w = pack_bf16x2(__fadd_rn(bf16_lo(a.w), bf16_lo(b.w)), __fadd_rn(bf16_hi(a.w), bf16_hi(b.w)));
    ov[i] = o;
  }
}

// ---- PROJ: 32 rows x 7168 K over 7 pages. Warp w owns groups [4w,4w+4) of each 1024-K page.
// ---------- Writes BF16 rows to `dst + tok*dst_stride + row_base`. Ends with the consumer barrier
// that orders those stores; the caller arrives the head counter. (The Q/K norm statistics are
// computed by QKFIN in torch's order.)
__device__ __forceinline__ void gemv_32rows(Consumer &cons, uint8_t *smem, int tid, int lane,
                                            int warp, __nv_bfloat16 *__restrict__ dst,
                                            int dst_stride, int row_base) {
  const uint32_t act_s = smem_u32(smem + kActOff);
  const uint32_t scl_s = smem_u32(smem + kActScaleOff);
  float *fold = reinterpret_cast<float *>(smem + kFoldOff);
  float run0[4] = {0.f, 0.f, 0.f, 0.f}, run1[4] = {0.f, 0.f, 0.f, 0.f};
  constexpr int kGp = kProjPageK / 32; // 32 groups per page
  constexpr uint32_t kScaleOff = page_scale_off(2, kGp);
#pragma unroll 1
  for (int page = 0; page < kProjPages; ++page) {
    const uint32_t page_s = cons.acquire();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int g = warp * 4 + i;
      mx_step(page_s, kScaleOff, 0, kGp, g, act_s, kActStride, scl_s, page * kGp + g, lane, run0);
      mx_step(page_s, kScaleOff, 1, kGp, g, act_s, kActStride, scl_s, page * kGp + g, lane, run1);
    }
    cons.release(lane);
  }
  store_partial(fold, kProjRowsPerCta, warp, 0, lane, run0);
  store_partial(fold, kProjRowsPerCta, warp, 1, lane, run1);
  consumer_sync();
  // fold: thread = tok*32 + row (warp == tok)
  {
    const int tok = tid >> 5, row = tid & 31;
    const float v = fold_partials(fold, kProjRowsPerCta, tok, row);
    const uint16_t bits = f32_to_bf16_bits(v);
    dst[size_t(tok) * dst_stride + row_base + row] = __ushort_as_bfloat16(bits);
  }
  consumer_sync();
}

// Producer: the 7 projection pages of CTA `proj_cta`.
__device__ __forceinline__ void produce_proj_pages(Producer &prod, const uint8_t *qk_pages,
                                                   int proj_cta) {
  const uint8_t *base = qk_pages + size_t(proj_cta) * kProjPages * kProjPageBytes;
#pragma unroll 1
  for (int p = 0; p < kProjPages; ++p)
    prod.page(base + size_t(p) * kProjPageBytes, kProjPageBytes);
}

} // namespace proj
} // namespace m3
