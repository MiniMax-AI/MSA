// Shared OP bodies for the first phase of the Indexer and Attention kernels:
//   residual add + Gemma norm + portable MXFP8 quantization of the kQ hidden rows
//           (one full-row CTA on both attention and indexer ranks)
// Consumer warps only (256 threads). Scratch geometry (bytes from the op scratch base), shared with
// the PROJ users (attn_ops.cuh op_proj stages the xq operand here; idx_ops.cuh repeats the same
// geometry for the indexer):
//   [0, 57472)        act e4m3 [kMmaTok tok][7184]      (row stride 7168+16; rows >= kQ are MMA
//   padding, never staged;
//                     the staged NORM BF16 x / residual / gamma rows overlay rows 1..6 at kNormXOff
//                     / kNormROff / kNormGOff)
//   [57472, 59264)    private act scales [224 group][8 B]: live UE8M0 at byte 0;
//                     sidecar-enabled images put exact decoded FP32 at bytes 4..7
//   [59264, 59392)    f32 misc
//   [59392, 67584)    f32 fold [8 warp][kMmaTok tok][32 rows] (the attention QK fold uses it at
//   pitch kMmaTok) [67584, 68096)    reserved
#pragma once
#include "m3_mma.cuh"
#include "m3_quant.cuh"
#include "m3_ring.cuh"

namespace m3 {
namespace proj {

constexpr uint32_t kActStride = kH + 16; // 7184 B
constexpr uint32_t kActOff = 0;
constexpr uint32_t kActScaleOff = kMmaTok * kActStride; // 57472
constexpr uint32_t kPrivateScaleF32Off =
    4; // exact U(scale[0]) sidecar inside each 8-byte group slot
constexpr uint32_t kRedOff = kActScaleOff + kG * kMmaTok;                                   // 59264
constexpr uint32_t kFoldOff = kRedOff + 128;                                                // 59392
constexpr uint32_t kPublishOff = kFoldOff + kConsumerWarps * kMmaTok * kProjRowsPerCta * 4; // 67584
constexpr uint32_t kScratchBytes = kPublishOff + kMmaTok * kProjRowsPerCta * 2;             // 68096
static_assert(kScratchBytes <= kOpScratchBytes, "proj scratch fits");
static_assert(kQ == 1 && (kActScaleOff & 7u) == 0u &&
                  kPrivateScaleF32Off + sizeof(uint32_t) <= kMmaTok,
              "Q=1 private scale record is aligned and occupies only padded token bytes");

// ---- Sliced NORM form: eight CTAs per token duplicate the exact statistic and own 28 Qmx groups
// each. Within a CTA, eight lanes cooperate on each group (four values/lane). Each slice publishes
// its disjoint residual segment. The kQ x 8 CTAs each release-arrive kCntXqReady once.
constexpr int kNormSlices = 8;
constexpr int kNormGroupsPerSlice = kG / kNormSlices;
static_assert(kNormGroupsPerSlice * kNormSlices == kG, "NORM groups divide evenly across slices");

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

// ---- TMA-staged NORM form (both kernels).
// -------------------------------------------------------------------------- Thread 0 of every NORM
// CTA issues bulk copies at kernel entry (x row 14336 B -> kNormXOff, residual row 14336 B ->
// kNormROff, the slice's 28-group gamma segment 1792 B -> kNormGOff), completing on two smem
// mbarriers. The staged rows live ABOVE the token payload rows [kActOff, kActOff + kQ * kH) = [0,
// 7168): norm_quant_publish_attn_full writes this CTA's private E4M3 payload (local_payload == smem
// + kActOff) inside its task loop while other warps of the same CTA still read the staged x row,
// with no CTA barrier in between, so the two byte ranges must be disjoint. The staged rows
// overlay act-image rows 1..6 (MMA padding rows: their B fragments feed mma.sync columns that are
// never folded), which changes no result. Offsets stay multiples of 1 KiB (same bank pattern as
// before).
constexpr uint32_t kNormXOff = uint32_t(kH);                 // 7168
constexpr uint32_t kNormROff = kNormXOff + uint32_t(kH) * 2; // 21504
constexpr uint32_t kNormGOff = kNormROff + uint32_t(kH) * 2; // 35840
static_assert(
    kNormXOff >= kActOff + uint32_t(kQ) * uint32_t(kH),
    "staged rows are disjoint from the token payload rows the norm writes into the same image");
constexpr uint32_t kNormGammaBytes = uint32_t(kNormGroupsPerSlice) * 32 * 2; // 1792
constexpr uint32_t kNormStageBytes = kNormGOff + kNormGammaBytes;            // 37632
static_assert(kNormStageBytes <= kActScaleOff, "NORM staged rows fit below the act scale table");
// Q=1 attention path: one CTA stages the complete gamma row and owns every public/arena byte.
constexpr uint32_t kNormFullGammaBytes = uint32_t(kH) * 2;                // 14336
constexpr uint32_t kNormFullStageBytes = kNormGOff + kNormFullGammaBytes; // 50176
static_assert(kNormFullStageBytes <= kActScaleOff,
              "single-CTA NORM rows fit below the act scale table");

// Two-chunk issue: barrier A covers the first half of both rows (elements [0, 3584) = float4
// vectors [0, 896)), barrier B the second half plus gamma, so the statistic chain starts while the
// tail is still in flight.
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

__device__ __forceinline__ void norm_stage_issue_full(const __nv_bfloat16 *__restrict__ x,
                                                      const __nv_bfloat16 *__restrict__ residual,
                                                      const __nv_bfloat16 *__restrict__ gamma,
                                                      int tok, uint8_t *smem, uint32_t barA,
                                                      uint32_t barB) {
  const __nv_bfloat16 *xr = x + size_t(tok) * kH;
  const __nv_bfloat16 *rr = residual + size_t(tok) * kH;
  mbar_arrive_expect_tx(barA, 2 * kNormHalfBytes);
  bulk_g2s(smem_u32(smem + kNormXOff), xr, kNormHalfBytes, barA);
  bulk_g2s(smem_u32(smem + kNormROff), rr, kNormHalfBytes, barA);
  mbar_arrive_expect_tx(barB, 2 * kNormHalfBytes + kNormFullGammaBytes);
  bulk_g2s(smem_u32(smem + kNormXOff + kNormHalfBytes), xr + kH / 2, kNormHalfBytes, barB);
  bulk_g2s(smem_u32(smem + kNormROff + kNormHalfBytes), rr + kH / 2, kNormHalfBytes, barB);
  bulk_g2s(smem_u32(smem + kNormGOff), gamma, kNormFullGammaBytes, barB);
}
// LSU-staged form (production NORM CTAs of both kernels). The 256 consumer threads load the input
// rows with plain 16-byte global loads issued at kernel entry, before the entry CTA barrier, so the
// requests leave the SM ahead of its weight-page bulk copies and the SM's TMA queue carries only
// weight pages. After the role split each thread stores its registers into the same staged rows the
// bulk-copy form fills (x -> kNormXOff, residual -> kNormROff, gamma -> kNormGOff); one consumer
// barrier publishes them and the norm runs with zero barrier addresses. Same bytes, same math.
constexpr int kNormVec16 = kH * 2 / 16; // 896 16-byte vectors per BF16 row
struct A0Lsu {
  uint4 v[3][4];
};
template <int kRows>
__device__ __forceinline__ void norm_lsu_load(A0Lsu &s, const __nv_bfloat16 *row0,
                                              const __nv_bfloat16 *row1, const __nv_bfloat16 *row2,
                                              int tid) {
  const uint4 *src[3] = {reinterpret_cast<const uint4 *>(row0),
                         reinterpret_cast<const uint4 *>(row1),
                         reinterpret_cast<const uint4 *>(row2)};
#pragma unroll
  for (int k = 0; k < kRows; ++k) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int i = tid + j * kConsumerThreads;
      if (i <
          kNormVec16) // volatile: stays ahead of the entry barrier (and thus of the weight copies)
        asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(s.v[k][j].x), "=r"(s.v[k][j].y), "=r"(s.v[k][j].z), "=r"(s.v[k][j].w)
                     : "l"(src[k] + i));
    }
  }
}
template <int kRows>
__device__ __forceinline__ void norm_lsu_store(const A0Lsu &s, uint8_t *smem, uint32_t off0,
                                               uint32_t off1, uint32_t off2, int tid) {
  const uint32_t off[3] = {off0, off1, off2};
#pragma unroll
  for (int k = 0; k < kRows; ++k) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int i = tid + j * kConsumerThreads;
      if (i < kNormVec16)
        *reinterpret_cast<uint4 *>(smem + off[k] + uint32_t(i) * 16u) = s.v[k][j];
    }
  }
}
// x / residual / gamma (the shared image) and x / gamma (the indexer image, no residual).
__device__ __forceinline__ void norm_lsu_load_full(A0Lsu &s, const __nv_bfloat16 *x,
                                                   const __nv_bfloat16 *residual,
                                                   const __nv_bfloat16 *gamma, int tid) {
  norm_lsu_load<3>(s, x, residual, gamma, tid);
}
__device__ __forceinline__ void norm_lsu_store_full(const A0Lsu &s, uint8_t *smem, int tid) {
  norm_lsu_store<3>(s, smem, kNormXOff, kNormROff, kNormGOff, tid);
}
__device__ __forceinline__ void norm_lsu_load_x_only(A0Lsu &s, const __nv_bfloat16 *x,
                                                     const __nv_bfloat16 *gamma, int tid) {
  norm_lsu_load<2>(s, x, gamma, gamma, tid);
}
__device__ __forceinline__ void norm_lsu_store_x_only(const A0Lsu &s, uint8_t *smem, int tid) {
  norm_lsu_store<2>(s, smem, kNormXOff, kNormGOff, kNormGOff, tid);
}
static_assert(kNormVec16 * 16 == int(kNormFullGammaBytes) && kNormVec16 <= 4 * kConsumerThreads,
              "LSU staging: four 16-byte vectors per consumer thread cover a BF16 row");
// Indexer-input form (no residual): the carrier row alone lands at kNormXOff with the same
// two-chunk barrier split (barrier A: the first half of the row; barrier B: the second half and the
// complete gamma row). The residual rows are not staged: the norm of this image is
// Norm(FP32(x_idx), gamma) with no residual add.
__device__ __forceinline__ void norm_stage_issue_x_only(const __nv_bfloat16 *__restrict__ x,
                                                        const __nv_bfloat16 *__restrict__ gamma,
                                                        int tok, uint8_t *smem, uint32_t barA,
                                                        uint32_t barB) {
  const __nv_bfloat16 *xr = x + size_t(tok) * kH;
  mbar_arrive_expect_tx(barA, kNormHalfBytes);
  bulk_g2s(smem_u32(smem + kNormXOff), xr, kNormHalfBytes, barA);
  mbar_arrive_expect_tx(barB, kNormHalfBytes + kNormFullGammaBytes);
  bulk_g2s(smem_u32(smem + kNormXOff + kNormHalfBytes), xr + kH / 2, kNormHalfBytes, barB);
  bulk_g2s(smem_u32(smem + kNormGOff), gamma, kNormFullGammaBytes, barB);
}

// ---- Input-norm statistic of ONE [1, 7168] row in torch's order (Q=1).
// -------------------------------------------- torch reduces (z*z).mean(-1) of a single row with
// torch_reduce_bw(1, 7168) == 512 lanes (ATen Reduce.cuh set_block_dimension: block_width 512,
// block_height 1): torch lane L (0..511) takes float4 vectors L + 512 i (i = 0..3 while < 1792:
// four vectors for L < 256, three for L >= 256) into four accumulators a_j = RN(a_j + sq[4v+j])
// from zero and combines ((a0 + a1) + a2) + a3; block_x_reduce then folds the 512 lane sums in
// shared memory as v[l] = RN(v[l] + v[l + off]) for off = 256, 128, 64, 32 and finishes with the
// 32-lane shfl_down tree (offsets 16..1, torch_tree_mean); mean = RN(sum * RN(1/7168)). Consumer
// thread tid emulates torch lanes tid (4 vectors) and tid + 256 (3 vectors) and performs the off =
// 256 fold itself; warp 0 performs the 128 / 64 / 32 folds from the staged 256 partials. The
// 8-token kernel's 64-lane form (verified bit-exact against torch on GB300) is the same two-stage
// order with one 32-fold; this 512-lane form is derived from the same ATen source. Vectors < 896
// live in chunk A, so each lane's ordered accumulation starts before chunk B lands.
template <class Q4>
__device__ __forceinline__ void norm_acc4(float (&a)[4], const Q4 &q4, int vec) {
  const float4 v = q4(vec);
  a[0] = __fadd_rn(a[0], v.x);
  a[1] = __fadd_rn(a[1], v.y);
  a[2] = __fadd_rn(a[2], v.z);
  a[3] = __fadd_rn(a[3], v.w);
}
// `q4` loads the four RN squares of float4 vector v (ZSqBf16Add: z = RN(x + r); ZSqBf16: z = x); a
// zero barrier address skips the corresponding wait (the operand is already resident: a
// global-memory operand, or a staged row another norm of this CTA waited for).
template <class Q4>
__device__ __forceinline__ float torch_lane512_partial(const Q4 &q4, uint32_t barA, uint32_t barB,
                                                       int tid) {
  static_assert(
      kQ == 1 && torch_reduce_bw(kQ, kH) == 512 && kH / 4 == 1792 && kNormHalfBytes == 2 * 896 * 4,
      "input norm reduce layout (Q=1: one 512-lane torch block over 1792 float4 vectors)");
  float a[4] = {
      0.f, 0.f, 0.f,
      0.f}; // torch lane tid:       vectors tid, tid+512 (chunk A), tid+1024, tid+1536 (chunk B)
  float b[4] = {
      0.f, 0.f, 0.f,
      0.f}; // torch lane tid + 256: vectors tid+256 (A), tid+768 (A iff tid < 128), tid+1280 (B)
  if (barA != 0u)
    mbar_wait(barA, 0);
  norm_acc4(a, q4, tid);
  norm_acc4(a, q4, tid + 512);
  norm_acc4(b, q4, tid + 256);
  if (tid < 128)
    norm_acc4(b, q4, tid + 768);
  if (barB != 0u)
    mbar_wait(barB, 0);
  norm_acc4(a, q4, tid + 1024);
  norm_acc4(a, q4, tid + 1536);
  if (tid >= 128)
    norm_acc4(b, q4, tid + 768);
  norm_acc4(b, q4, tid + 1280);
  const float pa = __fadd_rn(__fadd_rn(__fadd_rn(a[0], a[1]), a[2]), a[3]);
  const float pb = __fadd_rn(__fadd_rn(__fadd_rn(b[0], b[1]), b[2]), b[3]);
  return __fadd_rn(pa, pb); // block_x_reduce fold off = 256: v[tid] + v[tid + 256]
}
// Warp 0: folds 128 / 64 / 32 over the 256 staged partials red[0..255], then the torch warp tree ->
// rs.
__device__ __forceinline__ float torch_rs_from_256(const float *red, float eps, int lane) {
  const float s2a = __fadd_rn(red[lane], red[lane + 128]);      // off 128: v[l]      + v[l + 128]
  const float s2b = __fadd_rn(red[lane + 32], red[lane + 160]); //          v[l + 32] + v[l + 160]
  const float s2c = __fadd_rn(red[lane + 64], red[lane + 192]); //          v[l + 64] + v[l + 192]
  const float s2d = __fadd_rn(red[lane + 96], red[lane + 224]); //          v[l + 96] + v[l + 224]
  const float s3a = __fadd_rn(s2a, s2c);                        // off 64:  v[l]      + v[l + 64]
  const float s3b = __fadd_rn(s2b, s2d);                        //          v[l + 32] + v[l + 96]
  const float s4 = __fadd_rn(s3a, s3b);                         // off 32:  v[l]      + v[l + 32]
  const float mean = torch_tree_mean<kH>(s4, lane);
  return gemma_rs_mean(mean, eps);
}

// `xq_out` / `xq_scales_out` (nullable, uniform): the public copy of xq (public
// outputs, MegaArgs), written with the same bytes as the arena publish; the scale table is
// token-major there ([kQ][224]) and group-major
// ([224][kMmaTok], slots >= kQ unused) in the arena because PROJ bulk-copies it into the [group][8]
// smem image the mma.sync B-operand scale loads (act_scale_pair) expect.
__device__ __forceinline__ void norm_quant_publish_attn_staged(
    float eps, int tok, int slice, uint8_t *arena, __nv_bfloat16 *__restrict__ residual_out,
    uint8_t *__restrict__ xq_out, uint8_t *__restrict__ xq_scales_out, uint8_t *smem, uint32_t barA,
    uint32_t barB, int tid, int lane, int warp) {
  float *red =
      reinterpret_cast<float *>(smem + kFoldOff); // 257 floats, disjoint from the staged rows
  const __nv_bfloat16 *x_s = reinterpret_cast<const __nv_bfloat16 *>(smem + kNormXOff);
  const __nv_bfloat16 *r_s = reinterpret_cast<const __nv_bfloat16 *>(smem + kNormROff);
  const bool active = tid < kNormGroupsPerSlice * 8; // 224 apply lanes (warps 0..6)
  const int local_g = tid >> 3, qlane = tid & 7, q = 4 * qlane;
  const int g = slice * kNormGroupsPerSlice + local_g;
  float z0, z1, z2, z3, w0, w1, w2, w3;
  const auto prep = [&]() { // z = RN(x + r) (identical RN adds), residual publish, gamma weights
    const uint2 a = *reinterpret_cast<const uint2 *>(x_s + g * 32 + q);
    const uint2 b = *reinterpret_cast<const uint2 *>(r_s + g * 32 + q);
    z0 = __fadd_rn(bf16_lo(a.x), bf16_lo(b.x));
    z1 = __fadd_rn(bf16_hi(a.x), bf16_hi(b.x));
    z2 = __fadd_rn(bf16_lo(a.y), bf16_lo(b.y));
    z3 = __fadd_rn(bf16_hi(a.y), bf16_hi(b.y));
    *reinterpret_cast<uint2 *>(residual_out + size_t(tok) * kH + g * 32 + q) =
        make_uint2(pack_bf16x2(z0, z1), pack_bf16x2(z2, z3));
    const uint2 gg =
        *reinterpret_cast<const uint2 *>(smem + kNormGOff + (uint32_t(local_g) * 32 + q) * 2);
    w0 = __fadd_rn(1.f, bf16_lo(gg.x));
    w1 = __fadd_rn(1.f, bf16_hi(gg.x));
    w2 = __fadd_rn(1.f, bf16_lo(gg.y));
    w3 = __fadd_rn(1.f, bf16_hi(gg.y));
  };
  // Q=1: every consumer thread carries two of the 512 torch lanes (the 8-token 64-lane form used
  // warps 0..1 only).
  red[tid] = torch_lane512_partial(ZSqBf16Add{x_s, r_s}, barA, barB, tid);
  if (active)
    prep(); // both chunks have landed on this thread (waited inside the statistic)
  consumer_sync();
  if (warp == 0) {
    const float rs = torch_rs_from_256(red, eps, lane);
    if (lane == 0)
      red[256] = rs;
  }
  consumer_sync();
  const float rs = red[256];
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
    *reinterpret_cast<uint32_t *>(arena + arena::kXqAttn + size_t(tok) * kH + g * 32 + q) = word;
    if (qlane == 0)
      arena[arena::kXqAttnScales + size_t(g) * kMmaTok + tok] = sbyte;
    if (xq_out != nullptr) { // public xq outputs (same bytes; token-major scale table)
      *reinterpret_cast<uint32_t *>(xq_out + size_t(tok) * kH + g * 32 + q) = word;
      if (qlane == 0)
        xq_scales_out[size_t(tok) * kG + g] = sbyte;
    }
  }
  consumer_sync();
}

// Full-row path: one CTA computes the unchanged torch-order statistic once, then four lanes
// per group cover the group32 rows with contiguous 16-byte shared loads. `local_payload` /
// `local_scales` optionally receive the projection operand directly in this CTA's private shared
// image. Every public pointer is optional (nullptr = not written): `arena` (the arena::kXqAttn
// image), `residual_out`, the public xq pair (`xq_out`, `xq_scales_out`) and a second public copy
// of the same bytes (`xq2_out`, `xq2_scales_out`; the indexer operand output when the index
// projections consume the shared image). All public bytes come from the same register image as the
// local one.
//   kResidualAdd = true : z = RN(FP32(x) + FP32(residual)) from the two staged rows (the attention
//   / shared image) kResidualAdd = false: z = FP32(x) (one row at kNormXOff, no residual; the
//   indexer image Norm(FP32(x_idx), gamma));
//                          residual_out must be nullptr.
// `x_src` / `r_src` default to the staged rows; a global-memory x with barA = barB = 0 is accepted
// for a second norm of the same CTA (the gamma row must already be resident, which the first norm's
// barrier wait guarantees).
template <bool kPrivateScaleSidecar, bool kResidualAdd>
__device__ __forceinline__ void
norm_quant_image_full(float eps, int tok, uint8_t *arena, __nv_bfloat16 *__restrict__ residual_out,
                      uint8_t *__restrict__ xq_out, uint8_t *__restrict__ xq_scales_out,
                      uint8_t *__restrict__ xq2_out, uint8_t *__restrict__ xq2_scales_out,
                      uint8_t *local_payload, uint8_t *local_scales, uint8_t *smem, uint32_t barA,
                      uint32_t barB, int tid, int lane, int warp,
                      const __nv_bfloat16 *x_src = nullptr, const __nv_bfloat16 *r_src = nullptr) {
  static_assert(kG == 224 && kConsumerThreads == 256, "full-row NORM uses four lanes per group");
  float *red = reinterpret_cast<float *>(smem + kFoldOff);
  const __nv_bfloat16 *x_s =
      x_src != nullptr ? x_src : reinterpret_cast<const __nv_bfloat16 *>(smem + kNormXOff);
  const __nv_bfloat16 *r_s =
      r_src != nullptr ? r_src : reinterpret_cast<const __nv_bfloat16 *>(smem + kNormROff);
  if constexpr (kResidualAdd)
    red[tid] = torch_lane512_partial(ZSqBf16Add{x_s, r_s}, barA, barB, tid);
  else
    red[tid] = torch_lane512_partial(ZSqBf16{x_s}, barA, barB, tid);
  consumer_sync();
  const float rs = torch_rs_from_256(red, eps, lane);

#pragma unroll 1
  for (int g = tid >> 2; g < kG; g += kConsumerThreads / 4) {
    const int qlane = tid & 3;
    const int qh = 8 * qlane;
    uint32_t norm_word[4];
    uint32_t amax_bf = 0u;
    {
      const uint4 a = *reinterpret_cast<const uint4 *>(x_s + g * 32 + qh);
      uint4 b = make_uint4(0u, 0u, 0u, 0u);
      if constexpr (kResidualAdd)
        b = *reinterpret_cast<const uint4 *>(r_s + g * 32 + qh);
      const uint4 gg =
          *reinterpret_cast<const uint4 *>(smem + kNormGOff + (uint32_t(g) * 32 + qh) * 2);
      const uint32_t aw[4] = {a.x, a.y, a.z, a.w};
      const uint32_t bw[4] = {b.x, b.y, b.z, b.w};
      const uint32_t gw[4] = {gg.x, gg.y, gg.z, gg.w};
      uint32_t residual_word[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float z0, z1;
        if constexpr (kResidualAdd) {
          z0 = __fadd_rn(bf16_lo(aw[j]), bf16_lo(bw[j]));
          z1 = __fadd_rn(bf16_hi(aw[j]), bf16_hi(bw[j]));
        } else {
          z0 = bf16_lo(aw[j]); // z = FP32(x): exact widening, no residual add
          z1 = bf16_hi(aw[j]);
        }
        residual_word[j] = pack_bf16x2(z0, z1);
        const float y0 = __fmul_rn(__fmul_rn(z0, rs), __fadd_rn(1.f, bf16_lo(gw[j])));
        const float y1 = __fmul_rn(__fmul_rn(z1, rs), __fadd_rn(1.f, bf16_hi(gw[j])));
        norm_word[j] = pack_bf16x2(y0, y1);
        uint32_t candidate = norm_word[j] & 0x7fffu;
        amax_bf = amax_bf > candidate ? amax_bf : candidate;
        candidate = (norm_word[j] >> 16) & 0x7fffu;
        amax_bf = amax_bf > candidate ? amax_bf : candidate;
      }
      if (residual_out != nullptr)
        *reinterpret_cast<uint4 *>(residual_out + size_t(tok) * kH + g * 32 + qh) =
            make_uint4(residual_word[0], residual_word[1], residual_word[2], residual_word[3]);
    }
    uint32_t other = __shfl_xor_sync(0xffffffffu, amax_bf, 1);
    amax_bf = amax_bf > other ? amax_bf : other;
    other = __shfl_xor_sync(0xffffffffu, amax_bf, 2);
    amax_bf = amax_bf > other ? amax_bf : other;
    const int e = mx_exponent_bf16_bits(amax_bf);
    const float mul = mx_scale_mul(e);
    uint32_t payload_pair[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      payload_pair[j] = e4m3x2_from_f32(__fmul_rn(bf16_lo(norm_word[j]), mul),
                                        __fmul_rn(bf16_hi(norm_word[j]), mul));
    const uint32_t mask = qmx_payload_mask(e);
    const uint2 word = make_uint2((payload_pair[0] | (payload_pair[1] << 16)) & mask,
                                  (payload_pair[2] | (payload_pair[3] << 16)) & mask);
    const uint8_t sbyte = uint8_t(mx_scale_byte(e));
    if (local_payload != nullptr) {
      *reinterpret_cast<uint2 *>(local_payload + size_t(tok) * kH + g * 32 + qh) = word;
      if (qlane == 0) {
        uint8_t *group_scales = local_scales + size_t(g) * kMmaTok;
        if constexpr (kPrivateScaleSidecar) {
          const uint64_t scale_record =
              uint64_t(sbyte) | (uint64_t(__float_as_uint(ue8m0_to_f32(sbyte))) << 32);
          *reinterpret_cast<uint64_t *>(group_scales) = scale_record;
        } else {
          group_scales[tok] = sbyte;
        }
      }
    }
    if (arena != nullptr) {
      *reinterpret_cast<uint2 *>(arena + arena::kXqAttn + size_t(tok) * kH + g * 32 + qh) = word;
      if (qlane == 0)
        arena[arena::kXqAttnScales + size_t(g) * kMmaTok + tok] = sbyte;
    }
    if (xq_out != nullptr) {
      *reinterpret_cast<uint2 *>(xq_out + size_t(tok) * kH + g * 32 + qh) = word;
      if (qlane == 0)
        xq_scales_out[size_t(tok) * kG + g] = sbyte;
    }
    if (xq2_out != nullptr) {
      *reinterpret_cast<uint2 *>(xq2_out + size_t(tok) * kH + g * 32 + qh) = word;
      if (qlane == 0)
        xq2_scales_out[size_t(tok) * kG + g] = sbyte;
    }
  }
  consumer_sync();
}

// The shared-image form with one publishing CTA (`publish_global`: residual_out, the public xq pair
// and the arena image from the same register image); replicated PROJ CTAs pass false and consume
// only their local image.
template <bool kPrivateScaleSidecar>
__device__ __forceinline__ void
norm_quant_publish_attn_full(float eps, int tok, uint8_t *arena,
                             __nv_bfloat16 *__restrict__ residual_out, uint8_t *__restrict__ xq_out,
                             uint8_t *__restrict__ xq_scales_out, uint8_t *local_payload,
                             uint8_t *local_scales, bool publish_global, uint8_t *smem,
                             uint32_t barA, uint32_t barB, int tid, int lane, int warp) {
  norm_quant_image_full<kPrivateScaleSidecar, true>(
      eps, tok, publish_global ? arena : nullptr, publish_global ? residual_out : nullptr,
      publish_global ? xq_out : nullptr, publish_global ? xq_scales_out : nullptr, nullptr, nullptr,
      local_payload, local_scales, smem, barA, barB, tid, lane, warp);
}

} // namespace proj
} // namespace m3
