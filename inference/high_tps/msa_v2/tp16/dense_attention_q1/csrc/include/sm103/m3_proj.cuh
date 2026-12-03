// Dense attention NORM (Q = 1 form): residual add + Gemma norm + portable MXFP8
// quantization of the hidden row, in the sliced TMA-staged form (four live CTAs owning 56 Qmx
// groups each; every slice repeats the exact torch-order statistic of ONE [1, 7168] row (512-lane
// order) and publishes its disjoint residual / xq segment; the public residual_out / xq rows are
// written for tok < kQ only). Consumer warps only (256 threads). Scratch layout (bytes from the op
// scratch base), shared with the PROJ CTA body:
//   [0, 57472)        act e4m3 [8 tok][7184]           (row stride 7168+16) -- PROJ staging of the
//   xq K slices [57472, 59264)    act scales u8 [224 group][8 tok] [59264, 59392)    f32 misc
//   (qk_arrive_last word) [59392, 67584)    f32 fold [8 warp][8 tok][32 rows] (PROJ split-K fold;
//   64-row form used by qk_flush4) NORM CTAs stage x / residual / gamma rows in [0, 32256) and use
//   the fold region for the statistic.
#pragma once
#include "m3_mma.cuh"
#include "m3_quant.cuh"
#include "m3_ring.cuh"

namespace m3 {
namespace proj {

constexpr uint32_t kActStride = kH + 16; // 7184 B
constexpr uint32_t kActOff = 0;
constexpr uint32_t kActScaleOff = kQ * kActStride; // 7184: only the live activation row
// NORM input readers retain [0,32256) until their terminal consumer barrier.
// Keep its reduction scratch disjoint even though PROJ uses far fewer bytes.
constexpr uint32_t kRedOff = 32 * 1024;
constexpr uint32_t kFoldOff = kRedOff + 128; // 32896
constexpr int kProjRowsPerCta = 32;          // pitch of the 2-tile fold
constexpr uint32_t kPublishOff = kFoldOff + kConsumerWarps * kQ * kProjRowsPerCta * 4;
constexpr uint32_t kScratchBytes = kPublishOff + kQ * kProjRowsPerCta * 2;
static_assert(kScratchBytes <= kOpScratchBytes, "proj scratch fits");
static_assert(kFoldOff + kConsumerWarps * kQ * 64 * 4 <= kOpScratchBytes,
              "live four-tile projection fold fits op scratch");

// ---- Sliced NORM form: four CTAs duplicate the exact statistic and own 56 Qmx groups each.
// ------------------
constexpr int kNormSlices = 4;
constexpr int kNormGroupsPerSlice = kG / kNormSlices; // 56
static_assert(kNormGroupsPerSlice * kNormSlices == kG, "NORM groups divide evenly across slices");
static_assert(kNormGroupsPerSlice == 56 && kConsumerThreads / 8 == 32,
              "four NORM slices use a 32-group first wave and a 24-group second wave");

// Qmx exponent from a finite, non-negative BF16 amax.  448 = 1.75 * 2^8, so a normal value's
// covering exponent is unbiased_exp - 8, plus one exactly when its significand is greater
// than 1.75.  Subnormal BF16 values clamp to the minimum exponent.  Bit-identical to mx_exponent
// for BF16 inputs.
__device__ __forceinline__ int mx_exponent_bf16_bits(uint32_t b) {
  const int be = int((b >> 7) & 0xffu);
  if (be == 0)
    return -127;
  int e = (be - 127) - 8 + int((b & 0x7fu) > 0x60u);
  return e < -127 ? -127 : (e > 127 ? 127 : e);
}

// ---- TMA-staged NORM form. Thread 0 of every NORM CTA issues bulk copies at kernel entry (x row
// 14336 B -> kNormXOff, residual row 14336 B -> kNormROff, the slice's 56-group gamma segment 3584
// B -> kNormGOff) on two smem mbarriers. Every one of the 256 threads emulates two torch statistic
// lanes, then prepares its first-wave apply segment; the apply / quantize math is bit-exact against
// torch.
constexpr uint32_t kNormXOff = 0;
constexpr uint32_t kNormROff = uint32_t(kH) * 2;                             // 14336
constexpr uint32_t kNormGOff = uint32_t(kH) * 4;                             // 28672
constexpr uint32_t kNormGammaBytes = uint32_t(kNormGroupsPerSlice) * 32 * 2; // 3584
constexpr uint32_t kNormStageBytes = kNormGOff + kNormGammaBytes;            // 32256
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
  const int src_tok =
      tok < kQ ? tok
               : 0; // Q = 1: pad token slots stage the live row again (x / residual are [kQ][kH])
  const __nv_bfloat16 *xr = x + size_t(src_tok) * kH;
  const __nv_bfloat16 *rr = residual + size_t(src_tok) * kH;
  mbar_arrive_expect_tx(barA, 2 * kNormHalfBytes);
  bulk_g2s(smem_u32(smem + kNormXOff), xr, kNormHalfBytes, barA);
  bulk_g2s(smem_u32(smem + kNormROff), rr, kNormHalfBytes, barA);
  mbar_arrive_expect_tx(barB, 2 * kNormHalfBytes + kNormGammaBytes);
  bulk_g2s(smem_u32(smem + kNormXOff + kNormHalfBytes), xr + kH / 2, kNormHalfBytes, barB);
  bulk_g2s(smem_u32(smem + kNormROff + kNormHalfBytes), rr + kH / 2, kNormHalfBytes, barB);
  bulk_g2s(smem_u32(smem + kNormGOff), gamma + size_t(slice) * (kNormGroupsPerSlice * 32),
           kNormGammaBytes, barB);
}

// ---- Input-norm statistic of ONE [1, 7168] row in torch's order (Q = 1; the same order as the
// indexer_attention_q1 m3_proj.cuh). torch reduces (z*z).mean(-1) of a single row with
// torch_reduce_bw(1, 7168) == 512 lanes (ATen Reduce.cuh set_block_dimension: block_width 512,
// block_height 1): torch lane L (0..511) takes float4 vectors L + 512 i (i = 0..3 while < 1792:
// four vectors for L < 256, three for L >= 256) into four accumulators a_j = RN(a_j + sq[4v+j])
// from zero and combines ((a0 + a1) + a2) + a3; block_x_reduce then folds the 512 lane sums in
// shared memory as v[l] = RN(v[l] + v[l + off]) for off = 256, 128, 64, 32 and finishes with the
// 32-lane shfl_down tree (offsets 16..1, torch_tree_mean); mean = RN(sum * RN(1/7168)). Consumer
// thread tid emulates torch lanes tid (4 vectors) and tid + 256 (3 vectors) and performs the off =
// 256 fold itself; warp 0 performs the 128 / 64 / 32 folds from the staged 256 partials. The Q = 8
// 64-lane form is the same two-stage order with one 32-fold; this 512-lane form is the one
// indexer_attention_q1 verifies on 16 x GB300. Vectors < 896 live in chunk A, so each lane's
// ordered accumulation starts before chunk B lands. The pad rows (tok >= kQ) stage duplicates of
// row 0 and run the same statistic (their xq rows feed only pad MMA columns).
__device__ __forceinline__ void norm_acc4(float (&a)[4], const ZSqBf16Add &q4, int vec) {
  const float4 v = q4(vec);
  a[0] = __fadd_rn(a[0], v.x);
  a[1] = __fadd_rn(a[1], v.y);
  a[2] = __fadd_rn(a[2], v.z);
  a[3] = __fadd_rn(a[3], v.w);
}
__device__ __forceinline__ float torch_lane512_partial(const ZSqBf16Add &q4, uint32_t barA,
                                                       uint32_t barB, int tid) {
  static_assert(
      kQ == 1 && torch_reduce_bw(kQ, kH) == 512 && kH / 4 == 1792 && kNormHalfBytes == 2 * 896 * 4,
      "input norm reduce layout (Q=1: one 512-lane torch block over 1792 float4 vectors)");
  float a[4] = {
      0.f, 0.f, 0.f,
      0.f}; // torch lane tid:       vectors tid, tid+512 (chunk A), tid+1024, tid+1536 (chunk B)
  float b[4] = {
      0.f, 0.f, 0.f,
      0.f}; // torch lane tid + 256: vectors tid+256 (A), tid+768 (A iff tid < 128), tid+1280 (B)
  mbar_wait(barA, 0);
  norm_acc4(a, q4, tid);
  norm_acc4(a, q4, tid + 512);
  norm_acc4(b, q4, tid + 256);
  if (tid < 128)
    norm_acc4(b, q4, tid + 768);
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

// `xq_out` / `xq_scales_out` (nullable, uniform): the public copy of xq (rows < kQ), written with
// the same bytes as the arena publish; the one-row scale table is compact in both public and arena
// storage.
__device__ __forceinline__ void
norm_quant_publish_attn_staged(float eps, int tok, int slice, uint32_t epoch, uint8_t *arena,
                               __nv_bfloat16 *__restrict__ residual_out,
                               uint8_t *__restrict__ xq_out, uint8_t *__restrict__ xq_scales_out,
                               uint8_t *smem, uint32_t barA, uint32_t barB, int tid, int lane,
                               int warp) {
  float *red = reinterpret_cast<float *>(
      smem + kFoldOff); // 257 floats (256 lane partials + rs), disjoint from the staged rows
  const __nv_bfloat16 *x_s = reinterpret_cast<const __nv_bfloat16 *>(smem + kNormXOff);
  const __nv_bfloat16 *r_s = reinterpret_cast<const __nv_bfloat16 *>(smem + kNormROff);
  const bool active = tid < kNormGroupsPerSlice * 8; // all 256 lanes apply the first 32 groups
  int local_g = tid >> 3;
  const int qlane = tid & 7, q = 4 * qlane;
  int g = slice * kNormGroupsPerSlice + local_g;
  float z0, z1, z2, z3, w0, w1, w2, w3;
  const auto prep = [&]() { // z = RN(x + r) (identical RN adds), residual publish, gamma weights
    const uint2 a = *reinterpret_cast<const uint2 *>(x_s + g * 32 + q);
    const uint2 b = *reinterpret_cast<const uint2 *>(r_s + g * 32 + q);
    z0 = __fadd_rn(bf16_lo(a.x), bf16_lo(b.x));
    z1 = __fadd_rn(bf16_hi(a.x), bf16_hi(b.x));
    z2 = __fadd_rn(bf16_lo(a.y), bf16_lo(b.y));
    z3 = __fadd_rn(bf16_hi(a.y), bf16_hi(b.y));
    if (tok < kQ) // public residual_out row of the live token only
      *reinterpret_cast<uint2 *>(residual_out + size_t(tok) * kH + g * 32 + q) =
          make_uint2(pack_bf16x2(z0, z1), pack_bf16x2(z2, z3));
    const uint2 gg =
        *reinterpret_cast<const uint2 *>(smem + kNormGOff + (uint32_t(local_g) * 32 + q) * 2);
    w0 = __fadd_rn(1.f, bf16_lo(gg.x));
    w1 = __fadd_rn(1.f, bf16_hi(gg.x));
    w2 = __fadd_rn(1.f, bf16_lo(gg.y));
    w3 = __fadd_rn(1.f, bf16_hi(gg.y));
  };
  // Q = 1: every consumer thread carries two of the 512 torch lanes (the Q = 8 parent's 64-lane
  // form used warps 0..1 only).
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
  const auto quantize_publish = [&]() {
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
    // Each writer publishes both MMA words, exact scale and current epoch in
    // one atomic record. Public logical xq below receives the same word.
    const uint32_t partner = __shfl_xor_sync(0xffffffffu, word, 4);
    const uint32_t scale = __float_as_uint(ue8m0_to_f32(sbyte));
    static_assert(kQ == 1 && kMmaTok == 8, "single-row projection broadcast");
    if (qlane < 4)
      st_rec(arena + arena::kXqAttn + (size_t(g) * 4 + qlane) * kRecBytes, word, partner, scale,
             epoch);
    if (xq_out != nullptr &&
        tok < kQ) { // public xq outputs of the live token (same bytes; token-major scale table)
      *reinterpret_cast<uint32_t *>(xq_out + size_t(tok) * kH + g * 32 + q) = word;
      if (qlane == 0)
        xq_scales_out[size_t(tok) * kG + g] = sbyte;
    }
  };
  if (active)
    quantize_publish();
  // Both waves read immutable staged inputs and publish disjoint records.
  // Keep the whole-record epoch publication and all local barriers.
  local_g += kConsumerThreads / 8;
  g += kConsumerThreads / 8;
  if (local_g < kNormGroupsPerSlice) { // 192 lanes: six complete active warps
    prep();
    quantize_publish();
  }
  consumer_sync();
}

} // namespace proj
} // namespace m3
