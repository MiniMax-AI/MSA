#pragma once
#include "ia_m3_mma.cuh"
#include "ia_m3_quant.cuh"
#include "ia_m3_ring.cuh"

namespace m3ia {
namespace proj {

constexpr uint32_t kActStride = kH + 16;
constexpr uint32_t kActOff = 0;
constexpr uint32_t kActScaleOff = kMmaTok * kActStride;
constexpr uint32_t kPrivateScaleF32Off = 4;
constexpr uint32_t kRedOff = kActScaleOff + kG * kMmaTok;
constexpr uint32_t kFoldOff = kRedOff + 128;
constexpr uint32_t kPublishOff = kFoldOff + kConsumerWarps * kMmaTok * kProjRowsPerCta * 4;
constexpr uint32_t kScratchBytes = kPublishOff + kMmaTok * kProjRowsPerCta * 2;
static_assert(kScratchBytes <= kOpScratchBytes, "proj scratch fits");
static_assert(kQ == 1 && (kActScaleOff & 7u) == 0u && kPrivateScaleF32Off + sizeof(uint32_t) <= kMmaTok,
              "Q=1 private scale record is aligned and occupies only padded token bytes");

constexpr int kNormSlices = 8;
constexpr int kNormGroupsPerSlice = kG / kNormSlices;
static_assert(kNormGroupsPerSlice * kNormSlices == kG, "NORM groups divide evenly across slices");

__device__ __forceinline__ int mx_exponent_bf16_bits(uint32_t b) {
  const int be = int((b >> 7) & 0xffu);
  if (be == 0)
    return -127;
  int e = (be - 127) - 8 + int((b & 0x7fu) > 0x60u);
  return e < -127 ? -127 : (e > 127 ? 127 : e);
}

constexpr uint32_t kNormXOff = uint32_t(kH);
constexpr uint32_t kNormROff = kNormXOff + uint32_t(kH) * 2;
constexpr uint32_t kNormGOff = kNormROff + uint32_t(kH) * 2;
static_assert(kNormXOff >= kActOff + uint32_t(kQ) * uint32_t(kH),
              "staged rows are disjoint from the token payload rows the norm writes into the same image");
constexpr uint32_t kNormGammaBytes = uint32_t(kNormGroupsPerSlice) * 32 * 2;
constexpr uint32_t kNormStageBytes = kNormGOff + kNormGammaBytes;
static_assert(kNormStageBytes <= kActScaleOff, "NORM staged rows fit below the act scale table");

constexpr uint32_t kNormFullGammaBytes = uint32_t(kH) * 2;
constexpr uint32_t kNormFullStageBytes = kNormGOff + kNormFullGammaBytes;
static_assert(kNormFullStageBytes <= kActScaleOff,
              "single-CTA NORM rows fit below the act scale table");

constexpr uint32_t kNormHalfBytes = uint32_t(kH);

__device__ __forceinline__ void norm_stage_issue_full(const __nv_bfloat16 *__restrict__ x,
                                                    const __nv_bfloat16 *__restrict__ residual,
                                                    const __nv_bfloat16 *__restrict__ gamma, int tok, uint8_t *smem,
                                                    uint32_t barA, uint32_t barB) {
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

constexpr int kNormVec16 = kH * 2 / 16;
struct A0Lsu {
  uint4 v[3][4];
};
template <int kRows>
__device__ __forceinline__ void norm_lsu_load(A0Lsu &s, const __nv_bfloat16 *row0,
                                              const __nv_bfloat16 *row1, const __nv_bfloat16 *row2,
                                              int tid) {
  const uint4 *src[3] = {reinterpret_cast<const uint4 *>(row0), reinterpret_cast<const uint4 *>(row1),
                         reinterpret_cast<const uint4 *>(row2)};
#pragma unroll
  for (int k = 0; k < kRows; ++k) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int i = tid + j * kConsumerThreads;
      if (i < kNormVec16)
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

__device__ __forceinline__ void norm_lsu_load_full(A0Lsu &s, const __nv_bfloat16 *x,
                                                   const __nv_bfloat16 *residual,
                                                   const __nv_bfloat16 *gamma, int tid) {
  norm_lsu_load<3>(s, x, residual, gamma, tid);
}
__device__ __forceinline__ void norm_lsu_store_full(const A0Lsu &s, uint8_t *smem, int tid) {
  norm_lsu_store<3>(s, smem, kNormXOff, kNormROff, kNormGOff, tid);
}
static_assert(kNormVec16 * 16 == int(kNormFullGammaBytes) && kNormVec16 <= 4 * kConsumerThreads,
              "LSU staging: four 16-byte vectors per consumer thread cover a BF16 row");

__device__ __forceinline__ void norm_stage_issue_x_only(const __nv_bfloat16 *__restrict__ x,
                                                      const __nv_bfloat16 *__restrict__ gamma, int tok, uint8_t *smem,
                                                      uint32_t barA, uint32_t barB) {
  const __nv_bfloat16 *xr = x + size_t(tok) * kH;
  mbar_arrive_expect_tx(barA, kNormHalfBytes);
  bulk_g2s(smem_u32(smem + kNormXOff), xr, kNormHalfBytes, barA);
  mbar_arrive_expect_tx(barB, kNormHalfBytes + kNormFullGammaBytes);
  bulk_g2s(smem_u32(smem + kNormXOff + kNormHalfBytes), xr + kH / 2, kNormHalfBytes, barB);
  bulk_g2s(smem_u32(smem + kNormGOff), gamma, kNormFullGammaBytes, barB);
}

template <class Q4>
__device__ __forceinline__ void norm_acc4(float (&a)[4], const Q4 &q4, int vec) {
  const float4 v = q4(vec);
  add2_rn(a[0], a[1], v.x, v.y, a[0], a[1]);
  add2_rn(a[2], a[3], v.z, v.w, a[2], a[3]);
}

template <class Q4>
__device__ __forceinline__ float torch_lane512_partial(const Q4 &q4, uint32_t barA, uint32_t barB, int tid) {
  static_assert(
      kQ == 1 && torch_reduce_bw(kQ, kH) == 512 && kH / 4 == 1792 && kNormHalfBytes == 2 * 896 * 4,
      "input norm reduce layout (Q=1: one 512-lane torch block over 1792 float4 vectors)");
  float a[4] = {0.f, 0.f, 0.f, 0.f};
  float b[4] = {0.f, 0.f, 0.f, 0.f};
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
  return __fadd_rn(pa, pb);
}

__device__ __forceinline__ float torch_rs_from_256(const float *red, float eps, int lane) {
  const float s2a = __fadd_rn(red[lane], red[lane + 128]);
  const float s2b = __fadd_rn(red[lane + 32], red[lane + 160]);
  const float s2c = __fadd_rn(red[lane + 64], red[lane + 192]);
  const float s2d = __fadd_rn(red[lane + 96], red[lane + 224]);
  const float s3a = __fadd_rn(s2a, s2c);
  const float s3b = __fadd_rn(s2b, s2d);
  const float s4 = __fadd_rn(s3a, s3b);
  const float mean = torch_tree_mean<kH>(s4, lane);
  return gemma_rs_mean(mean, eps);
}


// pg0 / npg: the groups of K-pages pg0 .. pg0 + npg - 1 (mod kProjPages) only (a PROJ CTA's own pages; every
// written group is computed exactly as in the full row, which is pg0 = 0, npg = kProjPages).
template <bool kPrivateScaleSidecar, bool kResidualAdd>
__device__ __forceinline__ void
norm_quant_image_full(float eps, int tok, uint8_t *arena, __nv_bfloat16 *__restrict__ residual_out,
                      uint8_t *local_payload, uint8_t *local_scales, uint8_t *smem, uint32_t barA, uint32_t barB,
                      int tid, int lane, int warp, const __nv_bfloat16 *x_src = nullptr,
                      const __nv_bfloat16 *r_src = nullptr, int pg0 = 0, int npg = kProjPages) {
  static_assert(kProjPages * (kProjPageK / 32) == kG, "K pages of 32 groups tile the row");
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
  for (int i = tid >> 2; i < npg * (kProjPageK / 32); i += kConsumerThreads / 4) {
    const int pg = pg0 + i / (kProjPageK / 32);
    const int g = (pg >= kProjPages ? pg - kProjPages : pg) * (kProjPageK / 32) + i % (kProjPageK / 32);
    const int qlane = tid & 3;
    const int qh = 8 * qlane;
    uint32_t norm_word[4];
    uint32_t amax2 = 0u;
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
        float z0, z1, s0, s1, h0, h1, y0, y1;
        if constexpr (kResidualAdd) {
          add2_rn(bf16_lo(aw[j]), bf16_hi(aw[j]), bf16_lo(bw[j]), bf16_hi(bw[j]), z0, z1);
        } else {
          z0 = bf16_lo(aw[j]);
          z1 = bf16_hi(aw[j]);
        }
        residual_word[j] = pack_bf16x2(z0, z1);
        mul2_rn(z0, z1, rs, rs, s0, s1);
        add2_rn(1.f, 1.f, bf16_lo(gw[j]), bf16_hi(gw[j]), h0, h1);
        mul2_rn(s0, s1, h0, h1, y0, y1);
        norm_word[j] = pack_bf16x2(y0, y1);
        amax2 = max_u16x2(amax2, norm_word[j] & 0x7fff7fffu);
      }
      if (residual_out != nullptr)
        *reinterpret_cast<uint4 *>(residual_out + size_t(tok) * kH + g * 32 + qh) =
            make_uint4(residual_word[0], residual_word[1], residual_word[2], residual_word[3]);
    }
    uint32_t amax_bf = (amax2 & 0xffffu) > (amax2 >> 16) ? (amax2 & 0xffffu) : (amax2 >> 16);
    uint32_t other = __shfl_xor_sync(0xffffffffu, amax_bf, 1);
    amax_bf = amax_bf > other ? amax_bf : other;
    other = __shfl_xor_sync(0xffffffffu, amax_bf, 2);
    amax_bf = amax_bf > other ? amax_bf : other;
    const int e = mx_exponent_bf16_bits(amax_bf);
    const float mul = mx_scale_mul(e);
    uint32_t payload_pair[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float q0, q1;
      mul2_rn(bf16_lo(norm_word[j]), bf16_hi(norm_word[j]), mul, mul, q0, q1);
      payload_pair[j] = e4m3x2_from_f32(q0, q1);
    }
    const uint32_t mask = qmx_payload_mask(e);
    const uint2 word = make_uint2((payload_pair[0] | (payload_pair[1] << 16)) & mask,
                                  (payload_pair[2] | (payload_pair[3] << 16)) & mask);
    const uint8_t sbyte = uint8_t(mx_scale_byte(e));
    if (local_payload != nullptr) {
      *reinterpret_cast<uint2 *>(local_payload + size_t(tok) * kH + g * 32 + qh) = word;
      if (qlane == 0) {
        uint8_t *group_scales = local_scales + size_t(g) * kMmaTok;
        if constexpr (kPrivateScaleSidecar) {
          const uint64_t scale_record = uint64_t(sbyte) | (uint64_t(__float_as_uint(ue8m0_to_f32(sbyte))) << 32);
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
  }
  consumer_sync();
}

template <bool kPrivateScaleSidecar>
__device__ __forceinline__ void
norm_quant_publish_attn_full(float eps, int tok, uint8_t *arena, __nv_bfloat16 *__restrict__ residual_out,
                             uint8_t *local_payload, uint8_t *local_scales, bool publish_global, uint8_t *smem,
                             uint32_t barA, uint32_t barB, int tid, int lane, int warp) {
  norm_quant_image_full<kPrivateScaleSidecar, true>(eps, tok, publish_global ? arena : nullptr,
                                                    publish_global ? residual_out : nullptr, local_payload,
                                                    local_scales, smem, barA, barB, tid, lane, warp);
}

// x of a layer whose previous MoE skipped its TAIL (x_rec = this rank's MoE arena of the previous layer): the own
// 448-row slice of `x` (written by this rank's MoE OWNER CTAs, complete at griddepcontrol.wait) and the 15 remote
// slices as the epoch-tagged 16-B all-gather records the TAIL would have copied into `x` (same bytes). Residual and
// gamma rows as in norm_lsu_load_full. Every caller has passed griddepcontrol.wait.
constexpr int kXRecPerThread = (moe_ag::kRemoteRecs + kConsumerThreads - 1) / kConsumerThreads;
constexpr int kXOwnVec16 = kOwnerRows * 2 / 16;
static_assert(kXOwnVec16 <= kConsumerThreads && moe_ag::kRemoteRecs <= kXRecPerThread * kConsumerThreads,
              "one own-slice vector and at most kXRecPerThread records per consumer thread");
struct XRec {
  uint64_t lo[kXRecPerThread], hi[kXRecPerThread];
  uint4 own;
  uint32_t epoch;
  int rot;
};
// Poll order rotated by whole owner slices per CTA (record r is r + rot mod kRemoteRecs): the CTAs released together
// at the entry wait spread their first-pass / spin requests over the 15 owners' lines. Same records, same columns.
__device__ __forceinline__ int x_rec_rot(int r, int rot) {
  const int q = r + rot;
  return q < moe_ag::kRemoteRecs ? q : q - moe_ag::kRemoteRecs;
}
// Record r of the poll order: record rem = r mod kPerOwner of owner o = (rank + 1 + r / kPerOwner) mod kWorld, in
// part rem / kRecPerPart of the owner's slice at record j = rem mod kRecPerPart; its elements start at column
// o * kOwnerRows + part * 64 + kRecElems * j of x.
__device__ __forceinline__ const uint8_t *x_rec_ptr(const uint8_t *x_rec, int rank, uint32_t epoch, int r) {
  constexpr int kPerOwner = moe_ag::kParts * moe_ag::kRecPerPart;
  const int oi = r / kPerOwner;
  return x_rec + moe_ag::rec_off(epoch, (rank + 1 + oi) & (kWorld - 1), r - oi * kPerOwner);
}
__device__ __forceinline__ int x_rec_col(int rank, int r) {
  constexpr int kPerOwner = moe_ag::kParts * moe_ag::kRecPerPart;
  const int oi = r / kPerOwner, rem = r - oi * kPerOwner;
  const int part = rem / moe_ag::kRecPerPart, j = rem - part * moe_ag::kRecPerPart;
  return ((rank + 1 + oi) & (kWorld - 1)) * kOwnerRows + part * 64 + moe_ag::kRecElems * j;
}
// ep_s != nullptr: one thread loads MoE CTA `cta`'s epoch word (all 152 equal after the MoE grid), shared via ep_s.
// Gamma vector i belongs to K page i / 128; only pages pg0 .. pg0 + npg - 1 (mod kProjPages) are staged.
__device__ __forceinline__ bool gamma_vec_used(int i, int pg0, int npg) {
  const int d = i / (kProjPageK / 8) - pg0;
  return (d < 0 ? d + kProjPages : d) < npg;
}
__device__ __forceinline__ void x_rec_load(XRec &xr, A0Lsu &s, const __nv_bfloat16 *x, const __nv_bfloat16 *residual,
                                           const __nv_bfloat16 *gamma, const uint8_t *x_rec, int rank, int tid,
                                           volatile uint32_t *ep_s = nullptr, int cta = 0, int pg0 = 0,
                                           int npg = kProjPages) {
  // The MoE epoch word first: the record loads depend on it (parity slot), the row / own-slice loads do not.
  const uint32_t *ew = reinterpret_cast<const uint32_t *>(x_rec + moe_ag::kEpochMoe);
  xr.rot = (cta % (kWorld - 1)) * (moe_ag::kParts * moe_ag::kRecPerPart);
  if (ep_s == nullptr || tid == 0)
    xr.epoch = ld_relaxed_gpu(ep_s == nullptr ? ew : ew + cta);
  norm_lsu_load<1>(s, residual, residual, residual, tid);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int i = tid + j * kConsumerThreads;
    if (i < kNormVec16 && gamma_vec_used(i, pg0, npg))
      asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                   : "=r"(s.v[1][j].x), "=r"(s.v[1][j].y), "=r"(s.v[1][j].z), "=r"(s.v[1][j].w)
                   : "l"(reinterpret_cast<const uint4 *>(gamma) + i));
  }
  if (tid < kXOwnVec16)
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(xr.own.x), "=r"(xr.own.y), "=r"(xr.own.z), "=r"(xr.own.w)
                 : "l"(reinterpret_cast<const uint4 *>(x + size_t(rank) * kOwnerRows) + tid));
  if (ep_s != nullptr) {
    if (tid == 0)
      *ep_s = xr.epoch;
    consumer_sync();
    xr.epoch = *ep_s;
  }
#pragma unroll
  for (int k = 0; k < kXRecPerThread; ++k) {
    const int r = tid + k * kConsumerThreads;
    if (r < moe_ag::kRemoteRecs)
      ld_rec(x_rec_ptr(x_rec, rank, xr.epoch, x_rec_rot(r, xr.rot)), xr.lo[k], xr.hi[k]);
  }
}
__device__ __forceinline__ void x_rec_store(XRec &xr, const A0Lsu &s, const uint8_t *x_rec, int rank, uint8_t *smem,
                                            int tid, int pg0 = 0, int npg = kProjPages) {
  norm_lsu_store<1>(s, smem, kNormROff, kNormROff, kNormROff, tid);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int i = tid + j * kConsumerThreads;
    if (i < kNormVec16 && gamma_vec_used(i, pg0, npg))
      *reinterpret_cast<uint4 *>(smem + kNormGOff + uint32_t(i) * 16u) = s.v[1][j];
  }
  if (tid < kXOwnVec16)
    *reinterpret_cast<uint4 *>(smem + kNormXOff + uint32_t(rank * kOwnerRows) * 2u +
                               uint32_t(tid) * 16u) = xr.own;
  // Stale records (tag w3 other than xr.epoch: the owner's MoE OWNER CTAs have not published them yet): bit k of
  // `pending` marks record tid + 256 k. A pass re-reads every pending record before any tag is tested, so the re-reads
  // of one pass are in flight together; a record whose tag matches leaves the mask and is not read again, so lo / hi
  // keep the words that carried the matching tag. ld_rec is one 16-B ld.relaxed.sys.b128 (payload w0..w2 and tag w3
  // written by one st.relaxed.sys.b128, single-copy atomic), so a matching tag validates the payload with no acquire.
  // No barrier in the spin; the smem stores below start once every record of the thread is current.
  static_assert(kXRecPerThread <= 32, "one pending bit per record of the thread");
  uint32_t pending = 0u;
#pragma unroll
  for (int k = 0; k < kXRecPerThread; ++k)
    pending |= uint32_t(tid + k * kConsumerThreads < moe_ag::kRemoteRecs && uint32_t(xr.hi[k] >> 32) != xr.epoch) << k;
  while (pending) {
    uint32_t still = 0u;
#pragma unroll
    for (int k = 0; k < kXRecPerThread; ++k)
      if ((pending >> k) & 1u)
        ld_rec(x_rec_ptr(x_rec, rank, xr.epoch, x_rec_rot(tid + k * kConsumerThreads, xr.rot)), xr.lo[k], xr.hi[k]);
#pragma unroll
    for (int k = 0; k < kXRecPerThread; ++k)
      still |= uint32_t(((pending >> k) & 1u) && uint32_t(xr.hi[k] >> 32) != xr.epoch) << k;
    pending = still;
  }
#pragma unroll
  for (int k = 0; k < kXRecPerThread; ++k) {
    const int r = tid + k * kConsumerThreads;
    if (r < moe_ag::kRemoteRecs) {
      const int col = x_rec_col(rank, x_rec_rot(r, xr.rot));
      uint32_t *dst = reinterpret_cast<uint32_t *>(smem + kNormXOff + uint32_t(col) * 2u);
      dst[0] = uint32_t(xr.lo[k]);
      dst[1] = uint32_t(xr.lo[k] >> 32);
      if (col % 64 + 4 < 64)
        dst[2] = uint32_t(xr.hi[k]);
    }
  }
}

} // namespace proj
} // namespace m3ia
