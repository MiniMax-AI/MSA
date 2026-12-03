/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// PROJ + QKFIN: input RMSNorm and MXFP8 quantization (private per CTA), the QKV/QIKI
// MXFP8 GEMV over 16-row x 2048-K tiles, the ordered split-K partials, and the per-head
// finish (head RMSNorm, NeoX RoPE, E4M3 Q/QI, NVFP4 K/V/KI cache rows).
#pragma once

#include "../common/math.cuh"
#include "../common/pipe.cuh"

namespace attention_b1_2::ATTENTION_NS::proj {

// Consumer scratch layout (bytes).
constexpr uint32_t kSumsq = 0;    // f32 [8 warps]
constexpr uint32_t kFold = 1024;  // f32 [8 warps][16 rows][8 tokens]

__device__ __forceinline__ float *partial_ptr(const Params &p, int tile, int seg) {
  return reinterpret_cast<float *>(p.arena + arena::kProjPartial) +
         (size_t(tile) * kKSegs + seg) * (kTokens * kTileRows);  // [tok][row]
}

// ---- NORM ----------------------------------------------------------------------------
// CTA (token t, slice s): full-row RMS statistics of token t, then input RMSNorm (gamma form
// x * (1 + g), BF16 rounding) and dynamic MXFP8 of K slice s. The E4M3 bytes are stored in
// m16n8k32 B-fragment order: ((t * 192 + G) * 4 + sub) * 8 = {K 32G+4sub .. +3, 32G+16+4sub .. +3}.
// The slice's 6 blocks of 4 K32 groups are staged in shared memory (block-local word (G % 4) * 8 +
// 2 (part % 4) + part / 4, scales in word 32) and published as 11 tagged records per block.
constexpr uint32_t kNormStage = 1024;  // u32 [kNormSliceK / 128 blocks][33]
// The NORM CTA's input loads (its row's three vectors per thread, the quantized slice values and gamma), issued
// by the kernel before anything else: their latency overlaps the entry code.
struct NormIn {
  uint4 v[kHidden / 8 / kConsumerThreads];
  uint2 xv, gv;
};
__device__ __forceinline__ void norm_load(const Params &p, int token, int slice, int tid, NormIn &in) {
  const uint4 *row = reinterpret_cast<const uint4 *>(p.layer_input + size_t(token) * kHidden);
#pragma unroll
  for (int i = 0; i < kHidden / 8 / kConsumerThreads; ++i) in.v[i] = ldg_nc_128(row + tid + i * kConsumerThreads);
  const int group_local = tid >> 3, part = tid & 7;
  const int k = slice * kNormSliceK + group_local * 32 + part * 4;
  in.xv = make_uint2(0u, 0u);
  in.gv = make_uint2(0u, 0u);
  if (group_local < kNormSliceK / 32) {
    in.xv = ldg_nc_64(p.layer_input + size_t(token) * kHidden + k);
    in.gv = ldg_nc_64(p.input_norm + k);
  }
}
__device__ __forceinline__ void norm_slice(const Params &p, uint8_t *scratch, int token, int slice, const NormIn &in,
                                           int tid, int warp, int lane, uint32_t *tag_slot, uint32_t tag_in) {
  float *sumsq = reinterpret_cast<float *>(scratch + kSumsq);
  constexpr int kPer = kHidden / 8 / kConsumerThreads;  // 3 vectors per thread
  const uint4 (&v)[kPer] = in.v;
  // This thread's quantization group: 8 threads x 4 values each.
  const int group_local = tid >> 3, part = tid & 7;
  const bool quantizer = group_local < kNormSliceK / 32;
  const uint2 xv = in.xv, gv = in.gv;
  float acc = 0.f;
#pragma unroll
  for (int i = 0; i < kPer; ++i) {
    const uint32_t w[4] = {v[i].x, v[i].y, v[i].z, v[i].w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float lo = bf16_lo(w[j]), hi = bf16_hi(w[j]);
      acc = __fmaf_rn(lo, lo, acc);
      acc = __fmaf_rn(hi, hi, acc);
    }
  }
  acc = warp_sum(acc);
  if (lane == 0) sumsq[warp] = acc;
  if (tid == 0) *tag_slot = tag_in;  // the epoch, loaded by thread 0 at entry
  consumer_sync();
  const uint32_t tag = *tag_slot;
  float total = 0.f;
#pragma unroll
  for (int w = 0; w < kConsumerWarps; ++w) total = __fadd_rn(total, sumsq[w]);
  const float r = __frcp_rn(__fsqrt_rn(__fadd_rn(__fdiv_rn(total, float(kHidden)), p.input_eps)));
  if (quantizer) {
    const uint32_t xw[2] = {xv.x, xv.y}, gw[2] = {gv.x, gv.y};
    float y[4];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      y[2 * j] = bf16_round(__fmul_rn(__fmul_rn(bf16_lo(xw[j]), r), __fadd_rn(1.f, bf16_lo(gw[j]))));
      y[2 * j + 1] = bf16_round(__fmul_rn(__fmul_rn(bf16_hi(xw[j]), r), __fadd_rn(1.f, bf16_hi(gw[j]))));
    }
    float amax = fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3])));
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const uint32_t code = ue8m0_round_up_448(amax);
    const float inv = ue8m0_inverse(code);
    const uint32_t q = f32x4_to_e4m3x4(__fmul_rn(y[0], inv), __fmul_rn(y[1], inv),
                                       __fmul_rn(y[2], inv), __fmul_rn(y[3], inv));
    // part p holds K bytes 4p .. 4p+3 of the group: sub = p % 4, half = p / 4.
    uint32_t *stage = reinterpret_cast<uint32_t *>(scratch + kNormStage) + (group_local / 4) * 33;
    stage[(group_local % 4) * 8 + (part & 3) * 2 + (part >> 2)] = q;
    if (part == 0) reinterpret_cast<uint8_t *>(stage + 32)[group_local % 4] = uint8_t(code);
  }
  consumer_sync();
  constexpr int kBlocks = kNormSliceK / 128;  // 8
  // The plain image (read by the PROJ stage with bulk copies after its wait): thread 8 b + j < 64 stores payload
  // words 4 j .. 4 j + 3 of block b (16 bytes of the token row), threads 64 + b the block's four group codes into
  // the scale image ([K segment][token][64 groups]).
  if (tid < kBlocks * 8) {
    const int b = tid >> 3, j = tid & 7, block = slice * kBlocks + b;
    const uint32_t *w = reinterpret_cast<const uint32_t *>(scratch + kNormStage) + b * 33 + 4 * j;
    *reinterpret_cast<uint4 *>(p.arena + arena::kXqImg + size_t(token) * kHidden + block * 128 + j * 16) =
        make_uint4(w[0], w[1], w[2], w[3]);
  } else if (tid >= 64 && tid < 64 + kBlocks) {
    const int b = tid - 64, block = slice * kBlocks + b;
    const uint32_t *w = reinterpret_cast<const uint32_t *>(scratch + kNormStage) + b * 33;
    *reinterpret_cast<uint32_t *>(p.arena + arena::kXqImgSc + (size_t(block / 16) * kTokens + token) * (kTileK / 32) +
                                  (block % 16) * 4) = w[32];
  }
}

// MXFP8 B fragments of this warp's 256-wide K slice of segment `seg`, plus the UE8M0 scales
// of output tokens 2s and 2s+1 (s = lane % 4), from a fragment-ordered activation image. Token block
// nb (tokens 8 nb .. 8 nb + 7) of a multi-request image is the one at token0 = 8 nb.
struct BFrag {
  uint2 b[kGroupsPerWarp];
  uint2 scale_lo, scale_hi;
};
__device__ __forceinline__ void load_bfrag(const uint8_t *payload, const uint8_t *scales,
                                           int groups_per_row, int first_group, int lane, BFrag &f) {
  const int t = lane >> 2, s = lane & 3;
#pragma unroll
  for (int g = 0; g < kGroupsPerWarp; ++g)
    f.b[g] = ld_cg_64(payload + (size_t(t * groups_per_row + first_group + g) * 4 + s) * 8);
  f.scale_lo = ld_cg_64(scales + (2 * s) * groups_per_row + first_group);
  f.scale_hi = ld_cg_64(scales + (2 * s + 1) * groups_per_row + first_group);
}

// The same fragments from a shared-memory copy of the payload / scales (layout as in global).
// payload_row_bytes: the byte stride of the payload's token rows (>= groups_per_row * 32; padded rows avoid bank
// conflicts).
__device__ __forceinline__ void smem_bfrag(const uint8_t *payload, const uint8_t *scales, int groups_per_row,
                                           int payload_row_bytes, int first_group, int lane, BFrag &f, int token0 = 0) {
  const int t = token0 + (lane >> 2), s = token0 + (lane & 3) * 2;
#pragma unroll
  for (int g = 0; g < kGroupsPerWarp; ++g)
    f.b[g] = *reinterpret_cast<const uint2 *>(payload + size_t(t) * payload_row_bytes +
                                              (size_t(first_group + g) * 4 + (lane & 3)) * 8);
  f.scale_lo = *reinterpret_cast<const uint2 *>(scales + s * groups_per_row + first_group);
  f.scale_hi = *reinterpret_cast<const uint2 *>(scales + (s + 1) * groups_per_row + first_group);
}

// UE8M0 weight scales of rows m0 = 16 * tile + lane / 4 and m0 + 8 for this warp's two
// 128-K chunks, read from the 128x4-swizzled scale layout (one u32 = four K32 groups).
__device__ __forceinline__ void load_weight_scales(const uint8_t *sf, int k_row_bytes, int tile,
                                                   int k_first_chunk, int lane, uint32_t (&w)[2][2]) {
  const int block_bytes = (k_row_bytes / 128) * 512;  // one 128-row block
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int m = tile * kTileRows + (lane >> 2) + 8 * h;
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const size_t off = size_t(m >> 7) * block_bytes + size_t(k_first_chunk + c) * 512 +
                         (m & 31) * 16 + ((m & 127) >> 5) * 4;
      w[h][c] = ldg_nc_u32(sf + off);  // issued here even when the first use follows a poll loop
    }
  }
}

// The B fragments of a CTA's activation unpacked to f16 once (they are the same for every tile
// of the CTA), with the activation UE8M0 scales of tokens 2s / 2s+1 as floats.
struct BFragH {
  HalfB b[kGroupsPerWarp];
  float sb0[kGroupsPerWarp], sb1[kGroupsPerWarp];
};
__device__ __forceinline__ void unpack_bfrag(const BFrag &f, BFragH &h) {
#pragma unroll
  for (int g = 0; g < kGroupsPerWarp; ++g) h.b[g] = half_b(f.b[g].x, f.b[g].y);
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    const uint32_t lo[2] = {f.scale_lo.x, f.scale_lo.y}, hi[2] = {f.scale_hi.x, f.scale_hi.y};
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int gg = 4 * c + g;
      h.sb0[gg] = g == 0 ? ue8m0_byte_to_f32<0>(lo[c]) : g == 1 ? ue8m0_byte_to_f32<1>(lo[c])
                : g == 2 ? ue8m0_byte_to_f32<2>(lo[c]) : ue8m0_byte_to_f32<3>(lo[c]);
      h.sb1[gg] = g == 0 ? ue8m0_byte_to_f32<0>(hi[c]) : g == 1 ? ue8m0_byte_to_f32<1>(hi[c])
                : g == 2 ? ue8m0_byte_to_f32<2>(hi[c]) : ue8m0_byte_to_f32<3>(hi[c]);
    }
  }
}
template <int k>
__device__ __forceinline__ float sa_of(uint32_t w) { return ue8m0_byte_to_f32<k>(w); }

// tile_gemv with the unpacked activation: the same two HMMAs per K32 group as the ptxas lowering of
// the e4m3 MMA (minus its zero-add), the same RN(sa * sb) and FMA per group, in the same order.
// NB token blocks of 8 share the weight fragments (one per request).
template <int NB>
__device__ __forceinline__ void tile_gemv_h(uint32_t tile_smem, const uint32_t (&sfw)[2][2],
                                            const BFragH (&f)[NB], int warp, int lane, float (&run)[NB][4]) {
#pragma unroll
  for (int nb = 0; nb < NB; ++nb) run[nb][0] = run[nb][1] = run[nb][2] = run[nb][3] = 0.f;
#pragma unroll
  for (int g = 0; g < kGroupsPerWarp; ++g) {
    const uint4 a = weight_a_frag(tile_smem, warp * 2 + g / 4, g % 4, lane);
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
      float d[4] = {0.f, 0.f, 0.f, 0.f};
      qmma_h(d, a, f[nb].b[g]);
      const uint32_t w0 = sfw[0][g / 4], w1 = sfw[1][g / 4];
      const float sa0 = (g % 4) == 0 ? sa_of<0>(w0) : (g % 4) == 1 ? sa_of<1>(w0) : (g % 4) == 2 ? sa_of<2>(w0) : sa_of<3>(w0);
      const float sa1 = (g % 4) == 0 ? sa_of<0>(w1) : (g % 4) == 1 ? sa_of<1>(w1) : (g % 4) == 2 ? sa_of<2>(w1) : sa_of<3>(w1);
      scaled_accumulate4(run[nb], d, sa0, sa1, f[nb].sb0[g], f[nb].sb1[g]);
    }
  }
}

// T tiles in one interleaved pass (independent HMMA / scale chains per tile for latency hiding);
// per tile the arithmetic and its order are exactly those of tile_gemv_h.
template <int T, int NB>
__device__ __forceinline__ void tiles_gemv_h(const uint32_t (&slot)[T], const uint32_t (&sfw)[T][2][2],
                                             const BFragH (&f)[NB], int warp, int lane, float (&run)[T][NB][4]) {
#pragma unroll
  for (int t = 0; t < T; ++t)
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) run[t][nb][0] = run[t][nb][1] = run[t][nb][2] = run[t][nb][3] = 0.f;
#pragma unroll
  for (int g = 0; g < kGroupsPerWarp; ++g) {
    uint4 a[T];
#pragma unroll
    for (int t = 0; t < T; ++t) a[t] = weight_a_frag(slot[t], warp * 2 + g / 4, g % 4, lane);
#pragma unroll
    for (int t = 0; t < T; ++t) {
#pragma unroll
      for (int nb = 0; nb < NB; ++nb) {
        float d[4] = {0.f, 0.f, 0.f, 0.f};
        qmma_h(d, a[t], f[nb].b[g]);
        const uint32_t w0 = sfw[t][0][g / 4], w1 = sfw[t][1][g / 4];
        const float sa0 = (g % 4) == 0 ? sa_of<0>(w0) : (g % 4) == 1 ? sa_of<1>(w0) : (g % 4) == 2 ? sa_of<2>(w0) : sa_of<3>(w0);
        const float sa1 = (g % 4) == 0 ? sa_of<0>(w1) : (g % 4) == 1 ? sa_of<1>(w1) : (g % 4) == 2 ? sa_of<2>(w1) : sa_of<3>(w1);
        scaled_accumulate4(run[t][nb], d, sa0, sa1, f[nb].sb0[g], f[nb].sb1[g]);
      }
    }
  }
}

// tiles_gemv_h as a rolled loop over the eight K32 groups (one-shot code stays small): the activation
// fragment of group g is read from its shared-memory image and unpacked inside the loop; per tile the
// arithmetic and its order are exactly those of tile_gemv_h.
template <int T>
__device__ __forceinline__ void tiles_gemv_rolled(const uint32_t (&slot)[T], const uint32_t (&sfw)[T][2][2],
                                                  const uint8_t *payload, const uint8_t *scales, int groups_per_row,
                                                  int warp, int lane, float (&run)[T][4]) {
  const int t = lane >> 2, s = lane & 3, first = warp * kGroupsPerWarp;
  const uint8_t *bp = payload + (size_t(t * groups_per_row + first) * 4 + s) * 8;
  const uint8_t *s0p = scales + (2 * s) * groups_per_row + first, *s1p = scales + (2 * s + 1) * groups_per_row + first;
#pragma unroll
  for (int k = 0; k < T; ++k) run[k][0] = run[k][1] = run[k][2] = run[k][3] = 0.f;
#pragma unroll 1
  for (int g = 0; g < kGroupsPerWarp; ++g) {
    const uint2 braw = *reinterpret_cast<const uint2 *>(bp + g * 32);
    const HalfB b = half_b(braw.x, braw.y);
    const float sb0 = ue8m0_to_f32(s0p[g]), sb1 = ue8m0_to_f32(s1p[g]);
    const int shift = (g & 3) * 8;
    uint4 a[T];
#pragma unroll
    for (int k = 0; k < T; ++k) a[k] = weight_a_frag(slot[k], warp * 2 + (g >> 2), g & 3, lane);
#pragma unroll
    for (int k = 0; k < T; ++k) {
      float d[4] = {0.f, 0.f, 0.f, 0.f};
      qmma_h(d, a[k], b);
      const uint32_t w0 = g < 4 ? sfw[k][0][0] : sfw[k][0][1], w1 = g < 4 ? sfw[k][1][0] : sfw[k][1][1];
      const float sa0 = ue8m0_to_f32((w0 >> shift) & 0xffu), sa1 = ue8m0_to_f32((w1 >> shift) & 0xffu);
      scaled_accumulate4(run[k], d, sa0, sa1, sb0, sb1);
    }
  }
}

// This warp's A fragments of a tile unpacked to f16 into a private shared-memory image (8 KB per warp:
// [group][lo / hi half][lane] uint4, conflict-free), built ahead of the GEMV in an idle window.
__device__ __forceinline__ void stage_tile_a_f16(uint32_t tile_smem, uint32_t image, int warp, int lane) {
#pragma unroll
  for (int g = 0; g < kGroupsPerWarp; ++g) {
    const uint4 a = weight_a_frag(tile_smem, warp * 2 + g / 4, g % 4, lane);
    sts_128(image + uint32_t(g * 2) * 512u + uint32_t(lane) * 16u,
            make_uint4(f16_lo(a.x), f16_lo(a.y), f16_lo(a.z), f16_lo(a.w)));
    sts_128(image + uint32_t(g * 2 + 1) * 512u + uint32_t(lane) * 16u,
            make_uint4(f16_hi(a.x), f16_hi(a.y), f16_hi(a.z), f16_hi(a.w)));
  }
}
// tiles_gemv_h with tile 0's A operand read from its f16 image (stage_tile_a_f16): per tile the
// same HMMA pairs, scales and order.
template <int T, int NB>
__device__ __forceinline__ void tiles_gemv_h_pre0(const uint32_t (&slot)[T], uint32_t image0,
                                                  const uint32_t (&sfw)[T][2][2], const BFragH (&f)[NB], int warp,
                                                  int lane, float (&run)[T][NB][4]) {
#pragma unroll
  for (int t = 0; t < T; ++t)
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) run[t][nb][0] = run[t][nb][1] = run[t][nb][2] = run[t][nb][3] = 0.f;
#pragma unroll
  for (int g = 0; g < kGroupsPerWarp; ++g) {
    uint4 a[T];
#pragma unroll
    for (int t = 1; t < T; ++t) a[t] = weight_a_frag(slot[t], warp * 2 + g / 4, g % 4, lane);
    const uint4 lo = lds_128(image0 + uint32_t(g * 2) * 512u + uint32_t(lane) * 16u);
    const uint4 hi = lds_128(image0 + uint32_t(g * 2 + 1) * 512u + uint32_t(lane) * 16u);
#pragma unroll
    for (int t = 0; t < T; ++t) {
#pragma unroll
      for (int nb = 0; nb < NB; ++nb) {
        float d[4] = {0.f, 0.f, 0.f, 0.f};
        if (t == 0) {
          hmma16816(d, lo.x, lo.y, lo.z, lo.w, f[nb].b[g].lo[0], f[nb].b[g].lo[1]);
          hmma16816(d, hi.x, hi.y, hi.z, hi.w, f[nb].b[g].hi[0], f[nb].b[g].hi[1]);
        } else {
          qmma_h(d, a[t], f[nb].b[g]);
        }
        const uint32_t w0 = sfw[t][0][g / 4], w1 = sfw[t][1][g / 4];
        const float sa0 = (g % 4) == 0 ? sa_of<0>(w0) : (g % 4) == 1 ? sa_of<1>(w0) : (g % 4) == 2 ? sa_of<2>(w0) : sa_of<3>(w0);
        const float sa1 = (g % 4) == 0 ? sa_of<0>(w1) : (g % 4) == 1 ? sa_of<1>(w1) : (g % 4) == 2 ? sa_of<2>(w1) : sa_of<3>(w1);
        scaled_accumulate4(run[t][nb], d, sa0, sa1, f[nb].sb0[g], f[nb].sb1[g]);
      }
    }
  }
}

// (payload rows payload_row_bytes apart: the padded O image.)
// tiles_gemv_h_pre0 with the activation B fragments read from their shared-memory image (layout of
// smem_bfrag) and unpacked per K32 group inside the unrolled loop instead of all up front: the same HMMA
// pairs, RN(sa * sb) and FMAs in the same (group, tile, block) order, with far fewer registers live (the
// eight groups' unpacked fragments of both token blocks), so the groups' chains overlap.
template <int T, int NB>
__device__ __forceinline__ void tiles_gemv_hb_pre0(const uint32_t (&slot)[T], uint32_t image0,
                                                   const uint32_t (&sfw)[T][2][2], const uint8_t *payload,
                                                   const uint8_t *scales, int groups_per_row, int payload_row_bytes,
                                                   int warp, int lane,
                                                   float (&run)[T][NB][4]) {
  const int first_group = warp * kGroupsPerWarp;
  uint2 sw0[NB], sw1[NB];  // activation UE8M0 bytes of tokens 2s / 2s + 1 of block nb, groups first .. first + 7
#pragma unroll
  for (int nb = 0; nb < NB; ++nb) {
    const int s = kRows * nb + (lane & 3) * 2;
    sw0[nb] = *reinterpret_cast<const uint2 *>(scales + s * groups_per_row + first_group);
    sw1[nb] = *reinterpret_cast<const uint2 *>(scales + (s + 1) * groups_per_row + first_group);
  }
#pragma unroll
  for (int t = 0; t < T; ++t)
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) run[t][nb][0] = run[t][nb][1] = run[t][nb][2] = run[t][nb][3] = 0.f;
#pragma unroll
  for (int g = 0; g < kGroupsPerWarp; ++g) {
    HalfB bh[NB];
    float sb0[NB], sb1[NB];
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
      const int tok = kRows * nb + (lane >> 2);
      const uint2 raw = *reinterpret_cast<const uint2 *>(
          payload + size_t(tok) * payload_row_bytes + (size_t(first_group + g) * 4 + (lane & 3)) * 8);
      bh[nb] = half_b(raw.x, raw.y);
      const uint32_t w0 = g < 4 ? sw0[nb].x : sw0[nb].y, w1 = g < 4 ? sw1[nb].x : sw1[nb].y;
      sb0[nb] = (g % 4) == 0 ? sa_of<0>(w0) : (g % 4) == 1 ? sa_of<1>(w0) : (g % 4) == 2 ? sa_of<2>(w0) : sa_of<3>(w0);
      sb1[nb] = (g % 4) == 0 ? sa_of<0>(w1) : (g % 4) == 1 ? sa_of<1>(w1) : (g % 4) == 2 ? sa_of<2>(w1) : sa_of<3>(w1);
    }
    uint4 a[T];
#pragma unroll
    for (int t = 1; t < T; ++t) a[t] = weight_a_frag(slot[t], warp * 2 + g / 4, g % 4, lane);
    const uint4 lo = lds_128(image0 + uint32_t(g * 2) * 512u + uint32_t(lane) * 16u);
    const uint4 hi = lds_128(image0 + uint32_t(g * 2 + 1) * 512u + uint32_t(lane) * 16u);
#pragma unroll
    for (int t = 0; t < T; ++t) {
#pragma unroll
      for (int nb = 0; nb < NB; ++nb) {
        float d[4] = {0.f, 0.f, 0.f, 0.f};
        if (t == 0) {
          hmma16816(d, lo.x, lo.y, lo.z, lo.w, bh[nb].lo[0], bh[nb].lo[1]);
          hmma16816(d, hi.x, hi.y, hi.z, hi.w, bh[nb].hi[0], bh[nb].hi[1]);
        } else {
          qmma_h(d, a[t], bh[nb]);
        }
        const uint32_t w0 = sfw[t][0][g / 4], w1 = sfw[t][1][g / 4];
        const float sa0 = (g % 4) == 0 ? sa_of<0>(w0) : (g % 4) == 1 ? sa_of<1>(w0) : (g % 4) == 2 ? sa_of<2>(w0) : sa_of<3>(w0);
        const float sa1 = (g % 4) == 0 ? sa_of<0>(w1) : (g % 4) == 1 ? sa_of<1>(w1) : (g % 4) == 2 ? sa_of<2>(w1) : sa_of<3>(w1);
        scaled_accumulate4(run[t][nb], d, sa0, sa1, sb0[nb], sb1[nb]);
      }
    }
  }
}

// A fragments of this warp's K slice of a Wo tile unpacked to f16 in registers (exactly the e4m3 -> f16
// conversions qmma_h performs; volatile, so they stay ahead of a following poll loop): [group][4 registers] of
// the first / second HMMA of each K32 group's pair.
struct TileAH {
  uint32_t lo[kGroupsPerWarp][4], hi[kGroupsPerWarp][4];
};
__device__ __forceinline__ uint32_t e4m3x2_to_f16x2_pinned(uint32_t two) {
  uint32_t packed;
  asm volatile("{\n\t.reg .b16 v;\n\tmov.b16 v, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, v;\n\t}" : "=r"(packed) : "h"(uint16_t(two)));
  return packed;
}
__device__ __forceinline__ void tile_a_f16_regs(uint32_t tile_smem, int warp, int lane, TileAH &h) {
#pragma unroll
  for (int g = 0; g < kGroupsPerWarp; ++g) {
    const uint4 a = weight_a_frag(tile_smem, warp * 2 + g / 4, g % 4, lane);
    const uint32_t w[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      h.lo[g][i] = e4m3x2_to_f16x2_pinned(w[i] & 0xffffu);
      h.hi[g][i] = e4m3x2_to_f16x2_pinned(w[i] >> 16);
    }
  }
}
// tiles_gemv_hb_pre0 for three tiles with tile 1's A operand already unpacked in registers (tile_a_f16_regs; two
// requests keep only one such tile live across their larger O-record poll): tile 0 from its f16 image, tile 2
// from its ring slot. Per (tile, token block) the same HMMA pairs, RN(sa * sb) and FMAs in the same (group, tile,
// block) order.
template <int NB>
__device__ __forceinline__ void tiles_gemv_hb_pre1(uint32_t slot2, uint32_t image0, const TileAH &ah1,
                                                   const uint32_t (&sfw)[3][2][2], const uint8_t *payload,
                                                   const uint8_t *scales, int groups_per_row, int payload_row_bytes,
                                                   int warp, int lane, float (&run)[3][NB][4]) {
  const int first_group = warp * kGroupsPerWarp;
  uint2 sw0[NB], sw1[NB];  // activation UE8M0 bytes of tokens 2s / 2s + 1 of block nb, groups first .. first + 7
#pragma unroll
  for (int nb = 0; nb < NB; ++nb) {
    const int s = kRows * nb + (lane & 3) * 2;
    sw0[nb] = *reinterpret_cast<const uint2 *>(scales + s * groups_per_row + first_group);
    sw1[nb] = *reinterpret_cast<const uint2 *>(scales + (s + 1) * groups_per_row + first_group);
  }
#pragma unroll
  for (int t = 0; t < 3; ++t)
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) run[t][nb][0] = run[t][nb][1] = run[t][nb][2] = run[t][nb][3] = 0.f;
#pragma unroll
  for (int g = 0; g < kGroupsPerWarp; ++g) {
    HalfB bh[NB];
    float sb0[NB], sb1[NB];
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
      const int tok = kRows * nb + (lane >> 2);
      const uint2 raw = *reinterpret_cast<const uint2 *>(
          payload + size_t(tok) * payload_row_bytes + (size_t(first_group + g) * 4 + (lane & 3)) * 8);
      bh[nb] = half_b(raw.x, raw.y);
      const uint32_t w0 = g < 4 ? sw0[nb].x : sw0[nb].y, w1 = g < 4 ? sw1[nb].x : sw1[nb].y;
      sb0[nb] = (g % 4) == 0 ? sa_of<0>(w0) : (g % 4) == 1 ? sa_of<1>(w0) : (g % 4) == 2 ? sa_of<2>(w0) : sa_of<3>(w0);
      sb1[nb] = (g % 4) == 0 ? sa_of<0>(w1) : (g % 4) == 1 ? sa_of<1>(w1) : (g % 4) == 2 ? sa_of<2>(w1) : sa_of<3>(w1);
    }
    const uint4 a2 = weight_a_frag(slot2, warp * 2 + g / 4, g % 4, lane);
    const uint4 lo = lds_128(image0 + uint32_t(g * 2) * 512u + uint32_t(lane) * 16u);
    const uint4 hi = lds_128(image0 + uint32_t(g * 2 + 1) * 512u + uint32_t(lane) * 16u);
#pragma unroll
    for (int t = 0; t < 3; ++t) {
#pragma unroll
      for (int nb = 0; nb < NB; ++nb) {
        float d[4] = {0.f, 0.f, 0.f, 0.f};
        if (t == 0) {
          hmma16816(d, lo.x, lo.y, lo.z, lo.w, bh[nb].lo[0], bh[nb].lo[1]);
          hmma16816(d, hi.x, hi.y, hi.z, hi.w, bh[nb].hi[0], bh[nb].hi[1]);
        } else if (t == 1) {
          hmma16816(d, ah1.lo[g][0], ah1.lo[g][1], ah1.lo[g][2], ah1.lo[g][3], bh[nb].lo[0], bh[nb].lo[1]);
          hmma16816(d, ah1.hi[g][0], ah1.hi[g][1], ah1.hi[g][2], ah1.hi[g][3], bh[nb].hi[0], bh[nb].hi[1]);
        } else {
          qmma_h(d, a2, bh[nb]);
        }
        const uint32_t w0 = sfw[t][0][g / 4], w1 = sfw[t][1][g / 4];
        const float sa0 = (g % 4) == 0 ? sa_of<0>(w0) : (g % 4) == 1 ? sa_of<1>(w0) : (g % 4) == 2 ? sa_of<2>(w0) : sa_of<3>(w0);
        const float sa1 = (g % 4) == 0 ? sa_of<0>(w1) : (g % 4) == 1 ? sa_of<1>(w1) : (g % 4) == 2 ? sa_of<2>(w1) : sa_of<3>(w1);
        scaled_accumulate4(run[t][nb], d, sa0, sa1, sb0[nb], sb1[nb]);
      }
    }
  }
}

// One 16-row x 2048-K tile: this warp's eight K32 groups (MX scales applied per group).
// run[0]=(row g, tok 2s) run[1]=(g, 2s+1) run[2]=(g+8, 2s) run[3]=(g+8, 2s+1).
__device__ __forceinline__ void tile_gemv(uint32_t tile_smem, const uint32_t (&sfw)[2][2],
                                          const BFrag &f, int warp, int lane, float (&run)[4]) {
  run[0] = run[1] = run[2] = run[3] = 0.f;
#pragma unroll
  for (int g = 0; g < kGroupsPerWarp; ++g) {
    const uint4 a = weight_a_frag(tile_smem, warp * 2 + g / 4, g % 4, lane);
    float d[4];
    qmma_zero(d, a, f.b[g].x, f.b[g].y);
    const float sa0 = ue8m0_to_f32((sfw[0][g / 4] >> ((g % 4) * 8)) & 0xffu);
    const float sa1 = ue8m0_to_f32((sfw[1][g / 4] >> ((g % 4) * 8)) & 0xffu);
    const uint32_t lo = g < 4 ? f.scale_lo.x : f.scale_lo.y, hi = g < 4 ? f.scale_hi.x : f.scale_hi.y;
    const float sb0 = ue8m0_to_f32((lo >> ((g % 4) * 8)) & 0xffu);
    const float sb1 = ue8m0_to_f32((hi >> ((g % 4) * 8)) & 0xffu);
    scaled_accumulate_pair(run[0], run[2], d[0], d[2], sa0, sa1, sb0);
    scaled_accumulate_pair(run[1], run[3], d[1], d[3], sa0, sa1, sb1);
  }
}

// Ordered fold 0 + w0 + ... + w7 for the 16 x kTokens (token, row) pairs; threads below
// kTileRows * kTokens return one (row = tid / kTokens, token = tid % kTokens).
// Two requests: a row of the per-warp partials holds 16 tokens; rows with bit 1 set store their token
// pairs XOR 4 (fold_swizzle), so a warp's float2 stores of eight rows hit every bank pair exactly twice.
__device__ __forceinline__ int fold_swizzle(int row) { return kBatch > 1 ? ((row >> 1) & 1) * 8 : 0; }
template <int NB>
__device__ __forceinline__ float fold_tile(float *fold, const float (&run)[NB][4], int tid, int warp,
                                           int lane) {
  const int g = lane >> 2, t2 = (lane & 3) * 2, sw = fold_swizzle(g);
  float *w = fold + warp * (kTileRows * kTokens);
#pragma unroll
  for (int nb = 0; nb < NB; ++nb) {
    *reinterpret_cast<float2 *>(w + g * kTokens + ((8 * nb + t2) ^ sw)) = make_float2(run[nb][0], run[nb][1]);
    *reinterpret_cast<float2 *>(w + (g + 8) * kTokens + ((8 * nb + t2) ^ sw)) = make_float2(run[nb][2], run[nb][3]);
  }
  consumer_sync();
  float sum = 0.f;
  if (tid < kTileRows * kTokens) {
    const int row = tid / kTokens, at = row * kTokens + ((tid % kTokens) ^ fold_swizzle(row));
#pragma unroll
    for (int k = 0; k < kConsumerWarps; ++k) sum = __fadd_rn(sum, fold[k * (kTileRows * kTokens) + at]);
  }
  return sum;
}

// ---- QKFIN --------------------------------------------------------------------------
__device__ __forceinline__ void store_nvfp4_row(uint8_t *data, uint8_t *scale, int64_t data_stride,
                                                int64_t scale_stride, int64_t slot, int lane,
                                                const float (&v)[4], float global_scale) {
  const float inv_gs = __frcp_rn(global_scale);
  float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
  const float sf = __fdiv_rn(__fmul_rn(amax, inv_gs), 6.f);
  const uint32_t byte = f32x2_to_e4m3x2(sf, sf) & 0xffu;
  float q[4] = {0.f, 0.f, 0.f, 0.f};
  if (byte != 0u) {
    const float inv_rs = __frcp_rn(e4m3_to_f32(byte));
#pragma unroll
    for (int i = 0; i < 4; ++i) q[i] = __fmul_rn(__fmul_rn(v[i], inv_gs), inv_rs);
  }
  const uint16_t codes = f32x4_to_e2m1x4(q[0], q[1], q[2], q[3]);
  const int64_t page = slot / kPage, row = slot % kPage;
  *reinterpret_cast<uint16_t *>(data + page * data_stride + row * (kHeadDim / 2) + 2 * lane) = codes;
  if ((lane & 3) == 0) scale[page * scale_stride + row * (kHeadDim / 16) + lane / 4] = uint8_t(byte);
}

// Per-token inputs of the head finish that do not depend on the projection; loaded before the
// finisher waits for its heads' partials. Warp w finishes tokens w + 8 k (one per request, k <
// kBatch); lane owns dims 4 lane .. 4 lane + 3.
struct FinInputs {
  float gamma[2][4];
  float cosv[4], sinv[4];  // NeoX RoPE of dims 0..63 (lanes < 16)
  int64_t slot;
};
__device__ __forceinline__ int norm_index(int head) {
  return head < kHeads ? 0 : (head == kHeadK ? 1 : (head == kHeadQi ? 2 : 3));
}
__device__ __forceinline__ void fin_prefetch(const Params &p, const int (&heads)[2], int nh, int tok, int lane,
                                             FinInputs &in) {
  const int d0 = lane * 4;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    if (h < nh && heads[h] != kHeadV) {
      const uint2 g = *reinterpret_cast<const uint2 *>(p.head_norm[norm_index(heads[h])] + d0);
      in.gamma[h][0] = bf16_lo(g.x);
      in.gamma[h][1] = bf16_hi(g.x);
      in.gamma[h][2] = bf16_lo(g.y);
      in.gamma[h][3] = bf16_hi(g.y);
    }
  }
  in.slot = p.slot_mapping[tok];
  if (lane < 16) {
    const int64_t pos = p.positions[tok];
    const __nv_bfloat16 *cs = p.cos_sin + pos * kRotaryDim;
    const int base = (lane < 8 ? d0 : d0 - 32);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      in.cosv[i] = __bfloat162float(cs[base + i]);
      in.sinv[i] = __bfloat162float(cs[32 + base + i]);
    }
  }
}

// The head finishers' projection-independent inputs, staged in shared memory by an idle producer warp at
// entry (slot_mapping, the RoPE row at every token's position, the gamma of this CTA's head norm), so a
// finisher does not start two dependent global loads (position -> RoPE row) after its own PROJ items.
constexpr uint32_t kFinSlots = 0;    // int64 [kTokens]
constexpr uint32_t kFinCosSin = 128;  // bf16 [kTokens][64]
constexpr uint32_t kFinGamma = kFinCosSin + kTokens * kRotaryDim * 2;  // bf16 [128]
constexpr uint32_t kFinBytes = kFinGamma + kHeadDim * 2;
static_assert(kFinSlots + kTokens * 8 <= kFinCosSin, "finisher staging layout");
__device__ __forceinline__ void cp_async_16(uint32_t dst, const void *src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
// One warp (lane t < kTokens: token t; lanes 16..31: 16 B of gamma each).
__device__ __forceinline__ void fin_stage(const Params &p, uint8_t *stage, int head, int lane) {
  if (lane < kTokens) {
    const int64_t pos = p.positions[lane];
    reinterpret_cast<int64_t *>(stage + kFinSlots)[lane] = p.slot_mapping[lane];
    const uint8_t *src = reinterpret_cast<const uint8_t *>(p.cos_sin + pos * kRotaryDim);
#pragma unroll
    for (int i = 0; i < kRotaryDim * 2 / 16; ++i)
      cp_async_16(smem_u32(stage + kFinCosSin + lane * kRotaryDim * 2 + i * 16), src + i * 16);
  } else if (lane >= 16) {
    if (head != kHeadV)
      cp_async_16(smem_u32(stage + kFinGamma + (lane - 16) * 16), p.head_norm[norm_index(head)] + (lane - 16) * 8);
  }
  cp_async_wait_all();
}
// fin_prefetch from the staged copy (the same values).
__device__ __forceinline__ void fin_load_staged(const uint8_t *stage, const int (&heads)[2], int nh, int tok, int lane,
                                                FinInputs &in) {
  const int d0 = lane * 4;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    if (h < nh && heads[h] != kHeadV) {
      const uint2 g = *reinterpret_cast<const uint2 *>(stage + kFinGamma + d0 * 2);
      in.gamma[h][0] = bf16_lo(g.x);
      in.gamma[h][1] = bf16_hi(g.x);
      in.gamma[h][2] = bf16_lo(g.y);
      in.gamma[h][3] = bf16_hi(g.y);
    }
  }
  in.slot = reinterpret_cast<const int64_t *>(stage + kFinSlots)[tok];
  if (lane < 16) {
    const __nv_bfloat16 *cs = reinterpret_cast<const __nv_bfloat16 *>(stage + kFinCosSin) + tok * kRotaryDim;
    const int base = (lane < 8 ? d0 : d0 - 32);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      in.cosv[i] = __bfloat162float(cs[base + i]);
      in.sinv[i] = __bfloat162float(cs[32 + base + i]);
    }
  }
}

// Head RMSNorm (not V), NeoX RoPE (not V), then E4M3 Q / QI or an NVFP4 cache row.
// real = false: the same arithmetic and shuffles without any global store (an instruction-cache warm-up pass).
__device__ __forceinline__ void finish_head(const Params &p, int head, const float (&g)[4],
                                            const FinInputs &in, int tok, int lane, float (&v)[4],
                                            uint32_t tag, bool real = true) {
  const int d0 = lane * 4;
  if (head != kHeadV) {
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) ss = __fmaf_rn(v[i], v[i], ss);
    ss = warp_sum(ss);
    // ss / 128 as the exact product ss * 2^-7 (the same correctly rounded quotient; no division subroutine)
    const float inv = __frcp_rn(__fsqrt_rn(__fadd_rn(__fmul_rn(ss, 1.f / float(kHeadDim)), p.head_eps)));
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = __fmul_rn(__fmul_rn(v[i], inv), __fadd_rn(1.f, g[i]));
    // NeoX RoPE on dims 0..63: lane l < 8 pairs with lane l + 8.
    float partner[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) partner[i] = __shfl_xor_sync(0xffffffffu, v[i], 8);
    if (lane < 16) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float c = in.cosv[i], s = in.sinv[i];
        v[i] = lane < 8 ? __fsub_rn(__fmul_rn(v[i], c), __fmul_rn(partner[i], s))
                        : __fadd_rn(__fmul_rn(v[i], c), __fmul_rn(partner[i], s));
      }
    }
  }
  if (head < kHeads) {
    const uint32_t q = f32x4_to_e4m3x4(v[0], v[1], v[2], v[3]);
    const size_t off = (size_t(tok) * kHeads + head) * kHeadDim + d0;
    if (real) {
      *reinterpret_cast<uint32_t *>(p.arena + arena::kQ8 + off) = q;
      *reinterpret_cast<uint32_t *>(p.q_out + off) = q;  // (the TAC stage reads the kQ8 copy: no records)
    }
  } else if (head == kHeadQi) {
    const uint32_t q = f32x4_to_e4m3x4(v[0], v[1], v[2], v[3]);
    const size_t off = size_t(tok) * kHeadDim + d0;
    if (real) {
      *reinterpret_cast<uint32_t *>(p.arena + arena::kQi8 + off) = q;
      *reinterpret_cast<uint32_t *>(p.qi_out + off) = q;  // (the SCORE stage reads the kQi8 copy: no records)
    }
  } else {
    const int64_t slot = in.slot;
    if (real && slot >= 0) {
      if (head == kHeadK)
        store_nvfp4_row(p.k_data, p.k_scale, p.k_data_stride, p.k_scale_stride, slot, lane, v, p.k_global);
      else if (head == kHeadV)
        store_nvfp4_row(p.v_data, p.v_scale, p.v_data_stride, p.v_scale_stride, slot, lane, v, p.v_global);
      else
        store_nvfp4_row(p.ki_data, p.ki_scale, p.ki_data_stride, p.ki_scale_stride, slot, lane, v, p.ki_global);
      // Later TMA / bulk copies in other stages read these rows through the async proxy: ordered by the stage
      // boundary and the readers' fence.proxy.async after their griddepcontrol.wait (no writer-side fence).
    }
  }
}

// finish_head for two tokens of one indexer / K / V head (QI, KI, K or V: the finishers of two requests), with the
// two tokens' dependent chains interleaved (one token's shuffles, square root and reciprocal overlap the other's).
// Per token exactly finish_head's arithmetic and order.
__device__ __forceinline__ void finish_head2(const Params &p, int head, const FinInputs (&in)[2], const int (&tok)[2],
                                             int lane, float (&v)[2][4], uint32_t tag) {
  const int d0 = lane * 4;
  if (head != kHeadV) {
    float ss[2] = {0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int k = 0; k < 2; ++k) ss[k] = __fmaf_rn(v[k][i], v[k][i], ss[k]);
#pragma unroll
    for (int o = 16; o; o >>= 1)
#pragma unroll
      for (int k = 0; k < 2; ++k) ss[k] += __shfl_xor_sync(0xffffffffu, ss[k], o);
    float inv[2];
#pragma unroll
    for (int k = 0; k < 2; ++k)
      inv[k] = __frcp_rn(__fsqrt_rn(__fadd_rn(__fmul_rn(ss[k], 1.f / float(kHeadDim)), p.head_eps)));
#pragma unroll
    for (int k = 0; k < 2; ++k)
#pragma unroll
      for (int i = 0; i < 4; ++i) v[k][i] = __fmul_rn(__fmul_rn(v[k][i], inv[k]), __fadd_rn(1.f, in[k].gamma[0][i]));
    // NeoX RoPE on dims 0..63: lane l < 8 pairs with lane l + 8.
    float partner[2][4];
#pragma unroll
    for (int k = 0; k < 2; ++k)
#pragma unroll
      for (int i = 0; i < 4; ++i) partner[k][i] = __shfl_xor_sync(0xffffffffu, v[k][i], 8);
    if (lane < 16) {
#pragma unroll
      for (int k = 0; k < 2; ++k)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float c = in[k].cosv[i], s = in[k].sinv[i];
          v[k][i] = lane < 8 ? __fsub_rn(__fmul_rn(v[k][i], c), __fmul_rn(partner[k][i], s))
                             : __fadd_rn(__fmul_rn(v[k][i], c), __fmul_rn(partner[k][i], s));
        }
    }
  }
  if (head == kHeadQi) {
    uint32_t q[2], pq[2];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      q[k] = f32x4_to_e4m3x4(v[k][0], v[k][1], v[k][2], v[k][3]);
      const size_t off = size_t(tok[k]) * kHeadDim + d0;
      *reinterpret_cast<uint32_t *>(p.arena + arena::kQi8 + off) = q[k];
      *reinterpret_cast<uint32_t *>(p.qi_out + off) = q[k];
    }
    (void)pq;  // (the SCORE stage reads the kQi8 copy: no records)
  } else {
    // KI / K / V: each token's NVFP4 cache row, as finish_head.
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int64_t slot = in[k].slot;
      if (slot >= 0) {
        if (head == kHeadK)
          store_nvfp4_row(p.k_data, p.k_scale, p.k_data_stride, p.k_scale_stride, slot, lane, v[k], p.k_global);
        else if (head == kHeadV)
          store_nvfp4_row(p.v_data, p.v_scale, p.v_data_stride, p.v_scale_stride, slot, lane, v[k], p.v_global);
        else
          store_nvfp4_row(p.ki_data, p.ki_scale, p.ki_data_stride, p.ki_scale_stride, slot, lane, v[k], p.ki_global);
        // Read through the async proxy by later stages: ordered by the stage boundary and the readers'
        // fence.proxy.async after their griddepcontrol.wait (no writer-side fence).
      }
    }
  }
}

// Finish nh (1 or 2) heads at once: both heads' K-segment partials are loaded together.
// Requests k0 .. k0 + kc - 1 (token warp + 8 k of each).
__device__ __forceinline__ void qkfin_heads(const Params &p, const int (&heads)[2], int nh,
                                            const FinInputs (&fin)[kBatch], int k0, int kc, uint32_t tag, int tid) {
  const int lane = tid & 31;
  const int d0 = lane * 4, row0 = d0 % kTileRows;
  constexpr size_t kSeg = kTokens * kTileRows;
#pragma unroll
  for (int k = 0; k < kBatch; ++k) {
  if (k < k0 || k >= k0 + kc) continue;
  const int tok = (tid >> 5) + kRows * k;
  const FinInputs &in = fin[k];
  float4 s0[2], s1[2], s2[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    if (h < nh) {
      const int tile = heads[h] * kTilesPerHead + d0 / kTileRows;
      const float *base = partial_ptr(p, tile, 0) + tok * kTileRows + row0;
      s0[h] = __ldcg(reinterpret_cast<const float4 *>(base));
      s1[h] = __ldcg(reinterpret_cast<const float4 *>(base + kSeg));
      s2[h] = __ldcg(reinterpret_cast<const float4 *>(base + 2 * kSeg));
    }
  }
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    if (h < nh) {
      float v[4];
      v[0] = __fadd_rn(__fadd_rn(s0[h].x, s1[h].x), s2[h].x);
      v[1] = __fadd_rn(__fadd_rn(s0[h].y, s1[h].y), s2[h].y);
      v[2] = __fadd_rn(__fadd_rn(s0[h].z, s1[h].z), s2[h].z);
      v[3] = __fadd_rn(__fadd_rn(s0[h].w, s1[h].w), s2[h].w);
      finish_head(p, heads[h], in.gamma[h], in, tok, lane, v, tag);
    }
  }
  }
}

// Partial records of (projection tile, seg): [tok][row] {fp32 bits, epoch tag}.
__device__ __forceinline__ uint8_t *part_rec(const Params &p, int tile, int seg) {
  return p.arena + arena::kPartRec + (size_t(tile) * kKSegs + seg) * (kTokens * kTileRows) * 8;
}
// The plain FP32 partial image of (head slot, K segment, token): 128 dims (PROJ -> FIN).
__device__ __forceinline__ uint8_t *part_img(const Params &p, int head, int seg, int tok) {
  return p.arena + arena::kPartImg + ((size_t(head) * kKSegs + seg) * kTokens + tok) * (kHeadDim * 4);
}
// Finish nh (1 or 2) heads of requests k0 .. k0 + kc - 1 from their partial records (rows row0 .. row0 + 3 of
// token warp + 8 k: two 16-byte loads per K segment and head), read once after griddepcontrol.wait (the FIN stage
// runs after the PROJ stage kernel). The segment sum order is that of the partial-buffer finish: (s0 + s1) + s2.
// warm: one rolled body runs twice, pass 0 before the wait and without any global access (finish_head on
// placeholder partials of 1.0), so the finish code the real pass runs once the PROJ stage has completed is already
// in the instruction cache.
template <bool kDiag>
__device__ __forceinline__ void qkfin_records(const Params &p, const Deadline<kDiag> &dl, const int (&heads)[2], int nh,
                                              const FinInputs (&fin)[kBatch], int k0, int kc, uint32_t tag, int tid,
                                              bool warm = false) {
  const int lane = tid & 31;
#pragma unroll
  for (int k = 0; k < kBatch; ++k) {
    if (k < k0 || k >= k0 + kc) continue;
    const int tok = (tid >> 5) + kRows * k;
    const FinInputs &in = fin[k];
#pragma unroll 1
    for (int pass = warm ? 0 : 1; pass < 2; ++pass) {
      const bool real = pass != 0;
      // Dims 4 lane .. 4 lane + 3 of each K segment's partial: one 16-byte load each from the plain image.
      uint4 r[2][kKSegs];
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int sg = 0; sg < kKSegs; ++sg) r[h][sg] = make_uint4(0x3f800000u, 0x3f800000u, 0x3f800000u, 0x3f800000u);
      if (real) {
        griddep_sync();  // the PROJ stage's partial image
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int sg = 0; sg < kKSegs; ++sg)
            if (h < nh) r[h][sg] = ld_cg_128(part_img(p, heads[h], sg, tok) + lane * 16);
        trace<kDiag>(p, 19, tid);  // diag: this thread's partials read (printed as finish_acq)
      }
      // The heads one after another through one rolled copy of finish_head (the partials of head h picked by select,
      // no register-array indexing): half the finish code a Q finisher fetches cold after its PROJ items.
#pragma unroll 1
      for (int h = 0; h < nh; ++h) {
        auto pick = [&](int sg, int c) {
          const uint4 &a = r[0][sg], &b = r[1][sg];
          const uint4 &x = h != 0 ? b : a;
          return __uint_as_float(c == 0 ? x.x : c == 1 ? x.y : c == 2 ? x.z : x.w);
        };
        float v[4];
        v[0] = __fadd_rn(__fadd_rn(pick(0, 0), pick(1, 0)), pick(2, 0));
        v[1] = __fadd_rn(__fadd_rn(pick(0, 1), pick(1, 1)), pick(2, 1));
        v[2] = __fadd_rn(__fadd_rn(pick(0, 2), pick(1, 2)), pick(2, 2));
        v[3] = __fadd_rn(__fadd_rn(pick(0, 3), pick(1, 3)), pick(2, 3));
        float g[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) g[i] = h != 0 ? in.gamma[1][i] : in.gamma[0][i];
        finish_head(p, h != 0 ? heads[1] : heads[0], g, in, tok, lane, v, tag, real);
      }
    }
  }
}

}  // namespace attention_b1_2::ATTENTION_NS::proj
