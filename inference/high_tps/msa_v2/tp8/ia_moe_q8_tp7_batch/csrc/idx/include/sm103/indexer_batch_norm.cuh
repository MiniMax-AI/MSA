#pragma once
// NORM of the rank-0 multi-request index kernel: the call's activation token image (the B operand
// of the PROJ units: codes [56 K blocks][kNCap][128 B], UE8M0 scales [28 pages][kNCap][8 B],
// indexer_batch_abi.h) from the index layer's input rows.
// Item (request b, slice s), B x s_n items per call (s_n = policy::norm_slices(N)), in request
// order; consumer warp t handles token 8 b + t. Each warp reduces its token's whole row, so the
// result does not depend on s_n, and quantizes the slice's kG / s_n K32 groups.
// Rows z (as the single-request stack's index NORM in
// ia_moe_q8_tp7/csrc/include/sm103/indexer_ia_m3_proj.cuh):
//   lookahead: z = the carrier row x_idx, behind the predecessor MoE's NORM stamp of the token when
//     there is a predecessor (the carrier can be that MoE's residual row);
//   otherwise: z = x + residual in FP32; x from the predecessor MoE's all-gather packets
//     (moe_packet_input.cuh, the header-generation reader) or, without a predecessor, from the x
//     rows; the residual rows behind the token's NORM stamp.
// Arithmetic (the single-request stack's, in its order): the sum of squares in 64 x 4 chains
// (chain (v, j) adds the squares of the elements 4 v + 256 i + j, i = 0 .. 27, in i order; the
// partial of v is ((c0 + c1) + c2) + c3), the torch tree mean of the 64 partials, the Gemma
// rs = rsqrt(mean + eps); y = (z rs)(1 + gamma) rounded to BF16; per K32 group the MX exponent e of
// the BF16 amax, the E4M3 codes of y 2^-e (satfinite; 0 when e = -127) and the scale byte e + 127.
// Lane l of a warp holds the chains (2 l, j) and (2 l + 1, j), j = 0 .. 3: they are the columns
// 8 m .. 8 m + 7 of the 16-B records m = l + 32 i, so one record per step keeps every chain's
// order. Readiness: each item adds one to its request's xq ticket and the s_n-th sets stamp_x[b] =
// epoch; the PROJ producer of a pass waits for the stamps of the pass's requests (norm_pass_ready).
#include <cuda_bf16.h>

#include "indexer_batch_shape.cuh"
#include "indexer_ia_m3_quant.cuh"
#include "indexer_ia_m3_sync.cuh"
#include "indexer_tc_layout.h"
#include "moe_packet_input.cuh"

namespace m3idxb {
namespace norm {

static_assert(m3ia::moe_input::kHeaderGenerationReader, "the multi-request packet reader");

struct NormArgs {
  const __nv_bfloat16 *x_idx;       // lookahead: the carrier rows [N][kH]
  const __nv_bfloat16 *x;           // non-lookahead without a predecessor: the hidden rows [N][kH]
  const __nv_bfloat16 *residual;    // non-lookahead: the residual rows [N][kH]
  const uint8_t *moe_ag;            // the predecessor MoE's arena (packets, NORM stamps); nullptr
  const __nv_bfloat16 *input_gamma; // [kH]
  uint8_t *img_codes;               // the call's token image: codes
  uint8_t *img_scales;              //   and scales
  uint32_t *ticket_x;               // [kMaxB] items of the call, reset by the last
  uint32_t *stamp_x;                // [kMaxB]
  uint32_t *claim;                  // NORM claim word of the call
  uint32_t epoch;                   // the call's epoch (stamp value)
  uint32_t input_epoch;             // the predecessor MoE's epoch (its packets and stamps)
  int lookahead;
};

constexpr unsigned kFull = 0xffffffffu;
constexpr int kRowRecords = kH / 8;           // 16-B records of a row
constexpr int kChainSteps = kRowRecords / 32; // records per lane
constexpr int kRowGroups = kH / 32;           // K32 groups of a row
static_assert(kChainSteps == 28 && (kH / 4) / 64 == kChainSteps &&
                  m3idx::torch_reduce_bw(kTokensPerRequest, kH) == 64,
              "the 64-chain reduction of a row (the single-request NORM layout)");
static_assert(m3ia::moe_input::kRowPages == kH / 64 && kRowRecords == 32 * kChainSteps,
              "eight-lane groups read page 4 i + l / 8 = records 32 i + l");

// The MX exponent of a BF16 amax (as in the single-request stack's index NORM).
__device__ __forceinline__ int mx_exponent_bf16_bits(uint32_t b) {
  const int be = int((b >> 7) & 0xffu);
  if (be == 0)
    return -127;
  int e = (be - 127) - 8 + int((b & 0x7fu) > 0x60u);
  return e < -127 ? -127 : (e > 127 ? 127 : e);
}

__device__ __forceinline__ void unpack8(const uint4 &u, float (&v)[8]) {
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    v[2 * k] = m3idx::bf16_lo(w[k]);
    v[2 * k + 1] = m3idx::bf16_hi(w[k]);
  }
}

// One warp, the whole row of token tok: the Gemma rs of z (every lane returns it).
__device__ __forceinline__ float row_rs(const NormArgs &a, int tok, int lane) {
  const size_t row = size_t(tok) * kH;
  float c[8];
#pragma unroll
  for (int k = 0; k < 8; ++k)
    c[k] = 0.f;
#pragma unroll 4
  for (int i = 0; i < kChainSteps; ++i) {
    const int m = lane + 32 * i;
    float v[8];
    if (a.lookahead != 0) {
      unpack8(__ldcg(reinterpret_cast<const uint4 *>(a.x_idx + row) + m), v);
    } else {
      const uint4 xr = a.moe_ag != nullptr
                           ? m3ia::moe_input::hidden8_group(a.moe_ag, a.input_epoch, tok,
                                                            4 * i + (lane >> 3), true)
                           : __ldcg(reinterpret_cast<const uint4 *>(a.x + row) + m);
      float r[8];
      unpack8(xr, v);
      unpack8(__ldcg(reinterpret_cast<const uint4 *>(a.residual + row) + m), r);
#pragma unroll
      for (int k = 0; k < 8; ++k)
        v[k] = __fadd_rn(v[k], r[k]);
    }
#pragma unroll
    for (int k = 0; k < 8; ++k)
      c[k] = __fadd_rn(c[k], __fmul_rn(v[k], v[k]));
  }
  // partials of v = 2 lane (columns 0..3 of the records) and v = 2 lane + 1 (columns 4..7)
  const float p0 = __fadd_rn(__fadd_rn(__fadd_rn(c[0], c[1]), c[2]), c[3]);
  const float p1 = __fadd_rn(__fadd_rn(__fadd_rn(c[4], c[5]), c[6]), c[7]);
  // the tree input of lane: partial(lane) + partial(lane + 32), held by lanes lane / 2 and
  // 16 + lane / 2
  const float a0 = __shfl_sync(kFull, p0, lane >> 1), a1 = __shfl_sync(kFull, p1, lane >> 1);
  const float b0 = __shfl_sync(kFull, p0, 16 + (lane >> 1)),
              b1 = __shfl_sync(kFull, p1, 16 + (lane >> 1));
  const float pv = (lane & 1) ? a1 : a0, pw = (lane & 1) ? b1 : b0;
  return m3idx::gemma_rs_mean(m3idx::torch_tree_mean<kH>(__fadd_rn(pv, pw), lane),
                              m3idx::kRmsNormEps);
}

// One warp: groups g0 .. g0 + count - 1 of token tok (8 lanes per group, lane q of a group holds
// columns 32 g + 4 q .. + 3), coded into the token image.
__device__ __forceinline__ void row_quant(const NormArgs &a, int tok, int g0, int count, float rs,
                                          int lane) {
  const size_t row = size_t(tok) * kH;
  const int qlane = lane & 7, q = 4 * qlane;
  for (int it = 0; it < count / 4; ++it) {
    const int g = g0 + 4 * it + (lane >> 3), col = 32 * g + q;
    float z[4];
    if (a.lookahead != 0) {
      const uint2 u = __ldcg(reinterpret_cast<const uint2 *>(a.x_idx + row + col));
      z[0] = m3idx::bf16_lo(u.x);
      z[1] = m3idx::bf16_hi(u.x);
      z[2] = m3idx::bf16_lo(u.y);
      z[3] = m3idx::bf16_hi(u.y);
    } else {
      uint2 u;
      if (a.moe_ag != nullptr) {
        const uint4 h = m3ia::moe_input::hidden8(a.moe_ag, a.input_epoch, tok, col & ~7);
        u = (qlane & 1) ? make_uint2(h.z, h.w) : make_uint2(h.x, h.y);
      } else {
        u = __ldcg(reinterpret_cast<const uint2 *>(a.x + row + col));
      }
      const uint2 r = __ldcg(reinterpret_cast<const uint2 *>(a.residual + row + col));
      z[0] = __fadd_rn(m3idx::bf16_lo(u.x), m3idx::bf16_lo(r.x));
      z[1] = __fadd_rn(m3idx::bf16_hi(u.x), m3idx::bf16_hi(r.x));
      z[2] = __fadd_rn(m3idx::bf16_lo(u.y), m3idx::bf16_lo(r.y));
      z[3] = __fadd_rn(m3idx::bf16_hi(u.y), m3idx::bf16_hi(r.y));
    }
    const uint2 gg = __ldg(reinterpret_cast<const uint2 *>(a.input_gamma + col));
    const float w0 = __fadd_rn(1.f, m3idx::bf16_lo(gg.x)),
                w1 = __fadd_rn(1.f, m3idx::bf16_hi(gg.x));
    const float w2 = __fadd_rn(1.f, m3idx::bf16_lo(gg.y)),
                w3 = __fadd_rn(1.f, m3idx::bf16_hi(gg.y));
    const float y0 = __fmul_rn(__fmul_rn(z[0], rs), w0);
    const float y1 = __fmul_rn(__fmul_rn(z[1], rs), w1);
    const float y2 = __fmul_rn(__fmul_rn(z[2], rs), w2);
    const float y3 = __fmul_rn(__fmul_rn(z[3], rs), w3);
    const uint32_t n01 = m3idx::pack_bf16x2(y0, y1), n23 = m3idx::pack_bf16x2(y2, y3);
    uint32_t amax_bf = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t b = i < 2 ? (n01 >> (16 * i)) & 0x7fffu : (n23 >> (16 * (i - 2))) & 0x7fffu;
      amax_bf = amax_bf > b ? amax_bf : b;
    }
#pragma unroll
    for (int off = 1; off < 8; off <<= 1) {
      const uint32_t other = __shfl_xor_sync(kFull, amax_bf, off);
      amax_bf = amax_bf > other ? amax_bf : other;
    }
    const int e = mx_exponent_bf16_bits(amax_bf);
    const float mul = m3idx::mx_scale_mul(e);
    const uint32_t p01 = m3idx::e4m3x2_from_f32(__fmul_rn(m3idx::bf16_lo(n01), mul),
                                                __fmul_rn(m3idx::bf16_hi(n01), mul));
    const uint32_t p23 = m3idx::e4m3x2_from_f32(__fmul_rn(m3idx::bf16_lo(n23), mul),
                                                __fmul_rn(m3idx::bf16_hi(n23), mul));
    const uint32_t word = (p01 | (p23 << 16)) & m3idx::qmx_payload_mask(e);
    *reinterpret_cast<uint32_t *>(a.img_codes + m3idxtc::unit_geom::img_code_off(tok, col, kNCap)) =
        word;
    if (qlane == 0)
      a.img_scales[m3idxtc::unit_geom::img_sf_off(tok, col, kNCap)] =
          uint8_t(m3idx::mx_scale_byte(e));
  }
}

// All 256 consumer threads: item (request b, slice s of slices).
__device__ __forceinline__ void norm_item(const NormArgs &a, int b, int s, int slices, int tid) {
  const int lane = tid & 31, warp = tid >> 5;
  static_assert(kConsumerWarps == kTokensPerRequest, "one consumer warp per token of a request");
  const int tok = kTokensPerRequest * b + warp;
  if (a.moe_ag != nullptr) {
    if (lane == 0)
      m3ia::moe_input::wait_residual(a.moe_ag, tok, a.input_epoch);
    __syncwarp();
  }
  const float rs = row_rs(a, tok, lane);
  const int count = kRowGroups / slices;
  row_quant(a, tok, s * count, count, rs, lane);
  // the item's codes and scales are stored: the request's xq ticket (one thread, after the
  // barrier; the PROJ producer orders its bulk copies behind the stamp, operand_fence)
  m3idx::consumer_sync();
  if (tid == 0) {
    const uint32_t old = m3idx::atom_add_release_gpu(a.ticket_x + b, 1u);
    if (old + 1u == uint32_t(slices)) {
      m3idx::fence_acquire_gpu();
      m3idx::st_relaxed_gpu(a.ticket_x + b, 0u);
      m3idx::st_release_gpu(a.stamp_x + b, a.epoch);
    }
  }
}

// All 256 consumer threads: the call's NORM items, item i = (request i / s_n, slice i % s_n). CTA c
// starts with the static item c < U = min(kGrid, items); every CTA then claims items U + claim
// until the table is empty.
__device__ __forceinline__ void norm_items(const NormArgs &a, const BatchShape &s, int cta,
                                           int tid) {
  __shared__ int s_item;
  const int slices = policy::norm_slices(s.n_tokens);
  static_assert(policy::norm_slices_valid(), "every slice is whole four-group warp passes");
  const int items = s.n_requests * slices;
  const int base = imin(kGrid, items);
  int item = cta < base ? cta : -1;
#pragma unroll 1
  for (;;) {
    if (item < 0) {
      if (tid == 0)
        s_item = base + int(atomicAdd(a.claim, 1u));
      m3idx::consumer_sync();
      item = s_item;
    }
    if (item >= items)
      break;
    norm_item(a, item / slices, item % slices, slices, tid);
    item = -1;
  }
}

// One thread (the PROJ producer's B filler, gate of pass `pass`): the token image rows of the
// pass's requests are complete; the caller's operand_fence then orders its bulk copies.
__device__ __forceinline__ void norm_pass_ready(const uint32_t *stamp_x, uint32_t epoch, int pass,
                                                int n_requests) {
  constexpr int kPassRequests = kTcPassTokens / kTokensPerRequest;
  const int b1 = imin(n_requests, (pass + 1) * kPassRequests);
#pragma unroll 1
  for (int b = pass * kPassRequests; b < b1; ++b)
    while (m3idx::ld_acquire_gpu(stamp_x + b) != epoch)
      __nanosleep(64);
}

} // namespace norm
} // namespace m3idxb
