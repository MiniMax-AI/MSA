#pragma once
// NORM phase of the layer kernel (ranks 1..7): x^ = the Gemma RMS norm of z = x + residual as the
// xq unit image (the B operand of the PROJ units, ia_tp7m_regions.h), and residual_out = BF16(z).
// Tasks (token, slice), 2 N per call (ia_tp7m_policy.h): task k = 2 tok + slice on CTA k mod kGrid,
// consumer warp k / kGrid. The warp reduces the token's whole row, so the result does not depend on
// the slicing, then codes the slice's 112 K32 groups and stores their residual_out columns. Rows: x
// from the predecessor MoE's all-gather packets (moe_packet_input.cuh, the header-generation
// reader, epoch = that MoE arena's epoch word of this CTA) when MegaArgs::moe_ag is set, else
// MegaArgs::x; the residual rows behind the token's NORM stamp of that MoE (plain rows without a
// predecessor). Arithmetic (the single-request package's attention NORM, in its order): the sum of
// squares in 64 x 4 chains (chain (v, j) adds the squares of the elements 4 v + 256 i + j, i = 0 ..
// 27, in i order; the partial of v is ((c0 + c1) + c2) + c3), the torch tree mean of the 64
// partials, rs = rsqrt(mean + eps); y = (z rs)(1 + gamma) rounded to BF16; per K32 group the MX
// exponent e of the BF16 amax, the E4M3 codes of y 2^-e (satfinite; zero when e = -127) and the
// scale byte e + 127. Lane l holds the chains (2 l, j) and (2 l + 1, j): the columns 8 m .. 8 m + 7
// of the 16-B records m = l + 32 i, one record per step keeps every chain's order. Readiness: after
// the task's stores the warp synchronizes and lane 0 adds one release arrival to each X-ready
// replica line (2 per token, ia_m3_abi.h x_ready_arrivals); the PROJ units gate their B stages on
// them, the layer's MoE its reads of residual_out.
#include "ia_tp7m_body.cuh"
#include "moe_packet_input.cuh"

namespace m3ia {
namespace tp7m {
namespace norm {

static_assert(moe_input::kHeaderGenerationReader, "the multi-request packet reader");

constexpr unsigned kFull = 0xffffffffu;
constexpr int kRowRecords = kH / 8;           // 16-B records of a row
constexpr int kChainSteps = kRowRecords / 32; // records per lane
constexpr int kRowGroups = kH / 32;           // K32 groups of a row
constexpr int kSliceGroups = kRowGroups / tp7m_policy::kNormSlices;
static_assert(kChainSteps == 28 && (kH / 4) / 64 == kChainSteps && torch_reduce_bw(8, kH) == 64 &&
                  moe_input::kRowPages == kH / 64 && kRowRecords == 32 * kChainSteps &&
                  kRowGroups % tp7m_policy::kNormSlices == 0 && kSliceGroups % 4 == 0 &&
                  tp7m_policy::kNormWarps == kConsumerWarps,
              "the 64-chain reduction of a row (the single-request package's 8-row order); "
              "eight-lane groups read page "
              "4 i + l / 8 = records 32 i + l; a slice is whole four-group warp steps");

struct Rows {
  const uint8_t *moe_ag; // the predecessor MoE's arena (packets, NORM stamps); nullptr: rows from x
  uint32_t input_epoch;  // that MoE's epoch
  const __nv_bfloat16 *x;        // [N][kH] without a predecessor
  const __nv_bfloat16 *residual; // [N][kH]
  const __nv_bfloat16 *gamma;    // [kH]
  __nv_bfloat16 *residual_out;   // [N][kH] (nullptr: not stored)
  uint8_t *arena;                // main IA arena: the xq image
};

__device__ __forceinline__ void unpack8(const uint4 &u, float (&v)[8]) {
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    v[2 * k] = bf16_lo(w[k]);
    v[2 * k + 1] = bf16_hi(w[k]);
  }
}

// One warp, the whole row of token tok: the Gemma rs of z (every lane returns it).
__device__ __forceinline__ float row_rs(const Rows &a, int tok, int lane) {
  const size_t row = size_t(tok) * kH;
  float c[8];
#pragma unroll
  for (int k = 0; k < 8; ++k)
    c[k] = 0.f;
#pragma unroll 4
  for (int i = 0; i < kChainSteps; ++i) {
    const int m = lane + 32 * i;
    const uint4 xr = a.moe_ag != nullptr ? moe_input::hidden8_group(a.moe_ag, a.input_epoch, tok,
                                                                    4 * i + (lane >> 3), true)
                                         : __ldcg(reinterpret_cast<const uint4 *>(a.x + row) + m);
    float v[8], r[8];
    unpack8(xr, v);
    unpack8(__ldcg(reinterpret_cast<const uint4 *>(a.residual + row) + m), r);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      v[k] = __fadd_rn(v[k], r[k]);
      c[k] = __fadd_rn(c[k], __fmul_rn(v[k], v[k]));
    }
  }
  // partials of v = 2 lane (columns 0..3 of the records) and v = 2 lane + 1 (columns 4..7)
  const float p0 = __fadd_rn(__fadd_rn(__fadd_rn(c[0], c[1]), c[2]), c[3]);
  const float p1 = __fadd_rn(__fadd_rn(__fadd_rn(c[4], c[5]), c[6]), c[7]);
  // the tree input of lane: partial(lane) + partial(lane + 32), held by lanes lane / 2 and 16 +
  // lane / 2
  const float a0 = __shfl_sync(kFull, p0, lane >> 1), a1 = __shfl_sync(kFull, p1, lane >> 1);
  const float b0 = __shfl_sync(kFull, p0, 16 + (lane >> 1)),
              b1 = __shfl_sync(kFull, p1, 16 + (lane >> 1));
  const float pv = (lane & 1) ? a1 : a0, pw = (lane & 1) ? b1 : b0;
  return gemma_rs_mean(torch_tree_mean<kH>(__fadd_rn(pv, pw), lane), kRmsNormEps);
}

// One warp: groups g0 .. g0 + kSliceGroups - 1 of token tok (8 lanes per group, lane q of a group
// holds columns 32 g + 4 q .. + 3): their xq image codes and scales, and their residual_out
// columns.
__device__ __forceinline__ void row_slice(const Rows &a, int tok, int g0, float rs, int lane) {
  const size_t row = size_t(tok) * kH;
  const int qlane = lane & 7, q = 4 * qlane;
#pragma unroll 1
  for (int it = 0; it < kSliceGroups / 4; ++it) {
    const int g = g0 + 4 * it + (lane >> 3), col = 32 * g + q;
    uint2 u;
    if (a.moe_ag != nullptr) {
      const uint4 h = moe_input::hidden8(a.moe_ag, a.input_epoch, tok, col & ~7);
      u = (qlane & 1) ? make_uint2(h.z, h.w) : make_uint2(h.x, h.y);
    } else {
      u = __ldcg(reinterpret_cast<const uint2 *>(a.x + row + col));
    }
    const uint2 r = __ldcg(reinterpret_cast<const uint2 *>(a.residual + row + col));
    const float z0 = __fadd_rn(bf16_lo(u.x), bf16_lo(r.x)),
                z1 = __fadd_rn(bf16_hi(u.x), bf16_hi(r.x));
    const float z2 = __fadd_rn(bf16_lo(u.y), bf16_lo(r.y)),
                z3 = __fadd_rn(bf16_hi(u.y), bf16_hi(r.y));
    if (a.residual_out != nullptr)
      *reinterpret_cast<uint2 *>(a.residual_out + row + col) =
          make_uint2(pack_bf16x2(z0, z1), pack_bf16x2(z2, z3));
    const uint2 gg = __ldg(reinterpret_cast<const uint2 *>(a.gamma + col));
    const float w0 = __fadd_rn(1.f, bf16_lo(gg.x)), w1 = __fadd_rn(1.f, bf16_hi(gg.x));
    const float w2 = __fadd_rn(1.f, bf16_lo(gg.y)), w3 = __fadd_rn(1.f, bf16_hi(gg.y));
    const uint32_t n01 =
        pack_bf16x2(__fmul_rn(__fmul_rn(z0, rs), w0), __fmul_rn(__fmul_rn(z1, rs), w1));
    const uint32_t n23 =
        pack_bf16x2(__fmul_rn(__fmul_rn(z2, rs), w2), __fmul_rn(__fmul_rn(z3, rs), w3));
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
    const int e = mx_exponent_bf16_value(__uint_as_float(amax_bf << 16));
    const float mul = mx_scale_mul(e);
    const uint32_t p01 =
        e4m3x2_from_f32(__fmul_rn(bf16_lo(n01), mul), __fmul_rn(bf16_hi(n01), mul));
    const uint32_t p23 =
        e4m3x2_from_f32(__fmul_rn(bf16_lo(n23), mul), __fmul_rn(bf16_hi(n23), mul));
    *reinterpret_cast<uint32_t *>(a.arena + region::xq_code_off(tok, col)) =
        (p01 | (p23 << 16)) & qmx_payload_mask(e);
    if (qlane == 0)
      a.arena[region::xq_sf_off(tok, col)] = uint8_t(mx_scale_byte(e));
  }
}

} // namespace norm

template <class Ctx_> __device__ void phase_norm(const Ctx_ &c) {
  if (c.warp >= kConsumerWarps)
    return;
  const int k = c.cta + kGrid * c.warp;
  if (k >= tp7m_policy::kNormSlices * c.shape.n_tokens)
    return;
  const int tok = k / tp7m_policy::kNormSlices, slice = k % tp7m_policy::kNormSlices;
  const MegaArgs &am = *c.ix;
  const norm::Rows a{am.moe_ag,      am.moe_ag != nullptr ? moe_input::epoch(am.moe_ag, c.cta) : 0u,
                     am.x,           am.residual,
                     am.input_gamma, am.attn_residual_out,
                     c.arena};
  if (a.moe_ag != nullptr) {
    if (c.lane == 0)
      moe_input::wait_residual(a.moe_ag, tok, a.input_epoch);
    __syncwarp();
  }
  const float rs = norm::row_rs(a, tok, c.lane);
  norm::row_slice(a, tok, slice * norm::kSliceGroups, rs, c.lane);
  // the task's image and residual_out stores precede lane 0's release arrival (warp barrier, then
  // its fence)
  __syncwarp();
  rep_arrive(c.arena, c.shape.n_requests, c.lane);
}

} // namespace tp7m
} // namespace m3ia
