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
// order. Readiness: each item adds one to its request's xq ticket and the last (the s_n-th; the
// eighth in the lookahead form, whose items are the call's tokens, norm_item_tok) sets stamp_x[b] =
// epoch; the PROJ producer of a pass waits until every request of the pass has its full ticket or
// its stamp (norm_pass_ready).
#include <cuda_bf16.h>

#include "indexer_batch_shape.cuh"
#include "indexer_ia_m3_quant.cuh"
#include "indexer_ia_m3_sync.cuh"
#include "indexer_tc_layout.h"
#include "moe_packet_input.cuh"
#include "segment.h"

namespace m3idxb {
namespace norm {

constexpr int kNormArrivalTid = 224;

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
  // the lookahead row (the carrier) in its own loop: the executed loop body stays compact (the
  // same records, squares and chain order as the other form's loop below)
  if (a.lookahead != 0) {
    const uint4 *xr4 = reinterpret_cast<const uint4 *>(a.x_idx + row);
    // fully unrolled, so the row's 28 L2-coherent loads issue together (one round trip) instead of
    // one round trip per group of four; every chain c[k] adds the same squares in the same order (i
    // ascending), so the statistic is bitwise the rolled loop's
#pragma unroll
    for (int i = 0; i < kChainSteps; ++i) {
      float v[8];
      unpack8(__ldcg(xr4 + lane + 32 * i), v);
#pragma unroll
      for (int k = 0; k < 8; ++k)
        c[k] = __fadd_rn(c[k], __fmul_rn(v[k], v[k]));
    }
  } else {
#pragma unroll 4
    for (int i = 0; i < kChainSteps; ++i) {
      const int m = lane + 32 * i;
      float v[8];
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
#pragma unroll
      for (int k = 0; k < 8; ++k)
        c[k] = __fadd_rn(c[k], __fmul_rn(v[k], v[k]));
    }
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

// the lookahead item's slice values and gamma words loaded up front (all in flight with row_rs's
// loads) instead of one load round trip per four-group iteration of row_quant's loop (its loads
// could not pass the previous iteration's token-image stores): at most kQuantIterMax iterations of
// four groups per item (every B of the segment: s_n >= 14 slices, 16 groups)
constexpr int kQuantIterMax = 4;
__host__ __device__ constexpr bool quant_iters_fit() {
  for (int B = m3batch::seg::ThisRange::kBMin; B <= m3batch::seg::ThisRange::kBMax; ++B)
    if (kRowGroups / policy::norm_slices(kTokensPerRequest * B) / 4 > kQuantIterMax)
      return false;
  return true;
}
static_assert(quant_iters_fit(), "every item of the segment's calls fits the preload");
struct QuantPre {
  uint2 u[kQuantIterMax], g[kQuantIterMax];
};
__device__ __forceinline__ uint2 ldcg_issue_v2(const void *p) {
  uint2 v;
  asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}
__device__ __forceinline__ uint2 ldnc_issue_v2(const void *p) {
  uint2 v;
  asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}
// One warp, the lookahead row: the loads of row_quant's groups g0 .. g0 + count - 1 (the same
// addresses: the carrier row x_idx L2-coherent behind the lane's own NORM-stamp acquire, gamma a
// layer constant through the non-coherent path as row_quant's __ldg)
__device__ __forceinline__ void row_quant_preload(const NormArgs &a, int tok, int g0, int count,
                                                  int lane, QuantPre &p) {
  const size_t row = size_t(tok) * kH;
  const int q = 4 * (lane & 7);
#pragma unroll
  for (int it = 0; it < kQuantIterMax; ++it) {
    if (it < count / 4) {
      const int col = 32 * (g0 + 4 * it + (lane >> 3)) + q;
      p.u[it] = ldcg_issue_v2(a.x_idx + row + col);
      p.g[it] = ldnc_issue_v2(a.input_gamma + col);
    }
  }
}

// One warp: groups g0 .. g0 + count - 1 of token tok (8 lanes per group, lane q of a group holds
// columns 32 g + 4 q .. + 3), coded into the token image. pre: the lookahead row's values and gamma
// words already loaded (row_quant_preload), else nullptr.
__device__ __forceinline__ void row_quant(const NormArgs &a, int tok, int g0, int count, float rs,
                                          int lane, const QuantPre *pre = nullptr) {
  const size_t row = size_t(tok) * kH;
  const int qlane = lane & 7, q = 4 * qlane;
  // the shared quantization of the group's four values z of lane (columns col .. col + 3)
  const auto quant = [&](int col, const float (&z)[4], const uint2 *gpre) {
    const uint2 gg =
        gpre != nullptr ? *gpre : __ldg(reinterpret_cast<const uint2 *>(a.input_gamma + col));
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
  };
  // the lookahead row (the carrier) in its own loop (compact executed body; same values and order)
  if (a.lookahead != 0 && pre != nullptr) {
#pragma unroll
    for (int it = 0; it < kQuantIterMax; ++it) {
      if (it < count / 4) {
        const int g = g0 + 4 * it + (lane >> 3), col = 32 * g + q;
        const uint2 u = pre->u[it];
        const float z[4] = {m3idx::bf16_lo(u.x), m3idx::bf16_hi(u.x), m3idx::bf16_lo(u.y),
                            m3idx::bf16_hi(u.y)};
        quant(col, z, &pre->g[it]);
      }
    }
  } else if (a.lookahead != 0) {
    for (int it = 0; it < count / 4; ++it) {
      const int g = g0 + 4 * it + (lane >> 3), col = 32 * g + q;
      const uint2 u = __ldcg(reinterpret_cast<const uint2 *>(a.x_idx + row + col));
      const float z[4] = {m3idx::bf16_lo(u.x), m3idx::bf16_hi(u.x), m3idx::bf16_lo(u.y),
                          m3idx::bf16_hi(u.y)};
      quant(col, z, nullptr);
    }
  } else {
    for (int it = 0; it < count / 4; ++it) {
      const int g = g0 + 4 * it + (lane >> 3), col = 32 * g + q;
      float z[4];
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
      quant(col, z, nullptr);
    }
  }
}

// All 256 consumer threads: item (request b, slice s of slices).
__device__ __forceinline__ void norm_item(const NormArgs &a, int b, int s, int slices, int tid) {
  const int lane = tid & 31, warp = tid >> 5;
  static_assert(kConsumerWarps == kTokensPerRequest, "one consumer warp per token of a request");
  const int tok = kTokensPerRequest * b + warp;
  // every lane waits for the token's NORM stamp itself (wait_residual: the acquire of the MoE
  // kernel's release of the token's x_idx / residual rows), so each lane's own L2-coherent loads of
  // those rows (row_rs, row_quant) follow its own acquire; the 32 lanes' polls of the same word
  // coalesce into the warp's one load per poll; the warp reconverges behind the waits (the rows'
  // loads and the shuffles of row_rs follow as one warp)
  if (a.moe_ag != nullptr) {
    m3ia::moe_input::wait_residual(a.moe_ag, tok, a.input_epoch);
    __syncwarp();
  }
  const int count = kRowGroups / slices;
  QuantPre pre;
  // the lookahead item's slice and gamma loads issued before row_rs's row loads (after the lane's
  // own acquire above), so their round trips overlap
  if (a.lookahead != 0 && count / 4 <= kQuantIterMax)
    row_quant_preload(a, tok, s * count, count, lane, pre);
  const float rs = row_rs(a, tok, lane);
  row_quant(a, tok, s * count, count, rs, lane,
            a.lookahead != 0 && count / 4 <= kQuantIterMax ? &pre : nullptr);
  // the item's codes and scales are stored: the request's xq ticket (one thread, after the barrier;
  // the PROJ producer orders its bulk copies behind the stamp, operand_fence). That thread is
  // kNormArrivalTid (lane 0 of consumer warp 7, idle in a compact PROJ pass until its epilogue;
  // warp 0 feeds the pass's scales), so the release and round trip of the arrival delay no
  // scale-feed warp. Every writer of the item's codes and scales (generic-proxy stores, read by the
  // PROJ producers' bulk copies: async proxy) issues fence.proxy.async.global itself before the
  // barrier that precedes the arrival thread's release
  asm volatile("fence.proxy.async.global;" ::: "memory");
  m3idx::consumer_sync();
  if (tid == kNormArrivalTid) {
    const uint32_t old = m3idx::atom_add_release_gpu(a.ticket_x + b, 1u);
    if (old + 1u == uint32_t(slices)) {
      m3idx::fence_acquire_gpu();
      // the stamp first (a gate that missed the ticket's final value finds it), then the reset
      m3idx::st_release_gpu(a.stamp_x + b, a.epoch);
      m3idx::st_relaxed_gpu(a.ticket_x + b, 0u);
    }
  }
}

// The lookahead form's NORM item of one token (all 256 consumer threads; item c = token c on CTA
// c < N, norm_items). Thread t holds chain (v, j) = (t >> 2, t & 3): the squares of the elements 4
// v + 256 i + j = t + 256 i, i = 0 .. 27, in i order; the partial of v is ((c0 + c1) + c2) + c3
// over lanes 4 k .. 4 k + 3; every warp forms row_rs's tree input
// partial(lane) + partial(lane + 32), tree mean and rs from the 64 partials in shared memory; warp
// w then quantizes groups 28 w .. 28 w + 27 with row_quant's arithmetic: the token image is bitwise
// the reference's. The request's xq ticket counts kTokensPerRequest items. (The (request, slice)
// items below each reduce their eight tokens' whole rows, repeated by all s_n items of a request.)
constexpr int kTokGroupsPerWarp = kRowGroups / kConsumerWarps; // 28
constexpr int kTokIters = kTokGroupsPerWarp / 4;               // 7
static_assert(kRowGroups % (4 * kConsumerWarps) == 0 && kConsumerThreads == 256 &&
                  kH == 256 * kChainSteps,
              "whole four-group passes per warp; one chain per thread, 256 columns per step");
__device__ __forceinline__ unsigned short norm_ldcg_u16(const unsigned short *p) {
  unsigned short v;
  asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ void norm_item_tok(const NormArgs &a, int tok, int tid,
                                              uint8_t *scratch) {
  const int lane = tid & 31, warp = tid >> 5;
  // every lane acquires the token's NORM stamp itself
  if (a.moe_ag != nullptr) {
    m3ia::moe_input::wait_residual(a.moe_ag, tok, a.input_epoch);
    __syncwarp();
  }
  const size_t row = size_t(tok) * kH;
  // the warp's quantization values and gamma words first (the preload, seven passes)
  const int g0 = warp * kTokGroupsPerWarp, q = 4 * (lane & 7);
  uint2 pu[kTokIters], pg[kTokIters];
#pragma unroll
  for (int it = 0; it < kTokIters; ++it) {
    const int col = 32 * (g0 + 4 * it + (lane >> 3)) + q;
    pu[it] = ldcg_issue_v2(a.x_idx + row + col);
    pg[it] = ldnc_issue_v2(a.input_gamma + col);
  }
  // chain (tid >> 2, tid & 3): its 28 elements loaded together (one round trip), then summed in i
  // order
  const unsigned short *xr = reinterpret_cast<const unsigned short *>(a.x_idx + row) + tid;
  unsigned short e[kChainSteps];
#pragma unroll
  for (int i = 0; i < kChainSteps; ++i)
    e[i] = norm_ldcg_u16(xr + 256 * i);
  float c = 0.f;
#pragma unroll
  for (int i = 0; i < kChainSteps; ++i) {
    const float v = __uint_as_float(uint32_t(e[i]) << 16);
    c = __fadd_rn(c, __fmul_rn(v, v));
  }
  const float c1 = __shfl_down_sync(kFull, c, 1), c2 = __shfl_down_sync(kFull, c, 2),
              c3 = __shfl_down_sync(kFull, c, 3);
  float *part = reinterpret_cast<float *>(scratch); // [64] the partials of v = 0 .. 63
  if ((lane & 3) == 0)
    part[tid >> 2] = __fadd_rn(__fadd_rn(__fadd_rn(c, c1), c2), c3);
  m3idx::consumer_sync();
  const float rs = m3idx::gemma_rs_mean(
      m3idx::torch_tree_mean<kH>(__fadd_rn(part[lane], part[lane + 32]), lane), m3idx::kRmsNormEps);
  // row_quant's arithmetic on the preloaded values (groups g0 .. g0 + 27 of the token)
#pragma unroll
  for (int it = 0; it < kTokIters; ++it) {
    const int col = 32 * (g0 + 4 * it + (lane >> 3)) + q;
    const uint2 u = pu[it], gg = pg[it];
    const float z[4] = {m3idx::bf16_lo(u.x), m3idx::bf16_hi(u.x), m3idx::bf16_lo(u.y),
                        m3idx::bf16_hi(u.y)};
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
    const int ex = mx_exponent_bf16_bits(amax_bf);
    const float mul = m3idx::mx_scale_mul(ex);
    const uint32_t p01 = m3idx::e4m3x2_from_f32(__fmul_rn(m3idx::bf16_lo(n01), mul),
                                                __fmul_rn(m3idx::bf16_hi(n01), mul));
    const uint32_t p23 = m3idx::e4m3x2_from_f32(__fmul_rn(m3idx::bf16_lo(n23), mul),
                                                __fmul_rn(m3idx::bf16_hi(n23), mul));
    const uint32_t word = (p01 | (p23 << 16)) & m3idx::qmx_payload_mask(ex);
    *reinterpret_cast<uint32_t *>(a.img_codes + m3idxtc::unit_geom::img_code_off(tok, col, kNCap)) =
        word;
    if ((lane & 7) == 0)
      a.img_scales[m3idxtc::unit_geom::img_sf_off(tok, col, kNCap)] =
          uint8_t(m3idx::mx_scale_byte(ex));
  }
  // the image's writers' fence for the PROJ producers' bulk copies, and the partials' writers'
  // fence for later async-proxy writes into the same op scratch bytes
  asm volatile("fence.proxy.async.global;" ::: "memory");
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  m3idx::consumer_sync();
  if (tid == kNormArrivalTid) {
    const int b = tok / kTokensPerRequest;
    const uint32_t old = m3idx::atom_add_release_gpu(a.ticket_x + b, 1u);
    if (old + 1u == uint32_t(kTokensPerRequest)) {
      m3idx::fence_acquire_gpu();
      m3idx::st_release_gpu(a.stamp_x + b, a.epoch);
      m3idx::st_relaxed_gpu(a.ticket_x + b, 0u);
    }
  }
}

// All 256 consumer threads: the call's NORM items, item i = (request i / s_n, slice i % s_n). CTA c
// starts with the static item c < U = min(kGrid, items); every CTA then claims items U + claim
// until the table is empty (no claim when U = items: every item is a static item).
__device__ __forceinline__ void norm_items(const NormArgs &a, const BatchShape &s, int cta, int tid,
                                           uint8_t *scratch) {
  // the lookahead form, one item per token on CTA c < N (N <= kNCap <= kGrid)
  if (a.lookahead != 0) {
    if (s.n_tokens > kGrid) // a call beyond the segment's range (the host never sends one here)
      __trap();
    if (cta < s.n_tokens)
      norm_item_tok(a, cta, tid, scratch);
    return;
  }
  const int slices = policy::norm_slices(s.n_tokens);
  static_assert(policy::norm_slices_valid(), "every slice is whole four-group warp passes");
  const int items = s.n_requests * slices;
  // every NORM item of the segment's calls is a static item (B s_n <= kGrid for every B of the
  // segment, static_assert below): CTA c runs item c < items and claims none (the NORM claim word
  // of the claim set stays zero; a call beyond the segment's range traps)
  if (items > kGrid)
    __trap();
  if (cta < items)
    norm_item(a, cta / slices, cta % slices, slices, tid);
}
__host__ __device__ constexpr bool seg_norm_static() {
  for (int B = m3batch::seg::ThisRange::kBMin; B <= m3batch::seg::ThisRange::kBMax; ++B)
    if (B * policy::norm_slices(kTokensPerRequest * B) > kGrid)
      return false;
  return true;
}
static_assert(seg_norm_static(), "every NORM item of the segment's calls is a static item");

// Four consecutive words (16-B aligned) with one relaxed vector load (each element a relaxed
// 32-bit access).
__device__ __forceinline__ uint4 ld_relaxed_gpu_v4(const uint32_t *a) {
  uint4 v;
  asm volatile("ld.relaxed.gpu.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(a)
               : "memory");
  return v;
}

// the arrivals on a request's xq ticket that complete it: its kTokensPerRequest token items in the
// lookahead form, else its s_n slice items
__host__ __device__ inline int norm_request_items(int lookahead, int n_tokens) {
  return lookahead != 0 ? kTokensPerRequest : policy::norm_slices(n_tokens);
}
static_assert(kTokensPerRequest * m3batch::seg::ThisRange::kBMax <= kGrid,
              "every token of the segment's calls has its item's CTA");
// the NORM item's arrival thread (see norm_item)
static_assert(kNormArrivalTid == 224 && kNormArrivalTid / 32 == kConsumerWarps - 1,
              "lane 0 of the last consumer warp");

// One thread (the PROJ producer's B filler, gate of pass `pass`): the token image rows of the
// pass's requests are complete; the caller's operand_fence then orders its bulk copies.
// Request b is complete when its xq ticket holds all s_n items' arrivals (each a release atomic
// behind its item's code and scale stores; reading the final value observes every one through
// the atomic chain) or, once the last arrival reset it, stamp_x[b] is the call's epoch. Both
// words of every request of the pass are polled together (relaxed 16-B vector loads: one round
// trip per poll), then one acquire fence orders the image reads behind them.
__device__ __forceinline__ void norm_pass_ready(const uint32_t *ticket_x, const uint32_t *stamp_x,
                                                uint32_t epoch, int pass, int n_requests,
                                                int slices) {
  constexpr int kPassRequests = kTcPassTokens / kTokensPerRequest;
  static_assert(kPassRequests % 4 == 0, "whole 16-B groups of request words per pass");
  const int b0 = pass * kPassRequests, n = imin(n_requests, b0 + kPassRequests) - b0;
  const int groups = (n + 3) / 4;
#pragma unroll 1
  for (;;) {
    uint4 t[kPassRequests / 4], v[kPassRequests / 4];
#pragma unroll
    for (int g = 0; g < kPassRequests / 4; ++g)
      if (g < groups) {
        t[g] = ld_relaxed_gpu_v4(ticket_x + b0 + 4 * g);
        v[g] = ld_relaxed_gpu_v4(stamp_x + b0 + 4 * g);
      }
    bool ready = true;
#pragma unroll
    for (int g = 0; g < kPassRequests / 4; ++g) {
      if (g < groups) {
        const uint32_t tw[4] = {t[g].x, t[g].y, t[g].z, t[g].w};
        const uint32_t sw[4] = {v[g].x, v[g].y, v[g].z, v[g].w};
#pragma unroll
        for (int j = 0; j < 4; ++j)
          ready &= 4 * g + j >= n || tw[j] == uint32_t(slices) || sw[j] == epoch;
      }
    }
    if (ready)
      break;
    // no back-off between the polls
  }
  m3idx::fence_acquire_gpu();
}

} // namespace norm
} // namespace m3idxb
