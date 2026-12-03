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
// order. Readiness: each item adds one to its request's xq ticket (a release); the PROJ producer of
// a pass waits until the tickets of the pass's requests hold s_n (norm_pass_ready: relaxed polls,
// then fence.acquire.gpu). stamp_x[b] = epoch (no reader in the call) is stored by the s_n-th item
// (norm_item), or, in a lookahead call (tickets without a returned value), by the gate of logical
// CTA kStampCta after it acquired every ticket (norm_publish_stamps).
#include <cuda_bf16.h>

#include "indexer_batch_shape.cuh"
#include "indexer_ia_m3_quant.cuh"
#include "indexer_ia_m3_sync.cuh"
#include "indexer_tc_layout.h"
#include "indexer_tc_sync.cuh"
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
  uint32_t *ticket_x;               // [kMaxB] items of the call (the PROJ gate's word), reset by
                                    //   the call's last CTA (cta_exit_tickets)
  uint32_t *stamp_x;                // [kMaxB] = epoch once the request's items are done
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

// mx_exponent_bf16_bits for a BF16 magnitude b <= 0x7fff (a 15-bit pattern, as the coding's amax):
// the upper clamp never applies (e <= 121), b >> 7 is the biased exponent, (b & 0x7f) > 0x60 is the
// carry of b + 0x1f into bit 7, and the be = 0 case is the lower clamp: e = max(((b + 0x1f) >> 7)
// - 135, -127), the same value for every such b (checked below over all of them).
__host__ __device__ constexpr int mx_exponent_bf16_mag(uint32_t b) {
  return int((b + 0x1fu) >> 7) - 135 > -127 ? int((b + 0x1fu) >> 7) - 135 : -127;
}
__host__ __device__ constexpr bool mx_exponent_bf16_mag_valid() {
  for (uint32_t b = 0; b <= 0x7fffu; ++b) {
    const int be = int((b >> 7) & 0xffu);
    int e = be == 0 ? -127 : (be - 127) - 8 + int((b & 0x7fu) > 0x60u);
    e = e < -127 ? -127 : (e > 127 ? 127 : e);
    if (mx_exponent_bf16_mag(b) != e)
      return false;
  }
  return true;
}
static_assert(mx_exponent_bf16_mag_valid(),
              "the magnitude exponent equals mx_exponent_bf16_bits on every 15-bit pattern");

__device__ __forceinline__ void unpack8(const uint4 &u, float (&v)[8]) {
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    v[2 * k] = m3idx::bf16_lo(w[k]);
    v[2 * k + 1] = m3idx::bf16_hi(w[k]);
  }
}

// FP32 pairs for the token coding (norm_token_entry): an FP32 pair in one 64-bit register (element
// lo in bits 0..31). mul / add .rn.f32x2 (sm_100+) are two IEEE single-precision round-to-nearest
// operations, element by element: the same bits as two __fmul_rn / __fadd_rn (no fusion: separate
// instructions with an explicit rounding, no .ftz). The conversions are the quant helpers'
// (m3idx::pack_bf16x2 / e4m3x2_from_f32: the same PTX instruction and rounding, element hi in the
// upper half) on the pair's two elements, without `volatile`, so that the compiler may interleave
// independent steps' chains; max.u16x2 is the unsigned maximum of each 16-bit half (sm_90+).
__device__ __forceinline__ uint64_t f2_pair(uint32_t lo_bits, uint32_t hi_bits) {
  uint64_t d;
  asm("mov.b64 %0, {%1, %2};" : "=l"(d) : "r"(lo_bits), "r"(hi_bits));
  return d;
}
__device__ __forceinline__ uint64_t f2_mul(uint64_t a, uint64_t b) {
  uint64_t d;
  asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(d) : "l"(a), "l"(b));
  return d;
}
__device__ __forceinline__ uint64_t f2_add(uint64_t a, uint64_t b) {
  uint64_t d;
  asm("add.rn.f32x2 %0, %1, %2;" : "=l"(d) : "l"(a), "l"(b));
  return d;
}
__device__ __forceinline__ void f2_split(uint64_t v, uint32_t &lo_bits, uint32_t &hi_bits) {
  asm("mov.b64 {%0, %1}, %2;" : "=r"(lo_bits), "=r"(hi_bits) : "l"(v));
}
__device__ __forceinline__ uint32_t f2_bf16x2(uint64_t v) {
  uint32_t lo, hi, r;
  f2_split(v, lo, hi);
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;"
      : "=r"(r)
      : "f"(__uint_as_float(hi)), "f"(__uint_as_float(lo)));
  return r;
}
__device__ __forceinline__ uint32_t f2_e4m3x2(uint64_t v) {
  uint32_t lo, hi;
  uint16_t r;
  f2_split(v, lo, hi);
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
      : "=h"(r)
      : "f"(__uint_as_float(hi)), "f"(__uint_as_float(lo)));
  return r;
}
// the FP32 pair (bf16_lo(w), bf16_hi(w)) of a packed BF16 pair w
__device__ __forceinline__ uint64_t f2_of_bf16x2(uint32_t w) {
  return f2_pair(w << 16, w & 0xffff0000u);
}
__device__ __forceinline__ uint32_t max_u16x2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("max.u16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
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

// Lookahead path on a CTA whose dynamic shared memory is idle during NORM (no PROJ unit), one warp:
// token tok's whole carrier row through the warp's 14 KiB window `win` (cp.async of the lane's 28
// records, all in flight at once: one memory round trip instead of one per four steps), the Gemma
// rs of the row (row_rs's chains in its order), then the slice's steps st0 .. st0 + nst - 1
// (nst <= 4) coded from the window (no second global read of the row). The loops stay compact: a
// call runs with a cold instruction cache, so straight-line code costs fetch time. Step i of lane l
// is record l + 32 i = columns 256 i + 8 l .. + 7 (each lane reads back only the records it
// copied): the K32 group 8 i + l / 4 is held by the four lanes 4 (l / 4) .. + 3 (eight columns
// each), so the amax is a two-step butterfly and a lane stores eight codes (one 8-B word of the
// image chunk). Every value equals row_rs + row_quant bit for bit: the chains, the tree and the
// per-element arithmetic are the same operations in the same order, the group amax is a maximum.
__device__ __forceinline__ void cp_async_16(uint32_t dst_smem, const void *src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst_smem), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_wait_all() {
  asm volatile("cp.async.commit_group;\n\tcp.async.wait_group 0;" ::: "memory");
}
constexpr int kRegSliceSteps = 4;                         // steps per slice of the window path
constexpr uint32_t kNormWindowBytes = kChainSteps * 512u; // one row: 28 steps x 32 lanes x 16 B
static_assert(uint32_t(kConsumerWarps) * kNormWindowBytes <=
                  m3ia::kDynamicSmemBytes - m3ia::kOpScratchBytes,
              "the eight consumer warps' windows fit the ring (dynamic smem above the op scratch)");
__device__ __forceinline__ void norm_row_smem(const NormArgs &a, int tok, int st0, int nst,
                                              const uint4 (&gm)[kRegSliceSteps], uint8_t *win,
                                              int lane) {
  const uint4 *src = reinterpret_cast<const uint4 *>(a.x_idx + size_t(tok) * kH) + lane;
  const uint32_t w_s = m3idx::smem_u32(win) + 16u * uint32_t(lane);
#pragma unroll 4
  for (int i = 0; i < kChainSteps; ++i)
    cp_async_16(w_s + 512u * uint32_t(i), src + 32 * i);
  cp_async_wait_all();
  const uint4 *rec = reinterpret_cast<const uint4 *>(win) + lane;
  float c[8];
#pragma unroll
  for (int k = 0; k < 8; ++k)
    c[k] = 0.f;
#pragma unroll 4
  for (int i = 0; i < kChainSteps; ++i) {
    float v[8];
    unpack8(rec[32 * i], v);
#pragma unroll
    for (int k = 0; k < 8; ++k)
      c[k] = __fadd_rn(c[k], __fmul_rn(v[k], v[k]));
  }
  const float p0 = __fadd_rn(__fadd_rn(__fadd_rn(c[0], c[1]), c[2]), c[3]);
  const float p1 = __fadd_rn(__fadd_rn(__fadd_rn(c[4], c[5]), c[6]), c[7]);
  const float a0 = __shfl_sync(kFull, p0, lane >> 1), a1 = __shfl_sync(kFull, p1, lane >> 1);
  const float b0 = __shfl_sync(kFull, p0, 16 + (lane >> 1)),
              b1 = __shfl_sync(kFull, p1, 16 + (lane >> 1));
  const float pv = (lane & 1) ? a1 : a0, pw = (lane & 1) ? b1 : b0;
  const float rs =
      m3idx::gemma_rs_mean(m3idx::torch_tree_mean<kH>(__fadd_rn(pv, pw), lane), m3idx::kRmsNormEps);
  const int q4 = lane & 3;
#pragma unroll 1
  for (int k = 0; k < nst; ++k) {
    const int i = st0 + k;
    const uint4 g = k == 0 ? gm[0] : k == 1 ? gm[1] : k == 2 ? gm[2] : gm[3];
    float z[8], w[8];
    unpack8(rec[32 * i], z);
    unpack8(g, w);
    uint32_t n[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float y0 = __fmul_rn(__fmul_rn(z[2 * j], rs), __fadd_rn(1.f, w[2 * j]));
      const float y1 = __fmul_rn(__fmul_rn(z[2 * j + 1], rs), __fadd_rn(1.f, w[2 * j + 1]));
      n[j] = m3idx::pack_bf16x2(y0, y1);
    }
    uint32_t amax_bf = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t lo = n[j] & 0x7fffu, hi = (n[j] >> 16) & 0x7fffu;
      amax_bf = amax_bf > lo ? amax_bf : lo;
      amax_bf = amax_bf > hi ? amax_bf : hi;
    }
#pragma unroll
    for (int off = 1; off < 4; off <<= 1) {
      const uint32_t other = __shfl_xor_sync(kFull, amax_bf, off);
      amax_bf = amax_bf > other ? amax_bf : other;
    }
    const int e = mx_exponent_bf16_bits(amax_bf);
    const float mul = m3idx::mx_scale_mul(e);
    uint32_t p[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      p[j] = m3idx::e4m3x2_from_f32(__fmul_rn(m3idx::bf16_lo(n[j]), mul),
                                    __fmul_rn(m3idx::bf16_hi(n[j]), mul));
    const uint32_t mask = m3idx::qmx_payload_mask(e);
    const int col = 256 * i + 8 * lane;
    *reinterpret_cast<uint2 *>(a.img_codes + m3idxtc::unit_geom::img_code_off(tok, col, kNCap)) =
        make_uint2((p[0] | (p[1] << 16)) & mask, (p[2] | (p[3] << 16)) & mask);
    if (q4 == 0)
      a.img_scales[m3idxtc::unit_geom::img_sf_off(tok, col, kNCap)] =
          uint8_t(m3idx::mx_scale_byte(e));
  }
}

// Lookahead calls: one CTA per token (norm_token), token i on CTA token_cta_of(i). Under the
// segment's range N <= 8 kBMax, so CTA c's token token_of_cta(c) is known before the table is read
// (a CTA whose token exists for B = kBMax takes part: norm_early; for a smaller B the tokens >= N
// store nothing). The predecessor's rows (carrier, residual) are read only by threads that
// acquired the token's NORM stamp themselves (norm_token_entry, norm_token, norm_item; the owner
// role's residual_half likewise): no reader depends on another thread's acquire.
constexpr int kSegTokens = kTokensPerRequest * SegRange::kBMax;
static_assert(kSegTokens <= kGrid, "one CTA per token of every call of the segment");
// Token CTAs (a compile-time map, known before the request table is read): the segment's tokens run
// on PROJ CTAs, so that the kGrid - kProjFree CTAs without a PROJ unit, which run the static QKFIN
// items 0 .. kGrid - kProjFree - 1 (and their rehearsal), carry no NORM token at any B: they reach
// QKFIN right after the entry instead of after a token. Token t on logical CTA t for t < kKTileCta,
// t + 1 above: the K head's split-0 unit (CTA kKTileCta = tile kTcTiles - 1) carries no token, so
// the K items' first split is never behind a NORM item. A token CTA's PROJ unit waits for the gate
// (every token's ticket, its own included) in any case.
constexpr int kProjFree = proj_units(policy::kProjSplits);
constexpr int kKTileCta = kTcTiles - 1; // unit kTcTiles - 1: tile kTcTiles - 1 (K head), split 0
static_assert(kSegTokens + 1 <= kProjFree && kKTileCta < kSegTokens,
              "the segment's tokens and the skipped K unit lie among the PROJ CTAs");
__host__ __device__ constexpr int token_cta_of(int tok) { return tok < kKTileCta ? tok : tok + 1; }
// the token of CTA cta (-1: none), the inverse of token_cta_of on 0 .. kSegTokens - 1
__host__ __device__ constexpr int token_of_cta(int cta) {
  return cta < kKTileCta ? cta : (cta > kKTileCta && cta <= kSegTokens) ? cta - 1 : -1;
}
// Logical CTA of block blockIdx.x (dispatch order): the token CTAs first (they start the chain),
// then the CTAs without a PROJ unit from kGrid - 1 down (QKFIN items and their rehearsal), then the
// other PROJ CTAs from kProjFree - 1 down, the K unit kKTileCta last. A permutation of 0 .. kGrid -
// 1 (every per-CTA role is keyed by the logical index).
__host__ __device__ constexpr int logical_cta(int block) {
  constexpr int kFree = kGrid - kProjFree;
  return block < kSegTokens           ? token_cta_of(block)
         : block < kSegTokens + kFree ? kGrid - 1 - (block - kSegTokens)
         : block < kGrid - 1          ? kProjFree - 1 - (block - kSegTokens - kFree)
                                      : kKTileCta;
}
__host__ __device__ constexpr bool token_map_valid() {
  for (int t = 0; t < kSegTokens; ++t)
    if (token_of_cta(token_cta_of(t)) != t || token_cta_of(t) < 0 || token_cta_of(t) >= kProjFree ||
        token_cta_of(t) == kKTileCta)
      return false;
  int n = 0;
  for (int c = 0; c < kGrid; ++c)
    n += token_of_cta(c) >= 0;
  if (n != kSegTokens)
    return false;
  // logical_cta is a bijection of 0 .. kGrid - 1
  for (int c = 0; c < kGrid; ++c) {
    int hits = 0;
    for (int b = 0; b < kGrid; ++b)
      hits += logical_cta(b) == c;
    if (hits != 1)
      return false;
  }
  return true;
}
static_assert(token_map_valid(), "a bijection of the segment's tokens onto PROJ CTAs");
__host__ __device__ constexpr bool norm_early(int cta, int lookahead, bool has_pred) {
  return lookahead != 0 && has_pred && token_of_cta(cta) >= 0;
}

// Lookahead calls, all 256 consumer threads of the CTA: the whole token image row of token tok
// (one item per token; the request's ticket counts its eight tokens). The row goes once into the
// window `win` (14 KiB of the op scratch: on a PROJ CTA these are B-stage bytes, filled only after
// the gate, i.e. after this item's ticket) with cp.async (thread t: records t + 256 r, all in
// flight, the layout of norm_row_smem's window: record m at 16 m); warp 0 computes the Gemma rs
// with norm_row_smem's chains in its order (lane l: the chains of records l + 32 i, i in order,
// the same partials, tree and statistic); then warp w codes the steps w, w + 8, w + 16, w + 24 of
// the row with norm_row_smem's step code. Every value equals row_rs + row_quant bit for bit.
static_assert(kNormWindowBytes <= m3idxtc::unit_geom::kBStageEnd,
              "the token window lies in the op scratch's B-stage bytes");
__device__ __forceinline__ void norm_token(const NormArgs &a, int tok, int tid, uint8_t *win) {
  __shared__ float s_rs;
  const int lane = tid & 31, warp = tid >> 5, b = tok / kTokensPerRequest;
  constexpr int kWarpSteps = (kChainSteps + kConsumerWarps - 1) / kConsumerWarps; // 4
  static_assert(kWarpSteps == kRegSliceSteps, "the gamma registers of norm_row_smem");
  // the warp's gamma words (a layer constant: read before the predecessor's stamp)
  uint4 gm[kWarpSteps];
  {
    const uint4 *gsrc = reinterpret_cast<const uint4 *>(a.input_gamma) + lane;
#pragma unroll
    for (int k = 0; k < kWarpSteps; ++k) {
      const int i = warp + kConsumerWarps * k;
      gm[k] = __ldg(gsrc + 32 * (i < kChainSteps ? i : warp));
    }
  }
  // every thread that reads the row acquires the token's stamp itself (the warp's lanes poll the
  // same word in one request): its own acquire orders its row reads (cp.async: generic proxy)
  if (a.moe_ag != nullptr)
    m3ia::moe_input::wait_residual(a.moe_ag, tok, a.input_epoch);
  {
    const uint4 *src = reinterpret_cast<const uint4 *>(a.x_idx + size_t(tok) * kH);
    const uint32_t w_s = m3idx::smem_u32(win);
#pragma unroll
    for (int r = 0; r < (kRowRecords + kConsumerThreads - 1) / kConsumerThreads; ++r) {
      const int m = tid + kConsumerThreads * r;
      if (m < kRowRecords)
        cp_async_16(w_s + 16u * uint32_t(m), src + m);
    }
    cp_async_wait_all();
  }
  m3idx::consumer_sync(); // every record of the row is in the window
  const uint4 *rec = reinterpret_cast<const uint4 *>(win) + lane;
  if (warp == 0) {
    float c[8];
#pragma unroll
    for (int k = 0; k < 8; ++k)
      c[k] = 0.f;
#pragma unroll 4
    for (int i = 0; i < kChainSteps; ++i) {
      float v[8];
      unpack8(rec[32 * i], v);
#pragma unroll
      for (int k = 0; k < 8; ++k)
        c[k] = __fadd_rn(c[k], __fmul_rn(v[k], v[k]));
    }
    const float p0 = __fadd_rn(__fadd_rn(__fadd_rn(c[0], c[1]), c[2]), c[3]);
    const float p1 = __fadd_rn(__fadd_rn(__fadd_rn(c[4], c[5]), c[6]), c[7]);
    const float a0 = __shfl_sync(kFull, p0, lane >> 1), a1 = __shfl_sync(kFull, p1, lane >> 1);
    const float b0 = __shfl_sync(kFull, p0, 16 + (lane >> 1)),
                b1 = __shfl_sync(kFull, p1, 16 + (lane >> 1));
    const float pv = (lane & 1) ? a1 : a0, pw = (lane & 1) ? b1 : b0;
    const float rs0 = m3idx::gemma_rs_mean(m3idx::torch_tree_mean<kH>(__fadd_rn(pv, pw), lane),
                                           m3idx::kRmsNormEps);
    if (lane == 0)
      s_rs = rs0;
  }
  m3idx::consumer_sync(); // rs
  const float rs = s_rs;
  const int q4 = lane & 3;
#pragma unroll 1
  for (int k = 0; k < kWarpSteps; ++k) {
    const int i = warp + kConsumerWarps * k;
    if (i >= kChainSteps)
      break;
    const uint4 g = k == 0 ? gm[0] : k == 1 ? gm[1] : k == 2 ? gm[2] : gm[3];
    float z[8], w[8];
    unpack8(rec[32 * i], z);
    unpack8(g, w);
    uint32_t n[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float y0 = __fmul_rn(__fmul_rn(z[2 * j], rs), __fadd_rn(1.f, w[2 * j]));
      const float y1 = __fmul_rn(__fmul_rn(z[2 * j + 1], rs), __fadd_rn(1.f, w[2 * j + 1]));
      n[j] = m3idx::pack_bf16x2(y0, y1);
    }
    uint32_t amax_bf = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t lo = n[j] & 0x7fffu, hi = (n[j] >> 16) & 0x7fffu;
      amax_bf = amax_bf > lo ? amax_bf : lo;
      amax_bf = amax_bf > hi ? amax_bf : hi;
    }
#pragma unroll
    for (int off = 1; off < 4; off <<= 1) {
      const uint32_t other = __shfl_xor_sync(kFull, amax_bf, off);
      amax_bf = amax_bf > other ? amax_bf : other;
    }
    const int e = mx_exponent_bf16_bits(amax_bf);
    const float mul = m3idx::mx_scale_mul(e);
    uint32_t pq[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      pq[j] = m3idx::e4m3x2_from_f32(__fmul_rn(m3idx::bf16_lo(n[j]), mul),
                                     __fmul_rn(m3idx::bf16_hi(n[j]), mul));
    const uint32_t mask = m3idx::qmx_payload_mask(e);
    const int col = 256 * i + 8 * lane;
    *reinterpret_cast<uint2 *>(a.img_codes + m3idxtc::unit_geom::img_code_off(tok, col, kNCap)) =
        make_uint2((pq[0] | (pq[1] << 16)) & mask, (pq[2] | (pq[3] << 16)) & mask);
    if (q4 == 0)
      a.img_scales[m3idxtc::unit_geom::img_sf_off(tok, col, kNCap)] =
          uint8_t(m3idx::mx_scale_byte(e));
  }
  // the window's generic accesses precede later async-proxy use of the bytes (PROJ's B stages on
  // a PROJ CTA, SCORE / TOPK), the token's codes and scales precede the ticket
  m3idx::fence_proxy_async();
  m3idx::consumer_sync();
  if (tid == 0) {
    // the ticket reaching 8 (the request's tokens) is the PROJ gate's signal (release sequence);
    // the count stays until the call's last CTA resets it. A release reduction without a returned
    // value: the CTA goes on without the atomic's round trip; stamp_x[b] is published by the gate
    // of logical CTA kStampCta (norm_publish_stamps)
    m3idx::red_release_gpu_add(a.ticket_x + b, 1u);
  }
}

// The token item of a lookahead call with a predecessor, run by the consumer warps of a CTA whose
// token exists for B = kBMax (norm_early) from their first instructions while the producer warps
// run the entry (indexer_batch_body.cuh). join() is the consumers' wait for the producers' entry
// (named barrier 5: every entry store and launch_dependents precede it); every global store of the
// item follows it. Before join() the item reads only the request table's n_tokens word (written by
// the host before the launch), the predecessor's epoch word and the token's NORM stamp word (tid 0,
// issued together: one round trip; epoch-tagged words), the gamma row (a layer constant), and the
// token's row. The row (data of the immediate predecessor) is read by ONE thread, tid 0, the thread
// that acquired the stamp: after its acquire (fence.acquire.gpu when its relaxed read showed the
// epoch, Stamp::ready, else wait_residual) it executes fence.proxy.async.global and issues ONE bulk
// copy of the whole row into the window (complete_tx on the item's row barrier); the other threads
// read only the window's copy after their own wait on the row barrier (the bulk-copy consumers wait
// their barrier). The row barrier lies in the op scratch after the window and the partials, is
// initialized by tid 0 in every call of a live token (one use: parity 0) and invalidated once every
// thread passed its wait, before the item's ticket; the invalidation precedes the item's
// fence.proxy.async.shared::cta (every thread, after the image stores), since the bytes are later
// written by the async proxy. A token >= N initializes none. rs runs before join() (by a consumer
// barrier); the coding follows join(), the warp's steps two per turn of a rolled loop (two
// independent step chains per turn), each step storing its codes and scale byte. A token >= N (a
// smaller B) issues no copy and stores nothing. Thread 32 starts the row and the gamma row into L2
// at once (bulk prefetches: no value), warps 2 .. 7 lane 0 run warm() (the launch blob's constant
// lines) while the round trip is in flight. The arithmetic and the stores are norm_token's (bit for
// bit the reference NORM). The item's ticket is one release reduction; no epoch is read (stamp_x[b]
// is published by the gate of logical CTA kStampCta, norm_publish_stamps). The token item's image
// addresses: column 256 i + 8 lane of token tok (step i of lane lane) lies at a per-lane base (step
// 0's address) plus i strides, in the codes and in the scales (the K block is 2 i + lane / 16, the
// swizzled 16-B granule and the scale byte depend on lane and tok only).
constexpr size_t kImgCodeStep = m3idxtc::unit_geom::img_code_off(0, 256, kNCap);
constexpr size_t kImgSfStep = m3idxtc::unit_geom::img_sf_off(0, 256, kNCap);
__host__ __device__ constexpr bool token_image_steps_valid() {
  for (int tok = 0; tok < kSegTokens; ++tok)
    for (int lane = 0; lane < 32; ++lane)
      for (int i = 0; i < kChainSteps; ++i) {
        const int col = 256 * i + 8 * lane;
        if (m3idxtc::unit_geom::img_code_off(tok, col, kNCap) !=
                m3idxtc::unit_geom::img_code_off(tok, 8 * lane, kNCap) + size_t(i) * kImgCodeStep ||
            m3idxtc::unit_geom::img_sf_off(tok, col, kNCap) !=
                m3idxtc::unit_geom::img_sf_off(tok, 8 * lane, kNCap) + size_t(i) * kImgSfStep)
          return false;
      }
  return true;
}
static_assert(token_image_steps_valid(), "token image addresses: per-lane base + i x step stride");
struct TokenArgs {
  const int32_t *table; // the request table's words
  const __nv_bfloat16 *x_idx;
  const __nv_bfloat16 *input_gamma;
  const uint8_t *moe_ag; // the predecessor's arena (non-null)
  uint8_t *img_codes, *img_scales;
  uint32_t *ticket_x, *stamp_x;
  const uint32_t *epoch; // the call's private epoch (shared word of the entry)
};
template <class Warm, class Join, class After>
__device__ __forceinline__ void norm_token_entry(const TokenArgs &a, int cta, int tid, uint8_t *win,
                                                 Warm &&warm, Join &&join, After &&after) {
  __shared__ uint32_t s_live;
  __shared__ float s_rs2;
  // the 64 chain partials and the row barrier: the op scratch bytes right after the window
  // (B-stage bytes as well)
  constexpr uint32_t kRowBarOff = kNormWindowBytes + 64u * 4u;
  static_assert(kRowBarOff % 8u == 0 && kRowBarOff + 8u <= m3idxtc::unit_geom::kBStageEnd,
                "the partials and the row barrier lie in the B-stage bytes after the window");
  static_assert(kNormWindowBytes == uint32_t(kH) * 2u && kNormWindowBytes % 16u == 0,
                "one bulk copy moves the whole BF16 row into the window");
  float *s_part = reinterpret_cast<float *>(win + kNormWindowBytes);
  const uint32_t row_bar = m3idx::smem_u32(win + kRowBarOff);
  const int lane = tid & 31, warp = tid >> 5;
  const int tok = token_of_cta(cta), b = tok / kTokensPerRequest; // norm_early: tok >= 0
  constexpr int kWarpSteps = (kChainSteps + kConsumerWarps - 1) / kConsumerWarps; // 4
  if (tid == 0) {
    // one round trip: N, the predecessor's epoch word and the token's stamp word
    const int n = __ldcg(a.table + m3batch::kWordNTokens);
    const uint32_t ep = m3ia::moe_input::epoch(a.moe_ag, cta);
    const uint32_t st = m3idx::ld_relaxed_gpu(reinterpret_cast<const uint32_t *>(
        a.moe_ag + m3moe::arena::kStamps + 4 * size_t(m3moe::norm_token_stamp(tok))));
    const bool live = tok < n;
    if (live) {
      // the row barrier, only for a live token (its init is fenced before the copy and ordered
      // before every other thread's wait by the consumer barrier below); a token >= N performs no
      // shared-memory operation on these op-scratch bytes at all, so there is nothing to order
      // before their later async-proxy writes (SCORE's Q-image copies, TOPK's key staging)
      m3idxtc::mbar_init(row_bar, 1u);
      m3idxtc::mbar_fence_init();
      // this thread's own acquire of the stamp, then the proxy fence before its async-proxy read
      if (st == ep)
        m3idx::fence_acquire_gpu(); // Stamp::ready: the relaxed read showed the epoch
      else
        m3ia::moe_input::wait_residual(a.moe_ag, tok, ep);
      asm volatile("fence.proxy.async.global;" ::: "memory");
      m3idxtc::mbar_arrive_expect_tx(row_bar, kNormWindowBytes);
      m3idxtc::bulk_g2s(m3idx::smem_u32(win), a.x_idx + size_t(tok) * kH, kNormWindowBytes,
                        row_bar);
    }
    s_live = live ? 1u : 0u;
  } else if (tid == 32) {
    m3idxtc::prefetch_l2_bulk(a.x_idx + size_t(tok) * kH, uint32_t(kH) * 2u);
    m3idxtc::prefetch_l2_bulk(a.input_gamma, uint32_t(kH) * 2u);
  } else if (warp >= 2 && lane == 0) {
    warm(warp - 2);
  }
  __syncwarp();
  uint4 gm[kWarpSteps];
  {
    const uint4 *gsrc = reinterpret_cast<const uint4 *>(a.input_gamma) + lane;
#pragma unroll
    for (int k = 0; k < kWarpSteps; ++k) {
      const int i = warp + kConsumerWarps * k;
      gm[k] = __ldg(gsrc + 32 * (i < kChainSteps ? i : warp));
    }
  }
  m3idx::consumer_sync(); // s_live; the row barrier's init precedes every thread's wait
  if (s_live == 0u) {
    // a token >= N: no row barrier was initialized, no copy issued, no thread waits
    join();
    if (tid == 0)
      after(); // a token >= N: the caller's after-ticket work right after the join
    return;
  }
  m3idxtc::mbar_wait(row_bar,
                     0u); // the whole row is in the window (tid 0's copy, one use: parity 0)
  const uint4 *rec = reinterpret_cast<const uint4 *>(win) + lane;
  {
    // thread t = 4 v + j: the chain (v, j) = the squares of the elements 256 i + t, i = 0 .. 27 in
    // i order (row_rs's chain c[k] of lane l is the chain 8 l + k: the same sequence of adds)
    static_assert(kConsumerThreads == 4 * 64 && kH == 256 * kChainSteps,
                  "one chain (v, j) per consumer thread");
    const uint16_t *el = reinterpret_cast<const uint16_t *>(win) + tid;
    float c = 0.f;
#pragma unroll 4
    for (int i = 0; i < kChainSteps; ++i) {
      const float v = __uint_as_float(uint32_t(el[256 * i]) << 16);
      c = __fadd_rn(c, __fmul_rn(v, v));
    }
    // the partial of v: ((c_{v,0} + c_{v,1}) + c_{v,2}) + c_{v,3}, held by thread 4 v
    const float c1 = __shfl_down_sync(kFull, c, 1), c2 = __shfl_down_sync(kFull, c, 2),
                c3 = __shfl_down_sync(kFull, c, 3);
    if ((tid & 3) == 0)
      s_part[tid >> 2] = __fadd_rn(__fadd_rn(__fadd_rn(c, c1), c2), c3);
  }
  m3idx::consumer_sync(); // the 64 partials; every thread passed its wait on the row barrier
  if (tid == 32)
    m3idxtc::mbar_inval(row_bar); // before the item's ticket (program order, consumer barrier)
  if (warp == 0) {
    // the tree input of lane: partial(lane) + partial(lane + 32), as row_rs
    const float rs0 = m3idx::gemma_rs_mean(
        m3idx::torch_tree_mean<kH>(__fadd_rn(s_part[lane], s_part[lane + 32]), lane),
        m3idx::kRmsNormEps);
    if (lane == 0)
      s_rs2 = rs0;
  }
  // rs to every consumer thread (warp 0's store precedes the consumer barrier)
  m3idx::consumer_sync();
  const float rs = s_rs2;
  const int q4 = lane & 3;
  // the producers' entry (launch_dependents, the private epoch) before the item's first store
  join();
  // the warp's steps two per turn of a rolled loop: turn 0 codes steps w and w + 8, turn 1 steps
  // w + 16 and w + 24 (w + 24 exists for w < 4), so each turn runs two independent step chains
  // (their shared-memory, shuffle and conversion latencies overlap) with two copies of the step
  // code (a call fetches the item's instructions cold, so the item's code size is on the
  // NORM -> PROJ path); each step stores its codes and scale byte (same values, same bytes). The
  // turn's gamma words are the registers of its two steps (gm[2 t], gm[2 t + 1]), moved down after
  // turn 0; a second step that does not exist (w + 24 for w >= 4) is coded from step w + 16's
  // record and gm[3] (the gamma words of step w) and not stored.
  static_assert(kWarpSteps == 4 && kConsumerWarps * 3 < kChainSteps &&
                    kChainSteps <= kConsumerWarps * kWarpSteps,
                "steps w, w + 8, w + 16 exist for every warp, w + 24 for some");
  // y = (z rs)(1 + gamma) element by element as FP32 pairs (the same two roundings per element as
  // __fmul_rn(__fmul_rn(z, rs), __fadd_rn(1, gamma))), rounded to BF16 pairs; the amax of the eight
  // BF16 magnitudes (the 15-bit patterns) by halfword maxima (the same maximum as the scalar chain)
  const uint64_t rs2 = f2_pair(__float_as_uint(rs), __float_as_uint(rs));
  const uint64_t one2 = f2_pair(0x3f800000u, 0x3f800000u);
  const auto code_step = [&](int i, const uint4 &g, uint2 &code, uint32_t &sbyte) {
    const uint4 r = rec[32 * i];
    const uint32_t zw[4] = {r.x, r.y, r.z, r.w}, gw[4] = {g.x, g.y, g.z, g.w};
    uint32_t n[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      n[j] = f2_bf16x2(f2_mul(f2_mul(f2_of_bf16x2(zw[j]), rs2), f2_add(one2, f2_of_bf16x2(gw[j]))));
    const uint32_t m2 = max_u16x2(max_u16x2(n[0] & 0x7fff7fffu, n[1] & 0x7fff7fffu),
                                  max_u16x2(n[2] & 0x7fff7fffu, n[3] & 0x7fff7fffu));
    uint32_t amax_bf = (m2 & 0xffffu) > (m2 >> 16) ? (m2 & 0xffffu) : (m2 >> 16);
#pragma unroll
    for (int off = 1; off < 4; off <<= 1) {
      const uint32_t other = __shfl_xor_sync(kFull, amax_bf, off);
      amax_bf = amax_bf > other ? amax_bf : other;
    }
    const int e = mx_exponent_bf16_mag(amax_bf); // amax_bf <= 0x7fff
    const float mul = m3idx::mx_scale_mul(e);
    const uint64_t mul2 = f2_pair(__float_as_uint(mul), __float_as_uint(mul));
    uint32_t pq[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      pq[j] = f2_e4m3x2(f2_mul(f2_of_bf16x2(n[j]), mul2));
    const uint32_t mask = m3idx::qmx_payload_mask(e);
    code = make_uint2((pq[0] | (pq[1] << 16)) & mask, (pq[2] | (pq[3] << 16)) & mask);
    sbyte = m3idx::mx_scale_byte(e);
  };
  // the lane's image addresses of step 0 (token_image_steps_valid: step i adds i strides)
  uint8_t *const code0 = a.img_codes + m3idxtc::unit_geom::img_code_off(tok, 8 * lane, kNCap);
  uint8_t *const sf0 = a.img_scales + m3idxtc::unit_geom::img_sf_off(tok, 8 * lane, kNCap);
  uint4 g0 = gm[0], g1 = gm[1];
#pragma unroll 1
  for (int t = 0; t < 2; ++t) {
    const int i0 = warp + 2 * kConsumerWarps * t, i1r = i0 + kConsumerWarps;
    const bool v1 = i1r < kChainSteps; // the turn's second step exists
    const int i1 = v1 ? i1r : i0;
    uint2 c0, c1;
    uint32_t s0, s1;
    code_step(i0, g0, c0, s0);
    code_step(i1, g1, c1, s1); // a step that does not exist (v1 false) is coded and not stored
    *reinterpret_cast<uint2 *>(code0 + size_t(i0) * kImgCodeStep) = c0;
    if (q4 == 0)
      sf0[size_t(i0) * kImgSfStep] = uint8_t(s0);
    if (v1) {
      *reinterpret_cast<uint2 *>(code0 + size_t(i1) * kImgCodeStep) = c1;
      if (q4 == 0)
        sf0[size_t(i1) * kImgSfStep] = uint8_t(s1);
    }
    g0 = gm[2];
    g1 = gm[3];
  }
  m3idx::fence_proxy_async();
  m3idx::consumer_sync();
  if (tid == 0) {
    // as norm_token: one release reduction (no round trip on the CTA's way to its PROJ unit); the
    // gate of logical CTA kStampCta publishes stamp_x[b]
    m3idx::red_release_gpu_add(a.ticket_x + b, 1u);
    after(); // the caller's after-ticket work (the CTA's PROJ unit pages)
  }
}

// The NORM items per request: the PROJ gate's ticket target (lookahead: one item per token).
__host__ __device__ constexpr int norm_request_items(int lookahead, int n_tokens) {
  return lookahead != 0 ? kTokensPerRequest : policy::norm_slices(n_tokens);
}

// All 256 consumer threads: item (request b, slice s of slices). stage: the CTA's idle dynamic
// shared memory (the window path), nullptr: the two-pass path.
__device__ __forceinline__ void norm_item(const NormArgs &a, int b, int s, int slices, int tid,
                                          uint8_t *stage) {
  const int lane = tid & 31, warp = tid >> 5;
  static_assert(kConsumerWarps == kTokensPerRequest, "one consumer warp per token of a request");
  const int tok = kTokensPerRequest * b + warp;
  const int count = kRowGroups / slices;
  const bool window =
      stage != nullptr && a.lookahead != 0 && count % 8 == 0 && count / 8 <= kRegSliceSteps;
  const int st0 = s * (count / 8), nst = count / 8;
  // the slice's gamma words (a layer constant: read before the predecessor's stamp)
  uint4 gm[kRegSliceSteps];
  if (window) {
    const uint4 *gsrc = reinterpret_cast<const uint4 *>(a.input_gamma) + lane;
#pragma unroll
    for (int k = 0; k < kRegSliceSteps; ++k)
      gm[k] = __ldg(gsrc + 32 * (k < nst ? st0 + k : st0));
  }
  // every lane that reads the token's rows acquires its stamp itself (the lanes poll the same word
  // in one request): its own acquire orders its row reads
  if (a.moe_ag != nullptr)
    m3ia::moe_input::wait_residual(a.moe_ag, tok, a.input_epoch);
  if (window) {
    norm_row_smem(a, tok, st0, nst, gm, stage + size_t(warp) * kNormWindowBytes, lane);
    // the window's generic accesses precede later async-proxy use of the bytes (SCORE / TOPK)
    m3idx::fence_proxy_async();
  } else {
    const float rs = row_rs(a, tok, lane);
    row_quant(a, tok, s * count, count, rs, lane);
  }
  // the item's codes and scales are stored: the request's xq ticket (one thread, after the
  // barrier; the PROJ B lane orders its bulk copies behind the ticket with fence.proxy.async)
  m3idx::consumer_sync();
  if (tid == 0) {
    // the ticket reaching s_n is the PROJ gate's signal (a release sequence: its acquire of the
    // count synchronizes with every item's release); the count stays until the call's last CTA
    // resets it, the last item still publishes the request's stamp
    const uint32_t old = m3idx::atom_add_release_gpu(a.ticket_x + b, 1u);
    if (old + 1u == uint32_t(slices)) {
      m3idx::fence_acquire_gpu();
      m3idx::st_release_gpu(a.stamp_x + b, a.epoch);
    }
  }
}

// All 256 consumer threads: the call's NORM items, item i = (request i / s_n, slice i % s_n). CTA c
// starts with the static item c < U = min(kGrid, items); every CTA then claims items U + claim
// until the table is empty.
// Not inlined: the NORM of the call forms other than lookahead with a predecessor (whose tokens run
// in norm_token_entry) is kept out of the kernel's hot code (one copy, called once per CTA).
__device__ __noinline__ void norm_items(const NormArgs &a, const BatchShape &s, int cta, int tid,
                                        uint8_t *stage, uint8_t *win) {
  __shared__ int s_item;
  if (a.lookahead != 0) {
    // one static item per token (N <= kSegTokens <= kGrid: nothing to claim), on CTA token_cta_of
    const int tok = token_of_cta(cta);
    if (tok >= 0 && tok < s.n_tokens)
      norm_token(a, tok, tid, win);
    return;
  }
  const int slices = policy::norm_slices(s.n_tokens);
  static_assert(policy::norm_slices_valid(), "every slice is whole four-group warp passes");
  const int items = s.n_requests * slices;
  const int base = imin(kGrid, items);
  const int w = kGrid - 1 - cta; // static items from the last CTA down (the PROJ CTAs come first)
  int item = w < base ? w : -1;
  if (items <= kGrid && item < 0)
    return; // every item is static: nothing to claim
#pragma unroll 1
  for (;;) {
    if (item < 0) {
      if (items <= kGrid)
        break;
      if (tid == 0)
        s_item = base + int(atomicAdd(a.claim, 1u));
      m3idx::consumer_sync();
      item = s_item;
    }
    if (item >= items)
      break;
    norm_item(a, item / slices, item % slices, slices, tid, stage);
    item = -1;
  }
}

// Lookahead calls: the token items' tickets are release reductions without a returned value, so no
// token knows it was its request's last; the request's stamp_x[b] = epoch (no reader in the call:
// the protocol word keeps its value) is stored instead by ONE writer per call: lane 0 of the PROJ B
// warp of logical CTA kStampCta (the K head's split-0 unit, a PROJ CTA of every compute call
// without a NORM token), right after its gate acquired every ticket of the pass (norm_pass_ready's
// fence.acquire: the stamp is stored after every token's image). The other forms keep the s_n-th
// item's stamp (norm_item).
constexpr int kStampCta = kKTileCta;
static_assert(kStampCta < kProjFree && token_of_cta(kStampCta) < 0,
              "the stamp writer is a PROJ CTA without a NORM token");
// passes: the call's PROJ passes (their gates all passed on the calling thread): the stamps of
// requests 0 .. n_requests - 1 with one release fence and relaxed stores.
__device__ __forceinline__ void norm_publish_stamps(uint32_t *stamp_x, uint32_t epoch, int passes,
                                                    int n_requests) {
  constexpr int kPassRequests = kTcPassTokens / kTokensPerRequest;
  const int b1 = imin(n_requests, passes * kPassRequests);
  m3idx::fence_acq_rel_gpu();
#pragma unroll 1
  for (int b = 0; b < b1; ++b)
    m3idx::st_relaxed_gpu(stamp_x + b, epoch);
}

// The PROJ producer's B warp (every lane, converged; gate of pass `pass`): the token image rows of
// the pass's requests are complete (every request's item ticket holds s_n); the caller's
// fence.proxy.async.global then orders its bulk copies. Under the segment's range a call is one
// pass of at most four requests (static_assert): their tickets are the first 16 B of ticket_x (a
// 128-B line of the private header), read by ONE relaxed 16-B load per poll (four relaxed 32-bit
// reads, each a single-copy-atomic word; the tickets only grow during the call). Polls are
// pipelined: up to kGatePolls are in flight, one issued every ~kGateGapNs, so that the gate sees
// the last ticket about one L2 round trip after it lands (a poll issued only after the previous one
// returned adds up to one more round trip). Then fence.acquire.gpu orders the reads behind the
// items' release atomics (the release sequence of each ticket). Load on the ticket line: one poll
// per CTA every ~kGateGapNs or one round trip / kGatePolls, whichever is longer. With the late-CTA
// table of policy::late_ctas the short gap gives the lower step time on B300, the 16-B polls of the
// PROJ CTAs on the ticket line notwithstanding.
constexpr int kGatePolls = 3;
constexpr unsigned kGateGapNs = 32;
__device__ __forceinline__ uint4 ld_relaxed_gpu_v4(const uint32_t *a) {
  uint4 v;
  asm volatile("ld.relaxed.gpu.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(a)
               : "memory");
  return v;
}
__device__ __forceinline__ void norm_pass_ready(const uint32_t *ticket_x, uint32_t slices,
                                                int n_requests) {
  static_assert(SegRange::kBMax <= 4 && kTokensPerRequest * SegRange::kBMax <= kTcPassTokens &&
                    priv::kHdrTicketXq % 16 == 0,
                "one pass of at most four requests: their tickets in one aligned 16-B load");
  const uint32_t t = slices; // the value every ticket of the call's only pass reaches
  const int nb = n_requests;
  const auto ready = [&](const uint4 &v) {
    return v.x == t && (nb < 2 || v.y == t) && (nb < 3 || v.z == t) && (nb < 4 || v.w == t);
  };
  static_assert(kGatePolls == 3, "the unrolled poll ring below");
  uint4 r0 = ld_relaxed_gpu_v4(ticket_x);
  __nanosleep(kGateGapNs);
  uint4 r1 = ld_relaxed_gpu_v4(ticket_x);
  __nanosleep(kGateGapNs);
  uint4 r2 = ld_relaxed_gpu_v4(ticket_x);
#pragma unroll 1
  for (;;) {
    // the oldest poll first (each check waits only for its own load), then it is reissued
    if (ready(r0))
      break;
    r0 = ld_relaxed_gpu_v4(ticket_x);
    __nanosleep(kGateGapNs);
    if (ready(r1))
      break;
    r1 = ld_relaxed_gpu_v4(ticket_x);
    __nanosleep(kGateGapNs);
    if (ready(r2))
      break;
    r2 = ld_relaxed_gpu_v4(ticket_x);
    __nanosleep(kGateGapNs);
  }
  m3idx::fence_acquire_gpu();
}

} // namespace norm
} // namespace m3idxb
