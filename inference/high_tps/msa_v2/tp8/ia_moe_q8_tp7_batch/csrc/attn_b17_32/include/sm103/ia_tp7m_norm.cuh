#pragma once
// NORM phase of the layer kernel (ranks 1..7): x^ = the Gemma RMS norm of z = x + residual as the
// xq unit image (the B operand of the PROJ units, ia_tp7m_regions.h), and residual_out = BF16(z).
// Placement (NORM by token: phase_norm below, ia_tp7m_policy.h): token tok on CTA tok mod kGrid
// (token slot r = tok / kGrid), coded by a group of 4 consumer warps (all 8 when the CTA has one
// token); the group reduces the token's whole row once, so the result does not depend on the
// slicing, then codes the row's 224 K32 groups (one whole group per thread at a time; the ABI's two
// slices of 112 groups are the X-ready count only) and stores their residual_out columns. Rows: x
// from the predecessor MoE's all-gather packets (moe_packet_input.cuh, the header-generation
// reader, epoch = that MoE arena's epoch word of this CTA) when MegaArgs::moe_ag is set, else
// MegaArgs::x; the residual rows behind the token's NORM stamp of that MoE (plain rows without a
// predecessor). Arithmetic (the single-request package's attention NORM, in its order): the sum of
// squares in 64 x 4 chains (chain (v, j) adds the squares of the elements 4 v + 256 i + j, i = 0 ..
// 27, in i order; the partial of v is ((c0 + c1) + c2) + c3), the torch tree mean of the 64
// partials, rs = rsqrt(mean + eps); y = (z rs)(1 + gamma) rounded to BF16; per K32 group the MX
// exponent e of the BF16 amax, the E4M3 codes of y 2^-e (satfinite; zero when e = -127) and the
// scale byte e + 127. The token's group of 4 consumer warps reduces the row once: group warp q
// forms the partials of v = 16 q .. 16 q + 15, two lanes per partial (each lane two of its chains
// (v, j), row_part_group); with one token in the CTA all 8 warps: warp q the partials of v = 8 q ..
// 8 q + 7, four lanes per partial (one chain (v, j) each, row_part_group8); every chain in i order;
// the coding is one whole K32 group per thread at a time (row_group: the group's amax over the
// thread's own 32 values), per value the same arithmetic. Readiness (batched per CTA): after the
// image and residual_out stores of the CTA's tokens every consumer warp meets on the consumer
// barrier, then thread 0 makes one release arrival of 2 x (the CTA's tokens) on each X-ready
// replica line (fence.release.gpu, then relaxed adds: ia_m3_sync.cuh rep_arrive; 2 per token in
// total, ia_m3_abi.h x_ready_arrivals); the PROJ units gate their B stages on them, the layer's MoE
// its reads of residual_out.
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

// The by-token code has the single-request package's chain order and per-value arithmetic
// (row_part_group / row_part_group8; the coding by whole K32 groups per thread, row_group).
constexpr uint32_t kStashRow = uint32_t(kH) * 2u; // one BF16 row of the stash: x, residual or gamma

// ---- NORM by token: token tok on CTA tok mod kGrid, token slot r = tok / kGrid, consumer warps
//   4 r .. 4 r + 3 (the token's group, group warp q = warp - 4 r) ----
// The group stashes the token's x and residual rows once (one bulk copy each; slot 0 also the
// whole gamma row, shared by both slices and both tokens of the CTA), reduces the row once (group
// warp q: the chains 16 q .. 16 q + 15 of the row's 64, two sub-chains per lane), and codes the
// row's 224 K32 groups, one whole group per thread at a time (group thread gtid: groups gtid,
// gtid + 128). Then every consumer warp of the CTA meets on the consumer barrier and thread 0 makes
// the CTA's X-ready arrival (2 per token in total, the ABI's count; the end of phase_norm). The
// values are the single-request package's bit for bit: the same chains in the same order, the
// same partial sums, the same tree and the same per-element coding.
constexpr int kTokSlots = 2;                   // tokens of a CTA at most (N <= 2 kGrid)
constexpr uint32_t kTokStash = 2u * kStashRow; // x row, residual row: 28,672 B
constexpr uint32_t kGammaOff = uint32_t(kTokSlots) * kTokStash; // the gamma row (14,336 B)
constexpr uint32_t kPartOff =
    kGammaOff + kStashRow; // float [kTokSlots][64]: the row's chain partials
constexpr uint32_t kNormSmemEnd = kPartOff + uint32_t(kTokSlots) * 64u * 4u;
constexpr int kGroupWarps = 4;
constexpr int kBarGroup = 6; // named barriers 6, 7: the token groups (128 threads)
// named barriers 8 .. 11 are not used: the CTA's X-ready arrival follows one consumer barrier (the
// end of phase_norm)
static_assert(kTokSlots * kGrid >= tp7m_policy::kNMax &&
                  kTokSlots * kGroupWarps <= kConsumerWarps && kNormSmemEnd <= kOpScratchBytes &&
                  kTokStash % 16u == 0u && kGammaOff % 16u == 0u && kPartOff % 16u == 0u &&
                  tp7m_policy::kNormSlices == 2 && kRowGroups == 224 && kRowGroups % 32 == 0 &&
                  kRowGroups <= 2 * 32 * kGroupWarps && kStashRow % 128u == 0u,
              "NORM by token: at most two tokens per CTA, their stashes inside the op scratch (the "
              "ring stays free for the PROJ prefetch); 224 K32 groups: at most two per thread of a "
              "four-warp group; 128-B aligned rows (the rotated chunk reads of row_group)");

__device__ __forceinline__ uint32_t lds_32(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.b32 %0, [%1];" : "=r"(v) : "r"(a));
  return v;
}

// Group warp q: the partials of chains v = 16 q + lane / 2 (sub-chains 2 (lane & 1), + 1: one bf16
// pair per step), the single-request order: c_j += z^2 over i = 0 .. 27, partial = ((c0 + c1) + c2)
// + c3 (the even lane holds c0, c1, the odd lane c2, c3); the even lane stores it.
__device__ __forceinline__ void row_part_group(uint32_t sx, uint32_t sr, uint32_t part, int q,
                                               int lane) {
  const int v = 16 * q + (lane >> 1);
  const uint32_t off0 = uint32_t(8 * v + 4 * (lane & 1));
  float c0 = 0.f, c1 = 0.f;
#pragma unroll 7
  for (int i = 0; i < kChainSteps; ++i) {
    const uint32_t o = off0 + 512u * uint32_t(i);
    const uint32_t xw = lds_32(sx + o), rw = lds_32(sr + o);
    // z = RN(x + r) with r taken as BF16 by the mixed-precision add (the same value)
    const float z0 = add_f32_bf16_lo(rw, bf16_lo(xw)), z1 = add_f32_bf16_hi(rw, bf16_hi(xw));
    c0 = __fadd_rn(c0, __fmul_rn(z0, z0));
    c1 = __fadd_rn(c1, __fmul_rn(z1, z1));
  }
  const float s01 = __fadd_rn(c0, c1);
  const float c2 = __shfl_down_sync(kFull, c0, 1), c3 = __shfl_down_sync(kFull, c1, 1);
  if ((lane & 1) == 0)
    asm volatile("st.shared.f32 [%0], %1;" ::"r"(part + 4u * uint32_t(v)),
                 "f"(__fadd_rn(__fadd_rn(s01, c2), c3))
                 : "memory");
}

// Group warp q of 8 (a CTA with one token: the token's group is all eight consumer warps): chain v
// = 8 q + lane / 4, sub-chain j = lane & 3 (the bf16 element 4 v + 256 i + j of step i), the
// single-request order: c_j += z^2 over i = 0 .. 27; partial = ((c0 + c1) + c2) + c3 from lanes 4 m
// .. 4 m + 3; lane 4 m stores it. The same chains, sums and partials as row_part_group (bit for
// bit).
__device__ __forceinline__ void row_part_group8(uint32_t sx, uint32_t sr, uint32_t part, int q,
                                                int lane) {
  const int v = 8 * q + (lane >> 2), j = lane & 3;
  const uint32_t off0 = uint32_t(8 * v + 2 * j);
  float c = 0.f;
#pragma unroll 7
  for (int i = 0; i < kChainSteps; ++i) {
    const uint32_t o = off0 + 512u * uint32_t(i);
    uint32_t xh, rh;
    asm volatile("ld.shared.u16 %0, [%1];" : "=r"(xh) : "r"(sx + o));
    asm volatile("ld.shared.u16 %0, [%1];" : "=r"(rh) : "r"(sr + o));
    const float z =
        add_f32_bf16_lo(rh, __uint_as_float(xh << 16)); // RN(x + r), r by the mixed-precision add
    c = __fadd_rn(c, __fmul_rn(z, z));
  }
  const float c1 = __shfl_down_sync(kFull, c, 1), c2 = __shfl_down_sync(kFull, c, 2),
              c3 = __shfl_down_sync(kFull, c, 3);
  if (j == 0)
    asm volatile("st.shared.f32 [%0], %1;" ::"r"(part + 4u * uint32_t(v)),
                 "f"(__fadd_rn(__fadd_rn(__fadd_rn(c, c1), c2), c3))
                 : "memory");
}

// One thread: the whole K32 group grp of token tok (columns 32 grp .. 32 grp + 31), from the
// stashed x, residual and gamma rows: residual_out = RN(x + r) (BF16), y = RN(RN(z rs) w) with w =
// RN(1 + gamma) rounded to BF16, the group's BF16 amax over the thread's own 32 values (the
// magnitude bits by max.u16x2, no shuffle), its MX exponent e, the 32 E4M3 codes of y 2^-e
// (satfinite, zero for e = -127) and the scale byte e + 127. Per value the arithmetic of the
// single-request package's per-step body (the mixed-precision adds, the mul.rn.f32x2 pair
// products, the mixed-precision code products), and the amax is the maximum of the same 32
// magnitudes (exact, order-free): every residual_out value, code and scale byte is bitwise that
// body's. The four 16-B chunks of each row are read in a lane-rotated order (slot c holds chunk
// (c + rot) & 3, rot = (lane >> 1) & 3) so that the eight lanes of a quarter warp read eight
// distinct 16-B bank groups (a lane's group spans 64 B: without the rotation its lanes would meet
// on two). z and the codes are staged in the thread's own group bytes of the x / residual stash and
// stored by the warp as whole rows (row_group_out); the scale byte is stored here.
__device__ __forceinline__ void row_group(const Rows &a, int tok, int grp, float rs, uint32_t sx,
                                          uint32_t sr, uint32_t sg, int lane) {
  const int col0 = 32 * grp;
  const int rot = (lane >> 1) & 3;
  uint4 xv[4], rv[4], gv[4];
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const uint32_t off = 2u * uint32_t(col0 + 8 * ((c + rot) & 3));
    xv[c] = lds_128(sx + off);
    rv[c] = lds_128(sr + off);
    gv[c] = lds_128(sg + off);
  }
  uint64_t rs2;
  asm("mov.b64 %0, {%1, %1};" : "=l"(rs2) : "f"(rs));
  uint32_t zo[16], nn[16], m2[16];
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const uint32_t xw[4] = {xv[c].x, xv[c].y, xv[c].z, xv[c].w},
                   rw[4] = {rv[c].x, rv[c].y, rv[c].z, rv[c].w},
                   gw[4] = {gv[c].x, gv[c].y, gv[c].z, gv[c].w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      // RN(x + r) and RN(1 + gamma) with the BF16 operand taken by the mixed-precision add (the
      // same values)
      const float z0 = add_f32_bf16_lo(rw[k], bf16_lo(xw[k])),
                  z1 = add_f32_bf16_hi(rw[k], bf16_hi(xw[k]));
      zo[4 * c + k] = pack_bf16x2(z0, z1);
      const float w0 = add_f32_bf16_lo(gw[k], 1.f), w1 = add_f32_bf16_hi(gw[k], 1.f);
      // RN(RN(z rs) w) of the pair by two mul.rn.f32x2 (each element rounded on its own)
      float n0, n1;
      asm("{\n\t.reg .b64 zv, wv, tv, uv;\n\tmov.b64 zv, {%2, %3};\n\tmov.b64 wv, {%5, %6};\n\t"
          "mul.rn.f32x2 tv, zv, %4;\n\tmul.rn.f32x2 uv, tv, wv;\n\tmov.b64 {%0, %1}, uv;\n\t}"
          : "=f"(n0), "=f"(n1)
          : "f"(z0), "f"(z1), "l"(rs2), "f"(w0), "f"(w1));
      nn[4 * c + k] = pack_bf16x2(n0, n1);
      m2[4 * c + k] = nn[4 * c + k] & 0x7fff7fffu; // the magnitude bits of both halves
    }
  }
  // the group's amax: a max.u16x2 tree over the 16 words (unsigned 16-bit maxima: exact and
  // order-free), then the halves
#pragma unroll
  for (int w = 8; w >= 1; w >>= 1)
#pragma unroll
    for (int i = 0; i < w; ++i)
      asm("max.u16x2 %0, %1, %2;" : "=r"(m2[i]) : "r"(m2[i]), "r"(m2[i + w]));
  const uint32_t amax_bf = (m2[0] & 0xffffu) > (m2[0] >> 16) ? (m2[0] & 0xffffu) : (m2[0] >> 16);
  // z and the codes are staged in this thread's own group bytes of the stash (the x and residual
  // chunks it alone read, already in registers; the row reduction read the stash before the group
  // barrier that precedes rs), so the warp then stores whole rows (row_group_out: coalesced 16-B
  // stores) instead of 64-B-strided chunks
#pragma unroll
  for (int c = 0; c < 4; ++c)
    sts_128(sx + 2u * uint32_t(col0 + 8 * ((c + rot) & 3)),
            make_uint4(zo[4 * c], zo[4 * c + 1], zo[4 * c + 2], zo[4 * c + 3]));
  const int e = mx_exponent_bf16_value(__uint_as_float(amax_bf << 16));
  const float mul = mx_scale_mul(e);
  const uint32_t mask = qmx_payload_mask(e);
  // mul = 2^-e (e in [-127, 127]: normal or 2^-127) is a BF16 value: its bits' high half; each
  // product RN(nn x mul) by one mixed-precision fma with c = -0 (mul_bf16_lo_bf16 / _hi_bf16), the
  // same values as __fmul_rn
  const uint32_t mb = __float_as_uint(mul) >> 16;
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const uint32_t p01 =
        e4m3x2_from_f32(mul_bf16_lo_bf16(nn[4 * c], mb), mul_bf16_hi_bf16(nn[4 * c], mb));
    const uint32_t p23 =
        e4m3x2_from_f32(mul_bf16_lo_bf16(nn[4 * c + 1], mb), mul_bf16_hi_bf16(nn[4 * c + 1], mb));
    const uint32_t p45 =
        e4m3x2_from_f32(mul_bf16_lo_bf16(nn[4 * c + 2], mb), mul_bf16_hi_bf16(nn[4 * c + 2], mb));
    const uint32_t p67 =
        e4m3x2_from_f32(mul_bf16_lo_bf16(nn[4 * c + 3], mb), mul_bf16_hi_bf16(nn[4 * c + 3], mb));
    // the 8 codes of columns 8 q .. 8 q + 7 of the group at byte 8 q of its 64-B residual-stash
    // bytes
    asm volatile("st.shared.v2.b32 [%0], {%1, %2};" ::"r"(sr + 2u * uint32_t(col0) +
                                                          8u * uint32_t((c + rot) & 3)),
                 "r"((p01 | (p23 << 16)) & mask), "r"((p45 | (p67 << 16)) & mask)
                 : "memory");
  }
  a.arena[region::xq_sf_off(tok, col0)] = uint8_t(mx_scale_byte(e));
}

// One warp, after its 32 threads' row_group calls of the K32 groups gb .. gb + 31 (gb a multiple of
// 32) and a __syncwarp: the block's staged residual_out values (2 KiB: sx bytes [64 gb, 64 gb +
// 2048), the row's columns 32 gb .. 32 gb + 1023) by 16-B stores, consecutive lanes consecutive
// bytes (8-B pairs when the row is not 16-B aligned), and its staged codes as the image's eight
// 128-B K-block lines (lane: K block gb / 4 + lane / 8 + 4 k, logical 16-B chunk lane % 8 = the
// group 4 kb + chunk / 2's half chunk % 2, stored at its swizzled position xq_code_off).
__device__ __forceinline__ void row_group_out(const Rows &a, int tok, int gb, uint32_t sx,
                                              uint32_t sr, int lane) {
  const size_t row = size_t(tok) * kH;
  if (a.residual_out != nullptr) {
    __nv_bfloat16 *dst0 = a.residual_out + row + 32 * gb;
    const bool al16 = (reinterpret_cast<uintptr_t>(dst0) & 15u) == 0u;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint4 v = lds_128(sx + 64u * uint32_t(gb) + 512u * uint32_t(k) + 16u * uint32_t(lane));
      __nv_bfloat16 *dst = dst0 + 256 * k + 8 * lane;
      if (al16) {
        *reinterpret_cast<uint4 *>(dst) = v;
      } else {
        reinterpret_cast<uint2 *>(dst)[0] = make_uint2(v.x, v.y);
        reinterpret_cast<uint2 *>(dst)[1] = make_uint2(v.z, v.w);
      }
    }
  }
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int kb = gb / 4 + lane / 8 + 4 * k, c16 = lane % 8;
    const uint4 v = lds_128(sr + 64u * uint32_t(4 * kb + c16 / 2) + 16u * uint32_t(c16 % 2));
    *reinterpret_cast<uint4 *>(a.arena + region::xq_code_off(tok, 128 * kb + 16 * c16)) = v;
  }
}

} // namespace norm

// Early NORM copies: on the plain path (no MoE predecessor arena: MegaArgs::moe_ag == nullptr) with
// 16-B aligned rows, thread 0 issues the token slots' bulk copies at kernel entry, right after the
// shape load and the slot mbarriers' initialization (mbar_fence_init), before the slot bookkeeping,
// the TMEM allocation and the entry CTA barrier; the slot's group (phase_norm) then skips its issue
// and waits the same mbarrier (parity 0, the same expect_tx bytes and copies). norm_early is the
// shared, deterministic condition (the same values in both places).
template <class Ctx_> __device__ __forceinline__ bool norm_early(const Ctx_ &c, int r) {
  const MegaArgs &am = *c.ix;
  const int tok = c.cta + kGrid * r;
  if (am.moe_ag != nullptr || tok >= c.shape.n_tokens)
    return false;
  const __nv_bfloat16 *xrow = am.x + size_t(tok) * kH, *rrow = am.residual + size_t(tok) * kH;
  return ((reinterpret_cast<uintptr_t>(am.input_gamma) | reinterpret_cast<uintptr_t>(rrow) |
           reinterpret_cast<uintptr_t>(xrow)) &
          15u) == 0u;
}
// Slot 0 of a CTA below the instance's smallest token count (cta < kNMin <= N: token cta exists in
// every call the instance accepts) needs no request-table value: norm_early(c, 0) is then exactly
// its plain-row and alignment terms, which norm_early_pre evaluates from the arguments alone, so
// thread 0 issues that slot's copies before the shape load (one dependent round trip earlier);
// norm_issue_early(c, false) then skips slot 0, and phase_norm's norm_early(c, 0) is true for
// exactly these CTAs (the same terms).
template <class Ctx_> __device__ __forceinline__ bool norm_early_pre(const Ctx_ &c) {
  const MegaArgs &am = *c.ix;
  if (am.moe_ag != nullptr || c.cta >= tp7m_policy::kNMin)
    return false;
  const __nv_bfloat16 *xrow = am.x + size_t(c.cta) * kH, *rrow = am.residual + size_t(c.cta) * kH;
  return ((reinterpret_cast<uintptr_t>(am.input_gamma) | reinterpret_cast<uintptr_t>(rrow) |
           reinterpret_cast<uintptr_t>(xrow)) &
          15u) == 0u;
}
template <class Ctx_> __device__ void norm_issue_early(const Ctx_ &c, bool pre) {
  const MegaArgs &am = *c.ix;
  bool fenced = false;
#pragma unroll
  for (int r = 0; r < norm::kTokSlots; ++r) {
    if (pre ? (r != 0 || !norm_early_pre(c)) : (!norm_early(c, r) || (r == 0 && norm_early_pre(c))))
      continue;
    if (!fenced) { // the call's input rows: generic stores of earlier grids, read by the async
                   // proxy
      asm volatile("fence.proxy.async.global;" ::: "memory");
      fenced = true;
    }
    const int tok = c.cta + kGrid * r;
    const uint32_t sx = smem_u32(c.smem) + uint32_t(r) * norm::kTokStash;
    const uint32_t sr = sx + norm::kStashRow, sg = smem_u32(c.smem) + norm::kGammaOff;
    const uint32_t bar = smem_u32(&g_tp7m_norm_bars[r]);
    const uint32_t gbytes = r == 0 ? norm::kStashRow : 0u; // slot 0 brings the gamma row
    mbar_arrive_expect_tx(bar, 2u * norm::kStashRow + gbytes);
    // the token's x and residual rows are read once per call: evict-first in L2 (as the weight
    // pages); the gamma row (every token's) with the default policy
    const uint64_t once = l2_evict_first();
    bulk_g2s_hint(sx, am.x + size_t(tok) * kH, norm::kStashRow, bar, once);
    bulk_g2s_hint(sr, am.residual + size_t(tok) * kH, norm::kStashRow, bar, once);
    if (gbytes != 0u)
      bulk_g2s(sg, am.input_gamma, gbytes, bar);
  }
}

// The NORM mbarriers of the CTA's token slots (g_tp7m_norm_bars, ia_tp7m_body.cuh): initialized at
// entry with count 1, used once per launch (parity 0): slot r completes when the token's rows (slot
// 0: and the gamma row) landed. Waited by the token groups only (the producer warps' PROJ prefetch
// does not wait for slot 0).
template <class Ctx_> __device__ void phase_norm(const Ctx_ &c, UnitState &u) {
  const int n = c.shape.n_tokens;
  if (c.warp >= kConsumerWarps) {
    // the producer warps: the first A pages of the CTA's first PROJ unit (pass 0) into the ring /
    // the big pass's A slots (weights only: layer constants, no predecessor data; both lie above
    // the NORM stash: the static_asserts of kNormSmemEnd here and of the big pass's A slots in
    // ia_tp7m_proj.cuh). At once: the prefetch has no data edge with the NORM rows
    phase_proj_prefetch(c, u);
    return;
  }
  // the token group: 4 consumer warps per token slot, all 8 when the CTA has one token (N - cta <=
  // kGrid: slot 1 would be empty), the same per-token arithmetic in either form
  const bool one = n - c.cta <= kGrid;
  const int gw = one ? 2 * norm::kGroupWarps : norm::kGroupWarps, gthreads = 32 * gw;
  const int r = c.warp / gw, q = c.warp % gw;
  const int tok = c.cta + kGrid * r;
  if (tok >= n)
    return;
  const MegaArgs &am = *c.ix;
  const norm::Rows a{am.moe_ag,      am.moe_ag != nullptr ? moe_input::epoch(am.moe_ag, c.cta) : 0u,
                     am.x,           am.residual,
                     am.input_gamma, am.attn_residual_out,
                     c.arena};
  const uint32_t sx = smem_u32(c.smem) + uint32_t(r) * norm::kTokStash;
  const uint32_t sr = sx + norm::kStashRow, sg = smem_u32(c.smem) + norm::kGammaOff;
  const uint32_t part = smem_u32(c.smem) + norm::kPartOff + uint32_t(r) * 256u;
  const uint32_t bar = smem_u32(&g_tp7m_norm_bars[r]);
  const int gtid = q * 32 + c.lane; // thread of the token's group
  const __nv_bfloat16 *xrow = a.x + size_t(tok) * kH;
  const __nv_bfloat16 *rrow = a.residual + size_t(tok) * kH;
  const uint32_t gbytes = r == 0 ? norm::kStashRow : 0u; // slot 0 brings the gamma row
  const bool aligned = ((reinterpret_cast<uintptr_t>(a.gamma) | reinterpret_cast<uintptr_t>(rrow) |
                         (a.moe_ag == nullptr ? reinterpret_cast<uintptr_t>(xrow) : uintptr_t(0))) &
                        15u) == 0u;
  if (aligned) {
    // the call's input rows by bulk copies on the slot's mbarrier (x from the packets when chained:
    // generic stores); on the plain path thread 0 issued them at entry (norm_issue_early)
    if (gtid == 0 && !norm_early(c, r)) {
      if (a.moe_ag != nullptr)
        moe_input::wait_residual(a.moe_ag, tok,
                                 a.input_epoch); // acquire + proxy fence before the residual copy
      else
        asm volatile("fence.proxy.async.global;" ::: "memory");
      mbar_arrive_expect_tx(bar, (a.moe_ag == nullptr ? 2u : 1u) * norm::kStashRow + gbytes);
      const uint64_t once = l2_evict_first(); // rows read once per call: evict-first in L2
      if (a.moe_ag == nullptr)
        bulk_g2s_hint(sx, xrow, norm::kStashRow, bar, once);
      bulk_g2s_hint(sr, rrow, norm::kStashRow, bar, once);
      if (gbytes != 0u)
        bulk_g2s(sg, a.gamma, gbytes, bar);
    }
    if (a.moe_ag != nullptr) {
      if (one)
        moe_input::norm_row<norm::kGroupWarps * 64>(a.moe_ag, a.input_epoch, tok,
                                                    c.smem + uint32_t(r) * norm::kTokStash, gtid);
      else
        moe_input::norm_row<norm::kGroupWarps * 32>(a.moe_ag, a.input_epoch, tok,
                                                    c.smem + uint32_t(r) * norm::kTokStash, gtid);
    }
  } else {
    // unaligned rows (not produced by the stack): element copies by the group, then a plain arrival
    // on the mbarrier
    if (a.moe_ag != nullptr) {
      if (gtid == 0)
        moe_input::wait_residual(a.moe_ag, tok, a.input_epoch);
      named_sync(norm::kBarGroup + r, gthreads);
      if (one)
        moe_input::norm_row<norm::kGroupWarps * 64>(a.moe_ag, a.input_epoch, tok,
                                                    c.smem + uint32_t(r) * norm::kTokStash, gtid);
      else
        moe_input::norm_row<norm::kGroupWarps * 32>(a.moe_ag, a.input_epoch, tok,
                                                    c.smem + uint32_t(r) * norm::kTokStash, gtid);
    } else {
      for (int i = gtid; i < kH; i += gthreads)
        reinterpret_cast<uint16_t *>(c.smem + uint32_t(r) * norm::kTokStash)[i] =
            reinterpret_cast<const uint16_t *>(xrow)[i];
    }
    for (int i = gtid; i < kH; i += gthreads)
      reinterpret_cast<uint16_t *>(c.smem + uint32_t(r) * norm::kTokStash + norm::kStashRow)[i] =
          reinterpret_cast<const uint16_t *>(rrow)[i];
    if (gbytes != 0u)
      for (int i = gtid; i < kH; i += gthreads)
        reinterpret_cast<uint16_t *>(c.smem + norm::kGammaOff)[i] =
            reinterpret_cast<const uint16_t *>(a.gamma)[i];
    // every thread of the group has stored its share of the rows (slot 0: and of the gamma row)
    // before the slot's single plain arrival (count 1): the group barrier orders the 128 / 256
    // threads' generic stores before gtid 0's arrive (release, CTA scope), so slot 1's group, which
    // reads slot 0's gamma after its wait on slot 0's mbarrier (acquire), sees the whole row
    named_sync(norm::kBarGroup + r, gthreads);
    if (gtid == 0)
      mbar_arrive(bar);
  }
  // the token's rows (and slot 0's gamma row): this slot's bulk copies (or its plain arrival, made
  // after the group's stores), the group's generic stores (group barrier below); slot 1 also needs
  // slot 0's gamma
  mbar_wait(bar, 0u);
  if (r != 0)
    mbar_wait(smem_u32(&g_tp7m_norm_bars[0]), 0u);
  if (a.moe_ag != nullptr || !aligned)
    named_sync(norm::kBarGroup + r, gthreads);
  // the row's 64 chain partials: 16 per group warp (8 with eight warps), then every group warp the
  // single-request tree of partial(lane) + partial(lane + 32) (the same rs in every warp)
  if (one)
    norm::row_part_group8(sx, sr, part, q, c.lane);
  else
    norm::row_part_group(sx, sr, part, q, c.lane);
  named_sync(norm::kBarGroup + r, gthreads);
  float pl, ph;
  asm volatile("ld.shared.f32 %0, [%1];" : "=f"(pl) : "r"(part + 4u * uint32_t(c.lane)) : "memory");
  asm volatile("ld.shared.f32 %0, [%1];"
               : "=f"(ph)
               : "r"(part + 4u * uint32_t(32 + c.lane))
               : "memory");
  const float rs = gemma_rs_mean(torch_tree_mean<kH>(__fadd_rn(pl, ph), c.lane), kRmsNormEps);
  // the token's 224 K32 groups, one whole group per thread at a time (row_group): thread gtid of
  // the token's group codes groups gtid, gtid + 32 gw, ... (one group each with eight warps; one or
  // two with four)
#pragma unroll 1
  for (int grp = gtid; grp < norm::kRowGroups;
       grp += gthreads) { // warp-uniform: 224 groups = 7 whole warp blocks
    norm::row_group(a, tok, grp, rs, sx, sr, sg, c.lane);
    __syncwarp(); // the warp's staged z and codes (shared memory) before its row stores
    norm::row_group_out(a, tok, grp - c.lane, sx, sr, c.lane);
  }
  // the CTA's X-ready arrivals batched: every consumer warp of a CTA with a token belongs to a
  // token group (all 8 warps: 8 for its one token, 4 + 4 for two; with one token warp 7 has no K32
  // group to code: 224 groups for 256 threads), so after the consumer barrier (256 threads: every
  // image and residual_out store of the CTA's tokens precedes it) thread 0 makes ONE release
  // arrival of 2 x (the CTA's tokens) on each replica line (rep_arrive: fence.release.gpu, then the
  // relaxed adds). The per-call total per line is x_ready_arrivals(N) = 2 N (the ABI's count), with
  // one atomic per CTA and line at the NORM tail, where the PROJ gates poll those lines. Each
  // writer fences its generic image and residual_out stores to the async proxy (the PROJ units read
  // the image, the layer's MoE residual_out, by bulk copies) before the barrier and thread 0's
  // release
  asm volatile("fence.proxy.async.global;" ::: "memory");
  // the proxy fence three more times (48 B of SASS; each repeat orders nothing the first did not):
  // code-layout padding only, no ordering effect; it shifts the code addresses of what follows, so
  // its effect depends on the code layout of CUDA 13.4 and must be re-checked after a rename or a
  // compiler upgrade
  asm volatile(
      "fence.proxy.async.global;\n\tfence.proxy.async.global;\n\tfence.proxy.async.global;" ::
          : "memory");
  consumer_sync();
  const int ntok = (c.cta < n ? 1 : 0) + (c.cta + kGrid < n ? 1 : 0);
  rep_arrive(c.arena, c.shape.n_requests, c.tid, uint32_t(tp7m_policy::kNormSlices * ntok));
}

} // namespace tp7m
} // namespace m3ia
