#pragma once
// NORM phase of the layer kernel (ranks 1..7): x^ = the Gemma RMS norm of z = x + residual as the
// xq unit image (the B operand of the PROJ units, ia_tp7m_regions.h), and residual_out = BF16(z).
// Tasks (token, slice), 2 N per call, one CTA (all 384 threads) per task: task k = 2 tok + slice on
// the CTA at NORM position k (ia_tp7m_policy.h norm_position: tokens 0 .. 15 on CTAs 36 .. 67,
// tokens 16 .. 31 on CTAs 0 .. 31). Every thread issues its loads before any use (its gamma
// columns, its records of the residual row and of x), so the row costs one memory round trip; z = x
// + r of the whole row goes to the op scratch as FP32 (the slice's residual_out columns are stored
// on the way), the whole row's sum of squares is reduced (the result does not depend on the
// slicing), then the slice's 112 K32 groups are coded from the staged z. Rows: x from the
// predecessor MoE's all-gather packets (moe_packet_input.cuh norm_row, the header-generation
// reader, epoch = that MoE arena's epoch word of this CTA) when MegaArgs::moe_ag is set, else
// MegaArgs::x; the residual rows behind the token's NORM stamp of that MoE (plain rows without a
// predecessor). Arithmetic, bitwise the whole-range kernel's (attn/ ia_tp7m_norm.cuh row_rs, the
// single-request package's NORM): the sum of squares in 64 x 4 unfused chains (chain (l, k) adds
// RN(z z) of element k of the records l + 32 i, i = 0 .. 27, in i order; the partials
// ((c0 + c1) + c2) + c3 of elements 0 .. 3 and 4 .. 7), the torch tree mean of the 64 partials,
// rs = rsqrtf(RN(mean + eps)) (gemma_rs_mean); y = (z rs)(1 + gamma) rounded to BF16; per K32 group
// (2 lanes, lane q2 holds columns 32 g + 16 q2 .. + 15, one 16-B store per lane) the MX exponent e
// of the BF16 amax, the E4M3 codes of y 2^-e (satfinite; zero when e = -127) and the scale byte
// e + 127; residual_out is bitwise BF16(x + residual). Readiness: after a CTA barrier (every
// thread's residual_out and image stores), thread 0 adds the task's release arrival to each X-ready
// replica line (2 N per call, ia_m3_abi.h x_ready_arrivals); the PROJ units gate their B stages on
// them, the layer's MoE its reads of residual_out. Shared memory (op scratch, NORM is the CTA's
// first phase): z [0, 28,672) FP32, the 64 chain partials [28,672, 28,928) (kPartOff; 1,024 B
// reserved), the staged packet row [29,696, 44,032) (MoE input only). No TMEM.
#include "ia_tp7m_body.cuh"
#include "moe_packet_input.cuh"

#include "ia_tp7m_norm_pre.cuh"

namespace m3ia {
namespace tp7m {
namespace norm {

static_assert(moe_input::kHeaderGenerationReader, "the multi-request packet reader");

constexpr unsigned kFull = 0xffffffffu;
constexpr int kChains = 256;                     // the 64 x 4 chains of the row's sum of squares
constexpr int kChainSteps = kH / kChains;        // 28
constexpr uint32_t kZOff = 0;                    // float z[kH]
constexpr uint32_t kPartOff = uint32_t(kH) * 4u; // float partial[64]: the row's 64 chain partials
constexpr int kChainWarps = 8;                   // warps forming the 256 chains (32 each)
constexpr uint32_t kRowOff = kPartOff + 1024u;   // bf16 x row (MoE input)
static_assert(kChainSteps == 28 && kChains * kChainSteps == kH && torch_reduce_bw(8, kH) == 64 &&
                  moe_input::kRowPages == kH / 64 && kRowGroups % 4 == 0 && kThreads % 32 == 0 &&
                  kChains <= kThreads && kRowGroups * 32 == kH && tp7m_policy::kNormSlices == 2,
              "the single-request package's 64-chain reduction of a row (its 8-row order); whole "
              "warp group steps");
static_assert(kChainWarps * 32 == kChains && kChainWarps <= kThreads / 32 && 64u * 4u <= 1024u,
              "one chain per thread of warps 0 .. 7; the 64 partials inside their reserved area");
static_assert(kRowOff % 16u == 0 && kRowOff + uint32_t(kH) * 2u <= kOpScratchBytes,
              "NORM op scratch");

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

// The MoE-input path's packet row staging, out of line (cold in unchained calls).
__device__ __noinline__ void stage_moe_row(const uint8_t *moe_ag, uint32_t input_epoch, int tok,
                                           uint8_t *smem, int tid) {
  moe_input::norm_row<kThreads>(moe_ag, input_epoch, tok, smem + kRowOff, tid);
  __syncthreads();
}

// The whole CTA, task (token tok, slice): z and the slice's residual_out columns, the row reduction
// of the token, then the slice's xq image codes and scales (groups g0 .. g0 + 111). ld: the task's
// loads, issued here unless preloaded (the CTA's first task without a predecessor MoE: at the
// entry).
__device__ __forceinline__ void slice_row(const Rows &a, int tok, int slice, uint8_t *smem, int tid,
                                          Loads &ld, bool preloaded) {
  const size_t row = size_t(tok) * kH;
  const int lane = tid & 31, warp = tid >> 5;
  const int g0 = slice * kSliceGroups, m0 = slice * kSliceRecords;
  const uint32_t s = smem_u32(smem);
  // ---- loads first: gamma of the thread's coding columns, the residual and x records ----
  if (!preloaded)
    issue_loads(a.moe_ag == nullptr ? a.x : nullptr, a.residual, a.gamma, tok, slice, tid, ld);
  uint4(&gg)[kGroupRounds][kGammaVecs] = ld.gg;
  uint4(&rr)[kRecIters] = ld.rr;
  uint4(&xr)[kRecIters] = ld.xr;
  if (a.moe_ag != nullptr) { // the packet row into the op scratch (its own record validation), then
                             // the CTA barrier
    stage_moe_row(a.moe_ag, a.input_epoch, tok, smem, tid);
#pragma unroll
    for (int i = 0; i < kRecIters; ++i) {
      const int m = tid + i * kThreads;
      if (m < kRowRecords)
        xr[i] = lds_128(s + kRowOff + uint32_t(m) * 16u);
    }
  }
  // ---- z = x + r (FP32) into the op scratch, residual_out = BF16(z) ----
#pragma unroll
  for (int i = 0; i < kRecIters; ++i) {
    const int m = tid + i * kThreads;
    if (m < kRowRecords) {
      // z = RN(f32(x) + f32(r)) per element: both bf16 rows unpacked exactly (a 16-bit shift /
      // mask: every bf16 value, subnormals included, is an f32 value) and added in pairs by
      // add.rn.f32x2 (FADD2, no flush: -ftz=false), the single-request package's z, so residual_out
      // = BF16(z) is bitwise BF16(x + residual) for every finite input (no mixed-precision
      // add.rn.f32.bf16 for z, so this does not rest on that instruction's handling of subnormal
      // bf16 operands)
      float v[8], r[8], xv[8];
      unpack8(rr[i], r);
      unpack8(xr[i], xv);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 z2 =
            fadd2_rn(make_float2(xv[2 * k], xv[2 * k + 1]), make_float2(r[2 * k], r[2 * k + 1]));
        v[2 * k] = z2.x;
        v[2 * k + 1] = z2.y;
      }
      // z of every record into the op scratch (the row's sum of squares below reads every column,
      // the coding the slice's), residual_out of the slice's records
      sts_128(s + kZOff + uint32_t(m) * 32u,
              make_uint4(__float_as_uint(v[0]), __float_as_uint(v[1]), __float_as_uint(v[2]),
                         __float_as_uint(v[3])));
      sts_128(s + kZOff + uint32_t(m) * 32u + 16u,
              make_uint4(__float_as_uint(v[4]), __float_as_uint(v[5]), __float_as_uint(v[6]),
                         __float_as_uint(v[7])));
      if (m >= m0 && m < m0 + kSliceRecords && a.residual_out != nullptr) // the slice's columns
        *(reinterpret_cast<uint4 *>(a.residual_out + row) + m) =
            make_uint4(pack_bf16x2(v[0], v[1]), pack_bf16x2(v[2], v[3]), pack_bf16x2(v[4], v[5]),
                       pack_bf16x2(v[6], v[7]));
    }
  }
  // the coding lanes' 1 + gamma per column pair (packed add.rn.f32x2, each element the scalar
  // __fadd_rn(1, gamma) bit for bit), formed here so that it overlaps the row reduction instead of
  // following rs
  float2 w1g[kGroupRounds][8];
#pragma unroll
  for (int it = 0; it < kGroupRounds; ++it) {
    const uint32_t gw[8] = {gg[it][0].x, gg[it][0].y, gg[it][0].z, gg[it][0].w,
                            gg[it][1].x, gg[it][1].y, gg[it][1].z, gg[it][1].w};
#pragma unroll
    for (int k = 0; k < 8; ++k)
      w1g[it][k] = fadd2_rn(make_float2(1.f, 1.f), make_float2(bf16_lo(gw[k]), bf16_hi(gw[k])));
  }
  // ---- the row's sum of squares, bitwise the whole-range kernel's row_rs (attn/
  // ia_tp7m_norm.cuh): its 64 x 4 chains, chain (l, k) = the unfused RN(c + RN(z z)) over element k
  // of the records l + 32 i, i = 0 .. 27 in i order (l < 32: the root's lane, k < 8: the element),
  // computed from the staged z by warps 0 .. 7 (warp w, lane j: l = 4 w + j / 8, k = j % 8: one
  // conflict-free 128-B row of z per step); the partials p(2 l) = ((c0 + c1) + c2) + c3 and
  // p(2 l + 1) = ((c4 + c5) + c6) + c7 of chains (l, 0 .. 7); then on every warp the tree input of
  // lane L, RN(p(L) + p(L + 32)), the torch tree mean and rs = rsqrtf(RN(mean + eps)), every lane
  // the same bits ----
  __syncthreads(); // every thread's z stores
  float *part = reinterpret_cast<float *>(smem + kPartOff);
  if (warp < kChainWarps) {
    const int l = 4 * warp + (lane >> 3), k = lane & 7;
    float c = 0.f;
#pragma unroll
    for (int i = 0; i < kChainSteps; ++i) {
      const float z = __uint_as_float(lds_u32(s + kZOff + uint32_t(l + 32 * i) * 32u + 4u * k));
      c = __fadd_rn(c, __fmul_rn(z, z));
    }
    float cl[8];
#pragma unroll
    for (int n = 0; n < 8; ++n)
      cl[n] = __shfl_sync(kFull, c, (lane & ~7) | n);
    if (k == 0) {
      part[2 * l] = __fadd_rn(__fadd_rn(__fadd_rn(cl[0], cl[1]), cl[2]), cl[3]);
      part[2 * l + 1] = __fadd_rn(__fadd_rn(__fadd_rn(cl[4], cl[5]), cl[6]), cl[7]);
    }
  }
  __syncthreads(); // the 64 partials
  const float rs =
      gemma_rs_mean(torch_tree_mean<kH>(__fadd_rn(part[lane], part[lane + 32]), lane), kRmsNormEps);
  // ---- coding: warp w takes the slice's groups 16 w .. 16 w + 15 (2 lanes per group, lane q2
  // holds columns 32 g + 16 q2 .. + 15; warps 0..6, one round): y = (z rs)(1 + gamma) per element
  // (the single-request package's operations), the MX exponent of the group's 32 BF16 values, the
  // E4M3 codes (one 16-B store per lane: 16 columns are one 16-B chunk of the image row) and the
  // scale byte ----
  const int q2 = lane & (kGroupLanes - 1);
#pragma unroll
  for (int it = 0; it < kGroupRounds; ++it) {
    if (it * kGroupsPerRound + (32 / kGroupLanes) * warp >=
        kSliceGroups) // whole warps (16 groups each)
      break;
    const int g = g0 + it * kGroupsPerRound + (32 / kGroupLanes) * warp + lane / kGroupLanes,
              col = 32 * g + kGroupCols * q2;
    float z[16];
#pragma unroll
    for (int v = 0; v < 4; ++v) {
      const uint4 zz = lds_128(s + kZOff + uint32_t(col) * 4u + 16u * uint32_t(v));
      z[4 * v] = __uint_as_float(zz.x);
      z[4 * v + 1] = __uint_as_float(zz.y);
      z[4 * v + 2] = __uint_as_float(zz.z);
      z[4 * v + 3] = __uint_as_float(zz.w);
    }
    uint32_t nn[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      // (z rs)(1 + gamma) of the column pair as packed f32x2 products (each element the scalar
      // __fmul_rn chain bit for bit); the pair's 1 + gamma was formed before the row reduction
      // (w1g)
      const float2 zr = fmul2_rn(make_float2(z[2 * k], z[2 * k + 1]), make_float2(rs, rs));
      const float2 y = fmul2_rn(zr, w1g[it][k]);
      nn[k] = pack_bf16x2(y.x, y.y);
    }
    // the magnitude maximum of both halves at once (max.u16x2 of the |bf16| bit patterns, then the
    // larger half: the same value as the per-element maximum)
    uint32_t am2 = nn[0] & 0x7fff7fffu;
#pragma unroll
    for (int k = 1; k < 8; ++k)
      asm("max.u16x2 %0, %0, %1;" : "+r"(am2) : "r"(nn[k] & 0x7fff7fffu));
    uint32_t amax_bf = max(am2 & 0xffffu, am2 >> 16);
#pragma unroll
    for (int off = 1; off < kGroupLanes; off <<= 1) {
      const uint32_t other = __shfl_xor_sync(kFull, amax_bf, off);
      amax_bf = amax_bf > other ? amax_bf : other;
    }
    const int e = mx_exponent_bf16_value(__uint_as_float(amax_bf << 16));
    // RN(y mul) of the packed bf16 pair as two fma.rn.f32.bf16 (bit for bit RN(f32(y) mul) of the
    // unpacked values; e4m3x2_from_bf16x2_scaled), mul a power of two (exact in bf16)
    const uint32_t mulb = pack_bf16x2(mx_scale_mul(e), 0.f);
    uint32_t pk[8];
#pragma unroll
    for (int k = 0; k < 8; ++k)
      pk[k] = e4m3x2_from_bf16x2_scaled(nn[k], mulb);
    const uint32_t mask = qmx_payload_mask(e);
    *reinterpret_cast<uint4 *>(a.arena + region::xq_code_off(tok, col)) =
        make_uint4((pk[0] | (pk[1] << 16)) & mask, (pk[2] | (pk[3] << 16)) & mask,
                   (pk[4] | (pk[5] << 16)) & mask, (pk[6] | (pk[7] << 16)) & mask);
    if (q2 == 0)
      a.arena[region::xq_sf_off(tok, col)] = uint8_t(mx_scale_byte(e));
  }
  // The writing threads' own async-proxy fence of their xq image stores (the PROJ units read the
  // image with bulk copies), before the CTA barrier that precedes the task's X-ready release
  // (phase_norm); the readers make their own acquire and operand fence.
  asm volatile("fence.proxy.async.global;" ::: "memory");
}

} // namespace norm

template <class Ctx_> __device__ void phase_norm(const Ctx_ &c, norm::Loads &pre, bool preloaded) {
  const int n = c.shape.n_tokens;
  const MegaArgs &am = *c.ix;
  const norm::Rows a{am.moe_ag,      am.moe_ag != nullptr ? moe_input::epoch(am.moe_ag, c.cta) : 0u,
                     am.x,           am.residual,
                     am.input_gamma, am.attn_residual_out,
                     c.arena};
  const int tasks = tp7m_policy::kNormSlices * n;
#pragma unroll 1
  for (int k = tp7m_policy::norm_position(c.cta); k < tasks; k += kGrid) {
    const int tok = k / tp7m_policy::kNormSlices, slice = k % tp7m_policy::kNormSlices;
    if (a.moe_ag != nullptr) {
      if (c.tid == 0)
        moe_input::wait_residual(a.moe_ag, tok, a.input_epoch);
      __syncthreads();
    }
    norm::slice_row(a, tok, slice, c.smem, c.tid, pre, preloaded);
    preloaded = false; // a later task of the CTA loads its own rows
    // every thread's image and residual_out stores precede thread 0's release arrival (CTA barrier,
    // then its fence); the barrier also ends this task's op scratch reads before a next task's
    // writes
    __syncthreads();
    rep_arrive(c.arena, c.shape.n_requests, c.tid);
  }
}

} // namespace tp7m
} // namespace m3ia
