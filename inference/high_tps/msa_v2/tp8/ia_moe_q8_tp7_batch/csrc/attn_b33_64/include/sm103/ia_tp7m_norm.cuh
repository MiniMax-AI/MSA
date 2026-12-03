#pragma once
// NORM phase of the layer kernel (ranks 1..7): x^ = the Gemma RMS norm of z = x + residual as the
// xq unit image (the B operand of the PROJ units, ia_tp7m_regions.h), and residual_out = BF16(z).
// Work (phase_norm): the CTA's tokens ncta + kGrid p (ncta = norm_cta(cta), the reversed NORM
// index; T = 1..4 per CTA) in the pair / quad forms of norm_warp_form: the token's parts warps
// stage its z = x + residual and run their share of the row's 64 x 4 chains (row_rs_chains) into
// the chain exchange; after one NORM-wide barrier (kNormAllBar) every NORM warp forms rs of every
// CTA token from the exchange (the same values and order whatever the split) and codes its K32
// group range of every token of the CTA (rows_groups, gamma once per group); producer warps
// 8..10 store residual_out from the staged z (phase_norm_residual). Rows: x from the predecessor
// MoE's all-gather packets (moe_packet_input.cuh, the header-generation reader, epoch = that MoE
// arena's epoch word of this CTA) when MegaArgs::moe_ag is set, else MegaArgs::x; the residual rows
// behind the token's NORM stamp of that MoE (plain rows without a predecessor). Arithmetic (the
// single-request package's attention NORM, in its order): the sum of squares in 64 x 4 chains
// (chain (v, j) adds the squares of the elements 4 v + 256 i + j, i = 0 .. 27, in i order; the
// partial of v is ((c0 + c1) + c2) + c3), the torch tree mean of the 64 partials, rs = rsqrt(mean
// + eps); y = (z rs)(1 + gamma) rounded to BF16; per K32 group the MX exponent e of the BF16 amax,
// the E4M3 codes of y 2^-e (satfinite; zero when e = -127) and the scale byte e + 127. Lane l holds
// the chains (2 l, j) and (2 l + 1, j): the columns 8 m .. 8 m + 7 of the 16-B records m = l + 32
// i, one record per step keeps every chain's order. Readiness: NORM runs before the entry CTA
// barrier; after that barrier producer thread 320 (attention_body) makes the CTA's X-ready release:
// one asynchronous release add (red.async.release.gpu) of 2 x T (T = the CTA's tokens) on each
// replica line, each cumulative over every residual_out and image store of the CTA's NORM tasks
// (ordered before it by the barrier), so every line gains 2 per token (ia_m3_abi.h
// x_ready_arrivals); the PROJ units gate their B stages on them, the layer's MoE its reads of
// residual_out.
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

constexpr int kRsBatch = 7; // row steps whose loads are in flight together

// The hidden records of row steps i0 .. i0 + kRsBatch - 1 (lane l: page 4 i + l / 8, record l % 8)
// from the predecessor MoE's packets: moe_input::hidden8_group's read rule (page header epoch,
// record generation) with every record's and header's first load issued before the warp polls.
__device__ __forceinline__ void hidden_batch(const Rows &a, int tok, int i0, int lane,
                                             uint4 (&xr)[kRsBatch]) {
  namespace d = moe_input::detail;
  const int rec = lane & 7, leader = lane & ~7;
  const uint8_t *data[kRsBatch];
  const uint8_t *header[kRsBatch];
  uint64_t lo[kRsBatch], hi[kRsBatch], hlo[kRsBatch], hhi[kRsBatch];
#pragma unroll
  for (int j = 0; j < kRsBatch; ++j) {
    const int page = 4 * (i0 + j) + (lane >> 3);
    data[j] = a.moe_ag + moe_input::packet_record_off(a.input_epoch, tok, page, rec);
    header[j] =
        a.moe_ag + moe_input::packet_record_off(a.input_epoch, tok, page, moe_input::kPageRecords);
    lo[j] = hi[j] = hlo[j] = hhi[j] = 0u;
    d::ld_rec(data[j], lo[j], hi[j]);
    if (rec == 0)
      d::ld_rec(header[j], hlo[j], hhi[j]);
  }
  uint32_t pending = (1u << kRsBatch) - 1u;
  while (__any_sync(kFull, pending != 0u)) {
#pragma unroll
    for (int j = 0; j < kRsBatch; ++j) {
      const uint64_t gh = __shfl_sync(kFull, hhi[j], leader);
      const uint64_t gl = __shfl_sync(kFull, hlo[j], leader);
      if ((pending >> j) & 1u) {
        if (!d::header_is(gh, a.input_epoch)) {
          if (rec == 0)
            d::ld_rec(header[j], hlo[j], hhi[j]);
        } else if (!d::record_is(hi[j], gl)) {
          d::ld_rec(data[j], lo[j], hi[j]);
        } else {
          pending &= ~(1u << j);
        }
      }
    }
  }
#pragma unroll
  for (int j = 0; j < kRsBatch; ++j) {
    const uint64_t gl = __shfl_sync(kFull, hlo[j], leader);
    xr[j] = d::decode(lo[j], hi[j], gl, rec);
  }
}

// Pair / quad forms (the layer kernel, phase_norm): the parts (2 or 4) warps of token p = (tok -
// cta) / kGrid stage the FP32 z = x + residual of their part of the row into token p's buffer zt
// (column-indexed, 28,672 B), a barrier of the token's warps, then each warp runs its 8 / parts of
// the 64 x 4 chains over the whole row (row_rs_chains: each chain in step order) into the chain
// exchange; after kNormAllBar every NORM warp forms rs of every CTA token
// and codes its K32 group range of every token (rows_groups).
constexpr uint32_t kZPairBytes = uint32_t(kH) * 4u;
constexpr int kNormPairs = kConsumerWarps / 2;
// pair p's buffer: pairs 0..2 in the op scratch, pair 3 above ring slots 0 and 1 (no ring copy
// runs during NORM: the PROJ phase's first page follows the CTA barrier that ends NORM)
constexpr uint32_t kZPair3Off = kOpScratchBytes + 2u * kRingSlotBytes;
__host__ __device__ constexpr uint32_t zpair_off(int p) {
  return p < 3 ? uint32_t(p) * kZPairBytes : kZPair3Off;
}
static_assert(3u * kZPairBytes <= kOpScratchBytes && kZPair3Off + kZPairBytes <= kDynamicSmemBytes,
              "NORM pair buffers outside ring slots 0 and 1");
// named barriers 6 .. 9 of the tokens p (parts x 32 threads: 64 in the pair form, 128 in the quad
// form), NORM only (id 6 is ITEM's kBarPlan after the entry CTA barrier)
constexpr int kNormPairBar0 = 6;
// group p's chain exchange of row_rs_chains (float [32][8]): op scratch above pairs 0..2, free in
// NORM
constexpr uint32_t kRsXOff = 3u * kZPairBytes;
constexpr uint32_t kRsXBytes = 32u * 8u * 4u;
static_assert(kRsXOff + uint32_t(kNormPairs) * kRsXBytes <= kOpScratchBytes,
              "NORM chain exchange inside the op scratch");
static_assert(kZPairBytes * kNormPairs <= kDynamicSmemBytes &&
                  tp7m_policy::kMaxTokens <= kGrid * kNormPairs &&
                  kNormPairBar0 + kNormPairs <= 16 && tp7m_policy::kNormSlices == 2,
              "NORM pairs: the token's z in shared memory, one pair barrier per pair, every token "
              "in one round");
// The pair buffer's layout: the FP32 z of a row by K32 group (32 columns, 128 B), the 16-B chunk k
// (columns 4 k .. 4 k + 3 of the group) of group g at chunk k ^ (g & 7), so that the slice coder's
// lanes (one group each, 32 lanes = 32 consecutive groups) read their 128-B groups chunk by chunk
// without bank conflicts. Float offset of column col:
__device__ __forceinline__ int zoff(int col) {
  return (col >> 5) * 32 + (((((col >> 2) & 7) ^ ((col >> 5) & 7))) << 2) + (col & 3);
}
// Part `part` of `parts` (2: the slices of the pair form; 4: the quad form, T <= 2 and token p = 2
// when T = 3) of the row's steps: each step's x and residual records, z = x + residual in FP32
// (__fadd_rn per column, two columns per add.rn.f32x2) and its stores into zt (zoff). kChained: the
// hidden rows from the predecessor MoE's packets (hidden_batch), else from MegaArgs::x.
template <bool kChained>
__device__ __forceinline__ void row_load_part_t(const Rows &a, int tok, int part, int parts,
                                                float *zt, int lane) {
  const size_t row = size_t(tok) * kH;
  const int steps = kChainSteps / parts;
#pragma unroll 1
  for (int i0 = part * steps; i0 < (part + 1) * steps; i0 += kRsBatch) {
    uint4 xr[kRsBatch], rr[kRsBatch];
    if constexpr (kChained) {
      hidden_batch(a, tok, i0, lane, xr);
    } else {
#pragma unroll
      for (int j = 0; j < kRsBatch; ++j)
        xr[j] = __ldcg(reinterpret_cast<const uint4 *>(a.x + row) + lane + 32 * (i0 + j));
    }
#pragma unroll
    for (int j = 0; j < kRsBatch; ++j)
      rr[j] = __ldcg(reinterpret_cast<const uint4 *>(a.residual + row) + lane + 32 * (i0 + j));
#pragma unroll
    for (int j = 0; j < kRsBatch; ++j) {
      float v[8], r[8];
      unpack8(xr[j], v);
      unpack8(rr[j], r);
#pragma unroll
      for (int k = 0; k < 8; k += 2) { // z = x + r, two columns per add.rn.f32x2
        const uint64_t zz = fx2_add(fx2(v[k], v[k + 1]), fx2(r[k], r[k + 1]));
        v[k] = fx2_lo(zz);
        v[k + 1] = fx2_hi(zz);
      }
      const int col = 8 * lane + 256 * (i0 + j);
      *reinterpret_cast<float4 *>(zt + zoff(col)) = make_float4(v[0], v[1], v[2], v[3]);
      *reinterpret_cast<float4 *>(zt + zoff(col + 4)) = make_float4(v[4], v[5], v[6], v[7]);
    }
  }
}
// The chained form out of line: the packet reads (hidden_batch's polls and decode) run only when
// the layer input comes from the predecessor MoE (a single call per NORM part), and their code
// stays out of the kernel body ahead of the later phases' loops (the binary places a non-inlined
// function after the body; this placement depends on the code layout of CUDA 13.4 and must be
// re-checked after a rename or a compiler upgrade); the unchained form inline.
__device__ __noinline__ void row_load_part_chained(const uint8_t *moe_ag, uint32_t input_epoch,
                                                   const __nv_bfloat16 *residual, int tok, int part,
                                                   int parts, float *zt, int lane) {
  const Rows a{moe_ag, input_epoch, nullptr, residual, nullptr, nullptr, nullptr};
  row_load_part_t<true>(a, tok, part, parts, zt, lane);
}
__device__ __forceinline__ void row_load_part(const Rows &a, int tok, int part, int parts,
                                              float *zt, int lane) {
  if (a.moe_ag != nullptr)
    row_load_part_chained(a.moe_ag, a.input_epoch, a.residual, tok, part, parts, zt, lane);
  else
    row_load_part_t<false>(a, tok, part, parts, zt, lane);
}
static_assert((kChainSteps / 4) % kRsBatch == 0 && kRowGroups % 4 == 0,
              "NORM quad parts: whole load batches and groups");

// rs of a row from its complete chain exchange cs (float [32 lanes][8 chains]; lane l, chain k: the
// squares of columns 8 l + 256 i + k, i = 0 .. 27 in step order, written by the token's warps,
// row_rs_chains): the partials ((c0 + c1) + c2) + c3 of v = 2 l and v = 2 l + 1, the torch tree
// mean of the 64 partials and rs = rsqrt(mean + eps), the header's arithmetic
__device__ __forceinline__ float rs_from_chains(const float *cs, int lane) {
  const float4 x0 = *reinterpret_cast<const float4 *>(cs + 8 * lane),
               x1 = *reinterpret_cast<const float4 *>(cs + 8 * lane + 4);
  const float p0 = __fadd_rn(__fadd_rn(__fadd_rn(x0.x, x0.y), x0.z), x0.w);
  const float p1 = __fadd_rn(__fadd_rn(__fadd_rn(x1.x, x1.y), x1.z), x1.w);
  const float a0 = __shfl_sync(kFull, p0, lane >> 1), a1 = __shfl_sync(kFull, p1, lane >> 1);
  const float b0 = __shfl_sync(kFull, p0, 16 + (lane >> 1)),
              b1 = __shfl_sync(kFull, p1, 16 + (lane >> 1));
  const float pv = (lane & 1) ? a1 : a0, pw = (lane & 1) ? b1 : b0;
  return gemma_rs_mean(torch_tree_mean<kH>(__fadd_rn(pv, pw), lane), kRmsNormEps);
}
// The chains k = part kc .. part kc + kc - 1 (kc = 8 / parts) of every lane, two at a time
// (mul.rn.f32x2 then add.rn.f32x2: each square and sum rounded as the scalar form), stored into cs
// (no barrier: the caller's NORM-wide barrier follows)
__device__ __forceinline__ void row_rs_chains(const float *zt, float *cs, int part, int parts,
                                              int lane) {
  if (parts == 4) {
    const int k0 = 2 * part;
    uint64_t c01 = 0u; // (+0, +0)
#pragma unroll 4
    for (int i = 0; i < kChainSteps; ++i) {
      const float2 z = *reinterpret_cast<const float2 *>(zt + zoff(8 * lane + 256 * i + k0));
      const uint64_t z01 = fx2(z.x, z.y);
      c01 = fx2_add(c01, fx2_mul(z01, z01));
    }
    *reinterpret_cast<float2 *>(cs + 8 * lane + k0) = make_float2(fx2_lo(c01), fx2_hi(c01));
  } else {
    const int k0 = 4 * part;
    uint64_t c01 = 0u, c23 = 0u;
#pragma unroll 4
    for (int i = 0; i < kChainSteps; ++i) {
      const float4 z = *reinterpret_cast<const float4 *>(zt + zoff(8 * lane + 256 * i + k0));
      const uint64_t z01 = fx2(z.x, z.y), z23 = fx2(z.z, z.w);
      c01 = fx2_add(c01, fx2_mul(z01, z01));
      c23 = fx2_add(c23, fx2_mul(z23, z23));
    }
    *reinterpret_cast<float4 *>(cs + 8 * lane + k0) =
        make_float4(fx2_lo(c01), fx2_hi(c01), fx2_lo(c23), fx2_hi(c23));
  }
}

// The K32 groups g0 .. g0 + ng - 1 of every one of the CTA's T NORM tokens (token cta + kGrid t,
// the argument `cta` being the CTA's NORM index: z in pair buffer t, rs rs_t): y = (z rs)(1 +
// gamma) rounded to BF16 (each product rounded as the scalar form), the group's MX exponent of the
// BF16 magnitude maximum, the E4M3 codes and the scale byte; each lane's group gamma is loaded and
// its (1 + gamma) pairs formed once for all T tokens; the magnitude maximum and the codes by the
// BF16-domain coder (see below). No residual_out (the producer warps' pass).
__device__ __forceinline__ void rows_groups(const Rows &a, int cta, int T, int g0, int ng,
                                            const uint8_t *smem, float rs0, float rs1, float rs2,
                                            float rs3, int lane) {
#pragma unroll 1
  for (int gi = lane; gi < ng; gi += 32) {
    const int g = g0 + gi, col0 = 32 * g;
    uint64_t w01[16];
    const uint64_t one2 = fx2(1.f, 1.f);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint4 gg = __ldg(reinterpret_cast<const uint4 *>(a.gamma + col0) + k);
      w01[4 * k] = fx2_add(one2, fx2(bf16_lo(gg.x), bf16_hi(gg.x)));
      w01[4 * k + 1] = fx2_add(one2, fx2(bf16_lo(gg.y), bf16_hi(gg.y)));
      w01[4 * k + 2] = fx2_add(one2, fx2(bf16_lo(gg.z), bf16_hi(gg.z)));
      w01[4 * k + 3] = fx2_add(one2, fx2(bf16_lo(gg.w), bf16_hi(gg.w)));
    }
#pragma unroll 1
    for (int t = 0; t < T; ++t) {
      const int tok = cta + kGrid * t;
      const float rs = t == 0 ? rs0 : (t == 1 ? rs1 : (t == 2 ? rs2 : rs3));
      const float *zt = reinterpret_cast<const float *>(smem + zpair_off(t));
      float z[32];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const float4 v = *reinterpret_cast<const float4 *>(zt + g * 32 + ((k ^ (g & 7)) << 2));
        z[4 * k] = v.x;
        z[4 * k + 1] = v.y;
        z[4 * k + 2] = v.z;
        z[4 * k + 3] = v.w;
      }
      uint32_t n[16];
      const uint64_t rs2v = fx2(rs, rs);
#pragma unroll
      for (int p = 0; p < 16; ++p) {
        const uint64_t y01 = fx2_mul(fx2_mul(fx2(z[2 * p], z[2 * p + 1]), rs2v), w01[p]);
        n[p] = pack_bf16x2(fx2_lo(y01), fx2_hi(y01));
      }
      // the group's BF16 magnitude maximum as a 4-level tree of max.xorsign.abs.bf16x2 (each
      // result's magnitude is the larger input magnitude; its sign bit is masked below): for every
      // non-NaN value the magnitude bits of the integer maximum of the sign-cleared halves, in 15
      // operations and a 4-deep chain
      uint32_t m8[8], m4[4];
#pragma unroll
      for (int i = 0; i < 8; ++i)
        m8[i] = bf16x2_max_abs(n[2 * i], n[2 * i + 1]);
#pragma unroll
      for (int i = 0; i < 4; ++i)
        m4[i] = bf16x2_max_abs(m8[2 * i], m8[2 * i + 1]);
      const uint32_t am =
          bf16x2_max_abs(bf16x2_max_abs(m4[0], m4[1]), bf16x2_max_abs(m4[2], m4[3])) & 0x7fff7fffu;
      const uint32_t amax_bf = max(am & 0xffffu, am >> 16);
      const int e = mx_exponent_bf16_value(__uint_as_float(amax_bf << 16));
      const float mul = mx_scale_mul(e);
      const uint32_t mask = qmx_payload_mask(e);
      uint32_t cw[8];
      // the codes from the BF16 pairs directly: y 2^-e by one mul.rn.bf16x2 (2^-e as BF16: its
      // FP32 bits' upper half, exact for every e of the coder; the product of a BF16 and a power of
      // two is exact unless it is a BF16 subnormal, i.e. below 2^-126, which E4M3 rounds to
      // (signed) zero either way), then cvt.rn.satfinite.e4m3x2.bf16x2 (upper half -> upper byte):
      // the E4M3 codes of the FP32 product y 2^-e (the widening and the power-of-two product are
      // exact, the E4M3 rounding is the same RN)
      const uint32_t sb = __float_as_uint(mul) >> 16, s2 = sb | (sb << 16);
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        const uint32_t p01 = e4m3x2_from_bf16x2(bf16x2_mul(n[2 * w], s2));
        const uint32_t p23 = e4m3x2_from_bf16x2(bf16x2_mul(n[2 * w + 1], s2));
        cw[w] = (p01 | (p23 << 16)) & mask;
      }
      *reinterpret_cast<uint4 *>(a.arena + region::xq_code_off(tok, col0)) =
          make_uint4(cw[0], cw[1], cw[2], cw[3]);
      *reinterpret_cast<uint4 *>(a.arena + region::xq_code_off(tok, col0 + 16)) =
          make_uint4(cw[4], cw[5], cw[6], cw[7]);
      a.arena[region::xq_sf_off(tok, col0)] = uint8_t(mx_scale_byte(e));
    }
  }
}
// NORM-wide barrier of the coder (every NORM warp with a token, after its chain stores): id 5, used
// only by the ITEM phase otherwise (kBarProd, after the entry CTA barrier)
constexpr int kNormAllBar = 5;

// residual_out by the producer warps (the layer kernel): token p's FP32 z staged in zt (pair / quad
// buffer p), named barrier kNormResBar0 + p: the token's NORM warps bar.arrive once their z stores
// are done, producer warps 8..10 (kNormResThreads) bar.sync, then store residual_out = BF16(z) of
// the whole row in 16-B chunks (consecutive lanes, consecutive chunks: 512 contiguous bytes per
// warp instruction), while the NORM warps run the rs and the MX coding. BF16(z) is pack_bf16x2
// (cvt.rn) of the staged FP32 z; every store precedes the entry CTA barrier, hence the CTA's
// X-ready release (attention_body).
constexpr int kNormResBar0 = 11; // named barriers 11 .. 14, NORM only
constexpr int kNormResThreads = 96;
static_assert(kNormResBar0 + kNormPairs <= 15 && kNormResBar0 > 10,
              "the residual barriers: ids 11 .. 14 (free in NORM)");
// The NORM form of the CTA's token p for T tokens of the CTA (phase_norm): its warps' parts (4:
// quad, 2: pair).
__device__ __forceinline__ int norm_parts(int T, int p) { return norm_parts_of(T, p); }

} // namespace norm

// The producer warps' residual_out pass, out of line (once per call: the QKFIN / ITEM code that
// follows in the binary keeps its place; this placement depends on the code layout of CUDA 13.4 and
// must be re-checked after a rename or a compiler upgrade); ptid = the thread's index among
// producer warps 8..10; cta = the CTA's NORM index (norm_cta).
__device__ __noinline__ void norm_residual_out(__nv_bfloat16 *res, uint8_t *smem, int n_tokens,
                                               int cta, int ptid) {
  const int T = (n_tokens - cta + kGrid - 1) / kGrid;
#pragma unroll 1
  for (int p = 0; p < T; ++p) {
    const int tok = cta + kGrid * p;
    const int bar_threads = norm::norm_parts(T, p) * 32;
    asm volatile("bar.sync %0, %1;" ::"r"(norm::kNormResBar0 + p),
                 "r"(bar_threads + norm::kNormResThreads)
                 : "memory");
    if (res == nullptr)
      continue;
    const float *zt = reinterpret_cast<const float *>(smem + norm::zpair_off(p));
    uint4 *dst = reinterpret_cast<uint4 *>(res + size_t(tok) * kH);
#pragma unroll 4
    for (int i = ptid; i < kH / 8; i += norm::kNormResThreads) {
      const int col = 8 * i;
      const float4 z0 = *reinterpret_cast<const float4 *>(zt + norm::zoff(col));
      const float4 z1 = *reinterpret_cast<const float4 *>(zt + norm::zoff(col + 4));
      dst[i] = make_uint4(pack_bf16x2(z0.x, z0.y), pack_bf16x2(z0.z, z0.w), pack_bf16x2(z1.x, z1.y),
                          pack_bf16x2(z1.z, z1.w));
    }
  }
}
template <class Ctx_> __device__ void phase_norm_residual(const Ctx_ &c) {
  // producer warps 8..10 (ptid 0 .. 95): the residual_out rows of the CTA's NORM tokens
  const int ptid = c.tid - kConsumerThreads;
  if (ptid < 0 || ptid >= norm::kNormResThreads)
    return;
  norm_residual_out(c.ix->attn_residual_out, c.smem, c.shape.n_tokens, c.ncta,
                    ptid); // the CTA's NORM index
}

template <class Ctx_> __device__ void phase_norm(const Ctx_ &c) {
  if (c.warp >= kConsumerWarps)
    return;
  // tokens by the CTA's NORM index ncta = norm_cta(cta): the form by its token count T (tokens ncta
  // + kGrid p < N; norm_warp_form): T <= 2 quads (p = warp / 4: warp 4 p + s loads a quarter s of
  // token p's row); T = 3 pairs for p = 0, 1 (warps 0..3) and a quad for p = 2 (warps 4..7: one
  // load batch per warp); T = 4 pairs (p = warp / 2: warp 2 p + s loads half s). Every NORM warp
  // then codes its K32 group range of every CTA token (rows_groups). Same per-element operations
  // and staged rs in every form (bitwise the pair form's results); barrier kNormPairBar0 + p of the
  // token's 64 / 128 threads
  const int T =
      (c.shape.n_tokens - c.ncta + kGrid - 1) / kGrid; // tokens of the NORM index (norm_cta)
  const NormWarpForm form =
      norm_warp_form(T, c.warp); // (ia_tp7m_body.cuh: the forms and their barrier counts, pinned)
  const int p = form.p, slice = form.slice, parts = form.parts;
  const int bar_threads = parts * 32;
  const int tok = c.ncta + kGrid * p;
  if (tok >= c.shape.n_tokens)
    return;
  const MegaArgs &am = *c.ix;
  const norm::Rows a{am.moe_ag,      am.moe_ag != nullptr ? moe_input::epoch(am.moe_ag, c.cta) : 0u,
                     am.x,           am.residual,
                     am.input_gamma, am.attn_residual_out,
                     c.arena};
  if (a.moe_ag != nullptr) {
    // chained input: every lane acquires the token's residual stamp itself (its relaxed polls, then
    // its own fence.acquire.gpu and async proxy fence: moe_input::wait_residual), because every
    // lane then reads its own part of the residual row (row_load_part's __ldcg); the hidden rows
    // are self-validating AG packets (hidden_batch)
    moe_input::wait_residual(a.moe_ag, tok, a.input_epoch);
    __syncwarp();
  }
  float *zt = reinterpret_cast<float *>(c.smem + norm::zpair_off(p));
  // the coder (rows_groups): the CTA's nw NORM warps (those with a token: 4 T for T <= 2, else all
  // eight), warp w the K32 groups [w gpw, w gpw + gpw) of every token of the CTA
  const int nw = norm_token_warps(T);
  const int gpw = norm::kRowGroups / nw;
  {
    // the coder range's gamma (28 / 14 lines of 128 B) into L1 ahead of rows_groups' reads, issued
    // before the row loads (weights of this call: a whole row-load round trip of lead)
    const uint8_t *g0 = reinterpret_cast<const uint8_t *>(a.gamma + 32 * gpw * c.warp);
    if (c.lane < gpw / 2)
      asm volatile("prefetch.global.L1 [%0];" ::"l"(g0 + 128 * c.lane));
  }
  norm::row_load_part(a, tok, slice, parts, zt, c.lane);
  // this warp's row loads are complete: warp 11 may start the PROJ weights' L2 prefetch
  // (proj_pages_l2) without competing with them (a non-blocking arrival; every NORM warp with a
  // token arrives once)
  __syncwarp();
  // this warp's z stores of token p are done: the producer warps' residual_out pass
  // (phase_norm_residual)
  asm volatile("bar.arrive %0, %1;" ::"r"(norm::kNormResBar0 + p),
               "r"(bar_threads + norm::kNormResThreads)
               : "memory");
  asm volatile("bar.arrive %0, %1;" ::"r"(kNormLoadedBar),
               "r"(norm_loaded_threads(c.shape.n_tokens, c.ncta))
               : "memory");
  named_sync(norm::kNormPairBar0 + p, bar_threads); // every part of the token's z stored
  float *cs = reinterpret_cast<float *>(c.smem + norm::kRsXOff + uint32_t(p) * norm::kRsXBytes);
  norm::row_rs_chains(zt, cs, slice, parts, c.lane);
  named_sync(norm::kNormAllBar, 32 * nw); // every token's z and chains stored
  const auto rs_of = [&](int t) {
    return t < T ? norm::rs_from_chains(reinterpret_cast<const float *>(
                                            c.smem + norm::kRsXOff + uint32_t(t) * norm::kRsXBytes),
                                        c.lane)
                 : 0.f;
  };
  const float rs0 = rs_of(0), rs1 = rs_of(1), rs2 = rs_of(2), rs3 = rs_of(3);
  norm::rows_groups(a, c.ncta, T, gpw * c.warp, gpw, c.smem, rs0, rs1, rs2, rs3,
                    c.lane); // residual_out: phase_norm_residual
  // no arrival here: the X-ready release is the CTA's (attention_body: after the entry CTA barrier
  // that follows every NORM task of the CTA, one thread's asynchronous release add of 2 x the CTA's
  // tokens per replica line)
}

} // namespace tp7m
} // namespace m3ia
