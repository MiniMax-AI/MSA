#pragma once
// NORM phase of the layer kernel (ranks 1..7): x^ = the Gemma RMS norm of z = x + residual as the
// xq unit image (the B operand of the PROJ units, ia_tp7m_regions.h), and residual_out = BF16(z).
// Tasks: one per token, N per call (ia_tp7m_policy.h: token tok on CTA kNormCta0 + tok, every
// thread of the CTA): the CTA reduces the token's whole row once, then codes both slices' 224 K32
// groups and stores their residual_out columns (the result does not depend on the slicing).
// Rows: x from the predecessor MoE's all-gather packets (moe_packet_input.cuh, the
// header-generation reader, epoch = that MoE arena's epoch word of this CTA) when MegaArgs::moe_ag
// is set, else MegaArgs::x; the residual rows behind the token's NORM stamp of that MoE (plain rows
// without a predecessor).
// Arithmetic (the whole-range kernel's, attn/ ia_tp7m_norm.cuh row_rs): the sum of the squares of z
// = x + residual (FP32) in 64 x 4 chains (chain (v, j) adds the squares of the elements 4 v + 256 i
// + j, i = 0 .. 27, in i order; the partial of v is ((c0 + c1) + c2) + c3), the torch tree mean of
// the 64 partials (torch_tree_mean: RN(sum RN(1 / kH))), rs = rsqrtf(RN(mean + eps))
// (gemma_rs_mean); y = (z rs)(1 + gamma) rounded to BF16; per K32 group the MX exponent e of the
// BF16 amax, the E4M3 codes of y 2^-e (satfinite; zero when e = -127) and the scale byte e + 127.
// Readiness: after the task's stores every thread fences its own xq image stores to the async
// proxy (fence.proxy.async.global, writer side: the PROJ units copy the image with cp.async.bulk),
// the CTA synchronizes and thread 0 adds 2 (the token's two slices) to each X-ready replica line
// after its fence (2 per token, ia_m3_abi.h x_ready_arrivals); the PROJ units gate their B stages
// on them, the layer's MoE its reads of residual_out.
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
                  kRowGroups % tp7m_policy::kNormSlices == 0 && kSliceGroups % 4 == 0,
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

// The warp form named below is the whole-range kernel's NORM (attn/ ia_tp7m_norm.cuh row_rs, the
// single-request package's 64 x 4 chains and torch tree); this kernel has only the CTA-wide task
// form, whose per-element arithmetic and row sum are the warp form's (the chains run on 256
// threads through shared memory, written out in phase_norm below).

// ---- CTA-wide task form: one token per CTA (both slices of the row), every thread of the CTA (N
//   <= kGrid) ----
// Thread tid holds the row's 16-B records m = tid + kBlock j (x and residual, loaded at the entry;
// every load issued before the first use). The sum of squares: every thread stores the squares of
// its records into shared memory (FP32, column order); thread t = 8 l + k < 256 runs the warp
// form's chain c[k] of lane l (the squares of the columns 8 (l + 32 i) + k = t + 256 i, i in
// order); then the warp form's partials, pairing and tree (every warp the same bits). The row's 224
// K32 groups (both slices) run on the twelve warps with 4 lanes per group, 8 columns per lane (96
// groups per round, 3 rounds; round s of a thread = its record s): per element the warp form's
// arithmetic, per group the MX exponent from the BF16 amax of its 32 values (a maximum: any order),
// so residual_out is bitwise the warp form's and the codes and scale bytes are, given rs.
constexpr int kWarps = kBlock / 32;  // warps of the CTA
constexpr int kCtaRowBytes = kH * 2; // one bf16 row
constexpr int kCtaRecPerThread = (kRowRecords + kBlock - 1) / kBlock;
constexpr int kCtaGroupLanes = 4;                        // lanes of a K32 group (8 columns each)
constexpr int kCtaRoundGroups = kBlock / kCtaGroupLanes; // 96 groups per round
constexpr int kCtaRounds = (kRowGroups + kCtaRoundGroups - 1) / kCtaRoundGroups;
static_assert(kRowRecords == 896 && kCtaRecPerThread == 3 && kConsumerThreads == 256 &&
                  kRowGroups == 224 && kBlock * (kCtaRecPerThread - 1) <= kRowRecords &&
                  kCtaRounds == 3 && kRowGroups % (32 / kCtaGroupLanes) == 0,
              "the CTA task's thread mapping (a round's group test is warp-uniform)");
// NORM's op scratch [0, 28,928) (ia_tp7m_body.cuh): the packet row (bf16, kCtaRowBytes) at 0, then
// the row's FP32 squares at 0 (after every thread read its packet records), the 64 partials at
// kCtaPartOff.
constexpr int kCtaChains = 8 * 32; // the warp form's chains: lane l, k = 0 .. 7
constexpr int kCtaPartOff = kH * 4;
static_assert(kCtaRowBytes <= kCtaPartOff && kCtaPartOff + 64 * 4 == 28928 &&
                  kCtaChains <= kBlock && kCtaChains % 32 == 0 && kChainSteps * kCtaChains == kH,
              "the squares and the 64 partials fill NORM's op scratch; whole warps run the chains");
// The group and first column of the calling lane in round s (g >= kRowGroups: none, for the whole
// warp).
__device__ __forceinline__ int cta_group(int warp, int lane, int s) {
  return (32 / kCtaGroupLanes) * warp + lane / kCtaGroupLanes + kCtaRoundGroups * s;
}
__device__ __forceinline__ int cta_col(int g, int lane) {
  return 32 * g + 8 * (lane % kCtaGroupLanes);
}
// round s of thread tid = 32 warp + lane codes the columns of its own row record m = tid + kBlock s
static_assert((32 / kCtaGroupLanes) * (kWarps - 1) + (32 - 1) / kCtaGroupLanes +
                      kCtaRoundGroups * (kCtaRounds - 2) <
                  kRowGroups,
              "rounds 0 .. kCtaRounds - 2 hold a group on every lane (only the last round tests)");
__host__ __device__ constexpr bool cta_cols_are_records() {
  for (int tid = 0; tid < kBlock; ++tid)
    for (int s = 0; s < kCtaRounds; ++s) {
      const int g =
          (32 / kCtaGroupLanes) * (tid / 32) + (tid % 32) / kCtaGroupLanes + kCtaRoundGroups * s;
      if (32 * g + 8 * ((tid % 32) % kCtaGroupLanes) != 8 * (tid + kBlock * s))
        return false;
    }
  return true;
}
static_assert(cta_cols_are_records(), "the stage-3 columns of a thread are its own row records");
// Round s's columns are round 0's plus kBlock 8 s = 3,072 s (a multiple of the image's K block and
// page), so its xq code and scale offsets are round 0's plus s times these constants (the same
// bytes as region::xq_code_off / xq_sf_off; cta_round_strides_ok checks them)
constexpr size_t kRoundCodeStride = region::xq_code_off(0, 8 * kBlock) - region::xq_code_off(0, 0);
constexpr size_t kRoundSfStride = region::xq_sf_off(0, 8 * kBlock) - region::xq_sf_off(0, 0);
__host__ __device__ constexpr bool cta_round_strides_ok() {
  for (int tok = 0; tok < 8; ++tok)
    for (int tid = 0; tid < kBlock; ++tid)
      for (int s = 1; s < kCtaRounds; ++s) {
        const int g =
            (32 / kCtaGroupLanes) * (tid / 32) + (tid % 32) / kCtaGroupLanes + kCtaRoundGroups * s;
        if (g >= kRowGroups)
          continue;
        const int c0 = 8 * tid, cs = 8 * (tid + kBlock * s);
        if (region::xq_code_off(tok, cs) !=
                region::xq_code_off(tok, c0) + size_t(s) * kRoundCodeStride ||
            region::xq_sf_off(tok, cs) != region::xq_sf_off(tok, c0) + size_t(s) * kRoundSfStride)
          return false;
      }
  return true;
}
static_assert(cta_round_strides_ok(),
              "the rounds' xq code and scale offsets differ from round 0's by constant strides");

// Packed FP32 pairs (sm_100+): (d0, d1) = (a0 op b0, a1 op b1) as one add.rn.f32x2 / mul.rn.f32x2,
// each element the IEEE add.rn / mul.rn (no .ftz), i.e. bitwise the scalar __fadd_rn / __fmul_rn
// pair.
__device__ __forceinline__ void add2_rn(float a0, float a1, float b0, float b1, float &d0,
                                        float &d1) {
  uint64_t A, B, D;
  asm("mov.b64 %0, {%1, %2};" : "=l"(A) : "f"(a0), "f"(a1));
  asm("mov.b64 %0, {%1, %2};" : "=l"(B) : "f"(b0), "f"(b1));
  asm("add.rn.f32x2 %0, %1, %2;" : "=l"(D) : "l"(A), "l"(B));
  asm("mov.b64 {%0, %1}, %2;" : "=f"(d0), "=f"(d1) : "l"(D));
}
__device__ __forceinline__ void mul2_rn(float a0, float a1, float b0, float b1, float &d0,
                                        float &d1) {
  uint64_t A, B, D;
  asm("mov.b64 %0, {%1, %2};" : "=l"(A) : "f"(a0), "f"(a1));
  asm("mov.b64 %0, {%1, %2};" : "=l"(B) : "f"(b0), "f"(b1));
  asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(D) : "l"(A), "l"(B));
  asm("mov.b64 {%0, %1}, %2;" : "=f"(d0), "=f"(d1) : "l"(D));
}

} // namespace norm

template <class Ctx_> __device__ void norm_issue(const Ctx_ &c, NormPre &np) {
  np.issued = 0;
  const MegaArgs &am = *c.ix;
  // a norm_sure CTA has its task in every call of the instance (N >= kNMin): no request table
  // needed (c.shape may not be loaded yet); another NORM CTA issues its loads only for a token
  // below the table's N, and (the body runs the shape check after these loads) only when that N is
  // at most kNMax, so that a table which fails the check traps before any row tok >= kNMax is read
  const int tok = tp7m_policy::norm_token_of_cta(c.cta);
  if (tok < 0 || (!tp7m_policy::norm_sure_cta(c.cta) &&
                  (tok >= c.shape.n_tokens || c.shape.n_tokens > tp7m_policy::kNMax)))
    return;
#pragma unroll
  for (int s = 0; s < norm::kCtaRounds; ++s) {
    const int g = norm::cta_group(c.warp, c.lane, s);
    np.gam[s] = make_uint4(0u, 0u, 0u, 0u);
    if (g < norm::kRowGroups)
      np.gam[s] = __ldg(reinterpret_cast<const uint4 *>(am.input_gamma + norm::cta_col(g, c.lane)));
  }
  if (am.moe_ag != nullptr)
    return; // the packet rows wait for the predecessor's stamps (phase_norm)
  const size_t row = size_t(tok) * kH;
#pragma unroll
  for (int j = 0; j < norm::kCtaRecPerThread; ++j) {
    const int m = c.tid + kBlock * j;
    if (m < norm::kRowRecords) {
      np.xv[j] = __ldcg(reinterpret_cast<const uint4 *>(am.x + row) + m);
      np.rv[j] = __ldcg(reinterpret_cast<const uint4 *>(am.residual + row) + m);
    }
  }
  np.issued = 1;
}

template <class Ctx_> __device__ void phase_norm(const Ctx_ &c, const NormPre &np) {
  const int tok = tp7m_policy::norm_token_of_cta(c.cta);
  if (tok < 0 || tok >= c.shape.n_tokens)
    return; // the whole CTA (no task)
  const MegaArgs &am = *c.ix;
  const norm::Rows a{am.moe_ag,      am.moe_ag != nullptr ? moe_input::epoch(am.moe_ag, c.cta) : 0u,
                     am.x,           am.residual,
                     am.input_gamma, am.attn_residual_out,
                     c.arena};
  uint8_t *sx = c.smem;
  float *s_sq = reinterpret_cast<float *>(c.smem); // over sx once its records are read
  float *s_part = reinterpret_cast<float *>(c.smem + norm::kCtaPartOff);
  const size_t row = size_t(tok) * kH;
  const int tid = c.tid, lane = c.lane, warp = c.warp;
  // gamma of the thread's columns (issued by norm_issue)
  uint4 gam[norm::kCtaRounds];
#pragma unroll
  for (int s = 0; s < norm::kCtaRounds; ++s)
    gam[s] = np.gam[s];
  // 1. the thread's records m = tid + kBlock j of the row (x and residual) in registers: the loads
  //    norm_issue issued at the entry, or (predecessor MoE) the residual records and the packet row
  //    staged in shared memory
  uint4 xv[norm::kCtaRecPerThread], rv[norm::kCtaRecPerThread];
  if (a.moe_ag != nullptr) {
    if (lane == 0)
      moe_input::wait_residual(a.moe_ag, tok, a.input_epoch);
    __syncwarp();
#pragma unroll
    for (int j = 0; j < norm::kCtaRecPerThread; ++j) {
      const int m = tid + kBlock * j;
      if (m < norm::kRowRecords)
        rv[j] = __ldcg(reinterpret_cast<const uint4 *>(a.residual + row) + m);
    }
    moe_input::norm_row<kBlock>(a.moe_ag, a.input_epoch, tok, sx, tid);
    __syncthreads();
#pragma unroll
    for (int j = 0; j < norm::kCtaRecPerThread; ++j) {
      const int m = tid + kBlock * j;
      if (m < norm::kRowRecords)
        xv[j] = *reinterpret_cast<const uint4 *>(sx + 16 * m);
    }
    __syncthreads(); // every thread read its packet records: the squares below overwrite sx
  } else {
#pragma unroll
    for (int j = 0; j < norm::kCtaRecPerThread; ++j) {
      xv[j] = np.xv[j];
      rv[j] = np.rv[j];
    }
  }
  // 2. the sum of the squares of z = fadd(x, r) over the row in the warp form's order: every thread
  //    stores RN(z z) of its records' columns (s_sq, FP32 in column order); thread t = 8 l + k <
  //    kCtaChains runs lane l's chain c[k], c = RN(c + square) over the columns t + 256 i, i = 0 ..
  //    27 in order (the warp form's records l + 32 i, column k: the same additions in the same
  //    order); partial(v) = ((c(4 v) + c(4 v + 1)) + c(4 v + 2)) + c(4 v + 3) (the warp form's p0 /
  //    p1 of lane l for v = 2 l / 2 l + 1); then every warp forms the tree input of lane L,
  //    partial(L) + partial(L + 32), and torch_tree_mean / gemma_rs_mean (every warp the same bits)
  // zf: the FP32 z = fadd(x, r) of the thread's records, kept for step 3 (round s of a thread is
  // its record s) instead of recomputing them there from the same words (the same values, bitwise)
  float zf[norm::kCtaRecPerThread][8];
#pragma unroll
  for (int j = 0; j < norm::kCtaRecPerThread; ++j) {
    const int m = tid + kBlock * j;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      zf[j][i] = 0.f;
    if (j < norm::kCtaRecPerThread - 1 ||
        m < norm::kRowRecords) { // records 0 .. 1 exist on every thread
      const uint32_t xw[4] = {xv[j].x, xv[j].y, xv[j].z, xv[j].w},
                     rw[4] = {rv[j].x, rv[j].y, rv[j].z, rv[j].w};
      float sq[8];
      uint32_t zb[4];
#pragma unroll
      for (int k = 0; k < 4;
           ++k) { // the pairs of a 32-bit word as packed FP32 (bitwise the scalar operations)
        float z0, z1;
        norm::add2_rn(bf16_lo(xw[k]), bf16_hi(xw[k]), bf16_lo(rw[k]), bf16_hi(rw[k]), z0, z1);
        zf[j][2 * k] = z0;
        zf[j][2 * k + 1] = z1;
        norm::mul2_rn(z0, z1, z0, z1, sq[2 * k], sq[2 * k + 1]);
        zb[k] = pack_bf16x2(z0, z1);
      }
      // residual_out = BF16(z) of the record's 8 columns (8 m .. 8 m + 7) at once: it does not
      // depend on rs, so the stores are in flight during the row reduction (the release below still
      // follows them)
      if (a.residual_out != nullptr)
        *reinterpret_cast<uint4 *>(a.residual_out + row + 8 * m) =
            make_uint4(zb[0], zb[1], zb[2], zb[3]);
      float4 *sq4 = reinterpret_cast<float4 *>(s_sq + 8 * m);
      sq4[0] = make_float4(sq[0], sq[1], sq[2], sq[3]);
      sq4[1] = make_float4(sq[4], sq[5], sq[6], sq[7]);
    }
  }
  __syncthreads();
  if (tid < norm::kCtaChains) { // warp-uniform: warps 0 .. 7
    float ch = 0.f;
#pragma unroll
    for (int i = 0; i < norm::kChainSteps; ++i)
      ch = __fadd_rn(ch, s_sq[tid + norm::kCtaChains * i]);
    // the chains 4 v .. 4 v + 3 of partial v = tid / 4 sit in lanes 4 (v mod 8) .. + 3
    const float c1 = __shfl_down_sync(norm::kFull, ch, 1);
    const float c2 = __shfl_down_sync(norm::kFull, ch, 2);
    const float c3 = __shfl_down_sync(norm::kFull, ch, 3);
    if ((lane & 3) == 0)
      s_part[tid >> 2] = __fadd_rn(__fadd_rn(__fadd_rn(ch, c1), c2), c3);
  }
  __syncthreads();
  const float rs = gemma_rs_mean(
      torch_tree_mean<kH>(__fadd_rn(s_part[lane], s_part[32 + lane]), lane), kRmsNormEps);
  // 3. the row's groups (both slices): 4 lanes x 8 columns per K32 group; in round s the thread's
  //    columns are its record m = tid + kBlock s (cta_col(cta_group(warp, lane, s), lane) == 8 m)
  // the thread's round-0 xq code and scale addresses (its column 8 tid), the later rounds' at
  // constant strides
  uint8_t *const code0 = a.arena + region::xq_code_off(tok, 8 * tid);
  uint8_t *const sf0 = a.arena + region::xq_sf_off(tok, 8 * tid);
#pragma unroll
  for (int s = 0; s < norm::kCtaRounds; ++s) {
    const int g = norm::cta_group(warp, lane, s);
    // warp-uniform (the test of the warp's first lane, a value the compiler sees as uniform, so the
    // amax shuffles below are no divergent collectives; the same rounds per warp); only the last
    // round tests (every warp's groups of the earlier rounds exist, static_assert above), so the
    // unrolled rounds 0 .. 1 form one block that ptxas may interleave
    if (s == norm::kCtaRounds - 1 && __shfl_sync(norm::kFull, g, 0) >= norm::kRowGroups)
      break;
    const uint32_t gw[4] = {gam[s].x, gam[s].y, gam[s].z, gam[s].w};
    // the column pairs of a 32-bit word as packed FP32 (norm::add2_rn / mul2_rn: bitwise the scalar
    // operations); z of the thread's record s from step 2 (zf)
    const float *z = zf[s];
    uint32_t nk[4];
    // the BF16 magnitudes' maximum: halfword maxima of the packed pairs (__vmaxu2, an unsigned
    // maximum of the eight 15-bit magnitudes), then the larger half
    uint32_t mm = 0u;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float w0, w1, t0, t1, n0, n1;
      norm::add2_rn(1.f, 1.f, bf16_lo(gw[k]), bf16_hi(gw[k]), w0, w1);
      norm::mul2_rn(z[2 * k], z[2 * k + 1], rs, rs, t0, t1);
      norm::mul2_rn(t0, t1, w0, w1, n0, n1);
      nk[k] = pack_bf16x2(n0, n1);
      mm = __vmaxu2(mm, nk[k] & 0x7fff7fffu);
    }
    uint32_t amax_bf = (mm & 0xffffu) > (mm >> 16) ? (mm & 0xffffu) : (mm >> 16);
#pragma unroll
    for (int off = 1; off < norm::kCtaGroupLanes; off <<= 1) {
      const uint32_t other = __shfl_xor_sync(norm::kFull, amax_bf, off);
      amax_bf = amax_bf > other ? amax_bf : other;
    }
    const int e = mx_exponent_bf16_value(__uint_as_float(amax_bf << 16));
    const float mul = mx_scale_mul(e);
    float c[8];
#pragma unroll
    for (int k = 0; k < 4; ++k)
      norm::mul2_rn(bf16_lo(nk[k]), bf16_hi(nk[k]), mul, mul, c[2 * k], c[2 * k + 1]);
    const uint32_t mask = qmx_payload_mask(e);
    // four E4M3 codes per word (e4m3x4_from_f32: the same codes as two e4m3x2_from_f32 pairs)
    *reinterpret_cast<uint2 *>(code0 + size_t(s) * norm::kRoundCodeStride) =
        make_uint2(e4m3x4_from_f32(c[0], c[1], c[2], c[3]) & mask,
                   e4m3x4_from_f32(c[4], c[5], c[6], c[7]) & mask);
    // the group's scale byte: every lane of the group stores the same byte to the same address (its
    // group's e, after the group's amax exchange), so no lane test or branch per round
    sf0[size_t(s) * norm::kRoundSfStride] = uint8_t(mx_scale_byte(e));
  }
  // the task's image and residual_out stores (every thread) precede thread 0's release arrival (CTA
  // barrier, then its fence): the token's two slices, 2 on each X-ready replica line. Every thread
  // first fences its own xq image stores to the async proxy (writer side: the PROJ units copy the
  // image with cp.async.bulk)
  attn::fence_proxy_async_global();
  __syncthreads();
  rep_arrive(c.arena, c.shape.n_requests, tid, uint32_t(tp7m_policy::kNormSlices));
}

} // namespace tp7m
} // namespace m3ia
