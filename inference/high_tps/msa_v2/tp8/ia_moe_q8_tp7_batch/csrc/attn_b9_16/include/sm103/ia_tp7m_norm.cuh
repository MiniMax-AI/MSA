#pragma once
// NORM phase of the layer kernel (ranks 1..7): x^ = the Gemma RMS norm of z = x + residual as the
// xq unit image (the B operand of the PROJ units, ia_tp7m_regions.h), and residual_out = BF16(z).
// The layer kernel runs the CTA form (phase_norm below): token tok on CTA tok (and tok + kGrid, ..,
// none when N <= kGrid), every thread of the CTA; the token's x / residual / gamma rows staged in
// the op scratch, then on all 12 warps the residual_out row together with the sum of squares
// (fused_rs_residual), then the xq image of the same records from their z pairs kept in registers
// (fused_quant, one round). Rows: x from the predecessor MoE's all-gather packets
// (moe_packet_input.cuh, the header-generation reader, epoch = that MoE arena's epoch word of this
// CTA) when MegaArgs::moe_ag is set, else MegaArgs::x; the residual rows behind the token's NORM
// stamp of that MoE (plain rows without a predecessor). Arithmetic of the CTA form (the
// whole-range kernel's, attn/ ia_tp7m_norm.cuh row_rs, bitwise): z = RN(x + r) in FP32 per element;
// the sum of squares in 64 x 4 chains (chain (v, j) adds RN(z z) of the elements 4 v + 256 i + j,
// i = 0 .. 27, in i order; the partial of v is ((c0 + c1) + c2) + c3; rs_chain_partials), the
// torch tree mean of the 64 partials (lane L's input partial(L) + partial(L + 32);
// fused_rs_combine); rs = rsqrt(mean + eps); y = (z rs)(1 + gamma) rounded to BF16; per K32 group
// the MX exponent e of the BF16 amax, the E4M3 codes of y 2^-e (satfinite; zero when e = -127) and
// the scale byte e + 127; residual_out = BF16(x + residual). Readiness: every thread's residual_out
// and xq stores of the token, then a CTA barrier, then thread 0 adds two release arrivals (one
// fence) to each X-ready replica line (2 per token, ia_m3_abi.h x_ready_arrivals); the PROJ units
// gate their B stages on them, the layer's MoE its reads of residual_out.
#include "ia_tp7m_body.cuh"
#include "moe_packet_input.cuh"

namespace m3ia {
namespace tp7m {
namespace norm {

static_assert(moe_input::kHeaderGenerationReader, "the multi-request packet reader");

constexpr unsigned kFull = 0xffffffffu;
constexpr int kRowRecords = kH / 8; // 16-B records of a row

struct Rows {
  const uint8_t *moe_ag; // the predecessor MoE's arena (packets, NORM stamps); nullptr: rows from x
  uint32_t input_epoch;  // that MoE's epoch
  const __nv_bfloat16 *x;        // [N][kH] without a predecessor
  const __nv_bfloat16 *residual; // [N][kH]
  const __nv_bfloat16 *gamma;    // [kH]
  __nv_bfloat16 *residual_out;   // [N][kH] (nullptr: not stored)
};

// ---- CTA form (the phase below): one token per CTA, every thread of the CTA ----
// The token's x, residual and gamma rows are staged in the op scratch with all their copies in
// flight at once (one memory latency rather than a chain of dependent loads; the first token's as
// three bulk copies on one mbarrier, phase_norm_issue; a later token's rows and the MoE-chained
// form's residual / gamma as 16-B cp.async, the MoE-chained form's x through the packet reader,
// moe_input::hidden8, and shared stores), then
//   all warps    (fused_rs_residual) residual_out = BF16(x + residual) of the thread's 16-B records
//                (three per consumer thread, one per producer thread), their z kept; the producer
//                warps then the 64 partial sums of squares from the staged rows
//                (rs_chain_partials) into a shared row, a CTA barrier, then every thread forms rs
//                from the 64 partials (fused_rs_combine)
//   all warps    after rs (fused_quant): the xq image of the thread's own records from the z pairs
//                fused_rs_residual kept in registers (one round on every warp; a K32 group = four
//                records on four adjacent lanes, its amax over them by two shuffles), the scale
//                byte by the group's first lane.
// residual_out is bitwise BF16(x + residual); rs (and so the xq image) is the whole-range kernel's.
// After the CTA barrier that follows the stores thread 0 makes the token's two arrivals
// on each X-ready replica line (2 per token, ia_m3_abi.h x_ready_arrivals).
constexpr uint32_t kStX = 0;              // [kH] bf16 x row
constexpr uint32_t kStR = kStX + 2u * kH; // [kH] bf16 residual row
constexpr uint32_t kStG = kStR + 2u * kH; // [kH] bf16 gamma
static_assert(kStG == 2u * (2u * uint32_t(kH)),
              "attention_body issues the gamma row at 2 x the row bytes");
constexpr uint32_t kStRs = kStG + 2u * kH;       // 16 B, unused (rs stays in registers)
constexpr int kColsPerThread = 16;               // one 16-B chunk of the image
constexpr int kChunkTasks = kH / kColsPerThread; // 448
static_assert(
    kStRs + 16 <= kOpScratchBytes && kRowRecords == 896 && kChunkTasks % 2 == 0 &&
        kBlock % 2 == 0 && kColsPerThread * 2 == 32,
    "the staged rows fit the op scratch; a K32 group is the chunks of two adjacent threads");

constexpr uint32_t kStPart = kStRs + 16u; // float [64] (rs_chain_partials: the 64 partials)
static_assert(kStPart + 4u * 64u * 4u <= kOpScratchBytes, "the partials after the staged rows");
// The CTA form's fused step (phase_norm step 2, every thread): residual_out of the thread's records
// and their z.
constexpr int kFusedConsRecs = 3; // records per consumer thread (256 threads: records 0 .. 767)
static_assert(kFusedConsRecs * kConsumerThreads + (kBlock - kConsumerThreads) == kRowRecords,
              "the row's 896 records: three per consumer thread, one per producer thread");
// zk[k][q] keeps the thread's z = RN(x + r) pairs (record k, word q) for fused_quant (below).
__device__ __forceinline__ void fused_rs_residual(uint8_t *st, __nv_bfloat16 *res_row, int tid,
                                                  float2 (&zk)[kFusedConsRecs][4]) {
  const int nrec = tid < kConsumerThreads ? kFusedConsRecs : 1;
#pragma unroll
  for (int k = 0; k < kFusedConsRecs; ++k) {
    if (k < nrec) {
      const int m = tid < kConsumerThreads
                        ? tid + kConsumerThreads * k
                        : kFusedConsRecs * kConsumerThreads + (tid - kConsumerThreads);
      const uint4 xr = *reinterpret_cast<const uint4 *>(st + kStX + 16u * uint32_t(m));
      const uint4 rr = *reinterpret_cast<const uint4 *>(st + kStR + 16u * uint32_t(m));
      const uint32_t xw[4] = {xr.x, xr.y, xr.z, xr.w}, rw[4] = {rr.x, rr.y, rr.z, rr.w};
      uint32_t o[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float2 z = __fadd2_rn(make_float2(bf16_lo(xw[q]), bf16_hi(xw[q])),
                                    make_float2(bf16_lo(rw[q]), bf16_hi(rw[q])));
        zk[k][q] = z;
        o[q] = pack_bf16x2(z.x, z.y);
      }
      if (res_row != nullptr)
        reinterpret_cast<uint4 *>(res_row)[m] = make_uint4(o[0], o[1], o[2], o[3]);
    }
  }
}
// The 64 partial sums of squares in the whole-range kernel's row_rs order, bitwise: its one-warp
// form's lane l < 32 holds the chains c(l, k), k < 8, c = RN(c + RN(z z)) over the elements
// 8 l + 256 i + k, i = 0 .. kChainSteps - 1, in i order (z = RN(x + r), as fused_rs_residual's);
// partial(2 l) = ((c(l, 0) + c(l, 1)) + c(l, 2)) + c(l, 3), partial(2 l + 1) the same over
// k = 4 .. 7. Here on the four producer warps (cw = warp - 8, one record each in
// fused_rs_residual), from the staged rows: lane t of warp cw holds the chains (l, k), (l, k + 1),
// l = 8 cw + t / 4, k = 2 (t % 4) (elements 64 cw + 2 t + 256 i, + 1: one 4-B load of each row per
// step, the warp's 128 consecutive bytes), one FMUL2 / FADD2 pair per step (each half the scalar
// operation); lane t even adds its two chains and lane t + 1's, ((c0 + c1) + c2) + c3, the partial
// v = 16 cw + t / 2 into part[v] (the kStPart floats). The same chains, orders and roundings as
// row_rs.
constexpr int kChainSteps = kRowRecords / 32; // 28
constexpr int kChainWarps = kBlock / 32 - kConsumerWarps;
static_assert(kChainSteps == 28 && kChainWarps == 4 && kChainWarps * 32 * 2 == 4 * 64 &&
                  kRowRecords == 32 * kChainSteps,
              "the four producer warps hold row_rs's 32 x 8 chains, two per lane");
__device__ __forceinline__ void rs_chain_partials(uint8_t *st, int lane, int cw) {
  const uint32_t e0 = uint32_t(64 * cw + 2 * lane); // the lane's element pair at step 0
  float2 c = make_float2(0.f, 0.f);
#pragma unroll 4
  for (int i = 0; i < kChainSteps; ++i) {
    const uint32_t off = 2u * (e0 + 256u * uint32_t(i));
    const uint32_t xw = *reinterpret_cast<const uint32_t *>(st + kStX + off);
    const uint32_t rw = *reinterpret_cast<const uint32_t *>(st + kStR + off);
    const float2 z =
        __fadd2_rn(make_float2(bf16_lo(xw), bf16_hi(xw)), make_float2(bf16_lo(rw), bf16_hi(rw)));
    c = __fadd2_rn(c, __fmul2_rn(z, z));
  }
  const float nx = __shfl_down_sync(kFull, c.x, 1), ny = __shfl_down_sync(kFull, c.y, 1);
  if ((lane & 1) == 0)
    reinterpret_cast<float *>(st + kStPart)[16 * cw + (lane >> 1)] =
        __fadd_rn(__fadd_rn(__fadd_rn(c.x, c.y), nx), ny);
}
// After the CTA barrier that follows rs_chain_partials: the whole-range kernel's tree of the 64
// partials (lane L's input partial(L) + partial(L + 32), torch_tree_mean over the warp's lanes),
// the mean and rs; every warp forms the same bits.
__device__ __forceinline__ float fused_rs_combine(const uint8_t *st, int lane) {
  const float *part = reinterpret_cast<const float *>(st + kStPart);
  return gemma_rs_mean(torch_tree_mean<kH>(__fadd_rn(part[lane], part[lane + 32]), lane),
                       kRmsNormEps);
}

// The CTA form's xq image of token tok from the z pairs fused_rs_residual kept in registers
// (phase_norm step 3): thread tid quantizes the records it summed, m = tid + 256 k (k < 3, the
// consumer threads) and 768 + tid - 256 (the producer threads), so no z is formed twice, no x /
// residual byte is read again, and every warp runs one round. Per record (columns 8 m .. 8 m + 7):
// w = RN(1 + gamma), y = RN(RN(z rs) w) rounded to BF16 (n), the record's bf16 magnitude maximum;
// the K32 group of the record is records 4 g .. 4 g + 3 = lanes l, l ^ 1, l ^ 2, l ^ 3 of one warp
// (four consecutive records on four consecutive lanes: 256 and 768 are whole warps), so the group
// amax is that maximum over the four lanes (an unsigned maximum is order-free); then the MX
// exponent, the E4M3 codes of n 2^-e (satfinite, zero when e = -127) as 8 bytes at
// xq_code_off(tok, 8 m) (the 16-B chunk's half m & 1: col % 16 = 8 (m & 1)) and the scale byte
// e + 127 by the group's first lane (m % 4 = 0).
__device__ __forceinline__ void fused_quant(const uint8_t *st, uint8_t *arena, int tok, int tid,
                                            const float2 (&zk)[kFusedConsRecs][4], float rs) {
  static_assert(kConsumerThreads % 32 == 0 && (kFusedConsRecs * kConsumerThreads) % 32 == 0 &&
                    kBlock % 32 == 0 && kRowRecords % 4 == 0 && kColsPerThread == 16,
                "records 4 g .. 4 g + 3 of a K32 group on lanes 4 j .. 4 j + 3 of one warp; "
                "8-column records");
  const int nrec = tid < kConsumerThreads ? kFusedConsRecs : 1; // warp-uniform
#pragma unroll
  for (int k = 0; k < kFusedConsRecs; ++k) {
    if (k < nrec) {
      const int m = tid < kConsumerThreads
                        ? tid + kConsumerThreads * k
                        : kFusedConsRecs * kConsumerThreads + (tid - kConsumerThreads);
      const uint4 gr = *reinterpret_cast<const uint4 *>(st + kStG + 16u * uint32_t(m));
      const uint32_t gw[4] = {gr.x, gr.y, gr.z, gr.w};
      uint32_t n[4];
      uint32_t amax2 = 0;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float2 w =
            __fadd2_rn(make_float2(1.f, 1.f), make_float2(bf16_lo(gw[q]), bf16_hi(gw[q])));
        const float2 y = __fmul2_rn(__fmul2_rn(zk[k][q], make_float2(rs, rs)), w);
        n[q] = pack_bf16x2(y.x, y.y);
        amax2 = umax16x2(amax2, n[q] & 0x7fff7fffu);
      }
      uint32_t amax_bf = (amax2 & 0xffffu) > (amax2 >> 16) ? (amax2 & 0xffffu) : (amax2 >> 16);
#pragma unroll
      for (int off = 1; off < 4; off <<= 1) {
        const uint32_t other = __shfl_xor_sync(kFull, amax_bf, off);
        amax_bf = amax_bf > other ? amax_bf : other;
      }
      const int e = mx_exponent_bf16_value(__uint_as_float(amax_bf << 16));
      const float mul = mx_scale_mul(e);
      const uint32_t mask = qmx_payload_mask(e);
      // the codes from the bf16 pairs themselves: n 2^-e by one mul.rn.bf16x2 with the exact bf16
      // power of two 2^-e (e in [-127, 127]: 2^127 .. 2^-127 are bf16 values; |n 2^-e| < 2^10, so
      // the product is exact unless it falls below bf16's normal range, where the f32 product is
      // below 2^-126 too and both round to the E4M3 zero of the same sign), then
      // cvt.rn.satfinite.e4m3x2.bf16x2: the same E4M3 codes as the f32 path (unpack, FMUL by mul,
      // cvt from f32) without unpacking the bf16 pairs
      const uint32_t mul2 =
          (__float_as_uint(mul) >> 16) * 0x10001u; // bf16x2 {mul, mul}: mul's low 16 bits are 0
      uint32_t qc[2];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint32_t s0, s1;
        asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(s0) : "r"(n[2 * h]), "r"(mul2));
        asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(s1) : "r"(n[2 * h + 1]), "r"(mul2));
        uint16_t c0, c1;
        asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(c0) : "r"(s0));
        asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(c1) : "r"(s1));
        qc[h] = (uint32_t(c0) | (uint32_t(c1) << 16)) & mask;
      }
      *reinterpret_cast<uint2 *>(arena + region::xq_code_off(tok, 8 * m)) =
          make_uint2(qc[0], qc[1]);
      if ((m & 3) == 0)
        arena[region::xq_sf_off(tok, 8 * m)] = uint8_t(mx_scale_byte(e));
    }
  }
}

} // namespace norm

// The copies of token c.cta's residual, gamma and x rows into the op scratch (no predecessor MoE):
// issued by phase_norm_issue right after the grid wait (the request table's N is read ahead of the
// wait, so every CTA with a token issues them then; a CTA below the instance's smallest N holds a
// token in every call the instance accepts, so attention_body issues its rows before the table's
// words returned, has_token = true, and the other CTAs after them, has_token = cta < N); phase_norm
// then only waits for them. One bulk copy per row (14,336 B each), all by thread 32 on nbar (count
// 1, initialized and fenced by thread 32 ahead of the grid wait): it executed the grid wait (every
// thread of a call without the predecessor MoE does, at entry: attention_body's late wait is a
// chained call's only), fences the generic -> async proxy for global memory (x and residual are the
// predecessor's generic stores, visible after the grid wait; the bulk copies read through the async
// proxy), arms nbar with the three rows' bytes and issues the copies (on a CTA < kNMin without MoE
// input the arming and gamma's copy precede the wait). phase_norm waits nbar at parity 0 on every
// thread (after the entry barrier, which follows the init): the complete_tx phase makes the rows
// visible to every waiting thread. Liveness: the copies depend on nothing of this grid and are
// issued unconditionally by every CTA with a token (not MoE-chained), before any other wait of
// thread 32; the waiters are exactly those CTAs' threads (issued == true).
template <class Ctx_>
__device__ bool phase_norm_issue(const Ctx_ &c, uint32_t nbar, bool has_token, bool gamma_pre) {
  const MegaArgs &am = *c.ix;
  if (am.moe_ag != nullptr || !has_token)
    return false;
  if (c.tid == 32) {
    const uint32_t st_s = smem_u32(c.smem);
    const size_t row = size_t(c.cta) * kH;
    constexpr uint32_t kRowBytes = 2u * uint32_t(kH);
    static_assert(kRowBytes % 16u == 0 && norm::kStX % 16u == 0 && norm::kStR % 16u == 0 &&
                      norm::kStG % 16u == 0 && 3u * kRowBytes < (1u << 20) &&
                      norm::kStG + kRowBytes <= norm::kStRs,
                  "bulk copies of 16-B multiples into the staged rows; the transaction count fits "
                  "the mbarrier");
    asm volatile("fence.proxy.async.global;" ::: "memory");
    // gamma_pre: the barrier was armed with the three rows' bytes and the gamma row issued ahead of
    // the grid wait (attention_body, a CTA below kNMin without the MoE packet input); only x and
    // the residual follow here
    if (!gamma_pre) {
      mbar_arrive_expect_tx(nbar, 3u * kRowBytes);
      bulk_g2s(st_s + norm::kStG, am.input_gamma, kRowBytes, nbar);
    }
    bulk_g2s(st_s + norm::kStR, am.residual + row, kRowBytes, nbar);
    bulk_g2s(st_s + norm::kStX, am.x + row, kRowBytes, nbar);
  }
  return true;
}

template <class Ctx_>
__device__ void phase_norm(const Ctx_ &c, bool issued, UnitState &u, uint32_t nbar) {
  const int n = c.shape.n_tokens;
  if (c.cta >= n)
    return;
  const MegaArgs &am = *c.ix;
  const norm::Rows a{am.moe_ag,      am.moe_ag != nullptr ? moe_input::epoch(am.moe_ag, c.cta) : 0u,
                     am.x,           am.residual,
                     am.input_gamma, am.attn_residual_out};
  uint8_t *st = c.smem;
  const uint32_t st_s = smem_u32(st);
  constexpr int kRecs = norm::kRowRecords;
  bool gamma_staged = false;
#pragma unroll 1
  for (int tok = c.cta; tok < n; tok += kGrid) {
    const size_t row = size_t(tok) * kH;
    if (a.moe_ag != nullptr) {
      if (c.tid == 0)
        moe_input::wait_residual(a.moe_ag, tok, a.input_epoch);
      __syncthreads();
    }
    // 1. stage the rows: every 16-B copy of the residual (and gamma) row in flight at once, x
    //    likewise (the MoE packets through the validating reader instead); the first token's were
    //    issued at entry when `issued` (three bulk copies on nbar, waited below)
#pragma unroll
    for (int k = 0; k < (kRecs + kBlock - 1) / kBlock; ++k) {
      if (issued && tok == c.cta)
        break;
      const int m = c.tid + kBlock * k;
      if (m < kRecs) {
        attn::cp_async_16_zfill(st_s + norm::kStR + 16u * uint32_t(m),
                                reinterpret_cast<const uint4 *>(a.residual + row) + m, 16u);
        if (!gamma_staged)
          attn::cp_async_16_zfill(st_s + norm::kStG + 16u * uint32_t(m),
                                  reinterpret_cast<const uint4 *>(a.gamma) + m, 16u);
        if (a.moe_ag == nullptr)
          attn::cp_async_16_zfill(st_s + norm::kStX + 16u * uint32_t(m),
                                  reinterpret_cast<const uint4 *>(a.x + row) + m, 16u);
      }
    }
    if (a.moe_ag != nullptr) {
#pragma unroll 1
      for (int m = c.tid; m < kRecs; m += kBlock)
        *reinterpret_cast<uint4 *>(st + norm::kStX + 16u * uint32_t(m)) =
            moe_input::hidden8(a.moe_ag, a.input_epoch, tok, 8 * m);
    }
    gamma_staged = true;
    // a CTA holding a main PROJ unit: the producer warps issue the first A page of its first PROJ
    // unit into the ring here, before the rows' wait (weights only, no gate; a tail + main CTA its
    // tail unit's first page, a main-only CTA its main unit's first page, a CTA without a main unit
    // none: phase_proj_issue_first): the rows' bulk copies went out at entry (phase_norm_issue,
    // before the entry barrier), so the page follows them in the CTA's copy stream and streams
    // during NORM
    if (tok == c.cta && c.warp >= kConsumerWarps)
      u.proj_pf = phase_proj_issue_first(c, u);
    if (issued && tok == c.cta)
      mbar_wait_spin(nbar, 0u); // the first token's bulk-copied rows (phase_norm_issue)
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();
    // 2. residual_out = BF16(x + residual) and the sum of squares on all 12 warps
    //    (fused_rs_residual), from the staged rows: the layer's MoE reads residual_out once it sees
    //    the X-ready arrivals (ia_m3_abi.h), so these stores precede the CTA barriers before thread
    //    0's release (step 4)
    // every warp: residual_out = BF16(x + residual) of its 16-B records and their z = RN(x + r)
    // (records m = tid + 256 k, k < 3, on the consumer warps, 768 + tid - 256 on the producer
    // warps, whose PROJ page copies above come first); then the producer warps the 64 partial sums
    // of squares in the whole-range kernel's chains (rs_chain_partials), the CTA barrier below
    // (which also orders every residual_out store before the X-ready release), and every thread
    // the torch tree of the 64 partials: the same rs on every thread, CTA and rank
    float2 zk[norm::kFusedConsRecs][4]; // the records' z, kept for step 3
    norm::fused_rs_residual(st, a.residual_out != nullptr ? a.residual_out + row : nullptr, c.tid,
                            zk);
    if (c.warp >= kConsumerWarps)
      norm::rs_chain_partials(st, c.lane, c.warp - kConsumerWarps);
    __syncthreads();
    const float rs = norm::fused_rs_combine(st, c.lane);
    // 3. the xq image of the token: every thread quantizes the records of step 2 from their z
    //    (fused_quant: one round)
    norm::fused_quant(st, c.arena, tok, c.tid, zk, rs);
    // 4. every thread's image and residual_out stores precede thread 0's release (the token's two
    //    arrivals, one fence: + 2 on each replica line, the ABI's 2 per token). Both are read by
    //    bulk copies (the xq image by the PROJ units' B stages, residual_out by the layer's MoE):
    //    every writing thread fences its own generic global stores to the async proxy before the
    //    CTA barrier that precedes the release
    attn::fence_proxy_async_global();
    __syncthreads();
    rep_arrive(c.arena, c.shape.n_requests, c.tid, 2u);
    // the staged rows' last reads before the next token's copies (a later token of this CTA)
    if (tok + kGrid < n)
      __syncthreads();
  }
}

} // namespace tp7m
} // namespace m3ia
