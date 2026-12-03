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
// order. Readiness (norm_pass_ready, the PROJ B filler of a pass): in lookahead calls each token
// adds one to its request's xq ticket (red.release; 8 per request) and the gate polls the tickets
// for 8 - no stamp is waited; the call's last gate reader (norm_gates_done) then publishes
// stamp_x[b] = epoch and resets the tickets. In the other calls each item adds one, the s_n-th
// sets stamp_x[b] = epoch and resets the ticket, and the gate waits for the stamps.
#include <cuda_bf16.h>

#include "indexer_batch_shape.cuh"
#include "indexer_ia_m3_quant.cuh"
#include "indexer_ia_m3_sync.cuh"
#include "indexer_tc_sync.cuh"

#include "indexer_tc_layout.h"
#include "segment.h"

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
  uint32_t *ticket_x;               // [kMaxB] arrivals of the call; reset by the call's last gate
                                    // reader (lookahead) or the s_n-th item (other calls)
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

// Packed FP32 pairs (sm_100 .f32x2: each element rounded to nearest like the scalar op, no flush
// to zero), so that the token's quantization issues half the multiplies and adds; the values are
// those of the scalar __fmul_rn / __fadd_rn bit for bit.
__device__ __forceinline__ uint64_t f2_pack(float lo, float hi) {
  uint64_t r;
  asm("mov.b64 %0, {%1, %2};" : "=l"(r) : "f"(lo), "f"(hi));
  return r;
}
__device__ __forceinline__ void f2_unpack(uint64_t v, float &lo, float &hi) {
  asm("mov.b64 {%0, %1}, %2;" : "=f"(lo), "=f"(hi) : "l"(v));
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
// The two BF16 halves of a word as an FP32 pair (bf16_lo, bf16_hi).
__device__ __forceinline__ uint64_t f2_bf16(uint32_t w) {
  return f2_pack(m3idx::bf16_lo(w), m3idx::bf16_hi(w));
}
// m3idx::pack_bf16x2 / e4m3x2_from_f32 (the same instructions, schedulable).
__device__ __forceinline__ uint32_t bf16x2_rn(uint64_t v) {
  float lo, hi;
  f2_unpack(v, lo, hi);
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ uint32_t e4m3x2_rn(uint64_t v) {
  float lo, hi;
  f2_unpack(v, lo, hi);
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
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

// All 256 consumer threads: item (request b, slice s of slices).
__device__ __forceinline__ void norm_item(const NormArgs &a, int b, int s, int slices, int tid) {
  const int lane = tid & 31, warp = tid >> 5;
  static_assert(kConsumerWarps == kTokensPerRequest, "one consumer warp per token of a request");
  const int tok = kTokensPerRequest * b + warp;
  // every lane acquires the token's NORM stamp itself (the stamp poll, fence.acquire.gpu and
  // fence.proxy.async.global per lane: the same word, one coalesced load per round), so each lane's
  // reads of the predecessor's rows (row_rs, row_quant) are behind its own acquire (as
  // owner::residual_half)
  if (a.moe_ag != nullptr)
    m3ia::moe_input::wait_residual(a.moe_ag, tok, a.input_epoch);
  const float rs = row_rs(a, tok, lane);
  const int count = kRowGroups / slices;
  row_quant(a, tok, s * count, count, rs, lane);
  // the item's codes and scales are stored: the request's xq ticket (one thread, after the
  // barrier; the PROJ producer orders its bulk copies behind the stamp: norm_pass_ready's acquire
  // fence, then fence.proxy.async.global)
  m3idx::consumer_sync();
  if (tid == 0) {
    const uint32_t old = m3idx::atom_add_release_gpu(a.ticket_x + b, 1u);
    if (old + 1u == uint32_t(slices)) {
      // the stamp first: its release has no store of this thread to wait for
      m3idx::fence_acquire_gpu();
      m3idx::st_release_gpu(a.stamp_x + b, a.epoch);
      m3idx::st_relaxed_gpu(a.ticket_x + b, 0u);
    }
  }
}

// All 256 consumer threads: the call's NORM items, item i = (request i / s_n, slice i % s_n). CTA c
// starts with the static item c < U = min(kGrid, items); every CTA then claims items U + claim
// until the table is empty.
// (Out of line: only the call forms without a lookahead index run it; its code stays outside the
// kernel body's hot path.)
} // namespace norm
// Cold code at the end of the kernel's text: the toolchain lays out the out-of-line functions in
// mangled-name order, and namespace zzcold sorts after every function of a split call (only
// ztraced follows). A property of the CUDA 13.4 code layout; see namespace ztraced
// (indexer_batch_body.cuh) for what a rename or a compiler change needs.
namespace zzcold {
using namespace norm;
__device__ __noinline__ void norm_items(const NormArgs &a, const BatchShape &s, int cta, int tid) {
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
} // namespace zzcold
namespace norm {
using zzcold::norm_items;

// ---------------------------------------------------------------------------------------------
// Lookahead NORM (the split form and every form with idx_lookahead): one token row per CTA. Token
// t runs on CTA kGrid - 1 - (t mod kGrid) (the CTAs above the PROJ units first), round k of a CTA
// on t = kGrid - 1 - cta + k kGrid. The issuer thread copies input_gamma (once per CTA and call)
// and, behind the token's NORM stamp of the predecessor (acquire, then the proxy fence), the
// carrier row into the op scratch: two bulk copies on one mbarrier. The 256 consumer threads then:
//   sum of squares: thread T holds chain (v, j) = (T / 4, T % 4), the elements 256 i + T in i
//     order (row_rs's 64 x 4 chains); the partial of v = ((c0 + c1) + c2) + c3 from the four lanes
//     of v; the 64 partials through shared memory; every warp forms its lanes' tree inputs
//     partial(lane) + partial(lane + 32) and the torch tree mean, so rs is row_rs's bit for bit;
//   quantization: warp w the 256-column steps i = w, w + 8, ... (lane l: the 16-B record 32 i + l,
//     columns 8 (32 i + l) .. + 7, four lanes per K32 group), row_quant's arithmetic per element
//     and per group (the group amax is a max, so the lane split does not change it).
// Readiness: one arrival per token on its request's xq ticket (red.release); the PROJ gates read
// the tickets, the call's last gate reader publishes stamp_x[b] = epoch and resets them.
// The op scratch [0, kNormBufEnd) is free during NORM: the PROJ B stages are filled only behind
// the pass's stamps (this CTA's tokens among them), SCORE / TOPK run after NORM; the mbarrier sits
// above the PROJ engine's scratch (unit_geom::kScratchEnd) and is invalidated at the end of NORM.
constexpr uint32_t kNormRowBytes = uint32_t(kH) * 2u;
constexpr uint32_t kNormRowOff = 0;                              // [kH] bf16 carrier row
constexpr uint32_t kNormGammaOff = kNormRowOff + kNormRowBytes;  // [kH] bf16 input_gamma
constexpr uint32_t kNormPartOff = kNormGammaOff + kNormRowBytes; // [64] f32 chain partials
constexpr uint32_t kNormBufEnd = kNormPartOff + 64u * 4u;
constexpr uint32_t kNormBarOff = m3idxtc::unit_geom::kScratchEnd; // u64 mbarrier (count 1 + tx)
constexpr int kNormIssuer = 32 * (kConsumerWarps - 1);            // lane 0 of consumer warp 7
static_assert(kNormBufEnd <= m3idxtc::unit_geom::kBStageEnd && kNormBarOff % 8 == 0 &&
                  kNormBarOff + 8u <= m3ia::kOpScratchBytes,
              "NORM buffers inside the B stages, its barrier above the PROJ engine's scratch");
static_assert(kConsumerThreads == kH / kChainSteps && kChainSteps % 4 == 0,
              "one chain per consumer thread; whole four-lane groups per 256-column step");

__device__ __forceinline__ uint32_t norm_bar(uint8_t *scratch) {
  return m3idx::smem_u32(scratch + kNormBarOff);
}
// One thread, at entry (before the CTA barrier).
__device__ __forceinline__ void norm_init_barrier(uint8_t *scratch) {
  m3idx::mbar_init(norm_bar(scratch), 1u);
}

// The issuer thread at kernel start, before the entry's CTA barrier (lookahead compute calls): the
// copies of the CTA's first token t = kGrid - 1 - cta. The request table's N, the token's NORM
// stamp of the predecessor and the predecessor's epoch word of this CTA (moe_input::epoch, from the
// arena the entry reads it from) are loaded together, one round trip. The expect_tx of both rows
// and the copy of input_gamma (a plan constant) on the NORM mbarrier (initialized by this thread)
// follow: for a token below ThisRange::kNMin (present in every call of the segment) right after the
// barrier's initialization, while the loads are in flight; for the others once N is known. When the
// stamp already carries the epoch it is acquired (fence.acquire.gpu) and the carrier row's copy
// follows behind the proxy fence (kFirstIssued). Otherwise nothing waits here, before the entry's
// trigger: the row is issued after the entry (kFirstRowPending: norm_row_issue, the stamp poll
// first). kFirstNone: no token. The NORM mbarrier is initialized here (every call form), after the
// loads are in flight. Before them, an L2 prefetch of the token's carrier row (a cache hint, no
// read into the CTA: the row's bytes reach shared memory only through the bulk copy behind the
// stamp's acquire; a write of the predecessor after the hint updates L2, the coherence point)
// starts the row's HBM read one round trip earlier. input_gamma gets no hint: it is the same 14 KB
// in every CTA, and its bulk copy (a plan constant, issued with the expect_tx right after the
// barrier's initialization) leaves at the same time as a hint would; hints from all kGrid issuers
// would be ~2 MB of redundant L2 requests in the window where the rows' and the predecessor stamps'
// reads are on the chain head. proj_pages (the CTA's PROJ unit's weight pages, nullptr in a CTA
// without one): once the row's copy is issued, L2 prefetch hints of the unit's pages 0, 1 (plan
// constants; a hint moves no byte into the CTA and orders nothing), so that their HBM reads run
// behind the call's NORM rows (every CTA's row was requested by then) and their bulk copies, which
// the page issuer sends behind the token's xq arrival (kNormRowBar), find the pages in L2.
constexpr int kFirstNone = 0, kFirstIssued = 1, kFirstRowPending = 2;
// The launch words (the predecessor's arenas, the carrier rows, input_gamma, the request table, the
// PROJ pages) are the caller's values, read through a generic pointer to the launch in one wave
// ahead of this function (run): as constant-bank operands ptxas would place each load where its
// test uses it, so the table's and the predecessor arena's constant lines would be requested only
// after the first line's miss returned.
__device__ __forceinline__ int norm_issue_first(const uint8_t *ag, const uint8_t *ag_epoch,
                                                const __nv_bfloat16 *x_idx,
                                                const __nv_bfloat16 *input_gamma,
                                                const int32_t *table, int cta, uint8_t *scratch,
                                                bool issue, const uint8_t *proj_pages) {
  // the launch's grid is kGrid CTAs (the host launch): tok = kGrid - 1 - cta is a token index of
  // the capacity in every CTA
  __builtin_assume(cta >= 0 && cta < kGrid);
  static_assert(kGrid <= kNCap, "every CTA's first token index lies inside the token capacity");
  const int tok = kGrid - 1 - cta;
  const bool has = issue && tok >= 0 && tok < kNCap;
  uint32_t st = 0u, e = 0u;
  int n = 0;
  if (has) {
    m3idx::prefetch_l2_bulk(x_idx + size_t(tok) * kH, kNormRowBytes);
    if (ag != nullptr) // relaxed, issued first: the reads below do not wait for it
      st = m3idx::ld_relaxed_gpu(reinterpret_cast<const uint32_t *>(ag + m3moe::arena::kStamps) +
                                 m3moe::norm_token_stamp(tok));
    n = __ldcg(table + m3batch::kWordNTokens);
    if (ag != nullptr && ag_epoch != nullptr)
      e = m3ia::moe_input::epoch(ag_epoch, cta);
  }
  norm_init_barrier(scratch);
  m3idx::mbar_fence_init();
  const uint32_t bar = norm_bar(scratch);
  // a token below the segment's fewest tokens (ThisRange::kNMin, which every call of the segment's
  // B 9..16 satisfies) exists in every call: its input_gamma copy (a plan constant) goes out now,
  // while the loads above are in flight, so that only the row's copy follows their round trip; the
  // row's copy completes the barrier's phase on every path (here or in norm_row_issue,
  // kFirstRowPending). The other tokens copy gamma once N is known.
  static_assert(m3batch::seg::ThisRange::kNMin >= 1 &&
                    m3batch::seg::ThisRange::kNMin <= m3batch::seg::ThisRange::kNMax,
                "tokens below kNMin exist in every call of the segment");
  const bool sure = has && tok < m3batch::seg::ThisRange::kNMin;
  if (sure) {
    m3idx::mbar_arrive_expect_tx(bar, 2u * kNormRowBytes);
    m3idxtc::bulk_g2s(m3idx::smem_u32(scratch + kNormGammaOff), input_gamma, kNormRowBytes, bar);
  }
  // (a token below kNMin exists in every call: no wait for N; the table's load still goes out
  // first, it brings the table's line into L2 for the entry's readers)
  if (!has || (!sure && tok >= n))
    return kFirstNone;
  if (!sure) {
    m3idx::mbar_arrive_expect_tx(bar, 2u * kNormRowBytes);
    m3idxtc::bulk_g2s(m3idx::smem_u32(scratch + kNormGammaOff), input_gamma, kNormRowBytes, bar);
  }
  if (ag != nullptr && st != e)
    return kFirstRowPending;
  // the carrier row was stored through the generic proxy and released by the token's stamp
  m3idx::fence_acquire_gpu();
  asm volatile("fence.proxy.async.global;" ::: "memory");
  m3idxtc::bulk_g2s(m3idx::smem_u32(scratch + kNormRowOff), x_idx + size_t(tok) * kH, kNormRowBytes,
                    bar);
  if (proj_pages != nullptr) {
    const ProjUnit pu = proj_unit_decode(cta, policy::kProjSplits);
    const uint8_t *pages =
        proj_pages + (size_t(pu.tile) * kTcPagesK + pu.page0) * m3idxtc::unit_geom::kPageBytes;
    static_assert(m3idxtc::unit_geom::kPageBytes % 16u == 0 && kTcPagesK / policy::kProjSplits >= 2,
                  "bulk prefetch granules; every PROJ unit has pages 0, 1");
#pragma unroll
    for (int j = 0; j < 2; ++j)
      m3idx::prefetch_l2_bulk(pages + size_t(j) * m3idxtc::unit_geom::kPageBytes,
                              m3idxtc::unit_geom::kPageBytes);
  }
  return kFirstIssued;
}
// The issuer thread after the entry (kFirstRowPending): the predecessor's stamp of token tok (the
// stamp poll + acquire), then the carrier row's copy (its bytes are in the expect_tx issued at
// entry).
// (Out of line: only a token whose predecessor stamp was not set at entry takes this path; the
// consumers' NORM code stays one straight sequence.)
__device__ __noinline__ void norm_row_issue(const NormArgs &a, int tok, uint8_t *scratch) {
  if (a.moe_ag != nullptr)
    m3ia::moe_input::wait_residual(a.moe_ag, tok, a.input_epoch);
  m3idx::fence_acquire_gpu();
  asm volatile("fence.proxy.async.global;" ::: "memory");
  m3idxtc::bulk_g2s(m3idx::smem_u32(scratch + kNormRowOff), a.x_idx + size_t(tok) * kH,
                    kNormRowBytes, norm_bar(scratch));
}

// All 256 consumer threads: token tok (its copies issued; parity: the barrier's phase). Ends with
// the consumer barrier behind every image store and every read of the NORM buffers; then one
// arrival on the request's ticket (after the barrier's invalidation when `last`).
// Named barrier between the consumers and the page issuer (producer warp 0) of a CTA with a PROJ
// unit and a lookahead token: the consumers arrive once the token's row has landed (the NORM
// mbarrier's phase), the page issuer waits there before its L2 hints of the unit's weight pages
// 2, 3 (value-free; the NORM issuer hinted pages 0, 1 behind the row's copy). The pages' bulk
// copies come later - pages 0, 1 behind the token's xq arrival (kNormRowBar), pages 2, 3 behind
// the gate's B stages (produce_pass with defer, kDeferBar) - so that no copy into the CTA is in
// flight during the token pass and at the token's release, and the gate's B stages lead the CTA's
// copies behind the gate.
constexpr int kNormLandBar = 10;
constexpr int kNormLandThreads = kConsumerThreads + 32;
__device__ __forceinline__ void norm_land_wait() {
  asm volatile("bar.sync %0, %1;" ::"n"(kNormLandBar), "n"(kNormLandThreads) : "memory");
}
__device__ __forceinline__ void norm_land_arrive() {
  asm volatile("bar.arrive %0, %1;" ::"n"(kNormLandBar), "n"(kNormLandThreads) : "memory");
}
__device__ __forceinline__ void norm_token_run(const NormArgs &a, int tok, uint8_t *scratch,
                                               uint32_t parity, bool last, int tid,
                                               bool land = false) {
  const int lane = tid & 31, warp = tid >> 5;
  const uint32_t row_s = m3idx::smem_u32(scratch + kNormRowOff);
  const uint32_t gam_s = m3idx::smem_u32(scratch + kNormGammaOff);
  const uint32_t part_s = m3idx::smem_u32(scratch + kNormPartOff);
  m3idx::mbar_wait(norm_bar(scratch), parity);
  if (land) // the row has landed: the page issuer's hints of pages 2, 3 may go out (kNormLandBar)
    norm_land_arrive();
  // chain (tid / 4, tid % 4): the elements 256 i + tid, i in order (a rolled loop: the code of
  // the first token runs from a cold instruction cache)
  float c = 0.f;
#pragma unroll 4
  for (int i = 0; i < kChainSteps; ++i) {
    const float x =
        m3idx::bf16_bits_to_f32(m3idx::lds_u16(row_s + 2u * uint32_t(kConsumerThreads * i + tid)));
    c = __fadd_rn(c, __fmul_rn(x, x));
  }
  const float c1 = __shfl_down_sync(kFull, c, 1), c2 = __shfl_down_sync(kFull, c, 2),
              c3 = __shfl_down_sync(kFull, c, 3);
  if ((lane & 3) == 0)
    asm volatile("st.shared.f32 [%0], %1;" ::"r"(part_s + 4u * uint32_t(tid >> 2)),
                 "f"(__fadd_rn(__fadd_rn(__fadd_rn(c, c1), c2), c3))
                 : "memory");
  m3idx::consumer_sync();
  const float pv = m3idx::lds_f32(part_s + 4u * uint32_t(lane));
  const float pw = m3idx::lds_f32(part_s + 4u * uint32_t(lane + 32));
  const float rs =
      m3idx::gemma_rs_mean(m3idx::torch_tree_mean<kH>(__fadd_rn(pv, pw), lane), m3idx::kRmsNormEps);
  // the image's pointers in registers (a store through them could alias the argument block); step
  // i of lane l covers the columns 256 i + 8 l .. + 7: its code bytes sit kStepCodeStride, its
  // scale byte kStepSfStride after those of step i - 1
  constexpr size_t kStepCodeStride = 2u * size_t(kNCap) * 128u, kStepSfStride = size_t(kNCap) * 8u;
  static_assert(m3idxtc::unit_geom::img_code_off(5, 256 + 8 * 19, kNCap) ==
                        m3idxtc::unit_geom::img_code_off(5, 8 * 19, kNCap) + kStepCodeStride &&
                    m3idxtc::unit_geom::img_code_off(3, 256 * 27 + 8 * 6, kNCap) ==
                        m3idxtc::unit_geom::img_code_off(3, 8 * 6, kNCap) + 27 * kStepCodeStride &&
                    m3idxtc::unit_geom::img_sf_off(7, 256 * 9 + 8 * 28, kNCap) ==
                        m3idxtc::unit_geom::img_sf_off(7, 8 * 28, kNCap) + 9 * kStepSfStride,
                "a 256-column step moves the token's image addresses by constant strides");
  uint8_t *code_p = a.img_codes + m3idxtc::unit_geom::img_code_off(tok, 8 * lane, kNCap) +
                    size_t(warp) * kStepCodeStride;
  uint8_t *sf_p = a.img_scales + m3idxtc::unit_geom::img_sf_off(tok, 8 * lane, kNCap) +
                  size_t(warp) * kStepSfStride;
  const uint64_t rs2 = f2_pack(rs, rs), one2 = f2_pack(1.f, 1.f);
#pragma unroll 1
  for (int i = warp; i < kChainSteps; i += kConsumerWarps) {
    const uint32_t m = uint32_t(32 * i + lane);
    const uint4 zr = m3idx::lds_128(row_s + 16u * m), gr = m3idx::lds_128(gam_s + 16u * m);
    const uint32_t zw[4] = {zr.x, zr.y, zr.z, zr.w}, gw[4] = {gr.x, gr.y, gr.z, gr.w};
    // y = (z rs)(1 + gamma) per element, rounded to BF16; the group amax of the BF16 magnitudes
    uint32_t n[4], amax2 = 0u;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const uint64_t y = f2_mul(f2_mul(f2_bf16(zw[q]), rs2), f2_add(one2, f2_bf16(gw[q])));
      n[q] = bf16x2_rn(y);
      amax2 = max_u16x2(amax2, n[q] & 0x7fff7fffu);
    }
    uint32_t amax_bf = amax2 & 0xffffu;
    amax_bf = amax_bf > (amax2 >> 16) ? amax_bf : (amax2 >> 16);
#pragma unroll
    for (int off = 1; off < 4; off <<= 1) {
      const uint32_t other = __shfl_xor_sync(kFull, amax_bf, off);
      amax_bf = amax_bf > other ? amax_bf : other;
    }
    const int e = mx_exponent_bf16_bits(amax_bf);
    const uint64_t mul2 = f2_pack(m3idx::mx_scale_mul(e), m3idx::mx_scale_mul(e));
    const uint32_t mask = m3idx::qmx_payload_mask(e);
    uint32_t w[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint32_t p01 = e4m3x2_rn(f2_mul(f2_bf16(n[2 * h]), mul2));
      const uint32_t p23 = e4m3x2_rn(f2_mul(f2_bf16(n[2 * h + 1]), mul2));
      w[h] = (p01 | (p23 << 16)) & mask;
    }
    *reinterpret_cast<uint2 *>(code_p) = make_uint2(w[0], w[1]);
    if ((lane & 3) == 0)
      *sf_p = uint8_t(m3idx::mx_scale_byte(e));
    code_p += size_t(kConsumerWarps) * kStepCodeStride;
    sf_p += size_t(kConsumerWarps) * kStepSfStride;
  }
  // the NORM buffers are rewritten later by bulk copies (B stages, the next token's row)
  m3idx::fence_proxy_async();
  m3idx::consumer_sync();
  if (tid == 0) {
    if (last)
      m3idx::mbar_inval(norm_bar(scratch));
    // the token's arrival on its request's xq ticket (no return value: the PROJ gates read the
    // ticket, norm_pass_ready; the call's last gate reader sets stamp_x[b] and resets it,
    // norm_gates_done)
    m3idx::red_release_gpu_add(a.ticket_x + tok / kTokensPerRequest, 1u);
  }
}

// All 256 consumer threads: the CTA's tokens of a lookahead call (the caller, run, then makes
// consumer warp 0's tensor-memory allocation).
// first: the issuer's norm_issue_first result (the copies of the first token were issued at entry,
// or its row is pending behind the predecessor's stamp).
// has_unit: the CTA runs a PROJ unit: the consumers arrive on kNormLandBar once the token's row has
// landed (the page issuer, producer warp 0, then sends L2 hints of the unit's weight pages 2, 3)
// and on kNormRowBar behind the token (norm_row_arrive: producer warp 0 then sends pages 0, 1,
// producer warp 1, its ring arrivals of pages 0, 1 made, starts its gate; pages 2, 3 follow the
// gate's B stages, kDeferBar);
// otherwise the consumers arrive on kOwnerNormBar behind that token, waited for there by the owner
// warps (producer warps 1..3) before their owner tasks.
// Named barrier between the consumers and the copy-issuing producer warps of a CTA with a PROJ unit
// and a lookahead token: the 256 consumers arrive behind the CTA's first token (its image stores,
// the proxy fence, the consumer barrier and thread 0's red.release on the xq ticket, all in
// norm_token_run before the arrival), producer warps 0 (the page issuer, before the unit's weight
// pages 0, 1; pages 2, 3 follow the gate's B stages, kDeferBar) and 1 (the B filler, after its ring
// arrivals of pages 0, 1 and before its gate) wait there. Producer warps 2, 3 issue no copy and do
// not wait (shape tail, owner tasks). The B stages' bulk copies reuse the NORM buffers' bytes,
// ordered by a chain inside the CTA: every consumer's reads of the buffers, its
// fence.proxy.async.shared::cta, the consumer barrier, thread 0's red.release on the token's xq
// ticket; then the B filler's gate of pass 0 (relaxed reads of 8, fence.acquire.gpu,
// fence.proxy.async.global) before its copies. The gate of pass 0 reads this CTA's own token's
// ticket only when every call of the segment has a single pass (N <= 128): pinned here for the
// segment's whole B range.
static_assert(m3batch::seg::ThisRange::kNMax <= kTcPassTokens && kNCap >= kTcPassTokens,
              "one PROJ pass per call of the segment: the gate of pass 0 covers every NORM token");
constexpr int kNormRowBar = 3;
constexpr int kNormRowWaitWarps = 2; // producer warps 0, 1
constexpr int kNormRowThreads = kConsumerThreads + 32 * kNormRowWaitWarps;
static_assert(
    kNormRowWaitWarps >= 2 && kNormRowWaitWarps <= kProducerWarps,
    "kNormRowBar: every consumer arrives, the page issuer's and the B filler's warps wait");
__device__ __forceinline__ bool norm_row_signal(bool lookahead, int cta, int n_tokens) {
  return lookahead && kGrid - 1 - cta < n_tokens;
}
__device__ __forceinline__ void norm_row_wait() {
  asm volatile("bar.sync %0, %1;" ::"n"(kNormRowBar), "n"(kNormRowThreads) : "memory");
}
__device__ __forceinline__ void norm_row_arrive() {
  asm volatile("bar.arrive %0, %1;" ::"n"(kNormRowBar), "n"(kNormRowThreads) : "memory");
}
// Named barrier between the consumers and the three owner warps (producer warps 1..3) of a CTA
// with a lookahead token and no PROJ unit: the consumers arrive behind the CTA's first token (its
// xq arrival issued), the owner warps wait there before their owner tasks, so that the tasks'
// global loads and stores do not overlap the token's quantization stores and release (in a CTA
// with a PROJ unit these warps run the unit's producer side first). One arrival per CTA and call
// (every CTA holds at most one token of this segment's calls: N <= kGrid).
constexpr int kOwnerNormBar = 8;
constexpr int kOwnerNormThreads = kConsumerThreads + 32 * 3;
static_assert(m3batch::seg::ThisRange::kNMax <= kGrid,
              "one lookahead token per CTA: one kOwnerNormBar phase per call");
__device__ __forceinline__ void owner_norm_wait() {
  asm volatile("bar.sync %0, %1;" ::"n"(kOwnerNormBar), "n"(kOwnerNormThreads) : "memory");
}
__device__ __forceinline__ void owner_norm_arrive() {
  asm volatile("bar.arrive %0, %1;" ::"n"(kOwnerNormBar), "n"(kOwnerNormThreads) : "memory");
}

__device__ __forceinline__ void norm_tokens(const NormArgs &a, const BatchShape &s, int cta,
                                            uint8_t *scratch, int tid, int first, bool has_unit) {
  const int n = s.n_tokens;
  int tok = kGrid - 1 - cta;
  // the issuer's warp waits at a convergence barrier, not in the mbarrier spin beside its issuer
  if ((tid >> 5) == (kNormIssuer >> 5)) {
    if (tid == kNormIssuer && first == kFirstRowPending)
      norm_row_issue(a, tok, scratch);
    __syncwarp();
  }
  // every call of the segment has N <= ThisRange::kNMax <= kGrid tokens: a CTA holds at most one
  // token (t = kGrid - 1 - cta), its last (the NORM mbarrier's single phase, invalidated by the
  // token's pass); a CTA without a token invalidates the barrier here
  static_assert(m3batch::seg::ThisRange::kNMax <= kGrid,
                "one lookahead NORM token per CTA in every call of the segment");
  if (tok < n) {
    norm_token_run(a, tok, scratch, 0u, true, tid, has_unit);
    // the CTA's token (norm_row_signal on the producer side): its arrival is on its way
    if (has_unit)
      norm_row_arrive();
    else
      owner_norm_arrive(); // the owner warps' tasks may start (kOwnerNormBar)
  } else if (tid == 0) {
    m3idx::mbar_inval(norm_bar(scratch));
  }
  m3idx::consumer_sync();
}

// The PROJ producer's B filler warp (all 32 lanes, converged; gate of pass `pass`): the token image
// rows of the pass's requests are complete when this function returns; it ends with the polling
// lanes' acquire fences and a __syncwarp, behind which the B filler (lane 0) issues the caller's
// fence.proxy.async.global and its bulk copies.
// Lookahead calls (tickets): request b is complete once its xq ticket holds the arrivals of its
// eight tokens (red.release by each token's CTA, norm_token_run); the tickets are reset only by the
// call's last gate reader (norm_gates_done, after every gate of the call read them), so the count
// stays visible to every gate of the call. Other calls: stamp_x[b] = epoch (the s_n-th item's
// publication, norm_item).
// The pass's 16 words are one 64-B segment of a line-aligned array, in one L2 line that every PROJ
// CTA's gate polls (those without a NORM token from the entry on) and that every token's
// red.release updates. Lane q < 4 polls the 16-B word q (requests 4 q .. 4 q + 3 of the pass) with
// a relaxed load, so a round of the warp is one coalesced 64-B request on that line instead of four
// 16-B requests of one thread, and one round is in flight (the next is issued after the vote on
// this one): the polls queued on the line, ahead of the tokens' arrivals, are a quarter of a
// one-thread poll's (an eighth of the two-round form's). A lane whose requests all hold the target
// stops loading (its words cannot change before the call's last gate reader resets them).
// Ordering: each polling lane's relaxed read that saw its words at the target precedes its
// fence.acquire.gpu (it synchronizes with the releases of those words' arrivals: every arrival
// heads a release sequence that contains the later RMWs on the word); the __syncwarp after the
// fences orders all four lanes' acquires before lane 0's later operations (bar.warp.sync orders
// memory among its threads), so the image rows every arrival released happen before lane 0's bulk
// copies (behind its fence.proxy.async.global, the caller's). Lane 0 is one of the polling lanes
// and the B filler (static_asserts at the caller).
__device__ __forceinline__ uint4 ld_relaxed_v4(const uint32_t *a) {
  uint4 v;
  asm volatile("ld.relaxed.gpu.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(a)
               : "memory");
  return v;
}
constexpr int kGatePollLanes = kTcPassTokens / kTokensPerRequest / 4; // 16-B words of a pass
__device__ __forceinline__ void norm_pass_ready(const uint32_t *stamp_x, const uint32_t *ticket_x,
                                                uint32_t epoch, int pass, int n_requests,
                                                bool tickets, int lane) {
  constexpr int kPassRequests = kTcPassTokens / kTokensPerRequest;
  static_assert(kPassRequests == 4 * kGatePollLanes && kGatePollLanes >= 1 && kGatePollLanes <= 32,
                "one 16-B word of four requests per polling lane, whole 16-B words");
  const int b0 = pass * kPassRequests, b1 = imin(n_requests, b0 + kPassRequests);
  // lane q's requests of the pass (words of requests >= B are read and ignored)
  const int nq = lane < kGatePollLanes ? imin(4, imax(0, b1 - b0 - 4 * lane)) : 0;
  const uint32_t *word = (tickets ? ticket_x : stamp_x) + b0 + 4 * imin(lane, kGatePollLanes - 1);
  const uint32_t want = tickets ? uint32_t(kTokensPerRequest) : epoch;
  bool done = nq == 0;
#pragma unroll 1
  while (!__all_sync(kFull, done)) {
    if (!done) {
      const uint4 v = ld_relaxed_v4(word);
      done = (v.x == want) & (nq < 2 || v.y == want) & (nq < 3 || v.z == want) &
             (nq < 4 || v.w == want);
    }
  }
  // each polling lane's relaxed read that saw its words at the target precedes its fence; the
  // warp barrier then orders the four lanes' acquires before lane 0's bulk copies
  if (lane < kGatePollLanes)
    m3idx::fence_acquire_gpu();
  __syncwarp();
}

// The out-of-line copy's (run<true>) re-read behind its warp gate (norm_pass_ready; one thread, the
// B filler: four 16-B relaxed loads per round, two rounds in flight, then the acquire fence); the
// same words and targets as norm_pass_ready, which already saw them at their targets, so it changes
// no result (its purpose: run_producer_unit, indexer_batch_body.cuh).
__device__ __forceinline__ void norm_pass_ready_one(const uint32_t *stamp_x,
                                                    const uint32_t *ticket_x, uint32_t epoch,
                                                    int pass, int n_requests, bool tickets) {
  constexpr int kPassRequests = kTcPassTokens / kTokensPerRequest;
  static_assert(kPassRequests <= 32 && kPassRequests % 4 == 0,
                "one pending bit per request of the pass, whole 16-B words");
  const int b0 = pass * kPassRequests, b1 = imin(n_requests, b0 + kPassRequests);
  uint32_t pending = b1 > b0 ? (b1 - b0 == 32 ? ~0u : (1u << (b1 - b0)) - 1u) : 0u;
  const uint32_t *words = (tickets ? ticket_x : stamp_x) + b0;
  const uint32_t want = tickets ? uint32_t(kTokensPerRequest) : epoch;
  // two poll rounds in flight (round k + 1's loads issued before round k's values are tested), no
  // sleep between them: a request's readiness is seen about half a round trip sooner; a round loads
  // the 16-B words whose requests were still pending as of the round before
  const auto issue = [&](uint4(&v)[kPassRequests / 4]) {
#pragma unroll
    for (int q = 0; q < kPassRequests / 4; ++q)
      v[q] = ((pending >> (4 * q)) & 0xfu) != 0u ? ld_relaxed_v4(words + 4 * q)
                                                 : make_uint4(want, want, want, want);
  };
  uint4 cur[kPassRequests / 4], nxt[kPassRequests / 4];
  if (pending != 0u)
    issue(cur);
#pragma unroll 1
  while (pending != 0u) {
    issue(nxt);
#pragma unroll
    for (int q = 0; q < kPassRequests / 4; ++q) {
      const uint32_t w[4] = {cur[q].x, cur[q].y, cur[q].z, cur[q].w};
#pragma unroll
      for (int r = 0; r < 4; ++r)
        if (w[r] == want)
          pending &= ~(1u << (4 * q + r));
      cur[q] = nxt[q];
    }
  }
  // the relaxed read that saw each request's ticket at 8 (or stamp at the epoch) precedes the fence
  m3idx::fence_acquire_gpu();
}

// The B filler of a PROJ unit (lookahead compute calls), once every gate of its unit has passed and
// its B stages are issued: one atom.acq_rel arrival on the call's NORM claim word (a.claim; in a
// lookahead call nothing else touches it: only the non-lookahead norm_items claims on it; the
// call's last CTA resets it with the claim set, cta_exit), adding n = the unit's gates (its
// passes). The arrival that completes the count `gates` (every PROJ unit's gates of every pass) is
// the xq words' last reader: every other gate read its tickets before its own (release) arrival,
// and every token's arrival on its ticket precedes a gate that read it (that gate's acquire, then
// its release arrival here); so it publishes stamp_x[b] = epoch and resets the tickets for the next
// call (relaxed stores, read by no one in the call).
static_assert(priv::kClaimNorm != priv::kClaimQkfin && priv::kClaimNorm != priv::kClaimScore &&
                  priv::kClaimNorm != priv::kClaimTopkHead &&
                  priv::kClaimNorm != priv::kClaimTopkTail &&
                  priv::kClaimNorm != priv::kClaimOwner && priv::kClaimNorm != priv::kClaimExit &&
                  priv::kClaimNorm < priv::kClaimWords,
              "the NORM claim word is a word of its own in the call's claim set");
__device__ __noinline__ void norm_gates_done(const NormArgs &a, int n_requests, uint32_t n,
                                             uint32_t gates) {
  uint32_t old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(old)
               : "l"(a.claim), "r"(n)
               : "memory");
  if (old + n != gates)
    return;
#pragma unroll 1
  for (int b = 0; b < n_requests; ++b) {
    m3idx::st_relaxed_gpu(a.stamp_x + b, a.epoch);
    m3idx::st_relaxed_gpu(a.ticket_x + b, 0u);
  }
}

} // namespace norm
} // namespace m3idxb
