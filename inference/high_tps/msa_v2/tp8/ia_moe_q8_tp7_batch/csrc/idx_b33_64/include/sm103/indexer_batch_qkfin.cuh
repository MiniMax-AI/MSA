#pragma once
// QKFIN of the rank-0 multi-request index kernel. Per request b, nq = 16 / qh Q items (qh =
// qkfin_q_heads(B, context sum) consecutive index Q heads each: qh = 8, nq = 2, except qh = 4, nq =
// 4 in a long call (context sum >= 2^21) with B <= 37) and one K-head item: (nq + 1) x B items per
// call, the nq B Q items first (request-major, the requests in the LPT order of the call's shape:
// SCORE units descending, slot ascending), then the B K-head items (in the same order). Once every
// PROJ split of the item's (tile h, pass of b) pairs is stored (stamp_tp of each pair = epoch), the
// item adds the request's eight rows of each of its heads over the splits in split order (FP32 from
// +0) into the BF16 index projection, and then
//   Q item (heads h < 16, qkfin_q_item): Gemma RMSNorm (q_gamma) and RoPE of each token's row,
//     NVFP4 coded into the request's Q image (row 16 t + h of the key-major SCORE MMA's B operand,
//     N = 128 rows; as in the single-request stack);
//   K-head item (h = 16, qkfin_k_item): Gemma RMSNorm (k_gamma) and RoPE, the BF16 row into the
//     request's raw-key ring (slot (past + t) mod 32), and when the step completes block past / 16,
//     that block's compressed index keys (softmax-pooled centroids of its four 4-token windows,
//     NVFP4) at its page slot.
// One consumer warp per token. The arithmetic is that of the single-request stack (qkfin_head and
// idx_compress_block, ia_moe_q8_tp7/csrc/include/sm103/indexer_ia_idx_ops.cuh); only the
// addressing is per request (ring row by request id, index keys by block table, positions
// past + t).
// Readiness: each Q item of a scored request adds one to the request's Q ticket
// (red.release.gpu.add, no return value awaited); the ticket is the Q image's readiness word: the
// SCORE loaders poll it (ld.acquire) until it reaches nq = 16 / qh, and the request's SCORE
// completion (the U_b-th run-ticket arrival) resets it and sets the protocol stamp stamp_q[b] =
// epoch (a request without SCORE units: no increment, its K-head item sets stamp_q[b]); the K-head
// item sets stamp_k[b] = epoch after the ring rows and the completed block are stored.
#include <cuda_bf16.h>

#include "indexer_batch_shape.cuh"
#include "indexer_ia_layer_numerics_cidx.cuh"
#include "indexer_ia_m3_quant.cuh"
#include "indexer_ia_m3_sync.cuh"

namespace m3idxb {
namespace qkfin {

constexpr unsigned kFull = 0xffffffffu;
constexpr int kRopeCols = 64;
constexpr uint32_t kOpLbo = 128u * 16u; // Q image: [K32 chunk 4][row 128][16 B], then scales
constexpr uint32_t kOpSbo = 128u;
constexpr uint32_t kQImgScaleOff = 128u * 64u;
static_assert(kQImgScaleOff + 128u * 8u == kQImageBytes, "Q image of one request");

struct QkfinArgs {
  const float *part;        // [splits][kNCap][kIdxRows] PROJ partials
  const uint32_t *stamp_tp; // [kTcTiles][kTcMaxPasses]
  uint32_t *ticket_x;       // [kMaxB] the NORM xq tickets (reset by the request's K-head item)
  uint32_t *stamp_x;        // [kMaxB] NORM protocol stamps (set by the request's K-head item)
  int splits;
  uint32_t *claim;                     // QKFIN claim counter of the call
  __nv_bfloat16 *qk;                   // [kNCap][kIdxRows] BF16 index projection
  const __nv_bfloat16 *q_gamma;        // [128]
  const __nv_bfloat16 *k_gamma;        // [128]
  const __nv_bfloat16 *compress_query; // [128]
  float q_eps, k_eps;
  const float *rope;           // [>= max_context + 8][64]: cos (32) | sin (32)
  uint8_t *q_images;           // [kMaxB][kQImageBytes]
  __nv_bfloat16 *idx_tail;     // [max_requests][32][128]
  uint8_t *pool_ki;            // [32 S][4][64]
  uint8_t *pool_ki_scales;     // [32 S][4][8]
  const int32_t *block_tables; // [max_requests][table_pitch]
  int table_pitch;
  uint32_t *ticket_q;          // [kMaxB] Q items of the call (nq = 16 / qkfin_q_heads per
                               // request): the Q image's readiness word, reset at the request's
                               // SCORE completion (indexer_batch_score.cuh score_resolve)
  uint32_t *stamp_q, *stamp_k; // [kMaxB] (stamp_q: protocol stamp, no reader in the call)
  uint32_t epoch;
};

// NVFP4 group-16 codec of a BF16-valued row (the single-request stack's codec): scale byte
// E4M3(RN(amax x RN(1/6))), E2M1 codes by exact midpoint comparison, codes 0 under a zero scale.
// The seven midpoint predicates p1 .. p7 (m > 0.25 s, m >= 0.75 s, m > 1.25 s, m >= 1.75 s,
// m > 2.5 s, m >= 3.5 s, m > 5 s; every product exact) are monotone (p_k implies p_j for j < k: the
// midpoints increase), so their count is the largest k with p_k, found by a three-step binary
// search over the same predicates: p4, then p6 or p2, then p7, p5, p3 or p1 (bitwise the count).
__device__ __forceinline__ uint32_t compact_code_bf16(float v, float scale) {
  const float m = fabsf(v);
  const bool c4 = m >= 1.75f * scale;
  const bool c2 = m >= (c4 ? 3.5f * scale : 0.75f * scale);
  const float t1 = c4 ? (c2 ? 5.0f * scale : 2.5f * scale) : (c2 ? 1.25f * scale : 0.25f * scale);
  const uint32_t code = (uint32_t(c4) << 2) | (uint32_t(c2) << 1) | uint32_t(m > t1);
  return code | ((__float_as_uint(v) >> 28) & 8u);
}
__device__ __forceinline__ uint32_t compact_scale_bf16(float amax) {
  return m3idx::e4m3_from_f32(__fmul_rn(amax, 0x1.555556p-3f));
}

// The K-head item's row exchange: consumer warp t stores token t's BF16 K row (the ring row it
// writes) at [t][128] (2 KiB) in the op scratch at kKRowXchOff (placement: static_assert in
// indexer_batch_body.cuh), from which compress_block reads the block's rows of this call.
constexpr uint32_t kKRowXchBytes = uint32_t(kTokensPerRequest) * uint32_t(kIdxDim) * 2u;
// Warps 0..3 (centroid r = warp), loaded at the K-head item's start (before its stamp wait): the
// rows of block blk at positions below past (ring rows of the request's earlier calls: complete
// and visible when this call starts, no row of this call's ring writes, read with L2-coherent
// loads) and the compress query (a layer input); the rows at positions past .. come from the
// item's row exchange (compress_block).
struct CompressPre {
  float k[LNUM_POOL_WT][4];
  float u[4];
};
__device__ __forceinline__ void compress_preload(const QkfinArgs &a, int rid, int blk, int past,
                                                 int lane, int warp, CompressPre &cp) {
  const int r = warp;
  const __nv_bfloat16 *ring = a.idx_tail + size_t(rid) * LNUM_POOL_RING * kIdxDim;
#pragma unroll
  for (int j = 0; j < LNUM_POOL_WT; ++j) {
    const int p = kBlockTokens * blk + LNUM_POOL_WT * r + j;
    const __nv_bfloat16 *row = ring + size_t(lnum_pool_ring_slot(p)) * kIdxDim;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      cp.k[j][i] = p < past ? __bfloat162float(__ushort_as_bfloat16(__ldcg(
                                  reinterpret_cast<const unsigned short *>(row) + lane + 32 * i)))
                            : 0.f;
  }
#pragma unroll
  for (int i = 0; i < 4; ++i)
    cp.u[i] = __bfloat162float(a.compress_query[lane + 32 * i]);
}
// Warps 0..3 (centroid r = warp): the compressed keys of block blk of request rid from its 16 ring
// rows (positions 16 blk ..: those below past preloaded in cp, those of this call's tokens t =
// position - past from the item's row exchange xch, the same BF16 bits as the ring rows),
// stored at the block's page slot (table_entry: the block's block-table entry, loaded by the
// caller).
__device__ __forceinline__ void compress_block(const QkfinArgs &a, int blk, int past, int lane,
                                               int warp, int32_t table_entry, const CompressPre &cp,
                                               const uint8_t *xch) {
  const int r = warp;
  const unsigned short *xr = reinterpret_cast<const unsigned short *>(xch);
  float k[LNUM_POOL_WT][4];
#pragma unroll
  for (int j = 0; j < LNUM_POOL_WT; ++j) {
    const int p = kBlockTokens * blk + LNUM_POOL_WT * r + j;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      k[j][i] = p < past ? cp.k[j][i]
                         : __bfloat162float(__ushort_as_bfloat16(
                               xr[size_t(p - past) * kIdxDim + size_t(lane + 32 * i)]));
  }
  float u[4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    u[i] = cp.u[i];
  float t[LNUM_POOL_WT];
#pragma unroll
  for (int j = 0; j < LNUM_POOL_WT; ++j) {
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      acc = LNUM_ADD(acc, LNUM_MUL(k[j][i], u[i]));
    t[j] = lnum_pool_logit_from_dot(lnum_warp_sum_xor(acc));
  }
  bool recover_logits = false;
#pragma unroll
  for (int j = 0; j < LNUM_POOL_WT; ++j)
    recover_logits |= !isfinite(t[j]);
  if (__any_sync(kFull, recover_logits)) {
    double centered[LNUM_POOL_WT];
#pragma unroll
    for (int j = 0; j < LNUM_POOL_WT; ++j) {
      double sum = 0.0;
#pragma unroll
      for (int i = 0; i < 4; ++i)
        sum = __dadd_rn(sum, __dmul_rn(double(k[j][i]), double(u[i])));
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1)
        sum = __dadd_rn(sum, __shfl_xor_sync(kFull, sum, offset));
      centered[j] = __dmul_rn(sum, double(lnum_sm_scale()));
    }
    double maximum = centered[0];
#pragma unroll
    for (int j = 1; j < LNUM_POOL_WT; ++j)
      maximum = centered[j] > maximum ? centered[j] : maximum;
#pragma unroll
    for (int j = 0; j < LNUM_POOL_WT; ++j)
      t[j] = __double2float_rn(__dsub_rn(centered[j], maximum));
  }
  float mx = t[0];
#pragma unroll
  for (int j = 1; j < LNUM_POOL_WT; ++j)
    mx = t[j] > mx ? t[j] : mx;
  const int jlane = lane & 3;
  const float tj = jlane == 0 ? t[0] : (jlane == 1 ? t[1] : (jlane == 2 ? t[2] : t[3]));
  const float ej = lnum_pool_exp_libm(LNUM_SUB(tj, mx));
  const float e0 = __shfl_sync(kFull, ej, 0, 4);
  const float e1 = __shfl_sync(kFull, ej, 1, 4);
  const float e2 = __shfl_sync(kFull, ej, 2, 4);
  const float e3 = __shfl_sync(kFull, ej, 3, 4);
  const float Z = LNUM_ADD(LNUM_ADD(LNUM_ADD(e0, e1), e2), e3);
  const float wj = LNUM_DIV(ej, Z);
  float w[LNUM_POOL_WT];
#pragma unroll
  for (int j = 0; j < LNUM_POOL_WT; ++j)
    w[j] = __shfl_sync(kFull, wj, j, 4);
  float c[4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    c[i] = lnum_bf16_to_f32(
        lnum_pool_bf16(lnum_pool_centroid_dim(w, k[0][i], k[1][i], k[2][i], k[3][i])));
  const int64_t slot = m3batch::block_slot(table_entry, blk);
  uint8_t *crow = a.pool_ki + size_t(m3batch::ki_row(slot, r)) * 64;
  uint8_t *srow = a.pool_ki_scales + size_t(m3batch::ki_row(slot, r)) * 8;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float amax = fabsf(c[i]);
#pragma unroll
    for (int d = 8; d >= 1; d >>= 1)
      amax = fmaxf(amax, __shfl_xor_sync(kFull, amax, d, 16));
    const uint8_t sf = uint8_t(compact_scale_bf16(amax));
    const float us = m3idx::e4m3_to_f32(sf);
    // codes 0 under a zero scale (a mask, not a branch: the code is at most 15)
    const uint32_t code = compact_code_bf16(c[i], us) & (sf == 0u ? 0u : 0xfu);
    const uint32_t odd_code = __shfl_xor_sync(kFull, code, 1, 16);
    const int g = 2 * i + (lane >> 4);
    if ((lane & 1) == 0)
      crow[g * 8 + ((lane & 15) >> 1)] = lnum_e2m1_pack(uint8_t(code), uint8_t(odd_code));
    if ((lane & 15) == 0)
      srow[g] = sf;
  }
}

// Q items (request b, Q heads qh q .. qh q + qh - 1): consumer warp t takes token t of the request;
// each half-warp one head row at a time, lane hl of it the dims 4 hl .. 4 hl + 3 and 64 + 4 hl ..
// 64 + 4 hl + 3 (torch lanes hl and hl + 16 of the row). The partials of four rows at a time (the
// next four in flight), the Q gamma and the RoPE pair of the lane's dims are loaded behind the
// stamps of the item's tiles; the split sum (split order, FP32 from +0) is rounded to the BF16
// projection row and stays in registers. The arithmetic and its order are those of the
// single-request stack's per-head QKFIN (qkfin_head): the torch lane sums of torch lanes hl and hl
// + 16 (the squares of four dims each, ((a0 + a1) + a2) + a3) and their tree (the xor-16 level as
// the lane's own sum of the two, levels 8 .. 1 in the half-warp), gemma_apply per element,
// rope_pair's value per pair (dims d, d + 32: lanes hl and hl ^ 8 of the half, each computing its
// own output from the same operands, without a branch), the NVFP4 group-16 codec (group = four
// lanes' four dims; codes masked to 0 under a zero scale); Q image rows, scale bytes and projection
// rows are bitwise those of the single-request stack.
// The conversions of the Q and K rows as plain (non-volatile) asm: the same instructions and
// rounding as m3idx::pack_bf16x2 / round_bf16 / gemma_apply / e4m3_from_f32 / e4m3_to_f32, but free
// to interleave across the rows of an item.
// Two dims at a time: add / mul .rn.f32x2 (each element the IEEE round-to-nearest result of the
// scalar add.rn / mul.rn, subnormals kept: no .ftz) and cvt.rn.bf16x2.f32 (each element rounded as
// cvt.rn.bf16.f32, element 0 in the low half): per element the same operations, operands and
// roundings as the scalar forms.
__device__ __forceinline__ float2 qr_add2(float2 a, float2 b) {
  float2 d;
  asm("{\n\t.reg .b64 ra, rb, rd;\n\tmov.b64 ra, {%2, %3};\n\tmov.b64 rb, {%4, %5};\n\t"
      "add.rn.f32x2 rd, ra, rb;\n\tmov.b64 {%0, %1}, rd;\n\t}"
      : "=f"(d.x), "=f"(d.y)
      : "f"(a.x), "f"(a.y), "f"(b.x), "f"(b.y));
  return d;
}
__device__ __forceinline__ float2 qr_mul2(float2 a, float2 b) {
  float2 d;
  asm("{\n\t.reg .b64 ra, rb, rd;\n\tmov.b64 ra, {%2, %3};\n\tmov.b64 rb, {%4, %5};\n\t"
      "mul.rn.f32x2 rd, ra, rb;\n\tmov.b64 {%0, %1}, rd;\n\t}"
      : "=f"(d.x), "=f"(d.y)
      : "f"(a.x), "f"(a.y), "f"(b.x), "f"(b.y));
  return d;
}
__device__ __forceinline__ uint32_t qr_bf16x2(float2 v) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(v.y), "f"(v.x));
  return r;
}
__device__ __forceinline__ float2 qr_bf16x2_f32(uint32_t r) {
  return make_float2(__uint_as_float(r << 16), __uint_as_float(r & 0xffff0000u));
}
__device__ __forceinline__ uint32_t qr_e4m3_from_f32(float v) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(0.f), "f"(v));
  return uint32_t(r) & 0xffu;
}
__device__ __forceinline__ float qr_e4m3_to_f32(uint32_t byte) {
  uint32_t bf;
  asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(bf) : "h"(uint16_t(byte & 0xffu)));
  return __uint_as_float(bf << 16);
}
// The Q-row coder's E2M1 codes, bitwise compact_code_bf16's for every finite v and E4M3-decoded
// scale s > 0 (a zero scale's codes are masked by the caller): the magnitude code is the
// round-to-nearest-even E2M1 conversion (cvt.rn.satfinite.e2m1x2.f32, saturating to 6) of the
// quotient q1 = |v| / s with one Markstein correction (r = RN(1 / s), q0 = RN(|v| r), e = |v| - s
// q0 by fma, q1 = RN(q0 + e r)); the sign bit is v's bit 31, ORed in by the caller (as
// compact_code_bf16: also on a zero magnitude). Equivalence (m = |v|): e is exact and q0 + e r lies
// within 2^-23 ulp of m / s, so q1 = RN32(m / s); for m != k s at a midpoint k (0.25, 0.75, .., 5;
// k s exact) |m / s - k| >= 0.533 ulp(k) or m / s is itself a float (s a power of two), so q1 never
// reaches or crosses k; for m == k s, q1 == k and the conversion's ties to even (lower code at
// 0.25, 1.25, 2.5, 5, upper at 0.75, 1.75, 3.5) are the predicates' > / >=; above 5 s both give
// code 7. Only Inf / NaN v can differ (a NaN quotient), which finite projection rows never produce.
__device__ __forceinline__ float qr_e2m1_quot(float v, float s, float r) {
  const float m = fabsf(v);
  const float q0 = __fmul_rn(m, r);
  const float e = __fmaf_rn(-s, q0, m);
  return __fmaf_rn(e, r, q0);
}
// Eight quotients to eight E2M1 codes: byte j = code 2 j (low nibble) | code 2 j + 1 << 4
// (lnum_e2m1_pack's layout), byte 0 in the low bits.
__device__ __forceinline__ uint32_t qr_e2m1x8(const float (&q)[8]) {
  uint32_t out;
  asm("{\n\t.reg .b8 b0, b1, b2, b3;\n\t"
      "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n\t"
      "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n\t"
      "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n\t"
      "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n\t"
      "mov.b32 %0, {b0, b1, b2, b3};\n\t}"
      : "=r"(out)
      : "f"(q[0]), "f"(q[1]), "f"(q[2]), "f"(q[3]), "f"(q[4]), "f"(q[5]), "f"(q[6]), "f"(q[7]));
  return out;
}

constexpr int kQkfinQHeads = 8; // Q heads of a Q item at most
static_assert(kIdxHeads % kQkfinQHeads == 0 && kIdxDim == 128 && kRopeCols == 64,
              "Q items: whole head groups of 128-dim rows, RoPE on dims 0 .. 63");
// Q heads of a call's Q items (policy): 8 (3 B items per call: two Q items and one K-head item per
// request), except 4 (5 B items) in a long call (policy::qkfin_claim_ahead: context sum >= 2^21)
// with 5 B <= kGrid + kGrid / 4 (B <= 37). With the half-warp coder an 8-head item codes in less
// than twice a 4-head item's time; the 3 B items of B <= 49 form one wave of the grid behind the
// PROJ stamps, where 4-head items (5 B > kGrid for every B >= 30) leave a second wave of K-head
// items, whose stamps and CTAs a short call's SCORE units (static, few per CTA) wait for; in a long
// call the SCORE units are claimed and the second wave costs only those CTAs' first units, while
// 4-head items complete each request's Q image earlier (the loaders' Q-ticket polls), so they stay
// for B <= 37 there; for B >= 50 both forms leave a second wave and the 8-head form has fewer
// items.
__host__ __device__ constexpr int qkfin_q_heads(int n_requests, int64_t context_sum) {
  return (5 * n_requests <= kGrid + kGrid / 4 && policy::qkfin_claim_ahead(context_sum))
             ? kQkfinQHeads / 2
             : kQkfinQHeads;
}
static_assert(policy::SegRange::kBMin * 5 > kGrid,
              "every call of the segment has more 4-head items than CTAs (the 8-head form's case)");

// One warp. Not inlined: the one copy of the code is run by the Q items and, dry (no loads of the
// partials, gamma or RoPE pair, no stores; only the phase arguments in shared memory are read), by
// consumer warps 4 and 5 of a PROJ CTA during its unit's mainloop (qkfin_q_rows_warm), which
// brings the instructions into the SM's instruction cache.
// Layout: half-warp hs = lane >> 4 codes head h of a pair, lane hl = lane & 15 of it holds the
// dims 4 hl .. 4 hl + 3 ("lo") and 64 + 4 hl .. 64 + 4 hl + 3 ("hi") -- the dims of lanes hl and
// hl + 16 of a whole-warp head row, the single-request stack's coder layout -- so every value is
// the whole-warp coder's: the split sums, BF16 rounding, Gemma, RoPE and codec per element in the
// same order; the RMS statistic's torch tree (lane sum of four squares, then the xor butterfly over
// 16, 8, 4, 2, 1) has its first level lo + hi in the lane (the whole-warp lanes hl and hl + 16
// hold that same sum after their xor-16 step: IEEE addition commutes) and its levels 8 .. 1 inside
// the half-warp; RoPE pairs (d, d + 32), d < 32, are lanes hl < 8 and hl + 8 of the half (the lo
// dims; the hi dims 64 .. 127 have none); the NVFP4 groups of 16 dims are four lanes' lo or hi
// dims. A step codes two heads at a time per half-warp pair (kP steps interleaved per iteration).
template <int kS>
__device__ __noinline__ void qkfin_q_rows(const QkfinArgs &a, int b, int t, int h0, int qh, int pos,
                                          int lane, bool dry) {
  constexpr int kP = 2;       // steps interleaved per iteration (2 kP heads)
  constexpr int kHI = 2 * kP; // heads per iteration
  const int hs = lane >> 4, hl = lane & 15;
  const int token = kTokensPerRequest * b + t;
  const int d0 = 4 * hl;
  // the Q gamma of the lane's lo and hi dims, (1 + gamma) once per item (gemma_apply's factor)
  uint2 glo = make_uint2(0u, 0u), ghi = glo;
  if (!dry) {
    const unsigned short *qg = reinterpret_cast<const unsigned short *>(a.q_gamma);
    glo = __ldcg(reinterpret_cast<const uint2 *>(qg + d0));
    ghi = __ldcg(reinterpret_cast<const uint2 *>(qg + 64 + d0));
  }
  const float g1[8] = {
      __fadd_rn(1.f, m3idx::bf16_lo(glo.x)), __fadd_rn(1.f, m3idx::bf16_hi(glo.x)),
      __fadd_rn(1.f, m3idx::bf16_lo(glo.y)), __fadd_rn(1.f, m3idx::bf16_hi(glo.y)),
      __fadd_rn(1.f, m3idx::bf16_lo(ghi.x)), __fadd_rn(1.f, m3idx::bf16_hi(ghi.x)),
      __fadd_rn(1.f, m3idx::bf16_lo(ghi.y)), __fadd_rn(1.f, m3idx::bf16_hi(ghi.y))};
  // the RoPE pair of the lo dims 4 (hl & 7) .. + 3 (every lane: the lo dims are below 64)
  float4 cs4 = make_float4(0.f, 0.f, 0.f, 0.f), sn4 = cs4;
  if (!dry) {
    const float *rp = a.rope + size_t(pos) * kRopeCols + 4 * (hl & 7);
    cs4 = __ldcg(reinterpret_cast<const float4 *>(rp));
    sn4 = __ldcg(reinterpret_cast<const float4 *>(rp + 32));
  }
  const float cs[4] = {cs4.x, cs4.y, cs4.z, cs4.w}, sn[4] = {sn4.x, sn4.y, sn4.z, sn4.w};
  const bool rlo = hl < 8;
  uint8_t *img = a.q_images + size_t(b) * kQImageBytes;
  static_assert(kOpSbo == 8u * 16u, "core matrices of 8 rows of 16 B: row m at byte 16 m");
  // row m = 16 t + h: the lo codes at chunk hl / 8, byte 2 (hl % 8) of the row, the hi codes two
  // chunks on; the scale bytes hl / 4 (lo) and 4 + hl / 4 (hi) of the row's 8
  const uint32_t mt = uint32_t(t * kIdxHeads);
  uint8_t *img_code = img + uint32_t(hl >> 3) * kOpLbo + uint32_t(hl & 7) * 2u;
  uint8_t *img_sf = img + kQImgScaleOff + uint32_t(hl >> 2);
  __nv_bfloat16 *qk_tok = a.qk + size_t(token) * kIdxRows + d0;
  const float *part_tok = a.part + size_t(token) * kIdxRows + d0;
  // the partials of the next iteration are loaded before this one is coded (two in flight);
  // heads at or beyond qh load nothing
  float4 pn[kP][2][kS];
  const auto load_iter = [&](int hb) {
#pragma unroll
    for (int p = 0; p < kP; ++p) {
      const int h = h0 + hb + 2 * p + hs;
      const bool live = !dry && hb + 2 * p + hs < qh;
#pragma unroll
      for (int sp = 0; sp < kS; ++sp)
#pragma unroll
        for (int x = 0; x < 2; ++x)
          pn[p][x][sp] =
              live ? __ldcg(reinterpret_cast<const float4 *>(
                         part_tok + size_t(sp) * kNCap * kIdxRows + size_t(h) * kIdxDim + 64 * x))
                   : make_float4(0.f, 0.f, 0.f, 0.f);
    }
  };
  load_iter(0);
#pragma unroll 1
  for (int hb = 0; hb < qh; hb += kHI) {
    float4 pv[kP][2][kS];
#pragma unroll
    for (int p = 0; p < kP; ++p)
#pragma unroll
      for (int x = 0; x < 2; ++x)
#pragma unroll
        for (int sp = 0; sp < kS; ++sp)
          pv[p][x][sp] = pn[p][x][sp];
    if (hb + kHI < qh)
      load_iter(hb + kHI);
    // per step p: split sums (split order from +0), the BF16 row (packed RN conversions), the
    // lane's sum of squares of its lo dims and of its hi dims (each in the torch lane order)
    float x[kP][8], tv[kP];
    uint2 rlo_w[kP], rhi_w[kP];
#pragma unroll
    for (int p = 0; p < kP; ++p) {
      // dims (0, 1), (2, 3) of the lo and of the hi dims in pairs (qr_add2 / qr_bf16x2 /
      // qr_mul2): per element the scalar operations, operands and roundings
      float2 v[4];
#pragma unroll
      for (int xx = 0; xx < 2; ++xx) {
        v[2 * xx] = make_float2(0.f, 0.f);
        v[2 * xx + 1] = make_float2(0.f, 0.f);
#pragma unroll
        for (int sp = 0; sp < kS; ++sp) {
          v[2 * xx] = qr_add2(v[2 * xx], make_float2(pv[p][xx][sp].x, pv[p][xx][sp].y));
          v[2 * xx + 1] = qr_add2(v[2 * xx + 1], make_float2(pv[p][xx][sp].z, pv[p][xx][sp].w));
        }
      }
      rlo_w[p].x = qr_bf16x2(v[0]);
      rlo_w[p].y = qr_bf16x2(v[1]);
      rhi_w[p].x = qr_bf16x2(v[2]);
      rhi_w[p].y = qr_bf16x2(v[3]);
      const uint32_t rw[4] = {rlo_w[p].x, rlo_w[p].y, rhi_w[p].x, rhi_w[p].y};
      float2 sq[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 xj = qr_bf16x2_f32(rw[j]);
        x[p][2 * j] = xj.x;
        x[p][2 * j + 1] = xj.y;
        sq[j] = qr_mul2(xj, xj);
      }
      const float tlo = __fadd_rn(__fadd_rn(__fadd_rn(sq[0].x, sq[0].y), sq[1].x), sq[1].y);
      const float thi = __fadd_rn(__fadd_rn(__fadd_rn(sq[2].x, sq[2].y), sq[3].x), sq[3].y);
      // the tree's xor-16 level (whole-warp lanes hl and hl + 16): lo + hi
      tv[p] = __fadd_rn(tlo, thi);
    }
    // the tree's levels 8, 4, 2, 1 inside the half-warp, the steps' shuffles interleaved
#pragma unroll
    for (int off = 8; off > 0; off >>= 1)
#pragma unroll
      for (int p = 0; p < kP; ++p)
        tv[p] = __fadd_rn(tv[p], __shfl_xor_sync(kFull, tv[p], off));
    float n[kP][8];
#pragma unroll
    for (int p = 0; p < kP; ++p) {
      const float rs = m3idx::gemma_rs_mean(__fmul_rn(tv[p], 1.0f / float(kIdxDim)), a.q_eps);
      const float2 rs2 = make_float2(rs, rs);
#pragma unroll
      for (int k = 0; k < 8; k += 2) {
        const float2 nk = qr_bf16x2_f32(qr_bf16x2(qr_mul2(
            qr_mul2(make_float2(x[p][k], x[p][k + 1]), rs2), make_float2(g1[k], g1[k + 1]))));
        n[p][k] = nk.x;
        n[p][k + 1] = nk.y;
      }
    }
    // RoPE of the lo dims: the partners (lanes hl ^ 8 of the half) first, then
    // RN(RN(n c) + RN(+-o s)) (rope_pair's out_a / out_b, branch-free)
    float o[kP][4];
#pragma unroll
    for (int p = 0; p < kP; ++p)
#pragma unroll
      for (int k = 0; k < 4; ++k)
        o[p][k] = __shfl_xor_sync(kFull, n[p][k], 8);
    float amax_lo[kP], amax_hi[kP];
#pragma unroll
    for (int p = 0; p < kP; ++p) {
#pragma unroll
      for (int k = 0; k < 4; k += 2) {
        const float2 os =
            rlo ? make_float2(-o[p][k], -o[p][k + 1]) : make_float2(o[p][k], o[p][k + 1]);
        const float2 rk = qr_bf16x2_f32(qr_bf16x2(
            qr_add2(qr_mul2(make_float2(n[p][k], n[p][k + 1]), make_float2(cs[k], cs[k + 1])),
                    qr_mul2(os, make_float2(sn[k], sn[k + 1])))));
        n[p][k] = rk.x;
        n[p][k + 1] = rk.y;
      }
      amax_lo[p] =
          fmaxf(fmaxf(fabsf(n[p][0]), fabsf(n[p][1])), fmaxf(fabsf(n[p][2]), fabsf(n[p][3])));
      amax_hi[p] =
          fmaxf(fmaxf(fabsf(n[p][4]), fabsf(n[p][5])), fmaxf(fabsf(n[p][6]), fabsf(n[p][7])));
    }
    // NVFP4 groups of 16 dims: four lanes' lo (or hi) dims
#pragma unroll
    for (int sh = 1; sh <= 2; sh <<= 1)
#pragma unroll
      for (int p = 0; p < kP; ++p) {
        amax_lo[p] = fmaxf(amax_lo[p], __shfl_xor_sync(kFull, amax_lo[p], sh));
        amax_hi[p] = fmaxf(amax_hi[p], __shfl_xor_sync(kFull, amax_hi[p], sh));
      }
#pragma unroll
    for (int p = 0; p < kP; ++p) {
      const uint32_t sflo = qr_e4m3_from_f32(__fmul_rn(amax_lo[p], 0x1.555556p-3f));
      const uint32_t sfhi = qr_e4m3_from_f32(__fmul_rn(amax_hi[p], 0x1.555556p-3f));
      const float uslo = qr_e4m3_to_f32(sflo), ushi = qr_e4m3_to_f32(sfhi);
      const float rlo_s = __frcp_rn(uslo), rhi_s = __frcp_rn(ushi);
      // the eight codes (qr_e2m1_quot / qr_e2m1x8 and the sign bits: compact_code_bf16's codes), 0
      // under a zero scale (a mask, not a branch: the lo codes in the low 16 bits, the hi above)
      const uint32_t kmask = (sflo == 0u ? 0u : 0xffffu) | (sfhi == 0u ? 0u : 0xffff0000u);
      float qv[8];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        qv[k] = qr_e2m1_quot(n[p][k], uslo, rlo_s);
        qv[4 + k] = qr_e2m1_quot(n[p][4 + k], ushi, rhi_s);
      }
      // the sign bits: element k's bit 31 at bit 4 k + 3
      uint32_t sg = 0u;
#pragma unroll
      for (int k = 0; k < 8; ++k)
        sg |= (__float_as_uint(n[p][k]) >> (28 - 4 * k)) & (8u << (4 * k));
      const uint32_t codes = (qr_e2m1x8(qv) | sg) & kmask;
      const uint32_t plo = codes & 0xffffu;
      const uint32_t phi = codes >> 16;
      const int hrel = hb + 2 * p + hs;
      if (!dry && hrel < qh) {
        const int h = h0 + hrel;
        const uint32_t m = mt + uint32_t(h);
        *reinterpret_cast<uint2 *>(qk_tok + size_t(h) * kIdxDim) = rlo_w[p];
        *reinterpret_cast<uint2 *>(qk_tok + size_t(h) * kIdxDim + 64) = rhi_w[p];
        *reinterpret_cast<uint16_t *>(img_code + 16u * m) = uint16_t(plo);
        *reinterpret_cast<uint16_t *>(img_code + 2u * kOpLbo + 16u * m) = uint16_t(phi);
        if ((hl & 3) == 0) {
          img_sf[8u * m] = uint8_t(sflo);
          img_sf[8u * m + 4u] = uint8_t(sfhi);
        }
      }
    }
  }
}

// One whole warp: the call's Q-row coder (the instantiation of the call's split count) run once
// dry (zero inputs, no tensor loads, no stores), one iteration of its loop (the whole loop body).
__device__ __forceinline__ void qkfin_q_rows_warm(const QkfinArgs &a, int warp, int lane) {
  if constexpr (policy::kSegSplits == 2) {
    // every call of this instance has S = 2 (policy::kSegSplits)
    qkfin_q_rows<2>(a, 0, warp, 0, 1, 0, lane, true);
  } else {
    switch (a.splits) {
    case 1:
      qkfin_q_rows<1>(a, 0, warp, 0, 1, 0, lane, true);
      break;
    case 2:
      qkfin_q_rows<2>(a, 0, warp, 0, 1, 0, lane, true);
      break;
    case 4:
      qkfin_q_rows<4>(a, 0, warp, 0, 1, 0, lane, true);
      break;
    default:
      qkfin_q_rows<8>(a, 0, warp, 0, 1, 0, lane, true);
      break;
    }
  }
}

// One warp, at its CTA's entry (behind the entry barrier: part A of the shape): value-free L2
// prefetches (prefetch.global.L2, no value read, no cache hint) of request b's QKFIN inputs that
// the layer's other launches leave in HBM, so that its Q and K-head items' first loads find them in
// L2: the RoPE rows of its eight positions (a layer input), and when its step completes a block,
// the 16 ring rows of that block (rows of earlier calls, and the positions this call's K-head item
// rewrites; the item's own __ldcg loads read the values). first: also the Q and K gammas and the
// compress query (layer inputs).
__device__ __forceinline__ void qkfin_prefetch_request_l2(const QkfinArgs &a, int past, int rid,
                                                          bool first, int lane) {
  static_assert(kTokensPerRequest * kRopeCols * 4 == 16 * 128 && 16 * kIdxDim * 2 == 32 * 128,
                "eight RoPE rows are 16 lines, sixteen ring rows 32 lines");
  const char *rp = reinterpret_cast<const char *>(a.rope + size_t(past) * kRopeCols);
  if (lane < 16)
    asm volatile("prefetch.global.L2 [%0];" ::"l"(rp + 128 * lane) : "memory");
  if (lnum_pool_completes_block(past, kTokensPerRequest)) {
    const int blk = lnum_pool_completed_block(past);
    const char *ring = reinterpret_cast<const char *>(
        a.idx_tail +
        (size_t(rid) * LNUM_POOL_RING + size_t(lnum_pool_ring_slot(kBlockTokens * blk))) * kIdxDim);
    asm volatile("prefetch.global.L2 [%0];" ::"l"(ring + 128 * lane) : "memory");
  }
  if (first && lane < 6) {
    const __nv_bfloat16 *v = lane < 2 ? a.q_gamma : lane < 4 ? a.k_gamma : a.compress_query;
    asm volatile(
        "prefetch.global.L2 [%0];" ::"l"(reinterpret_cast<const char *>(v) + 128 * (lane & 1))
        : "memory");
  }
}

// All 256 consumer threads: Q item (b, q).
__device__ __forceinline__ void qkfin_q_item(const QkfinArgs &a, const BatchShape &s, int b, int q,
                                             int qh, int tid) {
  const int lane = tid & 31, warp = tid >> 5;
  const int h0 = qh * q;
  const int pass = request_pass(b, s.n_requests);
  // every split's partial of the item's qh (tile, pass) pairs is stored: lane l < qh of warp 0
  // polls the stamp of tile h0 + l (relaxed), then its acquire fence; the warp barrier and the
  // consumer barrier order the other threads' loads (intra-grid data: the PROJ units of this call)
  if (warp == 0) {
    if (lane < qh) {
      const uint32_t *w = a.stamp_tp + size_t(h0 + lane) * kTcMaxPasses + pass;
      while (m3idx::ld_relaxed_gpu(w) != a.epoch)
        __nanosleep(32);
      m3idx::fence_acquire_gpu();
    }
    __syncwarp();
  }
  m3idx::consumer_sync();
  const int pos = s.past[b] + warp;
  if constexpr (policy::kSegSplits == 2) {
    // every call of this instance has S = 2 (policy::kSegSplits)
    qkfin_q_rows<2>(a, b, warp, h0, qh, pos, lane, false);
  } else {
    switch (a.splits) {
    case 1:
      qkfin_q_rows<1>(a, b, warp, h0, qh, pos, lane, false);
      break;
    case 2:
      qkfin_q_rows<2>(a, b, warp, h0, qh, pos, lane, false);
      break;
    case 4:
      qkfin_q_rows<4>(a, b, warp, h0, qh, pos, lane, false);
      break;
    default:
      qkfin_q_rows<8>(a, b, warp, h0, qh, pos, lane, false);
      break;
    }
  }
  // the item's rows are stored: the request's Q ticket (the last thread, after the barrier)
  m3idx::consumer_sync();
  // the request's Q ticket is its Q image's readiness word: one release increment per item (no
  // return value awaited) for a scored request, whose SCORE loaders poll the ticket until it
  // reaches nq (every Q item's rows stored: the increments form one release sequence) and whose
  // SCORE completion (the U_b-th run-ticket arrival, score_resolve / score_service) resets it and
  // sets stamp_q[b] = epoch; a request without SCORE units has no reader of the ticket (no
  // increment; its K-head item sets stamp_q[b])
  if (tid == kConsumerThreads - 1 && request_scored(s.past[b]))
    m3idx::red_release_gpu_add(a.ticket_q + b, 1u);
}

// One warp (token t of request b, position pos): the K head's row in the Q items' lane layout (lane
// L holds dims 4 L .. 4 L + 3) with the Q rows' arithmetic (qkfin_q_rows: split sum in split order
// from +0 rounded to the BF16 projection row, the torch lane sum of the squares and its tree, Gemma
// with k_gamma / k_eps, RoPE of the pairs (d, d + 32) through lanes L and L ^ 8 without a branch),
// bitwise the single-request stack's K-head row (its per-head QKFIN) on the same partials, without
// re-reading the stored projection row; the BF16 row into the request's raw-key ring.
template <int kS>
__device__ __forceinline__ void qkfin_k_row(const QkfinArgs &a, int rid, int token, int pos,
                                            int lane, uint8_t *xrow) {
  const int d0 = 4 * lane;
  const float *part = a.part + size_t(token) * kIdxRows + size_t(kIdxHeads) * kIdxDim + d0;
  float4 pv[kS];
#pragma unroll
  for (int sp = 0; sp < kS; ++sp)
    pv[sp] = __ldcg(reinterpret_cast<const float4 *>(part + size_t(sp) * kNCap * kIdxRows));
  const uint2 gw = __ldcg(
      reinterpret_cast<const uint2 *>(reinterpret_cast<const unsigned short *>(a.k_gamma) + d0));
  float4 cs4 = make_float4(0.f, 0.f, 0.f, 0.f), sn4 = cs4;
  if (lane < 16) {
    const float *rp = a.rope + size_t(pos) * kRopeCols + 4 * (lane & 7);
    cs4 = __ldcg(reinterpret_cast<const float4 *>(rp));
    sn4 = __ldcg(reinterpret_cast<const float4 *>(rp + 32));
  }
  const float g[4] = {m3idx::bf16_lo(gw.x), m3idx::bf16_hi(gw.x), m3idx::bf16_lo(gw.y),
                      m3idx::bf16_hi(gw.y)};
  const float cs[4] = {cs4.x, cs4.y, cs4.z, cs4.w}, sn[4] = {sn4.x, sn4.y, sn4.z, sn4.w};
  // the split sum in split order from +0, dims 0, 1 and 2, 3 in pairs (qr_add2), rounded to the
  // BF16 projection row's two words (qr_bf16x2); per element the scalar operations and roundings
  float2 v01 = make_float2(0.f, 0.f), v23 = make_float2(0.f, 0.f);
#pragma unroll
  for (int sp = 0; sp < kS; ++sp) {
    v01 = qr_add2(v01, make_float2(pv[sp].x, pv[sp].y));
    v23 = qr_add2(v23, make_float2(pv[sp].z, pv[sp].w));
  }
  uint2 rowv;
  rowv.x = qr_bf16x2(v01);
  rowv.y = qr_bf16x2(v23);
  *reinterpret_cast<uint2 *>(a.qk + size_t(token) * kIdxRows + size_t(kIdxHeads) * kIdxDim + d0) =
      rowv;
  const float2 x01 = qr_bf16x2_f32(rowv.x), x23 = qr_bf16x2_f32(rowv.y);
  const float2 q01 = qr_mul2(x01, x01), q23 = qr_mul2(x23, x23);
  const float sq = __fadd_rn(__fadd_rn(__fadd_rn(q01.x, q01.y), q23.x), q23.y);
  const float rs = m3idx::gemma_rs_mean(m3idx::torch_tree_mean<kIdxDim>(sq, lane), a.k_eps);
  // Gemma (m3idx::gemma_apply per element: RN(RN(z rs) RN(1 + g)) to BF16), dims in pairs
  const float2 r2 = make_float2(rs, rs), one2 = make_float2(1.f, 1.f);
  const uint32_t nw01 =
      qr_bf16x2(qr_mul2(qr_mul2(x01, r2), qr_add2(one2, make_float2(g[0], g[1]))));
  const uint32_t nw23 =
      qr_bf16x2(qr_mul2(qr_mul2(x23, r2), qr_add2(one2, make_float2(g[2], g[3]))));
  const float2 n01 = qr_bf16x2_f32(nw01), n23 = qr_bf16x2_f32(nw23);
  // RoPE without a branch, as the Q rows: the partners first, then RN(RN(n c) + RN(+-o s)), dims
  // in pairs; lanes 16 .. 31 keep the Gemma row's words
  float o[4];
  o[0] = __shfl_xor_sync(kFull, n01.x, 8);
  o[1] = __shfl_xor_sync(kFull, n01.y, 8);
  o[2] = __shfl_xor_sync(kFull, n23.x, 8);
  o[3] = __shfl_xor_sync(kFull, n23.y, 8);
  const bool rope = lane < 16, rlo = lane < 8;
  const float2 os01 = rlo ? make_float2(-o[0], -o[1]) : make_float2(o[0], o[1]);
  const float2 os23 = rlo ? make_float2(-o[2], -o[3]) : make_float2(o[2], o[3]);
  const uint32_t rw01 = qr_bf16x2(
      qr_add2(qr_mul2(n01, make_float2(cs[0], cs[1])), qr_mul2(os01, make_float2(sn[0], sn[1]))));
  const uint32_t rw23 = qr_bf16x2(
      qr_add2(qr_mul2(n23, make_float2(cs[2], cs[3])), qr_mul2(os23, make_float2(sn[2], sn[3]))));
  uint2 kv;
  kv.x = rope ? rw01 : nw01;
  kv.y = rope ? rw23 : nw23;
  *reinterpret_cast<uint2 *>(
      a.idx_tail + (size_t(rid) * LNUM_POOL_RING + size_t(lnum_pool_ring_slot(pos))) * kIdxDim +
      d0) = kv;
  // the same row into the item's row exchange (dims d0 .. d0 + 3 at byte 2 d0 of the token's row)
  *reinterpret_cast<uint2 *>(xrow + 2 * d0) = kv;
}

// All 256 consumer threads: the K-head item of request b (the single-request stack's per-head K
// path in the Q items' lane layout): the stamp of (tile 16, pass), then warp t codes token t's K
// row (qkfin_k_row; the completed block's table entry is loaded by warps 0 .. 3 alongside), the
// consumer barrier (the block's ring rows are stored), compress_block on warps 0 .. 3 when the step
// completes a block, the barrier, stamp_k.
__device__ __forceinline__ void qkfin_k_item(const QkfinArgs &a, const BatchShape &s, int b,
                                             int tid, uint8_t *xch) {
  const int lane = tid & 31, warp = tid >> 5;
  static_assert(kConsumerWarps == kTokensPerRequest, "one consumer warp per token of a request");
  const int token = kTokensPerRequest * b + warp;
  const int pass = request_pass(b, s.n_requests);
  const int past = s.past[b], pos = past + warp, rid = s.rid[b];
  const bool completes = lnum_pool_completes_block(past, kTokensPerRequest);
  const int blk = lnum_pool_completed_block(past);
  // the completed block's rows of earlier calls and the compress query, in flight across the
  // stamp wait (inputs of earlier calls and of the layer: no acquire)
  CompressPre cp;
  if (completes && warp < LNUM_POOL_NC)
    compress_preload(a, rid, blk, past, lane, warp, cp);
  // every split's partial of (tile 16, pass) is stored (acquire by one thread, then the barrier)
  if (tid == 0) {
    const uint32_t *w = a.stamp_tp + size_t(kIdxHeads) * kTcMaxPasses + pass;
    while (m3idx::ld_acquire_gpu(w) != a.epoch)
      __nanosleep(32);
  }
  m3idx::consumer_sync();
  // the completed block's table entry (an input row of the call; L2-coherent) in flight with the
  // row's loads
  int32_t entry = 0;
  if (completes && warp < LNUM_POOL_NC)
    entry = __ldcg(a.block_tables + int64_t(rid) * a.table_pitch + m3batch::page_entry(blk));
  if constexpr (policy::kSegSplits == 2) {
    // every call of this instance has S = 2 (policy::kSegSplits)
    qkfin_k_row<2>(a, rid, token, pos, lane,
                   xch + size_t(warp) * (kKRowXchBytes / kTokensPerRequest));
  } else {
    switch (a.splits) {
    case 1:
      qkfin_k_row<1>(a, rid, token, pos, lane,
                     xch + size_t(warp) * (kKRowXchBytes / kTokensPerRequest));
      break;
    case 2:
      qkfin_k_row<2>(a, rid, token, pos, lane,
                     xch + size_t(warp) * (kKRowXchBytes / kTokensPerRequest));
      break;
    case 4:
      qkfin_k_row<4>(a, rid, token, pos, lane,
                     xch + size_t(warp) * (kKRowXchBytes / kTokensPerRequest));
      break;
    default:
      qkfin_k_row<8>(a, rid, token, pos, lane,
                     xch + size_t(warp) * (kKRowXchBytes / kTokensPerRequest));
      break;
    }
  }
  // the block's rows of this call are in the row exchange before warps 0..3 read them
  m3idx::consumer_sync();
  if (completes && warp < LNUM_POOL_NC)
    compress_block(a, blk, past, lane, warp, entry, cp, xch);
  // the item's rows are stored: the K stamp (the last thread, after the barrier); a request
  // without SCORE units: its protocol stamp stamp_q[b] (no reader in the call; qkfin_q_item)
  m3idx::consumer_sync();
  if (tid == kConsumerThreads - 1) {
    m3idx::st_release_gpu(a.stamp_k + b, a.epoch);
    if (!request_scored(past))
      m3idx::st_relaxed_gpu(a.stamp_q + b, a.epoch);
  }
  // the request's NORM xq ticket (norm_ticket): its readers are the PROJ B-stage fillers of the
  // request's pass, each of which polled it before its unit's copies, MMAs and (tile, pass) ticket
  // release; lanes 0 .. 16 of warp 0 acquire the 17 (tile, pass) stamps of the pass (tile 16's
  // was acquired at the item's start; the others are complete by then in practice), so every
  // filler's polls precede lane 0's reset of the ticket and its protocol stamp stamp_x[b]
  static_assert(kTcTiles <= 32, "one lane of warp 0 per PROJ tile");
  if (warp == 0) {
    if (lane < kTcTiles) {
      const uint32_t *w = a.stamp_tp + size_t(lane) * kTcMaxPasses + pass;
      while (m3idx::ld_relaxed_gpu(w) != a.epoch)
        __nanosleep(32);
      m3idx::fence_acquire_gpu();
    }
    __syncwarp();
    if (lane == 0) {
      m3idx::st_relaxed_gpu(a.ticket_x + b, 0u);
      m3idx::st_relaxed_gpu(a.stamp_x + b, a.epoch);
    }
  }
}

// All 256 consumer threads (behind the shape-ready barrier: the LPT order and the context sum are
// part B of the shape): the call's QKFIN items, (nq + 1) B in all (nq = 16 / qh, qh =
// qkfin_q_heads(B, context sum): 2 Q items of 8 heads per request, or 4 of 4 in a long call with B
// <= 37): items 0 .. nq B - 1 are the Q items (qkfin_q_item; item i = Q item i % nq, heads qh (i %
// nq) .. + qh - 1, of request s.lpt[i / nq]), items nq B .. (nq + 1) B - 1 the K-head items
// (qkfin_k_item; item nq B + j of request s.lpt[j]): the requests in the order in which the SCORE
// loaders take their units (the LPT order of the shape), so that the Q images and K stamps the
// loaders wait for first are coded first. The CTAs without a PROJ unit (cta >= free0) start with
// the static items i = cta - free0 < U = min(kGrid - free0, items), a CTA with a PROJ unit with
// item U + pre (pre: its first claim, taken before its unit); every CTA then claims items U + claim
// until the table is empty.
__device__ __forceinline__ void qkfin_items(const QkfinArgs &a, const BatchShape &s, int cta,
                                            int free0, int tid, int pre, uint8_t *xch) {
  __shared__ int s_item;
  // items 0 .. nq B - 1: the Q items, request-major in LPT order (item i = Q item i % nq of request
  // s.lpt[i / nq]); then the B K-head items (item nq B + j of request s.lpt[j]): the grid's first
  // wave makes every Q image (the Q tickets), the light K-head items (stamp_k, needed by one SCORE
  // unit per request) fill the second
  const int qh = qkfin_q_heads(s.n_requests, s.context_sum), nq = kIdxHeads / qh;
  const int nqi = nq * s.n_requests;
  const int items = nqi + s.n_requests;
  const int base = imin(kGrid - free0, items);
  // a CTA with a PROJ unit brings its first claim (pre >= 0: the raw claim value, taken before its
  // unit); the others start with their static item or claim
  int item = (cta >= free0 && cta - free0 < base) ? cta - free0 : (pre >= 0 ? base + pre : -1);
  // whether the CTA's consumers have passed a consumer barrier here (a claim or an item); CTA-
  // uniform, as item: a CTA whose first item lies beyond the table (a PROJ CTA whose first claim,
  // taken before its unit, is beyond the items: 8-head items and B <= 49, where nq B + B < kGrid)
  // passes one on its way out, so that consumer thread 0's score_pipe_open (the SCORE pipe's
  // barriers, flag and mailbox counts, initialised before this call) precedes every consumer
  // thread's SCORE loop
  bool passed = false;
  // claim-ahead (a Q item in every call; a K-head item with policy::qkfin_claim_ahead, long calls):
  // thread 0 issues the CTA's next claim when an item starts and publishes its value behind the
  // consumer barrier after the item (the same barrier as a claim made after the item); one claim
  // beyond the table's end per CTA
  const bool ahead = policy::qkfin_claim_ahead(s.context_sum);
  uint32_t nxt = 0u;
  bool has_nxt = false; // thread 0: nxt holds the CTA's next claim
#pragma unroll 1
  for (;;) {
    if (item < 0) {
      if (tid == 0)
        s_item = base + int(has_nxt ? nxt : atomicAdd(a.claim, 1u));
      has_nxt = false;
      m3idx::consumer_sync();
      passed = true;
      item = s_item;
    }
    if (item >= items) {
      if (!passed)
        m3idx::consumer_sync();
      break;
    }
    passed = true;
    if ((ahead || item < nqi) && tid == 0) {
      nxt = atomicAdd(a.claim, 1u);
      has_nxt = true;
    }
    if (item < nqi)
      qkfin_q_item(a, s, s.lpt[item / nq], item % nq, qh, tid);
    else
      qkfin_k_item(a, s, s.lpt[item - nqi], tid, xch);
    item = -1;
  }
}

} // namespace qkfin
} // namespace m3idxb
