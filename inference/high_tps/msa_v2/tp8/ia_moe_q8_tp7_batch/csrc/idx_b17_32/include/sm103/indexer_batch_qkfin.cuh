#pragma once
// QKFIN of the rank-0 multi-request index kernel. Item (request b, head h) -- or (request b, heads
// h, h + 1) in a call of pair items (qkfin_item_of: 17 B items at B = 17, 9 B + 8 at B >= 18):
// once every PROJ split of (tile h, pass 8 b / 128) is stored (the pair's split ticket holds S_h),
// the item adds the request's eight rows of head h over the splits in split order (FP32 from +0)
// into the BF16 index projection, and then
//   h < 16 (index Q head h): Gemma RMSNorm (q_gamma) and RoPE of each token's row, NVFP4 coded
//     into the request's Q image (row 16 t + h of the SCORE A operand, as in the single-request
//     stack);
//   h = 16 (the K head): Gemma RMSNorm (k_gamma) and RoPE, the BF16 row into the request's raw-key
//     ring (slot (past + t) mod 32), and when the step completes block past / 16, that block's
//     compressed index keys (softmax-pooled centroids of its four 4-token windows, NVFP4) at its
//     page slot.
// One consumer warp per token (two tokens per warp in a rolled loop when the consumers run two
// item groups, B >= policy::kQkfinGroupsMinB); lane l holds dims 4 l .. 4 l + 3 of the head row
// (head_row4: the torch reduce's lane vector), every split partial of the warp's tokens in flight
// at once, so a token costs one round trip and its BF16 projection row is stored, not re-read.
// A pair item (B >= 18) runs each head's two rows of a warp (tokens t and t + 4) in one
// call of the two-row code (head_row4x2 / store_q4x2, the same operations per row), so its four
// rows per warp take two dependent row chains instead of four; a single Q item (B = 17,
// and request lpt[0]'s sixteen Q items in a call of pair items) runs its warp's two rows in one
// call of the same code (one chain instead of two); the K item keeps the one-row loop.
// Items run statically when the call's items fit one round of the item groups (every call of
// this segment: qkfin_static_item), else they are claimed in item order (qkfin_item_of), one claim
// per item. The arithmetic is that of the single-request stack (qkfin_head and idx_compress_block,
// ia_moe_q8_tp7/csrc/include/sm103/indexer_ia_idx_ops.cuh); only the addressing is per request
// (ring row by request id, index keys by block table, positions past + t) and the lanes' dims.
// Readiness: each Q head of a request adds one to the request's Q ticket (red.release.gpu.add: no
// returned value; the SCORE loader polls the ticket's count; the call's protocol word
// stamp_q[b] = epoch is stored by the call's last CTA at its exit, indexer_batch_body.cuh); the K
// head sets stamp_k[b] = epoch after the ring rows and the completed block are stored. The Q
// tickets keep their count until the call's last CTA resets them at its exit
// (indexer_batch_body.cuh, cta_exit).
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
  const float *part;         // [splits][kNCap][kIdxRows] PROJ partials
  const uint32_t *ticket_tp; // [kTcTiles][kTcMaxPasses] PROJ split tickets (S_h: all stored)
  uint32_t *stamp_tp;        // [kTcTiles][kTcMaxPasses] = epoch once S_h is observed (below)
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
  uint32_t *ticket_q;          // [kMaxB] Q heads of the call, reset by the call's last CTA
  uint32_t *stamp_q, *stamp_k; // [kMaxB]
  uint32_t epoch;
  uint8_t *kstage; // the op scratch (free during QKFIN): the K head's new ring rows per group
};

// NVFP4 group-16 codec of a BF16-valued row (the single-request stack's codec): scale byte
// E4M3(RN(amax x RN(1/6))), E2M1 codes by exact midpoint comparison, codes 0 under a zero scale.
// The magnitude code is the number of the seven midpoint predicates that hold,
// (m > 0.25 s) + (m >= 0.75 s) + (m > 1.25 s) + (m >= 1.75 s) + (m > 2.5 s) + (m >= 3.5 s) + (m > 5
// s); the thresholds k s are exact products (k has at most three significant bits, s is an E4M3
// value) and strictly increasing for s > 0, so the predicates are nested (one that holds implies
// every lower one holds) and the count is found by a three-level binary search: the '>=' predicates
// 3 and then 1 or 5, the '>' predicate 0, 2, 4 or 6 last. Every comparison is one of the seven on
// the same operands, so the code is the same for every input (a NaN scale fails every comparison in
// both forms: code 0; the callers code 0 under a zero scale byte).
__device__ __forceinline__ uint32_t compact_code_bf16(float v, float scale) {
  const float m = fabsf(v);
  const bool b2 = m >= 1.75f * scale;
  const bool b1 = m >= (b2 ? 3.5f * scale : 0.75f * scale);
  const bool b0 =
      m > (b2 ? (b1 ? 5.0f * scale : 2.5f * scale) : (b1 ? 1.25f * scale : 0.25f * scale));
  const uint32_t code = (uint32_t(b2) << 2) | (uint32_t(b1) << 1) | uint32_t(b0);
  return code | ((__float_as_uint(v) >> 28) & 8u);
}
__device__ __forceinline__ uint32_t compact_scale_bf16(float amax) {
  return m3idx::e4m3_from_f32(__fmul_rn(amax, 0x1.555556p-3f));
}
// The code of v under scale byte sf (decoded scale sc): compact_code_bf16 computed unconditionally
// and masked to 0 under a zero scale byte -- the same code as `sf == 0 ? 0 : compact_code_bf16(v,
// sc)` without a branch region per value (BSSY / BRA / BSYNC), so the compare chains of a row's
// codes interleave.
__device__ __forceinline__ uint32_t compact_code_sf(float v, float sc, uint32_t sf) {
  return compact_code_bf16(v, sc) & (0u - uint32_t(sf != 0u));
}

// The window logits of compress_block recomputed in FP64 when an FP32 logit is not finite (one
// warp, warp-uniform; out of line: the common path's code stays compact). The single-request
// stack's arithmetic.
struct PoolWindows {
  float k[LNUM_POOL_WT][4];
  float u[4];
};
struct PoolLogits {
  float t[LNUM_POOL_WT];
};
__device__ __noinline__ PoolLogits compress_recover_logits(const PoolWindows w) {
  double centered[LNUM_POOL_WT];
#pragma unroll
  for (int j = 0; j < LNUM_POOL_WT; ++j) {
    double sum = 0.0;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      sum = __dadd_rn(sum, __dmul_rn(double(w.k[j][i]), double(w.u[i])));
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
      sum = __dadd_rn(sum, __shfl_xor_sync(kFull, sum, offset));
    centered[j] = __dmul_rn(sum, double(lnum_sm_scale()));
  }
  double maximum = centered[0];
#pragma unroll
  for (int j = 1; j < LNUM_POOL_WT; ++j)
    maximum = centered[j] > maximum ? centered[j] : maximum;
  PoolLogits r;
#pragma unroll
  for (int j = 0; j < LNUM_POOL_WT; ++j)
    r.t[j] = __double2float_rn(__dsub_rn(centered[j], maximum));
  return r;
}

// One lane of compress warp r: the dims lane + 32 i of the block's rows at positions < past (ring
// rows stored by earlier calls: complete and visible at this call's start, L2-coherent loads, no
// acquire), issued before the item's split-ticket wait; the rows of this call's tokens stay 0 here
// (compress_block takes them from the group's staged rows).
__device__ __forceinline__ void compress_preload(const QkfinArgs &a, int rid, int blk, int past,
                                                 int lane, int r, float (&k)[LNUM_POOL_WT][4]) {
  const __nv_bfloat16 *ring = a.idx_tail + size_t(rid) * LNUM_POOL_RING * kIdxDim;
#pragma unroll
  for (int j = 0; j < LNUM_POOL_WT; ++j) {
    const int pos = kBlockTokens * blk + LNUM_POOL_WT * r + j;
    const __nv_bfloat16 *row = ring + size_t(lnum_pool_ring_slot(pos)) * kIdxDim;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      k[j][i] = pos < past ? __bfloat162float(__ushort_as_bfloat16(__ldcg(
                                 reinterpret_cast<const unsigned short *>(row) + lane + 32 * i)))
                           : 0.f;
  }
}

// Warps 0..3 (centroid r = warp): the compressed keys of block blk of request rid from its 16 ring
// rows (positions 16 blk ..), stored at the block's page slot (entry: the block table's word of the
// block's page, loaded by the caller ahead of the item's stamp wait: the tables are written before
// the call). The rows at positions < past come preloaded in k (compress_preload: the ring rows of
// earlier calls); the rows of this call's tokens (positions past + t) are the BF16 rows the item
// stored, read from the group's stage krow ([8 tokens][128 dims], written behind the group's
// barrier): the same values as the ring rows, so the keys are bitwise the ring-read ones. u: the
// lane's dims lane + 32 i of the pooling query (compress_query_load, also ahead of the wait).
__device__ __forceinline__ void compress_query_load(const QkfinArgs &a, int lane, float (&u)[4]) {
#pragma unroll
  for (int i = 0; i < 4; ++i)
    u[i] = __bfloat162float(__ushort_as_bfloat16(
        __ldcg(reinterpret_cast<const unsigned short *>(a.compress_query) + lane + 32 * i)));
}
__device__ __forceinline__ void compress_block(const QkfinArgs &a, int blk, int entry, int past,
                                               const unsigned short *krow, int lane, int warp,
                                               float (&k)[LNUM_POOL_WT][4], const float (&u)[4]) {
  const int r = warp;
#pragma unroll
  for (int j = 0; j < LNUM_POOL_WT; ++j) {
    const int pos = kBlockTokens * blk + LNUM_POOL_WT * r + j;
    if (pos >= past) {
#pragma unroll
      for (int i = 0; i < 4; ++i)
        k[j][i] = __bfloat162float(
            __ushort_as_bfloat16(krow[size_t(pos - past) * kIdxDim + lane + 32 * i]));
    }
  }
  // The four window logits: per window the dot of its dims with the pooling query (k and t stay in
  // registers), then the xor tree; the block compression runs once per completed block and call,
  // cold, on the critical path of the request's SCORE unit of that block (its stamp_k)
  static_assert(LNUM_POOL_WT == 4, "four windows");
  // the four windows' xor trees level by level (lnum_warp_sum_xor's offsets 16 .. 1, a
  // rolled loop over the levels with the four windows' independent shuffles inside): each window
  // adds the same values in the same tree as lnum_warp_sum_xor, so the same logits; the four
  // dependent five-level chains overlap instead of running one after another
  float acc[LNUM_POOL_WT];
#pragma unroll
  for (int j = 0; j < LNUM_POOL_WT; ++j) {
    acc[j] = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      acc[j] = LNUM_ADD(acc[j], LNUM_MUL(k[j][i], u[i]));
  }
#pragma unroll 1
  for (int sh = 16; sh >= 1; sh >>= 1) {
#pragma unroll
    for (int j = 0; j < LNUM_POOL_WT; ++j)
      acc[j] = LNUM_ADD(acc[j], __shfl_xor_sync(kFull, acc[j], sh));
  }
  float t[LNUM_POOL_WT];
#pragma unroll
  for (int j = 0; j < LNUM_POOL_WT; ++j)
    t[j] = lnum_pool_logit_from_dot(acc[j]);
  bool recover_logits = false;
#pragma unroll
  for (int j = 0; j < LNUM_POOL_WT; ++j)
    recover_logits |= !isfinite(t[j]);
  if (__any_sync(kFull, recover_logits)) {
    PoolWindows pw;
#pragma unroll
    for (int j = 0; j < LNUM_POOL_WT; ++j)
#pragma unroll
      for (int i = 0; i < 4; ++i)
        pw.k[j][i] = k[j][i];
#pragma unroll
    for (int i = 0; i < 4; ++i)
      pw.u[i] = u[i];
    const PoolLogits rl = compress_recover_logits(pw);
#pragma unroll
    for (int j = 0; j < LNUM_POOL_WT; ++j)
      t[j] = rl.t[j];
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
  const int64_t slot = m3batch::block_slot(entry, blk);
  uint8_t *crow = a.pool_ki + size_t(m3batch::ki_row(slot, r)) * 64;
  uint8_t *srow = a.pool_ki_scales + size_t(m3batch::ki_row(slot, r)) * 8;
  // one rolled step per dim group (its value picked by selects, so c stays in registers): the block
  // compression runs once per completed block and call, cold, and gates the request's SCORE unit of
  // that block
  // the four dim groups' 16-lane amax trees level by level (the same maxima over the same values, a
  // rolled loop over the levels), then each group's scale and codes
  float am[4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    am[i] = fabsf(c[i]);
#pragma unroll 1
  for (int d = 8; d >= 1; d >>= 1) {
#pragma unroll
    for (int i = 0; i < 4; ++i)
      am[i] = fmaxf(am[i], __shfl_xor_sync(kFull, am[i], d, 16));
  }
#pragma unroll 1
  for (int i = 0; i < 4; ++i) {
    const float ci = i == 0 ? c[0] : i == 1 ? c[1] : i == 2 ? c[2] : c[3];
    const float amax = i == 0 ? am[0] : i == 1 ? am[1] : i == 2 ? am[2] : am[3];
    const uint8_t sf = uint8_t(compact_scale_bf16(amax));
    const float us = m3idx::e4m3_to_f32(sf);
    const uint32_t code = compact_code_sf(ci, us, sf);
    const uint32_t odd_code = __shfl_xor_sync(kFull, code, 1, 16);
    const int g = 2 * i + (lane >> 4);
    if ((lane & 1) == 0)
      crow[g * 8 + ((lane & 15) >> 1)] = lnum_e2m1_pack(uint8_t(code), uint8_t(odd_code));
    if ((lane & 15) == 0)
      srow[g] = sf;
  }
}

// ---- the row arithmetic of an item: lane l holds dims 4 l .. 4 l + 3 of a token's head row ----
// That is the torch reduce's vector of lane l (torch_lane_sumsq with BW = 32: one vector per
// lane), so the split sum (split order, FP32 from +0), its BF16 rounding, the squares, the lane
// partial ((a0 + a1) + a2) + a3 and the xor tree are the reference's operations on the same values:
// the qk row is stored once and never re-read. RoPE pairs (d, d + 32), d < 32, sit on lanes l and
// l + 8 (one xor-8 shuffle); a 16-dim NVFP4 group sits on four lanes (two xor shuffles of the
// amax).
static_assert(kIdxDim == 128 && kRopeCols == 64 &&
                  m3idx::torch_reduce_bw(kTokensPerRequest * kIdxHeads, kIdxDim) == 32 &&
                  m3idx::torch_reduce_bw(kTokensPerRequest, kIdxDim) == 32,
              "one 4-dim vector per lane is the torch reduce's lane vector");

// One lane: the normalized, roped dims 4 l .. 4 l + 3 of a token's head row from its split sums
// (sp[k] = split k's partial of the four dims), its BF16 projection stored to qk_row.
struct RowRope {
  float c[4], s[4]; // lanes 0 .. 15: cos / sin of dims 4 (l & 7) + j
};
// head_row4 and store_q4 are out of line with by-value arguments, so that consumer warps 6..7 can
// run their code once dry before the CTA's QKFIN items (qkfin_rows_dry: during the PROJ main loop
// of a Q-tile unit, or before the items of a CTA without a PROJ unit): the QKFIN items run once per
// CTA, and their first rows are bound by instruction fetch when the code is cold.
// the split partials of a row: kSplitRowMax = the larger of the Q tiles' and the K tile's split
// counts (entries at or beyond the row's count are not read)
constexpr int kSplitRowMax =
    policy::kProjSplitsK > policy::kProjSplits ? policy::kProjSplitsK : policy::kProjSplits;
struct SplitRow {
  float4 v[kSplitRowMax];
};
struct RowN {
  float n[4];
};
struct Gamma4 {
  float g[4];
};
// One code for the Q rows (ns = kProjSplits) and the K rows (ns = kProjSplitsK): the split sum
// adds splits 0 .. ns - 1 in split order from +0 (predicated adds: the same additions in the same
// order as a loop of ns steps), so the K items run the code the Q rows' warm-up fetched.
__device__ __noinline__ RowN head_row4(const SplitRow sp, int ns, float eps, const Gamma4 g,
                                       const RowRope rp, __nv_bfloat16 *qk_row, int lane) {
  RowN out;
  float (&n)[4] = out.n;
  float v[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int k = 0; k < kSplitRowMax; ++k) {
    if (k < ns) {
      v[0] = __fadd_rn(v[0], sp.v[k].x);
      v[1] = __fadd_rn(v[1], sp.v[k].y);
      v[2] = __fadd_rn(v[2], sp.v[k].z);
      v[3] = __fadd_rn(v[3], sp.v[k].w);
    }
  }
  __nv_bfloat16 bv[4];
  float z[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    bv[j] = __float2bfloat16_rn(v[j]);
    z[j] = __bfloat162float(bv[j]);
  }
  *reinterpret_cast<uint2 *>(qk_row + 4 * lane) = make_uint2(
      uint32_t(__bfloat16_as_ushort(bv[0])) | (uint32_t(__bfloat16_as_ushort(bv[1])) << 16),
      uint32_t(__bfloat16_as_ushort(bv[2])) | (uint32_t(__bfloat16_as_ushort(bv[3])) << 16));
  // torch_lane_sumsq<128, 32>: a_j = 0 + z_j^2, then ((a0 + a1) + a2) + a3; the xor tree mean
  float a[4];
#pragma unroll
  for (int j = 0; j < 4; ++j)
    a[j] = __fadd_rn(0.f, __fmul_rn(z[j], z[j]));
  const float part = __fadd_rn(__fadd_rn(__fadd_rn(a[0], a[1]), a[2]), a[3]);
  const float rs = m3idx::gemma_rs_mean(m3idx::torch_tree_mean<kIdxDim>(part, lane), eps);
#pragma unroll
  for (int j = 0; j < 4; ++j)
    n[j] = m3idx::gemma_apply(z[j], rs, g.g[j]);
  // RoPE of dims 0 .. 63: pair (d, d + 32) on lanes l (d = 4 l + j) and l + 8; the four partner
  // values are exchanged first (independent shuffles), then every lane computes the pair and lanes
  // 16 .. 31 (dims 64 .. 127, not roped) keep their value by a select: the same rope_pair operands
  // and results on lanes 0 .. 15 as a branch per dim
  float other[4];
#pragma unroll
  for (int j = 0; j < 4; ++j)
    other[j] = __shfl_xor_sync(kFull, n[j], 8);
  const bool lo = lane < 8, roped = lane < 16;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float ra, rb;
    m3idx::rope_pair(lo ? n[j] : other[j], lo ? other[j] : n[j], rp.c[j], rp.s[j], ra, rb);
    n[j] = roped ? (lo ? ra : rb) : n[j];
  }
  return out;
}

// One lane: the NVFP4 codes / scales of its four dims of Q image row m (group 16 l / 16 = l / 4).
__device__ __noinline__ void store_q4(uint8_t *img, int m, int lane, const RowN nr) {
  const float (&n)[4] = nr.n;
  float amax = fmaxf(fmaxf(fabsf(n[0]), fabsf(n[1])), fmaxf(fabsf(n[2]), fabsf(n[3])));
  amax = fmaxf(amax, __shfl_xor_sync(kFull, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(kFull, amax, 2));
  const uint32_t sf = compact_scale_bf16(amax);
  // codes 0 under a zero scale (selected: the codes computed against sc = 0 are discarded)
  const float sc = m3idx::e4m3_to_f32(sf);
  uint32_t code[4];
#pragma unroll
  for (int j = 0; j < 4; ++j)
    code[j] = sf == 0u ? 0u : compact_code_bf16(n[j], sc);
  const uint16_t packed =
      uint16_t(lnum_e2m1_pack(uint8_t(code[0]), uint8_t(code[1]))) |
      uint16_t(uint16_t(lnum_e2m1_pack(uint8_t(code[2]), uint8_t(code[3]))) << 8);
  // dims 4 l .. 4 l + 3: K32 chunk l / 8, bytes 2 (l % 8), + 1 of the row's 16-byte chunk
  *reinterpret_cast<uint16_t *>(img + uint32_t(lane >> 3) * kOpLbo + uint32_t(m >> 3) * kOpSbo +
                                uint32_t(m & 7) * 16u + 2u * uint32_t(lane & 7)) = packed;
  if ((lane & 3) == 0)
    img[kQImgScaleOff + uint32_t(m) * 8u + uint32_t(lane >> 2)] = uint8_t(sf);
}

// Two Q rows of one warp in one call: the Q items' rows of tokens t and t + 4 of a head
// (two tokens per warp, kProjSplits splits each) run their dependent chains -- the split sum, the
// xor tree of the RMS statistic, the RoPE partner shuffles, the NVFP4 group amax -- side by side
// instead of one row after the other (each row is a dependent chain of shuffles and conversions;
// four rows per warp at B >= 18). Each row is the same operations in the same order
// as head_row4 / store_q4 on the same values, so every output is bitwise theirs.
struct SplitRowQ2 {
  float4 a[policy::kProjSplits], b[policy::kProjSplits];
};
struct RowN2 {
  float a[4], b[4];
};
// Packed FP32 pairs (PTX f32x2, sm_100+): .x the operation of row a, .y the same
// operation of row b. Each half is the IEEE single-precision operation with round-to-nearest-even
// and subnormals kept (no .ftz), exactly __fadd_rn / __fsub_rn / __fmul_rn per half; a multiply
// and an add stay two instructions (no contraction), so every value is bitwise the scalar code's.
__device__ __forceinline__ float2 qk_add2(float2 a, float2 b) {
  float2 d;
  asm("add.rn.f32x2 %0, %1, %2;"
      : "=l"(reinterpret_cast<unsigned long long &>(d))
      : "l"(reinterpret_cast<const unsigned long long &>(a)),
        "l"(reinterpret_cast<const unsigned long long &>(b)));
  return d;
}
__device__ __forceinline__ float2 qk_sub2(float2 a, float2 b) {
  float2 d;
  asm("sub.rn.f32x2 %0, %1, %2;"
      : "=l"(reinterpret_cast<unsigned long long &>(d))
      : "l"(reinterpret_cast<const unsigned long long &>(a)),
        "l"(reinterpret_cast<const unsigned long long &>(b)));
  return d;
}
__device__ __forceinline__ float2 qk_mul2(float2 a, float2 b) {
  float2 d;
  asm("mul.rn.f32x2 %0, %1, %2;"
      : "=l"(reinterpret_cast<unsigned long long &>(d))
      : "l"(reinterpret_cast<const unsigned long long &>(a)),
        "l"(reinterpret_cast<const unsigned long long &>(b)));
  return d;
}
// round_bf16 of both halves (one cvt.rn.bf16x2.f32: round to nearest per value, as round_bf16)
__device__ __forceinline__ float2 qk_round2_bf16(float2 v) {
  const uint32_t w = m3idx::pack_bf16x2(v.x, v.y);
  return make_float2(m3idx::bf16_lo(w), m3idx::bf16_hi(w));
}
// the two rows' operations of every step in one packed pair (row a in .x, row b in .y):
// the split sums, the BF16 rounding (cvt.rn.bf16x2.f32 of a row's two columns, the stored words),
// the squares and lane partials, the xor trees, the mean, gemma_apply's two products and RoPE's
// products, difference and sum; rsqrtf (gemma_rs_mean) per row. The same operations on the same
// values in the same order as head_row4 per row.
__device__ __noinline__ RowN2 head_row4x2(const SplitRowQ2 sp, float eps, const Gamma4 g,
                                          const RowRope ra, const RowRope rb, __nv_bfloat16 *qk_a,
                                          __nv_bfloat16 *qk_b, int lane) {
  RowN2 out;
  float2 v[4];
#pragma unroll
  for (int j = 0; j < 4; ++j)
    v[j] = make_float2(0.f, 0.f);
#pragma unroll
  for (int k = 0; k < policy::kProjSplits; ++k) {
    v[0] = qk_add2(v[0], make_float2(sp.a[k].x, sp.b[k].x));
    v[1] = qk_add2(v[1], make_float2(sp.a[k].y, sp.b[k].y));
    v[2] = qk_add2(v[2], make_float2(sp.a[k].z, sp.b[k].z));
    v[3] = qk_add2(v[3], make_float2(sp.a[k].w, sp.b[k].w));
  }
  // the BF16 projection rows (round to nearest per value: the words __float2bfloat16_rn forms)
  const uint32_t a01 = m3idx::pack_bf16x2(v[0].x, v[1].x), a23 = m3idx::pack_bf16x2(v[2].x, v[3].x);
  const uint32_t b01 = m3idx::pack_bf16x2(v[0].y, v[1].y), b23 = m3idx::pack_bf16x2(v[2].y, v[3].y);
  *reinterpret_cast<uint2 *>(qk_a + 4 * lane) = make_uint2(a01, a23);
  *reinterpret_cast<uint2 *>(qk_b + 4 * lane) = make_uint2(b01, b23);
  float2 z[4];
  z[0] = make_float2(m3idx::bf16_lo(a01), m3idx::bf16_lo(b01));
  z[1] = make_float2(m3idx::bf16_hi(a01), m3idx::bf16_hi(b01));
  z[2] = make_float2(m3idx::bf16_lo(a23), m3idx::bf16_lo(b23));
  z[3] = make_float2(m3idx::bf16_hi(a23), m3idx::bf16_hi(b23));
  // torch_lane_sumsq<128, 32> of each row, then both rows' xor trees (torch_tree_mean) side by side
  const float2 zero2 = make_float2(0.f, 0.f);
  float2 sq[4];
#pragma unroll
  for (int j = 0; j < 4; ++j)
    sq[j] = qk_add2(zero2, qk_mul2(z[j], z[j]));
  float2 p = qk_add2(qk_add2(qk_add2(sq[0], sq[1]), sq[2]), sq[3]);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    p = qk_add2(p, make_float2(__shfl_xor_sync(kFull, p.x, off), __shfl_xor_sync(kFull, p.y, off)));
  constexpr float kInvD = 1.0f / float(kIdxDim);
  static_assert(kIdxDim == 128, "torch_tree_mean<kIdxDim>: the 32-lane xor tree, then 1 / 128");
  const float2 mean = qk_mul2(p, make_float2(kInvD, kInvD));
  const float2 rs =
      make_float2(m3idx::gemma_rs_mean(mean.x, eps), m3idx::gemma_rs_mean(mean.y, eps));
  // gemma_apply per value: round_bf16((z rs)(1 + g))
  float2 n[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float w = __fadd_rn(1.f, g.g[j]);
    n[j] = qk_round2_bf16(qk_mul2(qk_mul2(z[j], rs), make_float2(w, w)));
  }
  float2 o[4];
#pragma unroll
  for (int j = 0; j < 4; ++j)
    o[j] = make_float2(__shfl_xor_sync(kFull, n[j].x, 8), __shfl_xor_sync(kFull, n[j].y, 8));
  const bool lo = lane < 8, roped = lane < 16;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    // rope_pair(x, y, c, s): round_bf16(x c - y s), round_bf16(x s + y c), per row
    const float2 x = lo ? n[j] : o[j], y = lo ? o[j] : n[j];
    const float2 c = make_float2(ra.c[j], rb.c[j]), sn = make_float2(ra.s[j], rb.s[j]);
    const float2 rx = qk_round2_bf16(qk_sub2(qk_mul2(x, c), qk_mul2(y, sn)));
    const float2 ry = qk_round2_bf16(qk_add2(qk_mul2(x, sn), qk_mul2(y, c)));
    out.a[j] = roped ? (lo ? rx.x : ry.x) : n[j].x;
    out.b[j] = roped ? (lo ? rx.y : ry.y) : n[j].y;
  }
  return out;
}
// store_q4 of two rows ma, mb of the Q image (the same operations per row).
__device__ __noinline__ void store_q4x2(uint8_t *img, int ma, int mb, int lane, const RowN2 nr) {
  float am_a = fmaxf(fmaxf(fabsf(nr.a[0]), fabsf(nr.a[1])), fmaxf(fabsf(nr.a[2]), fabsf(nr.a[3])));
  float am_b = fmaxf(fmaxf(fabsf(nr.b[0]), fabsf(nr.b[1])), fmaxf(fabsf(nr.b[2]), fabsf(nr.b[3])));
  {
    const float xa = __shfl_xor_sync(kFull, am_a, 1), xb = __shfl_xor_sync(kFull, am_b, 1);
    am_a = fmaxf(am_a, xa);
    am_b = fmaxf(am_b, xb);
  }
  {
    const float xa = __shfl_xor_sync(kFull, am_a, 2), xb = __shfl_xor_sync(kFull, am_b, 2);
    am_a = fmaxf(am_a, xa);
    am_b = fmaxf(am_b, xb);
  }
  const uint32_t sfa = compact_scale_bf16(am_a), sfb = compact_scale_bf16(am_b);
  const float sca = m3idx::e4m3_to_f32(sfa), scb = m3idx::e4m3_to_f32(sfb);
  uint32_t ca[4], cb[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    ca[j] = compact_code_sf(nr.a[j], sca, sfa);
    cb[j] = compact_code_sf(nr.b[j], scb, sfb);
  }
  const uint16_t pka = uint16_t(lnum_e2m1_pack(uint8_t(ca[0]), uint8_t(ca[1]))) |
                       uint16_t(uint16_t(lnum_e2m1_pack(uint8_t(ca[2]), uint8_t(ca[3]))) << 8);
  const uint16_t pkb = uint16_t(lnum_e2m1_pack(uint8_t(cb[0]), uint8_t(cb[1]))) |
                       uint16_t(uint16_t(lnum_e2m1_pack(uint8_t(cb[2]), uint8_t(cb[3]))) << 8);
  const uint32_t col = uint32_t(lane >> 3) * kOpLbo + 2u * uint32_t(lane & 7);
  *reinterpret_cast<uint16_t *>(img + col + uint32_t(ma >> 3) * kOpSbo + uint32_t(ma & 7) * 16u) =
      pka;
  *reinterpret_cast<uint16_t *>(img + col + uint32_t(mb >> 3) * kOpSbo + uint32_t(mb & 7) * 16u) =
      pkb;
  if ((lane & 3) == 0) {
    img[kQImgScaleOff + uint32_t(ma) * 8u + uint32_t(lane >> 2)] = uint8_t(sfa);
    img[kQImgScaleOff + uint32_t(mb) * 8u + uint32_t(lane >> 2)] = uint8_t(sfb);
  }
}

// One consumer warp (6 or 7) of a CTA with a Q-tile PROJ unit, before it enters the unit (no role
// in its main loop), or of a CTA without a PROJ unit, before its QKFIN items: the rows' out-of-line
// code run once with no effect outside the CTA's shared memory, so that the CTA's QKFIN items run
// their rows on warm instruction lines: the code the call's items run. part 0 (warp 6): head_row4x2
// first (the Q rows of every Q item, pair or single), then head_row4 (the K rows' code;
// ns = kSplitRowMax: every split add); part 1 (warp 7): store_q4x2 (the Q image rows of every Q
// item) -- the two halves fetched in parallel. Operands: one word of the window (any value; read so
// that the call is not specialized on constants); stores: the qk rows (two 256-B rows; warp 6 only)
// and the Q image rows (warp 7 only) into the window (generic stores into shared memory, values
// discarded), never global memory. The window is the unit engine's staging window [70,656, 87,040),
// which PROJ does not use; its users in turn: the entry's NORM dry pass, the NORM items' pass-1
// stash (indexer_batch_norm.cuh kNormStashOff; done before the NORM items' closing barrier, which
// precedes this call), this call ([70,656, 80,384)) and TOPK's select words (after many CTA
// barriers). All of them write it with generic stores; no bulk copy and no MMA operand covers it
// (TOPK's bulk copies land in [0, 64 KiB) and in the ring region), and the writers' proxy fence
// below is their uniform rule.
constexpr uint32_t kQRowDryOff = m3idxtc::unit_geom::kStagingOff; // Q image [9,216 B]
constexpr uint32_t kQRowDryQkOff = kQRowDryOff + kQImageBytes;    // qk rows [2 x 256 B]
static_assert(kQRowDryQkOff + 2u * kIdxDim * 2u <= m3idxtc::unit_geom::kScratchEnd &&
                  kQRowDryOff % 16u == 0u,
              "the dry rows' stores lie in the staging window");
__device__ __forceinline__ void qkfin_rows_dry(uint8_t *dyn, int part, int lane,
                                               bool k_rows = true) {
  uint8_t *const win = dyn + kQRowDryOff;
  const float x = *reinterpret_cast<volatile const float *>(win + 4u * uint32_t(lane));
  if (part == 0) {
    RowRope rp;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      rp.c[j] = rp.s[j] = x;
    __nv_bfloat16 *const qk_dry = reinterpret_cast<__nv_bfloat16 *>(dyn + kQRowDryQkOff);
    {
      // the Q items' two-row code first (their rows gate the requests' SCORE; every Q item, pair or
      // single, runs it), then the K rows' head_row4
      SplitRowQ2 sp2;
#pragma unroll
      for (int k = 0; k < policy::kProjSplits; ++k)
        sp2.a[k] = sp2.b[k] = make_float4(x, x, x, x);
      head_row4x2(sp2, x, Gamma4{{x, x, x, x}}, rp, rp, qk_dry, qk_dry + kIdxDim, lane);
    }
    // the K rows' code only on a CTA that runs K items (k_rows): a Q-tile
    // CTA runs none (the call's <= 32 K items take the early slots), so its warp 6 reaches the PROJ
    // unit's accumulator wait sooner
    if (k_rows) {
      SplitRow sp;
#pragma unroll
      for (int k = 0; k < kSplitRowMax; ++k)
        sp.v[k] = make_float4(x, x, x, x);
      head_row4(sp, kSplitRowMax, x, Gamma4{{x, x, x, x}}, rp, qk_dry, lane);
    }
  } else {
    // every Q item's two-row coding (store_q4 runs in no item)
    store_q4x2(win, 0, 1, lane, RowN2{{x, x, x, x}, {x, x, x, x}});
  }
  m3idx::fence_proxy_async(); // the writers' uniform rule (no async-proxy access of the window
                              // follows)
}

// QKFIN groups: kG groups of the eight consumer warps run items side by side (kG = 2: warps 0..3
// and 4..7, two tokens per warp, named barriers 3 / 4 of 128 threads; kG = 1: the whole consumer
// set, one token per warp, barrier 1), so the stamp wait, the split loads and the ticket of one
// group's item overlap the other's.
template <int kG> struct QkGroup {
  static_assert(kG == 1 || kG == 2, "one or two QKFIN groups");
  static constexpr int kWarps = kConsumerWarps / kG; // warps per group
  static constexpr int kThreads = kConsumerThreads / kG;
  static constexpr int kTpw = kTokensPerRequest / kWarps; // tokens per warp
  static_assert(kWarps * kTpw == kTokensPerRequest && kWarps >= LNUM_POOL_NC,
                "a group covers the request's tokens and the block compression");
  __device__ __forceinline__ static void sync(int g) {
    if constexpr (kG == 1)
      m3idx::consumer_sync();
    else
      m3idx::named_sync(3 + g, kThreads);
  }
};

// One QKFIN group (group g): item (b, h); local warp wl takes the tokens wl + kWarps k, lane l
// the dims 4 l .. 4 l + 3 of each (head_row4), every partial of the warp's tokens in flight at
// once behind the stamp acquire.
// A pair item (nh = 2, Q heads h and h + 1): both heads' stamps, every partial of both heads in
// flight at once, then the heads one after the other with the same arithmetic as two items, and
// one arrival of 2 on the request's Q ticket.
template <int kG, int kS, int kNH = 2>
__device__ __forceinline__ void qkfin_item(const QkfinArgs &a, const BatchShape &s, int b, int h,
                                           int nh, int g, int tid) {
  using G = QkGroup<kG>;
  const int lane = tid & 31, wl = (tid >> 5) % G::kWarps, gtid = tid % G::kThreads;
  const bool is_k = h == kIdxHeads; // (nh == 1)
  const int pass = (kTokensPerRequest * b) / kTcPassTokens;
  const int past = s.past[b];
  // the K head's completed block: its block-table word (written before the call) in flight across
  // the stamp wait
  const bool completes = is_k && lnum_pool_completes_block(past, kTokensPerRequest);
  const int blk = lnum_pool_completed_block(past);
  const int entry =
      completes && wl < LNUM_POOL_NC
          ? __ldcg(a.block_tables + int64_t(s.rid[b]) * a.table_pitch + m3batch::page_entry(blk))
          : 0;
  // the row's gamma and RoPE words (layer weights and the position table: written by earlier
  // launches, so they are loaded before the item's stamp acquire, in flight across the wait)
  float gv[4];
  {
    const uint2 gw = __ldcg(reinterpret_cast<const uint2 *>(is_k ? a.k_gamma : a.q_gamma) + lane);
    gv[0] = m3idx::bf16_lo(gw.x);
    gv[1] = m3idx::bf16_hi(gw.x);
    gv[2] = m3idx::bf16_lo(gw.y);
    gv[3] = m3idx::bf16_hi(gw.y);
  }
  RowRope rp[G::kTpw];
#pragma unroll
  for (int k = 0; k < G::kTpw; ++k) {
#pragma unroll
    for (int j = 0; j < 4; ++j)
      rp[k].c[j] = rp[k].s[j] = 0.f;
    if (lane < 16) {
      const float *row = a.rope + size_t(past + wl + G::kWarps * k) * kRopeCols + 4 * (lane & 7);
      const float4 c4 = __ldcg(reinterpret_cast<const float4 *>(row));
      const float4 s4 = __ldcg(reinterpret_cast<const float4 *>(row + 32));
      rp[k].c[0] = c4.x;
      rp[k].c[1] = c4.y;
      rp[k].c[2] = c4.z;
      rp[k].c[3] = c4.w;
      rp[k].s[0] = s4.x;
      rp[k].s[1] = s4.y;
      rp[k].s[2] = s4.z;
      rp[k].s[3] = s4.w;
    }
  }
  // the completed block's rows of earlier calls and the pooling query (a layer weight, written by
  // earlier launches) on the compress warps, in flight across the wait
  float kold[LNUM_POOL_WT][4];
  float cq[4];
  if (completes && wl < LNUM_POOL_NC) {
    compress_preload(a, s.rid[b], blk, past, lane, wl, kold);
    compress_query_load(a, lane, cq);
  }
  unsigned short *krow =
      reinterpret_cast<unsigned short *>(a.kstage) + size_t(g) * kTokensPerRequest * kIdxDim;
  // every split's partial of (tile h + hh, pass), hh < nh, is stored: the tile's split ticket
  // holds S_h, the tile's split count (relaxed polls, then the acquire fence of the splits' release
  // arrivals; one thread, then the barrier)
  if (gtid == 0) {
    // both tiles' tickets of a pair item in one round trip per poll (a single item polls its one
    // ticket twice); each poll waits for its relaxed reads (one round trip per poll), then a 32-ns
    // back-off before the next: the call's item leaders poll the split tickets' L2 lines, which the
    // PROJ units' arrivals update
    const uint32_t *w0 = a.ticket_tp + size_t(h) * kTcMaxPasses + pass;
    const uint32_t *w1 = nh > 1 ? w0 + kTcMaxPasses : w0;
#pragma unroll 1
    for (;;) {
      const uint32_t v0 = m3idx::ld_relaxed_gpu(w0);
      const uint32_t v1 = m3idx::ld_relaxed_gpu(w1);
      if (v0 == uint32_t(kS) && v1 == uint32_t(kS))
        break;
      __nanosleep(32);
    }
    m3idx::fence_acquire_gpu();
    // the call's protocol word of every (tile, pass) of the item, stored by exactly one
    // item per (tile, pass): the item of the pass's first request (every request of a pass has an
    // item of each head, single or in a pair, and of the K head), behind its acquire of the count
    if (b == kTcPassTokens / kTokensPerRequest * pass) {
      const size_t k0 = size_t(h) * kTcMaxPasses + pass;
      // relaxed: no reader within the call (checked after it)
      m3idx::st_relaxed_gpu(a.stamp_tp + k0, a.epoch);
      if (nh > 1)
        m3idx::st_relaxed_gpu(a.stamp_tp + k0 + kTcMaxPasses, a.epoch);
    }
  }
  G::sync(g);
  // the partials of the warp's tokens (of both heads of a pair), all in flight at once
  float4 sp[kNH][G::kTpw][kS];
#pragma unroll
  for (int hh = 0; hh < kNH; ++hh)
#pragma unroll
    for (int k = 0; k < G::kTpw; ++k) {
      const int token = kTokensPerRequest * b + wl + G::kWarps * k;
#pragma unroll
      for (int sx = 0; sx < kS; ++sx)
        sp[hh][k][sx] = hh < nh
                            ? __ldcg(reinterpret_cast<const float4 *>(
                                         a.part + (size_t(sx) * kNCap + size_t(token)) * kIdxRows +
                                         size_t(h + hh) * kIdxDim) +
                                     lane)
                            : make_float4(0.f, 0.f, 0.f, 0.f);
    }
  const float eps = is_k ? a.k_eps : a.q_eps;
  // the item's output rows (read once from the CTA's phase arguments, not per loop step)
  __nv_bfloat16 *const qk_b = a.qk + size_t(kTokensPerRequest * b) * kIdxRows + h * kIdxDim;
  uint8_t *const img_b = a.q_images + size_t(b) * kQImageBytes;
  bool rows_done = false;
  if constexpr (G::kTpw == 2 && kNH == 2 && kS == policy::kProjSplits) {
    // a pair item (nh = 2, B >= 18: four rows per warp): per head hh the warp's two tokens wl and
    // wl + kWarps in one call of the two-row code (head_row4x2 / store_q4x2: each row the same
    // operations as head_row4 / store_q4). A single Q item (nh = 1: every Q item of a B = 17 call,
    // request lpt[0]'s sixteen of a pair call) runs its warp's two tokens through the same two-row
    // code once: the same rows, the same operations per row, so the same bits as the one-row loop
    // below. The K items (kNH = 1 instantiation) keep the loop.
    rows_done = !is_k;
#pragma unroll 1
    for (int hh = 0; hh < (rows_done ? nh : 0); ++hh) {
      SplitRowQ2 sp2;
#pragma unroll
      for (int sx = 0; sx < kS; ++sx) {
        sp2.a[sx] = hh != 0 ? sp[kNH - 1][0][sx] : sp[0][0][sx];
        sp2.b[sx] = hh != 0 ? sp[kNH - 1][1][sx] : sp[0][1][sx];
      }
      const int ta = wl, tb = wl + G::kWarps;
      const RowN2 nr2 = head_row4x2(sp2, eps, Gamma4{{gv[0], gv[1], gv[2], gv[3]}}, rp[0], rp[1],
                                    qk_b + size_t(ta) * kIdxRows + hh * kIdxDim,
                                    qk_b + size_t(tb) * kIdxRows + hh * kIdxDim, lane);
      store_q4x2(img_b, ta * kIdxHeads + h + hh, tb * kIdxHeads + h + hh, lane, nr2);
    }
  }
  if (!rows_done) {
    // one rolled loop over the heads and the warp's tokens (the item's code is fetched cold once
    // per CTA)
#pragma unroll 1
    for (int hk = 0; hk < nh * G::kTpw; ++hk) {
      const int hh = hk / G::kTpw, k = hk % G::kTpw;
      const int t = wl + G::kWarps * k, token = kTokensPerRequest * b + t;
      const bool k1 = G::kTpw > 1 && k != 0;
      static_assert(kS <= kSplitRowMax, "the row's splits fit the argument");
      SplitRow spk;
#pragma unroll
      for (int sx = 0; sx < kSplitRowMax; ++sx)
        spk.v[sx] = sx >= kS ? make_float4(0.f, 0.f, 0.f, 0.f)
                    : (kNH > 1 && hh != 0)
                        ? (k1 ? sp[kNH - 1][G::kTpw - 1][sx < kS ? sx : 0]
                              : sp[kNH - 1][0][sx < kS ? sx : 0])
                        : (k1 ? sp[0][G::kTpw - 1][sx < kS ? sx : 0] : sp[0][0][sx < kS ? sx : 0]);
      const RowRope rpk = k1 ? rp[G::kTpw - 1] : rp[0];
      const RowN nr = head_row4(spk, kS, eps, Gamma4{{gv[0], gv[1], gv[2], gv[3]}}, rpk,
                                qk_b + size_t(t) * kIdxRows + hh * kIdxDim, lane);
      const float (&n)[4] = nr.n;
      if (!is_k) {
        store_q4(img_b, t * kIdxHeads + h + hh, lane, nr);
      } else {
        __nv_bfloat16 *trow =
            a.idx_tail +
            (size_t(s.rid[b]) * LNUM_POOL_RING + size_t(lnum_pool_ring_slot(past + t))) * kIdxDim;
        const uint2 kw = make_uint2(uint32_t(m3idx::f32_to_bf16_bits(n[0])) |
                                        (uint32_t(m3idx::f32_to_bf16_bits(n[1])) << 16),
                                    uint32_t(m3idx::f32_to_bf16_bits(n[2])) |
                                        (uint32_t(m3idx::f32_to_bf16_bits(n[3])) << 16));
        *reinterpret_cast<uint2 *>(trow + 4 * lane) = kw;
        // the same BF16 row into the group's stage for the block compression
        if (completes)
          *reinterpret_cast<uint2 *>(krow + size_t(t) * kIdxDim + 4 * lane) = kw;
      }
    }
  }
  if (is_k) {
    // the item's staged rows are stored before the group's warps 0..3 read them
    G::sync(g);
    if (completes && wl < LNUM_POOL_NC)
      compress_block(a, blk, entry, past, krow, lane, wl, kold, cq);
  }
  // the item's Q image rows and the completed block's index keys (generic global stores), which the
  // SCORE and fused loaders' bulk copies read behind the Q ticket and the K stamp: every writing
  // thread's own fence.proxy.async.global before the group's barrier that precedes the release (the
  // loaders' fences after their acquires stay); only in an item that writes such words -- a Q item,
  // or a K item that completes a block (a K item without one writes only its qk and ring rows,
  // which every reader reads by __ldcg)
  if (!is_k || completes)
    asm volatile("fence.proxy.async.global;" ::: "memory");
  // the item's rows are stored: the request's Q ticket or K stamp (one thread of the group's last
  // warp, after the group's barrier, in parallel with the group leader's next item)
  G::sync(g);
  if (gtid == G::kThreads - 32) {
    if (is_k) {
      m3idx::st_release_gpu(a.stamp_k + b, a.epoch);
    } else {
      // a reduction (no returned value: the arriving thread, and with it the CTA's barrier ahead of
      // SCORE, does not wait for the round trip); the call's protocol word stamp_q[b], which no
      // thread of the call reads (the loaders poll the ticket), is stored by the call's last CTA at
      // its exit, beside the ticket's reset (indexer_batch_body.cuh)
      m3idx::red_release_gpu_add(a.ticket_q + b, uint32_t(nh));
    }
  }
}

// The static item of group g of CTA cta in a call whose items fit one round of the groups
// (items <= kG kGrid; every call of this segment).
// - Single items (B = 17 in this segment) and pair items (B >= 18; request lpt[0]'s Q heads as
//   sixteen single items) with per-pass PROJ units (every call of this segment):
//   the slots are ordered by the time their CTA is free for QKFIN: first the early CTAs -- the
//   CTAs without a PROJ unit (cta >= free0), then the CTAs of the K tile's 4-page units (rank c <
//   n_early) -- group 0 of each, then group 1 of each (slot q = g n_early + c); then both groups of
//   the CTAs of the Q tiles' 7-page units (q = kG n_early + kG (c - n_early) + g). Slot q < B runs
//   the K item of request lpt[q] (its block compression gates the request's SCORE unit of the
//   completed block; on a CTA of a 7-page Q unit it would start only when that unit is consumed),
//   slot B + j the j-th Q item in (request, head or head pair) order (qkfin_item_of numbers the
//   items in exactly this order, so slot q runs item q); the slots past the call's items are idle.
// - Other shapes (not per-pass PROJ units): group g of the CTA of rank c = (cta - free0) mod kGrid
//   (the CTAs without a PROJ unit first) runs item kG c + g, the item the claims would give it.
// c is a bijection of the CTAs onto 0 .. kGrid - 1 and q of the (CTA, group) slots onto 0 .. kG
// kGrid - 1, so every item has exactly one slot and no claim is taken (none could succeed). Every
// call of this segment has S = kProjSplits (N 136..256; static_assert below and in qkfin_items_g),
// so the PROJ unit geometry and the item decode takes shifts and masks only: the mapping runs once
// per item group, cold, on the chain to SCORE, where a run-time integer division would add a
// multi-instruction routine.
static_assert(policy::proj_splits(m3batch::seg::ThisRange::kNMin) == policy::kProjSplits &&
                  policy::proj_splits(m3batch::seg::ThisRange::kNMax) == policy::kProjSplits,
              "every call of this segment takes S = kProjSplits");
static_assert(kProjHeads - 1 == 16 && kIdxHeads / 2 == 8,
              "a request's Q items per K item: 16 single or 8 pair items (power-of-two divisors)");
template <int kG>
__device__ __forceinline__ int qkfin_static_item(const BatchShape &s, int cta, int g, int free0,
                                                 int items) {
  constexpr int splits = policy::kProjSplits;
  int c; // the CTA's rank in the free-time order
  int n_early;
  if (proj_per_pass(s.n_tokens, splits) && free0 == proj_call_units(s.n_tokens, splits)) {
    constexpr int pu = proj_pass_units(splits), qu = (kTcTiles - 1) * splits;
    const int passes = proj_passes(s.n_tokens), n_a = kGrid - free0;
    n_early = n_a + policy::kProjSplitsK * passes;
    if (cta >= free0) {
      c = cta - free0;
    } else {
      const int pass = cta / pu, v = cta % pu;
      c = v >= qu ? n_a + pass * policy::kProjSplitsK + (v - qu) : n_early + pass * qu + v;
    }
  } else {
    c = (cta + kGrid - free0) % kGrid; // the CTAs without a PROJ unit first
    n_early = 0;
  }
  if (n_early == 0) {
    // the item order of the claims, rank by rank
    const int i = kG * c + g;
    return i < items ? i : items;
  }
  // items are numbered in the slots' order (qkfin_item_of: the K items first, then the
  // Q items in (request, head or head pair) order), so slot q runs item q
  const int q = c < n_early ? g * n_early + c : kG * n_early + kG * (c - n_early) + g;
  return q < items ? q : items;
}

// Item i of the call: i < B the K item of request lpt[i]; then the Q items in (request,
// head) order -- single items (B = 17: 16 per request), or in a call of pair items the sixteen
// single items of request lpt[0] (the request SCORE takes first: the most units, whose Q ticket
// gates the most SCORE units) followed by eight pair items per request lpt[1 ..]. 17 B items
// (single) or B + 16 + 8 (B - 1) = 9 B + 8 (pairs): one round of the 2 kGrid groups for every B of
// the segment (static_assert below).
struct QkfinItem {
  int rq, h, nh; // LPT position, first head (kIdxHeads: the K head), heads
};
__device__ __forceinline__ QkfinItem qkfin_item_of(int item, int B, bool pairs) {
  if (item < B)
    return QkfinItem{item, kIdxHeads, 1};
  const int j = item - B;
  if (!pairs)
    return QkfinItem{j >> 4, j & 15, 1};
  if (j < kIdxHeads)
    return QkfinItem{0, j, 1};
  const int jj = j - kIdxHeads;
  return QkfinItem{1 + (jj >> 3), 2 * (jj & 7), 2};
}
__host__ __device__ constexpr int qkfin_call_items(int B, bool pairs) {
  return pairs ? B + kIdxHeads + (kIdxHeads / 2) * (B - 1) : kProjHeads * B;
}
__host__ __device__ constexpr bool qkfin_items_one_round() {
  for (int B = m3batch::seg::ThisRange::kBMin; B <= m3batch::seg::ThisRange::kBMax; ++B)
    if (qkfin_call_items(B, policy::qkfin_pairs(B, 2)) > 2 * kGrid)
      return false;
  return true;
}
static_assert(qkfin_items_one_round(), "every call of the segment: one round of the item groups");

// All 256 consumer threads: the call's QKFIN items (qkfin_item_of: the K items of the requests in
// LPT order first -- a block compression is the longest item, and its stamp_k gates the request's
// unit of the completed block -- then the Q items in LPT request order, the order SCORE takes their
// units, so the Q tickets complete in that order); run by kG groups. A call whose items fit one
// round of the groups (every call of this segment) runs every item statically (qkfin_static_item);
// otherwise the CTAs without a PROJ unit (cta >= free0) start with the static items i = kG (cta -
// free0) + g < U = min(kG (kGrid - free0), items) and every group then claims items U + claim until
// the table is empty; the groups rejoin at the end.
template <int kG>
__device__ __forceinline__ void qkfin_items_g(const QkfinArgs &a, const BatchShape &s, int cta,
                                              int free0, int tid) {
  using G = QkGroup<kG>;
  __shared__ int s_item[2];
  const int g = tid / G::kThreads, gtid = tid % G::kThreads;
  // pair items (policy::qkfin_pairs): the K heads, then request lpt[0]'s single Q heads and the
  // other requests' Q head pairs (qkfin_item_of)
  const bool pairs = policy::qkfin_pairs(s.n_requests, kG);
  const int items = qkfin_call_items(s.n_requests, pairs);
  // one round of the groups (items <= kG kGrid): every item is static (qkfin_static_item) and no
  // claim is taken (none could succeed after it)
  const bool one_round = items <= kG * kGrid;
  const int base = one_round ? items : imin(kG * (kGrid - free0), items);
  int item = one_round ? qkfin_static_item<kG>(s, cta, g, free0, items)
             : (cta >= free0 && kG * (cta - free0) + g < base) ? kG * (cta - free0) + g
                                                               : -1;
  if (item < 0) {
    if (gtid == 0)
      s_item[g] = base + int(atomicAdd(a.claim, 1u));
    G::sync(g);
    item = s_item[g];
  }
#pragma unroll 1
  while (item < items) {
    const QkfinItem it = qkfin_item_of(item, s.n_requests, pairs);
    const int ib = s.lpt[it.rq], ih = it.h, nh = it.nh;
    // S = kProjSplits for the Q tiles of every call of this segment (N >= 136, two passes: per-pass
    // units), kProjSplitsK for its K tile
    static_assert(policy::proj_splits(m3batch::seg::ThisRange::kNMin) == policy::kProjSplits &&
                      policy::proj_splits(m3batch::seg::ThisRange::kNMax) == policy::kProjSplits &&
                      proj_per_pass(m3batch::seg::ThisRange::kNMin, policy::kProjSplits) &&
                      proj_per_pass(m3batch::seg::ThisRange::kNMax, policy::kProjSplits),
                  "every call of this segment: per-pass PROJ units, Q tiles in kProjSplits");
    if (ih == kIdxHeads)
      qkfin_item<kG, policy::kProjSplitsK, 1>(a, s, ib, ih, nh, g, tid);
    else
      qkfin_item<kG, policy::kProjSplits>(a, s, ib, ih, nh, g, tid);
    if (one_round)
      break;
    if (gtid == 0) {
      s_item[g] = base + int(atomicAdd(a.claim, 1u));
    }
    G::sync(g);
    item = s_item[g];
  }
  // the K items' generic stores of the BF16 rows into the stage at kstage (op scratch
  // [0, 4,096)) are ordered before the async proxy's later writes of the same bytes (a compact TOPK
  // unit's row copy, behind the barrier below and the TOPK claim's barriers): every thread's proxy
  // fence before the groups' closing barrier
  m3idx::fence_proxy_async();
  m3idx::consumer_sync();
}
__device__ __forceinline__ void qkfin_items(const QkfinArgs &a, const BatchShape &s, int cta,
                                            int free0, int tid) {
  // every call of this segment has B >= kQkfinGroupsMinB (the entry traps on any other
  // request count): only the two-group form is built
  if constexpr (policy::kQkfinGroupsMinB <= m3batch::seg::ThisRange::kBMin) {
    qkfin_items_g<2>(a, s, cta, free0, tid);
  } else if (s.n_requests >= policy::kQkfinGroupsMinB) {
    qkfin_items_g<2>(a, s, cta, free0, tid);
  } else {
    qkfin_items_g<1>(a, s, cta, free0, tid);
  }
}

} // namespace qkfin
} // namespace m3idxb
