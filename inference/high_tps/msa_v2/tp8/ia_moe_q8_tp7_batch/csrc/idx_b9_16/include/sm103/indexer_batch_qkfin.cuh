#pragma once
// QKFIN of the rank-0 multi-request index kernel. Item (request b, group j), 9 x B items per call
// (qkfin_groups): groups 0..7 are the Q head pairs (2 j, 2 j + 1), group 8 is the K head (h = 16).
// Once every PROJ split of the group's (tile h, pass 8 b / 128) pairs is stored (split ticket_tp at
// S, or stamp_tp = epoch after the last split reset the ticket; qkfin_group), the item adds, for
// each of its heads h, the request's eight rows over the splits in split order (FP32 from +0) into
// the BF16 index projection, and then
//   h < 16 (index Q head h): Gemma RMSNorm (q_gamma) and RoPE of each token's row, NVFP4 coded
//     into the request's Q image (row 16 t + h of the SCORE A operand, as in the single-request
//     stack);
//   h = 16 (the K head): Gemma RMSNorm (k_gamma) and RoPE, the BF16 row into the request's raw-key
//     ring (slot (past + t) mod 32), and when the step completes block past / 16, that block's
//     compressed index keys (softmax-pooled centroids of its four 4-token windows, NVFP4) at its
//     page slot.
// One consumer warp per token. The arithmetic is that of the single-request stack (qkfin_head and
// idx_compress_block, ia_moe_q8_tp7/csrc/include/sm103/indexer_ia_idx_ops.cuh); only the
// addressing is per request (ring row by request id, index keys by block table, positions
// past + t).
// Readiness: each Q pair group of a request adds two (its two heads) to the request's Q ticket in
// one atom.add.release by thread kQkfinArriver; the arrival that brings it to 16 (the eighth pair)
// sets stamp_q[b] = epoch and resets the ticket. The K group sets stamp_k[b] = epoch (st.release)
// after the ring rows and the completed block are stored.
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
  const uint32_t *stamp_tp;  // [kTcTiles][kTcMaxPasses]
  const uint32_t *ticket_tp; // [kTcTiles][kTcMaxPasses] PROJ split arrivals (read only here)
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
  uint32_t *ticket_q;          // [kMaxB] Q heads of the call, reset by the sixteenth
  uint32_t *stamp_q, *stamp_k; // [kMaxB]
  uint32_t epoch;
};

// NVFP4 group-16 codec of a BF16-valued row (the single-request stack's codec): scale byte
// E4M3(RN(amax x RN(1/6))), E2M1 codes by exact midpoint comparison, codes 0 under a zero scale.
__device__ __forceinline__ uint32_t compact_code_bf16(float v, float scale) {
  const float m = fabsf(v);
  const uint32_t code = uint32_t(m > 0.25f * scale) + uint32_t(m >= 0.75f * scale) +
                        uint32_t(m > 1.25f * scale) + uint32_t(m >= 1.75f * scale) +
                        uint32_t(m > 2.5f * scale) + uint32_t(m >= 3.5f * scale) +
                        uint32_t(m > 5.0f * scale);
  return code | ((__float_as_uint(v) >> 28) & 8u);
}
__device__ __forceinline__ uint32_t compact_scale_bf16(float amax) {
  return m3idx::e4m3_from_f32(__fmul_rn(amax, 0x1.555556p-3f));
}

// The compression's logit recovery when a window's FP32 logit is not finite (compress_block's FP64
// path, the same arithmetic and order), out of line: it is rarely run, and its code stays out of
// the cold-fetched run of the K group's common path (qkfin_k_tail -> compress_block). Its operands
// and result by value (registers): no array of the caller has its address taken, so the common path
// keeps them in registers (no local-memory copy before the rare call).
static_assert(LNUM_POOL_WT == 4, "four window rows: k as four float4, the logits as one float4");
} // namespace qkfin
// Cold code at the end of the kernel's text: the toolchain lays out the out-of-line functions in
// mangled-name order, and namespace zzcold sorts after every function of a split call (only
// ztraced follows). A property of the CUDA 13.4 code layout; see namespace ztraced
// (indexer_batch_body.cuh) for what a rename or a compiler change needs.
namespace zzcold {
using namespace qkfin;
__device__ __noinline__ float4 compress_recover_logits(const float4 k0, const float4 k1,
                                                       const float4 k2, const float4 k3,
                                                       const float4 uv) {
  const float k[LNUM_POOL_WT][4] = {{k0.x, k0.y, k0.z, k0.w},
                                    {k1.x, k1.y, k1.z, k1.w},
                                    {k2.x, k2.y, k2.z, k2.w},
                                    {k3.x, k3.y, k3.z, k3.w}};
  const float u[4] = {uv.x, uv.y, uv.z, uv.w};
  float t[LNUM_POOL_WT];
  double centered[LNUM_POOL_WT];
#pragma unroll
  for (int j = 0; j < LNUM_POOL_WT; ++j) {
    double sum = 0.0;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      sum = __dadd_rn(sum, __dmul_rn(double(k[j][i]), double(u[i])));
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
      sum = __dadd_rn(sum, __shfl_xor_sync(qkfin::kFull, sum, offset));
    centered[j] = __dmul_rn(sum, double(lnum_sm_scale()));
  }
  double maximum = centered[0];
#pragma unroll
  for (int j = 1; j < LNUM_POOL_WT; ++j)
    maximum = centered[j] > maximum ? centered[j] : maximum;
#pragma unroll
  for (int j = 0; j < LNUM_POOL_WT; ++j)
    t[j] = __double2float_rn(__dsub_rn(centered[j], maximum));
  return make_float4(t[0], t[1], t[2], t[3]);
}
} // namespace zzcold
namespace qkfin {
using zzcold::compress_recover_logits;

// A block-completing K group's staged inputs of the compression, in the op scratch (free while the
// CTA runs its QKFIN group: its PROJ unit's B stages / its NORM rows are consumed, SCORE and TOPK
// start behind the group; every accessing thread fences the async proxy before the group's closing
// barrier, ahead of SCORE's bulk copies into these bytes): the block's 16 BF16 ring rows (row q =
// position 16 blk + q), the compression query and the block's page-table entry.
constexpr uint32_t kKStageOff = 0;
constexpr uint32_t kKStageRowBytes = uint32_t(kIdxDim) * 2u;                                // 256
constexpr uint32_t kKStageQueryOff = kKStageOff + uint32_t(kBlockTokens) * kKStageRowBytes; // 4096
constexpr uint32_t kKStagePageOff = kKStageQueryOff + kKStageRowBytes;                      // 4352
constexpr uint32_t kKStageEnd = kKStagePageOff + 16u;
static_assert(kKStageEnd <= m3idxtc::unit_geom::kPromoteBarOff && kKStageOff % 16u == 0 &&
                  kKStageQueryOff % 16u == 0 && kKStagePageOff % 16u == 0,
              "the staged block lies in the op scratch, below the unit barriers and the Phases");

// Warps 0..3 (centroid r = warp): the compressed keys of block blk of request rid from its 16 ring
// rows (positions 16 blk ..; read from the group's staged copy at kst, see below), stored at the
// block's page slot. Out of line, so that one copy of its code serves every K group and the
// warm-up. dry (the warm-up in qkfin_items, one warp of the first
// CTA without a PROJ unit): the same instructions on zeros - no load, no store, no barrier - so
// that the code's lines enter L2 before the K groups (B CTAs, the only ones running it) fetch them;
// nothing it computes leaves the warp.
__device__ __noinline__ void compress_block(const QkfinArgs &a, int rid, int blk, int lane,
                                            int warp, bool dry, uint32_t kst) {
  const int r = warp;
  // the block's page-table entry, its ring rows and the compression query from the group's staged
  // copy in shared memory (kst, qkfin_group / qkfin_k_tail): the rows of earlier calls, the query
  // and the entry were loaded (ld.global.cg) before the group's wait for PROJ, this call's rows are
  // the group's own BF16 ring rows; the same bits the global rows hold (no load of global memory
  // here, so no L2 round trip on the K group's path before stamp_k)
  const int32_t page = dry ? 0 : int32_t(m3idx::lds_u32(kst + kKStagePageOff));
  float k[LNUM_POOL_WT][4];
#pragma unroll
  for (int j = 0; j < LNUM_POOL_WT; ++j) {
    const uint32_t row = kst + uint32_t(LNUM_POOL_WT * r + j) * kKStageRowBytes;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      k[j][i] =
          dry ? 0.f : __uint_as_float(m3idx::lds_u16(row + 2u * uint32_t(lane + 32 * i)) << 16);
  }
  float u[4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    u[i] = dry ? 0.f
               : __uint_as_float(
                     m3idx::lds_u16(kst + kKStageQueryOff + 2u * uint32_t(lane + 32 * i)) << 16);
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
  if (__any_sync(kFull, recover_logits)) { // rare (a non-finite logit): out of line
    const float4 tr = compress_recover_logits(make_float4(k[0][0], k[0][1], k[0][2], k[0][3]),
                                              make_float4(k[1][0], k[1][1], k[1][2], k[1][3]),
                                              make_float4(k[2][0], k[2][1], k[2][2], k[2][3]),
                                              make_float4(k[3][0], k[3][1], k[3][2], k[3][3]),
                                              make_float4(u[0], u[1], u[2], u[3]));
    t[0] = tr.x;
    t[1] = tr.y;
    t[2] = tr.z;
    t[3] = tr.w;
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
  const int64_t slot = m3batch::block_slot(page, blk);
  uint8_t *crow = a.pool_ki + size_t(m3batch::ki_row(slot, r)) * 64;
  uint8_t *srow = a.pool_ki_scales + size_t(m3batch::ki_row(slot, r)) * 8;
  // one copy of the group-16 codec for the four 32-dim steps (cold code at a call's start)
#pragma unroll 1
  for (int i = 0; i < 4; ++i) {
    const float ci = i == 0 ? c[0] : i == 1 ? c[1] : i == 2 ? c[2] : c[3];
    float amax = fabsf(ci);
#pragma unroll
    for (int d = 8; d >= 1; d >>= 1)
      amax = fmaxf(amax, __shfl_xor_sync(kFull, amax, d, 16));
    const uint8_t sf = uint8_t(compact_scale_bf16(amax));
    const float us = m3idx::e4m3_to_f32(sf);
    // code 0 under a zero scale as a mask (the same nibble as the select; no branch around the
    // compare chain)
    const uint32_t code = compact_code_bf16(ci, us) & (sf == 0u ? 0u : 0xfu);
    const uint32_t odd_code = __shfl_xor_sync(kFull, code, 1, 16);
    const int g = 2 * i + (lane >> 4);
    if ((lane & 1) == 0 && !dry)
      crow[g * 8 + ((lane & 15) >> 1)] = lnum_e2m1_pack(uint8_t(code), uint8_t(odd_code));
    if ((lane & 15) == 0 && !dry)
      srow[g] = sf;
  }
}

// QKFIN groups: request b's 17 heads in nine groups, groups 0..7 the Q head pairs (2 j, 2 j + 1),
// group 8 the K head. One consumer warp per token does every head of its group, so a pair costs
// about one item's latency and B <= 16 requests (<= 144 groups) run in one round on the grid.
constexpr int kQkfinGroups = kIdxHeads / 2 + 1;
static_assert(kIdxHeads % 2 == 0 && kIdxHeads + 1 == kProjHeads, "16 Q heads in pairs, one K head");
__host__ __device__ constexpr int qkfin_groups(int n_requests) { return kQkfinGroups * n_requests; }

// The Q groups' layout: lane l of a token's warp holds dims 4 l .. 4 l + 3 of a head (one 16-B load
// per split and head, the sum of squares' four inputs in the lane, a group-16 codec over four
// lanes). The arithmetic, its order and the stored bits are those of the whole-range root's
// lane-strided QKFIN item (csrc/idx/include/sm103/indexer_batch_qkfin.cuh: split sum, Gemma
// RMSNorm and RoPE, NVFP4 Q-image codec).

// One warp, token `token`: the split sums of heads h and h + 1 (split order, FP32 from +0), the
// BF16 projection rows stored (8 B per lane); v0 / v1 = the stored values of dims 4 lane + j.
__device__ __forceinline__ void split_sum_pair4(const QkfinArgs &a, int token, int h, int lane,
                                                float (&v0)[4], float (&v1)[4]) {
  constexpr int kSplits = policy::kProjSplits;
  float4 x[2][kSplits];
#pragma unroll
  for (int k = 0; k < 2; ++k)
#pragma unroll
    for (int sp = 0; sp < kSplits; ++sp)
      x[k][sp] = __ldcg(reinterpret_cast<const float4 *>(
                            a.part + (size_t(sp) * kNCap + size_t(token)) * kIdxRows +
                            size_t((h + k) * kIdxDim)) +
                        lane);
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
#pragma unroll
    for (int sp = 0; sp < kSplits; ++sp) {
      acc0 = __fadd_rn(acc0, x[k][sp].x);
      acc1 = __fadd_rn(acc1, x[k][sp].y);
      acc2 = __fadd_rn(acc2, x[k][sp].z);
      acc3 = __fadd_rn(acc3, x[k][sp].w);
    }
    const uint32_t q0 = __bfloat16_as_ushort(__float2bfloat16_rn(acc0));
    const uint32_t q1 = __bfloat16_as_ushort(__float2bfloat16_rn(acc1));
    const uint32_t q2 = __bfloat16_as_ushort(__float2bfloat16_rn(acc2));
    const uint32_t q3 = __bfloat16_as_ushort(__float2bfloat16_rn(acc3));
    *(reinterpret_cast<uint2 *>(a.qk + size_t(token) * kIdxRows + (h + k) * kIdxDim) + lane) =
        make_uint2(q0 | (q1 << 16), q2 | (q3 << 16));
    float (&v)[4] = k == 0 ? v0 : v1;
    v[0] = __uint_as_float(q0 << 16);
    v[1] = __uint_as_float(q1 << 16);
    v[2] = __uint_as_float(q2 << 16);
    v[3] = __uint_as_float(q3 << 16);
  }
}

// One warp, token `token`: the split sum of head h (the K head) in the Q groups' layout
// (lane: dims 4 lane + j; one 16-B load per split), the BF16 projection row stored (8 B per lane);
// v = the stored values.
__device__ __forceinline__ void split_sum_row4(const QkfinArgs &a, int token, int h, int lane,
                                               float (&v)[4]) {
  constexpr int kSplits = policy::kProjSplits;
  float4 x[kSplits];
#pragma unroll
  for (int sp = 0; sp < kSplits; ++sp)
    x[sp] =
        __ldcg(reinterpret_cast<const float4 *>(
                   a.part + (size_t(sp) * kNCap + size_t(token)) * kIdxRows + size_t(h * kIdxDim)) +
               lane);
  float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
#pragma unroll
  for (int sp = 0; sp < kSplits; ++sp) {
    acc0 = __fadd_rn(acc0, x[sp].x);
    acc1 = __fadd_rn(acc1, x[sp].y);
    acc2 = __fadd_rn(acc2, x[sp].z);
    acc3 = __fadd_rn(acc3, x[sp].w);
  }
  const uint32_t q0 = __bfloat16_as_ushort(__float2bfloat16_rn(acc0));
  const uint32_t q1 = __bfloat16_as_ushort(__float2bfloat16_rn(acc1));
  const uint32_t q2 = __bfloat16_as_ushort(__float2bfloat16_rn(acc2));
  const uint32_t q3 = __bfloat16_as_ushort(__float2bfloat16_rn(acc3));
  *(reinterpret_cast<uint2 *>(a.qk + size_t(token) * kIdxRows + h * kIdxDim) + lane) =
      make_uint2(q0 | (q1 << 16), q2 | (q3 << 16));
  v[0] = __uint_as_float(q0 << 16);
  v[1] = __uint_as_float(q1 << 16);
  v[2] = __uint_as_float(q2 << 16);
  v[3] = __uint_as_float(q3 << 16);
}

// One warp: the normalized, roped row (as the whole-range root's QKFIN item) in the Q groups'
// layout (lane: dims 4 lane + j; cs / sn: the rope pair of dim (4 lane + j) mod 32).
// torch_mean_sq_warp's lane sum is the lane's own four squares; RoPE pairs dim d < 32 (lane l < 8)
// with d + 32 (lane l + 8).
__device__ __forceinline__ void head_row4(const float (&v)[4], const float (&g)[4],
                                          const float (&cs)[4], const float (&sn)[4], float eps,
                                          int lane, float (&n)[4]) {
  float a4[4];
#pragma unroll
  for (int j = 0; j < 4; ++j)
    a4[j] = __fadd_rn(0.f, __fmul_rn(v[j], v[j]));
  const float val = __fadd_rn(__fadd_rn(__fadd_rn(a4[0], a4[1]), a4[2]), a4[3]);
  const float rs = m3idx::gemma_rs_mean(m3idx::torch_tree_mean<kIdxDim>(val, lane), eps);
#pragma unroll
  for (int j = 0; j < 4; ++j)
    n[j] = m3idx::gemma_apply(v[j], rs, g[j]);
  const bool lo = lane < 8, hi = lane >= 8 && lane < 16;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float pj = __shfl_xor_sync(kFull, n[j], 8);
    float ra, rb;
    m3idx::rope_pair(lo ? n[j] : pj, lo ? pj : n[j], cs[j], sn[j], ra, rb);
    n[j] = lo ? ra : hi ? rb : n[j];
  }
}

// One warp: row m = 16 t + h of request b's Q image (as the whole-range root's QKFIN item) in the Q
// groups' layout: lane l codes dims 4 l .. 4 l + 3 (bytes 2 (l mod 8), + 1 of K32 chunk l / 8),
// group 16 g = l / 4 over lanes 4 g .. 4 g + 3.
__device__ __forceinline__ void store_q_row4(const QkfinArgs &a, int b, int t, int h, int lane,
                                             const float (&n)[4]) {
  const int m = t * kIdxHeads + h;
  uint8_t *img = a.q_images + size_t(b) * kQImageBytes;
  float amax = fmaxf(fmaxf(fabsf(n[0]), fabsf(n[1])), fmaxf(fabsf(n[2]), fabsf(n[3])));
  amax = fmaxf(amax, __shfl_xor_sync(kFull, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(kFull, amax, 2));
  const uint32_t sf = compact_scale_bf16(amax);
  const float scale = m3idx::e4m3_to_f32(sf);
  // codes 0 under a zero scale: the code bits and the sign masked off (the same bits as the
  // select, without a branch around each element's compare chain)
  const uint32_t cmask = sf == 0u ? 0u : 0xfu;
  uint32_t c[4];
#pragma unroll
  for (int j = 0; j < 4; ++j)
    c[j] = compact_code_bf16(n[j], scale) & cmask;
  const uint32_t lo = lnum_e2m1_pack(uint8_t(c[0]), uint8_t(c[1]));
  const uint32_t hi = lnum_e2m1_pack(uint8_t(c[2]), uint8_t(c[3]));
  *reinterpret_cast<uint16_t *>(img + uint32_t(m >> 3) * kOpSbo + uint32_t(m & 7) * 16u +
                                uint32_t(lane >> 3) * kOpLbo + 2u * uint32_t(lane & 7)) =
      uint16_t(lo | (hi << 8));
  if ((lane & 3) == 0)
    img[kQImgScaleOff + uint32_t(m) * 8u + uint32_t(lane >> 2)] = uint8_t(sf);
}

// All 256 consumer threads, the K group's normalized, roped rows n (head_row4, lane: dims 4 lane +
// j): the row into the request's ring (slot pos mod 32), and when the step completes a block, its
// compressed keys (warps 0..3). Out of line (__noinline__): one group in nine runs it, its code
// stays out of the layout of the Q groups' code.
// (The head row's four values by value: a reference to the caller's array would put it in the
// kernel's stack frame, and a frame makes every warp's first instruction wait for its constant
// bank load, the stack pointer, before the kernel's first launch-word loads issue.)
__device__ __noinline__ void qkfin_k_tail(const QkfinArgs &a, float n0, float n1, float n2,
                                          float n3, int rid, int pos, int past, bool completes,
                                          int lane, int warp, uint32_t kst) {
  __nv_bfloat16 *trow =
      a.idx_tail + (size_t(rid) * LNUM_POOL_RING + size_t(lnum_pool_ring_slot(pos))) * kIdxDim;
  // dims 4 lane .. 4 lane + 3 of the ring row (8 B per lane)
  const uint32_t r0 = uint32_t(m3idx::f32_to_bf16_bits(n0));
  const uint32_t r1 = uint32_t(m3idx::f32_to_bf16_bits(n1));
  const uint32_t r2 = uint32_t(m3idx::f32_to_bf16_bits(n2));
  const uint32_t r3 = uint32_t(m3idx::f32_to_bf16_bits(n3));
  const uint2 rv = make_uint2(r0 | (r1 << 16), r2 | (r3 << 16));
  *(reinterpret_cast<uint2 *>(trow) + lane) = rv;
  // a row of the completed block (positions past .. 16 blk + 15 of this step): also into the
  // group's staged block, the copy compress_block reads
  const int q = pos - kBlockTokens * lnum_pool_completed_block(past);
  if (completes && q < kBlockTokens)
    m3idx::sts_64(kst + uint32_t(q) * kKStageRowBytes + 8u * uint32_t(lane), rv);
  // the staged block's rows (this call's above, the earlier calls' before the group's wait) are in
  // shared memory before warps 0..3 read them
  m3idx::consumer_sync();
  // The block's other ring rows were written by earlier calls (their K groups): consumer warps 4..7
  // loaded them into the staged block before the group's wait (qkfin_group), with ld.global.cg
  // (L2-coherent, never through L1) and without an acquire: data of earlier calls of this grid are
  // complete and visible when the call starts (stream order); the entry's k_inputs_prefetch on CTA
  // kGrid - 1 brings them into L2 before. This call's rows of the block are this group's own
  // values, stored into the staged block above. The consumer barrier above orders both before the
  // compressing warps' shared-memory reads.
  static_assert(LNUM_POOL_NC >= 1 && LNUM_POOL_NC <= kConsumerWarps,
                "the compressing warps are consumer warps: the consumer barrier above orders the "
                "staged block's stores before their reads");
  if (completes && warp < LNUM_POOL_NC)
    compress_block(a, rid, lnum_pool_completed_block(past), lane, warp, false, kst);
  // the staged block's bytes are op scratch that SCORE's bulk copies overwrite later: every thread
  // that wrote or read them orders those generic accesses before the async proxy (the group's
  // closing consumer barrier follows)
  if (completes)
    m3idx::fence_proxy_async();
}

// The consumer thread of a QKFIN group's closing arrival (lane 0 of consumer warp 1; not thread 0,
// which issues the next unit's copies).
constexpr int kQkfinArriver = 32;

// One warp (lane l: requests l, l + 32, ..), right after the entry (indexer_batch_body.cuh, the
// shape-tail warp of CTA kGrid - 1): value-free L2 hints of the inputs of every block compression
// of the call - the completed block's 16 ring rows (its rows of earlier calls among them; 16 blk
// mod 32 is 0 or 16, so they are 16 consecutive ring slots), its page-table line and the
// compression query - issued at the call's entry, a NORM phase before the K group stages them,
// while HBM carries little else. A prefetch moves no data into the CTA and orders nothing. The
// block-completing K group stages the compression's inputs in its op scratch (qkfin_group):
// consumer warps 4..7 load the block's ring rows of EARLIER calls with ld.global.cg before the
// group's wait for PROJ, without an acquire (rows of an earlier index call: complete and visible
// when this call starts, stream order; L2-coherent loads), and the page-table entry and the
// compression query (plan constants); this call's rows of the block come from the group's token
// warps (qkfin_k_tail) behind a consumer barrier. compress_block then reads the staged block from
// shared memory only.
static_assert(LNUM_POOL_RING % kBlockTokens == 0, "a block's ring rows are consecutive slots");
__device__ __forceinline__ void k_inputs_prefetch(const QkfinArgs &a, const BatchShape &s,
                                                  int lane) {
#pragma unroll 1
  for (int b = lane; b < s.n_requests; b += 32) {
    const int past = s.past[b];
    if (!lnum_pool_completes_block(past, kTokensPerRequest))
      continue;
    const int blk = lnum_pool_completed_block(past), rid = s.rid[b];
    m3idx::prefetch_l2_bulk(a.idx_tail + (size_t(rid) * LNUM_POOL_RING +
                                          size_t(lnum_pool_ring_slot(kBlockTokens * blk))) *
                                             kIdxDim,
                            uint32_t(kBlockTokens * kIdxDim * 2));
    asm volatile("prefetch.global.L2 [%0];" ::"l"(a.block_tables + int64_t(rid) * a.table_pitch +
                                                  m3batch::page_entry(blk))
                 : "memory");
  }
  if (lane == 0)
    m3idx::prefetch_l2_bulk(a.compress_query, uint32_t(kIdxDim * 2));
}
static_assert(kQkfinArriver > 0 && kQkfinArriver < kConsumerThreads && kQkfinArriver % 32 == 0,
              "a lane 0 of a consumer warp other than thread 0's");

// All 256 consumer threads: group j of request b (heads h0 = 2 j, 2 j + 1, or h0 = 16 alone).
// The inputs that do not depend on this call's PROJ (gamma and the token's rope pair into
// registers; for a block-completing K group the block's ring rows of earlier calls, its
// block-table entry and the compress query staged in the op scratch by warps 4..7) are loaded
// before the wait for PROJ.
__device__ __forceinline__ void qkfin_group(const QkfinArgs &a, const BatchShape &s, int b, int j,
                                            int tid, uint8_t *scratch) {
  const int lane = tid & 31, warp = tid >> 5;
  static_assert(kConsumerWarps == kTokensPerRequest, "one consumer warp per token of a request");
  const bool is_k = j == kQkfinGroups - 1;
  const int h0 = is_k ? kIdxHeads : 2 * j, nh = is_k ? 1 : 2;
  const int t = warp, token = kTokensPerRequest * b + t;
  const int pass = (kTokensPerRequest * b) / kTcPassTokens;
  const int past = s.past[b], pos = past + t, rid = s.rid[b];
  // every group: lane holds dims 4 lane + j (split_sum_pair4 / split_sum_row4)
  float g[4], cs[4], sn[4];
  {
    const uint2 gb = __ldcg(reinterpret_cast<const uint2 *>(is_k ? a.k_gamma : a.q_gamma) + lane);
    g[0] = __uint_as_float(gb.x << 16);
    g[1] = __uint_as_float(gb.x & 0xffff0000u);
    g[2] = __uint_as_float(gb.y << 16);
    g[3] = __uint_as_float(gb.y & 0xffff0000u);
    const float4 c4 =
        __ldcg(reinterpret_cast<const float4 *>(a.rope + size_t(pos) * kRopeCols) + (lane & 7));
    const float4 s4 = __ldcg(
        reinterpret_cast<const float4 *>(a.rope + size_t(pos) * kRopeCols + 32) + (lane & 7));
    cs[0] = c4.x, cs[1] = c4.y, cs[2] = c4.z, cs[3] = c4.w;
    sn[0] = s4.x, sn[1] = s4.y, sn[2] = s4.z, sn[3] = s4.w;
  }
  const bool completes = is_k && lnum_pool_completes_block(past, kTokensPerRequest);
  const uint32_t kst = m3idx::smem_u32(scratch + kKStageOff);
  if (completes && warp >= kConsumerWarps / 2) {
    // a block-completing K group, consumer warps 4..7 (they wait at the consumer barrier below
    // while thread 0 polls): the compression's inputs that do not depend on this call into the
    // staged block, before the wait for PROJ - the block's rows of earlier calls (positions 16
    // blk .. past - 1: complete and visible when the call starts, stream order; read L2-coherently
    // with ld.global.cg), the compression query and the block's page-table entry (plan constants).
    // This call's rows of the block follow in qkfin_k_tail.
    const int blk = lnum_pool_completed_block(past);
    const int old_rows = past - kBlockTokens * blk; // 8 .. 15 (the step completes the block)
    const uint4 *ring = reinterpret_cast<const uint4 *>(
        a.idx_tail +
        (size_t(rid) * LNUM_POOL_RING + size_t(lnum_pool_ring_slot(kBlockTokens * blk))) * kIdxDim);
    const int T = tid - 32 * (kConsumerWarps / 2); // 0 .. 127
    constexpr int kChunksPerRow = int(kKStageRowBytes / 16u);
    static_assert(kBlockTokens * kChunksPerRow == 2 * 32 * (kConsumerWarps / 2) &&
                      LNUM_POOL_RING % kBlockTokens == 0,
                  "two 16-B chunks per thread of warps 4..7; a block's ring rows are consecutive");
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int c = T + 32 * (kConsumerWarps / 2) * k;
      if (c / kChunksPerRow < old_rows)
        m3idx::sts_128(kst + 16u * uint32_t(c), __ldcg(ring + c));
    }
    if (T < kChunksPerRow)
      m3idx::sts_128(kst + kKStageQueryOff + 16u * uint32_t(T),
                     __ldcg(reinterpret_cast<const uint4 *>(a.compress_query) + T));
    if (T == kChunksPerRow)
      m3idx::sts_u32(kst + kKStagePageOff,
                     uint32_t(__ldcg(a.block_tables + int64_t(rid) * a.table_pitch +
                                     m3batch::page_entry(blk))));
  }
  // every split's partial of the group's (tile, pass) pairs is stored: relaxed polls of both
  // stamps by one thread, one acquire fence, then the barrier
  if (tid == 0) {
    // a tile is ready once its split ticket holds every split's arrival (atom.add.release RMWs:
    // reading the last value orders every split's partial stores) or, after the last arrival reset
    // it, once its stamp holds the epoch; relaxed polls of both words, then one acquire fence. The
    // rounds run back to back (no __nanosleep between them: one thread of the CTA polls at most
    // four words, and the Q groups' arrival is on the call's critical path)
    const size_t k0 = size_t(h0) * kTcMaxPasses + pass;
    const uint32_t *w = a.stamp_tp + k0, *tk = a.ticket_tp + k0;
    const uint32_t S = uint32_t(a.splits);
    uint32_t pending = nh == 2 ? 3u : 1u;
#pragma unroll 1
    while (pending != 0u) {
      const uint32_t t0 = (pending & 1u) ? m3idx::ld_relaxed_gpu(tk) : S;
      const uint32_t t1 = (pending & 2u) ? m3idx::ld_relaxed_gpu(tk + kTcMaxPasses) : S;
      const uint32_t s0 = (pending & 1u) ? m3idx::ld_relaxed_gpu(w) : a.epoch;
      const uint32_t s1 = (pending & 2u) ? m3idx::ld_relaxed_gpu(w + kTcMaxPasses) : a.epoch;
      pending &=
          ((s0 == a.epoch || t0 == S) ? ~1u : ~0u) & ((s1 == a.epoch || t1 == S) ? ~2u : ~0u);
    }
    m3idx::fence_acquire_gpu();
  }
  m3idx::consumer_sync();
  const float eps = is_k ? a.k_eps : a.q_eps;
  // the split sums: a Q pair's two heads with their partials loaded together (one L2 round trip),
  // the K head alone; each value's sum in split order from +0 (split_sum_pair4 / split_sum_row4).
  // Then one copy of the head arithmetic (head_row4) for every group, run for head h0 and, in a
  // Q pair, then h0 + 1 (a rolled loop: the code of a group runs from a cold instruction cache, so
  // one copy of it serves every head); the K head's ring row and block in qkfin_k_tail. Lane l
  // holds dims 4 l .. 4 l + 3 (the lane-strided form of the whole-range root computes the same
  // values)
  float v0[4], v1[4];
  if (!is_k)
    split_sum_pair4(a, token, h0, lane, v0, v1);
  else
    split_sum_row4(a, token, h0, lane, v0);
#pragma unroll 1
  for (int k = 0; k < nh; ++k) {
    float n[4];
    head_row4(v0, g, cs, sn, eps, lane, n);
    if (is_k)
      qkfin_k_tail(a, n[0], n[1], n[2], n[3], rid, pos, past, completes, lane, warp, kst);
    else
      store_q_row4(a, b, t, h0 + k, lane, n);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      v0[i] = v1[i];
  }
  // the group's rows are stored: the request's Q ticket (+ the group's heads) or K stamp. The
  // arrival (a release, and for a Q pair an atomic whose old value is awaited) runs on thread 32,
  // behind the same consumer barrier, so that thread 0 - the issuer of the CTA's next unit (its
  // stamp polls and bulk copies) - goes on at once; warp 1 then joins that unit's first wait.
  m3idx::consumer_sync();
  // ticket_q's reset (a counting ticket without an epoch, touched only by this kernel): the eight Q
  // pair groups of a request each add 2 in every call (every group of the call runs: static, or
  // claimed until the table is empty), so exactly one arrival per call brings the ticket to 16 and
  // resets it in the same thread, before the kernel's exit; the next call reads the word only after
  // that (stream order), and only with ld.relaxed.gpu polls and atomics
  static_assert(
      2 * (kQkfinGroups - 1) == kIdxHeads && kIdxHeads == 16,
      "ticket_q: eight +2 arrivals per request in every call, the one reaching 16 resets");
  if (tid == kQkfinArriver) {
    if (is_k) {
      m3idx::st_release_gpu(a.stamp_k + b, a.epoch);
    } else {
      const uint32_t old = m3idx::atom_add_release_gpu(a.ticket_q + b, uint32_t(nh));
      if (old + uint32_t(nh) == uint32_t(kIdxHeads)) {
        // the stamp first: its release has no store of this thread to wait for
        m3idx::fence_acquire_gpu();
        m3idx::st_release_gpu(a.stamp_q + b, a.epoch);
        m3idx::st_relaxed_gpu(a.ticket_q + b, 0u);
      }
    }
  }
}

// All 256 consumer threads: the call's QKFIN groups (9 B: per request eight Q pairs and the K
// group). Every call of the segment has at most 9 kBMax = 144 <= kGrid groups (kStaticGroups):
// each CTA runs at most one and nothing is claimed (the claim word stays 0; cta_exit resets it with
// the claim set): in a call whose context sum reaches policy::kQkfinByTilesMinContext the one
// qkfin_cta_item gives it, otherwise item (c - free0) mod kGrid of qkfin_item_decode's order. A
// segment with more groups than CTAs (not compiled here) starts CTA c with the static item
// (c - free0) mod kGrid below U = min(kGrid, groups), then claims items U + claim until the table
// is empty, in qkfin_item_decode's order.
// qkfin_item_decode (the rotation's order): over the requests in the shape's LPT order (s.lpt:
// the most SCORE units first), item 0 is the first LPT request's Q pair 0, items 1 .. B the K
// groups of the LPT requests 0 .. B - 1, then the other Q pairs (LPT request j / 8, pair j % 8
// for j = item - B). A bijection of [0, 9 B) onto the (request, group) pairs; each group's work is
// independent of the CTA that runs it (same outputs).
__device__ __forceinline__ void qkfin_item_decode(const BatchShape &s, int item, int &b, int &g) {
  static_assert(kQkfinGroups == 9, "eight Q head pairs and the K head per request");
  const int n_requests = s.n_requests;
  int r;
  if (item == 0) {
    r = 0;
    g = 0;
  } else if (item <= n_requests) {
    r = item - 1;
    g = kQkfinGroups - 1;
  } else {
    const int j = item - n_requests;
    r = j / (kQkfinGroups - 1);
    g = j % (kQkfinGroups - 1);
  }
  b = s.lpt[r];
}
// The static QKFIN item of CTA cta (every call of the segment: at most 9 kBMax = 144 items, one
// per CTA), over the LPT positions r of the requests (s.lpt):
//   K group of position r < B: CTA free0 + r (a CTA without a PROJ unit: it polls the K tile's
//     split tickets from the end of NORM);
//   Q pair j of position r < 2 S (S = kProjSplits, the 14 PROJ units of tiles 2 j and 2 j + 1):
//     the CTA that runs split r mod S of tile 2 j + r / S (proj_unit_decode is split-major for the
//     Q tiles), i.e. a CTA whose own PROJ unit is one of the pair's inputs - the pair waits for
//     those units anyway, so its host never makes it start later than its tiles allow;
//   Q pair j of position r >= 2 S (B > 14 only): overflow slot o = 8 (r - 2 S) + j, on the CTAs
//     free0 + B .. kGrid - 1 without a K group, then on the K tile's CTAs 0 .. S - 1.
// A bijection of the 9 B (request, group) pairs onto distinct CTAs (static_asserts below); each
// group's work is independent of the CTA that runs it (same outputs). Returns false for a CTA
// without an item.
__device__ __forceinline__ bool qkfin_cta_item(const BatchShape &s, int cta, int free0, int &b,
                                               int &g) {
  constexpr int kS = policy::kProjSplits, kPairs = kQkfinGroups - 1, kPairHosts = 2 * kS;
  static_assert(kTcTiles == 2 * kPairs + 1 && kPairs == 8,
                "Q tiles 2 j, 2 j + 1 feed pair j; tile 16 is the K head");
  static_assert(proj_units(kS) + kQkfinGroups * 0 <= kGrid &&
                    (kGrid - proj_units(kS) - m3batch::seg::ThisRange::kBMax) + kS >=
                        kPairs * (m3batch::seg::ThisRange::kBMax > kPairHosts
                                      ? m3batch::seg::ThisRange::kBMax - kPairHosts
                                      : 0),
                "the overflow pairs fit the spare CTAs without a PROJ unit and the K tile's CTAs");
  const int B = s.n_requests;
  const int over = B > kPairHosts ? kPairs * (B - kPairHosts) : 0;
  int o;
  if (cta >= free0) {
    const int idx = cta - free0;
    if (idx < B) {
      b = s.lpt[idx];
      g = kQkfinGroups - 1;
      return true;
    }
    o = idx - B;
  } else if (cta < kS) {
    o = (kGrid - free0 - B) + cta;
  } else {
    const ProjUnit pu = proj_unit_decode(cta, kS);
    const int r = (pu.tile & 1) * kS + pu.split;
    if (r < B && r < kPairHosts) {
      b = s.lpt[r];
      g = pu.tile >> 1;
      return true;
    }
    return false;
  }
  if (o >= 0 && o < over) {
    b = s.lpt[kPairHosts + o / kPairs];
    g = o % kPairs;
    return true;
  }
  return false;
}
__device__ __forceinline__ void qkfin_items(const QkfinArgs &a, const BatchShape &s, int cta,
                                            int free0, int tid, uint8_t *scratch) {
  __shared__ int s_item;
  const int items = qkfin_groups(s.n_requests);
  const int base = imin(kGrid, items);
  const int first = (cta - free0 + kGrid) % kGrid;
  int item = first < base ? first : -1;
  // the compression's warm-up: consumer warp kConsumerWarps - 1 of the first CTA without a PROJ
  // unit (its QKFIN group waits for the PROJ tickets anyway; the warp's dry pass reads and writes
  // no memory and takes no barrier, so it only delays the warp's own arrival at the group's first
  // consumer barrier) runs compress_block's code once, so that the K groups find it in L2
  if (cta == free0 && free0 < kGrid && (tid >> 5) == kConsumerWarps - 1)
    compress_block(a, 0, 0, tid & 31, 0, true, m3idx::smem_u32(scratch + kKStageOff));
  // every call of the segment has at most qkfin_groups(ThisRange::kBMax) <= kGrid groups: each
  // CTA runs at most its one static group and nothing is claimed (the claim word stays 0)
  constexpr bool kStaticGroups = qkfin_groups(m3batch::seg::ThisRange::kBMax) <= kGrid;
  if constexpr (kStaticGroups) {
    // (free0 = proj_units: the CTAs at and above it run no PROJ unit) long calls: qkfin_cta_item's
    // map; the others: the LPT rotation, item (cta - free0) mod kGrid of qkfin_item_decode
    // (policy::qkfin_place_by_tiles)
    int gb, gg;
    bool has;
    if (policy::qkfin_place_by_tiles(s.context_sum)) {
      has = qkfin_cta_item(s, cta, free0, gb, gg);
    } else {
      has = item >= 0 && item < items;
      if (has)
        qkfin_item_decode(s, item, gb, gg);
    }
    if (has)
      qkfin_group(a, s, gb, gg, tid, scratch);
    return;
  }
#pragma unroll 1
  for (;;) {
    if (item < 0) {
      if (base == items) // every group is static: the table is empty
        break;
      if (tid == 0)
        s_item = base + int(atomicAdd(a.claim, 1u));
      m3idx::consumer_sync();
      item = s_item;
    }
    if (item >= items)
      break;
    int gb, gg;
    qkfin_item_decode(s, item, gb, gg);
    qkfin_group(a, s, gb, gg, tid, scratch);
    item = -1;
  }
}

} // namespace qkfin
} // namespace m3idxb
