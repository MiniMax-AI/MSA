#pragma once
// QKFIN of the rank-0 multi-request index kernel. Item (request b, head h), 17 x B items per call:
// once every PROJ split of (tile h, pass 8 b / 128) is stored (stamp_tp of the pair = epoch), the
// item adds the request's eight rows of head h over the splits in split order (FP32 from +0) into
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
// Readiness: each Q head of a request adds one to the request's Q ticket, and the sixteenth sets
// stamp_q[b] = epoch; the K head sets stamp_k[b] = epoch after the ring rows and the completed
// block are stored.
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

// One warp, token t of a request (position pos), head h: the normalized, roped row n[4] (lane
// holds dims lane + 32 i).
__device__ __forceinline__ void head_row(const QkfinArgs &a, int token, int h, int pos, int lane,
                                         float (&n)[4]) {
  const bool is_k = h == kIdxHeads;
  const __nv_bfloat16 *gamma = is_k ? a.k_gamma : a.q_gamma;
  float g[4], v[4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    g[i] = __bfloat162float(__ushort_as_bfloat16(
        __ldcg(reinterpret_cast<const unsigned short *>(gamma) + lane + 32 * i)));
  const float cs = __ldcg(a.rope + size_t(pos) * kRopeCols + lane);
  const float sn = __ldcg(a.rope + size_t(pos) * kRopeCols + lane + 32);
  const __nv_bfloat16 *row = a.qk + size_t(token) * kIdxRows + h * kIdxDim;
#pragma unroll
  for (int i = 0; i < 4; ++i)
    v[i] = __bfloat162float(row[lane + 32 * i]);
  static_assert(m3idx::torch_reduce_bw(kTokensPerRequest * kIdxHeads, kIdxDim) == 32 &&
                    m3idx::torch_reduce_bw(kTokensPerRequest, kIdxDim) == 32,
                "index norm layouts (the reference reduces per request)");
  const float rs = m3idx::gemma_rs_mean(
      m3idx::torch_mean_sq_warp<kIdxDim, 32>(m3idx::ZSqBf16{row}, lane), is_k ? a.k_eps : a.q_eps);
#pragma unroll
  for (int i = 0; i < 4; ++i)
    n[i] = m3idx::gemma_apply(v[i], rs, g[i]);
  float ra, rb;
  m3idx::rope_pair(n[0], n[1], cs, sn, ra, rb);
  n[0] = ra;
  n[1] = rb;
}

// One warp: row m = 16 t + h of request b's Q image.
__device__ __forceinline__ void store_q_row(const QkfinArgs &a, int b, int t, int h, int lane,
                                            const float (&n)[4]) {
  const int m = t * kIdxHeads + h;
  uint8_t *img = a.q_images + size_t(b) * kQImageBytes;
  uint8_t *codes = img + uint32_t(m >> 3) * kOpSbo + uint32_t(m & 7) * 16u;
  uint8_t *scales = img + kQImgScaleOff + uint32_t(m) * 8u;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float amax = fabsf(n[i]);
#pragma unroll
    for (int d = 8; d >= 1; d >>= 1)
      amax = fmaxf(amax, __shfl_xor_sync(kFull, amax, d, 16));
    const uint32_t sf = compact_scale_bf16(amax);
    const uint32_t code = sf == 0u ? 0u : compact_code_bf16(n[i], m3idx::e4m3_to_f32(sf));
    const uint32_t odd_code = __shfl_xor_sync(kFull, code, 1, 16);
    if ((lane & 1) == 0)
      codes[uint32_t(i) * kOpLbo + uint32_t(lane >> 1)] =
          lnum_e2m1_pack(uint8_t(code), uint8_t(odd_code));
    if ((lane & 15) == 0)
      scales[2 * i + (lane >> 4)] = uint8_t(sf);
  }
}

// Warps 0..3 (centroid r = warp): the compressed keys of block blk of request rid from its 16 ring
// rows (positions 16 blk ..), stored at the block's page slot.
__device__ __forceinline__ void compress_block(const QkfinArgs &a, int rid, int blk, int lane,
                                               int warp) {
  const int r = warp;
  const __nv_bfloat16 *ring = a.idx_tail + size_t(rid) * LNUM_POOL_RING * kIdxDim;
  float k[LNUM_POOL_WT][4];
#pragma unroll
  for (int j = 0; j < LNUM_POOL_WT; ++j) {
    const __nv_bfloat16 *row =
        ring + size_t(lnum_pool_ring_slot(kBlockTokens * blk + LNUM_POOL_WT * r + j)) * kIdxDim;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      k[j][i] = __bfloat162float(row[lane + 32 * i]);
  }
  float u[4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    u[i] = __bfloat162float(a.compress_query[lane + 32 * i]);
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
  const int64_t slot = m3batch::block_slot(
      __ldcg(a.block_tables + int64_t(rid) * a.table_pitch + m3batch::page_entry(blk)), blk);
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
    const uint32_t code = sf == 0u ? 0u : compact_code_bf16(c[i], us);
    const uint32_t odd_code = __shfl_xor_sync(kFull, code, 1, 16);
    const int g = 2 * i + (lane >> 4);
    if ((lane & 1) == 0)
      crow[g * 8 + ((lane & 15) >> 1)] = lnum_e2m1_pack(uint8_t(code), uint8_t(odd_code));
    if ((lane & 15) == 0)
      srow[g] = sf;
  }
}

// All 256 consumer threads: item (b, h).
__device__ __forceinline__ void qkfin_item(const QkfinArgs &a, const BatchShape &s, int b, int h,
                                           int tid) {
  const int lane = tid & 31, warp = tid >> 5;
  static_assert(kConsumerWarps == kTokensPerRequest, "one consumer warp per token of a request");
  const bool is_k = h == kIdxHeads;
  const int t = warp, token = kTokensPerRequest * b + t;
  const int pass = (kTokensPerRequest * b) / kTcPassTokens;
  // every split's partial of (tile h, pass) is stored (acquire by one thread, then the barrier)
  if (tid == 0) {
    const uint32_t *w = a.stamp_tp + size_t(h) * kTcMaxPasses + pass;
    while (m3idx::ld_acquire_gpu(w) != a.epoch)
      __nanosleep(64);
  }
  m3idx::consumer_sync();
  // split sum of the token's row of head h, stored as the BF16 projection row
  __nv_bfloat16 *row = a.qk + size_t(token) * kIdxRows + h * kIdxDim;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int col = h * kIdxDim + lane + 32 * i;
    float v = 0.f;
    for (int sp = 0; sp < a.splits; ++sp)
      v = __fadd_rn(v, __ldcg(a.part + (size_t(sp) * kNCap + size_t(token)) * kIdxRows + col));
    row[lane + 32 * i] = __float2bfloat16_rn(v);
  }
  __syncwarp();
  const int past = s.past[b], pos = past + t;
  float n[4];
  head_row(a, token, h, pos, lane, n);
  if (!is_k) {
    store_q_row(a, b, t, h, lane, n);
  } else {
    __nv_bfloat16 *trow =
        a.idx_tail +
        (size_t(s.rid[b]) * LNUM_POOL_RING + size_t(lnum_pool_ring_slot(pos))) * kIdxDim;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      trow[lane + 32 * i] = __ushort_as_bfloat16(m3idx::f32_to_bf16_bits(n[i]));
    // the block's 16 ring rows are stored before warps 0..3 read them
    m3idx::consumer_sync();
    if (lnum_pool_completes_block(past, kTokensPerRequest) && warp < LNUM_POOL_NC)
      compress_block(a, s.rid[b], lnum_pool_completed_block(past), lane, warp);
  }
  // the item's rows are stored: the request's Q ticket or K stamp (one thread, after the barrier)
  m3idx::consumer_sync();
  if (tid == 0) {
    if (is_k) {
      m3idx::st_release_gpu(a.stamp_k + b, a.epoch);
    } else {
      const uint32_t old = m3idx::atom_add_release_gpu(a.ticket_q + b, 1u);
      if (old + 1u == uint32_t(kIdxHeads)) {
        m3idx::fence_acquire_gpu();
        m3idx::st_relaxed_gpu(a.ticket_q + b, 0u);
        m3idx::st_release_gpu(a.stamp_q + b, a.epoch);
      }
    }
  }
}

// All 256 consumer threads: the call's QKFIN items, item i = (request i / 17, head i % 17), in
// pass order. The CTAs without a PROJ unit (cta >= free0) start with the static items
// i = cta - free0 < U = min(kGrid - free0, items); every CTA then claims items U + claim until
// the table is empty.
__device__ __forceinline__ void qkfin_items(const QkfinArgs &a, const BatchShape &s, int cta,
                                            int free0, int tid) {
  __shared__ int s_item;
  const int items = kProjHeads * s.n_requests;
  const int base = imin(kGrid - free0, items);
  int item = (cta >= free0 && cta - free0 < base) ? cta - free0 : -1;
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
    qkfin_item(a, s, item / kProjHeads, item % kProjHeads, tid);
    item = -1;
  }
}

} // namespace qkfin
} // namespace m3idxb
