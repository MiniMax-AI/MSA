#pragma once
// QKFIN of the rank-0 multi-request index kernel. Item (request b, head h), 17 x B items per call:
// once every PROJ split of (tile h, pass 8 b / 128) is stored (the pair's ticket holds all S
// arrivals, or stamp_tp of the pair = epoch), the item adds the request's eight rows of head h over
// the splits in split order (FP32 from +0) into the BF16 index projection, and then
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
#include "indexer_tc_sync.cuh"
#include "segment.h"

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
  const uint32_t *ticket_tp; // [kTcTiles][kTcMaxPasses] the splits' arrivals (reset by the last)
  int splits;
  uint32_t *claim;                     // QKFIN claim counter of the call
  __nv_bfloat16 *qk;                   // [kNCap][kIdxRows] BF16 index projection
  const __nv_bfloat16 *q_gamma;        // [128]
  const __nv_bfloat16 *k_gamma;        // [128]
  const __nv_bfloat16 *compress_query; // [128]
  float q_eps, k_eps;
  const float *rope;             // [>= max_context + 8][64]: cos (32) | sin (32)
  uint8_t *q_images;             // [kMaxB][kQImageBytes]
  __nv_bfloat16 *idx_tail;       // [max_requests][32][128]
  const __nv_bfloat16 *ring_src; // the block compression's ring rows: idx_tail (a warm item: layer
                                 // constants)
  uint8_t *pool_ki;              // [32 S][4][64]
  uint8_t *pool_ki_scales;       // [32 S][4][8]
  const int32_t *block_tables;   // [max_requests][table_pitch]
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

__device__ __forceinline__ unsigned short ldcg_issue_u16(const unsigned short *p) {
  unsigned short v;
  asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ int32_t ldcg_issue_s32(const int32_t *p) {
  int32_t v;
  asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

// the item's lane holds the four contiguous dims 4 lane .. 4 lane + 3 of its token's head row: the
// row's torch-reduce vector (the layout of torch_mean_sq_warp: no shuffles for the squares), one
// 16-B load per split partial and one 8-B store of the BF16 row, one NVFP4 group-16 per four lanes
// (two amax shuffles, two code bytes per lane), the RoPE partner (dim d + 32 of dim d < 32) one
// xor-8 shuffle away. Every value is the same as in a strided layout (dims lane + 32 i: the same
// FP32 split order, squares, statistic, gamma, RoPE pairs, group maxima, scales and codes), stored
// in the same bytes; the item runs once per item CTA per call, cold, so its instruction count is
// its latency.
__device__ __forceinline__ uint2 ldcg_issue_u32x2(const void *p) {
  uint2 v;
  asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}
__device__ __forceinline__ float4 ldcg_issue_f32x4(const float *p) {
  float4 v;
  asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(p));
  return v;
}

// The inputs of a row's norm and RoPE (layer weights and the rope table: no store of the call
// touches them), loaded before the item waits for the projection (issued there: ldcg_issue).
struct HeadIn {
  float g[4];         // gamma of dims 4 lane + k
  float cs[4], sn[4]; // RoPE of the pair (4 (lane & 7) + k, + 32): lanes 0 .. 15 (dims < 64)
};
static_assert(kIdxDim == 128 && kRopeCols == 64,
              "32 lanes x 4 dims; the RoPE dims 0 .. 63 on lanes 0 .. 15");
__device__ __forceinline__ HeadIn head_inputs(const QkfinArgs &a, int h, int pos, int lane) {
  const __nv_bfloat16 *gamma = h == kIdxHeads ? a.k_gamma : a.q_gamma;
  HeadIn in;
  const uint2 gw = ldcg_issue_u32x2(gamma + 4 * lane);
  in.g[0] = __bfloat162float(__ushort_as_bfloat16(uint16_t(gw.x & 0xffffu)));
  in.g[1] = __bfloat162float(__ushort_as_bfloat16(uint16_t(gw.x >> 16)));
  in.g[2] = __bfloat162float(__ushort_as_bfloat16(uint16_t(gw.y & 0xffffu)));
  in.g[3] = __bfloat162float(__ushort_as_bfloat16(uint16_t(gw.y >> 16)));
  const float *rope = a.rope + size_t(pos) * kRopeCols + 4 * (lane & 7);
  const float4 c4 = ldcg_issue_f32x4(rope), s4 = ldcg_issue_f32x4(rope + 32);
  in.cs[0] = c4.x;
  in.cs[1] = c4.y;
  in.cs[2] = c4.z;
  in.cs[3] = c4.w;
  in.sn[0] = s4.x;
  in.sn[1] = s4.y;
  in.sn[2] = s4.z;
  in.sn[3] = s4.w;
  return in;
}

// The squares of lane's torch-reduce vector (dims 4 lane .. 4 lane + 3): the lane's own values
// (the values ZSqBf16 reads from the stored row).
struct ZSqRegs {
  float4 sq;
  __device__ __forceinline__ float4 operator()(int) const { return sq; }
};

// One warp, token t of a request (position pos), head h: the normalized, roped row n[4] (lane
// holds dims 4 lane + k) of the BF16 projection row whose dims 4 lane + k are v[k] (the values
// stored to the qk row, kept in registers).
__device__ __forceinline__ void head_row(const QkfinArgs &a, int h, const HeadIn &in,
                                         const float (&v)[4], int lane, float (&n)[4]) {
  const bool is_k = h == kIdxHeads;
  static_assert(m3idx::torch_reduce_bw(kTokensPerRequest * kIdxHeads, kIdxDim) == 32 &&
                    m3idx::torch_reduce_bw(kTokensPerRequest, kIdxDim) == 32,
                "index norm layouts (the reference reduces per request)");
  const ZSqRegs zq{make_float4(__fmul_rn(v[0], v[0]), __fmul_rn(v[1], v[1]), __fmul_rn(v[2], v[2]),
                               __fmul_rn(v[3], v[3]))};
  const float rs = m3idx::gemma_rs_mean(m3idx::torch_mean_sq_warp<kIdxDim, 32>(zq, lane),
                                        is_k ? a.k_eps : a.q_eps);
#pragma unroll
  for (int k = 0; k < 4; ++k)
    n[k] = m3idx::gemma_apply(v[k], rs, in.g[k]);
  // RoPE of the pairs (d, d + 32), d < 32: lane l < 8 holds d = 4 l + k, lane l + 8 its partner;
  // both lanes form the same pair (the strided layout's single rope_pair) and keep their half
  const bool hi = (lane & 8) != 0;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float x = __shfl_xor_sync(kFull, n[k], 8);
    float ra, rb;
    m3idx::rope_pair(hi ? x : n[k], hi ? n[k] : x, in.cs[k], in.sn[k], ra, rb);
    if (lane < 16)
      n[k] = hi ? rb : ra;
  }
}

// One warp: row m = 16 t + h of request b's Q image. Lane l codes its dims 4 l .. 4 l + 3: group
// l / 4 of sixteen dims (four lanes: the amax over two xor shuffles), K32 chunk l / 8, code bytes 2
// (l & 7) and 2 (l & 7) + 1 of the chunk (one 16-bit store), the group's scale byte from lane 4 g
// (one group per lane and no loop).
__device__ __forceinline__ void store_q_row(const QkfinArgs &a, int b, int t, int h, int lane,
                                            const float (&n)[4]) {
  const int m = t * kIdxHeads + h;
  uint8_t *img = a.q_images + size_t(b) * kQImageBytes;
  float amax = fmaxf(fmaxf(fabsf(n[0]), fabsf(n[1])), fmaxf(fabsf(n[2]), fabsf(n[3])));
  amax = fmaxf(amax, __shfl_xor_sync(kFull, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(kFull, amax, 2));
  const uint32_t sf = compact_scale_bf16(amax);
  uint32_t c[4] = {0u, 0u, 0u, 0u};
  if (sf != 0u) {
    const float scale = m3idx::e4m3_to_f32(sf);
#pragma unroll
    for (int k = 0; k < 4; ++k)
      c[k] = compact_code_bf16(n[k], scale);
  }
  const uint32_t lo = lnum_e2m1_pack(uint8_t(c[0]), uint8_t(c[1]));
  const uint32_t hi = lnum_e2m1_pack(uint8_t(c[2]), uint8_t(c[3]));
  uint8_t *codes = img + uint32_t(m >> 3) * kOpSbo + uint32_t(m & 7) * 16u +
                   uint32_t(lane >> 3) * kOpLbo + 2u * uint32_t(lane & 7);
  *reinterpret_cast<uint16_t *>(codes) = uint16_t(lo | (hi << 8));
  if ((lane & 3) == 0)
    img[kQImgScaleOff + uint32_t(m) * 8u + uint32_t(lane >> 2)] = uint8_t(sf);
}

// Warps 0..3 (centroid r = warp): the compressed keys of block blk of request rid from its 16 ring
// rows (positions 16 blk ..), stored at the block's page slot. The ring rows (a.ring_src: the ring,
// a.idx_tail) are rows of earlier index calls (complete and visible at the call's start: the
// stack's stream order) and the item's own rows (this CTA's stores, ordered before these loads by
// the consumer barrier), read with L2-coherent loads (ld.global.cg), never L1-cached.
// warm (the code warm-up's K item): the loaded values are replaced by zeros (its source is the
// weight pages: finite logits keep it on the FP32 path).
// Out of line (the K-head items' block compression; every Q-head item, the QKFIN items on the
// critical chain of every row, branches over it): the ring rows, the pool's codes and scales by
// pointer, the compress query's four dims by value; the same code and values as inline
__device__ __noinline__ void compress_block_ool(const __nv_bfloat16 *ring_src, uint8_t *pool_ki,
                                                uint8_t *pool_ki_scales, int rid, int blk, float u0,
                                                float u1, float u2, float u3, int32_t page_entry,
                                                int lane, int warp, bool warm) {
  struct {
    const __nv_bfloat16 *ring_src;
    uint8_t *pool_ki, *pool_ki_scales;
  } a{ring_src, pool_ki, pool_ki_scales};
  const float u[4] = {u0, u1, u2, u3};
  const int r = warp;
  const unsigned short *ring =
      reinterpret_cast<const unsigned short *>(a.ring_src) + size_t(rid) * LNUM_POOL_RING * kIdxDim;
  float k[LNUM_POOL_WT][4];
#pragma unroll
  for (int j = 0; j < LNUM_POOL_WT; ++j) {
    const unsigned short *row =
        ring + size_t(lnum_pool_ring_slot(kBlockTokens * blk + LNUM_POOL_WT * r + j)) * kIdxDim;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      k[j][i] = __bfloat162float(__ushort_as_bfloat16(__ldcg(row + lane + 32 * i)));
  }
  if (warm) {
#pragma unroll
    for (int j = 0; j < LNUM_POOL_WT; ++j)
#pragma unroll
      for (int i = 0; i < 4; ++i)
        k[j][i] = 0.f;
  }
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
  const int64_t slot = m3batch::block_slot(page_entry, blk);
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

// Code warm-up (warm, see qkfin_items): an item run through the same instructions on layer
// constants (its partials and the block compression's ring rows read from the weight pages, the
// rope rows of positions kWarmPast .., the gammas, the compress query, block-table row 0) with
// every data store into the warm-up CTA's own op scratch (QkfinArgs store pointers into shared
// memory) and no wait; its stamp poll runs once (two relaxed loads of the real ticket_tp / stamp_tp
// words of (head h, pass 0), values unused, then the acquire fence) and its arrival runs with every
// atomic and store predicated off (request 0's real ticket_q / stamp_q / stamp_k words: no word
// read or written); position kWarmPast completes block 0 at page entry 0, so a K warm item runs the
// block compression as well.
constexpr int kWarmPast = kTokensPerRequest;
constexpr int kArrivalTid = 32; // the item's arrival thread (lane 0 of consumer warp 1)
static_assert(kArrivalTid % 32 == 0 && kArrivalTid != 0 && kArrivalTid < kConsumerThreads,
              "a consumer warp's lane 0 other than thread 0");
static_assert(kWarmPast % kBlockTokens >= kBlockTokens - kTokensPerRequest,
              "the warm-up position completes block 0");
// bytes a warm item reads from its source (request 0's eight partial rows of one plane; the ring
// rows of request id 0)
constexpr size_t kWarmSrcBytes = size_t(kTokensPerRequest) * kIdxRows * 4u;
static_assert(size_t(LNUM_POOL_RING) * kIdxDim * 2u <= kWarmSrcBytes, "the warm ring rows");
constexpr uint32_t kWarmQkOff = 0u, kWarmQImgOff = 36864u, kWarmRingOff = 46080u,
                   kWarmPoolOff = 54272u, kWarmPoolScaleOff = 54528u, kWarmEnd = 54560u;
static_assert(kWarmQkOff + (uint32_t(kTokensPerRequest - 1) * kIdxRows + kIdxRows) * 2u <=
                      kWarmQImgOff &&
                  kWarmQImgOff + kQImageBytes <= kWarmRingOff &&
                  kWarmRingOff + uint32_t(LNUM_POOL_RING) * kIdxDim * 2u <= kWarmPoolOff &&
                  kWarmPoolOff + uint32_t(LNUM_POOL_NC) * 64u <= kWarmPoolScaleOff &&
                  kWarmPoolScaleOff + uint32_t(LNUM_POOL_NC) * 8u <= kWarmEnd,
              "the warm item's stores: request 0's rows, ring and block 0's keys at page entry 0");

// All 256 consumer threads: item (b, h). warm: the code warm-up run (b = 0; a's pointers redirected
// by qkfin_items).
__device__ __forceinline__ void qkfin_item(const QkfinArgs &a, const BatchShape &s, int b, int h,
                                           int tid, bool warm = false, bool last_split = false) {
  const int lane = tid & 31, warp = tid >> 5;
  static_assert(kConsumerWarps == kTokensPerRequest, "one consumer warp per token of a request");
  const bool is_k = h == kIdxHeads;
  const int t = warp, token = kTokensPerRequest * b + t;
  const int pass = (kTokensPerRequest * b) / kTcPassTokens;
  const int past = warm ? kWarmPast : s.past[b], pos = past + t;
  const int rid = warm ? 0 : s.rid[b];
  // the item's inputs that no store of the call touches, loaded ahead of the projection's stamp
  const HeadIn in = head_inputs(a, h, pos, lane);
  const bool compress = is_k && lnum_pool_completes_block(past, kTokensPerRequest);
  const int cblk = lnum_pool_completed_block(past);
  float u[4] = {0.f, 0.f, 0.f, 0.f};
  int32_t page_entry = 0;
  if (compress && warp < LNUM_POOL_NC) {
#pragma unroll
    for (int i = 0; i < 4; ++i)
      u[i] = __bfloat162float(__ushort_as_bfloat16(ldcg_issue_u16(
          reinterpret_cast<const unsigned short *>(a.compress_query) + lane + 32 * i)));
    page_entry =
        ldcg_issue_s32(a.block_tables + int64_t(rid) * a.table_pitch + m3batch::page_entry(cblk));
    if (warm)
      page_entry = 0;
  }
  // every split's partial of (tile h, pass) is stored (acquire by one thread, then the barrier):
  // the pair's ticket holds all S arrivals (an arrival is a release atomic behind its unit's
  // partial stores; reading the final value observes every one through the atomic chain) or,
  // once the last arrival reset it, the stamp is the call's epoch; relaxed polls of both words,
  // then one acquire fence
  // a warm item runs the poll once (its relaxed loads, values unused) and leaves. The CTA of the
  // tile's last split arrival (last_split: its arrival's rank is S - 1) knows every split is
  // stored: thread kProjArrivalTid's arrival atomic returned S - 1 and that thread executed
  // fence.acquire.gpu right after it (proj_ticket_arrive), before the consumer barrier behind which
  // every consumer reads the rank, so the other splits' partial stores (each behind its own release
  // arrival) happen before this item's loads; no poll
  if (tid == 0 && !last_split) {
    const size_t k = size_t(h) * kTcMaxPasses + pass;
#pragma unroll 1
    for (;;) {
      const uint32_t tk = m3idx::ld_relaxed_gpu(a.ticket_tp + k);
      const uint32_t st = m3idx::ld_relaxed_gpu(a.stamp_tp + k);
      if (tk == uint32_t(a.splits) || st == a.epoch || warm)
        break;
      // no back-off between the polls: one thread, each poll a round trip of its two relaxed loads,
      // on the chain's PROJ -> QKFIN hand-off
    }
    m3idx::fence_acquire_gpu();
  }
  m3idx::consumer_sync();
  // split sum of the token's row of head h (split order, FP32 from +0; the S partials of a column
  // loaded at once), stored as the BF16 projection row
  constexpr int kSplits = policy::kProjSplits;
  __nv_bfloat16 *row = a.qk + size_t(token) * kIdxRows + h * kIdxDim;
  // the split planes' pitch (a warm item reads plane 0's rows for every split: kWarmSrcBytes)
  const size_t plane = warm ? size_t(0) : size_t(kNCap) * kIdxRows;
  // the lane's four contiguous dims of every split's partial in one 16-B load each
  float4 pv[kSplits];
#pragma unroll
  for (int sp = 0; sp < kSplits; ++sp)
    pv[sp] = __ldcg(reinterpret_cast<const float4 *>(
        a.part + size_t(sp) * plane + size_t(token) * kIdxRows + h * kIdxDim + 4 * lane));
  float rv[4]; // the stored BF16 values (dims 4 lane + k)
  uint32_t rb[2];
  {
    float v[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int sp = 0; sp < kSplits; ++sp) {
      v[0] = __fadd_rn(v[0], pv[sp].x);
      v[1] = __fadd_rn(v[1], pv[sp].y);
      v[2] = __fadd_rn(v[2], pv[sp].z);
      v[3] = __fadd_rn(v[3], pv[sp].w);
    }
    uint16_t bits[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const __nv_bfloat16 vb = __float2bfloat16_rn(v[k]);
      bits[k] = __bfloat16_as_ushort(vb);
      rv[k] = __bfloat162float(vb);
    }
    rb[0] = uint32_t(bits[0]) | (uint32_t(bits[1]) << 16);
    rb[1] = uint32_t(bits[2]) | (uint32_t(bits[3]) << 16);
  }
  *reinterpret_cast<uint2 *>(row + 4 * lane) = make_uint2(rb[0], rb[1]);
  float n[4];
  head_row(a, h, in, rv, lane, n);
  if (!is_k) {
    store_q_row(a, b, t, h, lane, n);
  } else {
    __nv_bfloat16 *trow =
        a.idx_tail + (size_t(rid) * LNUM_POOL_RING + size_t(lnum_pool_ring_slot(pos))) * kIdxDim;
    // the lane's four dims in one 8-B store
    *reinterpret_cast<uint2 *>(trow + 4 * lane) = make_uint2(
        uint32_t(m3idx::f32_to_bf16_bits(n[0])) | (uint32_t(m3idx::f32_to_bf16_bits(n[1])) << 16),
        uint32_t(m3idx::f32_to_bf16_bits(n[2])) | (uint32_t(m3idx::f32_to_bf16_bits(n[3])) << 16));
    // the block's 16 ring rows are stored before warps 0..3 read them
    m3idx::consumer_sync();
    if (compress && warp < LNUM_POOL_NC)
      compress_block_ool(a.ring_src, a.pool_ki, a.pool_ki_scales, rid, cblk, u[0], u[1], u[2], u[3],
                         page_entry, lane, warp, warm);
  }
  // the item's rows are stored: the request's Q ticket or K stamp (one thread, after the barrier).
  // Every writer of the item's rows (generic-proxy stores: a Q-head item's Q image rows, a K-head
  // item's ring row and block keys / scales, all read by SCORE's bulk copies: async proxy) issues
  // fence.proxy.async.global itself before this barrier, which precedes the arrival thread's
  // release (Q ticket, then stamp_q; or stamp_k)
  asm volatile("fence.proxy.async.global;" ::: "memory");
  m3idx::consumer_sync();
  // a warm item runs the arrival too, its atomic and stores off (on false: no ticket or stamp is
  // touched; its pointers are the real words, b = 0), so the arrival's code is in the L2 for the
  // real items. The arrival runs on thread kArrivalTid (warp 1's lane 0), behind the same consumer
  // barrier: thread 0, the CTA's SCORE / TOPK leader, does not wait for the Q ticket's release and
  // round trip (or the K stamp's release) before the CTA's first SCORE step issues its copies
  if (tid == kArrivalTid) {
    const bool on = !warm;
    if (is_k) {
      m3idxtc::st_release_gpu_on(a.stamp_k + b, a.epoch, on);
    } else {
      const uint32_t old = m3idxtc::atom_add_release_gpu_on(a.ticket_q + b, 1u, on);
      if (old + 1u == uint32_t(kIdxHeads) || !on) {
        m3idx::fence_acquire_gpu();
        // the stamp first (its release orders the sixteen heads' Q image rows, acquired through
        // the ticket), then the ticket's reset (read by no one before the next call)
        m3idxtc::st_release_gpu_on(a.stamp_q + b, a.epoch, on);
        m3idxtc::st_relaxed_gpu_on(a.ticket_q + b, 0u, on);
      }
    }
  }
}

// All 256 consumer threads: the call's QKFIN items, item i = (request i / 17, head i % 17), each
// claimed. Q-head items (h < 16) by their tile's split arrivals: the arrival of PROJ unit (tile h,
// split) on its (tile h, pass 0) ticket gives the arrival's rank r among the tile's S splits
// (proj_ticket_arrive stores the ticket's old value into s_qk_item: no extra atomic), and the r-th
// arriving split CTA of tile h runs item (request r, head h) for r < B (B <= S: every item of the
// call is claimed exactly once, by a resident CTA that computed one of the item's partial planes).
// K-head items (h = 16) by claims on the call's QKFIN claim word (claim c < B is request c's K
// item; the claimers are k_claimer's CTAs: the idle CTAs 139 .. 146 but the warm-up CTA, which
// claim right after their NORM items, and the K tile's PROJ CTAs after their arrivals, which absorb
// any K item left). No item is placed on a CTA. The rank and the claims reach the consumers through
// s_qk_item (thread kProjArrivalTid's store, then consumer thread 0's claims, each read behind a
// consumer barrier); a CTA without a PROJ unit runs no Q-head item. Each item polls its tile's
// split ticket / stamp (the last arrival's item finds the stamp set). One call site of qkfin_item
// serves every item, so the warm items warm the code every item runs.
// Code warm-up: CTAs free0 (at B 5 CTA warm_idle_cta(5) = 144 instead, idle from the entry) and
// free0 + 1 (no PROJ unit; they reach this right after their NORM items, while the PROJ units run)
// first run one warm item through the same code, a Q head (h = 0) and the K head (h = kIdxHeads)
// respectively: the instructions of the item's path are then in L2 (the kernel's code is cold at
// the call's start) when the item CTAs run it (a cold item's first pass of the norm / RoPE / NVFP4
// code waits on its instruction fetches). The warm item's data are layer constants only (partials
// from the weight pages warm_src, rope rows, gamma, compress query, block-table row 0) and its data
// stores go into this CTA's op scratch (scratch: not in use before the CTA's SCORE; its generic
// stores are fenced, fence.proxy.async.shared::cta by every consumer thread and a consumer barrier,
// before any SCORE bulk copy writes the same bytes); no global store and no wait. Thread 0 runs the
// item's stamp poll once (relaxed loads of the real ticket_tp / stamp_tp words, values unused, and
// the acquire fence; no retry), and thread kArrivalTid (the arrival's thread) runs its arrival with
// the atomic and stores predicated off (request 0's real ticket_q / stamp_q / stamp_k words: no
// memory access), so that code is in the L2 too. (A warm-up CTA has no PROJ unit, so no item.)
// The CTA kWarmIdleBase + B (kWarmIdleBase = 139) when it is idle from the entry at every B of the
// segment's range (no NORM item: at least kWarmIdleFirst = the segment's largest NORM item count;
// below kWarmIdleEnd = kProjDryCta: no PROJ / TOPK warm-up role; static_asserts in
// indexer_batch_body.cuh), else -1: at B 5 CTA 144, which runs the Q-head warm item and the call's
// dry SCORE unit (in a call of one or of several SCORE rounds); none at B 6 .. 8. A code warm-up
// role only: no item, unit or output. kWarmIdleBase is also the first K-item claimer (k_claimer
// below).
constexpr int kWarmIdleBase = 139;
constexpr int kWarmIdleFirst = 140, kWarmIdleEnd = kGrid - 3;
__host__ __device__ constexpr int warm_idle_cta(int B) {
  return kWarmIdleBase + B >= kWarmIdleFirst && kWarmIdleBase + B < kWarmIdleEnd ? kWarmIdleBase + B
                                                                                 : -1;
}
// the CTA's split arrival rank (thread kProjArrivalTid's store behind the PROJ unit's consumer
// barrier, read by every consumer behind the consumer barrier in qkfin_items); -1: no arrival (set
// at the entry, before the CTA barrier). Then consumer thread 0's K-item claims (each written
// behind a consumer barrier that follows every consumer's read of the previous value, and read
// behind the next one). One writer at a time.
__shared__ int s_qk_item;
static_assert(m3batch::seg::ThisRange::kBMax <= policy::kProjSplits && kTcTiles == kProjHeads &&
                  proj_unit_decode(kProjHeads + 3, policy::kProjSplits).tile == 3,
              "a tile's S split arrivals rank every request of the segment's calls (B <= S); PROJ "
              "unit u is of tile u % kTcTiles = the item's head");
// The CTAs that claim the call's K-head items: the CTAs without a PROJ unit from kWarmIdleBase
// (139) to kGrid - 2 (146) other than the warm-up CTA (warm_idle_cta: B 5, CTA 144), which reach
// their claims right after their NORM items (CTA kProjDryCta, 145, after its dry PROJ unit), and
// the K tile's PROJ CTAs (tile kIdxHeads), after their split arrivals: every K item waits for those
// S CTAs' units anyway, so they absorb any K item no other CTA claimed. At every B of the segment
// at least B CTAs of the first kind exist (7 at B 5, 8 at B 6 .. 8).
// (qkfin_items runs only in a call with work, whose PROJ units are the CTAs below
// proj_units(kProjSplits); the CTA index is read from %ctaid, so no value stays live for this test)
__device__ __forceinline__ bool k_claimer(const BatchShape &s) {
  const int cta = int(blockIdx.x);
  return (cta >= kWarmIdleBase && cta < kGrid - 1 && cta != warm_idle_cta(s.n_requests)) ||
         (cta < proj_units(policy::kProjSplits) && cta % kTcTiles == kIdxHeads);
}
static_assert(kWarmIdleBase >= kProjHeads * policy::kProjSplits &&
                  kGrid - 2 - kWarmIdleBase >= m3batch::seg::ThisRange::kBMin,
              "the K-item claimers hold no PROJ unit; at B 5 seven of them besides CTA 144");
__device__ __forceinline__ void qkfin_items(const QkfinArgs &a, const BatchShape &s, int cta,
                                            int free0, int tid, uint8_t *scratch,
                                            const float *warm_src) {
  constexpr int kWarmItem = 1 << 30; // above every item index of the plan
  int item = -1, warm_h = -1;
  if (free0 > 0) {
    // the Q-head warm item on CTA warm_idle_cta(B) when it exists (B 5: CTA 144, idle from the
    // entry: no NORM item at any B, no PROJ unit, no other role before the call's dry SCORE unit),
    // else on fbase; the K-head warm item on fbase + 1
    const int warm_free = warm_idle_cta(s.n_requests);
    // fbase = max(free0, 17 B) (free0 with eight splits)
    const int fbase = imax(free0, kProjHeads * s.n_requests);
    if (cta == (warm_free >= 0 ? warm_free : fbase)) {
      item = kWarmItem;
      warm_h = 0;
    } else if (cta == fbase + 1) {
      item = kWarmItem;
      warm_h = kIdxHeads;
    }
  }
  // first a warm-up CTA's warm item, then the CTA's Q-head item from its split arrival's rank: read
  // behind a consumer barrier (thread kProjArrivalTid stored the rank after the PROJ unit's
  // consumer barrier). Then a K-item claimer's K-head items, one claim per step until the claims
  // run out (thread 0's claim, read behind a consumer barrier); one call site of qkfin_item for
  // every item (its code is the one the warm items bring into the L2)
#pragma unroll 1
  for (int step = 0;; ++step) {
    if (step == 1) {
      m3idx::consumer_sync();
      const int r = s_qk_item;
      // the CTA's PROJ unit is unit blockIdx.x: tile blockIdx.x % kTcTiles (proj_unit_decode); a Q
      // tile's rank only (the K tile's items are claimed)
      const int h = int(blockIdx.x) % kTcTiles;
      item = r >= 0 && r < s.n_requests && h != kIdxHeads ? r * kProjHeads + h : -1;
    }
    if (step >= 1 && item < 0) {
      if (!k_claimer(s)) // CTA-uniform
        break;
      // one claim on the call's QKFIN claim word (claim c < B: the K-head item of request c); a
      // relaxed load first and no atomic once the word is >= B
      m3idx::consumer_sync(); // every consumer read s_qk_item before this rewrite
      if (tid == 0) {
        const int B = s.n_requests;
        s_qk_item =
            int(m3idx::ld_relaxed_gpu(a.claim)) < B ? imin(int(atomicAdd(a.claim, 1u)), B) : B;
      }
      m3idx::consumer_sync();
      const int c = s_qk_item;
      if (c >= s.n_requests)
        break;
      item = c * kProjHeads + kIdxHeads;
    }
    if (item < 0)
      continue;
    const bool warm = item == kWarmItem;
    QkfinArgs w = a;
    if (warm) {
      w.part = warm_src;
      w.qk = reinterpret_cast<__nv_bfloat16 *>(scratch + kWarmQkOff);
      w.q_images = scratch + kWarmQImgOff;
      w.idx_tail = reinterpret_cast<__nv_bfloat16 *>(scratch + kWarmRingOff);
      w.ring_src = reinterpret_cast<const __nv_bfloat16 *>(warm_src);
      w.pool_ki = scratch + kWarmPoolOff;
      w.pool_ki_scales = scratch + kWarmPoolScaleOff;
    }
    // a Q-head item of the tile's last split arrival (rank S - 1, which runs an item only when
    // B = S) skips the item's poll
    qkfin_item(w, s, warm ? 0 : item / kProjHeads, warm ? warm_h : item % kProjHeads, tid, warm,
               !warm && item % kProjHeads != kIdxHeads && item / kProjHeads == a.splits - 1);
    if (warm) {
      // the warm item's generic shared-memory stores (op scratch [0, kWarmEnd)) precede the
      // async-proxy writes of the CTA's SCORE bulk copies into the same bytes (raw buffer 0, A
      // image 0): every writer fences, then the consumer barrier (as the dry units do)
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      m3idx::consumer_sync();
    }
    item = -1;
  }
}

} // namespace qkfin
} // namespace m3idxb
