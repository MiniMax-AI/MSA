#pragma once
// QKFIN of the rank-0 multi-request index kernel. Item (request b, head h), 17 x B items per call:
// once every PROJ split of (tile h, pass 8 b / 128) is stored (its split ticket holds S), the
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
  const float *part;         // [splits][kNCap][kIdxRows] PROJ partials
  uint32_t *stamp_tp;        // [kTcTiles][kTcMaxPasses]: = epoch, stored by the item (pass's first
                             // request, head = tile) after its acquire of the split ticket
  const uint32_t *ticket_tp; // [kTcTiles][kTcMaxPasses] PROJ split tickets: = splits when done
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
// The plan constants of head_row (the head's gamma, the position's rope pair): the real pass reads
// them on every lane before the item waits for its projection rows; a dry pass only prefetches
// them into L2 and uses zeros (head_consts below).
struct HeadConsts {
  float g[4], cs, sn;
};
// dry (a rehearsal): the head's gamma row and the position's rope row go into L2 by prefetches (a
// hint, no value: the real pass's loads of the same plan constants are then L2 hits) and the
// values are zeros, so that the dry pass does not wait for memory (its instructions are the point).
__device__ __forceinline__ void prefetch_l2_line(const void *p) {
  asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
}
__device__ __forceinline__ void head_consts(const QkfinArgs &a, int h, int pos, int lane,
                                            HeadConsts &k, bool dry) {
  const __nv_bfloat16 *gamma = h == kIdxHeads ? a.k_gamma : a.q_gamma;
  const float *rope = a.rope + size_t(pos) * kRopeCols;
  if (dry) {
    // the 256-B gamma row and the 256-B rope row: lanes 0 .. 3, one 128-B line each
    if (lane < 2)
      prefetch_l2_line(reinterpret_cast<const uint8_t *>(gamma) + 128 * lane);
    else if (lane < 4)
      prefetch_l2_line(reinterpret_cast<const uint8_t *>(rope) + 128 * (lane - 2));
#pragma unroll
    for (int i = 0; i < 4; ++i)
      k.g[i] = 0.f;
    k.cs = 0.f;
    k.sn = 0.f;
    return;
  }
#pragma unroll
  for (int i = 0; i < 4; ++i)
    k.g[i] = __bfloat162float(__ushort_as_bfloat16(
        __ldcg(reinterpret_cast<const unsigned short *>(gamma) + lane + 32 * i)));
  k.cs = __ldcg(rope + lane);
  k.sn = __ldcg(rope + lane + 32);
}
// row: the BF16 projection row of (token, head h) in shared memory (a rehearsal passes the dry row,
// kQkfinDryRowsBelow elements below the QKFIN rows: op scratch bytes no phase writes during the
// call; its values are discarded)
__device__ __forceinline__ void head_row(const QkfinArgs &a, const __nv_bfloat16 *row, int h,
                                         int lane, const HeadConsts &hc, float (&n)[4]) {
  const bool is_k = h == kIdxHeads;
  float v[4];
  const float (&g)[4] = hc.g;
  const float cs = hc.cs, sn = hc.sn;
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

// One warp: row m = 16 t + h of request b's Q image (dry: the same instructions, no store).
__device__ __forceinline__ void store_q_row(const QkfinArgs &a, int b, int t, int h, int lane,
                                            const float (&n)[4], bool dry) {
  const int m = t * kIdxHeads + h;
  uint8_t *img = a.q_images + size_t(b) * kQImageBytes;
  uint8_t *codes = img + uint32_t(m >> 3) * kOpSbo + uint32_t(m & 7) * 16u;
  uint8_t *scales = img + kQImgScaleOff + uint32_t(m) * 8u;
  // a rolled loop over the row's four 32-column quarters (one quarter's instructions: the item's
  // code is fetched from memory line by line in a cold call); n[i] by selects, no local memory
#pragma unroll 1
  for (int i = 0; i < 4; ++i) {
    const float ni = i == 0 ? n[0] : i == 1 ? n[1] : i == 2 ? n[2] : n[3];
    float amax = fabsf(ni);
#pragma unroll
    for (int d = 8; d >= 1; d >>= 1)
      amax = fmaxf(amax, __shfl_xor_sync(kFull, amax, d, 16));
    const uint32_t sf = compact_scale_bf16(amax);
    const uint32_t code = sf == 0u ? 0u : compact_code_bf16(ni, m3idx::e4m3_to_f32(sf));
    const uint32_t odd_code = __shfl_xor_sync(kFull, code, 1, 16);
    if ((lane & 1) == 0 && !dry)
      codes[uint32_t(i) * kOpLbo + uint32_t(lane >> 1)] =
          lnum_e2m1_pack(uint8_t(code), uint8_t(odd_code));
    if ((lane & 15) == 0 && !dry)
      scales[2 * i + (lane >> 4)] = uint8_t(sf);
  }
}

// Warps 0..3 (centroid r = warp): the compressed keys of block blk of request rid from its 16 ring
// rows (positions 16 blk ..), stored at the block's page slot (dry: the same instructions without
// the ring loads and the stores). Four sections: S1 the logits (dot products, the recovery path),
// S2 the softmax weights, S3 the centroid, S4 the codec and the stores. The real pass runs every
// section on every warp, in order. A dry pass (the rehearsal: its values are discarded) runs on
// warp w the sections w + 1 .. 4 only, so that the four warps fetch the sections' cold
// instructions as four concurrent streams instead of one (the item's longest code: a cold call
// fetches it from memory line by line); the skipped sections' outputs are zeros.
__device__ __forceinline__ void compress_block(const QkfinArgs &a, int rid, int blk, int lane,
                                               int warp, const float (&u)[4], int32_t table_entry,
                                               bool dry) {
  const int r = warp;
  const __nv_bfloat16 *ring = a.idx_tail + size_t(rid) * LNUM_POOL_RING * kIdxDim;
  float k[LNUM_POOL_WT][4];
#pragma unroll
  for (int j = 0; j < LNUM_POOL_WT; ++j) {
    const __nv_bfloat16 *row =
        ring + size_t(lnum_pool_ring_slot(kBlockTokens * blk + LNUM_POOL_WT * r + j)) * kIdxDim;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      // L2-coherent loads (ld.global.cg): ring rows of earlier calls and of this call's K item
      // (this CTA's stores, ordered by the consumer barrier above)
      k[j][i] = dry ? 0.f
                    : __bfloat162float(__ushort_as_bfloat16(
                          __ldcg(reinterpret_cast<const unsigned short *>(row) + lane + 32 * i)));
  }
  float t[LNUM_POOL_WT];
#pragma unroll
  for (int j = 0; j < LNUM_POOL_WT; ++j)
    t[j] = 0.f;
  if (!dry || warp == 0) { // S1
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
  } // S1
  float w[LNUM_POOL_WT];
#pragma unroll
  for (int j = 0; j < LNUM_POOL_WT; ++j)
    w[j] = 0.f;
  if (!dry || warp <= 1) { // S2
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
#pragma unroll
    for (int j = 0; j < LNUM_POOL_WT; ++j)
      w[j] = __shfl_sync(kFull, wj, j, 4);
  } // S2
  float c[4] = {0.f, 0.f, 0.f, 0.f};
  if (!dry || warp <= 2) { // S3
#pragma unroll
    for (int i = 0; i < 4; ++i)
      c[i] = lnum_bf16_to_f32(
          lnum_pool_bf16(lnum_pool_centroid_dim(w, k[0][i], k[1][i], k[2][i], k[3][i])));
  } // S3, then S4 on every warp
  const int64_t slot = m3batch::block_slot(table_entry, blk);
  uint8_t *crow = a.pool_ki + size_t(m3batch::ki_row(slot, r)) * 64;
  uint8_t *srow = a.pool_ki_scales + size_t(m3batch::ki_row(slot, r)) * 8;
  // rolled as store_q_row's codec (c[i] by selects)
#pragma unroll 1
  for (int i = 0; i < 4; ++i) {
    const float ci = i == 0 ? c[0] : i == 1 ? c[1] : i == 2 ? c[2] : c[3];
    float amax = fabsf(ci);
#pragma unroll
    for (int d = 8; d >= 1; d >>= 1)
      amax = fmaxf(amax, __shfl_xor_sync(kFull, amax, d, 16));
    const uint8_t sf = uint8_t(compact_scale_bf16(amax));
    const float us = m3idx::e4m3_to_f32(sf);
    const uint32_t code = sf == 0u ? 0u : compact_code_bf16(ci, us);
    const uint32_t odd_code = __shfl_xor_sync(kFull, code, 1, 16);
    const int g = 2 * i + (lane >> 4);
    if ((lane & 1) == 0 && !dry)
      crow[g * 8 + ((lane & 15) >> 1)] = lnum_e2m1_pack(uint8_t(code), uint8_t(odd_code));
    if ((lane & 15) == 0 && !dry)
      srow[g] = sf;
  }
}

// Named barrier of a QKFIN item's publication (K and Q items alike): the 256 consumer threads
// arrive after the item's stores (qkfin_item_body), producer warp 8 of the CTA waits and issues the
// item's publication (qkfin_publish: stamp_k of a K item; ticket_q and, for the request's sixteenth
// Q item, stamp_q of a Q item). Used once per call on each CTA that runs a QKFIN item (every item
// is static: at most one per CTA, the static_assert below); a dry pass never arrives.
constexpr int kBarKStamp = 8;
// The static QKFIN worker index of CTA cta (a bijection of 0 .. kGrid - 1): the CTAs without a PROJ
// unit from the last down (item i on CTA kGrid - 1 - i), then the PROJ CTAs from free0 - 1 down.
__device__ __forceinline__ int qkfin_worker(int cta, int free0) {
  const int top = free0;
  return cta >= free0 ? kGrid - 1 - cta
         : cta < top  ? (kGrid - free0) + (top - 1 - cta)
                      : (kGrid - free0) + top + (cta - top);
}
// Under the segment's range every QKFIN item is static (17 B <= kGrid): CTA cta runs at most one,
// its static item qkfin_worker(cta) when that is below 17 B.
static_assert(kProjHeads * SegRange::kBMax <= kGrid, "every QKFIN item of the segment is static");
// CTA cta's static QKFIN item (-1: none).
__device__ __forceinline__ int qkfin_item_of(int cta, int free0, int n_requests) {
  const int w = qkfin_worker(cta, free0);
  return w < kProjHeads * n_requests && w < kGrid ? w : -1;
}
// Producer warp 8 of a CTA that runs a QKFIN item (all 32 lanes): the item's publication on behalf
// of its consumers. They arrive on kBarKStamp once, after the item's stores (Q image rows, qk rows;
// a K item's ring rows and compressed keys): bar.arrive orders them before this warp's release,
// which is cumulative. Then lane 0: a K item (item < B) stores stamp_k[b] = epoch (st.release:
// the SCORE unit that holds the block acquires it); a Q item adds one to ticket_q[b]
// (atom.add.release: SCORE's signal, the release sequence) and the sixteenth publishes
// stamp_q[b] (fence.acquire + st.release), exactly the operations the item's tid 0 issued before.
// The consumers go on to SCORE without waiting for the release fence and the atomic's round trip.
// Liveness: the consumers reach the arrival after their item, which waits only for PROJ tickets.
__device__ __forceinline__ void qkfin_publish(uint32_t *stamp_k, uint32_t *ticket_q,
                                              uint32_t *stamp_q, int item, int n_requests,
                                              uint32_t epoch, int lane) {
  asm volatile("bar.sync %0, %1;" ::"n"(kBarKStamp), "n"(kConsumerThreads + 32) : "memory");
  if (lane == 0) {
    if (item < n_requests) {
      m3idx::st_release_gpu(stamp_k + item, epoch);
    } else {
      const int b = (item - n_requests) / kIdxHeads;
      const uint32_t old = m3idx::atom_add_release_gpu(ticket_q + b, 1u);
      if (old + 1u == uint32_t(kIdxHeads)) {
        m3idx::fence_acquire_gpu();
        m3idx::st_release_gpu(stamp_q + b, epoch);
      }
    }
  }
}

// All 256 consumer threads: item (b, h). dry (a rehearsal, the CTA's static item before its
// projection rows land): the item's instructions without the wait, without any global load (the
// plan constants the real pass loads first, the head's gamma and rope rows and, for a K item
// completing a block, the compression query and the block's table entry, are only prefetched into
// L2 with prefetch.global.L2: no value is read; the call's data, projection partials and rows and
// ring rows, is not touched), without any barrier, store, atomic or release; head_row reads the dry
// row below (shared memory). The real pass (dry = false) is the item itself. The dry pass's input
// row of head_row: kQkfinDryRowsBelow BF16 elements below the QKFIN rows, inside the op scratch
// bytes between the phase block and the QKFIN rows (static_assert in indexer_batch_body.cuh), which
// no phase writes during the call (generic reads only, values discarded).
constexpr int kQkfinDryRowsBelow = 512;
// srows: [kConsumerWarps][kIdxDim] BF16 shared rows, one per consumer warp: the real pass keeps
// the row it stores to qk there and head_row reads it (no global round trip; the same values).
// The item's body; its out-of-line copies are m3idxb::aq_qkfin_k (the K item) and aq_qkfin_q (the
// Q items), defined in indexer_batch_body.cuh.
__device__ __forceinline__ void qkfin_item_body(const QkfinArgs &a, const BatchShape &s, int b,
                                                int h, int tid, bool dry, __nv_bfloat16 *srows) {
  const int lane = tid & 31, warp = tid >> 5;
  static_assert(kConsumerWarps == kTokensPerRequest, "one consumer warp per token of a request");
  const bool is_k = h == kIdxHeads;
  const int t = warp, token = kTokensPerRequest * b + t;
  const int pass = (kTokensPerRequest * b) / kTcPassTokens;
  const int past = s.past[b], pos = past + t;
  // the item's plan constants first: the head's gamma and rope pair; for a K item completing a
  // block, the compression query and the block's table entry (plan inputs, written before the
  // call). The real pass loads them (the loads overlap its wait for the projection rows); a dry
  // pass only prefetches them into L2 (prefetch.global.L2, no value read) and uses zeros.
  HeadConsts hc;
  head_consts(a, h, pos, lane, hc, dry);
  const bool compress =
      is_k && lnum_pool_completes_block(past, kTokensPerRequest) && warp < LNUM_POOL_NC;
  float cq[4] = {0.f, 0.f, 0.f, 0.f};
  int32_t entry = 0;
  if (compress) {
    const int32_t *ep = a.block_tables + int64_t(s.rid[b]) * a.table_pitch +
                        m3batch::page_entry(lnum_pool_completed_block(past));
    if (dry) {
      // as head_consts: the compression query and the block's table entry into L2, zeros here
      if (lane < 2)
        prefetch_l2_line(reinterpret_cast<const uint8_t *>(a.compress_query) + 128 * lane);
      else if (lane == 2)
        prefetch_l2_line(ep);
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i)
        cq[i] = __bfloat162float(a.compress_query[lane + 32 * i]);
      entry = __ldcg(ep);
    }
  }
  // every split's partial of (tile h, pass) is stored (acquire by one thread, then the barrier)
  if (tid == 0 && !dry) {
    // the (tile, pass) ticket holds every split (relaxed polls, then fence.acquire: the release
    // sequence of the splits' atomics)
    const uint32_t *w = a.ticket_tp + size_t(h) * kTcMaxPasses + pass;
    while (m3idx::ld_relaxed_gpu(w) != uint32_t(a.splits)) {
    } // one thread per CTA: a tight poll (the split ticket is on the chain head)
    m3idx::fence_acquire_gpu();
  }
  // The dry pass has no data to order: it skips the item's CTA barriers, so its warps run
  // independently and each fetches its own part of the item's code (the split below). The real
  // pass runs every part in order behind every barrier.
  if (!dry)
    m3idx::consumer_sync();
  // the dry pass splits the item's code over the warps so that its instructions are fetched as
  // concurrent streams: warps 4..7 skip the head (split sum, row, head_row) and fetch the tail at
  // once (a Q item's store_q_row, a K item's ring row), while warps 0..3 run the head; for a K item
  // that completes a block the head moves to warps 4..7 (then the ring-row tail) and warps 0..3 go
  // straight to compress_block (the item's longest code); the real pass runs every part on every
  // warp
  const bool head = !dry || (is_k && lnum_pool_completes_block(past, kTokensPerRequest)
                                 ? warp >= kConsumerWarps / 2
                                 : warp < kConsumerWarps / 2);
  float n[4] = {0.f, 0.f, 0.f, 0.f};
  // split sum of the token's row of head h, stored as the BF16 projection row
  __nv_bfloat16 *row = a.qk + size_t(token) * kIdxRows + h * kIdxDim;
  __nv_bfloat16 *srow = srows + kIdxDim * warp;
  if (head) {
    // the split count is the policy constant (a.splits): the 4 x S partial loads of the lane's four
    // columns are ALL issued before the first sum (one memory round trip: the row stores below go
    // through generic / global pointers the compiler cannot separate from the partials, so loads
    // interleaved with them would wait for the previous column's sum); each sum keeps split order
    // from +0
    float pv[4][policy::kProjSplits];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int sp = 0; sp < policy::kProjSplits; ++sp)
        pv[i][sp] = dry ? 0.f
                        : __ldcg(a.part + (size_t(sp) * kNCap + size_t(token)) * kIdxRows +
                                 h * kIdxDim + lane + 32 * i);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float v = 0.f;
#pragma unroll
      for (int sp = 0; sp < policy::kProjSplits; ++sp)
        v = __fadd_rn(v, pv[i][sp]);
      const __nv_bfloat16 hb = __float2bfloat16_rn(v);
      if (!dry)
        row[lane + 32 * i] = hb;
      if (!dry)
        srow[lane + 32 * i] = hb; // the warp's own shared row (head_row's input of the real pass)
    }
    __syncwarp();
    // a dry pass reads the dry row instead (kQkfinDryRowsBelow below the QKFIN rows: op scratch
    // bytes no phase writes during the call, values discarded; no global load), never a warp's
    // srow, which a consumer warp's real pass may be writing while producer warp 9 rehearses
    head_row(a, dry ? srows - kQkfinDryRowsBelow : srow, h, lane, hc, n);
  }
  if (!is_k) {
    store_q_row(a, b, t, h, lane, n, dry);
  } else {
    __nv_bfloat16 *trow =
        a.idx_tail +
        (size_t(s.rid[b]) * LNUM_POOL_RING + size_t(lnum_pool_ring_slot(pos))) * kIdxDim;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      if (!dry)
        trow[lane + 32 * i] = __ushort_as_bfloat16(m3idx::f32_to_bf16_bits(n[i]));
    // the block's 16 ring rows are stored before warps 0..3 read them
    if (!dry)
      m3idx::consumer_sync();
    if (compress)
      compress_block(a, s.rid[b], lnum_pool_completed_block(past), lane, warp, cq, entry, dry);
  }
  // the item's rows are stored: its publication (the Q ticket, or the K stamp) is made by producer
  // warp 8 of this CTA (qkfin_publish): every consumer thread arrives on named barrier kBarKStamp
  // after its stores and goes on without waiting for the release fence or the atomic's round trip;
  // the (tile, pass) stamp (relaxed, no reader in the call) stays on tid 0
  if (!dry) {
    if (tid == 0 && kTokensPerRequest * b == kTcPassTokens * pass)
      m3idx::st_relaxed_gpu(a.stamp_tp + size_t(h) * kTcMaxPasses + pass, a.epoch);
    asm volatile("bar.arrive %0, %1;" ::"n"(kBarKStamp), "n"(kConsumerThreads + 32) : "memory");
  }
}

} // namespace qkfin
// The QKFIN item out of line (indexer_batch_body.cuh defines them: they read the CTA's phase block,
// the call's shape and the QKFIN rows at their shared-memory addresses, as the inlined item did).
__device__ __noinline__ void aq_qkfin_k(int b, int tid, bool dry);
__device__ __noinline__ void aq_qkfin_q(int b, int h, int tid, bool dry);
namespace qkfin {
static_assert(kIdxHeads == 16, "the Q heads are h & 15");

// All 256 consumer threads: the CTA's QKFIN item, item i = (request i / 17, head i % 17). Under the
// segment's range every item is static (17 B <= kGrid, static_assert above): item i runs on the CTA
// with qkfin_worker(cta) = i (the CTAs without a PROJ unit from the last down, then the PROJ CTAs
// from free0 - 1 down); no item is claimed (the QKFIN claim word of the call stays 0).
// srows: [kConsumerWarps][kIdxDim] BF16 shared rows (qkfin_item_body).
// srows are the CTA's QKFIN rows (the one call in indexer_batch_body.cuh): the out-of-line items
// aq_qkfin_k / aq_qkfin_q read the CTA's phase-block QKFIN arguments (p.qa) and those rows at
// their shared-memory addresses.
__device__ __forceinline__ void qkfin_items(const BatchShape &s, int cta, int free0, int tid,
                                            __nv_bfloat16 *srows) {
  const int B = s.n_requests;
  const int items = kProjHeads * B;
  // item i: the K item of request i for i < B (the longest items first), then the Q item (b, h) =
  // ((i - B) / 16, (i - B) % 16). Static item i < kGrid - free0 runs on CTA kGrid - 1 - i (the CTAs
  // without a PROJ unit, from the last down), the next ones on the PROJ CTAs (after their unit).
  static_assert(kProjHeads * SegRange::kBMax <= kGrid, "every item of the segment is static");
  // worker order: the CTAs without a PROJ unit, then the PROJ CTAs from free0 - 1 down (off the
  // PROJ CTAs that take the first static SCORE units and off the NORM token CTAs, which are the
  // lowest PROJ CTAs: norm::token_cta_of); a bijection of 0 .. kGrid - 1
  static_assert(
      kTokensPerRequest * SegRange::kBMax + 1 +
              (kProjHeads * SegRange::kBMax - (kGrid - proj_units(policy::kProjSplits))) <=
          proj_units(policy::kProjSplits),
      "the overflow items of the segment's B stay above the token CTAs");
  // The CTAs without a PROJ unit take the static items from the last CTA down (item i on CTA
  // kGrid - 1 - i): the K items (i < B, the longest: block compression) land on the highest logical
  // CTAs, which hold the fewest static SCORE units (unit j of CTA c is c + j kGrid) and are the
  // first-dispatched blocks without a PROJ unit (norm::logical_cta), so the CTAs that reach SCORE
  // last carry the shortest SCORE sequences.
  const int w = qkfin_worker(cta, free0);
  const int item = w < items ? w : -1;
  if (item < 0)
    return;
  // The real pass. A CTA without a PROJ unit rehearsed its item dry during the entry
  // (qkfin_rehearse_free, indexer_batch_body.cuh), so that the item's instructions are resident
  // (SM instruction cache, L2) when its projection rows land: in a cold call the first execution of
  // the item's code is otherwise a chain of instruction misses after the ticket. An overflow item
  // on a PROJ CTA is rehearsed by the CTA's producer warp 9 (qkfin_rehearse_overflow).
  if (item < B)
    aq_qkfin_k(item, tid, false);
  else
    aq_qkfin_q((item - B) / kIdxHeads, (item - B) % kIdxHeads, tid, false);
}

static_assert(SegRange::kBMax <= kGrid - proj_units(policy::kProjSplits),
              "every K item (items 0 .. B - 1) runs on a CTA without a PROJ unit");
// All 256 consumer threads of a CTA without a PROJ unit (compute calls), during the entry: the
// CTA's static QKFIN item once dry, through the same out-of-line copy as its real pass (aq_qkfin_k
// / aq_qkfin_q), so that its instructions are resident when its projection rows land. Every CTA
// without a PROJ unit has a static item at every B of the segment (kGrid - free0 <= 17 kBMin
// items). The caller has ordered the phase block's QKFIN arguments (phases_early) and the shape's
// n_requests / past / rid before it (barrier kBarQkfinEarly); the dry pass has no global load,
// store, atomic, wait or barrier (qkfin_item_body).
static_assert(kGrid - proj_units(policy::kProjSplits) <= kProjHeads * SegRange::kBMin,
              "every CTA without a PROJ unit has a static QKFIN item");
__device__ __forceinline__ void qkfin_rehearse_free(const BatchShape &s, int cta, int tid) {
  const int B = s.n_requests;
  const int item = qkfin_item_of(cta, proj_units(policy::kProjSplits), B);
  if (item < 0)
    return;
  if (item < B)
    aq_qkfin_k(item, tid, true);
  else
    aq_qkfin_q((item - B) / kIdxHeads, (item - B) % kIdxHeads, tid, true);
}
// Producer warp 9 (the PROJ B lane's warp, all 32 lanes) of a PROJ CTA whose static QKFIN item is
// an overflow Q item (item >= kGrid - free0, run by the CTA's consumers after its PROJ unit, which
// leaves them no time for qkfin_items' rehearsal): the item once dry, through the same out-of-line
// copy aq_qkfin_q, while the consumers run the PROJ unit, so that its instructions are resident in
// the SM when the consumers reach the real item. The warp passes tid = lane (consumer warp 0's
// view: it runs the item's head part of the split dry pass): a dry pass has no barrier, no wait, no
// global load (head_consts only prefetches the head's gamma and rope rows into L2: no value is
// read), no store (shared or global), no atomic and no release; head_row reads the dry row (op
// scratch bytes no phase writes during the call, never a consumer warp's srow); its values stay in
// registers. K items (item < B) never run on PROJ CTAs (static_assert above).
__device__ __forceinline__ void qkfin_rehearse_overflow(const BatchShape &s, int cta, int free0,
                                                        int lane) {
  const int B = s.n_requests;
  const int item = qkfin_item_of(cta, free0, B);
  if (cta < free0 && item >= B)
    aq_qkfin_q((item - B) / kIdxHeads, (item - B) % kIdxHeads, lane, true);
}

} // namespace qkfin
} // namespace m3idxb
