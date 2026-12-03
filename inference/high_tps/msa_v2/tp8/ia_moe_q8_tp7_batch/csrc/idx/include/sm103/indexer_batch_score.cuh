#pragma once
// SCORE of the rank-0 multi-request index kernel: the block keys of every scored request.
// Unit (request b, keys k0 .. k1 - 1 of one page), w = request_score_width keys (128 for a request
// with a streaming token, else the call's width 128 / 64 / 32), in the LPT order of the shape
// (score_unit_decode). One unit, all 256 consumer threads of a CTA:
//   loads (one thread): behind stamp_q[b] (and stamp_k[b] when the unit holds the block this step
//     completes), the unit's index-key rows of page bt[rid][k0 / 128] (codes and scales, two bulk
//     copies) and, when the CTA changes request, the request's Q image;
//   staging: the raw rows into the K-major core-matrix layout, the group-16 scales into tensor
//     memory (the Q scales once per request);
//   MMA: tcgen05 kind::mxf4nvf4 block16, D[16 t + h][n] = q(t, h) . k(n), M = 128, N = w, K = 128;
//   readout (token-major, as in the single-request stack): lane 16 c + h of warp quarter q holds
//     token t = 2 q + c, head h; per block the maximum over the four centroids and the sixteen
//     heads times the softmax scale; the u32 descending key at keys_t[block] (forced blocks of an
//     unforced selection: the top key), the token's coarse / fine histogram counts (128 < C <=
//     8192 only: compact 2048-bin fine row), the group maxima of 16 blocks (requests with a
//     streaming token).
// Blocks at or beyond the token's current block (b >= (past + t) / 16) score -inf; key rows of a
// unit beyond the request's completed blocks hold stale bytes whose D columns are never used.
// Readiness: each unit adds one to its request's SCORE ticket; the U_b-th sets stamp_s[b] = epoch
// and calls done(b) (one thread), where the call hands the request's TOPK units on.
// Tensor memory: the caller's 512-column allocation (D round buffers at columns 0 / 128, the Q
// scales at 256, two rounds of key scales at 264 / 272); the op scratch map is below.
#include <cuda_bf16.h>

#include "indexer_batch_shape.cuh"
#include "indexer_ia_layer_numerics_cidx.cuh"
#include "indexer_ia_m3_quant.cuh"
#include "indexer_ia_m3_sync.cuh"
#include "indexer_tc_common.cuh"

namespace m3idxb {
namespace score {

constexpr unsigned kFull = 0xffffffffu;
constexpr int kTileKeys = 128;
constexpr int kRowsPerBlock = kIdxCentroids;
constexpr uint32_t kOpLbo = kTileKeys * 16;
constexpr uint32_t kOpSbo = 128;
constexpr uint32_t kOpCodeBytes = kTileKeys * 64;
constexpr uint32_t kQImgScaleOff = kOpCodeBytes;
static_assert(kQImgScaleOff + kTileKeys * 8 == kQImageBytes &&
                  kIdxHeads * kTokensPerRequest == kTileKeys,
              "the Q image: one 128-row NVFP4 operand, row 16 t + h");
static_assert(kRowsPerBlock == 4 && kTileKeys == kRowsPerBlock * kPageBlocks,
              "a 128-key tile is one page of 32 blocks x 4 centroids");
constexpr uint32_t kIdxSmScaleBits = 0x3E0293EEu; // 1/sqrt(128) in base 2

// Op scratch of a SCORE unit (offsets from the op scratch base).
constexpr uint32_t kRawOff = 0;                   // raw key rows [128][64 B]
constexpr uint32_t kRawScaleOff = kRawOff + 8192; //   then their scales [128][8 B]
constexpr uint32_t kAOff = 10240;                 // the Q image (9216 B)
constexpr uint32_t kBOff = kAOff + kQImageBytes;  // the key tile, core-matrix layout (8192 B)
constexpr uint32_t kScratchEnd = kBOff + kOpCodeBytes;
static_assert(kAOff % 1024 == 0 && kBOff % 1024 == 0 && kScratchEnd <= m3ia::kOpScratchBytes,
              "SCORE op scratch");

// ---- tcgen05 helpers (as in the single-request stack's
// ia_moe_q8_tp7/csrc/include/sm103/indexer_ia_idx_ops.cuh) ----
__device__ __forceinline__ uint64_t smem_desc_kmajor(uint32_t addr) {
  return uint64_t((addr & 0x3FFFFu) >> 4) | (uint64_t(kOpLbo >> 4) << 16) |
         (uint64_t(kOpSbo >> 4) << 32) | (uint64_t(1) << 46);
}
constexpr uint32_t kDescKStep = (2u * kOpLbo) >> 4;
constexpr uint32_t kTmemDStride = kTileKeys;
constexpr uint32_t kTmemSfaCol = 2 * kTmemDStride;
constexpr uint32_t kTmemSfStepCols = kTileKeys / 32;
constexpr uint32_t kTmemSfbCol = kTmemSfaCol + 2 * kTmemSfStepCols;
constexpr uint32_t kTmemSfbStride = 2 * kTmemSfStepCols;
constexpr uint32_t kTmemCols = 512;
static_assert(kTmemSfbCol + 2 * kTmemSfbStride <= kTmemCols, "SCORE tensor memory");
__host__ __device__ constexpr uint32_t idesc_nvf4(int n) {
  return (1u << 7) | (1u << 10) | (uint32_t(n >> 3) << 17) | (1u << 27);
}
__device__ __forceinline__ void umma_nvf4(uint32_t d_tmem, uint64_t adesc, uint64_t bdesc,
                                          uint32_t idesc, uint32_t sfa, uint32_t sfb, bool acc) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %6, 0;\n\t"
               "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 "
               "[%0], %1, %2, %3, [%4], [%5], p;\n\t}" ::"r"(d_tmem),
               "l"(adesc), "l"(bdesc), "r"(idesc), "r"(sfa), "r"(sfb), "r"(uint32_t(acc))
               : "memory");
}
using m3idxtc::attn::tc_commit;
using m3idxtc::attn::tc_fence_after;
using m3idxtc::attn::tc_fence_before;
using m3idxtc::attn::tc_ld_wait;
__device__ __forceinline__ void tmem_ld16(uint32_t taddr, float (&r)[16]) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
               : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]), "=f"(r[4]), "=f"(r[5]), "=f"(r[6]),
                 "=f"(r[7]), "=f"(r[8]), "=f"(r[9]), "=f"(r[10]), "=f"(r[11]), "=f"(r[12]),
                 "=f"(r[13]), "=f"(r[14]), "=f"(r[15])
               : "r"(taddr));
}
template <int kN>
__device__ __forceinline__ void tmem_st_scales(uint32_t taddr, const uint32_t (&v)[kN]) {
  static_assert(kN == 1 || kN == 2 || kN == 4, "scale columns per K step: N / 32");
  if constexpr (kN == 1)
    asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0], {%1};" ::"r"(taddr), "r"(v[0])
                 : "memory");
  else if constexpr (kN == 2)
    asm volatile("tcgen05.st.sync.aligned.32x32b.x2.b32 [%0], {%1,%2};" ::"r"(taddr), "r"(v[0]),
                 "r"(v[1])
                 : "memory");
  else
    asm volatile("tcgen05.st.sync.aligned.32x32b.x4.b32 [%0], {%1,%2,%3,%4};" ::"r"(taddr),
                 "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3])
                 : "memory");
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
}
__host__ __device__ __forceinline__ uint32_t f32_desc_key(float v) {
  uint32_t b;
#ifdef __CUDA_ARCH__
  b = __float_as_uint(v);
#else
  __builtin_memcpy(&b, &v, 4);
#endif
  if (b == 0x80000000u)
    b = 0u;
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
constexpr uint32_t kTopKey = 0xff800000u; // the key of a forced block of an unforced selection

// The forced windows of a row of `count` blocks (the single-request stack's force_plan).
struct ForcePlan {
  int nb, ne;
  int select_forced;
};
__host__ __device__ __forceinline__ ForcePlan force_plan(int count, int fb, int fe) {
  ForcePlan p;
  p.nb = imin(fb > 0 ? fb : 0, count);
  p.ne = count - (fe > 0 ? fe : 0);
  if (p.ne < 0)
    p.ne = 0;
  if (p.ne < p.nb)
    p.ne = p.nb;
  const int forced = count - (p.ne - p.nb);
  p.select_forced = forced > kTopK;
  return p;
}

struct ScoreArgs {
  const uint8_t *q_images;       // [kMaxB][kQImageBytes]
  const uint8_t *pool_ki;        // the layer's index-key codes [32 S][4][64]
  const uint8_t *pool_ki_scales; //   and scales [32 S][4][8]
  const int32_t *block_tables;   // [max_requests][table_pitch]
  int table_pitch;
  uint32_t *keys;      // the key region; request b at key_prefix[b], token t + t stride
  uint32_t *group_max; // [kNCap][sum_stride]
  int64_t sum_stride;
  uint32_t *coarse; // [kNCap][256]
  uint32_t *fine;   // [kNCap][2048]
  const uint32_t *stamp_q, *stamp_k;
  uint32_t *ticket_s; // [kMaxB] units of the call, reset by the last
  uint32_t *stamp_s;  // [kMaxB]
  uint32_t *claim;    // SCORE claim word of the call
  uint32_t epoch;
  int force_begin, force_end;
};

// Per-CTA state of the SCORE phase.
// The barriers live in static shared memory (other phases of the CTA reuse the op scratch);
// another phase that writes the op scratch invalidates the staged Q image (cur_req = -1).
struct ScoreCta {
  uint32_t tmem;   // the CTA's tensor memory base
  uint32_t base_s; // op scratch base (shared address)
  uint32_t bar_s;  // three mbarriers (static shared): loads, MMA round buffers 0 and 1
  uint32_t loads;  // completed load-barrier phases
  uint32_t rounds; // MMA rounds issued
  int cur_req;     // request whose Q image and scales are staged (-1: none)
};

// One thread, before the first unit (then a consumer barrier): the barriers.
__device__ __forceinline__ void score_init_barriers(const ScoreCta &c) {
  m3idx::mbar_init(c.bar_s, 1);
  m3idx::mbar_init(c.bar_s + 8, 1);
  m3idx::mbar_init(c.bar_s + 16, 1);
  m3idx::mbar_fence_init();
}

// The token row of lane's token in a unit of request b.
struct ScoreRow {
  uint32_t *keys_t, *sum_t, *coarse_t, *fine_t;
  int nb, ne, select_forced;
  int bs_t;    // the token's current block: blocks >= bs_t score -inf
  int c_t;     // visible blocks
  int nblocks; // the request's blocks (keys stored below)
  bool count;  // histogram row counted
};
__device__ __forceinline__ ScoreRow score_row(const ScoreArgs &a, const BatchShape &s, int b,
                                              int t) {
  const int past = s.past[b], tok = kTokensPerRequest * b + t;
  ScoreRow r;
  r.c_t = token_blocks(past, t);
  r.bs_t = (past + t) / kBlockTokens;
  r.nblocks = m3batch::blocks_of(past);
  const ForcePlan fp = force_plan(r.c_t, a.force_begin, a.force_end);
  r.nb = fp.nb;
  r.ne = fp.ne;
  r.select_forced = fp.select_forced;
  r.count = token_counted(r.c_t);
  r.keys_t = a.keys + s.key_prefix[b] + int64_t(t) * m3batch::score_stride(past);
  r.sum_t = request_any_long(past) ? a.group_max + int64_t(tok) * a.sum_stride : nullptr;
  r.coarse_t = a.coarse + size_t(tok) * kCoarseBins;
  r.fine_t = a.fine + size_t(tok) * kFineCompactBins;
  return r;
}

__device__ __forceinline__ void store_and_count(const ScoreRow &r, float v, int b, bool pub,
                                                int lane) {
  const bool forced = b < r.nb || b >= r.ne;
  const uint32_t key = f32_desc_key(v);
  if (pub)
    r.keys_t[b] = (forced && !r.select_forced) ? kTopKey : key;
  // every lane takes part in the match (the two tokens of a warp may differ in counting)
  const bool cnt = r.count && pub && b < r.c_t && forced == bool(r.select_forced);
  const uint32_t tag = cnt ? ((uint32_t(lane >> 4) << 8) | (key >> 24)) : 0xffffffffu;
  const uint32_t peers = __match_any_sync(kFull, tag);
  if (cnt && __ffs(peers) - 1 == lane)
    m3idx::red_relaxed_gpu_add(r.coarse_t + (key >> 24), uint32_t(__popc(peers)));
  if (cnt)
    m3idx::red_relaxed_gpu_add(r.fine_t + ((key >> 16) & uint32_t(kFineCompactBins - 1)), 1u);
}

template <int kColumns>
__device__ __forceinline__ float head_reduce_scatter(const float (&v)[kColumns], int lane) {
  if constexpr (kColumns == 1) {
    return v[0];
  } else {
    constexpr int kHalf = kColumns / 2;
    const bool upper = (lane & kHalf) != 0;
    float next[kHalf];
#pragma unroll
    for (int j = 0; j < kHalf; ++j) {
      const float keep = upper ? v[j + kHalf] : v[j];
      const float send = upper ? v[j] : v[j + kHalf];
      next[j] = fmaxf(keep, __shfl_xor_sync(kFull, send, kHalf, 16));
    }
    return head_reduce_scatter(next, lane);
  }
}
__device__ __forceinline__ float scaled(float mb, bool visible) {
  const float score = __fmul_rn(mb, __uint_as_float(kIdxSmScaleBits));
  return visible ? __half2float(__float2half_rn(fminf(fmaxf(score, -65504.f), 65504.f))) : -INFINITY;
}

// One warp: its kChunks x 16 D columns (keys key0 ..) of the round buffer at taddr.
template <int kChunks>
__device__ __forceinline__ void readout(const ScoreRow &r, uint32_t taddr, int key0, int lane) {
  static_assert(kChunks == 1 || kChunks == 2 || kChunks == 4, "16-column chunks per warp");
  float d[kChunks][16];
#pragma unroll
  for (int c = 0; c < kChunks; ++c)
    tmem_ld16(taddr + 16u * c, d[c]);
  tc_ld_wait();
  const int sel = lane & 15, b0 = key0 / kRowsPerBlock;
  if constexpr (kChunks == 4) {
    float maxima[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      const float *rc = d[k >> 2];
      const int j0 = 4 * (k & 3);
      maxima[k] = fmaxf(fmaxf(rc[j0], rc[j0 + 1]), fmaxf(rc[j0 + 2], rc[j0 + 3]));
    }
    const int b = b0 + sel;
    const float mine = scaled(head_reduce_scatter(maxima, lane), b < r.bs_t);
    store_and_count(r, mine, b, b < r.nblocks, lane);
    // the group of 16 blocks b0 .. b0 + 15 (b0 is a multiple of 16)
    const bool forced = b < r.nb || b >= r.ne;
    uint32_t gk =
        b < r.nblocks ? ((forced && !r.select_forced) ? kTopKey : f32_desc_key(mine)) : 0u;
#pragma unroll
    for (int o = 8; o >= 1; o >>= 1) {
      const uint32_t other = __shfl_xor_sync(kFull, gk, o);
      gk = gk > other ? gk : other;
    }
    if (r.sum_t != nullptr && sel == 0 && b < r.nblocks)
      r.sum_t[b / kIdxSumBlocks] = gk;
  } else {
    constexpr int kBlocks = 4 * kChunks;
    float mine = -INFINITY;
#pragma unroll
    for (int k = 0; k < kBlocks; ++k) {
      const float *rc = d[k >> 2];
      const int j0 = 4 * (k & 3);
      float v = fmaxf(fmaxf(rc[j0], rc[j0 + 1]), fmaxf(rc[j0 + 2], rc[j0 + 3]));
#pragma unroll
      for (int o = 1; o <= 8; o <<= 1)
        v = fmaxf(v, __shfl_xor_sync(kFull, v, o));
      if (sel == k)
        mine = scaled(v, b0 + k < r.bs_t);
    }
    const int b = b0 + sel;
    store_and_count(r, mine, b, sel < kBlocks && b < r.nblocks, lane);
  }
}

// All consumer threads: the raw key rows into the core-matrix layout (the conflict-free mapping of
// the single-request stack) and the key scales of one K step per warp into tensor memory.
template <int kTK>
__device__ __forceinline__ void stage_keys(const ScoreCta &c, uint32_t sfb, int tid) {
  constexpr int kChunks = kTK * 4;
  const uint32_t raw_s = c.base_s + kRawOff, b_s = c.base_s + kBOff;
#pragma unroll
  for (int j = 0; j < (kChunks + kConsumerThreads - 1) / kConsumerThreads; ++j) {
    const int i = tid + j * kConsumerThreads;
    if (i < kChunks) {
      const int lo = i & 7;
      const int n = ((i >> 5) << 3) | lo, kc = ((lo >> 1) + (i >> 3)) & 3;
      m3idx::sts_128(b_s + uint32_t(kc) * kOpLbo + uint32_t(n >> 3) * kOpSbo +
                         uint32_t(n & 7) * 16u,
                     m3idx::lds_128(raw_s + uint32_t(n) * 64u + uint32_t(kc) * 16u));
    }
  }
  m3idx::fence_proxy_async();
  const int lane = tid & 31, warp = tid >> 5;
  const uint32_t step = uint32_t(warp >> 2);
  uint32_t v[kTK / 32];
#pragma unroll
  for (int k = 0; k < kTK / 32; ++k)
    v[k] = m3idx::lds_u32(c.base_s + kRawScaleOff + uint32_t(32 * k + lane) * 8u + 4u * step);
  tmem_st_scales<kTK / 32>(sfb + ((uint32_t(warp & 3) * 32u) << 16) + step * kTmemSfStepCols, v);
  tc_fence_before();
}
__device__ __forceinline__ void stage_q_scales(const ScoreCta &c, int tid) {
  const int lane = tid & 31, warp = tid >> 5;
  const uint32_t step = uint32_t(warp >> 2);
  uint32_t v[4];
#pragma unroll
  for (int k = 0; k < 4; ++k)
    v[k] =
        m3idx::lds_u32(c.base_s + kAOff + kQImgScaleOff + uint32_t(32 * k + lane) * 8u + 4u * step);
  tmem_st_scales<4>(
      c.tmem + kTmemSfaCol + ((uint32_t(warp & 3) * 32u) << 16) + step * kTmemSfStepCols, v);
  tc_fence_before();
}

template <int kTK>
__device__ __forceinline__ void unit_mma_readout(const ScoreArgs &a, const BatchShape &s,
                                                 ScoreCta &c, int b, int key0, int tid) {
  const int lane = tid & 31, warp = tid >> 5;
  const uint32_t q = c.rounds & 1u;
  stage_keys<kTK>(c, c.tmem + kTmemSfbCol + q * kTmemSfbStride, tid);
  m3idx::consumer_sync();
  if (tid == 0) {
    tc_fence_after();
    const uint64_t adesc = smem_desc_kmajor(c.base_s + kAOff),
                   bdesc = smem_desc_kmajor(c.base_s + kBOff);
#pragma unroll
    for (int ks = 0; ks < 2; ++ks)
      umma_nvf4(c.tmem + q * kTmemDStride, adesc + kDescKStep * ks, bdesc + kDescKStep * ks,
                idesc_nvf4(kTK), c.tmem + kTmemSfaCol + kTmemSfStepCols * ks,
                c.tmem + kTmemSfbCol + q * kTmemSfbStride + kTmemSfStepCols * ks, ks != 0);
    tc_commit(c.bar_s + 8u + q * 8u);
  }
  m3idx::mbar_wait(c.bar_s + 8u + q * 8u, (c.rounds >> 1) & 1u);
  ++c.rounds;
  tc_fence_after();
  const ScoreRow r = score_row(a, s, b, 2 * (warp & 3) + (lane >> 4));
  const uint32_t col = uint32_t(warp >> 2) * uint32_t(kTK / 2);
  readout<kTK / 32>(r, c.tmem + ((uint32_t(warp & 3) * 32u) << 16) + q * kTmemDStride + col,
                    key0 + int(col), lane);
  tc_fence_before();
}

// All 256 consumer threads: unit u.
template <class Done>
__device__ __forceinline__ void score_unit(const ScoreArgs &a, const BatchShape &s, ScoreCta &c,
                                           int u, int tid, Done &&done) {
  const ScoreUnit su = score_unit_decode(s, u);
  const int b = su.request, past = s.past[b];
  const int w = request_score_width(past, s.score_width);
  const int nrows = su.key_end - su.key_begin;
  const bool new_req = c.cur_req != b;
  if (tid == 0) {
    while (m3idx::ld_acquire_gpu(a.stamp_q + b) != a.epoch)
      __nanosleep(64);
    // the block this step completes (stored by the K head's QKFIN item)
    const int blk = past / kBlockTokens;
    if (lnum_pool_completes_block(past, kTokensPerRequest) && su.key_begin <= kRowsPerBlock * blk &&
        kRowsPerBlock * blk < su.key_end)
      while (m3idx::ld_acquire_gpu(a.stamp_k + b) != a.epoch)
        __nanosleep(64);
    asm volatile("fence.proxy.async.global;" ::: "memory");
    const int slot = __ldcg(a.block_tables + size_t(s.rid[b]) * a.table_pitch + su.page);
    const size_t row0 = size_t(slot) * kTileKeys + size_t(su.key_begin % kTileKeys);
    const uint32_t bar = c.bar_s;
    m3idx::mbar_arrive_expect_tx(bar, uint32_t(nrows) * 72u + (new_req ? kQImageBytes : 0u));
    m3idx::bulk_g2s(c.base_s + kRawOff, a.pool_ki + row0 * 64, uint32_t(nrows) * 64u, bar);
    m3idx::bulk_g2s(c.base_s + kRawScaleOff, a.pool_ki_scales + row0 * 8, uint32_t(nrows) * 8u,
                    bar);
    if (new_req)
      m3idx::bulk_g2s(c.base_s + kAOff, a.q_images + size_t(b) * kQImageBytes, kQImageBytes, bar);
  }
  m3idx::mbar_wait(c.bar_s, c.loads & 1u);
  ++c.loads;
  if (new_req)
    stage_q_scales(c, tid);
  if (w == 128)
    unit_mma_readout<128>(a, s, c, b, su.key_begin, tid);
  else if (w == 64)
    unit_mma_readout<64>(a, s, c, b, su.key_begin, tid);
  else
    unit_mma_readout<32>(a, s, c, b, su.key_begin, tid);
  c.cur_req = b;
  // the unit's keys, counts and group maxima are stored: the request's SCORE ticket
  m3idx::consumer_sync();
  if (tid == 0) {
    const uint32_t units = uint32_t(request_score_units(past, s.score_width));
    const uint32_t old = m3idx::atom_add_release_gpu(a.ticket_s + b, 1u);
    if (old + 1u == units) {
      m3idx::fence_acquire_gpu();
      m3idx::st_relaxed_gpu(a.ticket_s + b, 0u);
      m3idx::st_release_gpu(a.stamp_s + b, a.epoch);
      done(b);
    }
  }
}

// All 256 consumer threads: the call's SCORE units. Worker wi < U = min(workers, units) starts
// with unit wi; every worker then claims units U + claim until the table is empty.
template <class Done>
__device__ __forceinline__ void score_units(const ScoreArgs &a, const BatchShape &s, ScoreCta &c,
                                            int wi, int workers, int tid, Done &&done) {
  __shared__ int s_unit;
  const int units = s.score_units;
  const int base = imin(workers, units);
  int u = wi >= 0 && wi < base ? wi : -1;
#pragma unroll 1
  for (;;) {
    if (u < 0) {
      if (tid == 0)
        s_unit = base + int(atomicAdd(a.claim, 1u));
      m3idx::consumer_sync();
      u = s_unit;
    }
    if (u >= units)
      break;
    score_unit(a, s, c, u, tid, done);
    u = -1;
  }
}

// All 256 consumer threads, one claim step of worker wi: its static unit wi < U = min(workers,
// units) the first time, then units U + claim; a value >= s.score_units means the table is empty
// (the caller stops claiming).
__device__ __forceinline__ int score_next(const ScoreArgs &a, const BatchShape &s, int wi,
                                          int workers, bool &static_taken, int tid) {
  __shared__ int s_unit;
  const int base = imin(workers, s.score_units);
  if (!static_taken) {
    static_taken = true;
    if (wi >= 0 && wi < base)
      return wi;
  }
  if (tid == 0)
    s_unit = base + int(atomicAdd(a.claim, 1u));
  m3idx::consumer_sync();
  const int u = s_unit;
  m3idx::consumer_sync();
  return u;
}

} // namespace score
} // namespace m3idxb
