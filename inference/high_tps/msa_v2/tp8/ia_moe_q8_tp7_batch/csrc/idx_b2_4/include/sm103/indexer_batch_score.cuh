#pragma once
// SCORE of the rank-0 multi-request index kernel: the block keys of every scored request.
// Unit (request b, keys k0 .. k1 - 1 of one page, or of two consecutive pages for the 256-key
// width), w = request_score_width keys (128 for a request with a streaming token, else the call's
// width 256 / 128 / 64 / 32), in the LPT order of the shape (score_unit_decode). One unit, all 256
// consumer threads of a CTA:
//   loads (one thread): the unit's index-key rows of page bt[rid][k0 / 128] (and of page
//     bt[rid][k0 / 128 + 1] for a two-page unit; codes and scales, two bulk copies per page, one
//     barrier; behind stamp_k[b] when the unit holds the block this step completes, else at once:
//     earlier calls stored them) and, when the CTA changes request, the request's Q image behind
//     the Q ticket's count (16);
//   staging: the raw rows into the K-major core-matrix layout, the group-16 scales into tensor
//     memory (the Q scales once per request);
//   MMA: tcgen05 kind::mxf4nvf4 block16, D[16 t + h][n] = q(t, h) . k(n), M = 128, N = w, K = 128
//     (each D element the same K = 128 dot product for every N: the keys do not depend on w);
//   readout (token-major, as in the single-request stack): lane 16 c + h of warp quarter q holds
//     token t = 2 q + c, head h; per block the maximum over the four centroids and the sixteen
//     heads times the softmax scale; the u32 descending key at keys_t[block] (forced blocks of an
//     unforced selection: the top key), the token's coarse / fine histogram counts (256 < C <=
//     kCompactMaxBlocks = 16384 only: compact 2048-bin fine row), the group maxima of 16 blocks
//     (requests with a streaming token, C > kCompactMaxBlocks).
// Blocks at or beyond the token's current block (b >= (past + t) / 16) score -inf; key rows of a
// unit beyond the request's completed blocks hold stale bytes whose D columns are never used.
// Readiness: each unit adds one to its request's SCORE ticket (warp 8's arrivals,
// score_ticket_helper); the ticket reaching U_b (the request's unit count) makes the request's TOPK
// units claimable (topk_claim reads the tickets, then fence.acquire); the U_b-th arrival also sets
// stamp_s[b] = epoch with st.release (no reader in the call), then calls done(b) (one thread; this
// kernel passes an empty hook).
// Tensor memory: the caller's 512-column allocation (D round buffers at columns 0 / 128, the Q
// scales at 256, two rounds of key scales at 264 / 272; a two-page unit: one D buffer at columns
// 0 .. 255 and its key scales at 264 .. 279); the op scratch map is below.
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
// A unit holds at most kMaxUnitKeys = two pages of keys (score width 256; 128 / 64 / 32: one page).
constexpr int kMaxUnitKeys = kScoreMaxWidth;
static_assert(kMaxUnitKeys == 2 * kTileKeys, "a unit spans at most two pages");
constexpr uint32_t kRawOff = 0; // (unused: the raw rows live in kRawBufOff)
constexpr uint32_t kRawScaleOff =
    kRawOff + uint32_t(kMaxUnitKeys) * 64u;      //   raw scales after the codes of a buffer
constexpr uint32_t kAOff = 10240;                // the Q image (9216 B)
constexpr uint32_t kBOff = kAOff + kQImageBytes; // the key tile, core-matrix layout (<= 16 KiB)
constexpr uint32_t kScratchEnd = kBOff + uint32_t(kMaxUnitKeys) * 64u;
static_assert(kAOff % 1024 == 0 && kBOff % 1024 == 0 && kScratchEnd <= m3ia::kOpScratchBytes,
              "SCORE op scratch");
// The raw key rows of the CTA's static unit sequence: two buffers (unit j of the sequence in buffer
// j & 1: codes [256][64 B], then scales [256][8 B]) in the PROJ ring's bytes (dyn +
// kOpScratchBytes). Those bytes are free once the CTA's PROJ unit is consumed (index_tail follows
// it: every ring page's MMAs completed, observed through their commits) and on a CTA without a PROJ
// unit; TOPK, QKFIN and the phase block use the op scratch only, so a buffer holding the next
// unit's rows survives everything that runs between two SCORE units.
constexpr uint32_t kRawBufOff = m3ia::kOpScratchBytes;
constexpr uint32_t kRawBufStride = uint32_t(kMaxUnitKeys) * 72u;
static_assert(kRawBufOff % 1024 == 0 && kRawScaleOff + kMaxUnitKeys * 8 <= kRawBufStride &&
                  kRawBufStride % 1024 == 0 &&
                  kRawBufOff + 2 * kRawBufStride <= m3ia::kDynamicSmemBytes,
              "two SCORE raw buffers in the PROJ ring's bytes");
// The SCORE barriers (static shared, kScoreBars words): the Q image loads, the MMA round buffers 0
// and 1, the key loads of raw buffers 0 and 1.
constexpr int kScoreBars = 5;
constexpr uint32_t kBarQ = 0, kBarKeys = 24;

// ---- tcgen05 helpers (as in the single-request stack's
// ia_moe_q8_tp7/csrc/include/sm103/indexer_ia_idx_ops.cuh) ----
__device__ __forceinline__ uint64_t smem_desc_kmajor(uint32_t addr) {
  return uint64_t((addr & 0x3FFFFu) >> 4) | (uint64_t(kOpLbo >> 4) << 16) |
         (uint64_t(kOpSbo >> 4) << 32) | (uint64_t(1) << 46);
}
constexpr uint32_t kDescKStep = (2u * kOpLbo) >> 4;
__device__ __forceinline__ uint64_t smem_desc_kmajor_lbo(uint32_t addr, uint32_t lbo) {
  return uint64_t((addr & 0x3FFFFu) >> 4) | (uint64_t(lbo >> 4) << 16) |
         (uint64_t(kOpSbo >> 4) << 32) | (uint64_t(1) << 46);
}
// The key tile of a unit of kTK keys: K-major core matrices, K chunk kc at kc x b_lbo (the 128-row
// tile's 2048 B for kTK <= 128, kTK x 16 for the two-page tile).
template <int kTK> constexpr uint32_t b_lbo() {
  return kTK > kTileKeys ? uint32_t(kTK) * 16u : kOpLbo;
}
constexpr uint32_t kTmemDStride = kTileKeys;
constexpr uint32_t kTmemSfaCol = 2 * kTmemDStride;
constexpr uint32_t kTmemSfStepCols = kTileKeys / 32;
constexpr uint32_t kTmemSfbCol = kTmemSfaCol + 2 * kTmemSfStepCols;
constexpr uint32_t kTmemSfbStride = 2 * kTmemSfStepCols;
constexpr uint32_t kTmemCols = 512;
static_assert(kTmemSfbCol + 2 * kTmemSfbStride <= kTmemCols, "SCORE tensor memory");
// A two-page unit (kTK = 256): ONE round buffer, D at columns [0, 256) and its key scales at
// kTmemSfbCol (kTK / 32 columns per K step): the CTA's units run strictly in turn (a unit's readout
// and its tc_fence_before precede the consumer barrier ahead of the next unit's MMAs, and the next
// unit's scale stores follow the wait for this unit's MMAs), so the round buffers of the one-page
// units and the single buffer of the two-page units never hold two live units.
template <int kTK> constexpr uint32_t tmem_d_col(uint32_t q) {
  return kTK > kTileKeys ? 0u : q * kTmemDStride;
}
template <int kTK> constexpr uint32_t tmem_sfb_col(uint32_t q) {
  return kTK > kTileKeys ? kTmemSfbCol : kTmemSfbCol + q * kTmemSfbStride;
}
template <int kTK> constexpr uint32_t tmem_sfb_step() {
  return kTK > kTileKeys ? uint32_t(kTK / 32) : kTmemSfStepCols;
}
static_assert(tmem_d_col<256>(1) + 256 <= kTmemSfaCol &&
                  kTmemSfbCol + 2 * tmem_sfb_step<256>() <= kTmemCols,
              "the two-page unit's accumulator and key scales lie inside the allocation");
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
// One lane of the (converged) warp: elect.sync.
__device__ __forceinline__ bool score_elect_one() {
  uint32_t pred;
  asm volatile("{\n\t.reg .pred P;\n\telect.sync _|P, 0xffffffff;\n\tselp.u32 %0, 1, 0, P;\n\t}"
               : "=r"(pred));
  return pred != 0u;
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
  static_assert(kN == 1 || kN == 2 || kN == 4 || kN == 8, "scale columns per K step: N / 32");
  if constexpr (kN == 1)
    asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0], {%1};" ::"r"(taddr), "r"(v[0])
                 : "memory");
  else if constexpr (kN == 2)
    asm volatile("tcgen05.st.sync.aligned.32x32b.x2.b32 [%0], {%1,%2};" ::"r"(taddr), "r"(v[0]),
                 "r"(v[1])
                 : "memory");
  else if constexpr (kN == 4)
    asm volatile("tcgen05.st.sync.aligned.32x32b.x4.b32 [%0], {%1,%2,%3,%4};" ::"r"(taddr),
                 "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3])
                 : "memory");
  else
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};" ::"r"(taddr),
        "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]), "r"(v[6]), "r"(v[7])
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
  const uint32_t *ticket_q; // [kMaxB] the Q heads' QKFIN ticket: = 16 once the Q image is stored
  uint32_t *ticket_s;       // [kMaxB] units of the call, reset by the last
  uint32_t *stamp_s;        // [kMaxB]
  uint32_t *claim;          // SCORE claim word of the call
  uint32_t epoch;
  int force_begin, force_end;
};

// Per-CTA state of the SCORE phase.
// The barriers live in static shared memory (other phases of the CTA reuse the op scratch);
// another phase that writes the op scratch invalidates the staged Q image (cur_req = -1).
struct ScoreCta {
  uint32_t tmem;   // the CTA's tensor memory base
  uint32_t base_s; // op scratch base (shared address)
  uint32_t bar_s;  // kScoreBars mbarriers (static shared): Q loads, MMA round buffers 0 and 1, key
                   // loads of raw buffers 0 and 1
  uint32_t loads;  // completed Q-load phases
  uint32_t rounds; // MMA rounds issued
  int cur_req;     // request whose Q image and scales are staged (-1: none)
};

// One thread, before the first unit (then a consumer barrier): the barriers.
__device__ __forceinline__ void score_init_barriers(const ScoreCta &c) {
#pragma unroll
  for (int i = 0; i < kScoreBars; ++i)
    m3idx::mbar_init(c.bar_s + 8u * uint32_t(i), 1);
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
  r.count = r.c_t > kConsumerThreads && token_counted(r.c_t);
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
  if (!__any_sync(kFull, r.count))
    return;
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
// dry (a rehearsal): the same instructions without any global store or count (pub off).
template <int kChunks>
__device__ __forceinline__ void readout(const ScoreRow &r, uint32_t taddr, int key0, int lane,
                                        bool dry = false) {
  static_assert(kChunks == 1 || kChunks == 2 || kChunks == 4, "16-column chunks per warp");
  float d[kChunks][16];
#pragma unroll
  for (int c = 0; c < kChunks; ++c)
    tmem_ld16(taddr + 16u * c, d[c]);
  tc_ld_wait();
  const int sel = lane & 15, b0 = key0 / kRowsPerBlock;
  constexpr int kBlocks = 4 * kChunks;
  float maxima[kBlocks];
#pragma unroll
  for (int k = 0; k < kBlocks; ++k) {
    const float *rc = d[k >> 2];
    const int j0 = 4 * (k & 3);
    maxima[k] = fmaxf(fmaxf(rc[j0], rc[j0 + 1]), fmaxf(rc[j0 + 2], rc[j0 + 3]));
  }
  // Scatter a block to its lane before rounding. A narrow tile has multiple
  // groups of kBlocks heads contributing to each block of the token.
  float maximum = head_reduce_scatter(maxima, lane);
#pragma unroll
  for (int offset = kBlocks; offset < kIdxHeads; offset *= 2)
    maximum = fmaxf(maximum, __shfl_xor_sync(kFull, maximum, offset, kIdxHeads));
  const int b = b0 + sel;
  const float mine = scaled(maximum, b < r.bs_t);
  store_and_count(r, mine, b, sel < kBlocks && b < r.nblocks && !dry, lane);
  if constexpr (kChunks == 4) {
    // the group of 16 blocks b0 .. b0 + 15 (b0 is a multiple of 16), for a request with group
    // maximum rows only (sum_t depends on the request alone: warp-uniform, so the shuffles run on
    // every lane of the warp or on none)
    if (r.sum_t != nullptr) {
      const bool forced = b < r.nb || b >= r.ne;
      uint32_t gk =
          b < r.nblocks ? ((forced && !r.select_forced) ? kTopKey : f32_desc_key(mine)) : 0u;
#pragma unroll
      for (int o = 8; o >= 1; o >>= 1) {
        const uint32_t other = __shfl_xor_sync(kFull, gk, o);
        gk = gk > other ? gk : other;
      }
      if (sel == 0 && b < r.nblocks && !dry)
        r.sum_t[b / kIdxSumBlocks] = gk;
    }
  }
}

// All consumer threads: the raw key rows into the core-matrix layout (the conflict-free mapping of
// the single-request stack) and the key scales of one K step per warp into tensor memory.
template <int kTK>
__device__ __forceinline__ void stage_keys(const ScoreCta &c, uint32_t raw_s, uint32_t sfb, int tid,
                                           bool dry = false) {
  constexpr int kChunks = kTK * 4;
  const uint32_t b_s = c.base_s + kBOff;
#pragma unroll
  for (int j = 0; j < (kChunks + kConsumerThreads - 1) / kConsumerThreads; ++j) {
    const int i = tid + j * kConsumerThreads;
    if (i < kChunks && !dry) {
      const int lo = i & 7;
      const int n = ((i >> 5) << 3) | lo, kc = ((lo >> 1) + (i >> 3)) & 3;
      m3idx::sts_128(b_s + uint32_t(kc) * b_lbo<kTK>() + uint32_t(n >> 3) * kOpSbo +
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
    v[k] =
        dry ? 0u : m3idx::lds_u32(raw_s + kRawScaleOff + uint32_t(32 * k + lane) * 8u + 4u * step);
  if (!dry)
    tmem_st_scales<kTK / 32>(sfb + ((uint32_t(warp & 3) * 32u) << 16) + step * tmem_sfb_step<kTK>(),
                             v);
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

// dry (a rehearsal by warps 1 .. 7, see score_unit): the same instructions without shared, tensor
// memory or global writes, without the MMAs, the commit, the barriers and the round count.
// window(): every thread, right after the MMA issue (real pass only): work for later units that
// fits the wait for the MMA (score_unit: thread 0's block-table read for unit j + 2).
template <int kTK, class Window>
__device__ __forceinline__ void unit_mma_readout(const ScoreArgs &a, const BatchShape &s,
                                                 ScoreCta &c, uint32_t raw_s, int b, int key0,
                                                 int tid, bool dry, Window &&window) {
  const int lane = tid & 31, warp = tid >> 5;
  const uint32_t q = c.rounds & 1u;
  stage_keys<kTK>(c, raw_s, c.tmem + tmem_sfb_col<kTK>(q), tid, dry);
  if (!dry)
    m3idx::consumer_sync();
  if (warp == 0 && !dry) {
    // the MMAs: warp 0 with warp-uniform operands (lane 0's values broadcast: uniform-datapath
    // values, no per-MMA elect / broadcast loop of a single-lane issue); one elected lane issues
    // the unit's two MMAs and the commit
    const uint32_t tm = __shfl_sync(0xffffffffu, c.tmem, 0);
    const uint32_t base = __shfl_sync(0xffffffffu, c.base_s, 0);
    const uint32_t bar = __shfl_sync(0xffffffffu, c.bar_s, 0);
    const uint32_t qq = __shfl_sync(0xffffffffu, q, 0);
    tc_fence_after();
    const uint64_t adesc = smem_desc_kmajor(base + kAOff),
                   bdesc = smem_desc_kmajor_lbo(base + kBOff, b_lbo<kTK>());
    if (score_elect_one()) {
#pragma unroll
      for (int ks = 0; ks < 2; ++ks)
        umma_nvf4(tm + tmem_d_col<kTK>(qq), adesc + kDescKStep * ks,
                  bdesc + ((2u * b_lbo<kTK>()) >> 4) * ks, idesc_nvf4(kTK),
                  tm + kTmemSfaCol + kTmemSfStepCols * ks,
                  tm + tmem_sfb_col<kTK>(qq) + tmem_sfb_step<kTK>() * ks, ks != 0);
      tc_commit(bar + 8u + qq * 8u);
    }
    __syncwarp();
  }
  // the lane's token row (shared-memory reads of the shape and the phase block) before the MMA
  // wait: its loads overlap the MMA instead of following it
  const ScoreRow r = score_row(a, s, b, 2 * (warp & 3) + (lane >> 4));
  if (!dry) {
    window();
    m3idx::mbar_wait(c.bar_s + 8u + q * 8u, (c.rounds >> 1) & 1u);
    ++c.rounds;
  }
  tc_fence_after();
  const uint32_t col = uint32_t(warp >> 2) * uint32_t(kTK / 2);
  const uint32_t dt = c.tmem + ((uint32_t(warp & 3) * 32u) << 16) + tmem_d_col<kTK>(q) + col;
  if constexpr (kTK > kTileKeys) {
    // the warp's 128 columns in two halves of 64 (16 blocks each, the one-page readout's)
#pragma unroll 1
    for (uint32_t h = 0; h < uint32_t(kTK / 2); h += 64u)
      readout<4>(r, dt + h, key0 + int(col + h), lane, dry);
  } else {
    readout<kTK / 32>(r, dt, key0 + int(col), lane, dry);
  }
  tc_fence_before();
}

// The CTA's static SCORE sequence: unit j of worker wi is wi + j W, W = score_workers(s, k) (every
// unit has exactly one owner, no claim). Thread 0 keeps the key copies one unit ahead: while unit j
// runs, unit j + 1's rows are in flight into the other raw buffer (the buffer unit j - 1 staged and
// left), and the block-table entry of unit j + 2 (a plan input) is read for the next turn. A unit
// that holds the block this step completes is issued at its own turn behind stamp_k.
struct ScoreSeq {
  int issued;   // units of the sequence whose key copies are issued
  int slot;     // the block-table entry of unit slot_for of the sequence
  int slot_for; // -1: none
  int q_req;    // the request whose Q ticket q_val holds a relaxed read of (-1: none)
  uint32_t q_val;
  int slot2; // the entry of unit slot_for's second page (two-page units; else unused)
};
// Thread 0's decode of unit j + 2 of the CTA's sequence (made in turn j's MMA window for its
// block-table read), published for every thread's turn j + 1, whose next unit it is: buffer j & 1,
// valid when s_sc_next_for[j & 1] == j + 2 (thread 0 writes the tag every turn: -1 before its
// window, j + 2 after the decode). Turn j + 1 reads buffer j & 1 while thread 0 writes buffer
// (j + 1) & 1; the consumer barrier that ends turn j + 1 orders every read before thread 0
// rewrites buffer j & 1 at turn j + 2, and the one that ends turn j orders the write before the
// reads.
__shared__ ScoreUnit s_sc_next[2];
__shared__ int s_sc_next_for[2];
// The helpers below take the unit decoded once (score_unit_decode is a chain of dependent shared
// loads: the unit sequence carries each unit's decode from one turn to the next, score_unit).
// The rows of the unit in its first page.
__device__ __forceinline__ int score_rows0(const ScoreUnit &su) {
  return imin(su.key_end - su.key_begin, kTileKeys - su.key_begin % kTileKeys);
}
// The unit's block-table entries (plan inputs): its first page's, and its second page's for a
// two-page unit (else 0); the loads issued together.
struct ScoreSlots {
  int s0, s1;
};
__device__ __forceinline__ ScoreSlots score_slots(const ScoreArgs &a, const BatchShape &s,
                                                  const ScoreUnit &su) {
  const int32_t *row = a.block_tables + size_t(s.rid[su.request]) * a.table_pitch + su.page;
  ScoreSlots r;
  r.s0 = __ldcg(row);
  r.s1 = su.key_end - su.key_begin > score_rows0(su) ? __ldcg(row + 1) : 0;
  return r;
}
// The unit holds the block this step completes (its rows are stored by the K head's QKFIN item).
__device__ __forceinline__ bool score_holds_new_block(const BatchShape &s, const ScoreUnit &su) {
  const int past = s.past[su.request], blk = past / kBlockTokens;
  return lnum_pool_completes_block(past, kTokensPerRequest) &&
         su.key_begin <= kRowsPerBlock * blk && kRowsPerBlock * blk < su.key_end;
}
// Warp 0 (converged; every lane passes the same values): the unit's key rows (codes, scales) into
// raw buffer buf, on that buffer's key barrier; a two-page unit: the second page's rows follow the
// first's in the buffer (codes and scales). The operands are broadcast from lane 0 (provably
// warp-uniform: uniform-datapath values) and ONE elected lane issues the arrive.expect_tx and the
// copies, as the PROJ B lane does (run_b_lane): a bulk copy issued from one divergent thread is a
// loop of elect / R2UR broadcasts per copy (on every SCORE unit's turn path).
__device__ __forceinline__ void score_issue_keys(const ScoreArgs &a, const ScoreCta &c,
                                                 const ScoreUnit &su, uint32_t buf, int slot,
                                                 int slot2) {
  constexpr unsigned kAll = 0xffffffffu;
  const int nrows = __shfl_sync(kAll, su.key_end - su.key_begin, 0),
            n0 = __shfl_sync(kAll, score_rows0(su), 0);
  const size_t row0 = size_t(slot) * kTileKeys + size_t(su.key_begin % kTileKeys);
  const size_t row1 = size_t(slot2) * kTileKeys;
  const uint32_t bar = __shfl_sync(kAll, c.bar_s + kBarKeys + 8u * buf, 0);
  const uint32_t raw_s = __shfl_sync(kAll, c.base_s + kRawBufOff + buf * kRawBufStride, 0);
  const uint64_t k0 = __shfl_sync(kAll, reinterpret_cast<uint64_t>(a.pool_ki + row0 * 64), 0);
  const uint64_t f0 = __shfl_sync(kAll, reinterpret_cast<uint64_t>(a.pool_ki_scales + row0 * 8), 0);
  const uint64_t k1 = __shfl_sync(kAll, reinterpret_cast<uint64_t>(a.pool_ki + row1 * 64), 0);
  const uint64_t f1 = __shfl_sync(kAll, reinterpret_cast<uint64_t>(a.pool_ki_scales + row1 * 8), 0);
  if (score_elect_one()) {
    m3idx::mbar_arrive_expect_tx(bar, uint32_t(nrows) * 72u);
    m3idx::bulk_g2s(raw_s, reinterpret_cast<const void *>(k0), uint32_t(n0) * 64u, bar);
    m3idx::bulk_g2s(raw_s + kRawScaleOff, reinterpret_cast<const void *>(f0), uint32_t(n0) * 8u,
                    bar);
    if (nrows > n0) {
      m3idx::bulk_g2s(raw_s + uint32_t(n0) * 64u, reinterpret_cast<const void *>(k1),
                      uint32_t(nrows - n0) * 64u, bar);
      m3idx::bulk_g2s(raw_s + kRawScaleOff + uint32_t(n0) * 8u, reinterpret_cast<const void *>(f1),
                      uint32_t(nrows - n0) * 8u, bar);
    }
  }
  __syncwarp();
}
// Warp 0 (converged, every lane behind its own acquire of the request's Q ticket and its proxy
// fence): request b's Q image into the CTA's A tile, one elected lane issuing (score_issue_keys).
__device__ __forceinline__ void score_issue_q(const ScoreArgs &a, const ScoreCta &c, int b) {
  constexpr unsigned kAll = 0xffffffffu;
  const uint32_t bar = __shfl_sync(kAll, c.bar_s + kBarQ, 0);
  const uint32_t dst = __shfl_sync(kAll, c.base_s + kAOff, 0);
  const uint64_t src =
      __shfl_sync(kAll, reinterpret_cast<uint64_t>(a.q_images + size_t(b) * kQImageBytes), 0);
  if (score_elect_one()) {
    m3idx::mbar_arrive_expect_tx(bar, kQImageBytes);
    m3idx::bulk_g2s(dst, reinterpret_cast<const void *>(src), kQImageBytes, bar);
  }
  __syncwarp();
}

// All 256 consumer threads: unit j of the sequence (u = wi + j stride, stride = W). run: the units
// of the unit's request this CTA has scored since its last SCORE ticket arrival (this one included
// after the call); the sequence visits a request's units consecutively (LPT order, increasing u),
// so the CTA adds run to the request's ticket once, at its last unit of the request.
// The SCORE ticket arrivals of a CTA are made by its producer warp 8 (score_ticket_helper) on
// behalf of the consumers: at the CTA's last unit of a request the consumers post one message (the
// request, its unit count `run` on this CTA, whether it is the CTA's last unit) in a shared mailbox
// and bar.arrive on kBarScoreFlush; warp 8 bar.syncs, makes the arrival (atom.add.release on
// ticket_s, whose reaching the request's unit count is the TOPK claimers' signal, topk_claim; the
// request's last arrival: fence.acquire, the SCORE stamp's st.release (no reader in the call); the
// ticket is reset by the call's last CTA, cta_exit) and bar.arrives on kBarScoreDone, which the
// consumers bar.sync before they post the next message (and once at the end of their index tail):
// the mailbox is never rewritten before warp 8 has read it, and every barrier phase is completed by
// both sides. A CTA without a SCORE unit posts one empty message. The consumers' SCORE stores
// precede their arrival (bar.arrive orders them before warp 8's release, which is cumulative), so
// the release covers the consumers' SCORE stores; the consumers go on to the next request's units
// without the release fence and the atomic's round trip.
constexpr int kBarScoreFlush = 10, kBarScoreDone = 11;
struct ScoreMbox {
  uint32_t req, run, last;
};
template <class Done>
__device__ __forceinline__ void score_ticket_helper(const ScoreArgs &a, const BatchShape &s,
                                                    volatile ScoreMbox *mbox, int lane,
                                                    Done &&done) {
#pragma unroll 1
  for (;;) {
    asm volatile("bar.sync %0, %1;" ::"n"(kBarScoreFlush), "n"(kConsumerThreads + 32) : "memory");
    const int b = int(mbox->req);
    const uint32_t run = mbox->run;
    const bool last = mbox->last != 0u;
    if (lane == 0 && b >= 0) {
      const uint32_t units = uint32_t(request_score_units(s.past[b], s.score_width));
      const uint32_t old = m3idx::atom_add_release_gpu(a.ticket_s + b, run);
      if (old + run == units) {
        m3idx::fence_acquire_gpu();
        // the request's SCORE stamp (st.release: through this acquire it covers every unit's SCORE
        // outputs of the request; no reader in the call: the TOPK claimers read the ticket itself,
        // topk_claim). The ticket keeps the count (the claimers' signal) until the call's last CTA
        // resets it (cta_exit)
        m3idx::st_release_gpu(a.stamp_s + b, a.epoch);
        done(b);
      }
    }
    __syncwarp();
    asm volatile("bar.arrive %0, %1;" ::"n"(kBarScoreDone), "n"(kConsumerThreads + 32) : "memory");
    if (last)
      break;
  }
}
// All 256 consumer threads: one message to warp 8 (msgs: the messages posted so far by the CTA).
__device__ __forceinline__ void score_post(volatile ScoreMbox *mbox, int b, int run, bool last,
                                           int &msgs, int tid) {
  if (msgs >= 1) // warp 8 has read the previous message
    asm volatile("bar.sync %0, %1;" ::"n"(kBarScoreDone), "n"(kConsumerThreads + 32) : "memory");
  if (tid == 0) {
    mbox->req = uint32_t(b);
    mbox->run = uint32_t(run);
    mbox->last = last ? 1u : 0u;
  }
  asm volatile("bar.arrive %0, %1;" ::"n"(kBarScoreFlush), "n"(kConsumerThreads + 32) : "memory");
  ++msgs;
}

// su: unit u decoded (the caller's, carried from the previous turn); su_next: unit u + stride
// decoded here (when it exists; else su), for the caller's next turn. The request's arrival and
// SCORE stamp are warp 8's (score_ticket_helper).
__device__ __forceinline__ void score_unit(const ScoreArgs &a, const BatchShape &s, ScoreCta &c,
                                           ScoreSeq &seq, int u, int j, int &run, int tid,
                                           volatile ScoreMbox *mbox, int &msgs, int stride,
                                           const ScoreUnit &su, ScoreUnit &su_next) {
  const int b = su.request, past = s.past[b];
  // unit j + 1 of the sequence, decoded once (thread 0's turn work and every thread's flush test)
  const bool has_next = u + stride < s.score_units;
  const ScoreUnit sun = !has_next ? su
                        : (j >= 1 && s_sc_next_for[(j - 1) & 1] == j + 1)
                            ? s_sc_next[(j - 1) & 1]
                            : score_unit_decode(s, u + stride);
  su_next = sun;
  const int w = request_score_width(past, s.score_width);
  const bool new_req = c.cur_req != b;
  const uint32_t buf = uint32_t(j) & 1u;
  bool slot2 = false; // warp 0: unit j + 2's block-table entry still to read (in the MMA window)
  // The turn's issue work on warp 0, converged: every lane computes the same values (the same
  // decodes, the same plan loads, its own polls and acquires), so that the bulk copies are issued
  // with warp-uniform operands by one elected lane (score_issue_keys / score_issue_q) behind that
  // lane's own acquire and proxy fence; the shared words are written by lane 0 alone.
  if (tid < 32) {
    if (tid == 0)
      s_sc_next_for[j & 1] = -1; // set in the MMA window when warp 0 decodes unit j + 2
    const int un = u + stride;   // unit j + 1 of the sequence
    if (seq.issued == j) {
      // this unit's rows were not issued ahead (the first unit, or one behind stamp_k): its
      // block-table entry and the next unit's in one round trip
      int slot = seq.slot, slot1 = 0, slot_b = seq.slot2, slot1_b = 0;
      const bool known = seq.slot_for == j;
      if (!known) {
        const ScoreSlots sl = score_slots(a, s, su);
        slot = sl.s0;
        slot_b = sl.s1;
        if (has_next) {
          const ScoreSlots sn = score_slots(a, s, sun);
          slot1 = sn.s0;
          slot1_b = sn.s1;
        }
      }
      if (score_holds_new_block(s, su)) {
        while (m3idx::ld_acquire_gpu(a.stamp_k + b) != a.epoch) {
        } // every lane of warp 0 (one coalesced load per poll): a tight poll
        asm volatile("fence.proxy.async.global;" ::: "memory");
      }
      score_issue_keys(a, c, su, buf, slot, slot_b);
      seq.issued = j + 1;
      seq.slot_for = -1;
      if (!known && un < s.score_units) {
        seq.slot = slot1;
        seq.slot2 = slot1_b;
        seq.slot_for = j + 1;
      }
    }
    if (new_req) {
      // the request's sixteen Q heads are stored: the Q ticket holds 16 (relaxed polls, then
      // fence.acquire: the release sequence of the Q items' atomics); a CTA that keeps the request
      // staged acquired it with its first unit of the request. The relaxed read issued one unit
      // ahead (q_val, at the previous unit's turn) counts as the first poll: when it shows 16 the
      // fence alone remains, no round trip at the request boundary.
      if (!(seq.q_req == b && seq.q_val == uint32_t(kIdxHeads)))
        while (m3idx::ld_relaxed_gpu(a.ticket_q + b) != uint32_t(kIdxHeads)) {
        } // every lane of warp 0 (one coalesced load per poll): a tight poll
      m3idx::fence_acquire_gpu();
      asm volatile("fence.proxy.async.global;" ::: "memory");
      score_issue_q(a, c, b);
    }
    // the next unit starts another request: its Q ticket read now (relaxed, in flight during this
    // unit; used at the next turn, followed by fence.acquire there)
    seq.q_req = -1;
    if (has_next) {
      const int bn = sun.request;
      if (bn != b) {
        seq.q_req = bn;
        seq.q_val = m3idx::ld_relaxed_gpu(a.ticket_q + bn);
      }
    }
    // unit j + 1's rows into the other buffer now (unit j - 1, its previous user, is staged and
    // done), unless it holds the block this step completes (issued at its own turn behind stamp_k)
    if (has_next && seq.issued == j + 1) {
      ScoreSlots sn{seq.slot, seq.slot2};
      if (seq.slot_for != j + 1)
        sn = score_slots(a, s, sun);
      if (!score_holds_new_block(s, sun)) {
        score_issue_keys(a, c, sun, buf ^ 1u, sn.s0, sn.s1);
        seq.issued = j + 2;
        seq.slot_for = -1;
        // unit j + 2's block-table entry: read in this unit's MMA window (its decode and load
        // off the unit's path), used at the next unit's turn
        slot2 = un + stride < s.score_units;
      } else {
        seq.slot = sn.s0;
        seq.slot2 = sn.s1;
        seq.slot_for = j + 1;
      }
    }
  }
  // Rehearsal of the CTA's first unit: while thread 0 issues the copies and waits for the request's
  // Q image, warps 1 .. 7 run the unit's staging and readout once dry (the same inlined code, a
  // runtime flag: no shared, tensor-memory or global write, no MMA, no barrier, no count), so that
  // a cold call finds those instructions resident when the keys and the Q image land. The real pass
  // follows unchanged on every thread.
  const bool rehearse = j == 0 && tid >= 32;
#pragma unroll 1
  for (int r = rehearse ? 0 : 1; r < 2; ++r) {
    const bool dry = r == 0;
    if (!dry) {
      m3idx::mbar_wait(c.bar_s + kBarKeys + 8u * buf, (uint32_t(j) >> 1) & 1u);
      if (new_req) {
        m3idx::mbar_wait(c.bar_s + kBarQ, c.loads & 1u);
        ++c.loads;
        stage_q_scales(c, tid);
      }
    }
    const uint32_t raw_s = c.base_s + kRawBufOff + buf * kRawBufStride;
    // thread 0's block-table read of unit j + 2 in the MMA window (both pages' entries)
    const auto window = [&] {
      if (tid < 32 && slot2) { // warp 0 (slot2 is warp-uniform), lane 0 writes the shared words
        const ScoreUnit su2 = score_unit_decode(s, u + 2 * stride);
        if (tid == 0) {
          s_sc_next[j & 1] = su2; // every thread's next unit at turn j + 1
          s_sc_next_for[j & 1] = j + 2;
        }
        const ScoreSlots sf = score_slots(a, s, su2);
        seq.slot = sf.s0;
        seq.slot2 = sf.s1;
        seq.slot_for = j + 2;
      }
    };
    // the widths of the short (32) and the long compact rows (256) first, then the 128-key units
    // of streaming requests and the 64-key units of mid-size calls
    if (w == 32)
      unit_mma_readout<32>(a, s, c, raw_s, b, su.key_begin, tid, dry, window);
    else if (w == 256)
      unit_mma_readout<256>(a, s, c, raw_s, b, su.key_begin, tid, dry, window);
    else if (w == 128)
      unit_mma_readout<128>(a, s, c, raw_s, b, su.key_begin, tid, dry, window);
    else
      unit_mma_readout<64>(a, s, c, raw_s, b, su.key_begin, tid, dry, window);
  }
  c.cur_req = b;
  // the unit's keys, counts and group maxima are stored: the request's SCORE ticket, one arrival
  // of `run` units at the CTA's last unit of the request (its atom.release follows the CTA barrier
  // after every counted unit's stores)
  ++run;
  const int un = u + stride;
  const bool flush = !has_next || sun.request != b; // warp-uniform (every thread decoded sun)
  // The end-of-unit CTA barrier (every unit): every thread's readout of this unit (its
  // tensor-memory loads, retired by tcgen05.wait::ld, and its tc_fence_before) precedes any
  // thread's staging of the next unit (its key-tile stores and scale stores; a two-page unit's
  // single accumulator and scale columns), and the message's barriers order every counted unit's
  // stores before warp 8's release.
  m3idx::consumer_sync();
  if (flush) {
    score_post(mbox, b, run, un >= s.score_units, msgs, tid);
    run = 0;
  }
}

} // namespace score
} // namespace m3idxb
