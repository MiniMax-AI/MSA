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
//   MMA: tcgen05 kind::mxf4nvf4 block16, K = 128 (two K64 instructions). A 128-key unit is
//     key-major: A = the key tile (M = 128 keys, the key scales as SFA), B = the Q image
//     (N = 128 rows 16 t + h, the Q scales as SFB), D[key][16 t + h] = k(key) . q(t, h); a 64- /
//     32-key unit is token-major: A = the Q image (M = 128), B = the key tile (N = w),
//     D[16 t + h][key];
//   readout: per block the maximum over the four centroids and the sixteen heads times the softmax
//     scale; a 128-key unit (readout<4>, key-major): warp w reads lane quarter w & 3 (key rows
//     32 (w & 3) .. + 31) and the columns of tokens 4 (w >> 2) .. + 3, one tcgen05.ld.red max over
//     the sixteen heads per token, then the four centroids' maximum by a two-step xor-shuffle
//     reduce-scatter (lane l: block (key0 / 4) + 8 (w & 3) + (l >> 2) of token 4 (w >> 2) + (l &
//     3)); a 64- / 32-key unit (token-major, as in the single-request stack): lane 16 c + h of
//     warp quarter q holds token t = 2 q + c, head h; then the u32 descending key at keys_t[block]
//     (forced blocks of an unforced selection: the top key), the token's coarse / fine histogram
//     counts (128 < C <= 8192 only: compact 2048-bin fine row), the group maxima of 16 blocks
//     (requests with a streaming token).
// Blocks at or beyond the token's current block (b >= (past + t) / 16) score -inf; key rows of a
// unit beyond the request's completed blocks hold stale bytes whose D columns are never used.
// Readiness (indexer_batch_body.cuh, score_chunk / score_ticket_check): consumer thread 0 adds n
// to request b's SCORE ticket for each run of n consecutive units of b (one atom.add.release
// behind the closing barrier of the run's last unit); the arrival that completes the request's
// U_b units enqueues its TOPK units (topk_enqueue_request), then sets stamp_s[b] = epoch and
// resets the ticket.
// Pipelined runs (a chunk of several units of a call of 128-key units, score_run_128): the SCORE
// issuer (producer warp 0, score_issuer) makes the run's loads and MMAs on the consumers' commands,
// the consumers stage each unit and read the previous unit's MMA result out while the next unit's
// MMA runs; the run's units alternate between two raw buffers (each with its own load barrier).
// Tensor memory: the caller's 512-column allocation (D round buffers at columns 0 / 128, the Q
// scales at 256, two rounds of key scales at 264 / 272); the op scratch map is below.
#include <cuda_bf16.h>

#include "indexer_batch_shape.cuh"
#include "indexer_ia_layer_numerics_cidx.cuh"
#include "indexer_ia_m3_quant.cuh"
#include "indexer_ia_m3_sync.cuh"
#include "indexer_tc_common.cuh"
#include "indexer_tc_sync.cuh"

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
// the second raw key-row buffer of a pipelined run of 128-key units (score_run_128: the run's
// units alternate between the two raw buffers, each with its own load mbarrier)
constexpr uint32_t kRaw1Off = kBOff + kOpCodeBytes;         // raw key rows [128][64 B]
constexpr uint32_t kRawScaleDelta = kRawScaleOff - kRawOff; // their scales follow the rows
// the second key tile (core-matrix layout) of a pipelined run: a run's unit is staged into the key
// tile of its MMA round's parity (key_tile_off), so that the next unit's staging does not wait for
// this unit's MMA (score_run_128); the per-unit path keeps the first tile
constexpr uint32_t kB1Off = kRaw1Off + kRawScaleDelta + kTileKeys * 8; // 36,864
constexpr uint32_t kScratchEnd = kB1Off + kOpCodeBytes;                // 45,056
__host__ __device__ constexpr uint32_t key_tile_off(uint32_t round) {
  return (round & 1u) != 0u ? kB1Off : kBOff;
}
// the second raw buffer's load mbarrier: above every phase's op scratch and the NORM barrier,
// below the call's arguments (static_assert in indexer_batch_body.cuh); initialized at entry
// (score_init_barriers), never written by another phase
constexpr uint32_t kLoad1BarOff = 87168;
static_assert(kAOff % 1024 == 0 && kBOff % 1024 == 0 && kRaw1Off % 1024 == 0 &&
                  kB1Off % 1024 == 0 && kRawScaleDelta == kTileKeys * 64 &&
                  kScratchEnd <= m3ia::kOpScratchBytes && kLoad1BarOff % 8 == 0 &&
                  kLoad1BarOff + 8 <= m3ia::kOpScratchBytes,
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
// One token's sixteen head columns of the warp's 32 lanes (key rows of a key-major D) with their
// maximum (tcgen05.ld.red, sm_103f+): red = max of the sixteen loaded values.
__device__ __forceinline__ float tmem_ld_max16(uint32_t taddr) {
  float r[16], red;
  asm volatile("tcgen05.ld.red.sync.aligned.32x32b.x16.max.f32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, [%17];"
               : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]), "=f"(r[4]), "=f"(r[5]), "=f"(r[6]),
                 "=f"(r[7]), "=f"(r[8]), "=f"(r[9]), "=f"(r[10]), "=f"(r[11]), "=f"(r[12]),
                 "=f"(r[13]), "=f"(r[14]), "=f"(r[15]), "=f"(red)
               : "r"(taddr));
  return red;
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
// tmem_st_scales without its wait (the caller retires the store with tcgen05.wait::st before the
// barrier the MMA issuer waits).
template <int kN>
__device__ __forceinline__ void tmem_st_scales_issue(uint32_t taddr, const uint32_t (&v)[kN]) {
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
  const uint32_t *ticket_q; // [kMaxB] QKFIN's Q ticket (Q heads stored; read only here)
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
  uint32_t bar_s;  // three mbarriers (static shared): loads, MMA round buffers 0 and 1
  uint32_t loads;  // completed load-barrier phases
  uint32_t rounds; // MMA rounds issued
  int cur_req;     // request whose Q image and scales are staged (-1: none)
  uint64_t q_acq;  // thread 0: requests whose stamp_q this CTA has acquired in the call
  int pre_u;       // the unit whose raw rows the previous unit copied in (-1: none)
  int row_b;       // the request whose token row (score_row) this thread holds (-1: none)
  uint32_t loads1; // completed phases of the second raw buffer's load barrier (kLoad1BarOff)
};

// One thread at entry (before the CTA barrier): the barriers - the loads of the first raw buffer
// and the two MMA rounds (static shared memory, c.bar_s), the loads of the second raw buffer (op
// scratch at kLoad1BarOff of the dynamic shared memory at dyn_s).
__device__ __forceinline__ void score_init_barriers(const ScoreCta &c, uint32_t dyn_s) {
  m3idx::mbar_init(c.bar_s, 1);
  m3idx::mbar_init(c.bar_s + 8, 1);
  m3idx::mbar_init(c.bar_s + 16, 1);
  m3idx::mbar_init(dyn_s + kLoad1BarOff, 1);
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

// tsel: the lane's token among the warp's tokens (token-major readouts: lane >> 4; the key-major
// 128-key readout: lane & 3), so that the coarse counts coalesce per token and digit.
// kCount = false: the caller knows that no token of the request is counted (request_counted): the
// key store alone (r.count is false for every lane of such a request, so the counting below would
// do nothing).
// A key store / a group-maximum update that only some lanes make, predicated inside the asm (so
// ptxas emits no branch around the access in the inlined readouts); a lane whose predicate is off
// makes no access, so an address beyond the row is never touched.
__device__ __forceinline__ void st_key_if(uint32_t *p, uint32_t v, bool on) {
  asm volatile(
      "{\n\t.reg .pred q;\n\tsetp.ne.u32 q, %2, 0;\n\t@q st.global.u32 [%0], %1;\n\t}" ::"l"(p),
      "r"(v), "r"(uint32_t(on))
      : "memory");
}
__device__ __forceinline__ void red_max_if(uint32_t *p, uint32_t v, bool on) {
  asm volatile("{\n\t.reg .pred q;\n\tsetp.ne.u32 q, %2, 0;\n\t@q red.relaxed.gpu.global.max.u32 "
               "[%0], %1;\n\t}" ::"l"(p),
               "r"(v), "r"(uint32_t(on))
               : "memory");
}
template <bool kCount = true>
__device__ __forceinline__ void store_and_count(const ScoreRow &r, float v, int b, bool pub,
                                                int lane, int tsel) {
  const bool forced = b < r.nb || b >= r.ne;
  const uint32_t key = f32_desc_key(v);
  st_key_if(r.keys_t + b, (forced && !r.select_forced) ? kTopKey : key, pub);
  if constexpr (!kCount)
    return;
  // every lane takes part in the match (the tokens of a warp may differ in counting)
  const bool cnt = r.count && pub && b < r.c_t && forced == bool(r.select_forced);
  const uint32_t tag = cnt ? ((uint32_t(tsel) << 8) | (key >> 24)) : 0xffffffffu;
  // no lane counts (streaming rows): the match has nothing to coalesce (warp-uniform skip)
  if (__any_sync(kFull, cnt)) {
    const uint32_t peers = __match_any_sync(kFull, tag);
    if (cnt && __ffs(peers) - 1 == lane)
      m3idx::red_relaxed_gpu_add(r.coarse_t + (key >> 24), uint32_t(__popc(peers)));
  }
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
__device__ __forceinline__ uint32_t umax(uint32_t a, uint32_t b) { return a > b ? a : b; }
__device__ __forceinline__ float scaled(float mb, bool visible) {
  const float score = __fmul_rn(mb, __uint_as_float(kIdxSmScaleBits));
  return visible ? __half2float(__float2half_rn(fminf(fmaxf(score, -65504.f), 65504.f))) : -INFINITY;
}

// One warp: its kChunks x 16 D columns (keys key0 ..) of the round buffer at taddr.
template <int kChunks, bool kCount = true>
__device__ __forceinline__ void readout(const ScoreRow &r, uint32_t taddr, int key0, int lane) {
  static_assert(kChunks == 1 || kChunks == 2 || kChunks == 4, "16-column chunks per warp");
  const int sel = lane & 15, b0 = key0 / kRowsPerBlock;
  if constexpr (kChunks == 4) {
    // key-major D (the 128-key units: A = the unit's key tile, B = the Q image): lane l of the warp
    // holds key row key0 + 32 (warp & 3) + l, the warp's 64 columns are tokens 4 (warp >> 2) .. + 3
    // with their sixteen heads (column 16 j + h). key0: the unit's first key.
    const int warp = int(threadIdx.x) >> 5;
    // each (key, token)'s maximum over the sixteen heads from the tensor memory load's reduction
    float hm[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      hm[j] = tmem_ld_max16(taddr + 16u * uint32_t(j));
    tc_ld_wait();
    // each block's maximum over its four centroids (lanes 4 c .. 4 c + 3), reduce-scattered over
    // the warp's four tokens: lane l ends with token 4 (warp >> 2) + (l & 3) of block c = l >> 2
    const bool up2 = (lane & 2) != 0, up1 = (lane & 1) != 0;
    const float n0 = fmaxf(up2 ? hm[2] : hm[0], __shfl_xor_sync(kFull, up2 ? hm[0] : hm[2], 2));
    const float n1 = fmaxf(up2 ? hm[3] : hm[1], __shfl_xor_sync(kFull, up2 ? hm[1] : hm[3], 2));
    const float mb = fmaxf(up1 ? n1 : n0, __shfl_xor_sync(kFull, up1 ? n0 : n1, 1));
    const int b = key0 / kRowsPerBlock + 8 * (warp & 3) + (lane >> 2);
    // blocks at or beyond the token's current block: -inf
    const float mine = scaled(mb, b < r.bs_t);
    store_and_count<kCount>(r, mine, b, b < r.nblocks, lane, lane & 3);
    // the group maxima of a request with group-maximum rows (r.sum_t is warp-uniform: the warp's
    // tokens belong to one request): the warp's eight blocks lie in one group of 16 (b - (lane >>
    // 2) is a multiple of 8); the maximum over them per token (lanes l, l ^ 4, l ^ 8, l ^ 16 ..),
    // then lanes 0..3 one red.max per token into the group's word (the group's other eight blocks:
    // the neighbouring quarter's warp; the rows are zero when the call starts, cleared by TOPK)
    if (r.sum_t != nullptr) {
      const bool forced = b < r.nb || b >= r.ne;
      uint32_t gk =
          b < r.nblocks ? ((forced && !r.select_forced) ? kTopKey : f32_desc_key(mine)) : 0u;
      gk = umax(gk, __shfl_xor_sync(kFull, gk, 4));
      gk = umax(gk, __shfl_xor_sync(kFull, gk, 8));
      gk = umax(gk, __shfl_xor_sync(kFull, gk, 16));
      // gk == 0: every one of the token's eight blocks lies beyond the request's blocks (no valid
      // key is 0), and its group word may lie beyond the row: nothing to add
      red_max_if(r.sum_t + b / kIdxSumBlocks, gk, lane < 4 && gk != 0u);
    }
  } else {
    float d[kChunks][16];
#pragma unroll
    for (int c = 0; c < kChunks; ++c)
      tmem_ld16(taddr + 16u * c, d[c]);
    tc_ld_wait();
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
    store_and_count(r, mine, b, sel < kBlocks && b < r.nblocks, lane, lane >> 4);
  }
}

// All consumer threads: the raw key rows into the core-matrix layout (the conflict-free mapping of
// the single-request stack) and the key scales of one K step per warp into tensor memory.
template <int kTK>
__device__ __forceinline__ void stage_keys(const ScoreCta &c, uint32_t sfb, int tid,
                                           uint32_t raw_off = kRawOff, uint32_t b_off = kBOff) {
  constexpr int kChunks = kTK * 4;
  const uint32_t raw_s = c.base_s + raw_off, b_s = c.base_s + b_off;
  const int lane = tid & 31, warp = tid >> 5;
  const uint32_t step = uint32_t(warp >> 2);
  // the key scales of one K step per warp into tensor memory first: their store completes while
  // the codes are staged (one tcgen05.wait::st behind both)
  uint32_t v[kTK / 32];
#pragma unroll
  for (int k = 0; k < kTK / 32; ++k)
    v[k] = m3idx::lds_u32(raw_s + kRawScaleDelta + uint32_t(32 * k + lane) * 8u + 4u * step);
  tmem_st_scales_issue<kTK / 32>(sfb + ((uint32_t(warp & 3) * 32u) << 16) + step * kTmemSfStepCols,
                                 v);
  // the raw key rows into the core-matrix layout (the conflict-free mapping of the single-request
  // stack)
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
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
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

// The token of the lane's score row: token-major units (64 / 32 keys: D row 16 t + h, lane 16 c + h
// of warp quarter q holds token 2 q + c) or the key-major 128-key units (lane l of a warp holds
// token 4 (warp >> 2) + (l & 3) after the centroid reduce-scatter, readout<4>).
template <int kTK> __device__ __forceinline__ int row_token(int lane, int warp) {
  return kTK == kTileKeys ? 4 * (warp >> 2) + (lane & 3) : 2 * (warp & 3) + (lane >> 4);
}
// One thread: the two MMAs (K = 128) of a 128-key unit into D round buffer q, key-major:
// D[key][16 t + h] = k(key) . q(t, h) with A = the unit's key tile (M = 128 keys, its scales of
// round q as SFA) and B = the request's Q image (N = 128 rows 16 t + h, the Q scales as SFB). Both
// operands are K-major core-matrix tiles of the same descriptor form and both scale banks hold
// row r at lane r mod 32, column r / 32 of every lane quarter, so the swap is exact; M = N = 128
// keeps the instruction descriptor (idesc_nvf4(128): M = 128, N = 128).
__device__ __forceinline__ void unit_mma_128(const ScoreCta &c, uint32_t q,
                                             uint32_t key_off = kBOff) {
  const uint64_t kdesc = smem_desc_kmajor(c.base_s + key_off),
                 qdesc = smem_desc_kmajor(c.base_s + kAOff);
#pragma unroll
  for (int ks = 0; ks < 2; ++ks)
    umma_nvf4(c.tmem + q * kTmemDStride, kdesc + kDescKStep * ks, qdesc + kDescKStep * ks,
              idesc_nvf4(kTileKeys),
              c.tmem + kTmemSfbCol + q * kTmemSfbStride + kTmemSfStepCols * ks,
              c.tmem + kTmemSfaCol + kTmemSfStepCols * ks, ks != 0);
}
template <int kTK, class Pre>
__device__ __forceinline__ void unit_mma_readout(const ScoreArgs &a, const BatchShape &s,
                                                 ScoreCta &c, ScoreRow &r, int b, int key0, int tid,
                                                 Pre &&pre) {
  const int lane = tid & 31, warp = tid >> 5;
  const uint32_t q = c.rounds & 1u;
  // the warp's token rows (shape words, force plan): a function of the request, kept by the
  // thread across the units of a request
  if (c.row_b != b) {
    r = score_row(a, s, b, row_token<kTK>(lane, warp));
    c.row_b = b;
  }
  stage_keys<kTK>(c, c.tmem + kTmemSfbCol + q * kTmemSfbStride, tid);
  m3idx::consumer_sync();
  if (tid == 0) {
    tc_fence_after();
    if constexpr (kTK == kTileKeys)
      unit_mma_128(c, q);
    else {
      const uint64_t adesc = smem_desc_kmajor(c.base_s + kAOff),
                     bdesc = smem_desc_kmajor(c.base_s + kBOff);
#pragma unroll
      for (int ks = 0; ks < 2; ++ks)
        umma_nvf4(c.tmem + q * kTmemDStride, adesc + kDescKStep * ks, bdesc + kDescKStep * ks,
                  idesc_nvf4(kTK), c.tmem + kTmemSfaCol + kTmemSfStepCols * ks,
                  c.tmem + kTmemSfbCol + q * kTmemSfbStride + kTmemSfStepCols * ks, ks != 0);
    }
    tc_commit(c.bar_s + 8u + q * 8u);
    pre(); // the raw rows are staged (every thread's reads precede the barrier): free for the next
  }
  m3idx::mbar_wait(c.bar_s + 8u + q * 8u, (c.rounds >> 1) & 1u);
  ++c.rounds;
  tc_fence_after();
  const uint32_t col = uint32_t(warp >> 2) * uint32_t(kTK / 2);
  // the key-major 128-key readout takes the unit's first key, the token-major ones their columns'
  readout<kTK / 32>(r, c.tmem + ((uint32_t(warp & 3) * 32u) << 16) + q * kTmemDStride + col,
                    kTK == kTileKeys ? key0 : key0 + int(col), lane);
  tc_fence_before();
}

// The 64- and 32-key units (calls whose 128-key units would be too few for the workers) out of
// line: the 128-key unit's code alone stays in the index loop (each phase's code first runs from a
// cold instruction cache). c by value, its MMA round count returned.
__device__ __noinline__ uint32_t unit_mma_readout_narrow(const ScoreArgs &a, const BatchShape &s,
                                                         ScoreCta c, int b, int key0, int tid,
                                                         int w) {
  const auto none = []() {};
  // the token row computed afresh (the caller's cached row and its request stay as they were:
  // a request's units all have the same width, so its row is never shared with a 128-key unit)
  ScoreRow r{};
  c.row_b = -1;
  if (w == 64)
    unit_mma_readout<64>(a, s, c, r, b, key0, tid, none);
  else
    unit_mma_readout<32>(a, s, c, r, b, key0, tid, none);
  return c.rounds;
}

// All 256 consumer threads: unit u. Thread 0 reads the unit's block-table entry first (a plan
// word), then acquires stamp_q[b] unless it did in this call already (q_acq: every later access of
// the thread is ordered behind that acquire) and stamp_k[b] when the unit holds the block this step
// completes. Ends with the consumer barrier behind the unit's stores, except a unit whose next unit
// is of the same request with its raw rows copied in (pre_next: the next unit's staging barrier
// orders this unit's reads); the request's SCORE ticket arrival for the run (thread 0, after the
// run's last unit's barrier) is the caller's: score_chunk when the run ends at a request change
// inside the chunk, else the next claim step (indexer_batch_body.cuh).
// su: unit u decoded (score_unit_decode(s, u)); on return sn_out holds unit u_next decoded (when
// u_next >= 0): the next unit of the same request follows from su (the next key range), a request
// change takes the full decode.
// kNarrow = false: a call of 128-key units only (s.score_width == 128: every request's width is
// 128, request_score_width); calls with narrow units run their chunks out of line
// (score_chunk_narrow, indexer_batch_body.cuh).
template <bool kNarrow>
__device__ __forceinline__ void score_unit(const ScoreArgs &a, const BatchShape &s, ScoreCta &c,
                                           ScoreRow &row, int u, const ScoreUnit &su, int tid,
                                           int u_next, ScoreUnit &sn_out) {
  const int b = su.request, past = s.past[b];
  const int w = kNarrow ? request_score_width(past, s.score_width) : 128;
  const int nrows = su.key_end - su.key_begin;
  const bool new_req = c.cur_req != b;
  // the block this step completes (stored by the K head's QKFIN group): its unit acquires stamp_k
  const int blk = past / kBlockTokens;
  const bool completes = lnum_pool_completes_block(past, kTokensPerRequest);
  const auto holds_block = [&](const ScoreUnit &x) {
    return completes && x.key_begin <= kRowsPerBlock * blk && kRowsPerBlock * blk < x.key_end;
  };
  // the chunk's next unit: its raw rows are copied in during this unit's MMA and readout when it
  // is of the same request (its stamp_q acquired, no Q image) and does not hold that block
  ScoreUnit sn{-1, 0, 0, 0};
  bool pre_next = false;
  if (u_next >= 0) {
    const int keys = request_score_keys(past), k1 = su.key_begin + w;
    sn = k1 < keys ? ScoreUnit{b, k1, imin(k1 + w, keys), k1 / 128} : score_unit_decode(s, u_next);
    // narrow units run out of line without the next unit's raw rows (unit_mma_readout_narrow)
    pre_next = sn.request == b && !holds_block(sn) && w == 128;
  }
  sn_out = sn;
  int next_slot = 0;
  if (tid == 0) {
    const int32_t *bt = a.block_tables + size_t(s.rid[b]) * a.table_pitch;
    if (pre_next) // a plan word, in flight with the unit's own
      next_slot = __ldcg(bt + sn.page);
    if (c.pre_u != u) {
      const int slot = __ldcg(bt + su.page);
      if (((c.q_acq >> b) & 1u) == 0u) {
        // the request's Q image is complete once its Q ticket holds the sixteen heads' arrivals
        // (atom.add.release RMWs of its QKFIN groups: reading the last value orders every
        // group's stores) or, after the sixteenth arrival reset it, once stamp_q holds the epoch;
        // relaxed polls of both words, then one acquire fence
#pragma unroll 1
        for (;;) {
          const uint32_t sq = m3idx::ld_relaxed_gpu(a.stamp_q + b);
          const uint32_t tq = m3idx::ld_relaxed_gpu(a.ticket_q + b);
          if (sq == a.epoch || tq == uint32_t(kIdxHeads))
            break;
          // the next round at once (one thread per CTA polls)
        }
        m3idx::fence_acquire_gpu();
        c.q_acq |= uint64_t(1) << b;
      }
      if (holds_block(su)) // polled back to back: the request's last SCORE unit waits here
        while (m3idx::ld_acquire_gpu(a.stamp_k + b) != a.epoch) {
        }
      asm volatile("fence.proxy.async.global;" ::: "memory");
      const size_t row0 = size_t(slot) * kTileKeys + size_t(su.key_begin % kTileKeys);
      const uint32_t bar = c.bar_s;
      m3idx::mbar_arrive_expect_tx(bar, uint32_t(nrows) * 72u + (new_req ? kQImageBytes : 0u));
      m3idxtc::bulk_g2s(c.base_s + kRawOff, a.pool_ki + row0 * 64, uint32_t(nrows) * 64u, bar);
      m3idxtc::bulk_g2s(c.base_s + kRawScaleOff, a.pool_ki_scales + row0 * 8, uint32_t(nrows) * 8u,
                        bar);
      if (new_req)
        m3idxtc::bulk_g2s(c.base_s + kAOff, a.q_images + size_t(b) * kQImageBytes, kQImageBytes,
                          bar);
    }
  }
  m3idx::mbar_wait(c.bar_s, c.loads & 1u);
  ++c.loads;
  if (new_req)
    stage_q_scales(c, tid);
  // thread 0, behind this unit's MMA issue: the next unit's raw rows (its stamp_q is this unit's
  // request's, acquired by this thread). No proxy fence of their own: they are history rows written
  // by earlier calls of the grid - pre_next excludes the unit holding the block this step
  // completes, the only key rows this call writes - so no generic-proxy write of this call precedes
  // them; the earlier calls' writes are complete and visible when this call starts (stream order:
  // each index call launches after the previous one completed), and this thread executed
  // fence.proxy.async.global behind its stamp_q acquire at the run's first unit (the copies above).
  const auto pre = [&]() {
    if (!pre_next)
      return;
    const size_t row0 = size_t(next_slot) * kTileKeys + size_t(sn.key_begin % kTileKeys);
    const int nr = sn.key_end - sn.key_begin;
    m3idx::mbar_arrive_expect_tx(c.bar_s, uint32_t(nr) * 72u);
    m3idxtc::bulk_g2s(c.base_s + kRawOff, a.pool_ki + row0 * 64, uint32_t(nr) * 64u, c.bar_s);
    m3idxtc::bulk_g2s(c.base_s + kRawScaleOff, a.pool_ki_scales + row0 * 8, uint32_t(nr) * 8u,
                      c.bar_s);
  };
  if (!kNarrow || w == 128)
    unit_mma_readout<128>(a, s, c, row, b, su.key_begin, tid, pre);
  else // narrow units (short calls only): out of line, without the next unit's raw rows
    c.rounds = unit_mma_readout_narrow(a, s, c, b, su.key_begin, tid, w);
  c.cur_req = b;
  c.pre_u = pre_next ? u_next : -1;
  // the unit's keys, counts and group maxima are stored before the ticket arrival: the run's last
  // unit closes with the barrier (the caller's arrival follows it); a unit whose next unit is of
  // the same request with its raw rows copied in (pre_next) leaves without it (no arrival between
  // them; the next unit's staging barrier orders this unit's tensor-memory and shared-memory reads
  // before its MMA and its next copy)
  if (!pre_next)
    m3idx::consumer_sync();
}

// Thread 0: the bulk copies of a 128-key unit's raw rows (codes, scales) into the raw buffer at
// raw_off, on its load barrier bar (one expect_tx of their bytes, with the request's Q image into
// the A operand when q is set). The rows of key rows kb .. kb + nrows - 1 of page slot `slot`.
__device__ __forceinline__ void unit_copy_128(const ScoreArgs &a, const ScoreCta &c, int slot,
                                              int kb, int nrows, uint32_t raw_off, uint32_t bar,
                                              const uint8_t *q) {
  const size_t row0 = size_t(slot) * kTileKeys + size_t(kb % kTileKeys);
  m3idx::mbar_arrive_expect_tx(bar, uint32_t(nrows) * 72u + (q != nullptr ? kQImageBytes : 0u));
  m3idxtc::bulk_g2s(c.base_s + raw_off, a.pool_ki + row0 * 64, uint32_t(nrows) * 64u, bar);
  m3idxtc::bulk_g2s(c.base_s + raw_off + kRawScaleDelta, a.pool_ki_scales + row0 * 8,
                    uint32_t(nrows) * 8u, bar);
  if (q != nullptr)
    m3idxtc::bulk_g2s(c.base_s + kAOff, q, kQImageBytes, bar);
}
// Thread 0, behind the consumer barrier of the unit's staging: the unit's two MMAs (K = 128) into
// the D round buffer q with the key scales of round q, committed to round q's barrier.
__device__ __forceinline__ void unit_mma_issue_128(const ScoreCta &c, uint32_t q) {
  tc_fence_after();
  unit_mma_128(c, q, key_tile_off(q)); // key-major (as the one-unit path's), the round's key tile
  tc_commit(c.bar_s + 8u + q * 8u);
}

// The SCORE issuer (producer warp kScoreIssuerWarp, idle once its PROJ pages or its L2 hints are
// issued): the bulk copies and the MMAs of the pipelined 128-key runs, so that the 256 consumer
// threads only stage the key rows and read the MMA results out. Per run the consumers post a
// command (ScoreCmd in the op scratch at kScoreCmdOff: consumer thread 0 writes it, consumer warp 0
// bar.arrive on kScoreCmdBar; the issuer warp bar.sync there and reads it), then signal each
// unit's staging (every consumer bar.arrive on kScoreStagedBar + (i & 1) behind its staging stores,
// its fence.proxy.async.shared::cta, tcgen05.wait::st and tcgen05.fence::before_thread_sync; the
// issuer warp bar.sync there). The consumers' STOP command (after their index loop) ends the
// issuer's loop.
constexpr int kScoreIssuerWarp = kConsumerWarps; // producer warp 0 (the PROJ page issuer)
constexpr int kScoreCmdBar = 11;                 // consumer warp 0 arrives, the issuer warp waits
constexpr int kScoreStagedBar = 12;              // the 256 consumers arrive, the issuer warp waits
// a run's unit i signals its staging on named barrier kScoreStagedBar + (i & 1): the consumers
// stage unit i + 1 before they wait unit i's MMA (two key tiles), so they can arrive for unit
// i + 1 while the issuer has not yet passed unit i's barrier - on the other barrier. Their arrival
// for unit i + 2 (the same barrier as unit i) follows their wait of unit i's MMA, which the issuer
// issues only behind its bar.sync of unit i's phase: the phases of one barrier never overlap.
constexpr int kScoreStagedBars = 2;
constexpr uint32_t kScoreCmdOff = kLoad1BarOff + 64; // ScoreCmd (op scratch, above every phase's)
constexpr uint32_t kCmdHolds = 1u, kCmdNewReq = 2u, kCmdStop = 4u;
struct ScoreCmd {
  int b, kb0, L;
  uint32_t flags;  // kCmdHolds: the run's first unit holds the block this step completes;
                   // kCmdNewReq: the run's first copy brings the request's Q image; kCmdStop
  uint32_t rounds; // the MMA round of the run's first unit (its D buffer / barrier: rounds & 1)
  uint32_t tmem;   // the CTA's tensor memory base
  uint32_t loads; // the completed phases of raw buffer 0's load barrier before the run's first copy
};
static_assert(kScoreCmdOff % 8 == 0 && kScoreCmdOff + sizeof(ScoreCmd) <= 88u * 1024u &&
                  kScoreCmdBar != kScoreStagedBar && kScoreCmdBar > 10 && kScoreStagedBar > 10 &&
                  kScoreCmdBar < kScoreStagedBar && kScoreStagedBar + kScoreStagedBars - 1 < 16,
              "the issuer's command (op scratch below the call's arguments) and its named barriers "
              "(ids of their own: 0..10 are the kernel's other barriers)");
__device__ __forceinline__ ScoreCmd *score_cmd(uint32_t base_s) {
  return reinterpret_cast<ScoreCmd *>(__cvta_shared_to_generic(size_t(base_s + kScoreCmdOff)));
}
// Consumer warp 0 (thread 0 wrote the command): the command's barrier.
__device__ __forceinline__ void score_cmd_arrive() {
  __syncwarp();
  asm volatile("bar.arrive %0, %1;" ::"n"(kScoreCmdBar), "n"(64) : "memory");
}
// All 256 consumers, behind a unit's staging (stage_keys ends with the proxy and tcgen05 fences).
__device__ __forceinline__ void score_staged_arrive(int i) {
  asm volatile("bar.arrive %0, %1;" ::"r"(kScoreStagedBar + (i & 1)), "n"(kConsumerThreads + 32)
               : "memory");
}
// The consumers' STOP command (all 256 consumer threads, after the index loop of a compute call).
__device__ __forceinline__ void score_issuer_stop(uint32_t base_s, int tid) {
  if (tid == 0) {
    volatile ScoreCmd *cmd = score_cmd(base_s);
    cmd->flags = kCmdStop;
  }
  if (tid < 32)
    score_cmd_arrive();
}

// All 256 consumer threads: a run of L >= 1 consecutive 128-key units of request b (a call of
// 128-key units only), the first at key row kb0 (page kb0 / 128), unit i at kb0 + 128 i; no unit
// after the first holds the block this step completes (score_chunk_pipe splits the chunk into such
// runs: a request change or the holding unit starts a new run). first_holds: the first unit holds
// it (the issuer acquires stamp_k[b] before its copies).
// Pipelined (the issuer, score_issuer, issues every copy and MMA of the run): the units alternate
// between the two raw buffers (unit i in raw buffer i & 1 with its own load barrier: c.bar_s /
// kLoad1BarOff, parities from the barriers' completed phases c.loads / c.loads1); the issuer copies
// units 0 and 1 at the run's start (behind its own stamp_q / stamp_k acquires and its
// fence.proxy.async.global, the Q image with unit 0 when the CTA changes request) and unit i + 2
// once unit i is staged. Unit i is staged into the key tile and the key scales of its MMA round
// (key_tile_off(round), kTmemSfbCol + (round & 1) kTmemSfbStride) and signalled on named barrier
// kScoreStagedBar + (i & 1); its MMA is issued once it is staged, into the D round buffer of its
// round. The consumers stage unit i + 1 before they wait unit i's MMA (its round's barrier): unit
// i + 1's key tile, key scales and D buffer were last used by unit i - 1, whose MMA they waited and
// whose readout they finished before; then they wait unit i's MMA and read unit i out while unit
// i + 1's MMA runs. Ends with the consumer barrier behind the run's last readout (its stores
// precede the caller's ticket arrival; no copy or MMA of the run is in flight past it).
__device__ __forceinline__ void score_run_128(const ScoreArgs &a, const BatchShape &s, ScoreCta &c,
                                              ScoreRow &r, int b, int kb0, int L, bool first_holds,
                                              int tid) {
  const int lane = tid & 31, warp = tid >> 5;
  const bool new_req = c.cur_req != b;
  const uint32_t lb1 = c.base_s + kLoad1BarOff;
  const bool counts = request_counted(s.past[b]);
  if (tid == 0) {
    volatile ScoreCmd *cmd = score_cmd(c.base_s);
    cmd->b = b;
    cmd->kb0 = kb0;
    cmd->L = L;
    cmd->flags = (first_holds ? kCmdHolds : 0u) | (new_req ? kCmdNewReq : 0u);
    cmd->rounds = c.rounds;
    cmd->tmem = c.tmem;
    cmd->loads = c.loads;
  }
  if (warp == 0)
    score_cmd_arrive();
  // the warp's token rows (shape words, force plan): a function of the request, kept by the
  // thread across the units of a request
  if (c.row_b != b) {
    r = score_row(a, s, b, row_token<kTileKeys>(lane, warp));
    c.row_b = b;
  }
  m3idx::mbar_wait(c.bar_s, c.loads & 1u);
  ++c.loads;
  if (new_req)
    stage_q_scales(c, tid);
  stage_keys<kTileKeys>(c, c.tmem + kTmemSfbCol + (c.rounds & 1u) * kTmemSfbStride, tid, kRawOff,
                        key_tile_off(c.rounds));
  score_staged_arrive(0);
  uint32_t pend = c.rounds++; // the round of unit i's MMA
#pragma unroll 1
  for (int i = 0; i < L; ++i) {
    const uint32_t qi = pend & 1u;
    uint32_t next = pend;
    if (i + 1 < L) {
      // unit i + 1: its rows (raw buffer (i + 1) & 1), staged into the key tile and the key
      // scales of its round (parity of round i - 1) while unit i's MMA may still run: both were
      // last read by unit i - 1's MMA, which this thread waited (its round barrier,
      // tcgen05.fence::after_thread_sync) before unit i - 1's readout
      const bool odd = ((i + 1) & 1) != 0;
      if (odd) {
        m3idx::mbar_wait(lb1, c.loads1 & 1u);
        ++c.loads1;
      } else {
        m3idx::mbar_wait(c.bar_s, c.loads & 1u);
        ++c.loads;
      }
      stage_keys<kTileKeys>(c, c.tmem + kTmemSfbCol + (c.rounds & 1u) * kTmemSfbStride, tid,
                            odd ? kRaw1Off : kRawOff, key_tile_off(c.rounds));
      score_staged_arrive(i + 1);
      next = c.rounds++;
    }
    // unit i's MMA, then its readout (the MMA of unit i + 1 runs meanwhile)
    m3idx::mbar_wait(c.bar_s + 8u + qi * 8u, (pend >> 1) & 1u);
    tc_fence_after();
    const uint32_t col = uint32_t(warp >> 2) * uint32_t(kTileKeys / 2);
    const uint32_t taddr = c.tmem + ((uint32_t(warp & 3) * 32u) << 16) + qi * kTmemDStride + col;
    // a request without a counted token (request_counted false: its scored tokens all stream, the
    // long histories that make up most pipelined runs) reads out without the histogram code, which
    // would count nothing for it (CTA-uniform branch: one request per run)
    if (counts) // key-major: the unit's first key
      readout<kTileKeys / 32, true>(r, taddr, kb0 + kTileKeys * i, lane);
    else
      readout<kTileKeys / 32, false>(r, taddr, kb0 + kTileKeys * i, lane);
    tc_fence_before();
    pend = next;
  }
  c.cur_req = b;
  m3idx::consumer_sync();
}

// The issuer warp (kScoreIssuerWarp, compute calls): the copies and MMAs of the consumers' runs
// (score_run_128), one command at a time, until the STOP command. Lane 0 issues; the warp takes
// part in the named barriers. Its own stamp_q acquires (q_acq: requests acquired in the call),
// stamp_k acquire for a run whose first unit holds the completed block, fence.proxy.async.global
// before the run's first copies (the later units of a run are history rows written by earlier
// calls: no generic-proxy write of this call precedes them). base_s: the op scratch, bar_s: the
// SCORE barriers (loads of raw buffer 0, the MMA round buffers 0 and 1).
__device__ __noinline__ void score_issuer(const ScoreArgs &a, const BatchShape &s, uint32_t base_s,
                                          uint32_t bar_s, int lane) {
  uint64_t q_acq = 0u;
  ScoreCta c{};
  c.base_s = base_s;
  c.bar_s = bar_s;
  const uint32_t lb1 = base_s + kLoad1BarOff;
#pragma unroll 1
  for (;;) {
    asm volatile("bar.sync %0, %1;" ::"n"(kScoreCmdBar), "n"(64) : "memory");
    const volatile ScoreCmd *cmd = score_cmd(base_s);
    const uint32_t flags = cmd->flags;
    if ((flags & kCmdStop) != 0u)
      break;
    const int b = cmd->b, kb0 = cmd->kb0, L = cmd->L;
    const uint32_t rounds0 = cmd->rounds, loads0 = cmd->loads;
    c.tmem = cmd->tmem;
    const int keys = request_score_keys(s.past[b]);
    const int32_t *bt = a.block_tables + size_t(s.rid[b]) * a.table_pitch;
    const int page0 = kb0 / kTileKeys;
    const auto nrows = [&](int i) {
      const int k = kb0 + kTileKeys * i;
      return imin(k + kTileKeys, keys) - k;
    };
    int sa = 0, sb = 0; // lane 0: the block-table entries of the next two copies (units i + 2, + 3)
    if (lane == 0) {
      // the run's first block-table entries (plan words) in flight together, ahead of the polls
      const int slot0 = __ldcg(bt + page0);
      const int slot1 = L > 1 ? __ldcg(bt + page0 + 1) : 0;
      sa = L > 2 ? __ldcg(bt + page0 + 2) : 0;
      sb = L > 3 ? __ldcg(bt + page0 + 3) : 0;
      if (((q_acq >> b) & 1u) == 0u) {
        // the request's Q image is complete once its Q ticket holds the sixteen heads' arrivals
        // (atom.add.release RMWs of its QKFIN groups: reading the last value orders every
        // group's stores) or, after the sixteenth arrival reset it, once stamp_q holds the
        // epoch; relaxed polls of both words, then one acquire fence
#pragma unroll 1
        for (;;) {
          const uint32_t sq = m3idx::ld_relaxed_gpu(a.stamp_q + b);
          const uint32_t tq = m3idx::ld_relaxed_gpu(a.ticket_q + b);
          if (sq == a.epoch || tq == uint32_t(kIdxHeads))
            break;
        }
        m3idx::fence_acquire_gpu();
        q_acq |= uint64_t(1) << b;
      }
      if ((flags & kCmdHolds) != 0u) // polled back to back: the request's last SCORE unit
        while (m3idx::ld_acquire_gpu(a.stamp_k + b) != a.epoch) {
        }
      asm volatile("fence.proxy.async.global;" ::: "memory");
      unit_copy_128(a, c, slot0, kb0, nrows(0), kRawOff, bar_s,
                    (flags & kCmdNewReq) != 0u ? a.q_images + size_t(b) * kQImageBytes : nullptr);
      if (L > 1)
        unit_copy_128(a, c, slot1, kb0 + kTileKeys, nrows(1), kRaw1Off, lb1, nullptr);
    }
    // lane 0 rejoins its warp before the warp's first bar.sync of the run (named barrier 12 is
    // counted per thread; the warp executes it converged, not by the compiler's reconvergence)
    __syncwarp();
#pragma unroll 1
    for (int i = 0; i < L; ++i) {
      // unit i staged (every consumer's stores and fences precede its arrival)
      asm volatile("bar.sync %0, %1;" ::"r"(kScoreStagedBar + (i & 1)), "n"(kConsumerThreads + 32)
                   : "memory");
      if (lane == 0) {
        // the run's first MMA reads the request's Q image when its copy came with unit 0's rows:
        // the issuer observes that copy's completion itself (raw buffer 0's load barrier, the phase
        // the consumers waited before staging unit 0; its next phase starts only with this lane's
        // copy of unit 2 below)
        if (i == 0 && (flags & kCmdNewReq) != 0u)
          m3idx::mbar_wait(bar_s, loads0 & 1u);
        unit_mma_issue_128(c, (rounds0 + uint32_t(i)) & 1u);
        if (i + 2 < L) { // raw buffer i & 1 is staged: unit i + 2's rows
          const bool odd = (i & 1) != 0;
          unit_copy_128(a, c, sa, kb0 + (i + 2) * kTileKeys, nrows(i + 2), odd ? kRaw1Off : kRawOff,
                        odd ? lb1 : bar_s, nullptr);
          sa = sb;
          sb = i + 4 < L ? __ldcg(bt + page0 + i + 4) : 0;
        }
      }
      __syncwarp();
    }
  }
}

// Worker wi has a static SCORE chunk (score_claim_chunk's first step, without a claim).
__device__ __forceinline__ bool score_has_static_chunk(const BatchShape &s, int wi) {
  const int k0 = imax(1, imin(policy::kScoreChunk, s.score_units / kGrid));
  return wi >= 0 && wi * k0 < imin(kGrid * k0, s.score_units);
}

// All 256 consumer threads, one claim step of worker wi with guided chunks: its static chunk the
// first time (units wi k0 .. wi k0 + k0 - 1 below U = min(kGrid k0, units), k0 = units / kGrid
// clamped to [1, kScoreChunk]: the static chunks cover [0, U) exactly), then k = (units left in
// last_claim's view of the claim word: the caller's fresh relaxed read of it, or this CTA's last
// claim) / kGrid units at a time, clamped to [1, policy::kScoreChunk] (a CTA's share of what is
// left, so the chunks shrink to single units as the table drains); units U + claim ... Returns the
// first unit (>= s.score_units: the table is empty) and *n the units of the chunk (clamped to the
// table).
__device__ __forceinline__ int score_claim_chunk(const ScoreArgs &a, const BatchShape &s, int wi,
                                                 bool &static_taken, uint32_t &last_claim, int &n,
                                                 int tid) {
  __shared__ int s_unit, s_n;
  // static chunks of k0 = units / kGrid units (worker wi: units wi k0 .., together exactly [0, U)),
  // then guided claims
  const int k0 = imax(1, imin(policy::kScoreChunk, s.score_units / kGrid));
  const int base = imin(kGrid * k0, s.score_units);
  if (!static_taken) {
    static_taken = true;
    if (wi >= 0 && wi * k0 < base) {
      n = imin(k0, base - wi * k0);
      return wi * k0;
    }
  }
  if (tid == 0) {
    const int left = s.score_units - base - int(last_claim);
    const int g = left / kGrid; // guided: this CTA's share of what is left
    const int k = g < 1 ? 1 : (g > policy::kScoreChunk ? policy::kScoreChunk : g);
    const uint32_t c = atomicAdd(a.claim, uint32_t(k));
    last_claim = c + uint32_t(k);
    const int u = base + int(c);
    s_unit = u;
    s_n = imin(k, s.score_units - u);
  }
  m3idx::consumer_sync();
  const int u = s_unit;
  n = s_n;
  m3idx::consumer_sync();
  return u;
}

} // namespace score
} // namespace m3idxb
