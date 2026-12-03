#pragma once
// SCORE of the rank-0 multi-request index kernel: the block keys of every scored request. Unit
// (request b, keys k0 .. k1 - 1 of one, two or three pages), w = the call's width
// 384 / 256 / 128 / 64 / 32 keys (every request, streaming requests included: request_score_width;
// 384-key three-page units in the calls that are ranged at that width, policy::score_width3_ok,
// with four stages and their own tensor-memory map, kW3*), in the LPT order of the shape
// (score_unit_decode). One unit, all 256 consumer threads of a CTA:
//   loads (producer warp 0, lane 0, score_produce): behind the Q ticket of b holding its sixteen
//     heads (ticket_q[b], polled; the call's protocol word stamp_q[b] is stored at the exit) (and
//     stamp_k[b] when the unit holds the block this step completes), the unit's index-key rows of
//     its page(s) (codes and scales, bulk copies into a stage) and, when the CTA changes request,
//     the request's Q image;
//   staging: the raw rows into the K-major core-matrix layout, the group-16 scales into tensor
//     memory (the Q scales once per request);
//   MMA (key-major): tcgen05 kind::mxf4nvf4 block16 per 128-key half h, D[128 h + n][16 t + h'] =
//     k(n) . q(t, h'): A = the key tile (M = 128), B = the Q image (N = 128), K = 128;
//   readout (key-major, readout_km): lane 4 j + c of warp quarter q holds key row 32 q + 4 j + c
//     (block 8 q + j, centroid c); per token the maximum over the sixteen heads by tcgen05.ld.red
//     over the token's sixteen D columns, then over the four centroid lanes, times the softmax
//     scale; the u32 descending key at keys_t[block] (forced blocks of an unforced selection: the
//     top key), the token's coarse / fine histogram counts (128 < C <= 16384 only: compact
//     2048-bin fine row), the group maxima of 16 blocks (requests with a streaming token: the two
//     warp quarters of a group combine by red.max on the zeroed group word).
// Blocks at or beyond the token's current block (b >= (past + t) / 16) score -inf; key rows of a
// unit beyond the request's completed blocks hold stale bytes whose D columns are never used.
// Readiness: the accounting thread (score_account on producer warp 3 in a delegated call,
// policy::score_delegated; else the loader itself) adds a run of completed units of request b to
// its SCORE ticket (one release reduction of the run's count, behind the consumers' done count --
// in a call without an accountant, the warps' arrivals per unit, done_arrive_warp; score_flush). In
// a ready-queue call it is atom.add.release and the arrival that completes U_b sets
// stamp_s[b] = epoch and calls done(b) (one thread), where the call hands the request's TOPK units
// on; in a call of direct TOPK claims (topk_direct_call) it is red.release.add and the claimers
// read the ticket itself (indexer_batch_topk.cuh topk_claim_direct; the first claimer stores
// stamp_s).
// Tensor memory: the caller's 512-column allocation (D at columns 0 .. 255: half h at 128 h, the Q
// scales at 256 (4 columns per K step), the key scales at 264 (8 columns per K step: half h at
// 4 h); a three-page call: kW3SfaCol ..); the shared-memory map is below.
#include <cuda_bf16.h>

#include "indexer_batch_shape.cuh"
#include "indexer_batch_topk.cuh"
#include "indexer_ia_layer_numerics_cidx.cuh"
#include "indexer_ia_m3_quant.cuh"
#include "indexer_ia_m3_sync.cuh"
#include "indexer_tc_common.cuh"
#include "indexer_tc_layout.h"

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

// Shared memory of SCORE: the PROJ ring's region (dyn + kOpScratchBytes), free once the CTA's
// PROJ unit is consumed (go[0]) and never written by NORM or QKFIN. TOPK units run only after the
// CTA's SCORE loop has taken its sentinel stage (every SCORE copy into the region complete, none
// issued after it: indexer_batch_body.cuh index_tail); a doubled TOPK unit then uses the region for
// its second token's row and select scratch (indexer_batch_topk.cuh topk_double_run). Offsets from
// the base: (a three-page call uses four stages of kW3StageBytes in the same bytes, kW3Stages) six
// stages directly behind the two A slots: a unit of at most 128 keys uses only the first page's
// code bytes of its stage, so its core-matrix key tile lies in the stage's own second-page code
// bytes (kStageTileOff), and a 256-key unit keeps its key tile in tensor memory; the sixth stage
// lies in the bytes a shared key tile would take.
constexpr int kStages = 6;                                         // unit loads in flight
constexpr int kMaxUnitKeys = 2 * kTileKeys;                        // the widest unit: two pages
constexpr uint32_t kRawCodeBytes = kMaxUnitKeys * 64;              // raw key rows [256][64 B]
constexpr uint32_t kStageBytes = kRawCodeBytes + kMaxUnitKeys * 8; // then their scales [256][8 B]
constexpr uint32_t kPA0 = 0;                                       // Q image slot 0 (A operand)
constexpr uint32_t kPA1 = kQImageBytes;                            // Q image slot 1
constexpr uint32_t kPStage0 = 2 * kQImageBytes; // stage j at kPStage0 + j kStageBytes
constexpr uint32_t kPEnd = kPStage0 + kStages * kStageBytes;
// a unit of at most 128 keys: its key tile (core-matrix layout, K chunk stride b_lbo(128)) in its
// stage's bytes [kStageTileOff, kRawCodeBytes), which its copies never write (one page of codes
// below, the scales above)
constexpr uint32_t kStageTileOff = uint32_t(kTileKeys) * 64u;
static_assert(kPA1 % 1024 == 0 && kPStage0 % 1024 == 0 && kStageBytes % 1024 == 0 &&
                  kPEnd <= m3ia::kRingBytes && kStageTileOff % 1024 == 0 &&
                  kStageTileOff + 4u * uint32_t(kTileKeys) * 16u <= kRawCodeBytes,
              "SCORE stages fit the PROJ ring region; a narrow unit's key tile fits its stage");
// The pipeline's barriers and stage headers: op scratch bytes [88 KiB, 92 KiB) are written by no
// phase (PROJ's unit engine ends at 87,040, TOPK at 86,144 -- the fine stage's per-lane dummy
// words, indexer_batch_topk.cuh kFineDummyEnd; NORM stages its rows and gamma in
// [0, 64,512), its row partials in [65,536, 66,560) and keeps its two barriers at 87,040 / 87,048
// (indexer_batch_norm.cuh static_asserts); QKFIN stages the K head's rows in [0, 4,096)
// (indexer_batch_body.cuh kQkfinStageOff)), so they are initialised at the entry and live through
// the call.
constexpr uint32_t kSyncOff = 88u * 1024u;
constexpr uint32_t kFullOff = kSyncOff;                 // kStages mbarriers
constexpr uint32_t kEmptyOff = kFullOff + 8u * kStages; // kStages mbarriers
constexpr uint32_t kGoOff = kEmptyOff + 8u * kStages;   // three mbarriers
constexpr uint32_t kHdrOff = kGoOff + 32u;              // [kStages] int4
constexpr uint32_t kDoneOff = kHdrOff + 16u * kStages;  // u32: units whose stores are complete
// the loader -> accountant words (u32 each, after the done count): units issued, the loader's
// final count (kNotFinal while it claims), units accounted; then the request byte of each issued
// unit (unit k at kRingOff + k % kAcctRing)
constexpr uint32_t kIssuedOff = kDoneOff + 4u, kFinalOff = kDoneOff + 8u, kAcctOff = kDoneOff + 12u;
constexpr uint32_t kRingOff = kDoneOff + 16u;
constexpr uint32_t kAcctRing = 64u;
constexpr uint32_t kNotFinal = 0xffffffffu;
constexpr uint32_t kSyncEnd = kRingOff + kAcctRing;
static_assert(kAcctRing >= uint32_t(kStages) + 2u && kMaxB <= 255,
              "the request ring covers the loader's lead; a request id fits a byte");
// the SCORE loader's chunk words (producer warp 0 lane 0 only: the units of
// its current claim or range batch, {request, key_begin, key_end, past} per unit, written by its
// chunk preamble and read back by its issue loop in program order), above the pipeline words, so
// that they hold no producer registers across the issue loop; no other phase writes these bytes
// (the doubled TOPK unit's second mbarrier lies at 91 KiB, indexer_batch_topk.cuh kTopkBar2Off)
constexpr uint32_t kChunkWordsOff = (kSyncEnd + 15u) & ~15u;
constexpr uint32_t kChunkWordsEnd = kChunkWordsOff + 16u * uint32_t(policy::kScoreChunkMax);
static_assert(kChunkWordsEnd <= 91u * 1024u && kChunkWordsEnd <= m3ia::kOpScratchBytes,
              "the loader's chunk words lie between the SCORE words and the second TOPK mbarrier");
static_assert(kHdrOff % 16u == 0u && kSyncEnd <= m3ia::kOpScratchBytes &&
                  kSyncOff >= m3idxtc::unit_geom::kScratchEnd,
              "SCORE pipeline words above every phase's op scratch");

// ---- tcgen05 helpers (as in the single-request stack's
// ia_moe_q8_tp7/csrc/include/sm103/indexer_ia_idx_ops.cuh) ----
__device__ __forceinline__ uint64_t smem_desc_kmajor(uint32_t addr, uint32_t lbo = kOpLbo) {
  return uint64_t((addr & 0x3FFFFu) >> 4) | (uint64_t(lbo >> 4) << 16) |
         (uint64_t(kOpSbo >> 4) << 32) | (uint64_t(1) << 46);
}
constexpr uint32_t kDescKStep = (2u * kOpLbo) >> 4;
// The key tile of a unit of kTK keys: K chunk stride (LBO) of max(kTK, 128) rows.
__host__ __device__ constexpr uint32_t b_lbo(int kTK) {
  return uint32_t(kTK > kTileKeys ? kTK : kTileKeys) * 16u;
}
// Tensor memory: the D buffer [0, 256) (units run one at a time: a unit's MMA is issued after the
// previous unit's readout completed), the Q scales (4 columns per K step), the key scales (8
// columns per K step, kTK / 32 used).
constexpr uint32_t kTmemSfaCol = uint32_t(kMaxUnitKeys);
constexpr uint32_t kTmemSfStepCols = kTileKeys / 32;
constexpr uint32_t kTmemSfbCol = kTmemSfaCol + 2 * kTmemSfStepCols;
constexpr uint32_t kTmemSfbStepCols = kMaxUnitKeys / 32;
constexpr uint32_t kTmemCols = 512;
// The consumer thread that issues a SCORE unit's MMAs and commit: lane 0 of consumer warp 1, whose
// SM sub-partition (warp % 4 = 1) is not the loader's (producer warp 0, kConsumerWarps % 4 = 0,
// score_produce) nor consumer warp 0's (the done-count releases).
constexpr int kMmaIssuerTid = 32;
static_assert(kMmaIssuerTid % 32 == 0 && (kMmaIssuerTid / 32) % 4 != kConsumerWarps % 4 &&
                  kMmaIssuerTid < kConsumerThreads,
              "the MMA issuer is a consumer lane outside the loader's sub-partition");
// A three-page unit's MMA mbarrier of half h (the issuer commits after each half's two MMAs:
// bar_s + 8, + 16, + 0; each initialised with one arrival, score_init_barriers, and used only by
// these commits in a three-page call, so every one completes one phase per unit, parity
// rounds & 1); the readout waits each half's commit before loading it (readout3).
__device__ __forceinline__ uint32_t mma_bar3(uint32_t bar_s, int h) {
  return h == 0 ? bar_s + 8u : h == 1 ? bar_s + 16u : bar_s;
}
static_assert(kTmemSfbCol + 2 * kTmemSfbStepCols <= kTmemCols, "SCORE tensor memory");
// The key tile of a 256-key unit in tensor memory (the MMAs' A operand from tensor
// memory, M = 128 keys of a half per lane, K = 128 codes per row: 16 columns of 32-bit words, the
// row's 64 code bytes in order): half h at kTmemACol + 16 h, after the key scales.
constexpr uint32_t kTmemAHalfCols = 16;
constexpr uint32_t kTmemACol = kTmemSfbCol + 2 * kTmemSfbStepCols;
static_assert(kTmemACol + 2 * kTmemAHalfCols <= kTmemCols, "the tensor-memory key tile");
// Three-page units (384 keys, calls of policy::kScore3Width): four stages of [384][64 B]
// codes then [384][8 B] scales in the ring bytes of the six two-page stages; tensor memory: D at
// [0, 384) (half h at 128 h), the Q scales at 384 (4 columns per K step), the key scales at 392 (12
// columns per K step: half h at 4 h), the key tile at 416 (16 columns per half: K step ks at 8 ks).
constexpr int kW3Keys = 3 * kTileKeys;
constexpr int kW3Stages = 4;
constexpr uint32_t kW3RawCodeBytes = uint32_t(kW3Keys) * 64u;
constexpr uint32_t kW3StageBytes = kW3RawCodeBytes + uint32_t(kW3Keys) * 8u;
static_assert(kW3StageBytes % 1024u == 0u && kPStage0 + kW3Stages * kW3StageBytes <= kPEnd &&
                  kW3Stages <= kStages && kW3Keys == policy::kScore3Width,
              "four three-page stages fit the ring bytes of the six two-page stages");
constexpr uint32_t kW3SfaCol = uint32_t(kW3Keys);
constexpr uint32_t kW3SfbStepCols = uint32_t(kW3Keys) / 32u;
constexpr uint32_t kW3SfbCol = kW3SfaCol + 2u * kTmemSfStepCols;
constexpr uint32_t kW3ACol = kW3SfbCol + 2u * kW3SfbStepCols;
static_assert(kW3ACol + 3u * kTmemAHalfCols <= kTmemCols, "a three-page unit's tensor memory");
// The stage geometry of a call width: stages, stage stride, the scales' offset in a stage, the Q
// scales' tensor-memory column.
__host__ __device__ constexpr int stages_of(int w) {
  return w > kMaxUnitKeys ? kW3Stages : kStages;
}
__host__ __device__ constexpr uint32_t stage_bytes_of(int w) {
  return w > kMaxUnitKeys ? kW3StageBytes : kStageBytes;
}
__host__ __device__ constexpr uint32_t sfa_col_of(int w) {
  return w > kMaxUnitKeys ? kW3SfaCol : kTmemSfaCol;
}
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
// The same MMA with A (the keys) from tensor memory at a_tmem.
__device__ __forceinline__ void umma_nvf4_ta(uint32_t d_tmem, uint32_t a_tmem, uint64_t bdesc,
                                             uint32_t idesc, uint32_t sfa, uint32_t sfb, bool acc) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %6, 0;\n\t"
               "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 "
               "[%0], [%1], %2, %3, [%4], [%5], p;\n\t}" ::"r"(d_tmem),
               "r"(a_tmem), "l"(bdesc), "r"(idesc), "r"(sfa), "r"(sfb), "r"(uint32_t(acc))
               : "memory");
}
// The same MMA / commit issued by a converged warp: the lane elected by elect.sync (the
// lowest) issues it on the warp's uniform operands.
__device__ __forceinline__ void umma_nvf4_ta_w(uint32_t d_tmem, uint32_t a_tmem, uint64_t bdesc,
                                               uint32_t idesc, uint32_t sfa, uint32_t sfb,
                                               bool acc) {
  asm volatile("{\n\t.reg .pred p, e;\n\telect.sync _|e, 0xffffffff;\n\tsetp.ne.b32 p, %6, 0;\n\t"
               "@e tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 "
               "[%0], [%1], %2, %3, [%4], [%5], p;\n\t}" ::"r"(d_tmem),
               "r"(a_tmem), "l"(bdesc), "r"(idesc), "r"(sfa), "r"(sfb), "r"(uint32_t(acc))
               : "memory");
}
__device__ __forceinline__ void umma_commit_w(uint32_t bar_s) {
  asm volatile(
      "{\n\t.reg .pred e;\n\telect.sync _|e, 0xffffffff;\n\t"
      "@e tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n\t}" ::"r"(
          bar_s)
      : "memory");
}
using m3idxtc::attn::tc_commit;
using m3idxtc::attn::tc_fence_after;
using m3idxtc::attn::tc_fence_before;
using m3idxtc::attn::tc_ld_wait;
// One warp: 16 D columns of the warp's lane quadrant at taddr and their maximum per lane
// (tcgen05.ld.red, sm_103f); the columns land in r, which the caller keeps live until the wait.
__device__ __forceinline__ void tmem_ld16_max(uint32_t taddr, float (&r)[16], float &mx) {
  asm volatile("tcgen05.ld.red.sync.aligned.32x32b.x16.max.f32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, [%17];"
               : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]), "=f"(r[4]), "=f"(r[5]), "=f"(r[6]),
                 "=f"(r[7]), "=f"(r[8]), "=f"(r[9]), "=f"(r[10]), "=f"(r[11]), "=f"(r[12]),
                 "=f"(r[13]), "=f"(r[14]), "=f"(r[15]), "=f"(mx)
               : "r"(taddr));
}
// Keeps the 16 destination registers of a tcgen05.ld live (and distinct) up to this point.
__device__ __forceinline__ void keep16(float (&r)[16]) {
  asm volatile(""
               : "+f"(r[0]), "+f"(r[1]), "+f"(r[2]), "+f"(r[3]), "+f"(r[4]), "+f"(r[5]), "+f"(r[6]),
                 "+f"(r[7]), "+f"(r[8]), "+f"(r[9]), "+f"(r[10]), "+f"(r[11]), "+f"(r[12]),
                 "+f"(r[13]), "+f"(r[14]), "+f"(r[15]));
}
template <int kN, bool kWait = true>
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
  if constexpr (kWait)
    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
}
// One warp: 16 columns of its lane quadrant (32-bit words v) at taddr; no wait.
__device__ __forceinline__ void tmem_st16(uint32_t taddr, const uint32_t (&v)[16]) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], "
               "{%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16};" ::"r"(taddr),
               "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]), "r"(v[6]),
               "r"(v[7]), "r"(v[8]), "r"(v[9]), "r"(v[10]), "r"(v[11]), "r"(v[12]), "r"(v[13]),
               "r"(v[14]), "r"(v[15])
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

// The forced windows of a row: the TOPK plan (the single-request stack's force_plan).
using topk::force_plan;
using topk::ForcePlan;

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
  const uint32_t *ticket_q; // [kMaxB] Q heads of the call (QKFIN; 16: the Q image is stored)
  uint32_t
      *ticket_s; // [kMaxB] SCORE units (U_b; direct calls: + TOPK claims); reset by the last CTA
  uint32_t *stamp_s; // [kMaxB]
  uint32_t *claim;   // SCORE claim words of the call (one u64: score_claim64)
  uint32_t epoch;
  int force_begin, force_end;
};

// Per-CTA state of the SCORE phase. Producer warp 0 (lane 0) claims the CTA's units and loads each
// into stage seq % kStages (key rows, and on a change of request the Q image into the other A
// slot), then arrives on full[stage]; the consumers take the stages in order, run the unit and
// release the stage (empty[stage]) once its MMA has completed (a unit whose key tile is in tensor
// memory: at its MMA issue; an A slot is reused behind the done count). Barriers in static shared
// memory.
struct ScoreCta {
  uint32_t tmem;    // the CTA's tensor memory base
  uint32_t pipe_s;  // SCORE region base (shared address)
  uint32_t bar_s;   // mbarriers at +0, +8, +16: [1] a unit's MMA commit; a three-page unit's halves
                    // 0, 1, 2 on [1], [2], [0] (mma_bar3)
  uint32_t full_s;  // kStages mbarriers: stage loaded (producer arrive + bytes)
  uint32_t empty_s; // kStages mbarriers: stage released (consumer thread 0; 256 / 384-key units:
                    //   the MMA issuer, kMmaIssuerTid)
  uint32_t go_s;    // three mbarriers: [0] the PROJ ring is free, [1] the consumers are in SCORE,
                    //   [2] every SCORE ticket arrival of the CTA is flushed
  int4 *hdr;        // [kStages] unit, request, key_begin, A slot | (A generation << 1)
  uint32_t rounds;  // MMA rounds issued
  uint32_t cseq;    // stages taken by the consumers
  int sfa_gen;      // A generation whose scales are in tensor memory (-1: none)
  uint32_t done_s;  // u32 (shared): units whose stores are complete (consumer thread 0 writes;
                    //   8 x units, the consumer warps' arrivals, in a warp_done call)
  uint32_t hdr_s;   // shared address of hdr
};

// One thread, before the first unit (then a CTA barrier): the barriers.
__device__ __forceinline__ void score_init_barriers(const ScoreCta &c) {
  m3idx::mbar_init(c.bar_s, 1);
  m3idx::mbar_init(c.bar_s + 8, 1);
  m3idx::mbar_init(c.bar_s + 16, 1);
  for (int j = 0; j < kStages; ++j) {
    m3idx::mbar_init(c.full_s + 8u * uint32_t(j), 1);
    m3idx::mbar_init(c.empty_s + 8u * uint32_t(j), 1);
  }
  m3idx::mbar_init(c.go_s, 1);
  m3idx::mbar_init(c.go_s + 8, 1);
  m3idx::mbar_init(c.go_s + 16, 1);
  m3idx::sts_u32(c.done_s, 0u);
  m3idx::sts_u32(c.done_s + (kIssuedOff - kDoneOff), 0u);
  m3idx::sts_u32(c.done_s + (kFinalOff - kDoneOff), kNotFinal);
  m3idx::sts_u32(c.done_s + (kAcctOff - kDoneOff), 0u);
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

__device__ __forceinline__ float scaled(float mb, bool visible) {
  const float score = __fmul_rn(mb, __uint_as_float(kIdxSmScaleBits));
  return visible ? __half2float(__float2half_rn(fminf(fmaxf(score, -65504.f), 65504.f))) : -INFINITY;
}

// Key-major readout (D[key row][16 t + h]: A = the key tile, B = the Q image). The block's
// maximum is the same maximum over the same products as the token-major readout, taken heads
// first (tcgen05.ld.red over the 16 columns of a token) and then over the four centroid lanes.
// Lane 4 j + c of a warp holds block j of the warp's eight blocks; it keeps the tokens t with
// t % 4 == c, so the histogram match groups lanes by c (the token of the lane).
// A consumer thread's rows of its readout tokens, kept across units of the same request (the
// rows depend only on the call, the request and the token).
struct RowCache {
  int b, t0;
  ScoreRow r[2];
};

__device__ __forceinline__ void store_and_count_km(const ScoreRow &r, float v, int b, bool pub,
                                                   int c) {
  const bool forced = b < r.nb || b >= r.ne;
  const uint32_t key = f32_desc_key(v);
  if (pub)
    r.keys_t[b] = (forced && !r.select_forced) ? kTopKey : key;
  // no histogram: the compact TOPK counts the fine digits from its staged row
  // (indexer_batch_topk.cuh)
  static_assert(!token_counted(kSmallMaxBlocks + 1), "SCORE counts no histogram row");
}

// One warp: tokens t0 .. t0 + kNT - 1 of its eight blocks blk0 .. blk0 + 7 (lane quadrant D
// columns at dq): per token the head maximum (tcgen05.ld.red), the mask of blocks at or beyond the
// token's current block, the centroid maximum over lanes 4 j .. 4 j + 3; then lane 4 j + c stores
// and counts the tokens t0 + 4 p + c, and the group maxima of a streaming request (16 blocks: this
// warp's eight and the neighbour quadrant's, combined by red.max on the zeroed group word).
// In a call that is not delegated (policy::score_delegated: the loader accounts the CTA's SCORE
// arrivals itself; score_loop's warp_done, score_produce_w's warp_word: the same call-uniform test)
// the done word counts warp arrivals: every consumer warp adds 1 after its readout of a unit
// (done_arrive_warp: __syncwarp orders the warp's key / group-maximum stores before lane 0's
// red.release.cta; eight writers, atomic RMWs). The eight warps pass one consumer barrier per unit
// (the staging barrier) after their readout of the previous unit, so no warp is more than one unit
// ahead of another: the word reaches 8 (k + 1) exactly when every warp's readout of the CTA's units
// 0 .. k is stored, and the loader's done count is the word / 8 (done_units; its ld.acquire.cta
// reads the last RMW of a release sequence that every earlier arrival heads, so it synchronizes
// with all of them). So the streaming request's last unit is counted right after its readout, not
// after the CTA's next unit's staging barrier. Every other call keeps consumer thread 0's
// st.release.cta of the count after the next unit's staging barrier (or the closing barrier).
static_assert(kConsumerWarps == 8, "the done word counts eight warp arrivals per unit");
__device__ __forceinline__ void done_arrive_warp(uint32_t done_s, int lane) {
  __syncwarp();
  if (lane == 0)
    asm volatile("red.release.cta.shared::cta.add.u32 [%0], 1;" ::"r"(done_s) : "memory");
}
template <int kNT, bool kGM = true>
__device__ __forceinline__ void readout_km(const ScoreArgs &a, const BatchShape &s, int breq,
                                           uint32_t dq, int blk0, int t0, int lane, RowCache &rc) {
  static_assert(kNT == 4 || kNT == 8, "four or eight tokens per warp");
  const int c = lane & 3, j = lane >> 2, blk = blk0 + j;
  float hm[kNT];
  float keep[kNT / 4];
  // Reduce the four centroids and scatter one token per lane in each group of four.
  const auto centroid_batch = [&](int k) {
    const float *m = hm + 4 * k;
    const bool hb = (c & 2) != 0, lb = (c & 1) != 0;
    float k0 = hb ? m[2] : m[0], k1 = hb ? m[3] : m[1];
    k0 = fmaxf(k0, __shfl_xor_sync(kFull, hb ? m[0] : m[2], 2));
    k1 = fmaxf(k1, __shfl_xor_sync(kFull, hb ? m[1] : m[3], 2));
    float kk = lb ? k1 : k0;
    kk = fmaxf(kk, __shfl_xor_sync(kFull, lb ? k0 : k1, 1));
    keep[k] = kk;
  };
  {
    float d[4][16];
#pragma unroll
    for (int i = 0; i < 4; ++i)
      tmem_ld16_max(dq + uint32_t(16 * (t0 + i)), d[i], hm[i]);
    tc_ld_wait();
#pragma unroll
    for (int i = 0; i < 4; ++i)
      keep16(d[i]);
  }
  if constexpr (kNT == 8) {
    // the second batch in flight while the first batch's tokens are reduced
    float d[4][16];
#pragma unroll
    for (int i = 0; i < 4; ++i)
      tmem_ld16_max(dq + uint32_t(16 * (t0 + 4 + i)), d[i], hm[4 + i]);
    centroid_batch(0);
    tc_ld_wait();
#pragma unroll
    for (int i = 0; i < 4; ++i)
      keep16(d[i]);
    centroid_batch(1);
  } else {
    centroid_batch(0);
  }
  if (__builtin_expect(rc.b != breq || rc.t0 != t0, 0)) {
    // a new request (or token group): the thread's rows, once before the stores below (an unlikely
    // branch: the refill runs once per request per CTA, so its code stays off the hot loop's line)
#pragma unroll
    for (int pp = 0; pp < kNT / 4; ++pp)
      rc.r[pp] = score_row(a, s, breq, t0 + 4 * pp + c);
    rc.b = breq;
    rc.t0 = t0;
  }
#pragma unroll
  for (int p = 0; p < kNT / 4; ++p) {
    const ScoreRow &r = rc.r[p];
    const float mine = scaled(keep[p], blk < r.bs_t);
    store_and_count_km(r, mine, blk, blk < r.nblocks, c);
    // (kGM false: a call without a streaming request, whose rows have no group maxima)
    if (kGM && r.sum_t != nullptr) {
      // the warp's half of the group of 16 blocks (blk0 is a multiple of 8)
      const bool forced = blk < r.nb || blk >= r.ne;
      uint32_t gk =
          blk < r.nblocks ? ((forced && !r.select_forced) ? kTopKey : f32_desc_key(mine)) : 0u;
#pragma unroll
      for (int o = 4; o <= 16; o <<= 1) {
        const uint32_t other = __shfl_xor_sync(kFull, gk, o);
        gk = gk > other ? gk : other;
      }
      if (j == 0 && blk0 < r.nblocks)
        asm volatile(
            "red.relaxed.gpu.global.max.u32 [%0], %1;" ::"l"(r.sum_t + blk0 / kIdxSumBlocks),
            "r"(gk)
            : "memory");
    }
  }
}

// A key row's four 16-B chunks loaded in the conflict-free order (ch[c] holds chunk
// (c + rot) & 3, rot = (lane >> 1) & 3) back in order: a[4 k .. 4 k + 3] = chunk k, by two rotation
// steps chosen by the bits of rot (bit 0: back by one chunk, bit 1: by two), 32 word selects that
// stay branch-free although rot differs between the lanes of a warp (4-way select chains on uint4
// compile to divergent branches).
__device__ __forceinline__ void unrotate_chunks(const uint4 (&ch)[4], int rot, uint32_t (&a)[16]) {
  uint32_t w[16], b[16];
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    w[4 * c] = ch[c].x;
    w[4 * c + 1] = ch[c].y;
    w[4 * c + 2] = ch[c].z;
    w[4 * c + 3] = ch[c].w;
  }
  const bool r0 = (rot & 1) != 0, r1 = (rot & 2) != 0;
#pragma unroll
  for (int k = 0; k < 4; ++k)
#pragma unroll
    for (int e = 0; e < 4; ++e)
      b[4 * k + e] = r0 ? w[4 * ((k + 3) & 3) + e] : w[4 * k + e];
#pragma unroll
  for (int k = 0; k < 4; ++k)
#pragma unroll
    for (int e = 0; e < 4; ++e)
      a[4 * k + e] = r1 ? b[4 * ((k + 2) & 3) + e] : b[4 * k + e];
}

// All consumer threads, a 256-key unit: the key scales as stage_keys, and the raw rows
// into the tensor-memory key tile (kTmemACol): warp w writes half w / 4, lane quadrant w % 4, each
// thread its key row 128 (w / 4) + 32 (w % 4) + lane (its 64 code bytes: four 16-B shared loads,
// chunk (c + (lane >> 1)) & 3 at step c, so that each 8-lane phase of a load touches eight distinct
// 16-B bank groups, then put back in order) by one tcgen05.st of 16 columns. No generic shared
// store feeds the MMAs (no proxy fence); tcgen05.wait::st and tcgen05.fence::before_thread_sync
// order both stores before the barrier the MMA issuer waits.
__device__ __forceinline__ void stage_keys_tmem(uint32_t raw_s, uint32_t tmem, int tid) {
  constexpr int kTK = kMaxUnitKeys;
  const int lane = tid & 31, warp = tid >> 5;
  const uint32_t step = uint32_t(warp >> 2), quarter = (uint32_t(warp & 3) * 32u) << 16;
  uint32_t v[kTK / 32];
#pragma unroll
  for (int k = 0; k < kTK / 32; ++k)
    v[k] = m3idx::lds_u32(raw_s + kRawCodeBytes + uint32_t(32 * k + lane) * 8u + 4u * step);
  tmem_st_scales<kTK / 32, false>(tmem + kTmemSfbCol + quarter + step * kTmemSfbStepCols, v);
  const uint32_t row = 128u * step + 32u * uint32_t(warp & 3) + uint32_t(lane);
  const int rot = (lane >> 1) & 3;
  uint4 ch[4];
#pragma unroll
  for (int c = 0; c < 4; ++c)
    ch[c] = m3idx::lds_128(raw_s + row * 64u + uint32_t((c + rot) & 3) * 16u);
  uint32_t a[16];
  unrotate_chunks(ch, rot, a);
  tmem_st16(tmem + quarter + kTmemACol + kTmemAHalfCols * step, a);
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory"); // both stores are written
  tc_fence_before();
}
// All consumer threads: the raw key rows of a stage into the core-matrix layout (the
// conflict-free mapping of the single-request stack) and the key scales of one K step per warp
// into tensor memory.
template <int kTK>
__device__ __forceinline__ void stage_keys(uint32_t raw_s, uint32_t b_s, uint32_t sfb, int tid) {
  constexpr int kChunks = kTK * 4;
  // the key scales of one K step per warp into tensor memory first (their tcgen05.st retires while
  // the tile is copied; tcgen05.wait::st below), then the raw rows into the core-matrix layout
  const int lane = tid & 31, warp = tid >> 5;
  const uint32_t step = uint32_t(warp >> 2);
  uint32_t v[kTK / 32];
#pragma unroll
  for (int k = 0; k < kTK / 32; ++k)
    v[k] = m3idx::lds_u32(raw_s + kRawCodeBytes + uint32_t(32 * k + lane) * 8u + 4u * step);
  tmem_st_scales<kTK / 32, false>(
      sfb + ((uint32_t(warp & 3) * 32u) << 16) + step * kTmemSfbStepCols, v);
#pragma unroll
  for (int j = 0; j < (kChunks + kConsumerThreads - 1) / kConsumerThreads; ++j) {
    const int i = tid + j * kConsumerThreads;
    if (i < kChunks) {
      const int lo = i & 7;
      const int n = ((i >> 5) << 3) | lo, kc = ((lo >> 1) + (i >> 3)) & 3;
      m3idx::sts_128(b_s + uint32_t(kc) * b_lbo(kTK) + uint32_t(n >> 3) * kOpSbo +
                         uint32_t(n & 7) * 16u,
                     m3idx::lds_128(raw_s + uint32_t(n) * 64u + uint32_t(kc) * 16u));
    }
  }
  m3idx::fence_proxy_async();
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory"); // the scales are written
  tc_fence_before();
}
template <uint32_t kSfaCol = kTmemSfaCol>
__device__ __forceinline__ void stage_q_scales(const ScoreCta &c, uint32_t a_s, int tid) {
  const int lane = tid & 31, warp = tid >> 5;
  const uint32_t step = uint32_t(warp >> 2);
  uint32_t v[4];
#pragma unroll
  for (int k = 0; k < 4; ++k)
    v[k] = m3idx::lds_u32(a_s + kQImgScaleOff + uint32_t(32 * k + lane) * 8u + 4u * step);
  tmem_st_scales<4>(c.tmem + kSfaCol + ((uint32_t(warp & 3) * 32u) << 16) + step * kTmemSfStepCols,
                    v);
  tc_fence_before();
}
// All consumer threads, a three-page unit: the key scales of K step w / 4 (12 columns,
// rows 32 k + lane) into lane quadrant w % 4; the key row 128 (w / 4) + 32 (w % 4) + lane of halves
// 0 and 1 (its four 16-B chunks with stage_keys_tmem's bank rotation, one tcgen05.st of 16
// columns), and the K step w / 4 half (two chunks, one tcgen05.st of 8 columns) of row 256 + 32 (w
// % 4) + lane (half 2); tcgen05.wait::st and tcgen05.fence::before_thread_sync order the stores
// before the barrier the MMA issuer waits (no generic store feeds the MMAs).
__device__ __forceinline__ void stage_keys_tmem3(uint32_t raw_s, uint32_t tmem, int tid) {
  const int lane = tid & 31, warp = tid >> 5;
  const uint32_t step = uint32_t(warp >> 2), quarter = (uint32_t(warp & 3) * 32u) << 16;
  {
    uint32_t v[8], v4[4];
#pragma unroll
    for (int k = 0; k < 8; ++k)
      v[k] = m3idx::lds_u32(raw_s + kW3RawCodeBytes + uint32_t(32 * k + lane) * 8u + 4u * step);
#pragma unroll
    for (int k = 0; k < 4; ++k)
      v4[k] =
          m3idx::lds_u32(raw_s + kW3RawCodeBytes + uint32_t(32 * (8 + k) + lane) * 8u + 4u * step);
    tmem_st_scales<8, false>(tmem + kW3SfbCol + quarter + step * kW3SfbStepCols, v);
    tmem_st_scales<4, false>(tmem + kW3SfbCol + quarter + step * kW3SfbStepCols + 8u, v4);
  }
  {
    const uint32_t row = 128u * step + 32u * uint32_t(warp & 3) + uint32_t(lane);
    const int rot = (lane >> 1) & 3;
    uint4 ch[4];
#pragma unroll
    for (int c = 0; c < 4; ++c)
      ch[c] = m3idx::lds_128(raw_s + row * 64u + uint32_t((c + rot) & 3) * 16u);
    uint32_t a[16];
    unrotate_chunks(ch, rot, a);
    tmem_st16(tmem + quarter + kW3ACol + kTmemAHalfCols * step, a);
  }
  {
    // half 2, K step `step`: chunks 2 step and 2 step + 1 of the row (lanes 2..3 mod 4 load the
    // second chunk first: the eight lanes of a load phase spread over two bank groups per row pair)
    const uint32_t row = 256u + 32u * uint32_t(warp & 3) + uint32_t(lane);
    const uint32_t sw = uint32_t(lane >> 1) & 1u;
    const uint4 e0 = m3idx::lds_128(raw_s + row * 64u + (2u * step + sw) * 16u);
    const uint4 e1 = m3idx::lds_128(raw_s + row * 64u + (2u * step + (sw ^ 1u)) * 16u);
    const uint4 c0 = sw ? e1 : e0, c1 = sw ? e0 : e1;
    const uint32_t a8[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
    tmem_st_scales<8, false>(tmem + quarter + kW3ACol + 2u * kTmemAHalfCols + 8u * step, a8);
  }
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory"); // every store is written
  tc_fence_before();
}

// All consumer threads: the unit of stage st (A operand at a_s). The MMAs and their commit are
// issued by consumer thread kMmaIssuerTid. Thread 0 releases the stage once the MMA that read its
// key tile (in the stage) has completed -- a 256-key unit, whose key tile is in tensor memory, is
// released by the issuer at its MMA issue (the A slot: behind the done count). after_stage() runs
// after the staging barrier (thread 0's release of the previous unit's done count, beside the
// issuer's MMA issue); after_issue() runs on the issuer right after the commit.
template <int kTK, bool kGM = true, class AfterIssue, class AfterStage>
__device__ __forceinline__ void
unit_mma_readout(const ScoreArgs &a, const BatchShape &s, ScoreCta &c, int b, int key0,
                 uint32_t raw_s, uint32_t a_s, int st, int tid, AfterIssue &&after_issue,
                 RowCache &rc, AfterStage &&after_stage) {
  const int lane = tid & 31, warp = tid >> 5;
  // a narrow unit's key tile in its own stage (kStageTileOff; the 256-key unit's tile
  // is in tensor memory)
  const uint32_t b_s = raw_s + kStageTileOff;
  if constexpr (kTK == kMaxUnitKeys)
    stage_keys_tmem(raw_s, c.tmem, tid);
  else
    stage_keys<kTK>(raw_s, b_s, c.tmem + kTmemSfbCol, tid);
  m3idx::consumer_sync();
  if (tid == kMmaIssuerTid) {
    // key-major: per 128-key half h, D[128 h ..] = keys (A, M = 128) x Q image (B, N = 128); the
    // key scales of half h are the columns 4 h .. 4 h + 3 of the key-scale step (rows 32 k + lane)
    tc_fence_after();
    const uint64_t qdesc = smem_desc_kmajor(a_s);
    constexpr int kHalves = kTK > kTileKeys ? 2 : 1;
    constexpr uint32_t kKStep = (2u * b_lbo(kTK)) >> 4;
#pragma unroll
    for (int hh = 0; hh < kHalves; ++hh) {
      const uint64_t kdesc = smem_desc_kmajor(b_s + uint32_t(hh) * 16u * kOpSbo, b_lbo(kTK));
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        if constexpr (kTK == kMaxUnitKeys)
          // A from tensor memory: K step ks = the half's columns 8 ks .. 8 ks + 7
          umma_nvf4_ta(c.tmem + uint32_t(kTileKeys * hh),
                       c.tmem + kTmemACol + kTmemAHalfCols * uint32_t(hh) + 8u * uint32_t(ks),
                       qdesc + kDescKStep * ks, idesc_nvf4(kTileKeys),
                       c.tmem + kTmemSfbCol + kTmemSfbStepCols * ks + 4u * uint32_t(hh),
                       c.tmem + kTmemSfaCol + kTmemSfStepCols * ks, ks != 0);
        else
          umma_nvf4(c.tmem + uint32_t(kTileKeys * hh), kdesc + kKStep * ks, qdesc + kDescKStep * ks,
                    idesc_nvf4(kTileKeys),
                    c.tmem + kTmemSfbCol + kTmemSfbStepCols * ks + 4u * uint32_t(hh),
                    c.tmem + kTmemSfaCol + kTmemSfStepCols * ks, ks != 0);
      }
    }
    tc_commit(c.bar_s + 8u);
    // a 256-key unit's key tile and scales are in tensor memory: no MMA reads
    // its stage (every consumer read its rows before the barrier above), so it is released now
    if constexpr (kTK == kMaxUnitKeys)
      m3idx::mbar_arrive(c.empty_s + 8u * uint32_t(st));
    after_issue();
  }
  // beside the MMA issue (thread kMmaIssuerTid): the hook's release (thread 0, the previous unit's
  // done count) does not delay the MMAs; it follows the barrier above, which orders every thread's
  // readout stores of the previous unit before it
  after_stage();
  m3idx::mbar_wait(c.bar_s + 8u, c.rounds & 1u);
  ++c.rounds;
  tc_fence_after();
  if constexpr (kTK != kMaxUnitKeys)
    if (tid == 0)
      m3idx::mbar_arrive(c.empty_s + 8u * uint32_t(st)); // the stage's rows and key tile are read
  const int q = warp & 3;
  const uint32_t dq = c.tmem + ((uint32_t(q) * 32u) << 16);
  if constexpr (kTK == kMaxUnitKeys) {
    // warp w: half w / 4, quadrant w % 4, all eight tokens
    const int hh = warp >> 2;
    readout_km<8, kGM>(a, s, b, dq + uint32_t(kTileKeys * hh),
                       key0 / kRowsPerBlock + 32 * hh + 8 * q, 0, lane, rc);
  } else if (32 * q < kTK) {
    // warp w: quadrant w % 4 (keys present), tokens 4 (w / 4) .. + 3
    readout_km<4, kGM>(a, s, b, dq, key0 / kRowsPerBlock + 8 * q, 4 * (warp >> 2), lane, rc);
  }
  tc_fence_before();
}

// One warp, a three-page unit: lane quadrant D columns at dq, tokens t0 .. t0 + 3 of its eight
// blocks blk_q + 32 h .. + 7 of each half h, readout_km<4>'s arithmetic per half (head maximum by
// tcgen05.ld.red, the mask, the centroid reduce-scatter, the softmax scale, the key, the group
// maxima of a streaming request), the halves software-pipelined: half h + 1's loads are in flight
// while half h's tokens are reduced and stored (one tcgen05.wait::ld per half); each half's loads
// after the wait of its commit (mma_bar3(bar_s, h), phase parity par) and
// tcgen05.fence::after_thread_sync.
template <bool kGM>
__device__ __forceinline__ void readout3(const ScoreArgs &a, const BatchShape &s, int breq,
                                         uint32_t dq, int blk_q, int t0, int lane, RowCache &rc,
                                         uint32_t bar_s, uint32_t par) {
  const int c = lane & 3, j = lane >> 2;
  if (__builtin_expect(rc.b != breq || rc.t0 != t0, 0)) {
    rc.r[0] = score_row(a, s, breq, t0 + c);
    rc.b = breq;
    rc.t0 = t0;
  }
  const ScoreRow &r = rc.r[0];
  float hm[3][4];
  {
    // half 0's commit (mma_bar3), then its loads: halves 1 and 2 may still multiply
    m3idx::mbar_wait(mma_bar3(bar_s, 0), par);
    tc_fence_after();
    float d[4][16];
#pragma unroll
    for (int i = 0; i < 4; ++i)
      tmem_ld16_max(dq + uint32_t(16 * (t0 + i)), d[i], hm[0][i]);
    tc_ld_wait();
#pragma unroll
    for (int i = 0; i < 4; ++i)
      keep16(d[i]);
  }
  const auto half = [&](int hh) {
    const int blk0 = blk_q + 32 * hh, blk = blk0 + j;
    const float *m = hm[hh];
    const bool hb = (c & 2) != 0, lb = (c & 1) != 0;
    float k0 = hb ? m[2] : m[0], k1 = hb ? m[3] : m[1];
    k0 = fmaxf(k0, __shfl_xor_sync(kFull, hb ? m[0] : m[2], 2));
    k1 = fmaxf(k1, __shfl_xor_sync(kFull, hb ? m[1] : m[3], 2));
    float kk = lb ? k1 : k0;
    kk = fmaxf(kk, __shfl_xor_sync(kFull, lb ? k0 : k1, 1));
    const float mine = scaled(kk, blk < r.bs_t);
    store_and_count_km(r, mine, blk, blk < r.nblocks, c);
    if (kGM && r.sum_t != nullptr) {
      const bool forced = blk < r.nb || blk >= r.ne;
      uint32_t gk =
          blk < r.nblocks ? ((forced && !r.select_forced) ? kTopKey : f32_desc_key(mine)) : 0u;
#pragma unroll
      for (int o = 4; o <= 16; o <<= 1) {
        const uint32_t other = __shfl_xor_sync(kFull, gk, o);
        gk = gk > other ? gk : other;
      }
      if (j == 0 && blk0 < r.nblocks)
        asm volatile(
            "red.relaxed.gpu.global.max.u32 [%0], %1;" ::"l"(r.sum_t + blk0 / kIdxSumBlocks),
            "r"(gk)
            : "memory");
    }
  };
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    // half hh + 1's commit before its loads
    m3idx::mbar_wait(mma_bar3(bar_s, hh + 1), par);
    tc_fence_after();
    float d[4][16];
#pragma unroll
    for (int i = 0; i < 4; ++i)
      tmem_ld16_max(dq + uint32_t(kTileKeys * (hh + 1) + 16 * (t0 + i)), d[i], hm[hh + 1][i]);
    half(hh);
    tc_ld_wait();
#pragma unroll
    for (int i = 0; i < 4; ++i)
      keep16(d[i]);
  }
  half(2);
}

// All consumer threads: a three-page unit of stage st (A operand at a_s), the counterpart of
// unit_mma_readout: the staging (stage_keys_tmem3), one consumer barrier, the issuer's
// (kMmaIssuerTid) six MMAs (per 128-key half h: D[128 h ..] = keys (A from tensor memory,
// M = 128) x the Q image (B, N = 128), K steps 0 and 1) and one commit per half (mma_bar3), then
// its release of the stage (rows read before the barrier; the A slot: behind the done count); warp
// w reads lane quadrant w % 4 of the halves for tokens 4 (w / 4) .. + 3 (readout_km<4>, the narrow
// units' token split).
template <bool kGM = true, class AfterStage>
__device__ __forceinline__ void unit_mma_readout3(const ScoreArgs &a, const BatchShape &s,
                                                  ScoreCta &c, int b, int key0, uint32_t raw_s,
                                                  uint32_t a_s, int st, int tid, RowCache &rc,
                                                  AfterStage &&after_stage) {
  const int lane = tid & 31, warp = tid >> 5;
  stage_keys_tmem3(raw_s, c.tmem, tid);
  m3idx::consumer_sync();
  if (tid == kMmaIssuerTid) {
    tc_fence_after();
    const uint64_t qdesc = smem_desc_kmajor(a_s);
#pragma unroll
    for (int hh = 0; hh < 3; ++hh) {
#pragma unroll
      for (int ks = 0; ks < 2; ++ks)
        umma_nvf4_ta(c.tmem + uint32_t(kTileKeys * hh),
                     c.tmem + kW3ACol + kTmemAHalfCols * uint32_t(hh) + 8u * uint32_t(ks),
                     qdesc + kDescKStep * ks, idesc_nvf4(kTileKeys),
                     c.tmem + kW3SfbCol + kW3SfbStepCols * ks + 4u * uint32_t(hh),
                     c.tmem + kW3SfaCol + kTmemSfStepCols * ks, ks != 0);
      tc_commit(mma_bar3(c.bar_s, hh)); // the half's MMAs (and the earlier halves')
    }
    // the key tile is in tensor memory: the stage is released at the issue
    m3idx::mbar_arrive(c.empty_s + 8u * uint32_t(st));
  }
  // beside the MMA issue: the previous unit's done count (thread 0; every thread's readout of it
  // precedes the barrier above)
  after_stage();
  // the halves' commits are waited inside the readout, each before its half's loads
  const uint32_t par = c.rounds & 1u;
  ++c.rounds;
  const int q = warp & 3;
  const uint32_t dq = c.tmem + ((uint32_t(q) * 32u) << 16);
  readout3<kGM>(a, s, b, dq, key0 / kRowsPerBlock + 8 * q, 4 * (warp >> 2), lane, rc, c.bar_s, par);
  tc_fence_before();
}

// Producer lane 0: n completed units of request b on its SCORE ticket. The units' stores are
// ordered before the release by the consumers' barrier, consumer thread 0's st.release.cta of the
// done count and this thread's ld.acquire.cta of it (a warp_done call: each warp's __syncwarp and
// red.release.cta arrival, and this thread's ld.acquire.cta of the word). In a ready-queue call the
// arrival is atom.add.release.gpu: the U_b-th calls done(b) -- the enqueue, whose fence.acq_rel.gpu
// is the acquire of the earlier arrivals and the release of the entries, so it carries the
// request's SCORE results to the claimers -- and sets stamp_s[b] = epoch (a relaxed store: no
// reader within the call). In a call of direct TOPK claims (topk_direct_call) the arrival is
// red.release.gpu.add (no round trip on the accounting thread, so its go[2] arrival and the CTA's
// first TOPK claim come sooner): the claimers acquire the arrivals from the ticket themselves, and
// the claimer of the request's first TOPK unit (the claim that returns U_b, exactly one) stores
// stamp_s[b] (indexer_batch_topk.cuh topk_claim_direct).
template <class Done>
__device__ __forceinline__ void score_flush(const ScoreArgs &a, const BatchShape &s, int b,
                                            uint32_t n, Done &&done) {
  if (n == 0u)
    return;
  if (topk_direct_call(s)) {
    m3idx::red_release_gpu_add(a.ticket_s + b, n);
    return;
  }
  const uint32_t units = uint32_t(request_score_units(s.past[b], s.score_width));
  const uint32_t old = m3idx::atom_add_release_gpu(a.ticket_s + b, n);
  if (old + n == units) {
    // the ticket keeps its count U_b (a direct call's TOPK claims then add to it,
    // indexer_batch_topk.cuh topk_claim_direct) until the call's last CTA resets it at its exit
    // (indexer_batch_body.cuh, beside the other counting tickets)
    // no fence before done(b): the enqueue's fence.acq_rel.gpu (indexer_batch_topk.cuh
    // topk_enqueue_request) is the acquire of every earlier arrival (they precede this RMW in the
    // ticket's modification order) and the release of the entries; stamp_s is a protocol word that
    // no thread of the call reads, so a relaxed store
    done(b); // the TOPK units first: no reader of stamp_s waits within the call
    m3idx::st_relaxed_gpu(a.stamp_s + b, a.epoch);
  }
}
__device__ __forceinline__ uint32_t ld_acquire_cta_shared(uint32_t a) {
  uint32_t v;
  asm volatile("ld.acquire.cta.shared::cta.u32 %0, [%1];" : "=r"(v) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ void st_release_cta_shared(uint32_t a, uint32_t v) {
  asm volatile("st.release.cta.shared::cta.u32 [%0], %1;" ::"r"(a), "r"(v) : "memory");
}
// the CTA's completed SCORE units: the done word, or its warp arrivals / 8 in a call
// whose consumers arrive per warp (warp_word: done_arrive_warp)
__device__ __forceinline__ uint32_t done_units(uint32_t done_s, bool warp_word) {
  const uint32_t v = ld_acquire_cta_shared(done_s);
  return warp_word ? v / uint32_t(kConsumerWarps) : v;
}
__device__ __forceinline__ uint32_t lds_u8(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared::cta.u8 %0, [%1];" : "=r"(v) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ void sts_u8(uint32_t a, uint32_t v) {
  asm volatile("st.shared::cta.u8 [%0], %1;" ::"r"(a), "r"(v) : "memory");
}

// The accountant (producer warp 3, lane 0) in a delegated call (policy::score_delegated): the CTA's
// SCORE ticket arrivals. It reads the consumers' done count (ld.acquire.cta: their stores precede
// it through the end-of-unit barrier and consumer thread 0's st.release.cta), maps each completed
// unit to its request through the loader's ring, keeps one run of a request pending and adds it
// with one atom.add.release.gpu (score_flush) once the run cannot grow (the next issued unit is
// another request, nothing is issued past it, or the loader is done); the U_b-th arrival hands
// request b's TOPK units on (done). When every issued unit is accounted after the loader's final
// count it arrives on go[2]. The loader therefore never waits on a ticket release.
template <class Done>
__device__ __forceinline__ void score_account(const ScoreArgs &a, const BatchShape &s,
                                              const ScoreCta &cm, Done &&done) {
  const ScoreCta c = cm; // a register copy (score_loop's reason)
  if (s.score_units == 0 ||
      !policy::score_delegated(s.n_requests, policy::score_units_eq(s.score_units, s.score_width),
                               kGrid))
    return;
  const uint32_t issued_s = c.done_s + (kIssuedOff - kDoneOff);
  const uint32_t final_s = c.done_s + (kFinalOff - kDoneOff);
  const uint32_t acct_s = c.done_s + (kAcctOff - kDoneOff);
  const uint32_t ring_s = c.done_s + (kRingOff - kDoneOff);
  uint32_t accounted = 0u, run_n = 0u;
  int run_b = -1;
#pragma unroll 1
  for (;;) {
    const uint32_t fin = ld_acquire_cta_shared(final_s);
    const uint32_t d = ld_acquire_cta_shared(c.done_s);
    const bool progress = accounted < d;
#pragma unroll 1
    while (accounted < d) {
      const int b = int(lds_u8(ring_s + accounted % kAcctRing));
      if (b != run_b) {
        score_flush(a, s, run_b, run_n, done);
        run_b = b;
        run_n = 0u;
      }
      ++run_n;
      ++accounted;
    }
    if (progress)
      st_release_cta_shared(acct_s, accounted); // the loader may reuse the ring bytes below it
    if (run_n != 0u) {
      const uint32_t iss = ld_acquire_cta_shared(issued_s);
      if (accounted == iss || (fin != kNotFinal && accounted == fin) ||
          int(lds_u8(ring_s + accounted % kAcctRing)) != run_b) {
        score_flush(a, s, run_b, run_n, done);
        run_n = 0u;
      }
    }
    if (fin != kNotFinal && accounted == fin)
      break;
    if (!progress)
      __nanosleep(32);
  }
  m3idx::mbar_arrive(c.go_s + 16u); // the consumers' TOPK phase sees the CTA's completions
}

// All 256 consumer threads: the CTA's SCORE units at the call's width kTK (call-uniform), one
// compact loop per width: the stages in order until the producer's sentinel, each unit staged,
// multiplied and read out by unit_mma_readout. One consumer barrier per unit: the barrier between
// unit k + 1's staging and its MMA issue also follows every thread's readout of unit k (program
// order), so it orders unit k's tensor-memory loads before the next MMA overwrites D and unit k's
// key / group-maximum stores before thread 0's st.release.cta of the done count k + 1, which thread
// 0 issues after that barrier once it has issued and committed unit k + 1's MMAs; after the
// sentinel one closing barrier and the last done count. A warp_done call (no accountant) counts
// each warp's readout of a unit on the done word instead (done_arrive_warp), released at once.
// kWD: the done-count form, fixed at compile time for the calls without a streaming request at the
// 384- and 256-key widths (score_loop_call: kWdThread0 for a delegated call, kWdWarp for any
// other), so a delegated call's loop holds no per-warp arrival code and a non-delegated call's loop
// no thread-0 release; kWdRuntime (the calls with a streaming request and the narrow widths) tests
// the call at run time. Every form answers score_produce_w's call-uniform test
// (warp_word = !delegated).
constexpr int kWdThread0 = 0, kWdWarp = 1, kWdRuntime = 2;
template <int kTK, bool kGM, int kWD>
__device__ __forceinline__ void score_loop(const ScoreArgs &a, const BatchShape &s, ScoreCta &cm,
                                           RowCache &rc, int tid, uint32_t fence_reqs) {
  // the loop works on a register copy of the CTA's SCORE state: the caller's object lives in local
  // memory (its address reaches out-of-line code), so every field read after an asm statement with
  // a memory clobber (each MMA issue, barrier wait, fence) would be a local load on the unit's
  // chain; the copy's address reaches inline code only. The three counters the loop advances are
  // written back at its end.
  ScoreCta c = cm;
  // the stage cseq % kNSt and its full parity (cseq / kNSt) & 1, advanced with cseq (no division on
  // the consumers' per-unit path); kNSt / the stage stride of the call width (stages_of: four
  // three-page stages, else six)
  constexpr int kNSt = stages_of(kTK);
  constexpr uint32_t kStBytes = stage_bytes_of(kTK);
  uint32_t cst = c.cseq % uint32_t(kNSt), cph = (c.cseq / uint32_t(kNSt)) & 1u;
  const uint32_t cseq0 = c.cseq; // units of the CTA whose done count is already released
  // call-uniform: a call whose loader accounts (no accountant): the warps arrive on the done word
  // themselves (done_arrive_warp; the same test as score_produce_w's warp_word; a call without a
  // streaming request has no designated CTA, so workers = kGrid on both sides)
  const uint32_t warp_done =
      kWD == kWdThread0 ? 0u
      : kWD == kWdWarp
          ? 1u
          : (policy::score_delegated(s.n_requests,
                                     policy::score_units_eq(s.score_units, s.score_width), kGrid)
                 ? 0u
                 : 1u);
#pragma unroll 1
  for (;;) {
    int4 h;
    m3idx::mbar_wait(c.full_s + 8u * cst, cph);
    {
      // the stage header (written by the producer before its arrival on full[stage]): one 16-B
      // shared load after the wait
      const uint32_t ha = c.hdr_s + 16u * cst;
      asm volatile("ld.volatile.shared.v4.s32 {%0, %1, %2, %3}, [%4];"
                   : "=r"(h.x), "=r"(h.y), "=r"(h.z), "=r"(h.w)
                   : "r"(ha)
                   : "memory");
    }
    const int su = h.x;
    if (su < 0)
      break;
    const int st = int(cst);
    // the done count of the previous unit (released after this unit's staging barrier)
    const uint32_t prev_done = c.cseq;
    ++c.cseq;
    if (++cst == uint32_t(kNSt)) {
      cst = 0u;
      cph ^= 1u;
    }
    const int b = h.y, key0 = h.z, aslot = h.w & 1, agen = h.w >> 1;
    const uint32_t a_s = c.pipe_s + (aslot ? kPA1 : kPA0);
    const uint32_t raw_s = c.pipe_s + kPStage0 + uint32_t(st) * kStBytes;
    if (__builtin_expect(agen != c.sfa_gen, 0)) { // once per request per CTA: off the hot line
      stage_q_scales<sfa_col_of(kTK)>(c, a_s, tid);
      c.sfa_gen = agen;
    }
    const auto release_prev = [&] {
      // every thread's readout of the previous unit precedes this barrier: its keys, counts and
      // group maxima are stored before the done count's release (not in a warp_done call, whose
      // warps arrive on the done word after their readout, below)
      if (tid == 0 && warp_done == 0 && prev_done != cseq0)
        st_release_cta_shared(c.done_s, prev_done);
    };
    if constexpr (kTK > kMaxUnitKeys)
      unit_mma_readout3<kGM>(a, s, c, b, key0, raw_s, a_s, st, tid, rc, release_prev);
    else
      unit_mma_readout<kTK, kGM>(a, s, c, b, key0, raw_s, a_s, st, tid, [] {}, rc, release_prev);
    // the unit's key rows (generic global stores), which the compact and doubled TOPK units' bulk
    // copies read behind the request's SCORE ticket: in a unit of a request with such readers (bit
    // b of fence_reqs, score_loop_call; b is the unit's request, the same in every thread) every
    // writing thread's own fence.proxy.async.global before the done count's release that heads the
    // publication (the warp's arrival below, or thread 0's release after the next unit's staging
    // barrier / the closing barrier); the TOPK units' fences after their claims stay. The small,
    // paired and streaming selects read the rows with __ldcg (generic proxy): no fence in a unit of
    // a request without a compact token (per request: a mixed call's long request, most of its
    // units, has none)
    if ((fence_reqs >> b) & 1u)
      asm volatile("fence.proxy.async.global;" ::: "memory");
    if (warp_done != 0)
      done_arrive_warp(c.done_s, tid & 31); // the warp's readout of the unit is stored
  }
  // the last unit's stores before its done count's release (in a warp_done call the warps' arrivals
  // counted it; the barrier still closes the loop)
  if (c.cseq != cseq0) {
    m3idx::consumer_sync();
    if (tid == 0 && warp_done == 0)
      st_release_cta_shared(c.done_s, c.cseq);
  }
  cm.rounds = c.rounds;
  cm.cseq = c.cseq;
  cm.sfa_gen = c.sfa_gen;
}
__device__ __forceinline__ void score_loop_call(const ScoreArgs &a, const BatchShape &s,
                                                ScoreCta &c, RowCache &rc, int tid) {
  static_assert(request_score_width(0, 256) == 256, "every request takes the call's width");
  // the group maxima are written only for requests with a streaming token (score_row: sum_t), so
  // a call without one (any_streaming == 0) runs a loop without their code; three-page
  // units (kW3Keys) first. A three-page call has no request with a streaming token
  // (policy::score_width3_ok is false for such a call, indexer_batch_shape.cuh call_score_width and
  // batch_shape_load_warp: any_long), so its loop is built without the group maxima' code only.
  // The 384-key loop and the 256-key loop of a call without a streaming request are built per
  // done-count form (kWD, score_loop), chosen by the same call-uniform test as score_produce_w's
  // warp_word (such a call has no designated CTA: workers = kGrid on both sides).
  const bool delegated = policy::score_delegated(
      s.n_requests, policy::score_units_eq(s.score_units, s.score_width), kGrid);
  // a request's key rows have async-proxy readers when it has a token on the compact TOPK path
  // (256 < C <= 16384: its single or doubled unit bulk-copies the row; C grows with the token, so a
  // request has one iff its last token's C exceeds 256 and its first token's C is at most 16384);
  // one request per lane (B <= 32), a warp ballot (bit r: request r): the same mask in every warp
  static_assert(m3batch::seg::ThisRange::kBMax <= 32, "one request per lane");
  const int vl = tid & 31;
  const uint32_t fence_reqs = __ballot_sync(
      0xffffffffu, vl < s.n_requests &&
                       token_blocks(s.past[vl], kTokensPerRequest - 1) > kSmallMaxBlocks &&
                       token_blocks(s.past[vl], 0) <= kCompactMaxBlocks);
  if (s.score_width == kW3Keys) {
    if (delegated)
      score_loop<kW3Keys, false, kWdThread0>(a, s, c, rc, tid, fence_reqs);
    else
      score_loop<kW3Keys, false, kWdWarp>(a, s, c, rc, tid, fence_reqs);
  } else if (s.any_streaming != 0) {
    // the 256-key loop of a call with a streaming request per done-count form too (the same
    // call-uniform test: a call with a designated streaming CTA has the same delegation answer for
    // kGrid and kGrid - kStreamDesignatedCtas workers, BatchShape::stream_req)
    if (s.score_width == 256 && delegated)
      score_loop<256, true, kWdThread0>(a, s, c, rc, tid, fence_reqs);
    else if (s.score_width == 256)
      score_loop<256, true, kWdWarp>(a, s, c, rc, tid, fence_reqs);
    else if (s.score_width == 128)
      score_loop<128, true, kWdRuntime>(a, s, c, rc, tid, fence_reqs);
    else if (s.score_width == 64)
      score_loop<64, true, kWdRuntime>(a, s, c, rc, tid, fence_reqs);
    else
      score_loop<32, true, kWdRuntime>(a, s, c, rc, tid, fence_reqs);
  } else if (s.score_width == 256) {
    if (delegated)
      score_loop<256, false, kWdThread0>(a, s, c, rc, tid, fence_reqs);
    else
      score_loop<256, false, kWdWarp>(a, s, c, rc, tid, fence_reqs);
  } else if (s.score_width == 128) {
    score_loop<128, false, kWdRuntime>(a, s, c, rc, tid, fence_reqs);
  } else if (s.score_width == 64) {
    score_loop<64, false, kWdRuntime>(a, s, c, rc, tid, fence_reqs);
  } else {
    score_loop<32, false, kWdRuntime>(a, s, c, rc, tid, fence_reqs);
  }
}

// One thread: relaxed polls of a ticket until it holds `count` (every arrival of the call: the
// ticket counts from 0 within the call and is reset only at the call's exit), then the acquire
// fence (the arrivals are atom.add.release.gpu). Each poll waits for its read's round trip, then a
// 32-ns back-off before the next: the loaders of a call poll one L2 line of Q tickets, which the Q
// items' arrivals update.
__device__ __forceinline__ void wait_count(const uint32_t *ticket, uint32_t count) {
  while (m3idx::ld_relaxed_gpu(ticket) != count)
    __nanosleep(32);
  m3idx::fence_acquire_gpu();
}
// One thread: relaxed polls of a stamp until it holds the call's epoch, then the acquire.
__device__ __forceinline__ void wait_stamp(const uint32_t *stamp, uint32_t epoch) {
  if (m3idx::ld_relaxed_gpu(stamp) != epoch) {
    do
      __nanosleep(32);
    while (m3idx::ld_relaxed_gpu(stamp) != epoch);
  }
  m3idx::fence_acquire_gpu();
}

// Producer warp 0, lane 0: the CTA's SCORE units in claim order into the stages (every unit is
// claimed; no unit belongs to a CTA before its claim). The CTA's first claim
// follows go[0] only (the PROJ ring is free: at once for a CTA without a PROJ unit), so its first
// units load while the consumers run their QKFIN items; every later claim follows go[1] (the
// consumers are in SCORE). A deep call (policy::kScoreRangedMinB requests and
// kScoreRangedMinUnitsPerWorker units per worker) has `workers` range slots -- slot k is the
// contiguous LPT range [k R / workers, (k + 1) R / workers) of the ranged share's R units -- and a
// remainder [R, units); another call has no slot and its remainder is the whole table. The first
// claim of a deep call takes the next slot (its range is then issued in batches of the chunk,
// without further claims); every other claim takes remainder units: policy::score_chunk(width,
// any_streaming, ranged) units while at least chunk x workers remain past the CTA's last claim
// position, then pairs while at least 2 x workers remain, then single units (claims only while
// fewer than kScoreClaimDepth issued units lack a done count; deep calls: kStages). Once a claim
// shows the remainder claimed out, a slot that no CTA has claimed yet (its CTA is not resident) is
// claimed and run here; when the remainder is claimed out and every slot is claimed (both counts
// come back with every claim: score_claim64), the stage after the CTA's last unit holds unit -1. A
// batch's block-table words are read together. `workers` (kGrid, or kGrid - kStreamDesignatedCtas
// in a call with a designated streaming request) also scales the delegation test. Element j of a
// small register array by predicated selects (the rolled issue loop of score_produce keeps the
// chunk's arrays in registers).
template <int N> __device__ __forceinline__ int pick_int(const int (&a)[N], int j) {
  int r = a[0];
#pragma unroll
  for (int k = 1; k < N; ++k)
    r = j == k ? a[k] : r;
  return r;
}

// Producer warp 0, lane 0 of a designated streaming CTA (indexer_batch_policy.h
// kStreamDesignatedCtas, BatchShape::stream_req): no SCORE unit -- the sentinel stage (unit -1) for
// its consumers; in a delegated call the final count 0 for the accountant, which then arrives on
// go[2] at once (score_account), else go[2] itself (no unit to account: score_produce's end).
__device__ __forceinline__ void score_sentinel(const ScoreCta &c, bool delegated) {
  m3idx::mbar_wait(c.empty_s, 1u); // stage 0's first use (a fresh barrier: returns at once)
  c.hdr[0] = make_int4(-1, -1, 0, 0);
  m3idx::mbar_arrive(c.full_s);
  if (delegated)
    st_release_cta_shared(c.done_s + (kFinalOff - kDoneOff), 0u);
  else
    m3idx::mbar_arrive(c.go_s + 16u);
}

// The SCORE claim words of the call (its kClaimScore line, words 0 and 1: one aligned u64, both
// reset by the call's last CTA, indexer_batch_shape.cuh cta_exit): word 0 counts the claimed
// remainder units (an add of n), word 1 the claimed range slots of a deep call (an add of 1 << 32);
// one atomic returns both counts. (A fused call's claims are 32-bit adds on word 0 only; no call
// mixes the two.)
static_assert(priv::kLine % 8u == 0u && claim_off(1, priv::kClaimScore) % 8u == 0u,
              "the SCORE claim words form an aligned u64");
__device__ __forceinline__ unsigned long long score_claim64(uint32_t *claim, unsigned long long v) {
  return atomicAdd(reinterpret_cast<unsigned long long *>(claim), v);
}

// kW3: a call of three-page units (stages_of / stage_bytes_of of kW3Keys, three copies of codes
// and scales per unit); one instantiation per width class, so the
// two-page loader's issue path keeps its compile-time geometry and registers (score_produce below
// dispatches).
// kDel: the call's accounting form, policy::score_delegated(...) of this call (the dispatcher's
// call-uniform test): a delegated call's loop carries no accounting code (the accountant warp's
// role), a non-delegated call's no ring-byte bound
template <bool kW3, bool kDel, class Done>
__device__ __forceinline__ void score_produce_w(const ScoreArgs &a, const BatchShape &s,
                                                const ScoreCta &cm, int workers, bool ring_busy,
                                                Done &&done) {
  // a register copy of the CTA's SCORE state (score_loop's reason: the caller's object is in local
  // memory; the copy's address reaches inline code only)
  const ScoreCta c = cm;
  // the chunk arrays; claims of `chunk` units (a kW3 call claims at most policy::kScoreChunk3, so
  // its arrays hold that many)
  constexpr int kChunk = kW3 ? policy::kScoreChunk3 : policy::kScoreChunkMax;
  // the range bounds' 32-bit products: k + 1 <= kGrid slots, at most one unit per SCORE key, every
  // request's keys at most kIdxCentroids blocks_of(max_context + 8) (max_context 2^20, the plan's)
  static_assert(uint64_t(kGrid) * uint64_t(m3batch::seg::ThisRange::kBMax) *
                        uint64_t(kIdxCentroids) * uint64_t(m3batch::blocks_of((1 << 20) + 8)) <
                    (uint64_t(1) << 32),
                "SCORE range bounds in 32 bits");
  const int units = s.score_units;
  if (units == 0)
    return;
  const uint64_t evict_first = m3idx::l2_evict_first();
  if (ring_busy)
    m3idx::mbar_wait(c.go_s, 0u);
  // deep calls: `workers` claimed range slots over the table's first R units, then claimed chunks
  // of the remainder [R, units); other calls: claimed chunks of the whole table
  const bool ranged = s.n_requests >= policy::kScoreRangedMinB &&
                      units >= policy::kScoreRangedMinUnitsPerWorker * workers;
  const int chunk = policy::score_chunk(s.score_width, s.any_streaming != 0, ranged);
  // the width class's stage geometry (four three-page stages, else six)
  constexpr int nst = kW3 ? kW3Stages : kStages;
  constexpr uint32_t stb = kW3 ? kW3StageBytes : kStageBytes;
  constexpr uint32_t rco = kW3 ? kW3RawCodeBytes : kRawCodeBytes;
  // the ranged share: kScoreRangedNum / kScoreRangedDen of the table; the units of the leading
  // requests with a streaming token past the share are claimed in chunks with the remainder, so the
  // CTAs whose ranges end first absorb them and the streaming request's SCORE does not end with the
  // slowest CTA's range
  const int ranged_units =
      !ranged ? 0
      : s.any_streaming != 0
          ? int(int64_t(units) * policy::kScoreRangedNumStream / policy::kScoreRangedDenStream)
          : int(int64_t(units) * policy::kScoreRangedNum / policy::kScoreRangedDen);
  const int n_slots = ranged ? workers : 0;         // the range slots (claimed)
  const int claim_base = ranged ? ranged_units : 0; // the remainder's first unit
  int next_ranged = 0, r1 = 0; // the current range [.., r1), issued in batches from next_ranged
  int slots_seen = 0;          // claimed slots known (counts only grow within a call)
  bool rem_out = claim_base >= units; // the remainder is empty or claimed out
  bool dynamic = false, first_claim = true, slot_turn = ranged;
  int last = claim_base; // the CTA's last remainder claim position
  uint32_t seq = 0;
  // stage seq % kStages and its phase parity (seq / kStages) & 1, advanced with seq (no division on
  // the loader's per-unit path)
  uint32_t seq_st = 0u, seq_ph = 0u;
  int a_req = -1, aslot = 1, agen = -1;
  int last_use0 = -1, last_use1 = -1; // seq of the last unit of A slot 0 / 1
  uint64_t seen_q = 0u;               // requests whose Q ticket this thread has acquired (16 heads)
  // the request byte of each issued unit (unit k at k % kAcctRing) and the issued count; in a
  // delegated call (policy::score_delegated) the accountant (score_account) turns completed units
  // into ticket arrivals, otherwise this thread does, keeping one run of a request pending and
  // adding it once the run cannot grow (the next issued unit is another request, nothing is
  // issued past it, or the end)
  constexpr bool delegated = kDel;
  // the done word counts the consumer warps' arrivals in a call that is not delegated (score_loop's
  // warp_done; the same test)
  constexpr bool warp_word = !delegated;
  const uint32_t issued_s = c.done_s + (kIssuedOff - kDoneOff);
  const uint32_t final_s = c.done_s + (kFinalOff - kDoneOff);
  const uint32_t acct_s = c.done_s + (kAcctOff - kDoneOff);
  const uint32_t ring_s = c.done_s + (kRingOff - kDoneOff);
  uint32_t accounted = 0u, run_n = 0u;
  int run_b = -1;
  const auto account = [&](bool final) {
    if (delegated)
      return;
    const uint32_t d = done_units(c.done_s, warp_word);
    while (accounted < d) {
      const int b = int(lds_u8(ring_s + accounted % kAcctRing));
      if (b != run_b) {
        score_flush(a, s, run_b, run_n, done);
        run_b = b;
        run_n = 0u;
      }
      ++run_n;
      ++accounted;
    }
    if (run_n != 0u &&
        (final || accounted == seq || int(lds_u8(ring_s + accounted % kAcctRing)) != run_b)) {
      score_flush(a, s, run_b, run_n, done);
      run_n = 0u;
    }
  };
#pragma unroll 1
  for (;;) {
    int lo = units, n = 0;
    if (next_ranged < r1) {
      // the next batch of the CTA's claimed range
      lo = next_ranged;
      n = imin(chunk, r1 - lo);
      next_ranged += n;
    } else {
      // the CTA's first claim follows go[0] only (above), so its first units load during the
      // CTA's QKFIN items; every later claim follows go[1] (the CTA's consumers are in SCORE)
      if (first_claim) {
        first_claim = false;
      } else if (!dynamic) {
        m3idx::mbar_wait(c.go_s + 8u, 0u);
        dynamic = true;
      }
      // claim-ahead limit: a claim is taken only while fewer than kScoreClaimDepth issued units
      // lack a done count (deep calls: kStages; the table's tail spreads over the workers)
      const int depth = ranged ? nst : policy::kScoreClaimDepth;
      while (int(seq - done_units(c.done_s, warp_word)) >= depth) {
        account(false);
        __nanosleep(32);
      }
      if (slots_seen < n_slots && (slot_turn || rem_out)) {
        // a range slot: the CTA's first claim in a deep call, or (the remainder claimed out) a
        // slot whose CTA has not claimed it
        slot_turn = false;
        const unsigned long long old = score_claim64(a.claim, 1ull << 32);
        const int k = int(old >> 32);
        slots_seen = imax(slots_seen, k + 1);
        rem_out = rem_out || claim_base + int(uint32_t(old)) >= units;
        if (k < n_slots) {
          // 32-bit unsigned products and quotients (k + 1 <= workers <= kGrid, ranged_units < the
          // call's SCORE keys: static_assert below), not the 64-bit division routine
          next_ranged = int(uint32_t(k) * uint32_t(ranged_units) / uint32_t(workers));
          r1 = int(uint32_t(k + 1) * uint32_t(ranged_units) / uint32_t(workers));
          lo = next_ranged;
          n = imin(chunk, r1 - lo);
          next_ranged += n;
        }
      } else if (!rem_out) {
        // remainder units, graduated at the table's tail: the chunk while at least chunk x workers
        // units remain past the last claim, then pairs while at least 2 x workers remain, then
        // single units
        const int nn = units - last >= chunk * workers
                           ? chunk
                           : (units - last >= 2 * workers ? imin(2, chunk) : 1);
        const unsigned long long old = score_claim64(a.claim, (unsigned long long)nn);
        lo = claim_base + int(uint32_t(old));
        slots_seen = imax(slots_seen, int(old >> 32));
        n = nn;
        if (lo < units)
          last = lo;
        rem_out = lo + nn >= units; // this claim reached the table's end
      }
    }
    const int cnt = imax(0, imin(n, units - lo));
    // the chunk's unit words in the op scratch (kChunkWordsOff: this thread's
    // own words, read back by the issue loop below in program order); the block-table words stay in
    // registers, loaded together in one round trip
    static_assert(kChunk <= policy::kScoreChunkMax, "the chunk words hold every unit of a chunk");
    const uint32_t chunk_s = c.done_s + (kChunkWordsOff - kDoneOff);
    int slot[kChunk], slot1[kChunk], slot2[kW3 ? kChunk : 1];
    static_assert(!kW3 || policy::score_chunk(kW3Keys, true, true) <= kChunk,
                  "a three-page call's claims and range batches fit the chunk arrays");
    // the chunk's units are consecutive in the LPT table: one search for the first unit's request,
    // then a step to the next request where a unit passes its request's prefix; the request's words
    // (LPT entry, past, width, keys, prefix bounds, block-table row) are read once per request of
    // the chunk, not per unit (score_unit_decode's arithmetic, same units)
    int li = cnt > 0 ? prefix_find(s.unit_prefix, s.n_requests, lo) : 0;
    int cb = s.lpt[li], cpast = s.past[cb];
    int cw = request_score_width(cpast, s.score_width), ckeys = request_score_keys(cpast);
    int cu0 = s.unit_prefix[li], cu1 = s.unit_prefix[li + 1];
    const int32_t *cbt = a.block_tables + size_t(s.rid[cb]) * a.table_pitch;
#pragma unroll
    for (int j = 0; j < kChunk; ++j)
      if (j < cnt) {
        while (lo + j >= cu1) {
          ++li;
          cb = s.lpt[li];
          cpast = s.past[cb];
          cw = request_score_width(cpast, s.score_width);
          ckeys = request_score_keys(cpast);
          cu0 = cu1;
          cu1 = s.unit_prefix[li + 1];
          cbt = a.block_tables + size_t(s.rid[cb]) * a.table_pitch;
        }
        const int k0 = (lo + j - cu0) * cw, k1 = imin(k0 + cw, ckeys);
        slot[j] = __ldcg(cbt + k0 / 128);
        // a unit of two pages (more than 128 keys) reads the next page's slot as well; a
        // unit of three pages (more than 256 keys) the page after it too
        slot1[j] = k1 - k0 > kTileKeys ? __ldcg(cbt + k0 / 128 + 1) : 0;
        if constexpr (kW3)
          slot2[j] = k1 - k0 > 2 * kTileKeys ? __ldcg(cbt + k0 / 128 + 2) : 0;
        m3idx::sts_128(chunk_s + 16u * uint32_t(j),
                       make_uint4(uint32_t(cb), uint32_t(k0), uint32_t(k1), uint32_t(cpast)));
      }
    // one copy of the issue code for the chunk's units (a rolled loop; the unit's words are
    // picked from the registers of the arrays above by predicated selects)
#pragma unroll 1
    for (int j = 0; j < kChunk; ++j) {
      if (j >= cnt)
        break;
      const uint4 cu = m3idx::lds_128(chunk_s + 16u * uint32_t(j));
      const ScoreUnit uj{int(cu.x), int(cu.y), int(cu.z), int(cu.y) / 128};
      const int slot_j = pick_int(slot, j), slot1_j = pick_int(slot1, j);
      const int past_j = int(cu.w);
      const int st = int(seq_st);
      m3idx::mbar_wait(c.empty_s + 8u * uint32_t(st), seq_ph ^ 1u);
      // the ring byte of unit seq - kAcctRing is free once its unit is accounted (by this thread:
      // unit seq - kStages - 1 at the latest; by the accountant: its published count)
      account(false);
      // the bound can only bind once kAcctRing units are issued (the accountant's count is never
      // above the issued count): no read of the accountant's word before that
      if (delegated && seq >= kAcctRing)
        while (seq - ld_acquire_cta_shared(acct_s) >= kAcctRing)
          __nanosleep(32);
      const int b = uj.request, past = past_j;
      const int nrows = uj.key_end - uj.key_begin;
      const bool new_a = b != a_req;
      // the block this step completes (stored by the K head's QKFIN item): its unit's key rows
      // are copied after stamp_k; every other key row was written by an earlier call (complete
      // and visible at this call's start: copied without an acquire, before the Q image's stamp)
      const int blk = past / kBlockTokens;
      if (lnum_pool_completes_block(past, kTokensPerRequest) &&
          uj.key_begin <= kRowsPerBlock * blk && kRowsPerBlock * blk < uj.key_end) {
        wait_stamp(a.stamp_k + b, a.epoch);
        asm volatile("fence.proxy.async.global;" ::: "memory");
      }
      if (new_a) {
        aslot ^= 1;
        a_req = b;
        ++agen;
      }
      const int a_last = aslot ? last_use1 : last_use0; // the A slot's previous user
      if (aslot)
        last_use1 = int(seq);
      else
        last_use0 = int(seq);
      sts_u8(ring_s + seq % kAcctRing, uint32_t(b));
      c.hdr[st] = make_int4(lo + j, b, uj.key_begin, aslot | (agen << 1));
      const size_t row0 = size_t(slot_j) * kTileKeys + size_t(uj.key_begin % kTileKeys);
      const uint32_t full = c.full_s + 8u * uint32_t(st);
      const uint32_t raw_s = c.pipe_s + kPStage0 + uint32_t(st) * stb;
      // rows of the unit's pages (up to three in a kW3 call)
      const int n0 = imin(nrows, kTileKeys), n1 = kW3 ? imin(nrows - n0, kTileKeys) : nrows - n0;
      // the unit's source addresses first (the two pool pointers are read from the shared Phases
      // once per unit, before the asm statements below, whose memory clobbers would make the
      // compiler re-read them ahead of every copy)
      const uint8_t *const ki = a.pool_ki, *const ks = a.pool_ki_scales;
      const size_t row1 = size_t(slot1_j) * kTileKeys;
      const uint8_t *const c0 = ki + row0 * 64, *const s0 = ks + row0 * 8;
      const uint8_t *const c1 = ki + row1 * 64, *const s1 = ks + row1 * 8;
      // the key rows are read once per call: L2 evict-first, so the stream does not push out the
      // keys, histograms and group maxima TOPK reads next
      m3idx::mbar_arrive_expect_tx(full, uint32_t(nrows) * 72u + (new_a ? kQImageBytes : 0u));
      m3idx::bulk_g2s_hint(raw_s, c0, uint32_t(n0) * 64u, full, evict_first);
      m3idx::bulk_g2s_hint(raw_s + rco, s0, uint32_t(n0) * 8u, full, evict_first);
      if (n1 > 0) {
        m3idx::bulk_g2s_hint(raw_s + uint32_t(kTileKeys) * 64u, c1, uint32_t(n1) * 64u, full,
                             evict_first);
        m3idx::bulk_g2s_hint(raw_s + rco + uint32_t(kTileKeys) * 8u, s1, uint32_t(n1) * 8u, full,
                             evict_first);
      }
      if constexpr (kW3) {
        const int n2 = nrows - n0 - n1;
        if (n2 > 0) {
          const size_t row2 = size_t(pick_int(slot2, j)) * kTileKeys;
          m3idx::bulk_g2s_hint(raw_s + uint32_t(2 * kTileKeys) * 64u, ki + row2 * 64,
                               uint32_t(n2) * 64u, full, evict_first);
          m3idx::bulk_g2s_hint(raw_s + rco + uint32_t(2 * kTileKeys) * 8u, ks + row2 * 8,
                               uint32_t(n2) * 8u, full, evict_first);
        }
      }
      if (new_a) {
        // the Q image into the other A slot: every unit that read the slot has released its stage
        // (in-order release), and the request's Q heads are stored (its Q ticket holds 16, once
        // per request)
        // every MMA that read the slot completed: the done count passes its
        // last user a_last (a_last + 1 <= seq - 1 is issued: the slots alternate per request)
        if (a_last >= 0)
          while (int(done_units(c.done_s, warp_word)) <= a_last)
            __nanosleep(20);
        if (((seen_q >> b) & 1u) == 0u) {
          wait_count(a.ticket_q + b, uint32_t(kIdxHeads));
          asm volatile("fence.proxy.async.global;" ::: "memory");
          seen_q |= uint64_t(1) << b;
        }
        m3idx::bulk_g2s(c.pipe_s + (aslot ? kPA1 : kPA0), a.q_images + size_t(b) * kQImageBytes,
                        kQImageBytes, full);
      }
      ++seq;
      if (++seq_st == uint32_t(nst)) {
        seq_st = 0u;
        seq_ph ^= 1u;
      }
    }
    // the issued count once per chunk / range batch: the accountant reads it only to decide whether
    // a pending run can grow (score_account); a count that lags the issued units flushes a run
    // earlier (the next unit's ring byte may then be read before the count covers it, which changes
    // only when the run is flushed, not which units it counts); no loader wait depends on it
    if (delegated && cnt > 0)
      st_release_cta_shared(issued_s, seq); // the chunk's ring bytes precede the count
    if (next_ranged >= r1 && rem_out && slots_seen >= n_slots) {
      // the table is claimed out (the CTA's range is issued, the remainder is claimed out and
      // every slot is claimed): the sentinel stage
      const int st = int(seq_st);
      m3idx::mbar_wait(c.empty_s + 8u * uint32_t(st), seq_ph ^ 1u);
      c.hdr[st] = make_int4(-1, -1, 0, 0);
      m3idx::mbar_arrive(c.full_s + 8u * uint32_t(st));
      break;
    }
  }
  if (delegated) {
    // the loader's final count: the accountant flushes every issued unit's arrival and then
    // arrives on go[2]
    st_release_cta_shared(final_s, seq);
    return;
  }
  // every issued unit's arrivals on the tickets (the consumers run all of them)
  while (done_units(c.done_s, warp_word) < seq) {
    account(false);
    __nanosleep(32);
  }
  account(true);
  m3idx::mbar_arrive(c.go_s + 16u); // the consumers' TOPK phase sees the CTA's completions
}

// The CTA's SCORE loader at the call's width class (score_produce_w), inline.
template <class Done>
__device__ __forceinline__ void score_produce(const ScoreArgs &a, const BatchShape &s,
                                              const ScoreCta &c, int workers, bool ring_busy,
                                              Done &&done) {
  // the accounting form (kDel) chosen once per call
  const bool del = policy::score_delegated(
      s.n_requests, policy::score_units_eq(s.score_units, s.score_width), workers);
  if (s.score_width == kW3Keys) {
    if (del)
      score_produce_w<true, true>(a, s, c, workers, ring_busy, done);
    else
      score_produce_w<true, false>(a, s, c, workers, ring_busy, done);
  } else if (del) {
    score_produce_w<false, true>(a, s, c, workers, ring_busy, done);
  } else {
    score_produce_w<false, false>(a, s, c, workers, ring_busy, done);
  }
}

} // namespace score
} // namespace m3idxb
