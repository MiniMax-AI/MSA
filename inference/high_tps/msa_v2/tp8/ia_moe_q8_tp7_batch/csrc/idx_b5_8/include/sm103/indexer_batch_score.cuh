#pragma once
// SCORE of the rank-0 multi-request index kernel: the block keys of every scored request. Unit
// (request b, keys k0 .. k1 - 1 of at most two pages), w = request_score_width keys (128 for a
// request with a streaming token, else the call's width 128 / 256 (indexer_batch_shape.cuh
// call_score_width: no 32- or 64-key units); a 256-key unit spans two pages), in the LPT order of
// the shape (score_unit_decode). One unit, all 256 consumer threads of a CTA:
//   loads (consumer thread 0, or the ticket server lane for a unit it claimed ahead, into one of
//     two raw buffers on that buffer's load mbarrier, whose phase completes with the expected bytes
//     and consumer thread 0's arrival: at the unit's start, or an early arrival during the unit
//     before it, when thread 0 took the server's response there (the mid-unit take, at that 256-key
//     unit's MMA completion)): the unit's index-key rows of pages bt[rid][k0 / 128 ..] (codes and
//     scales, bulk copies) and, unless the CTA holds request b's Q image staged in the buffer's A
//     image, the request's Q image. Rows of blocks completed by earlier calls are read without an
//     acquire (no store of this call touches them, and every earlier index call completed before
//     this call started: stream order): they are copied at once (thread 0 for a unit it claimed
//     itself, before its Q wait; the server lane for any request it serves). The Q image is copied
//     only behind the issuing thread's own acquire of request b's Q readiness (thread 0's
//     q_ready_wait, or the server's relaxed loads of ticket_q / stamp_q + fence.acquire.gpu) and
//     its fence.proxy.async.global (every writer of the image's rows and of a K item's block also
//     issues fence.proxy.async.global itself before the barrier that precedes its item's release,
//     qkfin_item). The fresh unit (holding the block this step completes) copies that block's four
//     rows only behind thread 0's stamp_k[b] acquire and proxy fence, its other rows before; when
//     the server serves it with stamp_k[b] already at the call's epoch (its relaxed
//     load + fence.acquire.gpu, then fence.proxy.async.global), the server issues all of its rows
//     like any other unit's; an inert fresh unit (score_fresh_inert: the block masked or forced in
//     every token row of its request, every fresh block when force_end >= 2) is issued at once like
//     any other unit by thread 0 or the server, with the four rows of a neighbouring block of the
//     same page in the fresh block's places (score_issue_stand_in), and nothing of it waits for
//     stamp_k;
//   staging: the raw rows into the K-major core-matrix layout of the shared key tile (units of up
//     to 128 keys) or, for a 256-key unit, each key's raw row into its lane of the tensor-memory A
//     columns (stage_keys_tmem256), the group-16 scales into tensor memory (the Q scales once per
//     request);
//   MMA: tcgen05 kind::mxf4nvf4 block16. Units of up to 128 keys (token-major): D[16
//     t + h][n] = q(t, h) . k(n), M = 128, N = w, K = 128. 256-key units (key-major): two MMAs per
//     K step, D_j[m][16 t + h] = k(128 j + m) . q(t, h), M = 128 keys, N = 128 Q rows, D_j at
//     columns 128 j, A = the keys' rows in tensor memory, B = the Q image;
//   readout, token-major (as in the single-request stack): lane 16 c + h of warp quarter q holds
//     token t = 2 q + c, head h; per block the maximum over the four centroids and the sixteen
//     heads times the softmax scale; key-major (256-key units, readout_km256): lane l of quarter q
//     holds key 32 q + l of each D_j (D_0 committed on MMA barrier 0, D_1 on barrier 1), the head
//     maximum in registers, the centroid maximum over four lanes, two tokens of sixteen lanes per
//     store step; then the u32 descending key at keys_t[block] (forced blocks of an unforced
//     selection: the top key), the token's coarse / fine histogram counts (rows of kRankMaxBlocks <
//     C <= policy::kCompactMaxBlocks blocks only, token_counted: compact 2048-bin fine row, bin b
//     at word fine_word(b)), the group maxima of 16 blocks (requests with a streaming token, whose
//     units are never 256-key units).
// Blocks at or beyond the token's current block (b >= (past + t) / 16) score -inf; key rows of a
// unit beyond the request's completed blocks hold stale bytes whose D columns are never used.
// Readiness: consumer thread 0 posts each finished unit (unit << 4 | request) into the CTA's ticket
// ring; the CTA's arrival lane (indexer_batch_body.cuh score_arrival_lane, producer warp 3 lane 0)
// adds consecutive entries of a request to its SCORE ticket with one release atomic
// (score_arrive_issue, its value read by score_arrive_complete); the arrival that completes the
// request's U_b units sets stamp_s[b] = epoch (the request's TOPK units become claimable through
// the ticket / stamp, topk_unit_ready). In a record call (indexer_batch_shape.cuh score_rec_call)
// the readout also stores the keys of every rank-select row (rank_rec_row) as 16-B key records {key
// 2 j, key 2 j + 1, epoch, kRecCheck} in the row's fine histogram words (word 3 a NaN check word;
// record j at byte 16 j, one writer each: the even lane of the pair, for 2 j < C), which the row's
// TOPK unit (claimed from the queue once its record request's SCORE units are all claimed, so it
// may poll before this readout stores them) polls and clears (indexer_batch_topk.cuh rank_rec_key)
// instead of reading the ticket; a dry unit runs that code with the store predicated off.
// Tensor memory: the caller's 512-column allocation (allocated by consumer warp 5 at the entry: D
// round buffers at columns 0 / 128 for units of up to 128 keys, one D buffer at columns 0 .. 255
// for 256-key units, the Q scales at 256, two rounds of key scales at 264 / 272 (a 256-key unit's
// key scales at 264 .. 279), a 256-key unit's key rows at 280 .. 311); the op scratch map is below.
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
// (a unit holds up to kMaxUnitKeys = 256 keys: two pages)
constexpr int kMaxUnitKeys = 256;
// score_issue_rows, the server's slot lookup and the prefetch read at most two block-table entries
static_assert(kMaxUnitKeys <= 2 * kTileKeys, "a SCORE unit spans at most two pages");
constexpr uint32_t kRawScaleRel = uint32_t(kMaxUnitKeys) * 64u; // raw rows [256][64 B], then scales
constexpr uint32_t kRawOff = 0;                                 // raw buffer 0
constexpr uint32_t kAOff = 18432;                // the Q image (9216 B)
constexpr uint32_t kBOff = kAOff + kQImageBytes; // the key tile (up to 16384 B)
constexpr uint32_t kRaw1Off = 45056;             // raw buffer 1
// The Q image of raw buffer 1's units (9216 B): the ticket server copies the Q image of a unit it
// serves into the A buffer of the unit's raw buffer (score_ahead_serve), so a unit of another
// request than the CTA's previous one finds its Q image staged; buffer 0's A image is kAOff.
constexpr uint32_t kA1Off = 70656;
// Block-table entries of the call's requests in shared memory (i32, one row of kBtRowBytes per
// request): from kBtOff (above A image 1, in the window no PROJ pass writes) up to kBtLimit,
// the PROJ engine's mbarriers (unit_geom::kPromoteBarOff = kBtLimit .. 93,888), then the
// claim-ahead words, SCORE's second load barrier and the ticket ring of indexer_batch_body.cuh
// lying above it.
// The size comes from the scratch, not from a context: the whole space split over the segment's
// kBtReqs = 8 requests (B 5..8), kBtRowBytes = 1,728 B (432 entries) each. Row r is the 16-B
// aligned window of request r's global block-table row that one bulk copy of the server lane fills
// at the lane's start (bt_copy_rows, calls of several SCORE rounds): entry pg at byte 4
// (delta + pg) of the row, delta = the global row's offset in its 16-B line (bt_row: 0 .. 3
// entries); pages below bt_row's ncap (~219K tokens) are cached, a later page takes the same
// claim-ahead path with its entry read from global memory (__ldcg, plan constants) by the server
// lane (score_ahead_serve).
constexpr uint32_t kBtOff = kA1Off + kQImageBytes;
constexpr uint32_t kBtLimit =
    m3ia::kOpScratchBytes - 448u; // = unit_geom::kPromoteBarOff (indexer_batch_body.cuh)
constexpr int kBtReqs = 8;
constexpr uint32_t kBtRowBytes = ((kBtLimit - kBtOff) / uint32_t(kBtReqs)) & ~15u;
constexpr int kBtRowEntries = int(kBtRowBytes / 4u);
constexpr uint32_t kScratchEnd = kBtOff + uint32_t(kBtReqs) * kBtRowBytes;
static_assert(kBtRowEntries == 432 && kBtOff % 16u == 0u && kBtRowBytes % 16u == 0u &&
                  kScratchEnd <= kBtLimit && kBtReqs >= kSegLanes,
              "block-table rows: 16-B aligned bulk-copy windows above kBtOff, one per request");
static_assert(kAOff % 1024 == 0 && kBOff % 1024 == 0 &&
                  kAOff >= kRawOff + kRawScaleRel + uint32_t(kMaxUnitKeys) * 8u &&
                  kRaw1Off >= kBOff + uint32_t(kMaxUnitKeys) * 64u && kRaw1Off % 1024 == 0 &&
                  kA1Off >= kRaw1Off + kRawScaleRel + uint32_t(kMaxUnitKeys) * 8u &&
                  kA1Off % 1024 == 0 && kBtOff >= kA1Off + kQImageBytes &&
                  kScratchEnd <= m3ia::kOpScratchBytes,
              "SCORE op scratch");
__host__ __device__ constexpr uint32_t a_off_of(int buf) { return buf != 0 ? kA1Off : kAOff; }

// The unit of a SCORE step, decoded once (by the ticket server lane that claimed it, or by consumer
// thread 0) and handed to the consumers in one word: request | key_begin << 6. The consumers derive
// the unit's key end and page from it with the shape words of the request (the values of
// score_unit_decode: k0 + w clamped to the request's keys, page k0 / 128), so no consumer thread
// runs the prefix search of score_unit_decode on the step's critical path.
constexpr int kUnitReqBits = 6;
static_assert(kMaxB <= (1 << kUnitReqBits) &&
                  ((int64_t(1) << 20) / kBlockTokens + 1) * kIdxCentroids <
                      (int64_t(1) << (32 - kUnitReqBits)),
              "a step's unit word holds the request and the key begin of a 2^20-token history");
__device__ __forceinline__ uint32_t unit_pack(const ScoreUnit &su) {
  return uint32_t(su.request) | (uint32_t(su.key_begin) << kUnitReqBits);
}
__device__ __forceinline__ ScoreUnit unit_unpack(const BatchShape &s, uint32_t w) {
  const int b = int(w & ((1u << kUnitReqBits) - 1u)), k0 = int(w >> kUnitReqBits);
  const int past = s.past[b];
  return ScoreUnit{b, k0,
                   imin(k0 + request_score_width(past, s.score_width), request_score_keys(past)),
                   k0 / kTileKeys};
}

// ---- tcgen05 helpers (as in the single-request stack's
// ia_moe_q8_tp7/csrc/include/sm103/indexer_ia_idx_ops.cuh) ----
template <int kTK> __host__ __device__ constexpr uint32_t b_lbo() {
  return uint32_t(kTK > kTileKeys ? kTK : kTileKeys) * 16u; // K32 chunk stride of the key tile
}
template <int kTK> __host__ __device__ constexpr uint32_t sf_step_cols() {
  return kTK > kTileKeys ? uint32_t(kTK / 32) : uint32_t(kTileKeys / 32);
}
__device__ __forceinline__ uint64_t smem_desc_kmajor(uint32_t addr, uint32_t lbo = kOpLbo) {
  return uint64_t((addr & 0x3FFFFu) >> 4) | (uint64_t(lbo >> 4) << 16) |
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
// the key rows of a 256-key unit as the A operand of its key-major MMAs in tensor memory: lane m of
// D_j's A at columns kTmemACol + 16 j .. + 15 holds key 128 j + m (64 B: K = 128 E2M1 values, two
// per byte, eight per column; K step ks from column + 8 ks)
constexpr uint32_t kTmemACol = kTmemSfbCol + 2 * kTmemSfbStride;
static_assert(kTmemACol + 2 * 16 <= kTmemCols,
              "SCORE tensor memory: the A columns of a 256-key unit");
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
__device__ __forceinline__ void umma_commit(uint32_t bar_s) {
  asm volatile(
      "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(bar_s)
      : "memory");
}
// the key-major MMAs (A in tensor memory) and their commits in a warp-wide form: every lane of the
// issuing warp runs the instruction block with warp-uniform operands and the lane elect.sync picks
// (deterministic for the full membermask, PTX ISA: the same leader every time) issues it, so one
// thread issues every MMA and commit of the unit and each tcgen05.commit tracks that thread's MMAs
// (the PROJ engine's form)
__device__ __forceinline__ void umma_nvf4_ts_elect(uint32_t d_tmem, uint32_t a_tmem, uint64_t bdesc,
                                                   uint32_t idesc, uint32_t sfa, uint32_t sfb,
                                                   bool acc) {
  asm volatile("{\n\t.reg .pred p, e;\n\tsetp.ne.b32 p, %6, 0;\n\telect.sync _|e, 0xffffffff;\n\t"
               "@e tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 "
               "[%0], [%1], %2, %3, [%4], [%5], p;\n\t}" ::"r"(d_tmem),
               "r"(a_tmem), "l"(bdesc), "r"(idesc), "r"(sfa), "r"(sfb), "r"(uint32_t(acc))
               : "memory");
}
__device__ __forceinline__ void umma_commit_elect(uint32_t bar_s) {
  asm volatile("{\n\t.reg .pred e;\n\telect.sync _|e, 0xffffffff;\n\t"
               "@e tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
               "\n\t}" ::"r"(bar_s)
               : "memory");
}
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
// one 64-column load (lane = TMEM lane of the warp's quarter, register i = column + i): the four
// 16-column loads of a readout's token group in one instruction (the same registers)
__device__ __forceinline__ void tmem_ld64(uint32_t taddr, float (&r)[64]) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x64.b32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%"
      "25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%"
      "48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, [%64];"
      : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]), "=f"(r[4]), "=f"(r[5]), "=f"(r[6]),
        "=f"(r[7]), "=f"(r[8]), "=f"(r[9]), "=f"(r[10]), "=f"(r[11]), "=f"(r[12]), "=f"(r[13]),
        "=f"(r[14]), "=f"(r[15]), "=f"(r[16]), "=f"(r[17]), "=f"(r[18]), "=f"(r[19]), "=f"(r[20]),
        "=f"(r[21]), "=f"(r[22]), "=f"(r[23]), "=f"(r[24]), "=f"(r[25]), "=f"(r[26]), "=f"(r[27]),
        "=f"(r[28]), "=f"(r[29]), "=f"(r[30]), "=f"(r[31]), "=f"(r[32]), "=f"(r[33]), "=f"(r[34]),
        "=f"(r[35]), "=f"(r[36]), "=f"(r[37]), "=f"(r[38]), "=f"(r[39]), "=f"(r[40]), "=f"(r[41]),
        "=f"(r[42]), "=f"(r[43]), "=f"(r[44]), "=f"(r[45]), "=f"(r[46]), "=f"(r[47]), "=f"(r[48]),
        "=f"(r[49]), "=f"(r[50]), "=f"(r[51]), "=f"(r[52]), "=f"(r[53]), "=f"(r[54]), "=f"(r[55]),
        "=f"(r[56]), "=f"(r[57]), "=f"(r[58]), "=f"(r[59]), "=f"(r[60]), "=f"(r[61]), "=f"(r[62]),
        "=f"(r[63])
      : "r"(taddr));
}
// one token's sixteen head columns (32x32b.x16) loaded with the load's max reduction across them
// (tcgen05.ld.red .max, NaN-ignoring as max.f32): red is the maximum of the lane's sixteen loaded
// values; the values themselves are not used. Retired by tmem_ld_wait.
__device__ __forceinline__ void tmem_ld16_redmax(uint32_t taddr, float &red) {
  float r[16];
  asm volatile("tcgen05.ld.red.sync.aligned.32x32b.x16.max.f32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, [%17];"
               : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]), "=f"(r[4]), "=f"(r[5]), "=f"(r[6]),
                 "=f"(r[7]), "=f"(r[8]), "=f"(r[9]), "=f"(r[10]), "=f"(r[11]), "=f"(r[12]),
                 "=f"(r[13]), "=f"(r[14]), "=f"(r[15]), "=f"(red)
               : "r"(taddr));
}
// kWait (default): retire the store here (tcgen05.wait::st); stage_keys retires it itself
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
  const uint8_t *q_images; // [kMaxB][kQImageBytes]
  // the A image of a dry unit (score_unit_pipe, dry): layer constants no store of the call touches
  // (the index PROJ weight pages, >= kQImageBytes)
  const uint8_t *warm_q;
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
  const uint32_t *ticket_q; // [kMaxB] the Q heads' arrivals of the call, reset by the sixteenth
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
  uint32_t tmem;        // the CTA's tensor memory base
  uint32_t base_s;      // op scratch base (shared address)
  uint32_t bar_s;       // three mbarriers (static shared): loads, MMA round buffers 0 and 1
  uint32_t loads;       // completed load-barrier phases
  uint32_t rounds;      // MMA rounds issued
  int cur_req;          // request whose Q image and scales are staged (-1: none)
  uint32_t bar1_s;      // the load barrier of raw buffer 1 (dynamic shared memory)
  uint32_t loads1;      // its completed phases
  int bt_req;           // 1: the requests' block-table rows are at kBtOff (bt_cached), -1: not
  uint32_t ahead_s;     // claim-ahead words (shared): request, response sequence, response value
  uint32_t mph;         // bit q: the phase parity of MMA barrier q (commits on it, mod 2)
  int a_req1 = -1;      // request whose Q image is in A buffer 1 (cur_req: A buffer 0)
  int tq_req = -1;      // request whose Q scales are in tensor memory
  uint32_t loadsq = 0u; // completed phases of the Q-image barrier (kQBarOff)
};
// the load barrier of a split unit's Q image (also in calls of several SCORE rounds, whose raw
// buffer 1 barrier serves the claim-ahead copies), in the op scratch's 16 free bytes between the
// PROJ engine's barriers and the claim-ahead words (indexer_batch_body.cuh static_assert);
// initialized at the entry
constexpr uint32_t kQBarOff = 93888u;
// the mbarrier of the server lane's block-table copies (bt_copy_rows; one phase per call, parity
// 0), in the 8 bytes after the Q-image barrier, below the claim-ahead words (indexer_batch_body.cuh
// static_asserts); initialized at the entry with the CTA's other barriers
constexpr uint32_t kBtBarOff = kQBarOff + 8u;

// One thread, before the first unit (then a consumer barrier): the barriers.
__device__ __forceinline__ void score_init_barriers(const ScoreCta &c) {
  m3idx::mbar_init(c.bar_s, 1);
  m3idx::mbar_init(c.bar_s + 8, 1);
  m3idx::mbar_init(c.bar_s + 16, 1);
  m3idx::mbar_fence_init();
}

// Thread 0: request b's Q image is stored: its Q ticket holds the sixteen heads' arrivals (each a
// release atomic behind its head's Q image rows; reading the final value observes every one
// through the atomic chain) or, once the sixteenth arrival reset it, stamp_q[b] is the call's
// epoch. Relaxed polls of both words, then one acquire fence (the acquire pattern); the
// caller's fence.proxy.async.global then orders the image's bulk copy.
__device__ __forceinline__ void q_ready_wait(const ScoreArgs &a, int b) {
#pragma unroll 1
  for (;;) {
    const uint32_t tk = m3idx::ld_relaxed_gpu(a.ticket_q + b);
    const uint32_t st = m3idx::ld_relaxed_gpu(a.stamp_q + b);
    if (tk == uint32_t(kIdxHeads) || st == a.epoch)
      break;
    // no back-off between the polls
  }
  m3idx::fence_acquire_gpu();
}

// The token row of lane's token in a unit of request b.
struct ScoreRow {
  uint32_t *keys_t, *sum_t, *coarse_t, *fine_t;
  int nb, ne, select_forced;
  int bs_t;    // the token's current block: blocks >= bs_t score -inf
  int c_t;     // visible blocks
  int nblocks; // the request's blocks (keys stored below)
  bool count;  // histogram row counted
  // the token's key records (a rank-select row of a record call: the row's fine histogram words,
  // which SCORE counts nothing into for such a row), else nullptr; rec_tag: the call's epoch
  // (record word 2; word 3 is kRecCheck); rec_store: the records are stored (false in a dry unit,
  // which runs the same instructions)
  uint8_t *rec_t;
  uint32_t rec_tag;
  bool rec_store;
};
__device__ __forceinline__ ScoreRow score_row(const ScoreArgs &a, const BatchShape &s, int b, int t,
                                              bool dry = false) {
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
  // the key records of a rank-select row in a record call (record j = blocks 2 j and 2 j + 1 at
  // byte 16 j of the row's fine histogram words, words 2 / 3 = the call's epoch and kRecCheck); a
  // dry unit runs the record code (its instructions enter the L2 with the rest of the step's) and
  // stores none
  r.rec_t =
      score_rec_call(s) && rank_rec_row(r.c_t) ? reinterpret_cast<uint8_t *>(r.fine_t) : nullptr;
  r.rec_tag = a.epoch;
  r.rec_store = !dry;
  if (dry) { // no block of the row is stored or counted (store_and_count: pub false)
    r.nblocks = 0;
    r.count = false;
    r.sum_t = nullptr;
  }
  return r;
}

// tok: the lane's token within the warp (token-major readout: lane >> 4; key-major: lane & 3), so
// that the match groups the lanes of one token row and one coarse bin.
__device__ __forceinline__ void store_and_count(const ScoreRow &r, float v, int b, bool pub,
                                                int lane, uint32_t tok) {
  const bool forced = b < r.nb || b >= r.ne;
  const uint32_t key = f32_desc_key(v);
  if (pub)
    r.keys_t[b] = (forced && !r.select_forced) ? kTopKey : key;
  // every lane takes part in the match (the tokens of a warp may differ in counting)
  const bool cnt = r.count && pub && b < r.c_t && forced == bool(r.select_forced);
  // a warp whose tokens count no histogram row (rank-select rows) skips the match and the
  // reductions (warp-uniform branch: the vote is taken by every lane)
  if (__any_sync(kFull, cnt || !r.rec_store)) { // a dry unit runs the block, nothing counted
    const uint32_t tag = cnt ? ((tok << 8) | (key >> 24)) : 0xffffffffu;
    const uint32_t peers = __match_any_sync(kFull, tag);
    if (cnt && __ffs(peers) - 1 == lane)
      m3idx::red_relaxed_gpu_add(r.coarse_t + (key >> 24), uint32_t(__popc(peers)));
    if (cnt)
      m3idx::red_relaxed_gpu_add(r.fine_t + fine_word((key >> 16) & uint32_t(kFineCompactBins - 1)),
                                 1u);
  }
  // a counted row (r.count: a compact row of more than kRankMaxBlocks blocks) has its keys (every
  // block, forced ones included) and fine counts read by its TOPK unit's bulk copies (async proxy):
  // the lane that stored one of its keys issues fence.proxy.async.global itself, after its stores
  // and reductions and before the unit's closing consumer barrier that precedes the arrival's
  // release on the request's SCORE ticket
  if (pub && r.count)
    asm volatile("fence.proxy.async.global;" ::: "memory");
}

// store_and_count of two (row, value, block) entries of a lane (the 256-key readout's two token
// steps), interleaved: both keys and key stores, one vote for both steps, both matches, then the
// reductions; the same stores and the same count additions as the two calls in turn (the counts are
// atomic additions, their order free), so keys and histograms are bitwise those of the two calls.
// Each step keeps its own match (tags of one step only).
__device__ __forceinline__ void store_and_count2(const ScoreRow &ra, float va, const ScoreRow &rb,
                                                 float vb, int b, int lane, uint32_t tok) {
  const bool fa = b < ra.nb || b >= ra.ne, fb = b < rb.nb || b >= rb.ne;
  const bool pa = b < ra.nblocks, pb = b < rb.nblocks;
  const uint32_t ka = f32_desc_key(va), kb = f32_desc_key(vb);
  if (pa)
    ra.keys_t[b] = (fa && !ra.select_forced) ? kTopKey : ka;
  if (pb)
    rb.keys_t[b] = (fb && !rb.select_forced) ? kTopKey : kb;
  const bool ca = ra.count && pa && b < ra.c_t && fa == bool(ra.select_forced);
  const bool cb = rb.count && pb && b < rb.c_t && fb == bool(rb.select_forced);
  // a warp whose tokens count no histogram row in either step (rank-select rows) skips the
  // matches and the reductions (warp-uniform branch: the vote is taken by every lane)
  // a dry unit (rec_store false) runs the block too (no count: ca, cb false), so its code is in the
  // L2 for the real units of the 128K rows
  if (__any_sync(kFull, ca || cb || !ra.rec_store)) {
    // the fine counts first (they need no match), then the matches and the coarse counts
    if (ca)
      m3idx::red_relaxed_gpu_add(ra.fine_t + fine_word((ka >> 16) & uint32_t(kFineCompactBins - 1)),
                                 1u);
    if (cb)
      m3idx::red_relaxed_gpu_add(rb.fine_t + fine_word((kb >> 16) & uint32_t(kFineCompactBins - 1)),
                                 1u);
    const uint32_t pa_ = __match_any_sync(kFull, ca ? ((tok << 8) | (ka >> 24)) : 0xffffffffu);
    const uint32_t pb_ = __match_any_sync(kFull, cb ? ((tok << 8) | (kb >> 24)) : 0xffffffffu);
    if (ca && __ffs(pa_) - 1 == lane)
      m3idx::red_relaxed_gpu_add(ra.coarse_t + (ka >> 24), uint32_t(__popc(pa_)));
    if (cb && __ffs(pb_) - 1 == lane)
      m3idx::red_relaxed_gpu_add(rb.coarse_t + (kb >> 24), uint32_t(__popc(pb_)));
  }
  // the writer's fence.proxy.async.global for a counted row's keys and fine counts (read by the
  // TOPK units' bulk copies), as in store_and_count
  if ((pa && ra.count) || (pb && rb.count))
    asm volatile("fence.proxy.async.global;" ::: "memory");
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

// the maximum of three FP32 values in one instruction (max.f32 with three sources:
// max_num(max_num(a, b), c), the fmaxf semantics), so every maximum below is the same value, bit
// for bit, in fewer instructions.
__device__ __forceinline__ float fmax3(float a, float b, float c) {
  float d;
  asm("max.f32 %0, %1, %2, %3;" : "=f"(d) : "f"(a), "f"(b), "f"(c));
  return d;
}
// One warp: its kChunks x 16 D columns (keys key0 ..) of the round buffer at taddr.
template <int kChunks>
__device__ __forceinline__ void readout(const ScoreRow &r, uint32_t taddr, int key0, int lane) {
  static_assert(kChunks == 1 || kChunks == 2 || kChunks == 4, "16-column chunks per warp");
  float d[kChunks][16];
  if constexpr (kChunks == 4) { // the warp's 64 columns in one load
    tmem_ld64(taddr, reinterpret_cast<float (&)[64]>(d));
  } else {
#pragma unroll
    for (int c = 0; c < kChunks; ++c)
      tmem_ld16(taddr + 16u * c, d[c]);
  }
  tc_ld_wait();
  const int sel = lane & 15, b0 = key0 / kRowsPerBlock;
  if constexpr (kChunks == 4) {
    float maxima[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      const float *rc = d[k >> 2];
      const int j0 = 4 * (k & 3);
      maxima[k] = fmaxf(fmax3(rc[j0], rc[j0 + 1], rc[j0 + 2]), rc[j0 + 3]);
    }
    const int b = b0 + sel;
    const float mine = scaled(head_reduce_scatter(maxima, lane), b < r.bs_t);
    // the key records of a rank-select row (a warp-uniform branch, taken only in record
    // calls): lane 2 m of a 16-lane half holds block b0 + 2 m (b0 is a multiple of 16), its
    // neighbour block b0 + 2 m + 1; the even lane stores the pair's record {key, key, epoch,
    // kRecCheck} with one 16-B store, the same key words as keys_t (forced blocks the top key; a
    // block at or beyond the request's blocks 0, never read: every visible block is below them). A
    // record is stored for every pair of visible blocks (2 m < C), exactly the records the token's
    // TOPK unit waits for and then clears (topk_select_rank).
    if (__any_sync(kFull, r.rec_t != nullptr)) {
      const bool forced = b < r.nb || b >= r.ne;
      const uint32_t sv =
          b < r.nblocks ? ((forced && !r.select_forced) ? kTopKey : f32_desc_key(mine)) : 0u;
      const uint32_t ov = __shfl_xor_sync(kFull, sv, 1);
      if (r.rec_t != nullptr && r.rec_store && (sel & 1) == 0 && b < r.c_t)
        m3idx::st_rec_gpu(r.rec_t + size_t(b >> 1) * 16u, sv, ov, r.rec_tag, kRecCheck);
    }
    // the records ahead of the key store and the counts (independent stores of the same values:
    // placement only)
    store_and_count(r, mine, b, b < r.nblocks, lane, uint32_t(lane >> 4));
    // the group of 16 blocks b0 .. b0 + 15 (b0 is a multiple of 16), for a request with group
    // maxima (r.sum_t: the request of both tokens of the warp, a warp-uniform branch)
    if (r.sum_t != nullptr) {
      const bool forced = b < r.nb || b >= r.ne;
      uint32_t gk =
          b < r.nblocks ? ((forced && !r.select_forced) ? kTopKey : f32_desc_key(mine)) : 0u;
#pragma unroll
      for (int o = 8; o >= 1; o >>= 1) {
        const uint32_t other = __shfl_xor_sync(kFull, gk, o);
        gk = gk > other ? gk : other;
      }
      if (sel == 0 && b < r.nblocks)
        r.sum_t[b / kIdxSumBlocks] = gk;
    }
  } else {
    constexpr int kBlocks = 4 * kChunks;
    // the maximum over the 16 heads of each block, reduce-scattered: lane l of a 16-lane half
    // ends with block l mod kBlocks (head_reduce_scatter over the kBlocks lanes of its group, then
    // the other groups' maxima); the scale is applied once (a positive factor: the same rounded
    // maximum as scaling every candidate)
    float maxima[kBlocks];
#pragma unroll
    for (int k = 0; k < kBlocks; ++k) {
      const float *rc = d[k >> 2];
      const int j0 = 4 * (k & 3);
      maxima[k] = fmaxf(fmaxf(rc[j0], rc[j0 + 1]), fmaxf(rc[j0 + 2], rc[j0 + 3]));
    }
    float x = head_reduce_scatter(maxima, lane);
#pragma unroll
    for (int o = kBlocks; o < 16; o <<= 1)
      x = fmaxf(x, __shfl_xor_sync(kFull, x, o, 16));
    const int b = b0 + sel;
    const float mine = scaled(x, b < r.bs_t);
    store_and_count(r, mine, b, sel < kBlocks && b < r.nblocks, lane, uint32_t(lane >> 4));
  }
}

// One warp, a 256-key unit in the key-major form: the unit's two MMAs put key 128 j + m of the unit
// on tensor-memory lane m of D_j (columns 128 j ..) and Q row 16 t + h on column 16 t + h, so lane
// l of lane quarter q holds key 128 j + 32 q + l (centroid l & 3 of block 32 j + 8 q + (l >> 2))
// for every token and head. Warp w reads lane quarter q = w & 3, tokens 4 g .. 4 g + 3 (g = w >> 2)
// of both D_j: per (j, token) the maximum over the sixteen heads as the reduction value of one
// tcgen05.ld.red .max load, then the maximum over the four centroids of a block (lanes 4 i .. 4 i +
// 3) reduce-scattered over two shuffle levels so that lane 4 i + c ends with block key0 / 4 + 32 (c
// & 1) + 8 q + i of tokens 4 g + (c >> 1) (rows ra) and 4 g + 2 + (c >> 1) (rows rb): each key
// store and count step then covers two tokens with sixteen lanes each, as the token-major readout
// does (the histogram's match groups as many lanes per token row, so the coarse bins of a row
// receive as few additions per unit). Blocks at or beyond the token's current block score -inf
// (applied to the block maximum: the same value as masking every centroid and head), the scale is
// applied once (a positive factor). The maxima are exact, so every key is the maximum of the same
// FP32 products as the token-major readout's. 256-key units belong to requests without a streaming
// token (request_score_width), so no group maximum is written here (r.sum_t is null).
template <class Mid>
__device__ __forceinline__ void readout_km256(const ScoreRow &ra, const ScoreRow &rb, uint32_t tq,
                                              int key0, int lane, int q, int g, ScoreCta &sc,
                                              Mid &&mid) {
  float m[2][4];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    if (j == 1) { // D_1: its commit (MMA barrier 1), then the tcgen05 fence
      m3idx::mbar_wait(sc.bar_s + 16u, (sc.mph >> 1) & 1u);
      tc_fence_after();
    }
    // the token group's 64 columns (4 tokens x 16 heads) of D_j as four 16-column loads with the
    // max reduction over each token's sixteen heads; D_0's four loads are retired together with
    // D_1's (one tcgen05.wait::ld after both batches): D_0's load latency runs under the wait for
    // D_1's commit. The registers of a load are read only after the wait; the same loads and
    // maxima.
#pragma unroll
    for (int t = 0; t < 4; ++t)
      tmem_ld16_redmax(tq + uint32_t(j) * uint32_t(kTileKeys) + uint32_t(64 * g + 16 * t), m[j][t]);
    if (j == 1) {
      // the unit's MMAs are complete (their operand reads of the buffer's raw rows, staged before
      // the stage barrier, and of its A image are done): consumer thread 0's mid-unit claim-ahead
      // step (AheadPost::mid), issued under the warp's D_1 load (so warp 0 does not start its D_1
      // readout last), then the warp reconverges for the load's wait
      mid();
      __syncwarp();
    }
  }
  tc_ld_wait();
  const int c = lane & 3;
  // level 1 (lanes c, c ^ 2): keep tokens 2 k + (c >> 1) of both D_j
  float h[2][2];
  {
    const bool hi = (c & 2) != 0;
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const float keep = hi ? m[j][2 * k + 1] : m[j][2 * k];
        const float send = hi ? m[j][2 * k] : m[j][2 * k + 1];
        h[j][k] = fmaxf(keep, __shfl_xor_sync(kFull, send, 2));
      }
  }
  // level 2 (lanes c, c ^ 1): keep D_(c & 1)
  const bool odd = (c & 1) != 0;
  const int b = key0 / kRowsPerBlock + 32 * (c & 1) + 8 * q + (lane >> 2);
  float mine[2];
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const float keep = odd ? h[1][k] : h[0][k];
    const float send = odd ? h[0][k] : h[1][k];
    const float x = fmaxf(keep, __shfl_xor_sync(kFull, send, 1));
    const ScoreRow &r = k != 0 ? rb : ra;
    mine[k] = scaled(x, b < r.bs_t);
  }
  // both token steps' keys and counts interleaved
  store_and_count2(ra, mine[0], rb, mine[1], b, lane, uint32_t(c >> 1));
}

// All consumer threads: the raw key rows into the core-matrix layout (the conflict-free mapping of
// the single-request stack) and the key scales of one K step per warp into tensor memory.
template <int kTK>
__device__ __forceinline__ void stage_keys(const ScoreCta &c, uint32_t sfb, uint32_t raw_off,
                                           int tid) {
  constexpr int kChunks = kTK * 4;
  constexpr int kIter = (kChunks + kConsumerThreads - 1) / kConsumerThreads;
  const uint32_t raw_s = c.base_s + raw_off, b_s = c.base_s + kBOff;
  const int lane = tid & 31, warp = tid >> 5;
  const uint32_t step = uint32_t(warp >> 2);
  // the key scales into tensor memory first (the store retires under the tile's re-layout:
  // tcgen05.wait::st below, before the fence and the barrier the MMA issuer waits for), then every
  // chunk of the thread loaded before the first store (the volatile shared loads and stores would
  // keep each chunk's store behind its own load)
  uint32_t v[kTK / 32];
#pragma unroll
  for (int k = 0; k < kTK / 32; ++k)
    v[k] = m3idx::lds_u32(raw_s + kRawScaleRel + uint32_t(32 * k + lane) * 8u + 4u * step);
  tmem_st_scales<kTK / 32, false>(
      sfb + ((uint32_t(warp & 3) * 32u) << 16) + step * sf_step_cols<kTK>(), v);
  uint4 x[kIter];
#pragma unroll
  for (int j = 0; j < kIter; ++j) {
    const int i = tid + j * kConsumerThreads;
    if (i < kChunks) {
      const int lo = i & 7;
      const int n = ((i >> 5) << 3) | lo, kc = ((lo >> 1) + (i >> 3)) & 3;
      x[j] = m3idx::lds_128(raw_s + uint32_t(n) * 64u + uint32_t(kc) * 16u);
    }
  }
#pragma unroll
  for (int j = 0; j < kIter; ++j) {
    const int i = tid + j * kConsumerThreads;
    if (i < kChunks) {
      const int lo = i & 7;
      const int n = ((i >> 5) << 3) | lo, kc = ((lo >> 1) + (i >> 3)) & 3;
      m3idx::sts_128(b_s + uint32_t(kc) * b_lbo<kTK>() + uint32_t(n >> 3) * kOpSbo +
                         uint32_t(n & 7) * 16u,
                     x[j]);
    }
  }
  m3idx::fence_proxy_async();
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
  tc_fence_before();
}
// all consumer threads, a 256-key unit's staging without the shared key tile: the key scales as
// stage_keys<256> stores them, and thread (warp w, lane l) loads key 128 (w >> 2) + 32
// (w & 3) + l's raw row (four 16-B shared loads, chunk (c + (l >> 1)) & 3 at step c: the eight
// lanes of a quarter warp hit eight distinct 16-B bank groups) and stores it, back in chunk order,
// into its tensor-memory lane 32 (w & 3) + l of D_(w >> 2)'s A columns (tcgen05.st 32x32b.x16).
// Generic shared stores: none (no proxy fence: the MMAs read tensor memory and the bulk-copied Q
// image); every tensor-memory store of the thread is retired here (tcgen05.wait::st, the Q scales'
// as well), then tcgen05.fence::before_thread_sync ahead of the stage barrier the MMA issuer waits
// for
__device__ __forceinline__ void stage_keys_tmem256(const ScoreCta &c, uint32_t raw_off, int tid) {
  constexpr int kTK = 2 * kTileKeys;
  const uint32_t raw_s = c.base_s + raw_off;
  const int lane = tid & 31, warp = tid >> 5;
  const uint32_t step = uint32_t(warp >> 2);
  const uint32_t quarter = (uint32_t(warp & 3) * 32u) << 16;
  uint32_t v[kTK / 32];
#pragma unroll
  for (int k = 0; k < kTK / 32; ++k)
    v[k] = m3idx::lds_u32(raw_s + kRawScaleRel + uint32_t(32 * k + lane) * 8u + 4u * step);
  tmem_st_scales<kTK / 32, false>(c.tmem + kTmemSfbCol + quarter + step * sf_step_cols<kTK>(), v);
  const uint32_t row_s = raw_s + uint32_t(kTileKeys * (warp >> 2) + 32 * (warp & 3) + lane) * 64u;
  const uint32_t rot = uint32_t(lane >> 1) & 3u;
  uint4 y[4];
#pragma unroll
  for (int q = 0; q < 4; ++q)
    y[q] = m3idx::lds_128(row_s + ((uint32_t(q) + rot) & 3u) * 16u);
  // y[q] holds chunk (q + rot) & 3: rotated back in two select levels (by rot & 1, then rot & 2)
  uint4 z[4], x[4];
#pragma unroll
  for (int q = 0; q < 4; ++q)
    z[q] = (rot & 1u) != 0u ? y[(q + 3) & 3] : y[q];
#pragma unroll
  for (int q = 0; q < 4; ++q)
    x[q] = (rot & 2u) != 0u ? z[(q + 2) & 3] : z[q];
  asm volatile("tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], "
               "{%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16};" ::"r"(
                   c.tmem + kTmemACol + quarter + 16u * step),
               "r"(x[0].x), "r"(x[0].y), "r"(x[0].z), "r"(x[0].w), "r"(x[1].x), "r"(x[1].y),
               "r"(x[1].z), "r"(x[1].w), "r"(x[2].x), "r"(x[2].y), "r"(x[2].z), "r"(x[2].w),
               "r"(x[3].x), "r"(x[3].y), "r"(x[3].z), "r"(x[3].w)
               : "memory");
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
  tc_fence_before();
}
// kRetire false (score_unit_pipe): the store is retired by the unit's stage_keys (its
// tcgen05.wait::st retires every earlier tensor-memory store of the thread, then the fence and the
// barrier the MMA issuer waits for), so the two scale stores share one wait
template <bool kRetire = true>
__device__ __forceinline__ void stage_q_scales(const ScoreCta &c, int tid, uint32_t a_off = kAOff) {
  const int lane = tid & 31, warp = tid >> 5;
  const uint32_t step = uint32_t(warp >> 2);
  uint32_t v[4];
#pragma unroll
  for (int k = 0; k < 4; ++k)
    v[k] =
        m3idx::lds_u32(c.base_s + a_off + kQImgScaleOff + uint32_t(32 * k + lane) * 8u + 4u * step);
  tmem_st_scales<4, kRetire>(
      c.tmem + kTmemSfaCol + ((uint32_t(warp & 3) * 32u) << 16) + step * kTmemSfStepCols, v);
  if constexpr (kRetire)
    tc_fence_before();
}

struct AheadNone {
  __device__ __forceinline__ void issue() {}
  __device__ __forceinline__ void mid() {}
  __device__ __forceinline__ void finish() {}
};
// the unit's work between its key staging and its staging barrier (score_unit_pipe: a split unit's
// wait for its Q image, which lands on its own barrier (kQBarOff), and its Q scales)
struct QWaitNone {
  __device__ __forceinline__ void operator()() const {}
};
template <int kTK, class Ahead = AheadNone, class QWait = QWaitNone>
__device__ __forceinline__ void
unit_mma_readout(const ScoreArgs &a, const BatchShape &s, ScoreCta &c, int b, int key0, int tid,
                 uint32_t raw_off = kRawOff, Ahead &&ahead = Ahead{}, uint32_t a_off = kAOff,
                 bool dry = false, QWait &&qwait = QWait{}) {
  const int lane = tid & 31, warp = tid >> 5;
  // D round buffer: alternating for units of up to 128 keys, buffer 0 (columns 0 .. 255) at 256
  const uint32_t q = kTK > kTileKeys ? 0u : (c.rounds & 1u);
  // a 256-key unit's two token rows (shape words and plan arguments only: no datum of the unit)
  // before the key staging, under its shared loads and tensor-memory stores (off consumer warp 0's
  // path behind its elect.sync issue of the unit's four MMAs)
  ScoreRow r256a, r256b;
  if constexpr (kTK > kTileKeys) {
    r256a = score_row(a, s, b, 4 * (warp >> 2) + ((lane & 3) >> 1), dry);
    r256b = score_row(a, s, b, 4 * (warp >> 2) + 2 + ((lane & 3) >> 1), dry);
  }
  if constexpr (kTK > kTileKeys)
    stage_keys_tmem256(c, raw_off, tid); // the key rows into tensor memory
  else
    stage_keys<kTK>(c, c.tmem + kTmemSfbCol + q * kTmemSfbStride, raw_off, tid);
  qwait(); // a split unit's Q image wait and Q scales (else nothing)
  m3idx::consumer_sync();
  if constexpr (kTK > kTileKeys) {
    // key-major: per K step two MMAs D_j (columns 128 j ..) = keys 128 j .. 128 j + 127 (A:
    // M = 128, K-major, in tensor memory: kTmemACol + 16 j, K step ks at + 8 ks) times the Q image
    // (B: N = 128 rows 16 t + h); scale factors A = the key scales of those keys (columns 32 c + l
    // of the key-scale block of the K step: the block's columns 4 j .. 4 j + 3), B = the Q scales
    // (the Q-scale block of the K step). D_0's two K steps, its commit on MMA barrier 0, then
    // D_1's, its commit on barrier 1: the readout of D_0 starts while D_1's MMAs run. These four
    // MMAs and two commits are issued by consumer warp 0 (every lane runs the block, elect.sync
    // picks the one lane that issues each); then thread 0's claim-ahead step (AheadPost::issue: a
    // request into the other raw buffer, no datum of these MMAs)
    if (warp == 0) {
      tc_fence_after();
      const uint64_t bdesc = smem_desc_kmajor(c.base_s + a_off);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int ks = 0; ks < 2; ++ks)
          umma_nvf4_ts_elect(c.tmem + uint32_t(j) * kTmemDStride,
                             c.tmem + kTmemACol + 16u * uint32_t(j) + 8u * uint32_t(ks),
                             bdesc + kDescKStep * ks, idesc_nvf4(kTileKeys),
                             c.tmem + kTmemSfbCol + sf_step_cols<kTK>() * ks +
                                 uint32_t(j) * (uint32_t(kTileKeys) / 32u),
                             c.tmem + kTmemSfaCol + kTmemSfStepCols * ks, ks != 0);
        if (j == 0)
          umma_commit_elect(c.bar_s + 8u); // D_0 on MMA barrier 0
      }
      umma_commit_elect(c.bar_s + 16u); // D_1 on MMA barrier 1
    }
    if (tid == 0)
      ahead.issue();
  } else if (tid == 0) {
    // a 128-key token-major unit (requests with a streaming token): thread 0's two MMAs into round
    // buffer q, the commit on that buffer's MMA barrier
    tc_fence_after();
    constexpr uint32_t kBStep = (2u * b_lbo<kTK>()) >> 4;
    const uint64_t adesc = smem_desc_kmajor(c.base_s + a_off),
                   bdesc = smem_desc_kmajor(c.base_s + kBOff, b_lbo<kTK>());
#pragma unroll
    for (int ks = 0; ks < 2; ++ks)
      umma_nvf4(c.tmem + q * kTmemDStride, adesc + kDescKStep * ks, bdesc + kBStep * ks,
                idesc_nvf4(kTK), c.tmem + kTmemSfaCol + kTmemSfStepCols * ks,
                c.tmem + kTmemSfbCol + q * kTmemSfbStride + sf_step_cols<kTK>() * ks, ks != 0);
    umma_commit(c.bar_s + 8u + q * 8u);
    ahead.issue();
  }
  // the lane's token row(s) (shape words and plan arguments only: no datum of the MMA): token-major
  // units 2 (w & 3) + (lane >> 4), under the MMA; key-major 256-key units 4
  // (w >> 2) + ((lane & 3) >> 1) and that + 2 (computed before the staging above)
  ScoreRow r, r2;
  if constexpr (kTK > kTileKeys) {
    r = r256a;
    r2 = r256b;
  } else {
    r = score_row(a, s, b, 2 * (warp & 3) + (lane >> 4), dry);
  }
  // MMA barrier q (256-key units: barrier 0, D_0's commit; D_1's on barrier 1 is waited inside
  // readout_km256 before its second batch)
  m3idx::mbar_wait(c.bar_s + 8u + q * 8u, (c.mph >> q) & 1u);
  c.mph ^= 1u << q;
  ++c.rounds;
  tc_fence_after();
  const uint32_t col = uint32_t(warp >> 2) * uint32_t(kTK / 2);
  if constexpr (kTK > kTileKeys) {
    static_assert(kTK == 2 * kTileKeys && kTileKeys == 128 && kConsumerWarps == 8,
                  "a 256-key unit: two key-major MMAs of 128 keys, eight readout warps");
    readout_km256(r, r2, c.tmem + ((uint32_t(warp & 3) * 32u) << 16), key0, lane, warp & 3,
                  warp >> 2, c, [&]() {
                    if (tid == 0)
                      ahead.mid();
                  });
    c.mph ^= 2u; // MMA barrier 1's phase (D_1's commit), waited above
  } else {
    readout<kTK / 32>(r, c.tmem + ((uint32_t(warp & 3) * 32u) << 16) + q * kTmemDStride + col,
                      key0 + int(col), lane);
  }
  tc_fence_before();
  if (tid == 0)
    ahead.finish();
}

// A 128-key unit of a record call (indexer_batch_shape.cuh score_rec_call: every SCORE unit of the
// call fits one round, 128 keys, rank-select rows with key records) in the key-major form of the
// 256-key units with one MMA output (D_0 = keys x Q rows): the keys' rows into tensor memory by
// consumer warps 0 .. 3 (stage_keys_tmem256's mapping and rotation for D_0, its scales for both K
// steps by all eight warps), the Q wait and Q scales (qwait), the staging barrier, two key-major
// MMAs (A = the keys in tensor memory, B = the Q image) committed on MMA barrier 0, then per warp
// (lane quarter q = keys 32 q .., token group g = tokens 4 g ..) four 16-column loads with the max
// over each token's sixteen heads, two shuffle levels for the max over a block's four centroids
// (lanes c, c ^ 2 split the tokens, lanes c, c ^ 1 the rest: lane c ends with token 2 (c & 1) + (c
// >> 1) of the group and block 8 q + lane / 4), the scale, the key records of a rank-select row
// (the even block's lane stores its pair with the odd block's lane's key, a lane four away) and
// store_and_count. Each key is the maximum over the same 64 FP32 products per block and token,
// scaled once; the products' accumulation inside the MMA output follows the key-major orientation
// (as the 256-key units'), so the keys are within the index-score accuracy bound (relative error <=
// 2^-10) and are not bitwise the token-major readout's; replaces the shared key tile's staging and
// the token-major head reduce-scatter for the 4K rows' units. A record call holds no streaming row
// (its requests' units fit one round), so no group maximum is written.
template <class Ahead, class QWait>
__device__ __forceinline__ void unit_mma_readout_km128(const ScoreArgs &a, const BatchShape &s,
                                                       ScoreCta &c, int b, int key0, int tid,
                                                       uint32_t raw_off, Ahead &&ahead,
                                                       uint32_t a_off, bool dry, QWait &&qwait) {
  const int lane = tid & 31, warp = tid >> 5;
  const uint32_t raw_s = c.base_s + raw_off;
  {
    const uint32_t step = uint32_t(warp >> 2);
    const uint32_t quarter = (uint32_t(warp & 3) * 32u) << 16;
    uint32_t v[kTileKeys / 32];
#pragma unroll
    for (int k = 0; k < kTileKeys / 32; ++k)
      v[k] = m3idx::lds_u32(raw_s + kRawScaleRel + uint32_t(32 * k + lane) * 8u + 4u * step);
    tmem_st_scales<kTileKeys / 32, false>(
        c.tmem + kTmemSfbCol + quarter + step * sf_step_cols<kTileKeys>(), v);
    if (warp < 4) { // warp-uniform: D_0's keys 32 (warp & 3) + lane
      const uint32_t row_s = raw_s + uint32_t(32 * (warp & 3) + lane) * 64u;
      const uint32_t rot = uint32_t(lane >> 1) & 3u;
      uint4 y[4];
#pragma unroll
      for (int q = 0; q < 4; ++q)
        y[q] = m3idx::lds_128(row_s + ((uint32_t(q) + rot) & 3u) * 16u);
      uint4 z[4], x[4];
#pragma unroll
      for (int q = 0; q < 4; ++q)
        z[q] = (rot & 1u) != 0u ? y[(q + 3) & 3] : y[q];
#pragma unroll
      for (int q = 0; q < 4; ++q)
        x[q] = (rot & 2u) != 0u ? z[(q + 2) & 3] : z[q];
      asm volatile("tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], "
                   "{%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16};" ::"r"(
                       c.tmem + kTmemACol + quarter),
                   "r"(x[0].x), "r"(x[0].y), "r"(x[0].z), "r"(x[0].w), "r"(x[1].x), "r"(x[1].y),
                   "r"(x[1].z), "r"(x[1].w), "r"(x[2].x), "r"(x[2].y), "r"(x[2].z), "r"(x[2].w),
                   "r"(x[3].x), "r"(x[3].y), "r"(x[3].z), "r"(x[3].w)
                   : "memory");
    }
    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
    tc_fence_before();
  }
  qwait(); // a split unit's Q image wait and Q scales (else nothing)
  m3idx::consumer_sync();
  // the two key-major MMAs and the commit by consumer warp 0 (elect.sync), then thread 0's
  // claim-ahead step
  if (warp == 0) {
    tc_fence_after();
    const uint64_t bdesc = smem_desc_kmajor(c.base_s + a_off);
#pragma unroll
    for (int ks = 0; ks < 2; ++ks)
      umma_nvf4_ts_elect(c.tmem, c.tmem + kTmemACol + 8u * uint32_t(ks), bdesc + kDescKStep * ks,
                         idesc_nvf4(kTileKeys),
                         c.tmem + kTmemSfbCol + sf_step_cols<kTileKeys>() * ks,
                         c.tmem + kTmemSfaCol + kTmemSfStepCols * ks, ks != 0);
    umma_commit_elect(c.bar_s + 8u);
  }
  if (tid == 0)
    ahead.issue();
  const int cc = lane & 3, g = warp >> 2, q = warp & 3;
  const ScoreRow r = score_row(a, s, b, 4 * g + 2 * (cc & 1) + (cc >> 1), dry);
  m3idx::mbar_wait(c.bar_s + 8u, c.mph & 1u);
  c.mph ^= 1u;
  ++c.rounds;
  tc_fence_after();
  const uint32_t tq = c.tmem + ((uint32_t(q) * 32u) << 16);
  float m[4];
#pragma unroll
  for (int t = 0; t < 4; ++t)
    tmem_ld16_redmax(tq + uint32_t(64 * g + 16 * t), m[t]);
  tc_ld_wait();
  float h[2];
  {
    const bool hi = (cc & 2) != 0;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const float keep = hi ? m[2 * k + 1] : m[2 * k];
      const float send = hi ? m[2 * k] : m[2 * k + 1];
      h[k] = fmaxf(keep, __shfl_xor_sync(kFull, send, 2));
    }
  }
  const bool odd = (cc & 1) != 0;
  const float x = fmaxf(odd ? h[1] : h[0], __shfl_xor_sync(kFull, odd ? h[0] : h[1], 1));
  const int blk = key0 / kRowsPerBlock + 8 * q + (lane >> 2);
  const float mine = scaled(x, blk < r.bs_t);
  if (__any_sync(kFull, r.rec_t != nullptr)) { // the key records (rank-select rows)
    const bool forced = blk < r.nb || blk >= r.ne;
    const uint32_t sv =
        blk < r.nblocks ? ((forced && !r.select_forced) ? kTopKey : f32_desc_key(mine)) : 0u;
    const uint32_t ov = __shfl_xor_sync(kFull, sv, 4); // block blk ^ 1, the same token
    if (r.rec_t != nullptr && r.rec_store && ((lane >> 2) & 1) == 0 && blk < r.c_t)
      m3idx::st_rec_gpu(r.rec_t + size_t(blk >> 1) * 16u, sv, ov, r.rec_tag, kRecCheck);
  }
  store_and_count(r, mine, blk, blk < r.nblocks, lane, uint32_t(cc));
  tc_fence_before();
  if (tid == 0)
    ahead.finish();
}

// The arrival lane (indexer_batch_body.cuh score_arrival_lane; or consumer thread 0 in a one-round
// call): n finished units of request b counted on its SCORE ticket with one release atomic (the
// stores of the units precede it: each unit ended with a consumer barrier before its ring post or
// the arrival); the arrival that completes the request's units sets stamp_s[b] = epoch
// (fence.acquire.gpu, then st.release), then resets the ticket, and calls done(b) (every caller
// passes an empty callback). In two parts, so the arriving thread does not wait for the atomic's
// round trip at the issue (thread 0 reads it at the end of its index loop): score_arrive_issue
// issues the atomic (its returned value not read yet), score_arrive_complete reads it and, for the
// completing arrival, publishes the stamp and resets the ticket (the same operations, in the same
// order, by the same thread).
__device__ __forceinline__ uint32_t score_arrive_issue(const ScoreArgs &a, int b, uint32_t n) {
  return m3idx::atom_add_release_gpu(a.ticket_s + b, n);
}
template <class Done>
__device__ __forceinline__ void score_arrive_complete(const ScoreArgs &a, const BatchShape &s,
                                                      int b, uint32_t n, uint32_t old,
                                                      Done &&done) {
  const uint32_t units = uint32_t(request_score_units(s.past[b], s.score_width));
  if (old + n == units) {
    m3idx::fence_acquire_gpu();
    // the stamp first (its release orders every unit's stores, acquired through the ticket; a
    // TOPK ticket holder that missed the ticket's final value finds it), then the ticket's reset
    m3idx::st_release_gpu(a.stamp_s + b, a.epoch);
    m3idx::st_relaxed_gpu(a.ticket_s + b, 0u);
    done(b);
  }
}
// ---- the pipelined SCORE loop of a CTA (SCORE-first: the CTA runs its claimed units back to back)
// Thread 0's claim state: the unit claimed ahead and whether its key rows are in flight.
struct ScorePipe {
  int nx;          // the CTA's next unit, claimed during its current one (-1: none)
  int nx_buf;      // its raw buffer when its rows were issued
  bool nx_loaded;  // its rows were issued by the server (any request; a fresh unit once its K stamp
                   // is set or when inert)
  bool nx_q;       // its request's Q image was issued too, into its buffer's A image
  uint32_t nx_dec; // its unit word (unit_pack), decoded by the server lane
  bool claimed_out; // a claim found the table empty
  bool taken_static;
  bool pending;  // a claim-ahead request is posted to the server, its response not taken
  uint32_t seq;  // claim-ahead requests posted
  bool no_ahead; // post no claim-ahead request (the CTA's TOPK unit comes next)
  // the early take's words (written by score_early_take_slow, which only score_mid_take_post
  // calls): the step's take / unit words (indexer_batch_body.cuh), the early word (the number of
  // the step whose words thread 0 wrote during the step before), the number of the step after the
  // running one; early_ok: the running unit may still take its successor
  uint32_t take_s, unit_s, early_s;
  uint32_t step_next;
  bool early_ok;
};
__device__ __forceinline__ void score_pipe_init(ScorePipe &pp, int units) {
  pp.nx = -1;
  pp.nx_buf = 0;
  pp.nx_loaded = false;
  pp.nx_q = false;
  pp.nx_dec = 0u;
  // no static first unit: every unit is claimed (claimed_out starts false); a one-round call
  // (units <= kGrid) posts no claim-ahead request (no_ahead: its CTAs claim their units with thread
  // 0's own atomicAdd: no serving loop runs in such a call)
  pp.claimed_out = false;
  pp.taken_static = false;
  pp.pending = false;
  pp.seq = 0u;
  pp.no_ahead = units <= kGrid;
  pp.take_s = pp.unit_s = pp.early_s = 0u;
  pp.step_next = 0u;
  pp.early_ok = false; // set by index_tail for each SCORE step
}
__device__ __forceinline__ uint32_t ld_acquire_cta_s(uint32_t a) {
  uint32_t v;
  asm volatile("ld.acquire.cta.shared::cta.u32 %0, [%1];" : "=r"(v) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ void st_release_cta_s(uint32_t a, uint32_t v) {
  asm volatile("st.release.cta.shared::cta.u32 [%0], %1;" ::"r"(a), "r"(v) : "memory");
}
// Consumer thread 0: the claim-ahead request of the unit running in raw buffer buf (the server,
// producer warp 0 lane 0, claims the CTA's next unit and issues its key rows into the other
// buffer). bt_global (bit 1 of the request word; bit 0 is buf, bits 16 .. 31 the sequence): the
// server reads that unit's block-table entries from global memory (plan constants, __ldcg) instead
// of the shared rows. Set whenever the CTA's shared rows are not valid (c.bt_req < 0: a call
// without the server lane's copies, bt_copy_call, or after a TOPK unit wrote the region); in a call
// with the copies the server reads the shared rows from its first serve on (it waited for them at
// its start).
__device__ __forceinline__ void score_ahead_post(const ScoreCta &c, ScorePipe &pp, int buf,
                                                 bool bt_global = false) {
  if (pp.pending || pp.nx >= 0 || pp.claimed_out || pp.no_ahead)
    return;
  ++pp.seq;
  // bt_global whenever the CTA's shared rows are not valid (c.bt_req < 0)
  const bool g = bt_global || c.bt_req < 0;
  st_release_cta_s(c.ahead_s, ((pp.seq & 0xffffu) << 16) | (g ? 2u : 0u) | uint32_t(buf));
  pp.pending = true;
}
// Consumer thread 0: the server's response to the posted request (waits for it): pp.nx (with its
// buffer and whether its rows are in flight) or the end of the CTA's claims.
__device__ __forceinline__ void score_ahead_take(const ScoreCta &c, ScorePipe &pp) {
  if (!pp.pending)
    return;
  // no back-off between the polls
  while ((ld_acquire_cta_s(c.ahead_s + 4u) & 0xffffu) != (pp.seq & 0xffffu)) {
  }
  const uint32_t val = m3idx::lds_u32(c.ahead_s + 8u);
  pp.pending = false;
  if (val == 0xffffffffu) {
    pp.claimed_out = true;
  } else {
    pp.nx = int(val & 0x0fffffffu);
    pp.nx_buf = int((val >> 28) & 1u);
    pp.nx_loaded = ((val >> 29) & 1u) != 0u;
    pp.nx_q = ((val >> 30) & 1u) != 0u;
    pp.nx_dec = m3idx::lds_u32(c.ahead_s + 12u);
  }
}
// This function runs only from score_mid_take_post, at a 256-key unit's MMA completion: consumer
// thread 0 during the running unit (before the unit's closing consumer barrier), when a claim-ahead
// request is pending: its response, taken now if it has arrived (one acquire load of the response
// sequence; no wait). The next step's take and unit words are written here (their readers read them
// only after the unit's closing consumer barrier, and every consumer read this step's words before
// the unit's staging barrier), then the early word = the next step's number, so the next step needs
// neither thread 0's take nor its barrier. When the next unit's rows were issued by the server
// (pre) and its Q image needs no copy by the consumers (the server copied it, qpre, or the next
// buffer's A image holds its request), thread 0 also makes that buffer's load-barrier arrival now
// (take word bit 31: arrived; the server's expect_tx preceded the response's release, which this
// thread acquired), so the phase completes as soon as the rows land. A response that has not
// arrived stays pending: the next step takes it (score_ahead_take behind the step's barrier); the
// one-round calls never post a request, so their units skip it at the pending test.
__device__ __forceinline__ uint32_t load_bar_of(const ScoreCta &c, int buf);
__device__ __forceinline__ uint32_t score_early_take_slow(const ScoreCta &c, ScorePipe &pp) {
  if ((ld_acquire_cta_s(c.ahead_s + 4u) & 0xffffu) != (pp.seq & 0xffffu))
    return 0xffffffffu;
  const uint32_t val = m3idx::lds_u32(c.ahead_s + 8u);
  pp.pending = false;
  pp.early_ok = false;
  uint32_t take = 0xffffffffu, dec = 0u;
  if (val == 0xffffffffu) {
    pp.claimed_out = true;
  } else {
    dec = m3idx::lds_u32(c.ahead_s + 12u);
    take = val & 0x7fffffffu; // unit | buffer << 28 | pre << 29 | qpre << 30
    const int nb = int((val >> 28) & 1u);
    if (((val >> 29) & 1u) != 0u) {
      const int b = int(dec & ((1u << kUnitReqBits) - 1u));
      const bool need_q = ((val >> 30) & 1u) == 0u && (nb != 0 ? c.a_req1 : c.cur_req) != b;
      if (!need_q) {
        m3idx::mbar_arrive(load_bar_of(c, nb));
        take |= 0x80000000u;
      }
    }
  }
  m3idx::sts_u32(pp.unit_s, dec);
  m3idx::sts_u32(pp.take_s, take);
  m3idx::sts_u32(pp.early_s, pp.step_next);
  return take;
}
// The take after the readout is off (an empty hook): a response the mid-unit take did not find is
// taken by the next step behind its barrier (score_ahead_take); score_early_take_slow serves
// score_mid_take_post only.
__device__ __forceinline__ void score_early_take(const ScoreCta &, ScorePipe &) {}
// Consumer thread 0 in a 256-key unit's readout once the unit's MMAs completed (readout_km256,
// behind its wait on MMA barrier 1), in a table where units post at their start
// (kScoreStartPostRounds): the pending claim-ahead response is taken if it has arrived (the early
// take, score_early_take_slow: the same words and the same load-barrier arrival), and the request
// for the unit after the taken one is posted at once on the taken unit's behalf (its buffer nb: the
// server claims the next unit and issues its rows, and a qpre Q image, into nb ^ 1 = the running
// unit's buffer), about one unit earlier than the taken unit's start post. The running unit's
// buffer is free: its raw rows and A-image scale bytes were read (generic loads) before the unit's
// stage barrier, which precedes this thread's release of the request; its MMAs, the last readers of
// its staged columns and of its A image, are complete (the commit's mbarrier, waited by this
// thread). The request carries bt_global only when the CTA's shared block-table rows are not valid
// (score_ahead_post). A response that has not arrived stays pending (taken at the next step).
__device__ __forceinline__ void score_mid_take_post(const ScoreCta &c, ScorePipe &pp) {
  if (!(pp.early_ok && pp.pending))
    return;
  const uint32_t take = score_early_take_slow(c, pp);
  if (take != 0xffffffffu)
    score_ahead_post(c, pp, int((take >> 28) & 1u));
}
__device__ __forceinline__ bool score_fresh(const BatchShape &s, const ScoreUnit &su) {
  const int past = s.past[su.request], blk = past / kBlockTokens;
  return lnum_pool_completes_block(past, kTokensPerRequest) &&
         su.key_begin <= kRowsPerBlock * blk && kRowsPerBlock * blk < su.key_end;
}
// The fresh block blk = past / 16 of a fresh unit's request is inert when no output reads the D
// columns of its four key rows. A token t whose current block is blk (bs_t = blk) scores it -inf
// whatever the MMA gives; every other token of the step has bs_t = blk + 1, so C = row_blocks(past,
// t) = blk + 2 visible blocks and one force plan: when blk is a forced block of that plan's
// unforced selection, its key is kTopKey in every such row. Every readout form (keys, key records,
// histogram counts, group maxima) takes the masked value or the forced key. With the plan's force
// window (force_end >= 2: a token's last two visible blocks, bs_t - 1 and bs_t, are forced) every
// fresh block is inert. A request with a streaming token is excluded (it keeps the K-stamp order).
// Call-uniform (the request's past, the call's force_begin / force_end); meaningful for a fresh
// unit only (score_fresh: blk completes within the step).
__device__ __forceinline__ bool score_fresh_inert(const ScoreArgs &a, int past) {
  const int blk = past / kBlockTokens;
  const ForcePlan fp = force_plan(blk + 2, a.force_begin, a.force_end);
  return !request_any_long(past) && (blk < fp.nb || blk >= fp.ne) && !fp.select_forced;
}
__device__ __forceinline__ int request_pages(int past) {
  return ceil_div(request_score_keys(past), kTileKeys);
}
// the shared block-table rows (kBtOff) are filled by the server lane's bulk copies in a call of
// several SCORE rounds (the only calls whose server lane serves claim-ahead requests) whose
// block-table base is 16-B aligned (a window then never starts below it); otherwise every
// claim-ahead request carries bt_global and the server reads the entries from global memory.
// Call-uniform (shape words and the plan's pointer): the consumers' initial bt_req, the server's
// copies and the TOPK units' wait (indexer_batch_body.cuh) take the same answer.
__device__ __forceinline__ bool bt_copy_call(const ScoreArgs &a, const BatchShape &s) {
  return s.score_units > kGrid && (reinterpret_cast<uintptr_t>(a.block_tables) & 15u) == 0u;
}
// Request r's cached row: src = the 16-B aligned start of the window (delta entries below the
// global row's first entry), ncap = the pages whose entries it holds (at most the row's
// kBtRowEntries - delta). The window, padded to 16 B, may start up to 3 entries before the row's
// first entry (delta: when the row does not start on a 16-B boundary, e.g. table_pitch 2049, the
// previous row's last 1 .. 3 entries) and end up to 3 entries after its last used page: always
// inside the block-table allocation (no out-of-bounds read); the entries outside the request's own
// row are copied but never used
struct BtRow {
  const int32_t *src;
  int delta, ncap;
};
__device__ __forceinline__ BtRow bt_row(const ScoreArgs &a, const BatchShape &s, int r) {
  const int32_t *row = a.block_tables + size_t(s.rid[r]) * size_t(a.table_pitch);
  const int delta = int((reinterpret_cast<uintptr_t>(row) >> 2) & 3u);
  int ncap = imin(request_pages(s.past[r]), kBtRowEntries - delta);
  ncap = imin(ncap, ((delta + a.table_pitch) & ~3) - delta);
  return BtRow{row - delta, delta, imax(ncap, 0)};
}
__device__ __forceinline__ uint32_t bt_window_bytes(const BtRow &br) {
  return br.ncap > 0 ? (uint32_t(4 * (br.delta + br.ncap)) + 15u) & ~15u : 0u;
}
// The server lane (producer warp 0 lane 0) at its start, in a bt_copy_call: request r's window into
// shared row r (one bulk copy each, every request of the call) on the kBtBarOff mbarrier (one phase
// per call: its arrival with every window's bytes, then the copies), then its own wait for the
// phase (parity 0), so every later read of the rows by this lane follows their completion. The rows
// are plan constants (no store of the call touches the block tables); the region's other user,
// TOPK's fine stage (a bulk copy), is issued by consumer thread 0 behind its own wait for the same
// phase (indexer_batch_body.cuh index_tail). A window lies inside the block-table allocation (it
// may start up to 3 entries before the request's row, bt_row) and inside shared row r
// (kBtRowBytes).
__device__ __forceinline__ void bt_copy_rows(const ScoreArgs &a, const BatchShape &s,
                                             uint32_t base_s) {
  static_assert(kBtRowBytes % 16u == 0u, "16-B aligned shared windows");
  const uint32_t bar = base_s + kBtBarOff;
  uint32_t bytes = 0u;
  const int nr = imin(s.n_requests, kBtReqs); // batch_shape_load_warp traps a larger table
#pragma unroll 1
  for (int r = 0; r < nr; ++r)
    bytes += bt_window_bytes(bt_row(a, s, r));
  m3idx::mbar_arrive_expect_tx(bar, bytes);
#pragma unroll 1
  for (int r = 0; r < nr; ++r) {
    const BtRow br = bt_row(a, s, r);
    const uint32_t w = bt_window_bytes(br);
    if (w != 0u)
      m3idx::bulk_g2s(base_s + kBtOff + uint32_t(r) * kBtRowBytes, br.src, w, bar);
  }
  m3idx::mbar_wait(bar, 0u);
}
__device__ __forceinline__ uint32_t raw_off_of(int buf) { return buf != 0 ? kRaw1Off : kRawOff; }
__device__ __forceinline__ uint32_t load_bar_of(const ScoreCta &c, int buf) {
  return buf != 0 ? c.bar1_s : c.bar_s;
}
// Thread 0: the key rows of unit su (codes, scales: two bulk copies) into raw buffer buf, on the
// buffer's load barrier (armed by the caller).
__device__ __forceinline__ void score_issue_rows(const ScoreArgs &a, const BatchShape &s,
                                                 const ScoreCta &c, const ScoreUnit &su, int buf,
                                                 int known_slot = -1, int known_slot2 = -1) {
  const int32_t *bt = a.block_tables + size_t(s.rid[su.request]) * a.table_pitch;
  const uint32_t bar = load_bar_of(c, buf), base = c.base_s + raw_off_of(buf);
  const uint32_t nrows = uint32_t(su.key_end - su.key_begin);
  const uint32_t r0 = uint32_t(su.key_begin % kTileKeys);
  const uint32_t n1 = nrows < uint32_t(kTileKeys) - r0 ? nrows : uint32_t(kTileKeys) - r0;
  const int slot = known_slot >= 0 ? known_slot : __ldcg(bt + su.page);
  const size_t row0 = size_t(slot) * kTileKeys + r0;
  m3idx::bulk_g2s(base, a.pool_ki + row0 * 64, n1 * 64u, bar);
  m3idx::bulk_g2s(base + kRawScaleRel, a.pool_ki_scales + row0 * 8, n1 * 8u, bar);
  if (nrows > n1) { // a 256-key unit's second page
    const int slot2 = known_slot2 >= 0 ? known_slot2 : __ldcg(bt + su.page + 1);
    const size_t row2 = size_t(slot2) * kTileKeys;
    m3idx::bulk_g2s(base + n1 * 64u, a.pool_ki + row2 * 64, (nrows - n1) * 64u, bar);
    m3idx::bulk_g2s(base + kRawScaleRel + n1 * 8u, a.pool_ki_scales + row2 * 8, (nrows - n1) * 8u,
                    bar);
  }
}
// Thread 0: keys k0 .. k1 - 1 of unit su (request key indices, inside the unit; at most two pages)
// into raw buffer buf at their offsets in the unit, on the buffer's load barrier (whose bytes the
// caller expects); slot / slot2: the block-table entries of the unit's first / second page.
__device__ __forceinline__ void score_issue_range(const ScoreArgs &a, const ScoreCta &c,
                                                  const ScoreUnit &su, int buf, int k0, int k1,
                                                  int slot, int slot2) {
  const uint32_t bar = load_bar_of(c, buf), base = c.base_s + raw_off_of(buf);
#pragma unroll 1
  while (k0 < k1) {
    const int page = k0 / kTileKeys, end = imin(k1, (page + 1) * kTileKeys);
    const size_t row = size_t(page == su.page ? slot : slot2) * kTileKeys + size_t(k0 % kTileKeys);
    const uint32_t off = uint32_t(k0 - su.key_begin), n = uint32_t(end - k0);
    m3idx::bulk_g2s(base + off * 64u, a.pool_ki + row * 64, n * 64u, bar);
    m3idx::bulk_g2s(base + kRawScaleRel + off * 8u, a.pool_ki_scales + row * 8, n * 8u, bar);
    k0 = end;
  }
}
// The stand-in rows of an inert fresh unit (score_fresh_inert; fk = 4 x the fresh block): in the
// fresh block's four places of raw buffer buf, the four rows of a neighbouring block of the same
// page (the block before it, or the one after it when the fresh block opens the page), rows no
// store of this call touches (blocks completed by earlier calls, or rows past the request's
// completed blocks): the unit reads nothing this call writes and needs no K stamp; their D columns
// are read by no output (score_fresh_inert). With the unit's other rows (score_issue_range) the
// same bytes in flight as score_issue_rows (the caller's expect_tx is unchanged).
__device__ __forceinline__ void score_issue_stand_in(const ScoreArgs &a, const ScoreCta &c,
                                                     const ScoreUnit &su, int buf, int fk, int slot,
                                                     int slot2) {
  const int in_page = fk % kTileKeys;
  const int src = in_page >= kRowsPerBlock ? in_page - kRowsPerBlock : in_page + kRowsPerBlock;
  const size_t row = size_t(fk / kTileKeys == su.page ? slot : slot2) * kTileKeys + size_t(src);
  const uint32_t bar = load_bar_of(c, buf), base = c.base_s + raw_off_of(buf);
  const uint32_t off = uint32_t(fk - su.key_begin);
  m3idx::bulk_g2s(base + off * 64u, a.pool_ki + row * 64, uint32_t(kRowsPerBlock) * 64u, bar);
  m3idx::bulk_g2s(base + kRawScaleRel + off * 8u, a.pool_ki_scales + row * 8,
                  uint32_t(kRowsPerBlock) * 8u, bar);
}
// Producer warp 0 lane 0 (the ticket server): one claim-ahead request (buffer buf of the posting
// unit): the CTA's next unit by one claim; when its key rows are of blocks completed by earlier
// calls, they are issued into the other raw buffer on its load barrier (their slots from the shared
// block-table rows this lane copied at its start, bt_copy_rows; a request posted while those rows
// are not valid carries bt_global and its slots are read from global memory instead) with their
// bytes expected (the arrival comes from consumer thread 0 at that unit's start); the response
// (unit word, value, then the sequence with a release) right after the expect_tx, before the
// block-table read and the copies; for a fresh unit whose request's K stamp this lane does not find
// set (its rows copied by the consumers) or past the CTA's claims, the response alone (a fresh unit
// whose K stamp is set is issued like the others, behind this lane's acquire of the stamp and its
// fence.proxy.async.global).
// The server lane's claim reservation: units rv .. rv_end - 1 of the table claimed by the CTA and
// not served yet; while at least kScoreReserveWaves rounds of the workers remain unclaimed (the
// estimate from the server's last claim), one atomicAdd claims policy::kScoreChunk units, then two
// while at least kScorePairRounds rounds remain, then one unit per claim (the last round stays
// balanced). Units at or past the table's end are never served (the response is the end of the
// CTA's claims).
struct ScoreReserve {
  int rv, rv_end, rem;
  int pre_old, pre_n; // a claim issued ahead (value, units; pre_n 0: none)
};
// Claim sizes: in a table under kScoreLongRounds = 8 worker rounds (score_units / kGrid, not B:
// every B 5 .. 8 x 128K table, 4.3 / 5.2 / 6.1 / 7.0 rounds) triples while at least
// kScoreReserveWaves = 5 rounds remain unclaimed, then pairs while at least kScorePairRounds = 1
// round remains, then single units (the last round stays balanced); a table of at least
// kScoreLongRounds rounds claims triples while at least four rounds remain and pairs to its end.
// The estimate rem counts every unit of the table from unit 0, so B 5 / 6 / 7 / 8 x 128K claim
// triples for their first 0 / 0.2 / 1.1 / 2.0 rounds, pairs until one round remains, then single
// units; every 4K call (one round) claims single units. The rule is a function of the unclaimed
// rounds rem / kGrid only (no B term), so every B's table runs the same last five rounds and
// differs only in the length of its first, triple period; every claim is one atomicAdd of disjoint
// units whatever its size, so values and liveness do not depend on it.
constexpr int kScoreReserveWaves = 5;
constexpr int kScoreLongRounds = 8;
// the start-of-unit claim-ahead post in tables of at least four rounds of the workers (B 5 x 128K:
// 4.3 rounds)
constexpr int kScoreStartPostRounds = 4;
static_assert(kScoreStartPostRounds >= 2, "a one-round call never posts a claim-ahead request");
// pairs while at least one round remains (every table)
constexpr int kScorePairRounds = 1;
static_assert(kScoreReserveWaves - 1 >= 2 && kScorePairRounds >= 1 &&
                  kScorePairRounds < kScoreReserveWaves - 1,
              "pairs end before the single-unit rounds, triples before the pairs");
// The units of the server lane's next claim (the sizes below, from the estimate r.rem).
__device__ __forceinline__ int score_claim_size(const BatchShape &s, const ScoreReserve &r) {
  const int lng = int(s.score_units >= kScoreLongRounds * kGrid);
  const int w = (kScoreReserveWaves - lng) * kGrid;
  // a long table (lng) claims pairs to its end, a shorter one pairs while at least kScorePairRounds
  // rounds remain, then single units
  return r.rem >= w ? policy::kScoreChunk : r.rem >= (kScorePairRounds - lng) * kGrid ? 2 : 1;
}
__device__ __forceinline__ int score_reserve_next(const ScoreArgs &a, const BatchShape &s,
                                                  ScoreReserve &r) {
  if (r.rv < r.rv_end)
    return r.rv++;
  const int base = 0; // every unit is claimed: the claim word counts every unit
  if (r.pre_n > 0) {  // the claim issued ahead (score_reserve_ahead)
    r.rv = base + r.pre_old;
    r.rv_end = r.rv + r.pre_n;
    r.pre_n = 0;
    r.rem = s.score_units - r.rv_end;
    return r.rv++;
  }
  // a triple while at least w units (w / kGrid rounds of the workers) remained unclaimed at the
  // server's last claim, a pair while at least kScorePairRounds rounds did, else one unit, so about
  // a shorter table's last round is claimed one unit at a time (a long table's in pairs); a table
  // of at least kScoreLongRounds rounds claims triples one round longer (w = 4 rounds instead of 5:
  // its claims are many, each a round trip of the server lane)
  const int n = score_claim_size(s, r);
  const int old = int(atomicAdd(a.claim, uint32_t(n)));
  r.rv = base + old;
  r.rv_end = r.rv + n;
  r.rem = s.score_units - r.rv_end;
  return r.rv++;
}
// After a response that handed out a unit, the server lane issues its next pair / single claim's
// atomicAdd at once (value read at the next request, score_reserve_next), when its reservation is
// used up, no such claim is pending and at least kScoreAheadClaimRounds rounds of units remained at
// its last claim; a triple is not claimed ahead. Each claim is one atomicAdd of disjoint units; the
// pre-claimed units are this CTA's and are served at its next requests (a response past the table's
// end ends the CTA's claims), so every unit is still claimed and served exactly once.
constexpr int kScoreAheadClaimRounds = 1;
__device__ __forceinline__ void score_reserve_ahead(const ScoreArgs &a, const BatchShape &s,
                                                    ScoreReserve &r) {
  if (r.rv < r.rv_end || r.pre_n > 0 || r.rem < kScoreAheadClaimRounds * kGrid)
    return;
  const int n = score_claim_size(s, r);
  if (n >= policy::kScoreChunk)
    return;
  r.pre_old = int(atomicAdd(a.claim, uint32_t(n)));
  r.pre_n = n;
}
// The server lane's first claim issued at its start (indexer_batch_body.cuh score_ahead_server, a
// call of several SCORE rounds, every CTA but kTopkDryCta), before the CTA's first request: one
// unit on the call's SCORE claim word (one atomicAdd), its value read at the first serve as a claim
// issued ahead (pre_old / pre_n), so the first serve does not wait for the claim's round trip (at
// the SCORE start every CTA's first claim hits the one claim word together). The CTA's first real
// SCORE step posts a claim-ahead request and takes the server's answer (indexer_batch_body.cuh
// index_tail; a dry unit posts none), so the pre-claimed unit is served at its first request before
// any response can end its claims (a pre-claimed unit past the table's end is answered as the end).
// kTopkDryCta is excluded: the early-TOPK CTA posts no request (no_ahead) before its claims end.
// The start claim takes one unit: a PROJ CTA whose QKFIN item delays its first SCORE step then
// holds no second unit of the table's head, so the LPT-first request's units spread over about one
// unit per CTA and that request completes after about one round, and the early TOPK unit
// (kTopkDryCta), which waits for that request, brings the compact select's code into the L2 well
// before the call's tail; the server's later claims keep score_claim_size's sizes
__device__ __forceinline__ void score_reserve_first(const ScoreArgs &a, ScoreReserve &r) {
  if (r.rv < r.rv_end || r.pre_n > 0 || r.rem <= 0)
    return;
  r.pre_old = int(atomicAdd(a.claim, 1u));
  r.pre_n = 1;
}
// Returns the served unit's ticket-ring word (unit << 4 | request; a served unit is at least kGrid,
// so the word is not 0), 0 for the end of the CTA's claims.
__device__ __forceinline__ uint32_t score_ahead_serve(const ScoreArgs &a, const BatchShape &s,
                                                      const ScoreCta &c, uint32_t seq, int buf,
                                                      ScoreReserve &rsv, uint64_t &q_seen,
                                                      bool bt_global = false) {
  const int v = score_reserve_next(a, s, rsv);
  uint32_t val = 0xffffffffu;
  if (v < s.score_units) {
    const ScoreUnit sv = score_unit_decode(s, v);
    const int nb = buf ^ 1;
    const bool fresh = score_fresh(s, sv);
    // an inert fresh unit (score_fresh_inert) is issued like any other unit, with stand-in rows for
    // its fresh block (score_issue_stand_in): no K-stamp test
    const bool inert = fresh && score_fresh_inert(a, s.past[sv.request]);
    // the fresh unit (it holds the block this step completes, stored by the K head's QKFIN item) is
    // issued here as well once that item has published: the request's K stamp at the call's epoch
    // (a relaxed load, then fence.acquire.gpu: this lane's own acquire), then
    // fence.proxy.async.global before its copies (below); else the response alone and the consumers
    // copy its rows behind their own K-stamp acquire
    bool load = !fresh || inert;
    if (fresh && !inert && m3idx::ld_relaxed_gpu(a.stamp_k + sv.request) == a.epoch) {
      m3idx::fence_acquire_gpu();
      load = true;
    }
    bool qload = false;
    if (load) {
      // the unit's Q image as well, into the A image of its buffer, when the request's Q image is
      // complete: seen now (its sixteen heads' arrivals or stamp_q = epoch: relaxed loads, then
      // fence.acquire.gpu) or seen earlier by this lane (it stays complete for the rest of the
      // call); the consumers then neither wait for it nor copy it at the unit's start
      const int qb = sv.request;
      if (((q_seen >> qb) & 1ull) != 0ull) {
        qload = true;
      } else {
        const uint32_t tk = m3idx::ld_relaxed_gpu(a.ticket_q + qb);
        const uint32_t st = m3idx::ld_relaxed_gpu(a.stamp_q + qb);
        if (tk == uint32_t(kIdxHeads) || st == a.epoch) {
          m3idx::fence_acquire_gpu();
          q_seen |= 1ull << qb;
          qload = true;
        }
      }
      m3idx::mbar_expect_tx(load_bar_of(c, nb), uint32_t(sv.key_end - sv.key_begin) * 72u +
                                                    (qload ? kQImageBytes : 0u));
      // the response (unit word, value, then the sequence with a release) right behind the
      // expect_tx, before the block-table read and the copies: the buffer's phase completes only
      // once consumer thread 0's arrival and every expected byte are in, whichever comes first
      val = uint32_t(v) | (uint32_t(nb) << 28) | (uint32_t(1) << 29) |
            (uint32_t(qload ? 1 : 0) << 30);
      m3idx::sts_u32(c.ahead_s + 12u, unit_pack(sv));
      m3idx::sts_u32(c.ahead_s + 8u, val);
      // this lane's generic reads of the shared block-table rows (kBtOff .., earlier responses'
      // unit decodes) precede the async-proxy writes that later reuse those bytes (TOPK's fine-row
      // staging): the lane's own fence.proxy.async.shared::cta before each response's release (here
      // and below)
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      st_release_cta_s(c.ahead_s + 4u, seq);
      const bool two = sv.key_end - sv.key_begin > kTileKeys - sv.key_begin % kTileKeys;
      // bt_global, the CTA's shared rows are not valid (a call without this lane's copies,
      // bt_copy_call, or a request posted after a TOPK unit wrote the region): the global entries
      // (plan constants); else the shared row this lane copied and waited for at its start
      const BtRow br = bt_row(a, s, sv.request);
      const bool cached = !bt_global && sv.request < kBtReqs && sv.page + (two ? 1 : 0) < br.ncap;
      int slot, slot2 = -1;
      if (cached) {
        const uint32_t e0 = c.base_s + kBtOff + uint32_t(sv.request) * kBtRowBytes +
                            4u * uint32_t(br.delta + sv.page);
        slot = int(m3idx::lds_u32(e0));
        if (two)
          slot2 = int(m3idx::lds_u32(e0 + 4u));
      } else {
        const int32_t *bt = br.src + br.delta;
        slot = __ldcg(bt + sv.page);
        if (two)
          slot2 = __ldcg(bt + sv.page + 1);
      }
      // the block's rows behind this lane's K-stamp acquire (generic -> async proxy; the K item's
      // writers fenced before their release, qkfin_item; this fence is kept in addition)
      if (fresh && !inert)
        asm volatile("fence.proxy.async.global;" ::: "memory");
      if (inert) { // every row but the fresh block's, and its stand-in rows
        const int fk = kRowsPerBlock * (s.past[sv.request] / kBlockTokens);
        score_issue_range(a, c, sv, nb, sv.key_begin, fk, slot, slot2);
        score_issue_range(a, c, sv, nb, fk + kRowsPerBlock, sv.key_end, slot, slot2);
        score_issue_stand_in(a, c, sv, nb, fk, slot, slot2);
      } else {
        score_issue_rows(a, s, c, sv, nb, slot, slot2);
      }
      if (qload) {
        asm volatile("fence.proxy.async.global;" ::: "memory");
        m3idx::bulk_g2s(c.base_s + a_off_of(nb), a.q_images + size_t(qb) * kQImageBytes,
                        kQImageBytes, load_bar_of(c, nb));
      }
      return (uint32_t(v) << 4) | uint32_t(sv.request);
    }
    val = uint32_t(v) |
          (uint32_t(nb) << 28); // a fresh unit, not inert, K stamp not set: nothing issued
    // the unit decoded once, here (off the consumers' critical path): its unit word
    m3idx::sts_u32(c.ahead_s + 12u, unit_pack(sv));
    m3idx::sts_u32(c.ahead_s + 8u, val);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); // the writer's fence (above)
    st_release_cta_s(c.ahead_s + 4u, seq);
    return (uint32_t(v) << 4) | uint32_t(sv.request);
  }
  m3idx::sts_u32(c.ahead_s + 8u, val);
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); // the writer's fence (above)
  st_release_cta_s(c.ahead_s + 4u, seq);
  return 0u;
}

// All 256 consumer threads: unit su (decoded once: unit_unpack of the step's unit word), its key
// rows in raw buffer buf (prefetched: issued by the ticket server lane, producer warp 0 lane 0,
// while it served the claim-ahead request posted during the CTA's previous unit; the unit may be of
// any request; qpre: the server copied the request's Q image into the buffer's A image as well,
// behind its own acquire). Its ticket arrival is posted by the caller.
// dry (the SCORE code warm-up of index_tail; never prefetched, never a unit holding this step's
// block): the same instructions with the Q image's copy taken from the layer's weight pages
// (a.warm_q) without the Q wait, no claim-ahead request, and token rows that store and count no
// block (score_row): the unit's key rows (blocks of earlier calls) are copied and multiplied, no
// value reaches global memory; the caller invalidates the CTA's staged Q image and Q scales.
__device__ __forceinline__ void score_unit_pipe(const ScoreArgs &a, const BatchShape &s,
                                                ScoreCta &c, ScorePipe &pp, const ScoreUnit &su,
                                                int buf, bool prefetched, int tid,
                                                bool qpre = false, bool dry = false,
                                                bool arrived = false) {
  const int b = su.request, past = s.past[b];
  const int w = request_score_width(past, s.score_width);
  const int nrows = su.key_end - su.key_begin;
  // the unit's A image (the Q image of its buffer): issued by the ticket server with the unit's
  // rows (qpre), or already holding request b, or copied now
  const uint32_t a_off = a_off_of(buf);
  const bool new_req = !qpre && (buf != 0 ? c.a_req1 : c.cur_req) != b;
  // the requests' block-table rows are in shared memory from the server lane's start (bt_copy_rows,
  // its own copies and wait; c.bt_req = 1 in such a call, set by index_tail), so the CTA's first
  // SCORE unit does not load them; a request posted while the rows are not valid (bt_req -1: no
  // copies in this call, or a TOPK unit wrote the region) carries bt_global (score_ahead_post)
  // The claim-ahead request at the start of a prefetched unit: in a table of at least
  // kScoreStartPostRounds rounds of the workers (every 128K row: B 5 x 128K has 4.3 rounds) at the
  // start of every unit but a dry one, so also of a unit whose rows thread 0 copies itself (a unit
  // thread 0 claimed itself, a fresh unit, a unit claimed directly), which in a shorter table posts
  // at its MMA issue (AheadPost::issue); the CTA's second unit then does not wait for its rows.
  // When the previous 256-key unit of such a table took this unit's response at its MMA completion
  // (score_mid_take_post), it posted this unit's successor request then, and score_ahead_post
  // returns here (a request is pending). When it posts, the request's buffer buf ^ 1 is free: no
  // other request is pending (the take consumed the response), the buffer's last unit's rows were
  // staged and its MMAs (the readers of its A image) completed before that unit's closing barrier,
  // or it was never used (the CTA's first unit). The request carries bt_global when the CTA's
  // shared block-table rows are not valid (score_ahead_post tests c.bt_req).
  if (tid == 0 && !dry && (prefetched || s.score_units >= kScoreStartPostRounds * kGrid))
    score_ahead_post(c, pp, buf);
  // a unit copying its Q image now takes that copy on its own barrier (kQBarOff, phase loadsq, in
  // every call): the key rows are staged as they land, under the image's copy, then qwait (before
  // the staging barrier) waits for the image and stages the Q scales. CTA-uniform (take word,
  // staged request, shape). So also a 128K row's unit thread 0 claimed itself stages its keys under
  // its Q wait. Also a prefetched unit of buffer 0 that copies its Q image (new_req: a CTA's first
  // unit, whose rows the server lane issued during its QKFIN item, but not its image, incomplete
  // then): its rows' phase completes with thread 0's plain arrival, so the consumers stage the keys
  // while thread 0 waits for the image and copies it on the Q barrier. Also a dry unit (never
  // prefetched, its image from the weight pages without a Q wait), so the code a real unit runs
  // once its Q image is ready (the image's copy on the Q barrier, qwait, the Q scales' staging) is
  // in the L2 before the call's first real units, which all reach it together when the images
  // complete
  const bool split_q = new_req && buf == 0;
  if (tid == 0 && prefetched) {
    // the unit's key rows are in flight on its buffer's barrier (bytes expected, no arrival yet):
    // the arrival, with the Q image of a request the CTA does not hold staged (behind its stamp_q
    // acquire; the previous unit's MMA, the last reader of the A buffer, has completed)
    const uint32_t bar = load_bar_of(c, buf);
    if (new_req && !split_q) {
      q_ready_wait(a, b);
      asm volatile("fence.proxy.async.global;" ::: "memory");
      m3idx::mbar_arrive_expect_tx(bar, kQImageBytes);
      m3idx::bulk_g2s(c.base_s + a_off, a.q_images + size_t(b) * kQImageBytes, kQImageBytes, bar);
    } else if (new_req) { // the rows' arrival first, then the image on the Q barrier
      m3idx::mbar_arrive(bar);
      q_ready_wait(a, b);
      asm volatile("fence.proxy.async.global;" ::: "memory");
      const uint32_t qbar = c.base_s + kQBarOff;
      m3idx::mbar_arrive_expect_tx(qbar, kQImageBytes);
      m3idx::bulk_g2s(c.base_s + a_off, a.q_images + size_t(b) * kQImageBytes, kQImageBytes, qbar);
    } else if (!arrived) { // else thread 0 arrived during the previous unit
      m3idx::mbar_arrive(bar);
    }
  }
  if (tid == 0 && !prefetched) {
    // the block this step completes (stored by the K head's QKFIN item): the only key rows of the
    // pool this call writes
    const bool fresh = score_fresh(s, su);
    // an inert fresh unit's rows (stand-in rows for its fresh block) are issued at once like a
    // non-fresh unit's, without the K-stamp wait below
    const bool inert = fresh && score_fresh_inert(a, past);
    const uint32_t bar = load_bar_of(c, buf);
    m3idx::mbar_arrive_expect_tx(bar,
                                 uint32_t(nrows) * 72u + (new_req && !split_q ? kQImageBytes : 0u));
    // key rows no store of this call touches: copied at once, under the wait for the Q image
    int slot = -1, slot2 = -1, fk = 0;
    if (!fresh) {
      score_issue_rows(a, s, c, su, buf);
    } else {
      // the unit's block-table entries, then every row but the fresh block's four (no store of this
      // call touches them) at once, under the wait for the Q image, and an inert unit's stand-in
      // rows
      const int32_t *bt = a.block_tables + size_t(s.rid[b]) * a.table_pitch;
      slot = __ldcg(bt + su.page);
      if (su.key_end - su.key_begin > kTileKeys - su.key_begin % kTileKeys)
        slot2 = __ldcg(bt + su.page + 1);
      fk = kRowsPerBlock * (past / kBlockTokens);
      score_issue_range(a, c, su, buf, su.key_begin, fk, slot, slot2);
      score_issue_range(a, c, su, buf, fk + kRowsPerBlock, su.key_end, slot, slot2);
      if (inert)
        score_issue_stand_in(a, c, su, buf, fk, slot, slot2);
    }
    // the Q image of request b: acquired before its copy (a CTA that holds it staged acquired it
    // before that copy; the unit reads no other datum of the Q phase); copied as soon as it is
    // acquired (in the unit holding this step's block: before the wait for its K stamp). A dry unit
    // copies the same number of bytes of the layer's weight pages instead, unawaited.
    if (new_req) {
      if (!dry)
        q_ready_wait(a, b);
      asm volatile("fence.proxy.async.global;" ::: "memory");
      // a split unit's image on the Q-image barrier (armed here: its arrival with the image's
      // bytes)
      const uint32_t qbar = split_q ? c.base_s + kQBarOff : bar;
      if (split_q)
        m3idx::mbar_arrive_expect_tx(qbar, kQImageBytes);
      m3idx::bulk_g2s(c.base_s + a_off, dry ? a.warm_q : a.q_images + size_t(b) * kQImageBytes,
                      kQImageBytes, qbar);
    }
    if (fresh && !inert) {
      // the fresh block's four rows behind the K stamp's acquire: relaxed polls, then one
      // fence.acquire.gpu (as q_ready_wait); no back-off between the polls
      while (m3idx::ld_relaxed_gpu(a.stamp_k + b) != a.epoch) {
      }
      m3idx::fence_acquire_gpu();
      asm volatile("fence.proxy.async.global;" ::: "memory");
      score_issue_range(a, c, su, buf, fk, fk + kRowsPerBlock, slot, slot2);
    }
  }
  m3idx::mbar_wait(load_bar_of(c, buf), (buf != 0 ? c.loads1 : c.loads) & 1u);
  if (buf != 0)
    ++c.loads1;
  else
    ++c.loads;
  // the Q scales into tensor memory when they are another request's (retired with the key scales at
  // the end of the unit's stage_keys, which every path below runs first); a split unit's after its
  // key staging (qwait below)
  if (c.tq_req != b && !split_q) {
    stage_q_scales<false>(c, tid, a_off);
    c.tq_req = b;
  }
  struct QWaitSplit {
    ScoreCta &c;
    int b, tid;
    uint32_t a_off;
    bool on;
    // every consumer waits for the image on the Q-image barrier, then stages the Q scales (retired
    // by tcgen05.wait::st and fenced ahead of the staging barrier: stage_q_scales<true>)
    __device__ __forceinline__ void operator()() const {
      if (!on)
        return;
      m3idx::mbar_wait(c.base_s + kQBarOff, c.loadsq & 1u);
      ++c.loadsq;
      stage_q_scales<true>(c, tid, a_off);
      c.tq_req = b;
    }
  } qw{c, b, tid, a_off, split_q};
  struct AheadPost {
    const ScoreCta &c;
    ScorePipe &pp;
    int buf;
    bool dry;      // a dry unit posts no claim-ahead request
    bool mid_post; // a non-dry unit of a table whose units post at their start
    // the MMA issue: the request of a unit that posted none at its start (score_ahead_post returns
    // at once when a request is pending); it carries bt_global when the CTA's shared block-table
    // rows are not valid (c.bt_req < 0, score_ahead_post)
    __device__ __forceinline__ void issue() {
      if (!dry)
        score_ahead_post(c, pp, buf);
    }
    __device__ __forceinline__ void mid() {
      if (mid_post)
        score_mid_take_post(c, pp);
    }
    __device__ __forceinline__ void finish() {
      if (!dry)
        score_early_take(c, pp); // the take after the readout (off: writes nothing)
    }
  } ah{c, pp, buf, dry, !dry && s.score_units >= kScoreStartPostRounds * kGrid};
  // no 32- or 64-key units (call_score_width's narrowest width is kScoreMinWidth = 128; a request
  // with a streaming token takes 128)
  static_assert(kScoreMinWidth == 128, "no 32- or 64-key SCORE units");
  // the 128-key arm first: only the instruction placement depends on the order (a record call's
  // one-round units, whose code runs cold once per SM, follow the unit's copies directly; the
  // placement is the CUDA 13.4 toolchain's layout of this order, a compiler change needs a
  // performance re-check)
  if (w != 256 && score_rec_call(s)) // a record call's units, key-major (CTA-uniform)
    unit_mma_readout_km128(a, s, c, b, su.key_begin, tid, raw_off_of(buf), ah, a_off, dry, qw);
  else if (w != 256)
    unit_mma_readout<128>(a, s, c, b, su.key_begin, tid, raw_off_of(buf), ah, a_off, dry, qw);
  else
    unit_mma_readout<256>(a, s, c, b, su.key_begin, tid, raw_off_of(buf), ah, a_off, dry, qw);
  if (buf != 0)
    c.a_req1 = b;
  else
    c.cur_req = b;
  // the unit's keys, counts and group maxima are stored before thread 0's ticket arrival
  m3idx::consumer_sync();
}

} // namespace score
} // namespace m3idxb
