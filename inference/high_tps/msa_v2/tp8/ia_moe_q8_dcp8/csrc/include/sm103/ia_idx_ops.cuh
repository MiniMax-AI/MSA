#pragma once
// DCP8 + TP8 index phases of a layer (the block selection of the next layer, computed one layer
// ahead).
//
// Sharding. Rank r projects index-Q heads {2 r, 2 r + 1} and a replicated copy of the index-K head
// (384 rows of kQkProj, 24 items of 16 rows, whole-K folds per row, so every row is bit-identical
// to the single-rank code). Its two NVFP4 Q rows per token go to every rank as epoch-tagged 16-B
// records (six per row, arena::kQ8 inbox, bank epoch & 1); every rank assembles the complete Q
// image from the records, scores the 16-token blocks it owns (block b lives on rank b % 8 at local
// slot j = b / 8; the compact index cache holds only those slots), selects its needed_t best
// non-forced local blocks by radix select, publishes them as (key, id) candidate records to all
// ranks and merges the eight candidate lists with the same deterministic rule everywhere: the first
// needed_t of the union in (key descending, id ascending), which is the tie rule of the single-rank
// selection, so every rank obtains the same set. Output per token: arena::kSelRec (per-rank counts
// and this rank's ascending local slots).
//
// CTA roles (grid of 148): NORM of the index input image on CTAs 0..63 (tok = cta & 7, slice = cta
// >> 3), the index queue on CTAs 136..147 (CTA 136 + c: PROJ items 2 c, 2 c + 1; QKFIN of a head by
// its last-arriving CTA), SCORE on CTAs 112..147 (the queue CTAs after their projection, CTAs
// 112..135 once their attention work is done: every CTA claims tiles from a per-call counter until
// none is left), TOPK of token t on CTAs 132 + t (the lower half of the token's local slots) and
// 140 + t (the upper half, the merge of the halves, the candidate exchange and merge).
#include "fused.cuh"
#include "ia_layer_numerics_cidx.cuh"
#include "ia_m3_mma.cuh"
#include "ia_m3_proj.cuh"
#include "ia_m3_quant.cuh"
#include "ia_m3_ring.cuh"

namespace m3ia {
namespace idx {

// ---- geometry -----------------------------------------------------------------------------------
constexpr int kIdxCta0 = 136;              // index queue CTAs 136..147
constexpr int kIdxCtas = kGrid - kIdxCta0; // 12
// The attention OPROJ helpers (CTAs kOprojCtas .. kIdxCta0 - 1) join the SCORE once their attention
// work is done, and the last eight of them run the TOPK lower halves; without them the queue CTAs
// score alone and no token is split.
constexpr bool kScoreHelpers = true;
constexpr int kScoreCta0 = kScoreHelpers ? kOprojCtas : kIdxCta0; // SCORE CTAs kScoreCta0..147
constexpr int kScoreCtas = kGrid - kScoreCta0;                    // 36 (12 without the helpers)
constexpr int kTopkCta0 = 140; // TOPK upper half, merge, exchange of token t on CTA kTopkCta0 + t
constexpr int kTopkHalfCta0 = kTopkCta0 - kQ; // TOPK lower half of token t on CTA kTopkHalfCta0 + t
static_assert(kTopkCta0 >= kIdxCta0 && kTopkCta0 + kQ == kGrid,
              "TOPK CTAs are the last eight index queue CTAs");
static_assert(
    !kScoreHelpers || (kScoreCta0 <= kTopkHalfCta0 && kScoreCtas == 36),
    "with the helpers every TOPK CTA is a SCORE CTA: the index queue plus the 24 OPROJ helpers");
constexpr int kKHead = kIdxHeadsPerRank;         // local head index of the replicated index-K head
constexpr int kProjHeads = kIdxHeadsPerRank + 1; // two Q heads + the K head
constexpr int kProjCols = kProjHeads * kIdxDim;  // 384: row width of this rank's kQkProj
constexpr int kProjItems = kProjCols / kIdxProjRowsPerCta;      // 24 items of 16 rows
constexpr int kProjItemsPerCta = kProjItems / kIdxCtas;         // 2
constexpr int kProjItemsPerHead = kIdxDim / kIdxProjRowsPerCta; // 8 arrivals per head line
static_assert(kProjItemsPerCta * kIdxCtas == kProjItems &&
                  kProjItemsPerHead * kProjHeads == kProjItems,
              "the index queue takes two items per CTA, eight items per head");
static_assert(kIdxHeadsPerRank * kWorld == kIdxHeads,
              "the Q heads are sharded over the eight ranks");
static_assert(size_t(kQ) * kProjCols * 2 <= arena::kQ8 - arena::kQkProj &&
                  kProjCols * 2 == arena::kQkProjTok,
              "this rank's kQkProj rows fit");

constexpr int kIdxRingSlots = 8;
constexpr uint32_t kIdxRingSlotBytes = kIdxProjPageBytes;
static_assert(kIdxRingSlots * kIdxRingSlotBytes <= kRingBytes,
              "idx ring fits the shared ring region");

struct RingI {
  uint32_t ring_s, full_s, empty_s;
};
__device__ __forceinline__ void ring_init_barriers_idx(uint64_t *bars) {
  const int lane = int(threadIdx.x) - (kConsumerThreads + 32);
  if (lane >= 0 && lane < kIdxRingSlots) {
    mbar_init(smem_u32(bars + lane), kProducerWarps);
    mbar_init(smem_u32(bars + kIdxRingSlots + lane), kConsumerThreads);
    mbar_fence_init();
  }
}
__device__ __forceinline__ RingI make_ring_idx(uint8_t *ring, uint64_t *bars) {
  return RingI{smem_u32(ring), smem_u32(bars), smem_u32(bars + kIdxRingSlots)};
}
struct ConsumerI {
  RingI ring;
  uint32_t item;
  __device__ __forceinline__ uint32_t acquire() const {
    const uint32_t slot = item & (kIdxRingSlots - 1);
    mbar_wait(ring.full_s + slot * 8, (item >> 3) & 1u);
    return ring.ring_s + slot * kIdxRingSlotBytes;
  }
  __device__ __forceinline__ void release(int) {
    const uint32_t slot = item & (kIdxRingSlots - 1);
    __syncwarp();
    mbar_arrive(ring.empty_s + slot * 8);
    ++item;
  }
  __device__ __forceinline__ void skip_release() { ++item; }

  __device__ __forceinline__ uint32_t acquire_item(uint32_t it) const {
    const uint32_t slot = it & (kIdxRingSlots - 1);
    mbar_wait(ring.full_s + slot * 8, (it >> 3) & 1u);
    return ring.ring_s + slot * kIdxRingSlotBytes;
  }
  __device__ __forceinline__ void release_item(uint32_t it, int) const {
    const uint32_t slot = it & (kIdxRingSlots - 1);
    __syncwarp();
    mbar_arrive(ring.empty_s + slot * 8);
  }
};
struct ProducerI {
  RingI ring;
  uint32_t item;
  int ptid;
  uint64_t policy;
  __device__ __forceinline__ void wait_empty() const {
    const uint32_t slot = item & (kIdxRingSlots - 1);
    mbar_wait(ring.empty_s + slot * 8, ((item >> 3) & 1u) ^ 1u);
  }
  // The consumers have released ring item j (j < item).
  __device__ __forceinline__ void wait_released(uint32_t j) const {
    mbar_wait(ring.empty_s + (j & (kIdxRingSlots - 1)) * 8, (j >> 3) & 1u);
  }
  __device__ __forceinline__ void page(const void *src, uint32_t bytes) {
    wait_empty();
    const uint32_t slot = item & (kIdxRingSlots - 1);
    const uint32_t full = ring.full_s + slot * 8;
    if (ptid == 0) {
      mbar_arrive_expect_tx(full, bytes);
      bulk_g2s_hint(ring.ring_s + slot * kIdxRingSlotBytes, src, bytes, full, policy);
    } else if ((ptid & 31) == 0) {
      mbar_arrive(full);
    }
    ++item;
  }
  __device__ __forceinline__ void gather_end() { ++item; }
};
__device__ __forceinline__ ProducerI make_producer_idx(const RingI &ring) {
  ProducerI p;
  p.ring = ring;
  p.item = 0;
  p.ptid = int(threadIdx.x) - kConsumerThreads;
  p.policy = l2_evict_first();
  return p;
}
constexpr int kTileKeys = 128;
constexpr int kMaxBlocks = kIdxInlineScoreBlocks; // local key row: 16384 slots = 2M tokens
constexpr unsigned kFull = 0xffffffffu;

// Scorer operand images (tcgen05.mma kind::mxf4nvf4, K-major, no swizzle): a 128-row x 128-dim
// NVFP4 operand is stored as [K32 chunk 4][row 128][16 B] (chunk kc of row n at kc * kOpLbo +
// (n >> 3) * kOpSbo + (n & 7) * 16: 8-row core matrices of 16 B, LBO = the chunk stride, SBO = the
// 8-row stride) followed by its group-16 UE4M3 scales [row 128][8 B]. arena::kQ8 holds the index-Q
// image in this form (written by the QKFIN of all eight ranks, staged by SCORE with one bulk copy);
// every B tile is rearranged into it from the raw centroid rows.
constexpr uint32_t kOpLbo = kTileKeys * 16;
constexpr uint32_t kOpSbo = 128;
constexpr uint32_t kOpCodeBytes = kTileKeys * 64;
constexpr uint32_t kQImgScaleOff = kOpCodeBytes;
constexpr uint32_t kQImgBytes = kOpCodeBytes + kTileKeys * 8;
static_assert(kIdxHeads * kQ == kTileKeys, "the index-Q image has one row per (token, head)");
// Q row records: row m (72 B: 64 B of codes, 8 B of scales) travels as six 16-B records {12 B
// payload, epoch} into the inbox of every rank. The inbox alternates between two banks by call
// parity: a rank's QKFIN of the next call may store its rows before a slower rank's SCORE of this
// call has read the image; since every rank reads the complete image in every call
// (consumer_score), no rank can lead another by two calls.
constexpr int kQRowRecs = 9 * 8 / 12; // 6
constexpr uint32_t kQInboxBytes = uint32_t(kTileKeys) * kQRowRecs * 16;
static_assert(kQRowRecs * 12 == 64 + 8, "six 12-B payloads carry one 72-B Q row");
// The compile-time instance serves request slot 0 (arena::qrec_off places every request slot's two
// banks).
__host__ __device__ constexpr size_t qrec_off(uint32_t epoch, int m, int r) {
  return arena::qrec_off(0, epoch, m, r);
}
static_assert(2 * size_t(kQInboxBytes) == arena::kQ8ReqBytes &&
                  qrec_off(1u, 0, 0) - qrec_off(0u, 0, 0) == kQInboxBytes &&
                  qrec_off(0u, 1, 0) - qrec_off(0u, 0, 0) == kQRowRecs * 16,
              "two Q record inbox banks of 128 rows per request slot");

constexpr uint32_t kTileScaleOff = kTileKeys * 64;
constexpr uint32_t kTileItemBytes = kTileScaleOff + kTileKeys * 8;
static_assert(kTileItemBytes <= kIdxRingSlotBytes, "tile item fits a ring slot");

constexpr uint32_t kQRowStageOff = 0; // QKFIN: [8 warps][80 B] assembled Q rows
                                      // (the PROJ activation image is dead)
constexpr uint32_t kTmemAddrOff = 2048;
constexpr uint32_t kMmaBarOff = 2056;
constexpr uint32_t kAStage0 = 3072;
constexpr uint32_t kBTileBytes = kOpCodeBytes;
constexpr uint32_t kScoreOperandBytes = kQImgBytes + 2 * kBTileBytes;

constexpr uint32_t kProjGuardOff = 63616;
constexpr uint32_t kKeysOff = 0;
constexpr uint32_t kHistOff = kKeysOff + kMaxBlocks * 4;
constexpr uint32_t kWHistOff = kHistOff + 256 * 4;
constexpr uint32_t kIdsOff = kWHistOff + kConsumerWarps * 256 * 4;
constexpr uint32_t kMiscOff = kIdsOff + kTopK * 4;
constexpr uint32_t kScratchEnd = kMiscOff + 128;
static_assert(kScratchEnd <= kOpScratchBytes &&
                  kAStage0 + 1024 + kScoreOperandBytes <= kOpScratchBytes,
              "indexer scratch fits");
static_assert(kQRowStageOff + kConsumerWarps * 80 <= kTmemAddrOff,
              "Q row stage below the SCORE control words");

// ---- block arithmetic (global block ids b, this rank's local slots j = b / 8) -------------------
constexpr int kRowsPerBlock = kIdxCentroids;
// Blocks owned by rank r among the global blocks [0, x).
__host__ __device__ __forceinline__ int blocks_below(int x, int r) {
  return x > r ? (x - r + 7) >> 3 : 0;
}
// Blocks with a row visible to some token of the call (ids 0 .. nblocks - 1).
__host__ __device__ __forceinline__ int nblocks_of(int past) {
  return (past + kQ + kBlockTokens - 1) / kBlockTokens;
}
// Blocks whose compressed rows exist once this call's compression has run / existed at entry.
__host__ __device__ __forceinline__ int data_blocks_of(int past) {
  return (past + kQ - 1) / kBlockTokens;
}
__host__ __device__ __forceinline__ int ready_blocks_of(int past) { return past / kBlockTokens; }
__host__ __device__ __forceinline__ int data_rows_of(int past) {
  return kRowsPerBlock * data_blocks_of(past);
}
__host__ __device__ __forceinline__ int ready_rows_of(int past) {
  return kRowsPerBlock * ready_blocks_of(past);
}
__host__ __device__ __forceinline__ int nblocks_local(int past, int rank) {
  return blocks_below(nblocks_of(past), rank);
}
__host__ __device__ __forceinline__ int ntiles_local(int past, int rank) {
  return (kRowsPerBlock * nblocks_local(past, rank) + kTileKeys - 1) / kTileKeys;
}

struct ForcePlan {
  int nb, ne;
  int forced;
  int rank; // needed_t = 128 - forced
};
// Forced window [0, nb) u [ne, count) of a token with count visible blocks (fb >= 0, fe >= 1, fb +
// fe <= 128, so the forced blocks never exceed the selection).
__device__ __forceinline__ ForcePlan force_plan(int count, int fb, int fe) {
  ForcePlan p;
  p.nb = min(max(fb, 0), count);
  p.ne = max(count - max(fe, 0), 0);
  if (p.ne < p.nb)
    p.ne = p.nb;
  p.forced = count - (p.ne - p.nb);
  p.rank = max(kTopK - p.forced, 0);
  return p;
}
__device__ __forceinline__ bool forced_block(int b, const ForcePlan &p) {
  return b < p.nb || b >= p.ne;
}
// Local slot j of rank r is a radix member (visible, not forced).
__device__ __forceinline__ bool member_local(int j, const ForcePlan &p, int rank) {
  return !forced_block(kWorld * j + rank, p);
}
// Forced blocks of the token owned by rank r.
__device__ __forceinline__ int forced_owned(const ForcePlan &p, int count, int r) {
  return blocks_below(p.nb, r) + (blocks_below(count, r) - blocks_below(p.ne, r));
}

// TOPK halves: the local slots [0, count) of a token with count >= kTopkSplitMinSlots are selected
// in two halves, [0, m) on CTA kTopkHalfCta0 + t and [m, count) on CTA kTopkCta0 + t (m a multiple
// of four slots, so both key rows are 16-B aligned); below the threshold the upper-half CTA takes
// every slot (m = 0). SCORE counts every key into the coarse / compact fine histogram of its
// (token, half), so each half runs the radix select on its own rows.
constexpr int kTopkHalves = arena::kTopkHalves;
constexpr int kTopkSplitMinSlots = kScoreHelpers ? 4096 : 0x7fffffff;
__host__ __device__ __forceinline__ int topk_split_point(int count) {
  return count >= kTopkSplitMinSlots ? (count >> 1) & ~3 : 0;
}
// Radix members (visible, non-forced slots) of a token among the local slots [lo, hi): the member
// slots are the contiguous range [blocks_below(nb, rank), blocks_below(ne, rank)).
__device__ __forceinline__ int members_in(const ForcePlan &p, int rank, int lo, int hi) {
  const int a = max(lo, blocks_below(p.nb, rank)), b = min(hi, blocks_below(p.ne, rank));
  return max(b - a, 0);
}

constexpr size_t kHistArenaOff = arena::kIdxCoarseHist; // coarse rows [token][half][256] u32
__host__ __device__ constexpr size_t coarse_hist_off(int t, int half) {
  return kHistArenaOff + size_t(t * kTopkHalves + half) * 256u * 4u;
}

constexpr int kFineCompactBins = 2048;
constexpr uint32_t kFineCompactMask = uint32_t(kFineCompactBins - 1);
constexpr uint32_t kFineCompactTokBytes = uint32_t(kFineCompactBins) * 4u;
__host__ __device__ constexpr size_t fine_hist_off(int t, int half) {
  return arena::kIdxFineHist + size_t(t * kTopkHalves + half) * kFineCompactTokBytes;
}
static_assert(fine_hist_off(1, 0) - fine_hist_off(0, 0) == arena::kIdxFineHistTok &&
                  coarse_hist_off(1, 0) - coarse_hist_off(0, 0) == arena::kIdxCoarseHistTok &&
                  fine_hist_off(kQ, 0) <= arena::kIdxScores &&
                  coarse_hist_off(kQ, 0) <= arena::kIdxFineHist,
              "the per-half histograms are the token-major rows of their arena regions");

constexpr uint32_t kFineStageOff = 76u * 1024u;
static_assert(kFineStageOff >= kScratchEnd && kFineStageOff % 1024u == 0u &&
                  kFineStageOff + kFineCompactTokBytes <= kOpScratchBytes,
              "compact fine stage fits the retired SCORE scratch above the TOPK words");

// SCORE: the private coarse rows [token 8][half 2][256 bins] (TOPK, which follows SCORE on a CTA,
// reuses the range).
constexpr uint32_t kScoreCoarseHistOff = 76 * 1024;
constexpr uint32_t kScoreCoarseHistBytes = kQ * kTopkHalves * 256 * 4;
static_assert(kAStage0 + 1024 + kScoreOperandBytes <= kScoreCoarseHistOff,
              "SCORE coarse histogram lies above the aligned A/B operand buffers");
static_assert(kScoreCoarseHistOff + kScoreCoarseHistBytes <= kOpScratchBytes,
              "SCORE coarse histogram fits the op scratch carve-out");

__device__ __forceinline__ void red_shared_add(uint32_t addr, uint32_t v) {
  asm volatile("red.shared.add.u32 [%0], %1;" ::"r"(addr), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t f32_desc_key(float v) {
  uint32_t b = __float_as_uint(v);
  if (b == 0x80000000u)
    b = 0u;
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// max of three f32 (sm_100+ three-input max.f32: one FMNMX3). Every SCORE maximum is a max over
// finite values, which is exact and order-free up to the sign of a zero maximum; f32_desc_key maps
// -0 and +0 to the same key.
__device__ __forceinline__ float fmax3f(float a, float b, float c) {
  float r;
  asm("max.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
  return r;
}
// max of the 16 head columns of one token (7 three-input and 1 two-input maxima instead of 15
// two-input ones)
__device__ __forceinline__ float fmax16f(const float (&v)[16]) {
  const float a0 = fmax3f(v[0], v[1], v[2]), a1 = fmax3f(v[3], v[4], v[5]),
              a2 = fmax3f(v[6], v[7], v[8]);
  const float a3 = fmax3f(v[9], v[10], v[11]), a4 = fmax3f(v[12], v[13], v[14]);
  return fmaxf(fmax3f(a0, a1, a2), fmax3f(a3, a4, v[15]));
}
__device__ __forceinline__ void fence_proxy_async_global() {
  asm volatile("fence.proxy.async.global;" ::: "memory");
}

// Zero this call's compact fine rows and coarse rows (the 12 index queue CTAs' producers partition
// the words) and, on queue CTA 0, the SCORE tile claim word and the scored-tile count, then arrive
// on kCntHistReady (12 per call): a SCORE CTA that has seen the twelve arrivals (acquire) sees the
// zeroed rows and words.
__device__ __forceinline__ void score_clear_hist_producer(uint8_t *arena, int c, int ptid) {
  uint4 *fine = reinterpret_cast<uint4 *>(arena + arena::kIdxFineHist);
  constexpr int kFineVec = kQ * kTopkHalves * kFineCompactBins / 4;
  constexpr int kCoarseVec = kQ * kTopkHalves * 256 / 4;
  constexpr int kStride = kIdxCtas * kProducerThreads;
#pragma unroll 1
  for (int j = c * kProducerThreads + ptid; j < kFineVec; j += kStride)
    fine[j] = make_uint4(0u, 0u, 0u, 0u);
  uint4 *coarse = reinterpret_cast<uint4 *>(arena + kHistArenaOff);
#pragma unroll 1
  for (int j = c * kProducerThreads + ptid; j < kCoarseVec; j += kStride)
    coarse[j] = make_uint4(0u, 0u, 0u, 0u);
  if (c == 0 && ptid == 0) {
    st_relaxed_gpu(Counter::at(arena, kCntScoreTile).word, 0u);
    st_relaxed_gpu(Counter::at(arena, kCntScoreDone).word, 0u);
  }
  producer_sync();
  if (ptid == 0)
    red_release_gpu_add(Counter::at(arena, kCntHistReady).word, 1u);
}

// One SCORE tile claim of the call (the producer of a SCORE CTA, after the histogram clear is
// visible): the first of the chunk claimed tiles, those below the rank's local tile count are the
// CTA's. Claims are same-address atomics from every SCORE CTA and serialize at the L2, so a CTA
// claims kScoreClaimChunk tiles at a time while more than one such chunk per CTA remains, and
// single tiles near the end (an even finish).
constexpr int kScoreClaimChunk = 3;
__device__ __forceinline__ int score_claim_chunk(int claimed, int ntiles) {
  return claimed + kScoreClaimChunk * kScoreCtas <= ntiles ? kScoreClaimChunk : 1;
}
// Items a CTA claims ahead of its consumers: enough to cover the claim and copy latencies, few
// enough that the CTAs that join the SCORE first do not hold the tiles the later ones could score
// sooner.
constexpr uint32_t kScoreClaimLead = 6;
static_assert(kScoreClaimLead <= kIdxRingSlots, "the claim lead fits the ring");
__device__ __forceinline__ int score_claim_tiles(uint8_t *arena, int chunk) {
  return int(atomicAdd(Counter::at(arena, kCntScoreTile).word, uint32_t(chunk)));
}

// =================================================================================================
// tcgen05 (SM100/SM103 5th-gen tensor core) primitives for the scorer: per tile one block-scaled
// 128 x N x 128 GEMM (kind::mxf4nvf4, two K = 64 instructions), A = the NVFP4 index-Q image (row
// m = t*16+h), B = the NVFP4 centroid tile (row n = key), both K-major without swizzle in smem, the
// UE4M3 group-16 scales of both in TMEM, D f32 in TMEM. The tensor core multiplies the decoded
// E2M1 codes and their scales exactly and accumulates in FP32.
// =================================================================================================
// Shared-memory descriptor: K-major, no swizzle: 8-row x 16-B core matrices, LBO = the byte stride
// of K-adjacent core matrices, SBO = the byte stride of 8-row groups (both encoded >> 4); bit 46 =
// descriptor version 1. A K = 64 step advances the start-address field by 2 * kOpLbo >> 4.
__device__ __forceinline__ uint64_t smem_desc_kmajor(uint32_t addr) {
  return uint64_t((addr & 0x3FFFFu) >> 4) | (uint64_t(kOpLbo >> 4) << 16) |
         (uint64_t(kOpSbo >> 4) << 32) | (uint64_t(1) << 46);
}
constexpr uint32_t kDescKStep = (2u * kOpLbo) >> 4;
// TMEM columns of a SCORE CTA (one 512-column allocation): two 128-column f32 D round buffers
// (round r in buffer r & 1), the index-Q scales (K step s, rows 32 c .. 32 c + 31 at column 4 s +
// c, written once per call) and two round buffers of tile scales (the same 4-column step slots;
// a tile of N keys fills the first N / 32 columns of each slot).
constexpr uint32_t kTmemDStride = kTileKeys;
constexpr uint32_t kTmemSfaCol = 2 * kTmemDStride;
constexpr uint32_t kTmemSfStepCols = kTileKeys / 32;
constexpr uint32_t kTmemSfbCol = kTmemSfaCol + 2 * kTmemSfStepCols;
constexpr uint32_t kTmemSfbStride = 2 * kTmemSfStepCols;
static_assert(kTmemSfbCol + 2 * kTmemSfbStride <= 512,
              "SCORE TMEM: the D round buffers and the scale columns fit the allocation");
// Instruction descriptor kind::mxf4nvf4: A / B E2M1 (bits 7, 10), UE4M3 scales (bit 23 clear),
// scale-factor ids 0, K-major, N / 8 at bit 17, M = 128 (bit 27).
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
__device__ __forceinline__ void tcgen05_fence_after_sync() {
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}
__device__ __forceinline__ void tcgen05_fence_before_sync() {
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}
__device__ __forceinline__ void tmem_alloc_512(uint32_t dst_s) {
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(dst_s),
               "r"(512u)
               : "memory");
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
  tcgen05_fence_before_sync();
}
__device__ __forceinline__ void tmem_dealloc_512(uint32_t taddr) {
  asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(taddr), "r"(512u)
               : "memory");
}

__device__ __forceinline__ void tmem_ld16(uint32_t taddr, float (&r)[16]) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
               : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]), "=f"(r[4]), "=f"(r[5]), "=f"(r[6]),
                 "=f"(r[7]), "=f"(r[8]), "=f"(r[9]), "=f"(r[10]), "=f"(r[11]), "=f"(r[12]),
                 "=f"(r[13]), "=f"(r[14]), "=f"(r[15])
               : "r"(taddr));
}
__device__ __forceinline__ void tmem_ld_wait() {
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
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

// =================================================================================================
// NVFP4 group-16 codec of a BF16-valued row (index Q in qkfin_head, centroids in
// idx_compress_block): scale byte E4M3(RN(amax x RN(1/6))), E2M1 codes by exact midpoint
// comparison, codes 0 under a zero scale.
// =================================================================================================
// Exact E2M1 RN-even encoding of a BF16 value divided by a positive E4M3 scale.
// Each midpoint times scale has at most seven significant bits and is itself
// BF16-exact. A distinct BF16 value is separated by at least 2^-8 relative,
// so rounding the quotient to FP32 cannot change any comparison or tie.
// The input must already be BF16-valued (the roped index-Q row, the rounded centroid).
__device__ __forceinline__ uint32_t compact_code_bf16(float v, float scale) {
  const float m = fabsf(v);
  const uint32_t code = uint32_t(m > 0.25f * scale) + uint32_t(m >= 0.75f * scale) +
                        uint32_t(m > 1.25f * scale) + uint32_t(m >= 1.75f * scale) +
                        uint32_t(m > 2.5f * scale) + uint32_t(m >= 3.5f * scale) +
                        uint32_t(m > 5.0f * scale);
  return code | ((__float_as_uint(v) >> 28) & 8u);
}

__device__ __forceinline__ uint32_t compact_scale_bf16(float amax) {
  return e4m3_from_f32(__fmul_rn(amax, 0x1.555556p-3f));
}

struct QkfinPre {
  float gamma[4];
  float cos, sin;
  float eps;
};
// Per-lane constants of the QKFIN of local head h (token = warp): gamma dims lane + 32 i, the
// token's RoPE pair, eps.
__device__ __forceinline__ void qkfin_prefetch(const MegaArgs &args, int h, int lane, int warp,
                                               QkfinPre &pre) {
  const bool is_k = (h == kKHead);
  const __nv_bfloat16 *gamma = is_k ? args.k_gamma : args.q_gamma;
#pragma unroll
  for (int i = 0; i < 4; ++i)
    pre.gamma[i] = __bfloat162float(__ushort_as_bfloat16(
        __ldcg(reinterpret_cast<const unsigned short *>(gamma) + lane + 32 * i)));
  const int pos = int(__ldcg(reinterpret_cast<const long long *>(args.positions) + warp));
  pre.cos = __ldcg(args.rope + pos * kR + lane);
  pre.sin = __ldcg(args.rope + pos * kR + lane + 32);
  pre.eps = is_k ? args.idx_k_eps : args.idx_q_eps;
}
// QKFIN of local head h, token t = warp: per-head Gemma RMSNorm (torch's reduction order) and RoPE
// of the BF16 kQkProj row. Q head: the NVFP4 row (global scale 1, the codec of the centroid rows;
// dims 32 i .. 32 i + 31 are K32 chunk i) is assembled in the warp's smem stage (64 B of codes, 8 B
// of scales) and published as six epoch-tagged records to row m = 16 t + (2 rank + h) of every
// rank's Q inbox (bank epoch & 1). K head: the roped row goes to this rank's idx_tail ring
// (identical on every rank). The QKFIN stage of the warm pass (queue_consumer): above every PROJ
// region (activation image, fold planes) and below the end of the op scratch; the SCORE coarse rows
// reuse it only after the PROJ's fold barriers.
constexpr uint32_t kQkfinWarmStageOff = 86016;
__device__ __forceinline__ void qkfin_head(const MegaArgs &args, uint8_t *scratch, int h, int P,
                                           uint32_t epoch, int lane, int warp, const QkfinPre &pre,
                                           bool warm = false) {
  uint8_t *arena = args.peers[args.rank];
  const bool is_k = (h == kKHead);
  const int t = warp;
  const __nv_bfloat16 *row = reinterpret_cast<const __nv_bfloat16 *>(arena + arena::kQkProj) +
                             size_t(t) * kProjCols + h * kIdxDim;
  float v[4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    v[i] = __bfloat162float(row[lane + 32 * i]);

  static_assert(torch_reduce_bw(kQ * kIdxHeads, kIdxDim) == 32 &&
                    torch_reduce_bw(kQ, kIdxDim) == 32 &&
                    torch_reduce_bw(kQ * kIdxHeadsPerRank, kIdxDim) == 32,
                "idx norm layouts");
  const float rs = gemma_rs_mean(torch_mean_sq_warp<kIdxDim, 32>(ZSqBf16{row}, lane), pre.eps);
  float n[4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    n[i] = gemma_apply(v[i], rs, pre.gamma[i]);
  {
    float a, b;
    rope_pair(n[0], n[1], pre.cos, pre.sin, a, b);
    n[0] = a;
    n[1] = b;
  }

  if (!is_k) {
    const int m = t * kIdxHeads + kIdxHeadsPerRank * args.rank + h;
    uint8_t *stage = scratch + (warm ? kQkfinWarmStageOff : kQRowStageOff) + warp * 80;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float amax = fabsf(n[i]);
#pragma unroll
      for (int d = 8; d >= 1; d >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(kFull, amax, d, 16));
      const uint32_t sf = compact_scale_bf16(amax);
      const uint32_t code = sf == 0u ? 0u : compact_code_bf16(n[i], e4m3_to_f32(sf));
      const uint32_t odd_code = __shfl_xor_sync(kFull, code, 1, 16);
      if ((lane & 1) == 0)
        stage[16 * i + (lane >> 1)] = lnum_e2m1_pack(uint8_t(code), uint8_t(odd_code));
      if ((lane & 15) == 0)
        stage[64 + 2 * i + (lane >> 4)] = uint8_t(sf);
    }
    __syncwarp();
    if (lane < kQRowRecs) {
      const uint32_t s = smem_u32(stage) + 12u * uint32_t(lane);
      const uint32_t w0 = lds_u32(s), w1 = lds_u32(s + 4u), w2 = lds_u32(s + 8u);
      if (!warm) {
#pragma unroll
        for (int peer = 0; peer < kWorld; ++peer)
          st_rec(args.peers[peer] + qrec_off(epoch, m, lane), w0, w1, w2, epoch);
      }
    }
    return;
  }

  __nv_bfloat16 *trow = args.idx_tail + size_t(lnum_pool_ring_slot(P + t)) * kIdxDim;
#pragma unroll
  for (int i = 0; i < 4; ++i)
    trow[lane + 32 * i] = __ushort_as_bfloat16(f32_to_bf16_bits(n[i]));
}

// Compression of the block this call completes (softmax-pooled centroids of four 4-token windows,
// BF16 once, NVFP4 codec) from the 16 BF16 K rows of the idx_tail ring, into this rank's compact
// cache slot: only the block's owner writes (every rank holds the same ring rows). All 256 consumer
// threads enter (barrier inside).
__device__ __forceinline__ void idx_compress_block(const MegaArgs &args, int P, int lane,
                                                   int warp) {
  consumer_sync();
  if (!lnum_pool_completes_block(P, kQ))
    return;
  const int b = lnum_pool_completed_block(P);
  if (block_owner(b) != args.rank)
    return;
  if (warp >= LNUM_POOL_NC)
    return;
  const int r = warp;
  float k[LNUM_POOL_WT][4];
#pragma unroll
  for (int j = 0; j < LNUM_POOL_WT; ++j) {
    const __nv_bfloat16 *row =
        args.idx_tail +
        size_t(lnum_pool_ring_slot(kBlockTokens * b + LNUM_POOL_WT * r + j)) * kIdxDim;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      k[j][i] = __bfloat162float(row[lane + 32 * i]);
  }
  float u[4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    u[i] = __bfloat162float(args.idx_compress_query[lane + 32 * i]);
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
  for (int i = 0; i < 4; ++i) {
    c[i] = lnum_bf16_to_f32(
        lnum_pool_bf16(lnum_pool_centroid_dim(w, k[0][i], k[1][i], k[2][i], k[3][i])));
  }
  uint8_t *crow = args.idx_cache + (size_t(block_slot(b)) * LNUM_POOL_NC + r) * 64;
  uint8_t *srow = args.idx_cache_scales + (size_t(block_slot(b)) * LNUM_POOL_NC + r) * 8;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float amax = fabsf(c[i]);
#pragma unroll
    for (int d = 8; d >= 1; d >>= 1)
      amax = fmaxf(amax, __shfl_xor_sync(kFull, amax, d, 16));

    const uint8_t sf = uint8_t(compact_scale_bf16(amax));
    const float us = e4m3_to_f32(sf);
    const uint32_t code = sf == 0u ? 0u : compact_code_bf16(c[i], us);
    const uint32_t odd_code = __shfl_xor_sync(kFull, code, 1, 16);
    const int g = 2 * i + (lane >> 4);
    if ((lane & 1) == 0)
      crow[g * 8 + ((lane & 15) >> 1)] = lnum_e2m1_pack(uint8_t(code), uint8_t(odd_code));
    if ((lane & 15) == 0)
      srow[g] = sf;
  }
}

constexpr uint32_t kIdxActOff = 0;
constexpr uint32_t kIdxActStride = kH + 16;
constexpr uint32_t kIdxActScaleOff = kQ * kIdxActStride;
constexpr uint32_t kXqStageBarOff = kIdxActScaleOff + uint32_t(kG) * kQ;
constexpr uint32_t kXqStageBytes = uint32_t(kQ) * kH + uint32_t(kG) * kQ;
constexpr uint32_t kProjFoldOff = 59392;
constexpr uint32_t kProjLastOff =
    kProjFoldOff + uint32_t(kConsumerWarps) * kQ * kIdxProjRowsPerCta * 4;

constexpr uint32_t kProjGuardPlaneBytes = uint32_t(kConsumerWarps) * kQ * kIdxProjRowsPerCta * 4;
constexpr uint32_t kProjEbOff = kProjGuardOff;
constexpr uint32_t kProjCorrOff = kProjEbOff + kProjGuardPlaneBytes;
constexpr uint32_t kProjFlagOff = kProjCorrOff + kProjGuardPlaneBytes;
static_assert(kProjFlagOff + uint32_t(kQ) * kIdxProjRowsPerCta * 4 <= kOpScratchBytes,
              "all-token projection guard fits the op scratch");

__device__ __forceinline__ int idx_fold_offset(int warp, int tok, int row) {
  return ((warp * kQ + tok) * kIdxProjRowsPerCta + row) ^ ((tok & 6) << 2);
}
__device__ __forceinline__ void idx_store_partial(float *buf, int warp, int lane,
                                                  const float (&v)[4]) {
  static_assert(kQ == 8 && kIdxProjRowsPerCta == 16, "Q8 indexer fold geometry");
  const int i = warp * kQ * kIdxProjRowsPerCta + 40 * (lane & 3) + (lane >> 2);
  buf[i] = v[0];
  buf[i ^ 16] = v[1];
  buf[i ^ 8] = v[2];
  buf[i ^ 24] = v[3];
}

__device__ __forceinline__ void two_sum_acc(float &s, float &c, float p) {
  const float t = __fadd_rn(s, p);
  const bool sb = fabsf(s) >= fabsf(p);
  const float big = sb ? s : p, small = sb ? p : s;
  c = __fadd_rn(c, __fadd_rn(__fsub_rn(big, t), small));
  s = t;
}

struct ExactProjectionSum {
  static constexpr int kLimbs = 18;
  uint32_t words[kLimbs];
  __device__ __forceinline__ void clear() {
#pragma unroll
    for (int i = 0; i < kLimbs; ++i)
      words[i] = 0u;
  }
  __device__ __forceinline__ void add_product(float x, float w) {
    const uint32_t xb = __float_as_uint(x), wb = __float_as_uint(w);
    const int xe = int((xb >> 23) & 255u), we = int((wb >> 23) & 255u);
    const uint32_t xm = (xb & 0x7fffffu) | (xe ? 0x800000u : 0u);
    const uint32_t wm = (wb & 0x7fffffu) | (we ? 0x800000u : 0u);
    const uint64_t product = uint64_t(xm) * uint64_t(wm);
    const int shift = (xe ? xe - 150 : -149) + (we ? we - 150 : -149) + 298;
    const int word = shift >> 5, off = shift & 31;
    const uint32_t lo = uint32_t(product), hi = uint32_t(product >> 32);
    const uint32_t p0 = lo << off;
    const uint32_t p1 = off ? (hi << off) | (lo >> (32 - off)) : hi;
    const uint32_t p2 = off ? hi >> (32 - off) : 0u;
    const bool negative = ((xb ^ wb) & 0x80000000u) != 0u;
    uint64_t carry = 0u;
#pragma unroll
    for (int i = 0; i < kLimbs; ++i) {
      const uint32_t part = i == word ? p0 : (i == word + 1 ? p1 : (i == word + 2 ? p2 : 0u));
      if (negative) {
        const uint64_t rhs = uint64_t(part) + carry;
        const uint32_t old = words[i];
        words[i] = old - uint32_t(rhs);
        carry = uint64_t(old) < rhs;
      } else {
        const uint64_t sum = uint64_t(words[i]) + part + carry;
        words[i] = uint32_t(sum);
        carry = sum >> 32;
      }
    }
  }
  __device__ __forceinline__ void warp_reduce() {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      uint64_t carry = 0u;
#pragma unroll
      for (int i = 0; i < kLimbs; ++i) {
        const uint32_t other = __shfl_down_sync(kFull, words[i], off);
        const uint64_t sum = uint64_t(words[i]) + other + carry;
        words[i] = uint32_t(sum);
        carry = sum >> 32;
      }
    }
  }
  __device__ __forceinline__ float round_fp32() {
    const uint32_t sign = words[kLimbs - 1] & 0x80000000u;
    if (sign) {
      uint64_t carry = 1u;
#pragma unroll
      for (int i = 0; i < kLimbs; ++i) {
        const uint64_t sum = uint64_t(~words[i]) + carry;
        words[i] = uint32_t(sum);
        carry = sum >> 32;
      }
    }
    int top = -1;
#pragma unroll
    for (int i = 0; i < kLimbs; ++i)
      if (words[i])
        top = i * 32 + 31 - __clz(words[i]);
    if (top < 0)
      return 0.f;
    int exponent = top - 298;
    if (exponent > 127)
      return __uint_as_float(sign | 0x7f800000u);
    const bool subnormal = exponent < -126;
    const int shift = subnormal ? 149 : top - 23;
    const int word = shift >> 5, off = shift & 31;
    uint32_t lo = 0u, hi = 0u;
    bool round = false, sticky = false;
    const int round_word = (shift - 1) >> 5, round_off = (shift - 1) & 31;
#pragma unroll
    for (int i = 0; i < kLimbs; ++i) {
      if (i == word)
        lo = words[i];
      if (i == word + 1)
        hi = words[i];
      if (i < round_word)
        sticky = sticky || words[i] != 0u;
      if (i == round_word) {
        round = ((words[i] >> round_off) & 1u) != 0u;
        const uint32_t mask = round_off ? (1u << round_off) - 1u : 0u;
        sticky = sticky || (words[i] & mask) != 0u;
      }
    }
    uint32_t significand = off ? (lo >> off) | (hi << (32 - off)) : lo;
    if (round && (sticky || (significand & 1u)))
      ++significand;
    if (subnormal)
      return __uint_as_float(sign | significand);
    if (significand == 0x1000000u) {
      significand >>= 1;
      ++exponent;
    }
    if (exponent > 127)
      return __uint_as_float(sign | 0x7f800000u);
    return __uint_as_float(sign | (uint32_t(exponent + 127) << 23) | (significand & 0x7fffffu));
  }
};
static_assert(kXqStageBarOff + 8 * kProjPages <= kProjFoldOff &&
                  kProjGuardOff >= kProjLastOff + 128,
              "idx proj scratch fits (one activation-page mbarrier per K page)");

// PROJ of the CTA's two 16-row items A = item_a, B = item_a + 1 (local head item / 8, rows (item %
// 8) * 16 .. + 16 of the head; both items belong to the same head) over their 7 K pages, which the
// producer streams interleaved through the ring (ring item item0 + 2 p + i = page p of item A + i):
// FP8 mma.sync, per-lane TwoSum accumulation per item, a fixed 8-warp fold per item, exact integer
// replay of rows whose error bound or value is non-finite; BF16 rows into kQkProj. The K page p of
// the activation image is awaited on its own mbarrier (kXqStageBarOff + 8 p) and its fragments and
// scales are loaded once for both items. Each item's per-lane accumulation sequence (pages
// ascending, then the four K groups of the warp) is exactly the single-item sequence, so every
// partial, correction and bound is unchanged; the pairing only gives every warp two independent MMA
// / TwoSum chains per page. A page pair is released by one counted arrival per warp right after its
// MMAs (the producer refills the slots while the remaining pages run); the rare exact replay reads
// the item's page bytes from the packed pages in global memory (the bytes the ring slot held).
constexpr uint32_t kProjFoldBOff = kProjFlagOff + uint32_t(kQ) * kIdxProjRowsPerCta * 4;
constexpr uint32_t kProjEbBOff = kProjFoldBOff + kProjGuardPlaneBytes;
constexpr uint32_t kProjCorrBOff = kProjEbBOff + kProjGuardPlaneBytes;
constexpr uint32_t kProjFlagBOff = kProjCorrBOff + kProjGuardPlaneBytes;
static_assert(kProjFlagBOff + uint32_t(kQ) * kIdxProjRowsPerCta * 4 <= kOpScratchBytes,
              "both items' fold planes fit the op scratch");
static_assert(kQkfinWarmStageOff >= kProjFlagBOff + uint32_t(kQ) * kIdxProjRowsPerCta * 4 &&
                  kQkfinWarmStageOff + kConsumerWarps * 80 <= kOpScratchBytes,
              "the QKFIN warm-pass stage lies above every PROJ region of the op scratch");
static_assert(kProjItemsPerCta == 2 && 2 * kQ * kIdxProjRowsPerCta == kConsumerThreads,
              "two items per CTA, one consumer thread per (item, token, row) of the joint fold");

// The scale-range guard of one K group of one item: eb[j] = inf where the group's scale product
// leaves [2^-108, 2^100] (the four products lie between the products of the smaller and of the
// larger factors).
__device__ __forceinline__ void proj_group_guard(float (&eb)[4], float sa_lo, float sa_hi,
                                                 float sb_lo, float sb_hi) {
  if (fminf(sa_lo, sa_hi) * fminf(sb_lo, sb_hi) < 0x1p-108f ||
      fmaxf(sa_lo, sa_hi) * fmaxf(sb_lo, sb_hi) > 0x1p+100f) {
    const float scales[4] = {sa_lo * sb_lo, sa_lo * sb_hi, sa_hi * sb_lo, sa_hi * sb_hi};
#pragma unroll
    for (int j = 0; j < 4; ++j)
      if (scales[j] < 0x1p-108f || scales[j] > 0x1p+100f)
        eb[j] = INFINITY;
  }
}
__device__ __forceinline__ float fmin3f(float a, float b, float c) {
  float r;
  asm("min.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
  return r;
}

// One K group of one item: the scaled MMA tile accumulated into the lane's compensated pairs. Per
// element the arithmetic: v = RN(d x RN(sa x sb)), run' = RN(run + v), corr' = RN(corr + e) with e
// = (run + v) - run' the exact rounding error. The f32x2 products are the same RN products; e comes
// from Knuth's branch-free TwoSum instead of the magnitude-ordered fast TwoSum (both yield the
// exact error for finite operands, so run and corr are bit-identical; a non-finite run makes the
// row non-finite in either form, which the fold replays exactly). The scale-range guard is
// evaluated per page (proj_items_pair).
__device__ __forceinline__ void proj_group_acc(float (&run)[4], float (&corr)[4],
                                               const float (&d)[4], float sa_lo, float sa_hi,
                                               float sb_lo, float sb_hi) {
  asm("{\n"
      " .reg .b64 vb, va0, va1, vd0, vd1, vs, vc, vt, vbp, vap, vx, vy;\n"
      " mov.b64 vb, {%10, %11};\n"
      " mov.b64 va0, {%8, %8};\n"
      " mov.b64 va1, {%9, %9};\n"
      " mul.rn.f32x2 va0, va0, vb;\n"
      " mul.rn.f32x2 va1, va1, vb;\n"
      " mov.b64 vd0, {%12, %13};\n"
      " mov.b64 vd1, {%14, %15};\n"
      " mul.rn.f32x2 vd0, vd0, va0;\n"
      " mul.rn.f32x2 vd1, vd1, va1;\n"
      " mov.b64 vs, {%0, %1};\n"
      " mov.b64 vc, {%4, %5};\n"
      " add.rn.f32x2 vt, vs, vd0;\n"
      " sub.rn.f32x2 vbp, vt, vs;\n"
      " sub.rn.f32x2 vap, vt, vbp;\n"
      " sub.rn.f32x2 vx, vs, vap;\n"
      " sub.rn.f32x2 vy, vd0, vbp;\n"
      " add.rn.f32x2 vx, vx, vy;\n"
      " add.rn.f32x2 vc, vc, vx;\n"
      " mov.b64 {%0, %1}, vt;\n"
      " mov.b64 {%4, %5}, vc;\n"
      " mov.b64 vs, {%2, %3};\n"
      " mov.b64 vc, {%6, %7};\n"
      " add.rn.f32x2 vt, vs, vd1;\n"
      " sub.rn.f32x2 vbp, vt, vs;\n"
      " sub.rn.f32x2 vap, vt, vbp;\n"
      " sub.rn.f32x2 vx, vs, vap;\n"
      " sub.rn.f32x2 vy, vd1, vbp;\n"
      " add.rn.f32x2 vx, vx, vy;\n"
      " add.rn.f32x2 vc, vc, vx;\n"
      " mov.b64 {%2, %3}, vt;\n"
      " mov.b64 {%6, %7}, vc;\n"
      "}"
      : "+f"(run[0]), "+f"(run[1]), "+f"(run[2]), "+f"(run[3]), "+f"(corr[0]), "+f"(corr[1]),
        "+f"(corr[2]), "+f"(corr[3])
      : "f"(sa_lo), "f"(sa_hi), "f"(sb_lo), "f"(sb_hi), "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]));
}

// Exact replay of one flagged row (token t, row) of item `item` from its packed pages in global
// memory (page p of item i at qk_pages + (7 i + p) pages: the bytes the ring slot held), in the
// per-lane product order and warp reduction of the joint fold.
__device__ __forceinline__ void proj_replay_row(const MegaArgs &args, uint8_t *scratch, int item,
                                                int t, int row, int lane) {
  uint8_t *arena = args.peers[args.rank];
  __nv_bfloat16 *dst = reinterpret_cast<__nv_bfloat16 *>(arena + arena::kQkProj);
  const uint32_t scl_s = smem_u32(scratch + kIdxActScaleOff);
  constexpr uint32_t kScaleOff = page_scale_off(1, kProjPageK / 32);
  const uint8_t *xrow = scratch + kIdxActOff + uint32_t(t) * kIdxActStride;
  ExactProjectionSum exact;
  exact.clear();
#pragma unroll 1
  for (int p = 0; p < kProjPages; ++p) {
    const uint8_t *page =
        args.qk_pages + (size_t(item) * kProjPages + size_t(p)) * kIdxProjPageBytes;
    const int g = p * 32 + lane;
    const uint8_t *frag = page + size_t(lane) * kFragBytes;
    const int reg_row = row >> 3, lane_row = (row & 7) * 4;
    const uint32_t sw = uint32_t(
        __ldg(page + kScaleOff + uint32_t(lane) * 16u + uint32_t(2 * (row & 7) + reg_row)));
    const uint32_t sx = lds_u8(scl_s + uint32_t(g) * kQ + uint32_t(t));
    const float xs = ue8m0_to_f32(sx), ws = ue8m0_to_f32(sw);
#pragma unroll 1
    for (int q = 0; q < 8; ++q) {
      const uint32_t wv = __ldg(reinterpret_cast<const unsigned int *>(
          frag + uint32_t(lane_row + (q & 3)) * 16u + uint32_t(reg_row + ((q >> 2) << 1)) * 4u));
      const uint32_t xv = lds_u32(smem_u32(xrow) + uint32_t(g) * 32u + uint32_t(q) * 4u);
      float xf[4], wf[4];
      e4m3x4_to_f32(xv, xf);
      e4m3x4_to_f32(wv, wf);
#pragma unroll
      for (int b = 0; b < 4; ++b)
        exact.add_product(__fmul_rn(xf[b], xs), __fmul_rn(wf[b], ws));
    }
  }
  exact.warp_reduce();
  if (lane == 0)
    dst[size_t(t) * kProjCols + item * kIdxProjRowsPerCta + row] =
        __ushort_as_bfloat16(f32_to_bf16_bits(exact.round_fp32()));
}

// The mma.sync.m16n8k32.e4m3 tile of the PROJ, written out as ptxas expands it on sm_103a: the e4m3
// fragments are unpacked to f16x2 (exact) and two HMMA.16816.F32 run back to back, the first over
// the low 16-bit halves of every fragment register with a zero accumulator, the second over the
// high halves accumulating onto it -- the same instructions on the same operands, so every element
// is bit-identical except that ptxas's expansion of the PTX instruction also adds the +0
// accumulator in a final FADD, which only turns a -0 sum into +0. The sign of a zero tile value
// never reaches the projection: it is scaled (v = RN(d x s) = +-0) and added to the lane's running
// sum, which starts at +0 and can never become -0 (RN(x + y) = -0 needs x = y = -0), and Knuth's
// error term of such an addition is +0 either way. The activation fragment is unpacked once per K
// group for both items.
__device__ __forceinline__ void e4m3x4_unpack_f16(uint32_t v, uint32_t &lo, uint32_t &hi) {
  asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.rn.f16x2.e4m3x2 %0, l;\n "
      "cvt.rn.f16x2.e4m3x2 %1, h;\n}"
      : "=r"(lo), "=r"(hi)
      : "r"(v));
}
__device__ __forceinline__ void proj_tile_mma(float (&d)[4], const uint4 &a, uint32_t bl0,
                                              uint32_t bl1, uint32_t bh0, uint32_t bh1) {
  uint32_t al[4], ah[4];
  e4m3x4_unpack_f16(a.x, al[0], ah[0]);
  e4m3x4_unpack_f16(a.y, al[1], ah[1]);
  e4m3x4_unpack_f16(a.z, al[2], ah[2]);
  e4m3x4_unpack_f16(a.w, al[3], ah[3]);
  const float z = 0.f;
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
               : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
               : "r"(al[0]), "r"(al[1]), "r"(al[2]), "r"(al[3]), "r"(bl0), "r"(bl1), "f"(z));
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(ah[0]), "r"(ah[1]), "r"(ah[2]), "r"(ah[3]), "r"(bh0), "r"(bh1));
}

// The lane's compensated partials of the CTA's two items (zero before the pages).
struct ProjAcc {
  float run_a[4], corr_a[4], eb_a[4], run_b[4], corr_b[4], eb_b[4];
  __device__ __forceinline__ void clear() {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      run_a[j] = corr_a[j] = eb_a[j] = 0.f;
      run_b[j] = corr_b[j] = eb_b[j] = 0.f;
    }
  }
};
__device__ __forceinline__ void proj_pages_pair(ConsumerI &cons, uint8_t *scratch, ProjAcc &acc,
                                                int lane, int warp) {
  const uint32_t act_s = smem_u32(scratch + kIdxActOff);
  const uint32_t scl_s = smem_u32(scratch + kIdxActScaleOff);
  const int tok = lane >> 2, kb = (lane & 3) * 4;
  float (&run_a)[4] = acc.run_a;
  float (&corr_a)[4] = acc.corr_a;
  float (&eb_a)[4] = acc.eb_a;
  float (&run_b)[4] = acc.run_b;
  float (&corr_b)[4] = acc.corr_b;
  float (&eb_b)[4] = acc.eb_b;
  constexpr uint32_t kScaleOff = page_scale_off(1, kProjPageK / 32);
  const uint32_t item0 = cons.item;

#pragma unroll 1
  for (int p = 0; p < kProjPages; ++p) {
    mbar_wait(smem_u32(scratch + kXqStageBarOff) + 8u * uint32_t(p), 0u);
    uint32_t b0[4], b1[4], sp[2];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int g = p * 32 + (warp << 2) + i;
      const uint32_t a = act_s + uint32_t(tok) * kIdxActStride + uint32_t(g) * 32u + uint32_t(kb);
      b0[i] = lds_u32(a);
      b1[i] = lds_u32(a + 16u);
      const uint32_t s = lds_u16(scl_s + uint32_t(g) * kQ + 2u * uint32_t(lane & 3));
      if ((i & 1) == 0)
        sp[i >> 1] = s;
      else
        sp[i >> 1] |= s << 16;
    }
    const uint32_t it_a = item0 + 2u * uint32_t(p);
    const uint32_t sub_a = cons.acquire_item(it_a);
    const uint32_t sub_b = cons.acquire_item(it_a + 1u);
    // the page's scale bounds (positive factors: every group's smaller / larger scale lies within
    // them)
    float mn_a = INFINITY, mx_a = 0.f, mn_b = INFINITY, mx_b = 0.f, mn_x = INFINITY, mx_x = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int tg = (warp << 2) + i;
      const uint4 wa = lds_128(sub_a + uint32_t(tg) * kFragBytes + uint32_t(lane) * 16u);
      const uint4 wb = lds_128(sub_b + uint32_t(tg) * kFragBytes + uint32_t(lane) * 16u);
      float sa_lo, sa_hi, sc_lo, sc_hi;
      wt_scale_pair(sub_a, kScaleOff, tg, lane, sa_lo, sa_hi);
      wt_scale_pair(sub_b, kScaleOff, tg, lane, sc_lo, sc_hi);
      const uint32_t spair = (i & 1) ? (sp[i >> 1] >> 16) : (sp[i >> 1] & 0xffffu);
      const float sb_lo = ue8m0_to_f32(spair & 0xffu);
      const float sb_hi = ue8m0_to_f32(spair >> 8);
      mn_a = fmin3f(mn_a, sa_lo, sa_hi);
      mx_a = fmax3f(mx_a, sa_lo, sa_hi);
      mn_b = fmin3f(mn_b, sc_lo, sc_hi);
      mx_b = fmax3f(mx_b, sc_lo, sc_hi);
      mn_x = fmin3f(mn_x, sb_lo, sb_hi);
      mx_x = fmax3f(mx_x, sb_lo, sb_hi);
      uint32_t bl0, bh0, bl1, bh1;
      e4m3x4_unpack_f16(b0[i], bl0, bh0);
      e4m3x4_unpack_f16(b1[i], bl1, bh1);
      float da[4], db[4];
      proj_tile_mma(da, wa, bl0, bl1, bh0, bh1);
      proj_tile_mma(db, wb, bl0, bl1, bh0, bh1);
      proj_group_acc(run_a, corr_a, da, sa_lo, sa_hi, sb_lo, sb_hi);
      proj_group_acc(run_b, corr_b, db, sc_lo, sc_hi, sb_lo, sb_hi);
    }
    // Page-level scale-range guard: RN products of positive factors are monotone, so when the page
    // bounds' products stay inside [2^-108, 2^100] no group's check can fire (eb unchanged, as the
    // per-group checks would leave it); otherwise the per-group checks run on the same scale bytes
    // (the slots are not released yet).
    if (mn_a * mn_x < 0x1p-108f || mx_a * mx_x > 0x1p+100f || mn_b * mn_x < 0x1p-108f ||
        mx_b * mx_x > 0x1p+100f) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int tg = (warp << 2) + i;
        float sa_lo, sa_hi, sc_lo, sc_hi;
        wt_scale_pair(sub_a, kScaleOff, tg, lane, sa_lo, sa_hi);
        wt_scale_pair(sub_b, kScaleOff, tg, lane, sc_lo, sc_hi);
        const uint32_t spair = (i & 1) ? (sp[i >> 1] >> 16) : (sp[i >> 1] & 0xffffu);
        const float sb_lo = ue8m0_to_f32(spair & 0xffu);
        const float sb_hi = ue8m0_to_f32(spair >> 8);
        proj_group_guard(eb_a, sa_lo, sa_hi, sb_lo, sb_hi);
        proj_group_guard(eb_b, sc_lo, sc_hi, sb_lo, sb_hi);
      }
    }
    // the warp's reads of both slots are done (the operands are in registers): one counted arrival
    // per warp and slot (the empty barriers count kConsumerThreads = 8 x 32)
    __syncwarp();
    if (lane == 0) {
      mbar_arrive_count(cons.ring.empty_s + (it_a & (kIdxRingSlots - 1)) * 8u, 32u);
      mbar_arrive_count(cons.ring.empty_s + ((it_a + 1u) & (kIdxRingSlots - 1)) * 8u, 32u);
    }
  }
  cons.item = item0 + 2u * uint32_t(kProjPages);
}

// Joint fold of the CTA's two items: item A's rows on consumer threads 0..127, item B's on
// 128..255, behind the same barriers; then the exact replay of flagged rows. warm (the queue CTAs'
// warm pass, before the PROJ): the same code on the zero partials of acc, with the kQkProj row
// stores and the replay disabled (zero partials flag no row; the fold planes and flags it writes
// are rewritten by the real fold).
__device__ __forceinline__ void proj_fold_pair(const MegaArgs &args, uint8_t *scratch, int item_a,
                                               const ProjAcc &acc, int tid, int lane, int warp,
                                               bool warm) {
  uint8_t *arena = args.peers[args.rank];
  const float (&run_a)[4] = acc.run_a;
  const float (&corr_a)[4] = acc.corr_a;
  const float (&eb_a)[4] = acc.eb_a;
  const float (&run_b)[4] = acc.run_b;
  const float (&corr_b)[4] = acc.corr_b;
  const float (&eb_b)[4] = acc.eb_b;
  idx_store_partial(reinterpret_cast<float *>(scratch + kProjFoldOff), warp, lane, run_a);
  idx_store_partial(reinterpret_cast<float *>(scratch + kProjEbOff), warp, lane, eb_a);
  idx_store_partial(reinterpret_cast<float *>(scratch + kProjCorrOff), warp, lane, corr_a);
  idx_store_partial(reinterpret_cast<float *>(scratch + kProjFoldBOff), warp, lane, run_b);
  idx_store_partial(reinterpret_cast<float *>(scratch + kProjEbBOff), warp, lane, eb_b);
  idx_store_partial(reinterpret_cast<float *>(scratch + kProjCorrBOff), warp, lane, corr_b);
  consumer_sync();
  __nv_bfloat16 *dst = reinterpret_cast<__nv_bfloat16 *>(arena + arena::kQkProj);
  {
    const int ib = tid / (kQ * kIdxProjRowsPerCta); // 0: item A, 1: item B (warp-uniform)
    const int rt = tid - ib * (kQ * kIdxProjRowsPerCta);
    const float *fold =
        reinterpret_cast<const float *>(scratch + (ib ? kProjFoldBOff : kProjFoldOff));
    const float *cbuf =
        reinterpret_cast<const float *>(scratch + (ib ? kProjCorrBOff : kProjCorrOff));
    const float *ebuf = reinterpret_cast<const float *>(scratch + (ib ? kProjEbBOff : kProjEbOff));
    int *flags = reinterpret_cast<int *>(scratch + (ib ? kProjFlagBOff : kProjFlagOff));
    const int item = item_a + ib;
    const int t = rt >> 4, row = rt & 15;
    float v = 0.f, vc = 0.f, bound = 0.f;
#pragma unroll
    for (int w = 0; w < kConsumerWarps; ++w) {
      const int off = idx_fold_offset(w, t, row);
      two_sum_acc(v, vc, fold[off]);
      vc = __fadd_rn(vc, cbuf[off]);
      bound = __fadd_ru(bound, ebuf[off]);
    }
    v = __fadd_rn(v, vc);
    const bool nonfinite = ((__float_as_uint(v) & 0x7f800000u) == 0x7f800000u) ||
                           ((__float_as_uint(bound) & 0x7f800000u) == 0x7f800000u);
    flags[rt] = nonfinite ? 2 : 0;
    if (!nonfinite && !warm)
      dst[size_t(t) * kProjCols + item * kIdxProjRowsPerCta + row] =
          __ushort_as_bfloat16(f32_to_bf16_bits(v));
  }
  consumer_sync();
  if (warm)
    return;

  constexpr int kReplayItemsPerWarp = kQ * kIdxProjRowsPerCta / kConsumerWarps;
  static_assert(kReplayItemsPerWarp <= 32, "one ballot covers each warp's replay items");
#pragma unroll 1
  for (int ib = 0; ib < kProjItemsPerCta; ++ib) {
    const int *flags = reinterpret_cast<const int *>(scratch + (ib ? kProjFlagBOff : kProjFlagOff));
    uint32_t pending = __ballot_sync(0xffffffffu, lane < kReplayItemsPerWarp &&
                                                      flags[warp + kConsumerWarps * lane] != 0);
#pragma unroll 1
    while (pending) {
      const int ritem = warp + kConsumerWarps * (__ffs(pending) - 1);
      pending &= pending - 1u;
      proj_replay_row(args, scratch, item_a + ib, ritem >> 4, ritem & 15, lane);
    }
  }
  consumer_sync();
}

// Arrival of the CTA's items on the head's line (kCntHead + h, 8 items per head and call; epoch_b =
// the use count of the call's request count, the line's target multiplier); returns true on the CTA
// whose arrival completes the head (it runs the head's QKFIN).
__device__ __forceinline__ bool proj_head_arrive(uint8_t *arena, uint8_t *scratch, int h,
                                                 uint32_t epoch_b, int tid) {
  uint32_t *last_flag = reinterpret_cast<uint32_t *>(scratch + kProjLastOff);
  if (tid == 0) {
    uint32_t *w = reinterpret_cast<uint32_t *>(arena + arena::kCounters +
                                               size_t(kCntHead + h) * arena::kCounterLine);
    const uint32_t old = atom_add_release_gpu(w, uint32_t(kProjItemsPerCta));
    const bool last = old + uint32_t(kProjItemsPerCta) == uint32_t(kProjItemsPerHead) * epoch_b;
    *last_flag = last ? 1u : 0u;
    if (last)
      fence_acquire_gpu();
  }
  consumer_sync();
  return *last_flag != 0u;
}

// The K head's QKFIN: K rows of the step into idx_tail, the owner's compression of a completed
// block, kCntKReady.
__device__ __forceinline__ void k_head_finish(const MegaArgs &args, uint8_t *scratch, int P,
                                              uint32_t epoch, int tid, int lane, int warp,
                                              const QkfinPre &pre) {
  qkfin_head(args, scratch, kKHead, P, epoch, lane, warp, pre);
  idx_compress_block(args, P, lane, warp);
  Counter::at(args.peers[args.rank], kCntKReady).arrive(tid, false);
}

// Producer warp 0: once the 64 NORM CTAs have published the index input image (kCntXqReady = 64 x
// the use count of the call's request count, index line; epoch_bw = that count's shared word),
// stage its 8 rows and scales into the PROJ scratch, one K page at a time (page p: 8 x 1024 B of
// codes + 256 B of scales on mbarrier kXqStageBarOff + 8 p), so the first page's PROJ starts while
// the rest streams.
constexpr uint32_t kXqPageScaleBytes = uint32_t(kProjPageK / 32) * kQ;
constexpr uint32_t kXqPageStageBytes = uint32_t(kQ) * kProjPageK + kXqPageScaleBytes;
static_assert(kXqPageStageBytes * kProjPages == kXqStageBytes, "the page slices cover the image");
__device__ __forceinline__ void stage_xq_image(uint8_t *arena, uint8_t *scratch,
                                               const ProducerI &prod, const uint32_t *epoch_bw) {
  if (prod.ptid >= 32)
    return;
  const int lane = prod.ptid;
  if (lane == 0) {
    rep_counter(arena, kCntXqReady, int(blockIdx.x))
        .spin(uint32_t(kQ * proj::kNormSlices) * epoch_get(epoch_bw));
  }
  __syncwarp();
  fence_proxy_async_global();
  const uint32_t bar0 = smem_u32(scratch + kXqStageBarOff);
  if (lane < kProjPages)
    mbar_arrive_expect_tx(bar0 + 8u * uint32_t(lane), kXqPageStageBytes);
  __syncwarp();
#pragma unroll 1
  for (int p = 0; p < kProjPages; ++p) {
    const uint32_t bar = bar0 + 8u * uint32_t(p);
    if (lane < kQ)
      bulk_g2s(smem_u32(scratch + kIdxActOff) + uint32_t(lane) * kIdxActStride +
                   uint32_t(p) * kProjPageK,
               arena + arena::kXqIdx + size_t(lane) * kH + size_t(p) * kProjPageK,
               uint32_t(kProjPageK), bar);
    if (lane == kQ)
      bulk_g2s(smem_u32(scratch + kIdxActScaleOff) + uint32_t(p) * kXqPageScaleBytes,
               arena + arena::kXqIdxScales + size_t(p) * kXqPageScaleBytes, kXqPageScaleBytes, bar);
  }
}

// Producers of index queue CTA c: the 14 K pages of items 2 c, 2 c + 1 through the 8-slot ring and
// the input image into the PROJ scratch.
__device__ __forceinline__ void produce_idx_proj_pages(const MegaArgs &args, uint8_t *arena,
                                                       uint8_t *scratch, ProducerI &prod,
                                                       const uint32_t *epoch_bw, int c) {
  constexpr int kPages = kProjItemsPerCta * kProjPages;
  static_assert(kProjItemsPerCta == 2, "the CTA's two items stream page-interleaved");
  const uint8_t *base = args.qk_pages + size_t(c) * kPages * kIdxProjPageBytes;
  // Ring item k is page k >> 1 of the CTA's item 2 c + (k & 1) (proj_items_pair consumes the two
  // items' page p together): packed page (k & 1) x kProjPages + (k >> 1) of the CTA's 14. The ring
  // is filled first (the first eight items), then the input image is awaited and staged (its K
  // pages gate the consumers), then the remaining pages follow as the consumers release slots.
  if (prod.ptid >= kIdxRingSlots && prod.ptid < kPages)
    prefetch_l2_bulk(base + size_t((prod.ptid & 1) * kProjPages + (prod.ptid >> 1)) *
                                kIdxProjPageBytes,
                     kIdxProjPageBytes);
#pragma unroll 1
  for (int p = 0; p < kPages; ++p) {
    if (p == kIdxRingSlots)
      stage_xq_image(arena, scratch, prod, epoch_bw);
    prod.page(base + size_t((p & 1) * kProjPages + (p >> 1)) * kIdxProjPageBytes,
              kIdxProjPageBytes);
  }
}

// Producer warp 0 of a SCORE CTA: the raw centroid rows (64 B codes + 8 B scales per row) of the
// local tiles the CTA claims (tile k = local slots [32 k, 32 k + 32); chunks of tiles from the
// call's counter, the next claim issued before the current chunk's copies so its round trip
// overlaps them, and once the consumers are within kScoreClaimLead items of the chunk's first item)
// into the ring, the tile index of each item in tile_q[slot] ahead of the item's arrival, then a
// terminal item (tile_q = -1, no bytes). The block this call completes (the owner's rows past the
// ready rows) streams only after the K head's compression (kCntKReady).
// epoch_bw: the shared use-count word of the call's request count (the histogram-clear and K-ready
// targets).
__device__ __forceinline__ void produce_score_tiles(const MegaArgs &args, uint8_t *arena,
                                                    ProducerI &prod, int *tile_q,
                                                    const uint32_t *epoch_bw, int P) {
  const int rank = args.rank;
  const int ntiles = ntiles_local(P, rank);
  const int nrows_data = kRowsPerBlock * blocks_below(data_blocks_of(P), rank);
  const int nrows_ready = kRowsPerBlock * blocks_below(ready_blocks_of(P), rank);
  bool ready = false;
  const int ptid = prod.ptid;
  const uint32_t item0 = prod.item;
  int t0 = 0, chunk = score_claim_chunk(0, ntiles);
  if (ptid == 0) {
    Counter::at(arena, kCntHistReady)
        .spin(uint32_t(kIdxCtas) * epoch_get(epoch_bw)); // the claim word is zeroed
    t0 = score_claim_tiles(arena, chunk);
  }
  t0 = __shfl_sync(kFull, t0, 0);
#pragma unroll 1
  while (t0 < ntiles) {
    const int t1 = min(t0 + chunk, ntiles);
    const int next_chunk = score_claim_chunk(t1, ntiles);
    const uint32_t next_item = prod.item + uint32_t(t1 - t0); // the next chunk's first ring item
    if (next_item >= item0 + kScoreClaimLead)
      prod.wait_released(next_item - kScoreClaimLead);
    int next = 0;
    if (ptid == 0)
      next = score_claim_tiles(arena, next_chunk);
#pragma unroll 1
    for (int tile = t0; tile < t1; ++tile) {
      const int row0 = tile * kTileKeys;
      const int nrows = max(0, min(kTileKeys, nrows_data - row0));
      const int n_early = max(0, min(nrows, nrows_ready - row0));
      prod.wait_empty();
      const uint32_t slot = prod.item & (kIdxRingSlots - 1);
      const uint32_t full = prod.ring.full_s + slot * 8;
      const uint32_t dst = prod.ring.ring_s + slot * kIdxRingSlotBytes;
      if (ptid == 0) {
        tile_q[slot] = tile;
        if (nrows > 0) {
          mbar_arrive_expect_tx(full, uint32_t(nrows) * 64u + uint32_t(nrows) * 8u);
          mbar_arrive_count(full, kProducerWarps - 1);
          if (n_early > 0) {
            bulk_g2s_hint(dst, args.idx_cache + size_t(row0) * 64, uint32_t(n_early) * 64u, full,
                          prod.policy);
            bulk_g2s_hint(dst + kTileScaleOff, args.idx_cache_scales + size_t(row0) * 8,
                          uint32_t(n_early) * 8u, full, prod.policy);
          }
          if (n_early < nrows) {
            if (!ready) {
              Counter::at(arena, kCntKReady).spin(epoch_get(epoch_bw));
              fence_proxy_async_global();
              ready = true;
            }
            bulk_g2s_hint(dst + uint32_t(n_early) * 64u,
                          args.idx_cache + size_t(row0 + n_early) * 64,
                          uint32_t(nrows - n_early) * 64u, full, prod.policy);
            bulk_g2s_hint(dst + kTileScaleOff + uint32_t(n_early) * 8u,
                          args.idx_cache_scales + size_t(row0 + n_early) * 8,
                          uint32_t(nrows - n_early) * 8u, full, prod.policy);
          }
        } else {
          mbar_arrive_count(full, kProducerWarps);
        }
      }
      prod.gather_end();
    }
    t0 = __shfl_sync(kFull, next, 0);
    chunk = next_chunk;
  }
  prod.wait_empty();
  if (ptid == 0) {
    const uint32_t slot = prod.item & (kIdxRingSlots - 1);
    tile_q[slot] = -1;
    mbar_arrive_count(prod.ring.full_s + slot * 8, kProducerWarps);
  }
  prod.gather_end();
}

// =================================================================================================
// SCORE consumers: the operand staging of one tile (all 256 consumer threads).
// =================================================================================================
// B tile: the item's raw centroid rows (key n at n * 64, K32 chunk kc at + 16 kc) rearranged by
// 16-B chunks into the core-matrix layout at b_s (chunk (n, kc) -> kc * kOpLbo + (n >> 3) * kOpSbo
// + (n & 7) * 16). A warp moves eight consecutive rows: 512 contiguous source bytes and four
// 128-B destination runs. Rows at or beyond the item's data rows carry stale bytes; their D
// columns are never read (score_readout_chunks). The proxy fence orders the generic stores before
// the tensor core's async-proxy reads (the issuing thread fences again after the CTA barrier).
__device__ __forceinline__ void score_stage_tile(uint32_t slot_s, uint32_t b_s, int tid) {
  // warp w moves the 8-row groups w and w + 8; lane l row 8 g + (l & 7), K32 chunk ((l & 7) / 2 + l
  // / 8) & 3: every quarter-warp phase of the 16-B loads and stores touches eight distinct 16-B
  // bank groups
  static_assert(kTileKeys * 4 == 2 * kConsumerThreads, "two 16-B chunks per consumer thread");
  const int lane = tid & 31, w = tid >> 5;
  const int r8 = lane & 7, kc = ((r8 >> 1) + (lane >> 3)) & 3;
  uint4 v[2];
#pragma unroll
  for (int k = 0; k < 2; ++k)
    v[k] = lds_128(slot_s + uint32_t(8 * (w + 8 * k) + r8) * 64u + uint32_t(kc) * 16u);
#pragma unroll
  for (int k = 0; k < 2; ++k)
    sts_128(b_s + uint32_t(kc) * kOpLbo + uint32_t(w + 8 * k) * kOpSbo + uint32_t(r8) * 16u, v[k]);
  fence_proxy_async();
}
// Scale words of one K = 64 step for 32 rows: lane l takes the word (4 scale bytes of groups 4 s ..
// 4 s + 3) of row 32 c + l for each of the kCols columns and stores them into its warp's lane
// quarter at the step's 4-column slot. Warp w serves quarter w & 3 and K step w >> 2, so the eight
// consumer warps write the four quarters of both steps; the store is retired and fenced for the
// MMA issue behind the CTA barrier.
template <int kCols>
__device__ __forceinline__ void score_stage_scales(uint32_t src_s, uint32_t taddr, int lane,
                                                   int warp) {
  const uint32_t step = uint32_t(warp >> 2);
  uint32_t v[kCols];
#pragma unroll
  for (int c = 0; c < kCols; ++c)
    v[c] = lds_u32(src_s + uint32_t(32 * c + lane) * 8u + 4u * step);
  tmem_st_scales<kCols>(taddr + ((uint32_t(warp & 3) * 32u) << 16) + step * kTmemSfStepCols, v);
  tcgen05_fence_before_sync();
}

// Per-thread SCORE state of token t = 2 (warp & 3) + (lane >> 4).
// The role split pays once a SCORE CTA scores several tiles (the staging of one tile overlaps the
// readout of the previous one); with few tiles per CTA the single tile's latency dominates, and the
// 8-warp lockstep loop (8 warps read one tile out in one pass) is shorter. Dispatch on the rank's
// tile count (about three tiles per SCORE CTA; a threshold of 3 tiles per queue CTA measured no
// change at P = 196608).
constexpr int kScoreSplitMinTiles = 3 * kScoreCtas;

// Direct candidate lists. A sparse token (C > 128) whose radix members on this rank (its visible,
// non-forced local slots: the contiguous range [mem_a, mem_b)) number at most needed_t is selected
// whole by the local TOPK: its outbound candidate list is record i = member slot mem_a + i (key,
// global id, position i), i < members = needed_r, then padding to needed_t. When the rank also runs
// the lockstep SCORE (fewer than kScoreSplitMinTiles tiles) and the token's slots are not split
// into TOPK halves, the lockstep readout that forms a member's key sends that record to every rank
// at once, and the token's TOPK CTA sends only the padding: the list leaves without the
// kCntScoreDone hand-off, the key-row copy and the list staging. A function of (P, token, rank,
// force window) only: the SCORE readouts and the TOPK CTA evaluate the same predicate (a
// disagreement would leave records unsent).
__device__ __forceinline__ bool cand_direct(const ForcePlan &fp, int C, int rank, int P,
                                            int &mem_a) {
  const int count = blocks_below(C, rank);
  mem_a = blocks_below(fp.nb, rank);
  const int members = max(min(count, blocks_below(fp.ne, rank)) - mem_a, 0);
  return C > kTopK && topk_split_point(count) == 0 && ntiles_local(P, rank) < kScoreSplitMinTiles &&
         members <= fp.rank;
}

struct ScoreCta {
  uint64_t adesc, bdesc0, bdesc1;
  uint32_t b0_s, b1_s;
  uint32_t bar_s;
  int p_t;  // P + t + 1
  int bs_t; // (P + t) / 16: the token's own block; the blocks below it are scored
  int nb, ne;
  int split; // the token's TOPK split point: slots below it count into half 0, the others into half
             // 1
  int rank;
  uint32_t *ghist;  // the token's coarse rows (half 0, then half 1) in the arena
  uint32_t *gfine;  // the token's compact fine rows (half 0, then half 1) in the arena
  uint32_t chist_s; // the token's private coarse rows (half 0, then half 1) in shared memory
  uint32_t *keys_t;
  bool emit;      // the token's candidate list goes out from the readout (cand_direct)
  int mem_a;      // its first member slot (record i = slot mem_a + i)
  int t;          // the thread's token
  uint32_t epoch; // the call's record tag
};
__device__ __forceinline__ void score_cta_prep(ScoreCta &sc, const MegaArgs &args, uint8_t *arena,
                                               uint8_t *scratch, uint32_t a_s, int lane, int warp,
                                               int P, uint32_t epoch) {
  sc.b0_s = a_s + kQImgBytes;
  sc.b1_s = sc.b0_s + kBTileBytes;
  sc.adesc = smem_desc_kmajor(a_s);
  sc.bdesc0 = smem_desc_kmajor(sc.b0_s);
  sc.bdesc1 = smem_desc_kmajor(sc.b1_s);
  sc.bar_s = smem_u32(scratch + kMmaBarOff);
  const int t = 2 * (warp & 3) + (lane >> 4);
  sc.p_t = P + t + 1;
  sc.bs_t = (P + t) / kBlockTokens;

  const int C = (sc.p_t + kBlockTokens - 1) / kBlockTokens;
  const ForcePlan fp = force_plan(C, args.idx_force_begin, args.idx_force_end);
  sc.nb = fp.nb;
  sc.ne = fp.ne;
  sc.rank = args.rank;
  sc.split = topk_split_point(blocks_below(C, args.rank));

  sc.ghist = reinterpret_cast<uint32_t *>(arena + coarse_hist_off(t, 0));
  sc.gfine = reinterpret_cast<uint32_t *>(arena + fine_hist_off(t, 0));
  sc.chist_s = smem_u32(scratch + kScoreCoarseHistOff) + uint32_t(t) * (kTopkHalves * 1024u);
  sc.keys_t =
      reinterpret_cast<uint32_t *>(arena + arena::kIdxScores) + size_t(t) * kIdxInlineScoreBlocks;
  sc.emit = cand_direct(fp, C, args.rank, P, sc.mem_a);
  sc.t = t;
  sc.epoch = epoch;
}

__device__ __forceinline__ float score_zero_lse_v(float mb) {
  return __fmul_rn(mb, __uint_as_float(kIdxSmScaleBits));
}

// The private coarse rows of the half-warp's token (both halves): warps w and w + 4 share the token
// pair and clear / flush bins [0, 128) and [128, 256) of each half.
__device__ __forceinline__ void score_clear_coarse_local_paired(const ScoreCta &sc, int lane,
                                                                int warp) {
  const int j0 = (warp >> 2) * 2;
#pragma unroll
  for (int j = 0; j < 2 * kTopkHalves; ++j) {
    const int bin = 4 * (lane & 15) + 64 * (j0 + (j & 1)) + 256 * (j >> 1);
    sts_128(sc.chist_s + uint32_t(bin) * 4u, make_uint4(0u, 0u, 0u, 0u));
  }
  __syncwarp();
}

__device__ __forceinline__ void score_flush_coarse_local_paired(const ScoreCta &sc, int lane,
                                                                int warp) {
  __syncwarp();
  const int j0 = (warp >> 2) * 2;
#pragma unroll
  for (int j = 0; j < 2 * kTopkHalves; ++j) {
    const int bin = 4 * (lane & 15) + 64 * (j0 + (j & 1)) + 256 * (j >> 1);
    const uint4 v = lds_128(sc.chist_s + uint32_t(bin) * 4u);
    if (v.x != 0u)
      red_relaxed_gpu_add(sc.ghist + bin + 0, v.x);
    if (v.y != 0u)
      red_relaxed_gpu_add(sc.ghist + bin + 1, v.y);
    if (v.z != 0u)
      red_relaxed_gpu_add(sc.ghist + bin + 2, v.z);
    if (v.w != 0u)
      red_relaxed_gpu_add(sc.ghist + bin + 3, v.w);
  }
}

__device__ __forceinline__ void score_issue_round(const ScoreCta &sc, uint32_t tmem, int r) {
  constexpr uint32_t kIdesc = idesc_nvf4(kTileKeys);
  tcgen05_fence_after_sync();
  const uint32_t q = uint32_t(r & 1);
  const uint32_t d = tmem + q * kTmemDStride;
  const uint32_t sfa = tmem + kTmemSfaCol, sfb = tmem + kTmemSfbCol + q * kTmemSfbStride;
  const uint64_t a = sc.adesc, b = q ? sc.bdesc1 : sc.bdesc0;
#pragma unroll
  for (int ks = 0; ks < 2; ++ks)
    umma_nvf4(d, a + kDescKStep * ks, b + kDescKStep * ks, kIdesc, sfa + kTmemSfStepCols * ks,
              sfb + kTmemSfStepCols * ks, ks != 0);
  umma_commit(sc.bar_s + q * 8u);
}

// Key of local slot j (global block 8 j + rank) of this thread's token: forced blocks keep the
// sentinel key and are not counted; counted keys feed the private coarse row (smem) and compact
// fine row (arena) of the token's TOPK half that holds the slot. A member slot of a direct-list
// token (sc.emit; member = visible and not forced) also sends its candidate record {key, global id,
// position, epoch} to every rank's list of this rank (position = slot - mem_a: the list is the
// member range in ascending slot order, exactly the TOPK CTA's list).
__device__ __forceinline__ void score_store_and_count(const MegaArgs &args, const ScoreCta &sc,
                                                      float v, int j, bool pub) {
  const int b = kWorld * j + sc.rank;
  const bool forced = b < sc.nb || b >= sc.ne;
  const bool valid = b < (sc.p_t + kBlockTokens - 1) / kBlockTokens;
  const uint32_t key = f32_desc_key(v);
  if (pub)
    sc.keys_t[j] = forced ? 0xff800000u : key;
  const bool cnt = pub && valid && !forced;
  if (cnt) {
    const int half = j >= sc.split ? 1 : 0;
    red_shared_add(sc.chist_s + uint32_t(half) * 1024u + (key >> 24) * 4u, 1u);
    red_relaxed_gpu_add(sc.gfine + half * kFineCompactBins + ((key >> 16) & kFineCompactMask), 1u);
    if (sc.emit) {
      const int pos = j - sc.mem_a;
#pragma unroll
      for (int peer = 0; peer < kWorld; ++peer)
        st_rec(args.peers[peer] + arena::cand_off(sc.rank, sc.t, pos), key, uint32_t(b),
               uint32_t(pos), sc.epoch);
    }
  }
}

template <int kColumns>
__device__ __forceinline__ float score_head_reduce_scatter(const float (&v)[kColumns], int lane) {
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
    return score_head_reduce_scatter(next, lane);
  }
}

// The 64 D columns (16 local blocks) of this warp's row quarter: block maxima over the four
// centroid rows, the 16-head reduce-scatter of the token's half-warp, the key of local slot j0 +
// (lane & 15).
__device__ __forceinline__ void score_readout_chunks(const MegaArgs &args, const ScoreCta &sc,
                                                     uint32_t taddr, int key0, int nloc, int lane) {
  float r[4][16];
#pragma unroll
  for (int c = 0; c < 4; ++c)
    tmem_ld16(taddr + 16u * c, r[c]);
  tmem_ld_wait();
  const int sel = lane & 15;
  const int j0 = key0 / kRowsPerBlock;
  float maxima[16];
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    maxima[k] = -INFINITY;
    if (kWorld * (j0 + k) + sc.rank < sc.bs_t) {
      const float *rc = r[k >> 2];
      const int jj = 4 * (k & 3);
      maxima[k] = fmaxf(fmax3f(rc[jj], rc[jj + 1], rc[jj + 2]), rc[jj + 3]);
    }
  }
  const float mine = score_zero_lse_v(score_head_reduce_scatter(maxima, lane));
  const int j = j0 + sel;
  score_store_and_count(args, sc, mine, j, j < nloc);
}

// Wait round r's mma-done mbarrier (acquire ordering for the TMEM reads that follow); also the
// WAR gate before round r + 2 rewrites B[r & 1], its tile-scale columns and D[r & 1].
__device__ __forceinline__ void score_readout_wait(const ScoreCta &sc, int r) {
  mbar_wait(sc.bar_s + uint32_t(r & 1) * 8u, uint32_t(r >> 1) & 1u);
  tcgen05_fence_after_sync();
}

__device__ __forceinline__ void score_readout_data(const MegaArgs &args, const ScoreCta &sc,
                                                   uint32_t tmem, int r, int tile, int nloc,
                                                   int lane, int warp) {
  const uint32_t q = uint32_t(r & 1);
  const uint32_t col = uint32_t(warp >> 2) * 64u;
  const uint32_t taddr = tmem + ((uint32_t(warp & 3) * 32u) << 16) + q * kTmemDStride + col;
  score_readout_chunks(args, sc, taddr, tile * kTileKeys + (warp >> 2) * 64, nloc, lane);
  tcgen05_fence_before_sync();
}

__device__ __forceinline__ void score_readout_round(const MegaArgs &args, const ScoreCta &sc,
                                                    uint32_t tmem, int r, int tile, int nloc,
                                                    int lane, int warp) {
  score_readout_wait(sc, r);
  score_readout_data(args, sc, tmem, r, tile, nloc, lane, warp);
}

// The Q image of the call from the inbox records of all eight ranks (768 records, polled until
// their epoch matches) into the A operand image at a_s; the generic stores are fenced for the
// tensor core's async-proxy reads.
template <int kThreads = kConsumerThreads>
__device__ __forceinline__ void score_stage_q_image(const uint8_t *arena, uint32_t epoch,
                                                    uint32_t a_s, int tid) {
  constexpr int kRecs = kTileKeys * kQRowRecs;
  constexpr int kPerThread = kRecs / kThreads; // 3 (all consumers) or 6 (the four reader warps)
  static_assert(kPerThread * kThreads == kRecs, "the Q row records split evenly over the threads");
  // the thread's records are loaded together (independent polls); every sweep then re-loads all of
  // the thread's records whose epoch does not match yet, together, so the records that land
  // together cost one round trip in total instead of one round trip each
  uint64_t lo[kPerThread], hi[kPerThread];
#pragma unroll
  for (int k = 0; k < kPerThread; ++k) {
    const int e = tid + k * kThreads;
    ld_rec(arena + qrec_off(epoch, e / kQRowRecs, e % kQRowRecs), lo[k], hi[k]);
  }
#pragma unroll 1
  for (;;) {
    bool stale = false;
#pragma unroll
    for (int k = 0; k < kPerThread; ++k)
      stale = stale || uint32_t(hi[k] >> 32) != epoch;
    if (!stale)
      break;
#pragma unroll
    for (int k = 0; k < kPerThread; ++k) {
      const int e = tid + k * kThreads;
      if (uint32_t(hi[k] >> 32) != epoch)
        ld_rec(arena + qrec_off(epoch, e / kQRowRecs, e % kQRowRecs), lo[k], hi[k]);
    }
  }
#pragma unroll
  for (int k = 0; k < kPerThread; ++k) {
    const int e = tid + k * kThreads;
    const int m = e / kQRowRecs, r = e - m * kQRowRecs;
    const uint32_t w[3] = {uint32_t(lo[k]), uint32_t(lo[k] >> 32), uint32_t(hi[k])};
#pragma unroll
    for (int q = 0; q < 3; ++q) {
      const uint32_t byte = 12u * uint32_t(r) + 4u * uint32_t(q);
      if (byte < 64u)
        sts_u32(a_s + (byte >> 4) * kOpLbo + uint32_t(m >> 3) * kOpSbo + uint32_t(m & 7) * 16u +
                    (byte & 15u),
                w[q]);
      else
        sts_u32(a_s + kQImgScaleOff + uint32_t(m) * 8u + (byte - 64u), w[q]);
    }
  }
  fence_proxy_async();
}

// SCORE set-up of a CTA that scores at least one tile: the TMEM allocation, the mma barriers, the
// cleared private coarse rows, the histogram clear seen, the Q image assembled from every rank's Q
// row records.
__device__ __forceinline__ void score_prep(ScoreCta &sc, const MegaArgs &args, uint8_t *arena,
                                           uint8_t *scratch, uint32_t a_s, uint32_t epoch,
                                           uint32_t epoch_b, int P, int tid, int lane, int warp) {
  const uint32_t scratch_s = smem_u32(scratch);
  if (warp == 0)
    tmem_alloc_512(scratch_s + kTmemAddrOff);
  score_cta_prep(sc, args, arena, scratch, a_s, lane, warp, P, epoch);
  if (tid == 0) {
    mbar_init(sc.bar_s, 1);
    mbar_init(sc.bar_s + 8u, 1);
    mbar_fence_init();
  }
  consumer_sync();
  tcgen05_fence_after_sync();
  score_clear_coarse_local_paired(sc, lane, warp);
  // The index-Q image is staged in round 0 after the first tile's staging
  // (consumer_score_lockstep): the CTA's first B tile and its scales move while the Q records of
  // the eight ranks are still in flight. The coarse clear and the histogram-ready acquire below are
  // ordered before any readout by round 0's two consumer barriers.
  if (tid == 0)
    Counter::at(arena, kCntHistReady).spin(uint32_t(kIdxCtas) * epoch_b);
}

// Lockstep SCORE (ranks with few tiles per SCORE CTA, where one tile's latency dominates) of SCORE
// CTA sc_cta (112..147): the local tiles its producer claims (tile_q[slot] names the ring item's
// tile, -1 ends the stream) against the complete Q image, two rounds in flight; keys and histogram
// counts of every local block, then the CTA's tile count added to kCntScoreDone (zeroed by the
// histogram clear; the TOPK waits for the rank's tile count, so a CTA that scored nothing holds
// nobody back). A CTA likely to receive a tile (an index queue CTA whose queue index lies below the
// rank's tile count; an OPROJ helper when the tiles outnumber the SCORE CTAs) sets up before its
// first item arrives; the others set up on their first tile, so a CTA that claims none only waits
// for the terminal item.
__device__ __forceinline__ void
consumer_score_lockstep(const MegaArgs &args, uint8_t *arena, const RingI &ring, ConsumerI &cons,
                        uint8_t *scratch, const int *tile_q, int sc_cta, uint32_t epoch,
                        uint32_t epoch_b, int P, int tid, int lane, int warp) {
  const int ntiles = ntiles_local(P, args.rank);
  const int nloc = nblocks_local(P, args.rank);
  const uint32_t scratch_s = smem_u32(scratch);
  const uint32_t a_s = (scratch_s + kAStage0 + 1023u) & ~1023u;
  ScoreCta sc;
  uint32_t tmem = 0u;
  bool prepped = false;
  if (sc_cta >= kIdxCta0 ? sc_cta - kIdxCta0 < ntiles : ntiles >= kScoreCtas) {
    score_prep(sc, args, arena, scratch, a_s, epoch, epoch_b, P, tid, lane, warp);
    tmem = lds_u32(scratch_s + kTmemAddrOff);
    prepped = true;
  }
  int r = 0, pt = 0, ppt = 0;
#pragma unroll 1
  for (;;) {
    if (r > 1) {
      score_readout_wait(sc, r - 2);
      score_readout_data(args, sc, tmem, r - 2, ppt, nloc, lane, warp);
    }
    const uint32_t slot = cons.item & (kIdxRingSlots - 1);
    mbar_wait(ring.full_s + slot * 8u, (cons.item >> 3) & 1u);
    const int tile = tile_q[slot];
    if (tile < 0)
      break;
    if (!prepped) {
      score_prep(sc, args, arena, scratch, a_s, epoch, epoch_b, P, tid, lane, warp);
      tmem = lds_u32(scratch_s + kTmemAddrOff);
      prepped = true;
    }
    const uint32_t slot_s = ring.ring_s + slot * kIdxRingSlotBytes;
    score_stage_tile(slot_s, (r & 1) ? sc.b1_s : sc.b0_s, tid);
    score_stage_scales<kTileKeys / 32>(
        slot_s + kTileScaleOff, tmem + kTmemSfbCol + uint32_t(r & 1) * kTmemSfbStride, lane, warp);
    if (r == 0) {
      // the Q records of every rank (generic stores into the A image + fence.proxy.async per
      // thread), then the A-image scale words of all threads are read for the TMEM scale columns
      // after one consumer barrier
      score_stage_q_image(arena, epoch, a_s, tid);
      consumer_sync();
      score_stage_scales<4>(a_s + kQImgScaleOff, tmem + kTmemSfaCol, lane, warp);
    }
    consumer_sync();
    // every consumer's reads of the slot precede the barrier above: one counted arrival per warp
    // releases it
    if (lane == 0)
      mbar_arrive_count(ring.empty_s + slot * 8u, 32u);
    ++cons.item;
    if (tid == 0) {
      fence_proxy_async();
      score_issue_round(sc, tmem, r);
    }
    __syncwarp();
    ppt = pt;
    pt = tile;
    ++r;
  }
  if (prepped) {
    if (r > 0)
      score_readout_round(args, sc, tmem, r - 1, pt, nloc, lane, warp);
    consumer_sync();
    score_flush_coarse_local_paired(sc, lane, warp);
    consumer_sync();
    if (tid == 0) {
      mbar_inval(sc.bar_s);
      mbar_inval(sc.bar_s + 8u);
      if (r > 0)
        red_release_gpu_add(Counter::at(arena, kCntScoreDone).word, uint32_t(r));
    }
    if (warp == 0)
      tmem_dealloc_512(tmem);
  } else if (sc_cta == kIdxCta0 && ntiles == 0) {
    // A rank without local tiles still consumes the call's Q records (one CTA): every rank's call
    // then ends after every rank's QKFIN, which keeps a rank's lead below two calls and the two
    // inbox banks free of overwrites.
    score_stage_q_image(arena, epoch, a_s, tid);
  }
}

// ---- SCORE with role-split consumers ------------------------------------------------------------
// The 256 consumer threads of a SCORE CTA split into two groups that run decoupled pipelines over
// the claimed tiles:
//   stagers (warps 0..3): wait the ring item, rearrange the raw centroid rows into the core-matrix
//     operand buffer of the round's parity, store the round's tile scales (and, once, the index-Q
//     scales) into TMEM, release the ring slot, arrive on staged[q]; thread 0 then issues the
//     round's two K = 64 MMAs and publishes the tile index.
//   readers (warps 4..7): wait the round's tile index and its MMA, read the 128 x 128 D buffer out
//     (warp 4 + s: TMEM lane quarter s), form the block keys, count them, free the D buffer.
// Operand roles: A = the centroid tile (M = 128 key rows: local block 8 s + (row >> 2) of the tile,
// centroid row & 3), B = the index-Q image (N = 128 rows m = 16 t + h); D[key row][m] in TMEM lane
// = key row, column = m. A reader thread owns one key row (one centroid of one block) and reduces
// the 16 heads of a token in registers; the four centroid rows of a block are four adjacent lanes
// (two shuffle levels). The products and their FP32 accumulation are the tensor core's, exactly as
// before; max is order-independent, so every key equals the lockstep pipeline's.
// Round r uses parity q = r & 1 for: the operand buffer B[q], the tile-scale columns q, the D
// buffer q, the tile word tile_r[q] and the four mbarriers below (phase index r >> 1 on each):
//   mma_done[q] (1 arrival, tcgen05.commit): readers' D gate, and the stagers' WAR gate before
//     round r + 2 rewrites B[q] and the tile-scale columns q;
//   info[q] (1 arrival, thread 0): tile_r[q] holds the round's tile (-1: the stream ended);
//   dfree[q] (4 arrivals, one per reader warp): D[q] and tile_r[q] are read; thread 0 waits it
//   before round r + 2; staged[q] (4 arrivals, one per stager warp): B[q] and the scale columns of
//   round r are complete.
// No barrier can advance a second phase while one of its waiters still tests the first: every next
// phase needs the waiter's own progress (see the liveness notes above).
constexpr int kScoreStageWarps = 4;
constexpr int kScoreReadWarps = kConsumerWarps - kScoreStageWarps;
static_assert(kScoreStageWarps == 4 && kScoreReadWarps == 4,
              "each group covers the four TMEM lane quarters once");
constexpr uint32_t kScoreInfoBarOff = kMmaBarOff + 16;
constexpr uint32_t kScoreDfreeBarOff = kScoreInfoBarOff + 16;
constexpr uint32_t kScoreStagedBarOff = kScoreDfreeBarOff + 16;
constexpr uint32_t kScoreTileROff = kScoreStagedBarOff + 16;
// Two one-shot mbarriers (phase 0 of each launch's SCORE): qimg (128 arrivals: every reader
// thread's stores of the index-Q image are complete, read back by the readers for the Q scale
// columns) and qready (4 arrivals, one per reader warp: the A image is published to the async proxy
// and the Q scale columns are in TMEM; the issuer waits it before the first MMA). The readers stage
// the Q image while the stagers already move the first two tiles.
constexpr uint32_t kScoreQImgBarOff = kScoreTileROff + 8;
constexpr uint32_t kScoreQReadyBarOff = kScoreQImgBarOff + 8;
static_assert(kTmemAddrOff + 4 <= kMmaBarOff && kScoreQReadyBarOff + 8 <= kAStage0,
              "SCORE control words below the operands");
constexpr uint32_t kScoreBlocksPerTile = kTileKeys / kRowsPerBlock; // 32
// (kScoreSplitMinTiles: the SCORE dispatch on the rank's tile count, defined with the lockstep
// loop's ScoreCta.)

// The per-token constants of a reader thread's token.
struct ScoreTok {
  int C;      // visible blocks of the token
  int nb, ne; // forced window [0, nb) u [ne, C)
  int split;  // TOPK split point of the token's local slots
  uint32_t *keys;
  uint32_t *gfine;
  uint32_t chist_s;
};
__device__ __forceinline__ void score_tok_prep(ScoreTok &s, const MegaArgs &args, uint8_t *arena,
                                               uint8_t *scratch, int t, int P) {
  s.C = (P + t + 1 + kBlockTokens - 1) / kBlockTokens;
  const ForcePlan fp = force_plan(s.C, args.idx_force_begin, args.idx_force_end);
  s.nb = fp.nb;
  s.ne = fp.ne;
  s.split = topk_split_point(blocks_below(s.C, args.rank));
  s.keys =
      reinterpret_cast<uint32_t *>(arena + arena::kIdxScores) + size_t(t) * kIdxInlineScoreBlocks;
  s.gfine = reinterpret_cast<uint32_t *>(arena + fine_hist_off(t, 0));
  s.chist_s = smem_u32(scratch + kScoreCoarseHistOff) + uint32_t(t) * (kTopkHalves * 1024u);
}
// Key of local slot j (global block 8 j + rank) of the token: forced blocks keep the sentinel key
// and are not counted; counted keys feed the private coarse row (smem) and the compact fine row
// (arena) of the token's TOPK half.
__device__ __forceinline__ void score_tok_store(const ScoreTok &s, int rank, float v, int j,
                                                bool pub) {
  const int b = kWorld * j + rank;
  const bool forced = b < s.nb || b >= s.ne;
  const bool valid = b < s.C;
  const uint32_t key = f32_desc_key(v);
  if (pub)
    s.keys[j] = forced ? 0xff800000u : key;
  if (pub && valid && !forced) {
    const int half = j >= s.split ? 1 : 0;
    red_shared_add(s.chist_s + uint32_t(half) * 1024u + (key >> 24) * 4u, 1u);
    red_relaxed_gpu_add(s.gfine + half * kFineCompactBins + ((key >> 16) & kFineCompactMask), 1u);
  }
}

// B tile of the round by the four stager warps: warp s moves the 8-row groups g = s + 4 k (k =
// 0..3), lane l row 8 g + (l & 7) and K32 chunk ((l & 7) / 2 + l / 8) & 3. Each quarter-warp phase
// of a 16-B access then touches eight distinct 16-B bank groups on the load (4 row + chunk mod 8)
// and on the store ((row & 7)): no bank conflicts.
__device__ __forceinline__ void score_stage_tile_q(uint32_t slot_s, uint32_t b_s, int lane, int s) {
  const int r8 = lane & 7, kc = ((r8 >> 1) + (lane >> 3)) & 3;
  uint4 v[4];
#pragma unroll
  for (int k = 0; k < 4; ++k)
    v[k] = lds_128(slot_s + uint32_t(8 * (s + 4 * k) + r8) * 64u + uint32_t(kc) * 16u);
#pragma unroll
  for (int k = 0; k < 4; ++k)
    sts_128(b_s + uint32_t(kc) * kOpLbo + uint32_t(s + 4 * k) * kOpSbo + uint32_t(r8) * 16u, v[k]);
  fence_proxy_async();
}
// Group-16 UE4M3 scale words of 128 rows (8 B per row: groups 0..7) into TMEM lane quarter s for
// both K = 64 steps: column 4 step + c holds the step's word of row 32 c + lane (the layout of
// score_stage_scales).
__device__ __forceinline__ void score_stage_scales_quarter(uint32_t src_s, uint32_t taddr, int lane,
                                                           int s) {
  uint32_t v0[4], v1[4];
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const uint2 w = lds_64(src_s + uint32_t(32 * c + lane) * 8u);
    v0[c] = w.x;
    v1[c] = w.y;
  }
  const uint32_t ta = taddr + ((uint32_t(s) * 32u) << 16);
  asm volatile("tcgen05.st.sync.aligned.32x32b.x4.b32 [%0], {%1,%2,%3,%4};" ::"r"(ta), "r"(v0[0]),
               "r"(v0[1]), "r"(v0[2]), "r"(v0[3])
               : "memory");
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x4.b32 [%0], {%1,%2,%3,%4};" ::"r"(ta + kTmemSfStepCols),
      "r"(v1[0]), "r"(v1[1]), "r"(v1[2]), "r"(v1[3])
      : "memory");
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
  tcgen05_fence_before_sync();
}

// SCORE set-up of a CTA that scores at least one tile (all 256 consumer threads): the TMEM
// allocation, the round mbarriers, the cleared private coarse rows, the histogram clear seen, the Q
// image assembled from every rank's Q row records.
__device__ __forceinline__ void score_prep_split(uint8_t *arena, uint8_t *scratch, uint32_t a_s,
                                                 uint32_t epoch, uint32_t epoch_b, int tid,
                                                 int warp, bool stage_q) {
  const uint32_t scratch_s = smem_u32(scratch);
  if (warp == 0)
    tmem_alloc_512(scratch_s + kTmemAddrOff);
  if (tid == 0) {
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      mbar_init(scratch_s + kMmaBarOff + 8u * q, 1);
      mbar_init(scratch_s + kScoreInfoBarOff + 8u * q, 1);
      mbar_init(scratch_s + kScoreDfreeBarOff + 8u * q, kScoreReadWarps);
      mbar_init(scratch_s + kScoreStagedBarOff + 8u * q, kScoreStageWarps);
    }
    mbar_init(scratch_s + kScoreQImgBarOff, kScoreReadWarps * 32);
    mbar_init(scratch_s + kScoreQReadyBarOff, kScoreReadWarps);
    mbar_fence_init();
  }
  const uint32_t chist_s = scratch_s + kScoreCoarseHistOff;
  static_assert(kScoreCoarseHistBytes == 4u * 16u * kConsumerThreads,
                "16 coarse words per consumer thread");
#pragma unroll
  for (int k = 0; k < 4; ++k)
    sts_128(chist_s + 16u * uint32_t(tid + k * kConsumerThreads), make_uint4(0u, 0u, 0u, 0u));
  consumer_sync();
  tcgen05_fence_after_sync();
  // the histogram rows are cleared (kCntHistReady) before any reader's reds. The index-Q image: a
  // queue CTA reaches its SCORE while the eight ranks' Q records are still in flight (its first
  // tiles were copied during its PROJ), so its readers stage the image after the role split,
  // concurrently with the stagers' first tiles (score_readers_stage_q); an OPROJ helper joins after
  // the records have landed and stages it here, with all consumers, while its producer's first
  // claim and copy are in flight.
  if (tid == 0)
    Counter::at(arena, kCntHistReady).spin(uint32_t(kIdxCtas) * epoch_b);
  if (stage_q)
    score_stage_q_image(arena, epoch, a_s, tid);
  consumer_sync();
}

// The private coarse rows [token][half][256] (smem) added into the arena rows of the same layout
// (nonzero bins).
__device__ __forceinline__ void score_flush_coarse_all(uint8_t *arena, uint32_t chist_s, int tid) {
  uint32_t *g = reinterpret_cast<uint32_t *>(arena + kHistArenaOff);
  static_assert(coarse_hist_off(1, 0) - coarse_hist_off(0, 0) == kTopkHalves * 1024u,
                "the arena coarse rows are token-major [token][half][256] like the private rows");
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int w = 4 * (tid + k * kConsumerThreads);
    const uint4 v = lds_128(chist_s + uint32_t(w) * 4u);
    if (v.x != 0u)
      red_relaxed_gpu_add(g + w + 0, v.x);
    if (v.y != 0u)
      red_relaxed_gpu_add(g + w + 1, v.y);
    if (v.z != 0u)
      red_relaxed_gpu_add(g + w + 2, v.z);
    if (v.w != 0u)
      red_relaxed_gpu_add(g + w + 3, v.w);
  }
}

// Stager warp s (0..3) from ring item `item` (its tile already seen >= 0 by the caller) to the
// terminal item; returns the number of rounds (tiles) issued. Thread 0 issues every round once the
// four warps staged it and the readers freed its D buffer (round r - 2).
__device__ __forceinline__ int score_stagers(const RingI &ring, uint32_t item, const int *tile_q,
                                             uint32_t scratch_s, uint32_t a_s, uint32_t tmem,
                                             int lane, int s) {
  constexpr uint32_t kIdesc = idesc_nvf4(kTileKeys);
  const uint32_t mma_s = scratch_s + kMmaBarOff, info_s = scratch_s + kScoreInfoBarOff;
  const uint32_t dfree_s = scratch_s + kScoreDfreeBarOff, staged_s = scratch_s + kScoreStagedBarOff;
  const uint32_t tile_r_s = scratch_s + kScoreTileROff;
  const uint32_t b0_s = a_s + kQImgBytes;
  const uint64_t qdesc = smem_desc_kmajor(a_s);
  const bool issuer = s == 0 && lane == 0;
  int r = 0;
#pragma unroll 1
  for (;; ++r, ++item) {
    const uint32_t slot = item & (kIdxRingSlots - 1);
    const uint32_t q = uint32_t(r & 1);
    mbar_wait(ring.full_s + slot * 8u, (item >> 3) & 1u);
    const int tile = tile_q[slot];
    if (tile < 0) {
      // the terminal item (not released): the readers learn the end through tile_r[q] = -1
      if (issuer) {
        if (r >= 2)
          mbar_wait(dfree_s + 8u * q, uint32_t((r - 2) >> 1) & 1u);
        sts_u32(tile_r_s + 4u * q, 0xffffffffu);
        mbar_arrive(info_s + 8u * q);
      }
      __syncwarp();
      break;
    }
    if (r >= 2)
      mbar_wait(mma_s + 8u * q,
                uint32_t((r - 2) >> 1) & 1u); // MMA r - 2 has read B[q] and the tile scales q
    __syncwarp();                             // the warp-collective tcgen05.st below runs converged
    tcgen05_fence_after_sync(); // the scale stores below follow MMA r - 2's reads of the same
                                // columns
    const uint32_t slot_s = ring.ring_s + slot * kIdxRingSlotBytes;
    const uint32_t bq_s = b0_s + q * kBTileBytes;
    const uint32_t sfa = tmem + kTmemSfbCol + q * kTmemSfbStride; // tile scales: the A operand's
    score_stage_tile_q(slot_s, bq_s, lane, s);
    score_stage_scales_quarter(slot_s + kTileScaleOff, sfa, lane, s);
    __syncwarp();
    if (lane == 0) {
      mbar_arrive_count(ring.empty_s + slot * 8u,
                        uint32_t(kConsumerThreads / kScoreStageWarps)); // the warp's share
      mbar_arrive(staged_s + 8u * q);
    }
    if (s == 0) {
      if (lane == 0) {
        mbar_wait(staged_s + 8u * q, uint32_t(r >> 1) & 1u);
        if (r >= 2)
          mbar_wait(dfree_s + 8u * q, uint32_t((r - 2) >> 1) & 1u);
        if (r == 0)
          mbar_wait(scratch_s + kScoreQReadyBarOff, 0u); // the index-Q image and its scale
                                                         // columns (the readers)
        sts_u32(tile_r_s + 4u * q, uint32_t(tile));
        fence_proxy_async();
        tcgen05_fence_after_sync();
        const uint64_t adesc = smem_desc_kmajor(bq_s);
        const uint32_t d = tmem + q * kTmemDStride;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks)
          umma_nvf4(d, adesc + kDescKStep * ks, qdesc + kDescKStep * ks, kIdesc,
                    sfa + kTmemSfStepCols * ks, tmem + kTmemSfaCol + kTmemSfStepCols * ks, ks != 0);
        umma_commit(mma_s + 8u * q);
        mbar_arrive(info_s + 8u * q);
      }
      __syncwarp();
    }
  }
  return r;
}

// Readout of one round by reader warp 4 + s (TMEM lane quarter s = key rows 32 s .. 32 s + 31): two
// passes of four tokens; per token the max over its 16 heads in registers, the token's own block
// and later ones masked (-inf), then the max over the block's four centroid lanes as a
// reduce-scatter (lane c of a group keeps token 4 p + 2 (c & 1) + (c >> 1)), times RN(1/sqrt(128)),
// the key of local slot j for that token.
__device__ __forceinline__ void score_read_round(const ScoreTok (&tk)[2], uint32_t taddr, int rank,
                                                 int P, int tile, int nloc, int lane, int s) {
  const int j = tile * int(kScoreBlocksPerTile) + 8 * s + (lane >> 2);
  const int b = kWorld * j + rank;
  const bool up1 = (lane & 1) != 0, up2 = (lane & 2) != 0;
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    float r[4][16];
#pragma unroll
    for (int i = 0; i < 4; ++i)
      tmem_ld16(taddr + uint32_t(64 * p + 16 * i), r[i]);
    tmem_ld_wait();
    float m[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float h = fmax16f(r[i]);
      m[i] = b < (P + 4 * p + i) / kBlockTokens ? h : -INFINITY;
    }
    const float n0 = fmaxf(up1 ? m[2] : m[0], __shfl_xor_sync(kFull, up1 ? m[0] : m[2], 1));
    const float n1 = fmaxf(up1 ? m[3] : m[1], __shfl_xor_sync(kFull, up1 ? m[1] : m[3], 1));
    const float f = fmaxf(up2 ? n1 : n0, __shfl_xor_sync(kFull, up2 ? n0 : n1, 2));
    score_tok_store(tk[p], rank, score_zero_lse_v(f), j, j < nloc);
  }
}

// Reader warp 4 + s: every round until the stagers publish the end; returns the number of rounds
// read. The four reader warps (rt = 0..127, quarter s) stage the index-Q image from the eight
// ranks' records (6 records per thread, generic stores + fence.proxy.async), arrive on qimg and
// wait for all 128 threads' stores, then store the image's scale words of their TMEM lane quarter
// (wait::st, fence::before_thread_sync) and arrive on qready.
__device__ __forceinline__ void score_readers_stage_q(const uint8_t *arena, uint32_t epoch,
                                                      uint32_t scratch_s, uint32_t a_s,
                                                      uint32_t tmem, int rt, int lane, int s,
                                                      bool poll) {
  const uint32_t qimg_s = scratch_s + kScoreQImgBarOff;
  if (poll) { // CTA-uniform (a queue CTA); otherwise the prep staged the image behind a consumer
              // barrier
    score_stage_q_image<kScoreReadWarps * 32>(arena, epoch, a_s, rt);
    __syncwarp();
    if (lane == 0)
      mbar_arrive_count(qimg_s, 32u);
    mbar_wait(qimg_s, 0u);
  }
  __syncwarp(); // the warp-collective tcgen05.st below runs converged
  score_stage_scales_quarter(a_s + kQImgScaleOff, tmem + kTmemSfaCol, lane,
                             s); // index-Q scales: the B operand's
  __syncwarp();
  if (lane == 0)
    mbar_arrive(scratch_s + kScoreQReadyBarOff);
}
__device__ __forceinline__ int score_readers(const ScoreTok (&tk)[2], uint32_t scratch_s,
                                             uint32_t tmem, int rank, int P, int nloc, int lane,
                                             int s) {
  const uint32_t mma_s = scratch_s + kMmaBarOff, info_s = scratch_s + kScoreInfoBarOff;
  const uint32_t dfree_s = scratch_s + kScoreDfreeBarOff, tile_r_s = scratch_s + kScoreTileROff;
  int r = 0;
#pragma unroll 1
  for (;; ++r) {
    const uint32_t q = uint32_t(r & 1);
    mbar_wait(info_s + 8u * q, uint32_t(r >> 1) & 1u);
    const int tile = int(lds_u32(tile_r_s + 4u * q));
    if (tile < 0)
      break;
    mbar_wait(mma_s + 8u * q, uint32_t(r >> 1) & 1u);
    __syncwarp(); // the warp-collective tcgen05.ld below runs converged
    tcgen05_fence_after_sync();
    score_read_round(tk, tmem + ((uint32_t(s) * 32u) << 16) + q * kTmemDStride, rank, P, tile, nloc,
                     lane, s);
    tcgen05_fence_before_sync();
    __syncwarp();
    if (lane == 0)
      mbar_arrive(dfree_s + 8u * q);
  }
  return r;
}

// SCORE of SCORE CTA sc_cta (112..147): the local tiles its producer claims (tile_q[slot] names the
// ring item's tile, -1 ends the stream) against the complete Q image, stagers and readers decoupled
// (above); keys and histogram counts of every local block, then the CTA's tile count added to
// kCntScoreDone (zeroed by the histogram clear; the TOPK waits for the rank's tile count, so a CTA
// that scored nothing holds nobody back). A CTA likely to receive a tile (an index queue CTA whose
// queue index lies below the rank's tile count; an OPROJ helper when the tiles outnumber the SCORE
// CTAs) sets up before its first item arrives; the others set up on their first tile, so a CTA that
// claims none only waits for the terminal item.
__device__ __forceinline__ void consumer_score(const MegaArgs &args, uint8_t *arena,
                                               const RingI &ring, ConsumerI &cons, uint8_t *scratch,
                                               const int *tile_q, int sc_cta, uint32_t epoch,
                                               uint32_t epoch_b, int P, int tid, int lane,
                                               int warp) {
  const int ntiles = ntiles_local(P, args.rank);
  if (ntiles < kScoreSplitMinTiles) {
    consumer_score_lockstep(args, arena, ring, cons, scratch, tile_q, sc_cta, epoch, epoch_b, P,
                            tid, lane, warp);
    return;
  }
  const int nloc = nblocks_local(P, args.rank);
  const uint32_t scratch_s = smem_u32(scratch);
  const uint32_t a_s = (scratch_s + kAStage0 + 1023u) & ~1023u;
  const bool q_in_prep = sc_cta < kIdxCta0; // helpers: Q image in the prep; queue CTAs: by the
                                            // readers after the split
  uint32_t tmem = 0u;
  bool prepped = false;
  if (sc_cta >= kIdxCta0 ? sc_cta - kIdxCta0 < ntiles : ntiles >= kScoreCtas) {
    score_prep_split(arena, scratch, a_s, epoch, epoch_b, tid, warp, q_in_prep);
    tmem = lds_u32(scratch_s + kTmemAddrOff);
    prepped = true;
  }
  // the first item, seen by every consumer: the terminal one means the CTA scores nothing
  const uint32_t item0 = cons.item;
  const uint32_t slot0 = item0 & (kIdxRingSlots - 1);
  mbar_wait(ring.full_s + slot0 * 8u, (item0 >> 3) & 1u);
  const int tile0 = tile_q[slot0];
  consumer_sync(); // every consumer has read the item's tile word before the stagers can release
                   // the slot
  int rounds = 0;
  if (tile0 >= 0) {
    if (!prepped) {
      score_prep_split(arena, scratch, a_s, epoch, epoch_b, tid, warp, q_in_prep);
      tmem = lds_u32(scratch_s + kTmemAddrOff);
      prepped = true;
    }
    if (warp < kScoreStageWarps) {
      rounds = score_stagers(ring, item0, tile_q, scratch_s, a_s, tmem, lane, warp);
    } else {
      score_readers_stage_q(arena, epoch, scratch_s, a_s, tmem, tid - kScoreStageWarps * 32, lane,
                            warp - kScoreStageWarps, !q_in_prep);
      const int ta = 2 * (lane & 1) + ((lane >> 1) & 1); // the pass-0 token of the lane
                                                         // (score_read_round)
      ScoreTok tk[2];
      score_tok_prep(tk[0], args, arena, scratch, ta, P);
      score_tok_prep(tk[1], args, arena, scratch, ta + 4, P);
      rounds =
          score_readers(tk, scratch_s, tmem, args.rank, P, nloc, lane, warp - kScoreStageWarps);
    }
  }
  cons.item = item0 + uint32_t(rounds); // the terminal item is never released
  if (prepped) {
    consumer_sync();
    score_flush_coarse_all(arena, scratch_s + kScoreCoarseHistOff, tid);
    consumer_sync();
    if (tid == 0) {
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        mbar_inval(scratch_s + kMmaBarOff + 8u * q);
        mbar_inval(scratch_s + kScoreInfoBarOff + 8u * q);
        mbar_inval(scratch_s + kScoreDfreeBarOff + 8u * q);
        mbar_inval(scratch_s + kScoreStagedBarOff + 8u * q);
      }
      mbar_inval(scratch_s + kScoreQImgBarOff);
      mbar_inval(scratch_s + kScoreQReadyBarOff);
      if (rounds > 0)
        red_release_gpu_add(Counter::at(arena, kCntScoreDone).word, uint32_t(rounds));
    }
    if (warp == 0) {
      tcgen05_fence_after_sync();
      tmem_dealloc_512(tmem);
    }
  } else if (sc_cta == kIdxCta0 && ntiles == 0) {
    // A rank without local tiles still consumes the call's Q records (one CTA): every rank's call
    // then ends after every rank's QKFIN, which keeps a rank's lead below two calls and the two
    // inbox banks free of overwrites.
    score_stage_q_image(arena, epoch, a_s, tid);
  }
}

// =================================================================================================
// Local TOPK (radix select over this rank's keys of the token), candidate exchange and the
// identical merge.
// =================================================================================================
__device__ __forceinline__ uint32_t block_excl_sum(uint32_t v, uint32_t &total, uint32_t *wsum,
                                                   int lane, int warp) {
  uint32_t incl = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const uint32_t p = __shfl_up_sync(kFull, incl, o);
    if (lane >= o)
      incl += p;
  }
  if (lane == 31)
    wsum[warp] = incl;
  consumer_sync();
  if (warp == 0) {
    const uint32_t ws = lane < kConsumerWarps ? wsum[lane] : 0u;
    uint32_t wi = ws;
#pragma unroll
    for (int o = 1; o < kConsumerWarps; o <<= 1) {
      const uint32_t p = __shfl_up_sync(kFull, wi, o);
      if (lane >= o)
        wi += p;
    }
    if (lane < kConsumerWarps)
      wsum[lane] = wi - ws;
    if (lane == kConsumerWarps - 1)
      wsum[kConsumerWarps] = wi;
  }
  consumer_sync();
  total = wsum[kConsumerWarps];
  return wsum[warp] + incl - v;
}

__device__ __forceinline__ void digit_select_warp(const int *hist, int rank, int &out_digit,
                                                  int &out_rank, int lane) {
  int c[8], tot = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    c[j] = hist[255 - 8 * lane - j];
    tot += c[j];
  }
  int incl = tot;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int p = __shfl_up_sync(kFull, incl, o);
    if (lane >= o)
      incl += p;
  }
  const int wl = __ffs(__ballot_sync(kFull, incl >= rank)) - 1;
  int r = rank - (__shfl_sync(kFull, incl, wl) - __shfl_sync(kFull, tot, wl));
  int digit = -1;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int cj = __shfl_sync(kFull, c[j], wl);
    if (digit < 0) {
      if (r <= cj)
        digit = 255 - 8 * wl - j;
      else
        r -= cj;
    }
  }
  out_digit = digit;
  out_rank = r;
}

__device__ __forceinline__ void digit_select_warp_coal_alias(const uint32_t *__restrict__ g,
                                                             int rank, int &out_digit,
                                                             int &out_rank, int &out_pop,
                                                             int &out_alias, int lane) {
  int v[8];
#pragma unroll
  for (int j = 0; j < 8; ++j)
    v[j] = int(__ldcg(g + 32 * j + lane));
  int R[8];
#pragma unroll
  for (int j = 0; j < 8; ++j)
    R[j] = __reduce_add_sync(kFull, v[j]);
  int jsel = 0, before = 0, rowcum = 0;
#pragma unroll
  for (int j = 7; j >= 0; --j) {
    if (rowcum < rank && rowcum + R[j] >= rank) {
      jsel = j;
      before = rowcum;
    }
    rowcum += R[j];
  }
  const int rprime = rank - before;
  int w = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j)
    if (j == jsel)
      w = v[j];
  int suffix = w;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int p = __shfl_down_sync(kFull, suffix, o);
    if (lane + o < 32)
      suffix += p;
  }
  const uint32_t hit = __ballot_sync(kFull, suffix >= rprime);
  const int lsel = 31 - __clz(hit);
  const int vsel = __shfl_sync(kFull, w, lsel);
  const int ssel = __shfl_sync(kFull, suffix, lsel);
  out_digit = 32 * jsel + lsel;
  out_rank = rprime - (ssel - vsel);
  out_pop = vsel;
  int same = 0;
  if ((lane & 7) == (out_digit & 7)) {
#pragma unroll
    for (int j = 0; j < 8; ++j)
      same += v[j];
  }
  out_alias = int(__reduce_add_sync(kFull, uint32_t(same))) - vsel;
}

// Histogram of digit (key >> shift) & 255 over the local radix members among the staged keys (row
// index i < n is local slot slot0 + i) whose key prefix above the digit equals prefix (shift < 24).
__device__ __forceinline__ void topk_digit_hist(const uint32_t *row, int slot0, int n,
                                                const ForcePlan &fp, int rank, int shift,
                                                uint32_t prefix, int *hist, int *whist, int tid,
                                                int lane, int warp) {
  const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
  uint4 *whist4 = reinterpret_cast<uint4 *>(whist);
  whist4[tid] = zero;
  whist4[tid + kConsumerThreads] = zero;
  consumer_sync();
  int *wh = whist + warp * 256;
  const bool filter = shift < 24;
  if (n >= 4 * kConsumerThreads) {
    const int nvec = n >> 2;
#pragma unroll 1
    for (int vi = tid; vi < nvec; vi += kConsumerThreads) {
      const uint4 key = reinterpret_cast<const uint4 *>(row)[vi];
      const uint32_t value[4] = {key.x, key.y, key.z, key.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int i = 4 * vi + j;
        if (member_local(slot0 + i, fp, rank)) {
          const uint32_t k = value[j];
          if (!filter || (k >> (shift + 8)) == prefix)
            atomicAdd(wh + int((k >> shift) & 255u), 1);
        }
      }
    }
    for (int i = (nvec << 2) + tid; i < n; i += kConsumerThreads) {
      if (member_local(slot0 + i, fp, rank)) {
        const uint32_t k = row[i];
        if (!filter || (k >> (shift + 8)) == prefix)
          atomicAdd(wh + int((k >> shift) & 255u), 1);
      }
    }
  } else {
#pragma unroll 1
    for (int base = warp * 32; base < n; base += kConsumerWarps * 32) {
      const int i = base + lane;
      if (i < n && member_local(slot0 + i, fp, rank)) {
        const uint32_t k = row[i];
        if (!filter || (k >> (shift + 8)) == prefix)
          atomicAdd(wh + int((k >> shift) & 255u), 1);
      }
    }
  }
  consumer_sync();
  int total = 0;
#pragma unroll
  for (int w = 0; w < kConsumerWarps; ++w)
    total += whist[w * 256 + tid];
  hist[tid] = total;
  consumer_sync();
}

// digit_select_warp over a 256-bin shared-memory histogram with conflict-free loads (lane l holds
// bins 32 j + l).
__device__ __forceinline__ void digit_select_warp_coal_smem(const int *hist, int rank,
                                                            int &out_digit, int &out_rank,
                                                            int &out_pop, int lane) {
  int v[8];
#pragma unroll
  for (int j = 0; j < 8; ++j)
    v[j] = hist[32 * j + lane];
  int R[8];
#pragma unroll
  for (int j = 0; j < 8; ++j)
    R[j] = __reduce_add_sync(kFull, v[j]);
  int jsel = 0, before = 0, rowcum = 0;
#pragma unroll
  for (int j = 7; j >= 0; --j) {
    if (rowcum < rank && rowcum + R[j] >= rank) {
      jsel = j;
      before = rowcum;
    }
    rowcum += R[j];
  }
  const int rprime = rank - before;
  int w = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j)
    if (j == jsel)
      w = v[j];
  int suffix = w;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int p = __shfl_down_sync(kFull, suffix, o);
    if (lane + o < 32)
      suffix += p;
  }
  const uint32_t hit = __ballot_sync(kFull, suffix >= rprime);
  const int lsel = 31 - __clz(hit);
  const int vsel = __shfl_sync(kFull, w, lsel);
  const int ssel = __shfl_sync(kFull, suffix, lsel);
  out_digit = 32 * jsel + lsel;
  out_rank = rprime - (ssel - vsel);
  out_pop = vsel;
}

__device__ __forceinline__ void topk_select_digit(const int *hist, int rank, int shift, int *misc,
                                                  int lane, int warp) {
  if (warp == 0) {
    int d, r;
    digit_select_warp(hist, rank, d, r, lane);
    if (lane == 0) {
      misc[0] = (misc[0] << 8) | d;
      misc[1] = shift;
      misc[2] = r;
      misc[3] = hist[d];
    }
  }
  consumer_sync();
}

__device__ __forceinline__ void topk_refine(const uint32_t *row, int slot0, int n,
                                            const ForcePlan &fp, int rank, int *hist, int *whist,
                                            int *misc, int tid, int lane, int warp) {
#pragma unroll 1
  for (int shift = 8; shift >= 0; shift -= 8) {
    if (misc[2] >= misc[3])
      break;
    topk_digit_hist(row, slot0, n, fp, rank, shift, uint32_t(misc[0]), hist, whist, tid, lane,
                    warp);
    topk_select_digit(hist, misc[2], shift, misc, lane, warp);
  }
}

// Exact threshold inside the 16-bit prefix (misc[0] = the prefix P, misc[1] = 16, misc[2] = r,
// misc[3] = pop: the threshold is the r-th largest of the pop radix members whose key has the
// prefix P): when r < pop and pop <= kTopkTieMax, those members' full keys are collected (one pass
// over the staged row, any order) and ranked pairwise: the member whose key K has gt keys above it
// and eq keys equal to it with gt < r <= gt + eq gives the threshold K at shift 0 with r - gt of
// its equal keys taken, which is exactly the state the two refine passes reach (the selected set is
// the top needed by (key descending, slot ascending) either way). One writer: the smallest row
// index among the keys equal to K. Returns false (nothing changed) when the radix refine passes
// must run instead.
constexpr int kTopkTieMax = 256;
static_assert(kWHistOff + 2 * kTopkTieMax * 4 <= kIdsOff,
              "the tie keys and rows fit the warp-histogram rows");
__device__ __forceinline__ bool topk_refine_ties(const uint32_t *row, int slot0, int n,
                                                 const ForcePlan &fp, int rank, int *misc,
                                                 uint8_t *scratch, int tid) {
  const int r = misc[2], pop = misc[3];
  if (misc[1] != 16 || r >= pop || pop > kTopkTieMax)
    return false;
  const uint32_t prefix = uint32_t(misc[0]);
  uint32_t *lkey = reinterpret_cast<uint32_t *>(scratch + kWHistOff);
  int *lidx = reinterpret_cast<int *>(scratch + kWHistOff + kTopkTieMax * 4);
  int *cnt = misc + 6; // zeroed with misc at the TOPK start
  if (n >= 4 * kConsumerThreads) {
    const int nvec = n >> 2;
#pragma unroll 1
    for (int vi = tid; vi < nvec; vi += kConsumerThreads) {
      const uint4 key = reinterpret_cast<const uint4 *>(row)[vi];
      const uint32_t value[4] = {key.x, key.y, key.z, key.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int i = 4 * vi + j;
        if ((value[j] >> 16) == prefix && member_local(slot0 + i, fp, rank)) {
          const int at = atomicAdd(cnt, 1);
          if (at < kTopkTieMax) {
            lkey[at] = value[j];
            lidx[at] = i;
          }
        }
      }
    }
    for (int i = (nvec << 2) + tid; i < n; i += kConsumerThreads) {
      const uint32_t k = row[i];
      if ((k >> 16) == prefix && member_local(slot0 + i, fp, rank)) {
        const int at = atomicAdd(cnt, 1);
        if (at < kTopkTieMax) {
          lkey[at] = k;
          lidx[at] = i;
        }
      }
    }
  } else {
#pragma unroll 1
    for (int i = tid; i < n; i += kConsumerThreads) {
      const uint32_t k = row[i];
      if ((k >> 16) == prefix && member_local(slot0 + i, fp, rank)) {
        const int at = atomicAdd(cnt, 1);
        if (at < kTopkTieMax) {
          lkey[at] = k;
          lidx[at] = i;
        }
      }
    }
  }
  consumer_sync();
  const int nl = min(*cnt, kTopkTieMax); // == pop
  if (tid < nl) {
    const uint32_t ke = lkey[tid];
    const int ie = lidx[tid];
    int gt = 0, eq = 0, eq_before = 0;
#pragma unroll 4
    for (int f = 0; f < nl; ++f) {
      const uint32_t key_f = lkey[f];
      gt += int(key_f > ke);
      if (key_f == ke) {
        ++eq;
        eq_before += int(lidx[f] < ie);
      }
    }
    if (eq_before == 0 && gt < r && r <= gt + eq) {
      misc[0] = int(ke);
      misc[1] = 0;
      misc[2] = r - gt;
      misc[3] = eq;
    }
  }
  consumer_sync();
  return true;
}

__device__ __forceinline__ void topk_classify(uint32_t key, uint32_t thr, int shift, bool &sure,
                                              bool &eq) {
  const uint32_t kp = key >> shift;
  sure = kp > thr;
  eq = kp == thr;
}

__device__ __forceinline__ void topk_pass12_compact(const uint32_t *__restrict__ ghist,
                                                    const uint32_t *row, int slot0, int count,
                                                    const ForcePlan &fp, int rank, int needed,
                                                    uint8_t *scratch, int *hist, int *whist,
                                                    int *misc, int tid, int lane, int warp) {
  if (warp == 0 && needed > 0) {
    int d1, r1, pop1, alias;
    digit_select_warp_coal_alias(ghist, needed, d1, r1, pop1, alias, lane);
    if (lane == 0) {
      misc[0] = d1;
      misc[1] = 24;
      misc[2] = r1;
      misc[3] = pop1;
      misc[5] = alias != 0 ? 1 : 0;
    }
  }
  if (tid == 0)
    mbar_wait(smem_u32(misc + 18), 0u);
  consumer_sync();
  if (needed > 0) {
    if (misc[5] == 0) {
      const int *frow =
          reinterpret_cast<const int *>(scratch + kFineStageOff) + ((misc[0] & 7) << 8);
      topk_select_digit(frow, misc[2], 16, misc, lane, warp);
    } else {
      topk_digit_hist(row, slot0, count, fp, rank, 16, uint32_t(misc[0]), hist, whist, tid, lane,
                      warp);
      topk_select_digit(hist, misc[2], 16, misc, lane, warp);
    }
  }
}

__device__ __forceinline__ void topk_stage_fine_compact(const uint8_t *arena, int t, int half,
                                                        uint32_t bar, uint8_t *scratch) {
  bulk_g2s(smem_u32(scratch + kFineStageOff), arena + fine_hist_off(t, half), kFineCompactTokBytes,
           bar);
}

// TOPK of a token whose radix members are all selected (needed == members, e.g. a token with few
// local blocks): the selection is the members' contiguous slot range [a, b) (ascending); after
// every local tile is scored the key row is staged at kKeysOff (the callers read the keys of
// ids[]), ids[0 .. needed) = a, a + 1, ...
__device__ __forceinline__ void
topk_select_all_members(uint8_t *arena, const uint32_t *__restrict__ scores_t, int slot0, int count,
                        int mem_a, int needed, uint8_t *scratch, int P, int rank, int tid) {
  int *ids = reinterpret_cast<int *>(scratch + kIdsOff);
  int *misc = reinterpret_cast<int *>(scratch + kMiscOff);
  if (tid == 0) {
    const uint32_t bar = smem_u32(misc + 18);
    mbar_init(bar, 1);
    mbar_fence_init();
    Counter::at(arena, kCntScoreDone).spin(uint32_t(ntiles_local(P, rank)));
    fence_proxy_async_global();
    const uint32_t bytes = (uint32_t(count) * 4u + 15u) & ~15u;
    mbar_arrive_expect_tx(bar, bytes);
    bulk_g2s(smem_u32(scratch + kKeysOff), scores_t + slot0, bytes, bar);
    mbar_wait(bar, 0u);
  }
  if (tid < needed)
    ids[tid] = mem_a + tid;
  consumer_sync();
}
__device__ __forceinline__ bool topk_all_members(const ForcePlan &fp, int rank, int slot0,
                                                 int count, int needed, int &mem_a) {
  mem_a = max(slot0, blocks_below(fp.nb, rank));
  const int mem_b = min(slot0 + count, blocks_below(fp.ne, rank));
  return needed == max(mem_b - mem_a, 0);
}

// Radix select of the needed best local radix members of token t among its local slots [slot0,
// slot0 + count) (TOPK half `half` of the token; after every local tile is scored (kCntScoreDone =
// the rank's tile count), the half's coarse histogram from the arena, its compact fine row staged,
// its keys staged at kKeysOff): sure = prefix above the threshold, equal = at the threshold, taken
// in ascending slot order; forced blocks are never members. Output: ids[0 .. needed) = the selected
// local slots in ascending order (smem kIdsOff).
__device__ __forceinline__ void
topk_select_local(uint8_t *arena, const uint32_t *__restrict__ scores_t, int t, int half, int slot0,
                  int count, const ForcePlan &fp, int rank, int needed, uint8_t *scratch, int P,
                  int tid, int lane, int warp) {
  const uint32_t *row = reinterpret_cast<const uint32_t *>(scratch + kKeysOff);
  int *hist = reinterpret_cast<int *>(scratch + kHistOff);
  int *whist = reinterpret_cast<int *>(scratch + kWHistOff);
  int *ids = reinterpret_cast<int *>(scratch + kIdsOff);
  int *misc = reinterpret_cast<int *>(scratch + kMiscOff);
  uint32_t *wsum = reinterpret_cast<uint32_t *>(misc + 8);
  uint32_t *ghist = reinterpret_cast<uint32_t *>(arena + coarse_hist_off(t, half));
  if (warp == 0) {
    if (lane == 0) {
      misc[0] = 0;
      misc[1] = 16;
      misc[2] = needed;
      misc[3] = 0;
      misc[5] = 0;
      misc[6] = 0;
      mbar_init(smem_u32(misc + 18), 1);
      mbar_fence_init();
      Counter::at(arena, kCntScoreDone).spin(uint32_t(ntiles_local(P, rank)));
    }
    __syncwarp();
  }
  if (tid == 0) {
    const uint32_t bar = smem_u32(misc + 18);
    fence_proxy_async_global();
    const uint32_t bytes = (uint32_t(count) * 4u + 15u) & ~15u;
    mbar_arrive_expect_tx(bar, bytes + kFineCompactTokBytes);
    bulk_g2s(smem_u32(scratch + kKeysOff), scores_t + slot0, bytes, bar);
    topk_stage_fine_compact(arena, t, half, bar, scratch);
  }
  topk_pass12_compact(ghist, row, slot0, count, fp, rank, needed, scratch, hist, whist, misc, tid,
                      lane, warp);
  if (needed > 0 && !topk_refine_ties(row, slot0, count, fp, rank, misc, scratch, tid))
    topk_refine(row, slot0, count, fp, rank, hist, whist, misc, tid, lane, warp);
  const uint32_t thr = uint32_t(misc[0]);
  const int shift = misc[1];
  const int equal_needed = max(misc[2], 0);
  const bool take_all_equal = equal_needed >= misc[3];

  // Every thread classifies up to 64 consecutive local slots (16384 slots / 256 threads).
  static_assert(kMaxBlocks / kConsumerThreads <= 64, "one 64-bit mask per thread covers its slots");
  // An odd run per thread (within the 64-bit masks) puts the 32 lanes' j-th keys into 32 distinct
  // banks.
  const int items0 = (count + kConsumerThreads - 1) / kConsumerThreads;
  const int items = items0 < 64 ? (items0 | 1) : items0;
  const int i0 = tid * items;
  const int nitem = max(0, min(items, count - i0));
  uint64_t sure_mask = 0u, eq_mask = 0u;
#pragma unroll 4
  for (int j = 0; j < nitem; ++j) {
    const int i = i0 + j;
    bool sure = false, eq = false;
    if (needed > 0 && member_local(slot0 + i, fp, rank))
      topk_classify(row[i], thr, shift, sure, eq);
    const uint64_t bit = uint64_t(1) << j;
    if (sure)
      sure_mask |= bit;
    if (eq)
      eq_mask |= bit;
  }
  const uint32_t packed = (uint32_t(__popcll(sure_mask)) << 16) | uint32_t(__popcll(eq_mask));
  uint32_t total;
  const uint32_t pre = block_excl_sum(packed, total, wsum, lane, warp);
  int sb = int(pre >> 16), eb = int(pre & 0xffffu);
#pragma unroll 1
  for (uint64_t m = sure_mask | eq_mask; m; m &= m - 1u) {
    const int j = __ffsll(static_cast<long long>(m)) - 1;
    const bool sure = (sure_mask >> j) & 1u;
    int slot = -1;
    if (sure)
      slot = sb + (take_all_equal ? eb : min(eb, equal_needed));
    else if (take_all_equal || eb < equal_needed)
      slot = sb + eb;
    if (slot >= 0 && slot < kTopK)
      ids[slot] = slot0 + i0 + j;
    sb += sure ? 1 : 0;
    eb += sure ? 0 : 1;
  }
  consumer_sync();
}

// Merge scratch (the keys region is dead once the candidate records are built).
constexpr uint32_t kMrgCompOff = kKeysOff; // [8][128] u64 composite keys by source list
constexpr uint32_t kMrgPosOff =
    kMrgCompOff + kWorld * kTopK * 8; // [8][128] u16 local-list positions
constexpr uint32_t kMrgNselOff = kMrgPosOff + kWorld * kTopK * 2; // [8] selected per source list
constexpr uint32_t kMrgPosMapOff =
    kMrgNselOff + kWorld * 4;                         // [4] u32 selected positions of the own list
constexpr uint32_t kMrgSlotsOff = kMrgPosMapOff + 16; // [132] u16 local slot table
constexpr uint32_t kMrgEnd = kMrgSlotsOff + (arena::kSelRecPerTok - 1) * arena::kSelRecSlots * 2;
constexpr uint32_t kCandStageOff = kFineStageOff; // [128] {key, id, pos} outbound records
constexpr uint32_t kCandCompOff =
    kCandStageOff + kTopK * 12; // [128] u64 composite keys of the local list
constexpr uint32_t kHalfCompOff = kCandCompOff + kTopK * 8; // [256] u64 composite keys of both
                                                            // halves' candidates
static_assert(kMrgEnd <= kIdsOff && kCandCompOff % 8 == 0 &&
                  kHalfCompOff + kTopkHalves * kTopK * 8 <= kOpScratchBytes,
              "merge scratch fits");
static_assert(kTopkHalves * kTopK <= kConsumerThreads,
              "one consumer thread per candidate of the two halves");
static_assert((arena::kSelRecPerTok - 1) * arena::kSelRecSlots == 132, "22 six-slot records");

// Composite key of a candidate: descending order = (key descending, id ascending).
__device__ __forceinline__ uint64_t comp_key(uint32_t key, uint32_t id) {
  return (uint64_t(key) << 32) | uint32_t(~id);
}
__device__ __forceinline__ uint32_t comp_id(uint64_t comp) { return ~uint32_t(comp); }
// The padding record (key 0, id INT32_MAX) of a list with fewer real candidates than needed_t:
// below every real candidate (a real id is below INT32_MAX), never selected; the 8-way merge leaves
// it out of the radix select (the real candidates of the eight lists number at least needed_t for a
// sparse token: C - forced > 128 - forced).
constexpr uint64_t kPadComp = (uint64_t(0) << 32) | uint32_t(~uint32_t(0x7fffffffu));

// Selection records of token t (tid < kSelRecPerTok write one record each): record 0 = per-rank
// counts, nloc | C << 8; records 1..22 = the slot table (six uint16 each), word 3 = epoch.
__device__ __forceinline__ void selrec_write(uint8_t *arena, uint32_t epoch, int t, const int *n,
                                             int nloc, int C, const uint16_t *slots, int tid) {
  if (tid == 0) {
    uint32_t w0 = 0u, w1 = 0u;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      w0 |= uint32_t(n[r] & 0xff) << (8 * r);
      w1 |= uint32_t(n[4 + r] & 0xff) << (8 * r);
    }
    st_rec_gpu(arena + arena::selrec_off(t, 0), w0, w1, uint32_t(nloc) | (uint32_t(C) << 8), epoch);
  } else if (tid < arena::kSelRecPerTok) {
    const uint32_t *w = reinterpret_cast<const uint32_t *>(slots + arena::kSelRecSlots * (tid - 1));
    st_rec_gpu(arena + arena::selrec_off(t, tid), w[0], w[1], w[2], epoch);
  }
}

// TOPK lower half of token t on CTA kTopkHalfCta0 + t (all 256 consumer threads): the radix select
// over the local slots [0, m) (only when the token's slots are split), then its selection as {key,
// slot, 0, epoch} records at arena::topk_half_off(t, i) for the merge on CTA kTopkCta0 + t.
__device__ __forceinline__ void topk_half_token(const MegaArgs &args, uint8_t *arena,
                                                uint32_t epoch, int t, int P, uint8_t *scratch,
                                                int tid, int lane, int warp) {
  const int rank = args.rank;
  const int C = (P + t + 1 + kBlockTokens - 1) / kBlockTokens;
  if (C <= kTopK)
    return;
  const ForcePlan fp = force_plan(C, args.idx_force_begin, args.idx_force_end);
  const int count = blocks_below(C, rank), m = topk_split_point(count);
  if (m == 0)
    return;
  const int needed_lo = min(fp.rank, members_in(fp, rank, 0, m));
  const uint32_t *scores_t = reinterpret_cast<const uint32_t *>(arena + arena::kIdxScores) +
                             size_t(t) * kIdxInlineScoreBlocks;
  int mem_a;
  if (topk_all_members(fp, rank, 0, m, needed_lo, mem_a))
    topk_select_all_members(arena, scores_t, 0, m, mem_a, needed_lo, scratch, P, rank, tid);
  else
    topk_select_local(arena, scores_t, t, 0, 0, m, fp, rank, needed_lo, scratch, P, tid, lane,
                      warp);
  const uint32_t *row = reinterpret_cast<const uint32_t *>(scratch + kKeysOff);
  const int *ids = reinterpret_cast<const int *>(scratch + kIdsOff);
  if (tid < needed_lo) {
    const int j = ids[tid];
    st_rec_gpu(arena + arena::topk_half_off(t, tid), row[j], uint32_t(j), 0u, epoch);
  }
}

// TOPK (the upper half of the token's local slots, merged with the lower half's records), candidate
// exchange, merge and records of token t on CTA kTopkCta0 + t (all 256 consumer threads).
__device__ __forceinline__ void topk_merge_token(const MegaArgs &args, uint8_t *arena,
                                                 uint32_t epoch, int t, int P, uint8_t *scratch,
                                                 int tid, int lane, int warp) {
  const int rank = args.rank;
  const int C = (P + t + 1 + kBlockTokens - 1) / kBlockTokens;
  const ForcePlan fp = force_plan(C, args.idx_force_begin, args.idx_force_end);
  const int needed_t = fp.rank;
  uint16_t *slots = reinterpret_cast<uint16_t *>(scratch + kMrgSlotsOff);
  int *n = reinterpret_cast<int *>(scratch + kMrgNselOff);

  if (C <= kTopK) {
    // Dense: every visible block is selected; this rank's table is its own blocks below C.
    if (tid < 132)
      slots[tid] = 0u;
    if (tid < kWorld)
      n[tid] = blocks_below(C, tid);
    const int nloc = kAttentionTp8 ? C : blocks_below(C, rank);
    consumer_sync();
    if (tid < nloc) {
      int j = tid;
      if constexpr (kAttentionTp8) {
#pragma unroll
        for (int r = 0; r < kWorld; ++r) {
          if (j < n[r])
            break;
          j -= n[r];
        }
      }
      slots[tid] = uint16_t(j);
    }
    consumer_sync();
    selrec_write(arena, epoch, t, n, nloc, C, slots, tid);
    return;
  }

  // Local select: the needed_r best of this rank's non-forced visible blocks (ascending local slots
  // in ids[]): the upper half [m, count) here, the lower half [0, m) on CTA kTopkHalfCta0 + t (m =
  // 0: every slot here).
  const uint32_t *scores_t = reinterpret_cast<const uint32_t *>(arena + arena::kIdxScores) +
                             size_t(t) * kIdxInlineScoreBlocks;
  const int count = blocks_below(C, rank), m = topk_split_point(count);
  const int members_lo = members_in(fp, rank, 0, m), members_hi = members_in(fp, rank, m, count);
  const int needed_r = min(needed_t, members_lo + members_hi);
  const int needed_lo = min(needed_t, members_lo), needed_hi = min(needed_t, members_hi);
  int mem_a;
  // direct list (cand_direct): the lockstep SCORE readouts send records 0 .. needed_r - 1 (needed_r
  // = the members); this CTA sends the padding only. The barrier joins the CTA's warps (an earlier
  // QKFIN stage, the SCORE) before the merge scratch below is written.
  const bool direct = cand_direct(fp, C, rank, P, mem_a);
  if (direct)
    consumer_sync();
  else if (topk_all_members(fp, rank, m, count - m, needed_hi, mem_a))
    topk_select_all_members(arena, scores_t, m, count - m, mem_a, needed_hi, scratch, P, rank, tid);
  else
    topk_select_local(arena, scores_t, t, 1, m, count - m, fp, rank, needed_hi, scratch, P, tid,
                      lane, warp);

  // The local list as composite keys in ascending slot order (ccand[0 .. needed_r)): with a split,
  // the needed_r best of the lower half's records followed by the upper half's selection (both
  // ascending, every lower slot below every upper one), which is the single-select result since any
  // slot of the token's top needed_r is in its half's top needed_r; then the outbound records
  // sorted by composite key (key descending, id ascending), padded to needed_t with (0, INT32_MAX).
  const uint32_t *row = reinterpret_cast<const uint32_t *>(scratch + kKeysOff);
  const int *ids = reinterpret_cast<const int *>(scratch + kIdsOff);
  uint64_t *ccand = reinterpret_cast<uint64_t *>(scratch + kCandCompOff);
  if (direct) {
    // records 0 .. needed_r - 1 are on their way from the SCORE readouts
  } else if (m == 0) {
    if (tid < needed_r) {
      const int j = ids[tid];
      ccand[tid] = comp_key(row[j], uint32_t(kWorld * j + rank));
    }
  } else {
    const int n_c = needed_lo + needed_hi;
    uint64_t mine = 0u;
    if (tid < needed_lo) {
      uint64_t lo, hi;
      ld_rec_gpu(arena + arena::topk_half_off(t, tid), lo, hi);
      while (uint32_t(hi >> 32) != epoch)
        ld_rec_gpu(arena + arena::topk_half_off(t, tid), lo, hi);
      mine = comp_key(uint32_t(lo), uint32_t(kWorld) * uint32_t(lo >> 32) + uint32_t(rank));
    } else if (tid < n_c) {
      const int j = ids[tid - needed_lo];
      mine = comp_key(row[j - m], uint32_t(kWorld * j + rank));
    }
    // The needed_r-th largest of the n_c candidates (one per thread) by radix select from the first
    // byte in which they differ (per-warp OR / AND, the common bytes form the threshold prefix),
    // three histograms rotating over the passes as in the 8-way merge (one barrier per pass: every
    // warp selects the digit, warp 1 clears H[(k + 2) % 3]); selected = composite prefix >=
    // threshold prefix at the final shift (composites are distinct, so exactly needed_r are
    // selected).
    int *hist_a = reinterpret_cast<int *>(scratch + kHistOff);
    int *hist_b = reinterpret_cast<int *>(scratch + kWHistOff);
    uint32_t *cred = reinterpret_cast<uint32_t *>(scratch + kWHistOff + 256 * 4);
    int *hist_c = reinterpret_cast<int *>(scratch + kWHistOff + 2 * 256 * 4);
    if (tid < 64)
      reinterpret_cast<uint4 *>(hist_a)[tid] = make_uint4(0u, 0u, 0u, 0u);
    else if (tid < 128)
      reinterpret_cast<uint4 *>(hist_b)[tid - 64] = make_uint4(0u, 0u, 0u, 0u);
    {
      const bool have = tid < n_c;
      const uint64_t o = have ? mine : 0u, a = have ? mine : ~uint64_t(0);
      const uint32_t oh = __reduce_or_sync(kFull, uint32_t(o >> 32)),
                     ol = __reduce_or_sync(kFull, uint32_t(o));
      const uint32_t ah = __reduce_and_sync(kFull, uint32_t(a >> 32)),
                     al = __reduce_and_sync(kFull, uint32_t(a));
      if (lane == 0)
        reinterpret_cast<uint4 *>(cred)[warp] = make_uint4(oh, ol, ah, al);
    }
    consumer_sync();
    uint64_t hthr = 0u;
    int hsh = 56;
    if (needed_r > 0) {
      uint64_t all_or = 0u, all_and = ~uint64_t(0);
#pragma unroll
      for (int w = 0; w < kConsumerWarps; ++w) {
        const uint4 v = reinterpret_cast<const uint4 *>(cred)[w];
        all_or |= (uint64_t(v.x) << 32) | v.y;
        all_and &= (uint64_t(v.z) << 32) | v.w;
      }
      const uint64_t diff = all_or ^ all_and;
      if (diff != 0u) {
        hsh = (63 - __clzll(static_cast<long long>(diff))) & ~7;
        hthr = hsh < 56 ? (all_and >> (hsh + 8)) : 0u;
      }
      int rem = needed_r;
#pragma unroll 1
      for (int pass = 0;; ++pass) {
        const int hk = pass % 3;
        int *hist = hk == 0 ? hist_a : (hk == 1 ? hist_b : hist_c);
        int *hist_clear = hk == 0 ? hist_c : (hk == 1 ? hist_a : hist_b); // H[(k + 2) % 3]
        if (tid < n_c && (hsh == 56 || (mine >> (hsh + 8)) == hthr))
          atomicAdd(hist + int((mine >> hsh) & 255u), 1);
        consumer_sync();
        int d, r, pop;
        digit_select_warp_coal_smem(hist, rem, d, r, pop, lane);
        if (warp == 1) {
          reinterpret_cast<uint4 *>(hist_clear)[lane] = make_uint4(0u, 0u, 0u, 0u);
          reinterpret_cast<uint4 *>(hist_clear)[lane + 32] = make_uint4(0u, 0u, 0u, 0u);
        }
        hthr = (hthr << 8) | uint64_t(d);
        rem = r;
        if (r >= pop || hsh == 0)
          break;
        hsh -= 8;
      }
    }
    // compaction in thread order (ascending slots): the warp's ballot count published, one barrier,
    // then the counts of the warps below plus the lanes below (the order of a block-wide exclusive
    // scan, one barrier instead of two)
    const bool sel = tid < n_c && needed_r > 0 && (mine >> hsh) >= hthr;
    uint32_t *wcnt = reinterpret_cast<uint32_t *>(scratch + kMiscOff) + 8;
    const uint32_t bal = __ballot_sync(kFull, sel);
    if (lane == 0)
      wcnt[warp] = uint32_t(__popc(bal));
    consumer_sync();
    uint32_t pos = uint32_t(__popc(bal & ((1u << lane) - 1u)));
#pragma unroll 1
    for (int w = 0; w < warp; ++w)
      pos += wcnt[w];
    if (sel)
      ccand[pos] = mine;
  }
  consumer_sync();
  // The outbound list in ascending slot order (record i = the i-th local candidate, word 2 = i, its
  // position for the receivers' slot table), padded to needed_t with (0, INT32_MAX): the receivers'
  // merge is a radix select over the union and the slot table ranks positions, so the list needs no
  // key order. (a direct list: the padding records needed_r .. needed_t - 1 only)
  const int pub0 = direct ? needed_r : 0, npub = needed_t - pub0;
#pragma unroll 1
  for (int k = tid; k < kWorld * npub; k += kConsumerThreads) {
    const int peer = k / npub, i = pub0 + (k - peer * npub);
    uint32_t key = 0u, id = 0x7fffffffu, pos = 0u;
    if (i < needed_r) {
      const uint64_t x = ccand[i];
      key = uint32_t(x >> 32);
      id = comp_id(x);
      pos = uint32_t(i);
    }
    st_rec(args.peers[peer] + arena::cand_off(rank, t, i), key, id, pos, epoch);
  }

  // The eight lists (warp w polls source w; the keys region is free now).
  uint64_t *ccomp = reinterpret_cast<uint64_t *>(scratch + kMrgCompOff);
  uint16_t *cpos = reinterpret_cast<uint16_t *>(scratch + kMrgPosOff);
  uint32_t *posmap = reinterpret_cast<uint32_t *>(scratch + kMrgPosMapOff);
  if (tid < 4)
    posmap[tid] = 0u;
  if (tid < 132)
    slots[tid] = 0u;
  // Three radix histograms rotating over the passes (pass k counts into H[k % 3]; after its barrier
  // every warp selects the digit from it and warp 1 clears H[(k + 2) % 3], last read in pass k - 1
  // before this barrier: one barrier per pass) and the per-warp OR / AND of the candidates (the
  // bytes common to every candidate are skipped).
  int *hist_a = reinterpret_cast<int *>(scratch + kHistOff);
  int *hist_b = reinterpret_cast<int *>(scratch + kWHistOff);
  uint32_t *cred = reinterpret_cast<uint32_t *>(
      scratch + kWHistOff + 256 * 4); // [8 warps][4]: OR hi, OR lo, AND hi, AND lo
  int *hist_c = reinterpret_cast<int *>(scratch + kWHistOff + 2 * 256 * 4);
  static_assert(kWHistOff + 256 * 4 + kConsumerWarps * 16 <= kWHistOff + 2 * 256 * 4 &&
                    kWHistOff + 3 * 256 * 4 <= kIdsOff && kMrgEnd <= kHistOff,
                "the merge's second and third histograms and OR / AND words lie in the TOPK "
                "warp-histogram rows");
  if (tid < 64)
    reinterpret_cast<uint4 *>(hist_a)[tid] = make_uint4(0u, 0u, 0u, 0u);
  else if (tid < 128)
    reinterpret_cast<uint4 *>(hist_b)[tid - 64] = make_uint4(0u, 0u, 0u, 0u);
  {
    // the lane's records are loaded together, then each is re-polled until its epoch matches
    uint64_t lo[kTopK / 32], hi[kTopK / 32];
    uint64_t c_or = 0u, c_and = ~uint64_t(0);
#pragma unroll
    for (int k = 0; k < kTopK / 32; ++k) {
      const int i = lane + 32 * k;
      if (i < needed_t)
        ld_rec(arena + arena::cand_off(warp, t, i), lo[k], hi[k]);
    }
    // every sweep re-loads all of the lane's records whose epoch does not match yet, together (one
    // round trip per sweep instead of one per record)
#pragma unroll 1
    for (;;) {
      bool stale = false;
#pragma unroll
      for (int k = 0; k < kTopK / 32; ++k)
        stale = stale || (lane + 32 * k < needed_t && uint32_t(hi[k] >> 32) != epoch);
      if (!stale)
        break;
#pragma unroll
      for (int k = 0; k < kTopK / 32; ++k) {
        const int i = lane + 32 * k;
        if (i < needed_t && uint32_t(hi[k] >> 32) != epoch)
          ld_rec(arena + arena::cand_off(warp, t, i), lo[k], hi[k]);
      }
    }
#pragma unroll
    for (int k = 0; k < kTopK / 32; ++k) {
      const int i = lane + 32 * k;
      if (i < needed_t) {
        const uint64_t c = comp_key(uint32_t(lo[k]), uint32_t(lo[k] >> 32));
        ccomp[warp * kTopK + i] = c;
        cpos[warp * kTopK + i] = uint16_t(uint32_t(hi[k]));
        if (c != kPadComp) {
          c_or |= c;
          c_and &= c;
        }
      }
    }
    const uint32_t oh = __reduce_or_sync(kFull, uint32_t(c_or >> 32)),
                   ol = __reduce_or_sync(kFull, uint32_t(c_or));
    const uint32_t ah = __reduce_and_sync(kFull, uint32_t(c_and >> 32)),
                   al = __reduce_and_sync(kFull, uint32_t(c_and));
    if (lane == 0)
      reinterpret_cast<uint4 *>(cred)[warp] = make_uint4(oh, ol, ah, al);
  }
  consumer_sync();

  // Threshold of the union: the needed_t-th largest composite by radix select over the 8 x needed_t
  // candidates (8-bit digits from the first byte in which the candidates differ: the bytes above it
  // are common to all of them and form the threshold's prefix; the pass that needs every element of
  // its digit ends the search). Selected = composite prefix >= threshold prefix at the final shift.
  uint64_t thr = 0u;
  int sh = 56, rank_rem = needed_t, passes = 0;
  if (needed_t > 0) {
    uint64_t all_or = 0u, all_and = ~uint64_t(0);
#pragma unroll
    for (int w = 0; w < kConsumerWarps; ++w) {
      const uint4 v = reinterpret_cast<const uint4 *>(cred)[w];
      all_or |= (uint64_t(v.x) << 32) | v.y;
      all_and &= (uint64_t(v.z) << 32) | v.w;
    }
    const uint64_t diff = all_or ^ all_and; // zero only for a single real candidate
                                            // (the radix then starts at the top)
    if (diff != 0u) {
      sh = (63 - __clzll(static_cast<long long>(diff))) & ~7;
      thr = sh < 56 ? (all_and >> (sh + 8)) : 0u;
    }
  }
#pragma unroll 1
  for (; needed_t > 0;) {
    const int hk = passes % 3;
    int *hist = hk == 0 ? hist_a : (hk == 1 ? hist_b : hist_c);
    int *hist_clear = hk == 0 ? hist_c : (hk == 1 ? hist_a : hist_b); // H[(k + 2) % 3]
    ++passes;
#pragma unroll
    for (int k = 0; k < kTopK / 32; ++k) {
      const int i = lane + 32 * k;
      if (i < needed_t) {
        const uint64_t c = ccomp[warp * kTopK + i];
        if (c != kPadComp && (sh == 56 || (c >> (sh + 8)) == thr))
          atomicAdd(hist + int((c >> sh) & 255u), 1);
      }
    }
    consumer_sync();
    // every warp selects the same digit from the complete histogram (no broadcast barrier)
    int d, r, pop;
    digit_select_warp_coal_smem(hist, rank_rem, d, r, pop, lane);
    if (warp == 1) {
      reinterpret_cast<uint4 *>(hist_clear)[lane] = make_uint4(0u, 0u, 0u, 0u);
      reinterpret_cast<uint4 *>(hist_clear)[lane + 32] = make_uint4(0u, 0u, 0u, 0u);
    }
    thr = (thr << 8) | uint64_t(d);
    rank_rem = r;
    if (r >= pop || sh == 0)
      break;
    sh -= 8;
  }
  int nsel_w = 0;
  uint32_t selmask[kTopK / 32];
#pragma unroll
  for (int k = 0; k < kTopK / 32; ++k) {
    const int i = lane + 32 * k;
    const uint64_t ci = i < needed_t ? ccomp[warp * kTopK + i] : kPadComp;
    const bool selected = ci != kPadComp && (ci >> sh) >= thr;
    selmask[k] = __ballot_sync(kFull, selected);
    nsel_w += __popc(selmask[k]);
    if (selected && warp == rank)
      atomicOr(posmap + (cpos[warp * kTopK + i] >> 5), 1u << (cpos[warp * kTopK + i] & 31));
  }
  // n[w] = list w's selected candidates plus rank w's forced blocks (the counts of record 0)
  if (lane == 0)
    n[warp] = nsel_w + forced_owned(fp, C, warp);
  consumer_sync();

  if constexpr (kAttentionTp8) {
    // All ranks have already selected the same union. Publish every virtual owner's
    // ascending local-slot list, concatenated in owner order. Keeping these groups
    // preserves each softmax/P8 split even though the K cache is now replicated.
    // The radix histograms have no readers beyond the preceding barrier.
    uint32_t *all_pos = reinterpret_cast<uint32_t *>(hist_a);
    if (tid < kWorld * (kTopK / 32))
      all_pos[tid] = 0u;
    consumer_sync();
#pragma unroll
    for (int k = 0; k < kTopK / 32; ++k) {
      const int i = lane + 32 * k;
      if ((selmask[k] >> lane) & 1u) {
        const int pos = cpos[warp * kTopK + i];
        atomicOr(all_pos + warp * (kTopK / 32) + (pos >> 5), 1u << (pos & 31));
      }
    }
    consumer_sync();
    int offset = 0;
#pragma unroll
    for (int r = 0; r < kWorld; ++r)
      if (r < warp)
        offset += n[r];
    const int nfb = blocks_below(fp.nb, warp);
    const int chosen = n[warp] - forced_owned(fp, C, warp);
    const int first = fp.ne + ((warp - fp.ne) % kWorld + kWorld) % kWorld;
    for (int i = lane; i < n[warp]; i += 32) {
      if (i < nfb)
        slots[offset + i] = uint16_t(i);
      else if (i >= nfb + chosen)
        slots[offset + i] = uint16_t((first >> 3) + i - nfb - chosen);
    }
#pragma unroll
    for (int k = 0; k < kTopK / 32; ++k) {
      const int i = lane + 32 * k;
      if ((selmask[k] >> lane) & 1u) {
        const int pos = cpos[warp * kTopK + i];
        int below = 0;
#pragma unroll
        for (int q = 0; q < kTopK / 32; ++q) {
          const uint32_t mask = all_pos[warp * (kTopK / 32) + q];
          below += q < (pos >> 5)
                       ? __popc(mask)
                       : (q == (pos >> 5) ? __popc(mask & ((1u << (pos & 31)) - 1u)) : 0);
        }
        slots[offset + nfb + below] = uint16_t(comp_id(ccomp[warp * kTopK + i]) >> 3);
      }
    }
    consumer_sync();
    selrec_write(arena, epoch, t, n, kTopK, C, slots, tid);
    return;
  }

  // This rank's table: [begin-forced slots] ++ [selected own candidates by local position] ++
  // [end-forced slots], built and published (kSelRec) by the own-rank warp alone right after the
  // selection barrier (n[] and posmap are complete behind it; __syncwarp orders the warp's slot
  // stores before its record loads): no CTA barrier between the selection and kSelRec. slots[] was
  // zeroed before the list poll.
  if (warp == rank) {
    const int nfb = blocks_below(fp.nb, rank);
    const int nsel_own = n[rank] - forced_owned(fp, C, rank);
    const int nloc = nfb + nsel_own + (blocks_below(C, rank) - blocks_below(fp.ne, rank));
    const int first = fp.ne + ((rank - fp.ne) % kWorld + kWorld) % kWorld;
#pragma unroll 1
    for (int i = lane; i < nloc; i += 32) {
      if (i < nfb)
        slots[i] = uint16_t(i); // blocks rank + 8 i < nb
      else if (i >= nfb + nsel_own)
        slots[i] = uint16_t(
            (first >> 3) + (i - nfb - nsel_own)); // end-forced: the k-th owned block at or above ne
    }
#pragma unroll
    for (int k = 0; k < kTopK / 32; ++k) {
      const int i = lane + 32 * k;
      if ((selmask[k] >> lane) & 1u) {
        const int pos = cpos[warp * kTopK + i];
        int below = 0;
#pragma unroll
        for (int q = 0; q < kTopK / 32; ++q) {
          const uint32_t m = posmap[q];
          below += q < (pos >> 5) ? __popc(m)
                                  : (q == (pos >> 5) ? __popc(m & ((1u << (pos & 31)) - 1u)) : 0);
        }
        slots[nfb + below] = uint16_t(comp_id(ccomp[warp * kTopK + i]) >> 3);
      }
    }
    __syncwarp();
    selrec_write(arena, epoch, t, n, nloc, C, slots, lane);
  }
}

} // namespace idx
} // namespace m3ia
