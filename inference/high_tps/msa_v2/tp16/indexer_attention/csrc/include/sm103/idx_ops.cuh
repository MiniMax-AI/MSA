// Device OP bodies of the rank-0 Indexer persistent kernel. Consumer-warp code unless stated.
//
// CTA roles (kGrid = 152 CTAs x 384 threads; warps 0..7 consumers, 8..11 producers):
//    0..135 PROJ   16 idx rows each (rows 16c..16c+15 of [idx_wq; idx_wk]); head h = c/8,
//    CTAs 128..135 -> head 16 (K).
//                  The last-arriving CTA of each head (atomic kCntHead, 8 arrivals) runs the head's
//                  QKFIN in place (norm + RoPE, Q -> NVFP4; h == 16 -> the 8 BF16 rotated K rows
//                  go to the raw ring idx_tail and, when the call completes a 16-token block (P
//                  mod 16 >= 8), COMPRESS pools that block into its 4 centroid rows of the compact
//                  index cache, then arrives kCntKReady) and arrives kCntQkReady (Q heads).
//  0..63   RESID  sliced NORM (8 tok x 8 slices on the first Q-head PROJ CTAs): attn_residual_out
//  segment, xq publish (64 arrivals of
//                  kCntXqReady); with idx_lookahead != 0 the same CTAs also form the indexer image
//                  Norm(FP32(x_idx), input_gamma) that the index projections consume (published as
//                  xq_idx).
//   all     SCORE  128/64/32-row centroid tiles = 32/16/8 blocks (4 centroid rows per block, no
//   per-key causal mask; token t
//                     scores the blocks strictly before its own block, b < floor((P + t) / 16)),
//                     tile i -> CTA (93+i) % kGrid (tile order is independent of phase-1 CTA roles)
//  116..131, 136..151 GATHER quarters
//  132..139 OWNER  owner of slice 0  140..147 TOPK   top-k + LL publish for token
//  c-140 148..151 -      SCORE plus the second GATHER half; they still arrive once on
//  kCntScoreDone
//
// Ring item sequence per CTA (producer and consumer enumerate the same list):
//   [7 PROJ items (one 16-row x 1024-K sub-page each) if c < 136] ++ [one centroid tile item per
//   tile].
#pragma once
#include "layer_numerics_cidx.cuh" // fixed-order softmax_pool forms (lnum_pool_*)
#include "m3_collective.cuh"
#include "m3_mma.cuh"
#include "m3_proj.cuh"
#include "m3_quant.cuh"
#include "m3_ring.cuh"
#include <cuda_fp16.h>

namespace m3 {
namespace idx {

constexpr int kProjCtas = kIdxProjCtas; // 136
constexpr int kScoreCta0 = 93;          // tile 0 lands here

// ---- Indexer-local ring geometry
// ------------------------------------------------------------------------------------ 8 slots x
// 0x4200 over the same ring region [88 KiB, 88 KiB + 0x21000) with the same full/empty mbarrier
// protocol (full: 4 producer arrivals + tx bytes; empty: 256 consumer arrivals). Every indexer item
// fits one slot (PROJ sub-page 0x4200, SCORE tile item 0x2400); all 7 PROJ sub-pages are in flight
// at once (118 KB, at the streaming knee) and the consumer's first MMA starts one sub-page (~17 KB)
// into the stream. The attention and MoE kernels use the shared 4 x 0x8400 ring of m3_ring.cuh.
constexpr int kIdxRingSlots = 8;
constexpr uint32_t kIdxRingSlotBytes = kIdxProjPageBytes; // 16896 = 0x4200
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
  // Keep the seven projection pages resident until every exact-guard read retires.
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
    mbar_wait(ring.empty_s + slot * 8, ((item >> 3) & 1u) ^ 1u); // first round passes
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
constexpr int kGatherCta0 = 124;
constexpr int kGather2Cta0 = 144;
constexpr int kGather3Cta0 = 116;
constexpr int kGather4Cta0 = 136;
constexpr int kTopkCta0 = 140;
static_assert(kGatherCta0 + kQ <= kGather4Cta0 && kGather4Cta0 + kQ <= kGather2Cta0 &&
                  kGather2Cta0 + kQ <= kGrid && kGather3Cta0 + kQ <= kGatherCta0,
              "four disjoint gather cohorts fit the 152-CTA grid");
constexpr int kTileKeys = 128;
constexpr int kMaxBlocks = kIdxInlineScoreBlocks; // latency-critical inline score/TopK path
constexpr int kProjCols = kIdxRows;               // 2176 bf16 per token row in arena::kQkProj
constexpr unsigned kFull = 0xffffffffu;

// Scorer operand images (tcgen05.mma kind::mxf4nvf4, K-major, no swizzle): a 128-row x 128-dim
// NVFP4 operand is stored as [K32 chunk 4][row 128][16 B] (chunk kc of row n at kc * kOpLbo +
// (n >> 3) * kOpSbo + (n & 7) * 16: 8-row core matrices of 16 B, LBO = the chunk stride, SBO = the
// 8-row stride) followed by its group-16 UE4M3 scales [row 128][8 B]. arena::kQ8 holds the index-Q
// image in this form (written by QKFIN, staged by SCORE with one bulk copy); every B tile is
// rearranged into it from the raw centroid rows.
constexpr uint32_t kOpLbo = kTileKeys * 16;
constexpr uint32_t kOpSbo = 128;
constexpr uint32_t kOpCodeBytes = kTileKeys * 64;
constexpr uint32_t kQImgScaleOff = kOpCodeBytes;
constexpr uint32_t kQImgBytes = kOpCodeBytes + kTileKeys * 8;
static_assert(kIdxHeads * kQ == kTileKeys, "the index-Q image has one row per (token, head)");

// Ring item of one centroid tile (producer gather): [0, 8192) = 128 idx_cache centroid rows x 64 B
// (packed E2M1, even dim low nibble; flat row 4b + r = block b, centroid r), [8192, 9216) = 128
// idx_cache_scales rows x 8 B (E4M3 group16 scales). Only the rows of blocks some token of the call
// scores (rows < data_rows_of(P)) are copied; the rest of the item is never read as data.
constexpr uint32_t kTileScaleOff = kTileKeys * 64;
constexpr uint32_t kTileItemBytes = kTileScaleOff + kTileKeys * 8;
static_assert(kTileItemBytes <= kIdxRingSlotBytes, "tile item fits a ring slot");

// Op scratch (first kOpScratchBytes of dynamic smem). PROJ uses the private layout below;
// SCORE/TOPK reuse it after QKFIN.
constexpr uint32_t kTmemAddrOff = 2048; // SCORE: u32 TMEM base (tcgen05.alloc result)
constexpr uint32_t kMmaBarOff = 2056;   // SCORE: u64[2] mma-done mbarriers (one per round D buffer)
constexpr uint32_t kAStageBarOff = 2080; // SCORE: u64 A-image bulk-copy mbarrier
constexpr uint32_t kAStage0 = 3072;      // SCORE: A image (9 KiB) + B0/B1 (8 KiB round buffers),
                                         //   runtime 1024-aligned (pad < 1 KiB)
constexpr uint32_t kBTileBytes = kOpCodeBytes;
constexpr uint32_t kScoreOperandBytes = kQImgBytes + 2 * kBTileBytes;
constexpr uint32_t kProjGuardOff = 63616; // PROJ exact guard, after the fold / flag area
constexpr uint32_t kKeysOff = 0;          // TOPK: u32[16384] lossless FP16 score key row
constexpr uint32_t kHistOff = kKeysOff + kMaxBlocks * 4; // TOPK: int[256]
constexpr uint32_t kWHistOff =
    kHistOff + 256 * 4; // TOPK: int[8 warps][256] private histogram planes
constexpr uint32_t kIdsOff =
    kWHistOff + kConsumerWarps * 256 * 4;          // TOPK: int[128] selected ids (ascending)
constexpr uint32_t kMiscOff = kIdsOff + kTopK * 4; // TOPK: int[32] control words
constexpr uint32_t kScratchEnd = kMiscOff + 128;
static_assert(kScratchEnd <= kOpScratchBytes &&
                  kAStage0 + 1024 + kScoreOperandBytes <= kOpScratchBytes,
              "indexer scratch fits");
static_assert(kAStageBarOff >= kMmaBarOff + 16 && kAStageBarOff + 8 <= kAStage0,
              "A-stage mbarrier fits the SCORE setup gap");
static_assert(16 * 464 <= kOpScratchBytes, "gather scratch fits");

// Block / row geometry of one call at past = P (device word): C = nblocks_of(P) visible blocks of
// the last token (its own, possibly incomplete, block is its frontier); token t scores the compact
// rows of the blocks b < Bs_t = floor((P + t) / 16) only (complete and strictly before its own
// block), so the rows any token of the call reads as data are the first data_rows_of(P) = 4 * Bs_7
// rows; a tile covers kTileKeys rows = kTileKeys / kIdxCentroids blocks and the tile count covers
// every visible block (the frontier blocks' keys are published as forced / empty blocks).
// Host-callable: the launch helper selects the image from the same counts.
constexpr int kRowsPerBlock = kIdxCentroids; // 4 centroid rows per 16-token block
__host__ __device__ __forceinline__ int nblocks_of(int past) {
  return (past + kQ + kBlockTokens - 1) / kBlockTokens;
}
__host__ __device__ __forceinline__ int data_rows_of(int past) {
  return kRowsPerBlock * ((past + kQ - 1) / kBlockTokens);
}
__host__ __device__ __forceinline__ int score_rows_of(int past) {
  return kRowsPerBlock * nblocks_of(past);
}
__host__ __device__ __forceinline__ int ntiles_of(int past) {
  return (score_rows_of(past) + kTileKeys - 1) / kTileKeys;
}
// The block this call completes (P mod 16 >= 8: b* = P / 16) is scored by the tokens t with Bs_t >
// b*, i.e. iff P mod 16 >= 9; its 4 rows [4 b*, 4 b* + 4) are then exactly the data rows at or
// beyond ready_rows_of(P), every row below belongs to a block completed by an earlier call
// (COMPRESS precedes the scoring of those tokens; the SCORE producer waits kCntKReady).
__host__ __device__ __forceinline__ int ready_rows_of(int past) {
  return kRowsPerBlock * (past / kBlockTokens);
}
__device__ __forceinline__ int first_tile_of(int cta) { return (cta + kGrid - kScoreCta0) % kGrid; }
// Half-wave SCORE image: when even the 64-row half tiles fit one wave (ceil(4C/64) <= kGrid), each
// CTA scores one 64-row half tile instead of a 128-row tile, halving the per-CTA staging work and
// the MMA N extent on the rank-0 ids chain while activating up to twice as many otherwise-idle
// CTAs. Tile index t covers rows [64t, 64t+64) = score blocks 16t..16t+15; every helper below keeps
// the exact per-element arithmetic of the full-tile image (D columns, block maxima, keys, histogram
// REDs and TopK inputs are bit-identical because each D element's two-step K=64 accumulation and
// each block's 4-row reduction never depend on the MMA N extent or on which CTA emits them).
constexpr int kHalfTileKeys = 64;
__host__ __device__ __forceinline__ int ntiles_half_of(int past) {
  return (score_rows_of(past) + kHalfTileKeys - 1) / kHalfTileKeys;
}
// Quarter-wave SCORE image: when 32-row tiles fit one wave, each CTA owns eight complete score
// blocks. This is the smallest tile that preserves the selection granularity, and it lets the two
// consumer warp quads split the two block columns without changing any reduction order.
constexpr int kQuarterTileKeys = 32;
__host__ __device__ __forceinline__ int ntiles_quarter_of(int past) {
  return (score_rows_of(past) + kQuarterTileKeys - 1) / kQuarterTileKeys;
}

struct ForcePlan {
  int nb, ne; // deduplicated forced set is [0,nb) U [ne,count)
  int forced;
  int rank;          // 1-based radix rank within the population selected by select_forced
  int select_forced; // forced > kTopK: rank forced scores; otherwise rank non-forced scores
};
__device__ __forceinline__ ForcePlan force_plan(int count, int fb, int fe) {
  ForcePlan p;
  p.nb = min(max(fb, 0), count);
  p.ne = max(count - max(fe, 0), 0);
  if (p.ne < p.nb)
    p.ne = p.nb;
  p.forced = count - (p.ne - p.nb);
  p.select_forced = p.forced > kTopK;
  p.rank = p.select_forced ? kTopK : kTopK - p.forced;
  return p;
}
__device__ __forceinline__ bool forced_id(int i, const ForcePlan &p) {
  return i < p.nb || i >= p.ne;
}
__device__ __forceinline__ bool radix_member(int i, const ForcePlan &p) {
  return forced_id(i, p) == bool(p.select_forced);
}

// Per-token 256-bin candidate histogram (descending-key high byte), u32 [8 tok][256] inside the
// group-private kIdxTopkWs region. SCORE accumulates it with relaxed REDs as it stores each
// candidate block score (all precede the CTA's release-arrive on kCntScoreDone); TOPK reads it
// after the score_done acquire (radix pass 1 for free) and zeroes it for the next epoch, so it
// needs no reset between calls. Internal to SCORE/TOPK: producer and consumer are the same group,
// no external interface.
constexpr uint32_t kHistArenaOff = uint32_t(arena::kIdxTopkWs) + 0x10000u;
// SCORE coarse-histogram privatization.  Warps 0..3 own the lower 64-key half of every
// token's tile and accumulate those high-byte counts in one private 1-KiB row per token.
// Warps 4..7 retain the direct global RED path.  The rows take the top 8 KiB of the op scratch,
// well above the aligned SCORE operand images (static_assert below); they are private to this
// CTA and dead at ScoreDone. Only the single-wave image, which compiles privatization out, places
// the rank-0 owner slab at 86 KiB in the same tail (m3_collective.cuh).
constexpr uint32_t kScoreCoarseHistOff = 84 * 1024;
constexpr uint32_t kScoreCoarseHistBytes = kQ * 256 * 4;
static_assert(kAStage0 + 1024 + kScoreOperandBytes <= kScoreCoarseHistOff,
              "SCORE coarse histogram lies above the aligned A/B operand buffers");
static_assert(kScoreCoarseHistOff + kScoreCoarseHistBytes <= kOpScratchBytes,
              "SCORE coarse histogram fits the op scratch carve-out");
// SCORE keeps nothing below kTmemAddrOff: the multi-wave owner slab of the producer warps lives
// in that prefix, disjoint from the SCORE control words, operand buffers and coarse rows. The
// single-wave image retains the high owner slab but compiles coarse privatization out below.
static_assert(coll::kIdxOwnerMultiStreamOff + 36 <= kTmemAddrOff,
              "multi-wave owner slab fits below the SCORE control words");
static_assert(coll::kIdxOwnerMultiStreamOff + 36 <= kScoreCoarseHistOff,
              "multi-wave owner slab is disjoint from SCORE coarse rows");
__device__ __forceinline__ void red_shared_add(uint32_t addr, uint32_t v) {
  asm volatile("red.shared.add.u32 [%0], %1;" ::"r"(addr), "r"(v) : "memory");
}
// Widen the rounded FP16 value exactly so all TopK paths can use the 32-bit radix layout.
__device__ __forceinline__ uint32_t block_score_key(float block_max) {
  const float scaled = __fmul_rn(block_max, __uint_as_float(kIdxScoreScaleBits));
  const float finite = fminf(fmaxf(scaled, -65504.0f), 65504.0f);
  const __half score = __float2half_rn(finite);
  uint32_t b = __float_as_uint(__half2float(score));
  if (b == 0x80000000u)
    b = 0u;
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
// Long-row TOPK split: kTopkSplit CTAs cooperate on one token when the candidate row is long.
// Quarter q > 0 of token t runs on CTA kTopkQCta0 + 3t + (q-1); quarter 0 stays on the token's
// original CTA kTopkCta0 + t, which also keeps every short-row token byte-identical to the
// single-CTA path. The 16 B epoch-tagged records at kTopkQOff carry each quarter's (sure, equal)
// candidate counts so local prefix sums become global output slots. All slots fit the
// kIdxTopkWs workspace slack after the pass-1 rows.
constexpr int kTopkSplit = 4;
constexpr int kTopkSplitMinC =
    kLLSplitMinBlocks; // shared with the Attention LL record switch
constexpr int kTopkQCta0 =
    kTopkCta0 - kQ * (kTopkSplit - 1); // 116: quarters 1..3 of token t at +3t+(q-1)
static_assert(kTopkQCta0 == 116 && kTopkQCta0 + kQ * (kTopkSplit - 1) == kTopkCta0,
              "quarter CTA range");
static_assert(kTopkCta0 + kQ <= kGrid, "TOPK CTAs exist");
constexpr uint32_t kTopkQOff =
    kHistArenaOff + 0x2000u; // u128 [8 tok][kTopkSplit] quarter count records
static_assert(kTopkQOff + kQ * kTopkSplit * 16 <= uint32_t(arena::kIdxTopkWs) + 0x20000u,
              "topk quarter records fit");
// Distributed refinement exchange: u128 [2 pass][8 token][4 quarter][128 records], with two u32
// bins per record. Records are tagged with the call epoch. Distinct pass regions prevent
// overwrite while another quarter polls.
constexpr uint32_t kTopkXchgOff = uint32_t(arena::kIdxTopkWs) + 0x14000u;
constexpr uint32_t kTopkXchgQBytes = 128u * 16u;
constexpr uint32_t kTopkXchgTokBytes = uint32_t(kTopkSplit) * kTopkXchgQBytes;
constexpr uint32_t kTopkXchgPassBytes = uint32_t(kQ) * kTopkXchgTokBytes;
static_assert(kTopkXchgOff + 2u * kTopkXchgPassBytes <= uint32_t(arena::kIdxTopkWs) + 8u * 65536u,
              "distributed TopK refinement exchange fits kIdxTopkWs");
// Orders this thread's later async-proxy (cp.async.bulk) global reads after the generic-proxy
// writes it acquired.
__device__ __forceinline__ void fence_proxy_async_global() {
  asm volatile("fence.proxy.async.global;" ::: "memory");
}

// Clear this CTA's sixteen 1-KiB exact-key rows with all four producer warps after they have issued
// the real projection pages.  The clear then overlaps consumer PROJ/QKFIN rather than preceding
// NORM/PROJ on the consumer chain.  CTAs 0..127 partition all 2,048 (token, high-byte) rows; CTAs
// 0..31 also partition the coarse rows.
__device__ __forceinline__ void score_clear_hist_producer(uint8_t *arena, int cta, int ptid) {
  uint4 *fine = reinterpret_cast<uint4 *>(arena + arena::kIdxFineHist);
#pragma unroll 1
  for (int j = ptid; j < 16 * 64; j += kProducerThreads) {
    const int row = cta + 128 * (j >> 6), word = j & 63;
    fine[row * 64 + word] = make_uint4(0u, 0u, 0u, 0u);
  }
  if (cta < 32 && ptid < 16)
    reinterpret_cast<uint4 *>(arena + kHistArenaOff)[cta * 16 + ptid] = make_uint4(0u, 0u, 0u, 0u);
  producer_sync();
  if (ptid == 0)
    red_release_gpu_add(Counter::at(arena, kCntHistReady).word, 1u);
}

// =====================================================================================================================
// tcgen05 (SM100/SM103 5th-gen tensor core) primitives for the scorer: per tile one block-scaled
// 128 x N x 128 GEMM (kind::mxf4nvf4, two K = 64 instructions), A = the NVFP4 index-Q image (row
// m = t*16+h), B = the NVFP4 centroid tile (row n = key), both K-major without swizzle in smem, the
// UE4M3 group-16 scales of both in TMEM, D f32 in TMEM. The tensor core multiplies the decoded
// E2M1 codes and their scales exactly and accumulates in FP32.
// =====================================================================================================================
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
// One K = 64 step: D[128 x N] (+)= (A x SFA) (B x SFB)^T with the block-16 scales at the TMEM
// addresses sfa / sfb (SFA_N = SFB_M = 4 scale bytes per row and K step, one TMEM column per 32
// rows, the same words in all four lane quarters); acc = 0 overwrites D.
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
// One warp: tcgen05.alloc of all 512 columns, the base address to [dst_s], the allocation permit
// relinquished. fence::before_thread_sync here, the consumer barrier that publishes [dst_s] and
// fence::after_thread_sync in every reader order the readers' tcgen05 accesses after the
// allocation.
__device__ __forceinline__ void tmem_alloc_512(uint32_t dst_s) {
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(dst_s),
               "r"(512u)
               : "memory");
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
  tcgen05_fence_before_sync();
}
__device__ __forceinline__ void tmem_dealloc_512(uint32_t taddr) { // same warp as the alloc
  asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(taddr), "r"(512u)
               : "memory");
}
// Warp-collective TMEM load: 32 lanes x 16 f32 columns (the readout takes the 4-row block maxima
// and the head maximum on the raw dot products, so all 16 values are needed unreduced: one
// 16-column chunk holds 4 blocks).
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
// Warp-collective TMEM store of kN scale words per lane into columns taddr .. taddr + kN - 1 of
// the warp's lane quarter, retired by wait::st (the caller orders it before the MMA with
// fence::before_thread_sync and a CTA barrier).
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

// =====================================================================================================================
// NVFP4 group-16 codec of a BF16-valued row (index Q in qkfin_head, centroids in
// idx_compress_block): scale byte E4M3(RN(amax x RN(1/6))), E2M1 codes by exact midpoint
// comparison, codes 0 under a zero scale.
// =====================================================================================================================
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
// Exact scale-byte conversion for nonnegative BF16 amax. Six times every
// E4M3 midpoint b is BF16-exact. Since the exact-real product 6*RN32(1/6)
// equals 1+2^-25, RN32(6*b*RN32(1/6)) is exactly b. Non-tie BF16 values
// are separated far beyond the product's FP32 rounding error. Thus this
// multiplication preserves the exact-quotient E4M3 code, including all ties.
__device__ __forceinline__ uint32_t compact_scale_bf16(float amax) {
  return e4m3_from_f32(__fmul_rn(amax, 0x1.555556p-3f));
}
// =====================================================================================================================
// QKFIN: one index head per CTA. warp = token, lane = dims {l, l+32, l+64, l+96} so the
// RoPE pair (l, l+32) lives in one thread. Q -> arena kQ8 (the NVFP4 scorer A image); K -> the
// BF16 rotated row of position P+t goes to ring slot (P+t) mod 32 of idx_tail (the block it
// completes, if any, is compressed afterwards by idx_compress_block).
// =====================================================================================================================
// Operands that do not depend on the projection: fetched before the head-counter wait to shorten
// the critical path.
struct QkfinPre {
  float gamma[4];
  float cos, sin;
  float eps;
};
__device__ __forceinline__ void qkfin_prefetch(const MegaArgs &args, int h, int lane, int warp,
                                               QkfinPre &pre) {
  const bool is_k = (h == kIdxHeads);
  const __nv_bfloat16 *gamma = is_k ? args.k_gamma : args.q_gamma;
#pragma unroll
  for (int i = 0; i < 4; ++i)
    pre.gamma[i] = __bfloat162float(gamma[lane + 32 * i]);
  const int pos = int(args.positions[warp]);
  pre.cos = args.rope[pos * kR + lane];
  pre.sin = args.rope[pos * kR + lane + 32];
  pre.eps = is_k ? args.idx_k_eps
                 : args.idx_q_eps; // == kRmsNormEps (host-asserted); kept as the ABI's eps source
}
__device__ __forceinline__ void qkfin_head(const MegaArgs &args, uint8_t *arena, int h, int P,
                                           int lane, int warp, const QkfinPre &pre) {
  const bool is_k = (h == kIdxHeads);
  const int t = warp;
  const __nv_bfloat16 *row = reinterpret_cast<const __nv_bfloat16 *>(arena + arena::kQkProj) +
                             size_t(t) * kProjCols + h * kIdxDim;
  float v[4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    v[i] = __bfloat162float(row[lane + 32 * i]);
  // statistics in torch's order: q is normalized as [8, 16, 128], k as [8, 1, 128] -> both 32-lane
  // reduce rows
  static_assert(torch_reduce_bw(kQ * kIdxHeads, kIdxDim) == 32 &&
                    torch_reduce_bw(kQ, kIdxDim) == 32,
                "idx norm layouts");
  const float rs = gemma_rs_mean(torch_mean_sq_warp<kIdxDim, 32>(ZSqBf16{row}, lane), pre.eps);
  float n[4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    n[i] = gemma_apply(v[i], rs, pre.gamma[i]);
  { // RoPE on (d, d+32), d < 32: cos = rope[pos][d], sin = rope[pos][d+32]
    float a, b;
    rope_pair(n[0], n[1], pre.cos, pre.sin, a, b);
    n[0] = a;
    n[1] = b;
  }
  if (!is_k) {
    // The index-Q row is NVFP4 with global scale 1, the codec of the centroid rows (step 5 of
    // idx_compress_block): per group of 16 dims the exact half-warp amax, the scale byte
    // E4M3(RN(amax x RN(1/6))), E2M1 codes by exact midpoint comparison, codes 0 under a zero
    // scale. Published directly as the SCORE A image (row m = t*16 + h): dims 32 i .. 32 i + 31 are
    // K32 chunk i, the group g = 2 i + (lane >> 4) scale byte follows the codes.
    const int m = t * kIdxHeads + h;
    uint8_t *img = arena + arena::kQ8;
    uint8_t *codes = img + uint32_t(m >> 3) * kOpSbo + uint32_t(m & 7) * 16u;
    uint8_t *scales = img + kQImgScaleOff + uint32_t(m) * 8u;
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
        codes[uint32_t(i) * kOpLbo + uint32_t(lane >> 1)] =
            lnum_e2m1_pack(uint8_t(code), uint8_t(odd_code));
      if ((lane & 15) == 0)
        scales[2 * i + (lane >> 4)] = uint8_t(sf);
    }
    return;
  }
  // the BF16 rotated index-K row n[] (dims lane + 32 i, every value already BF16-valued) is
  // the raw ring row of position P + t: slot (P + t) mod 32 of idx_tail; the call stores no
  // per-token KV4 row, the block it completes is compressed from the ring afterwards
  // (idx_compress_block). The public bytes of the row are the BF16 values.
  __nv_bfloat16 *trow = args.idx_tail + size_t(lnum_pool_ring_slot(P + t)) * kIdxDim;
#pragma unroll
  for (int i = 0; i < 4; ++i)
    trow[lane + 32 * i] = __ushort_as_bfloat16(f32_to_bf16_bits(n[i]));
}

// =====================================================================================================================
// COMPRESS: when this call completes 16-token block b* (kQ = 8: P mod 16 >= 8, b* = P / 16;
// the block's last row is one of the 8 rows this call stored), the 16 raw ring rows of the block
// are pooled into kIdxCentroids centroids (window r = positions 16 b* + 4 r .. + 3) and written as
// the compact rows (b*, r). All consumer warps of the K-head CTA enter (CTA-uniform predicate); the
// leading CTA barrier orders the 8 ring rows the 8 token warps stored in qkfin_head before any
// window warp reads them (every row of the call is in the ring before pooling); warps 0..3 own one
// window each. Arithmetic = the fixed FP32 order of layer_numerics_cidx.cuh (steps 1-5):
//   step 1  t_j = RN(dot_j * SM_SCALE), dot_j = <k_j, u>: lane l accumulates d = l, l+32, l+64,
//   l+96 in increasing d as
//           acc = RN(acc + RN(k * u)) (no FMA) from acc = 0, then the xor butterfly 16/8/4/2/1
//           (lnum_warp_sum_xor);
//   step 2  softmax over the window's 4 logits (lnum_pool_softmax4: chained max, expf, chained Z,
//   IEEE division); step 3  c[d] = sequential 4-term weighted sum (lnum_pool_centroid_dim, no FMA);
//   step 4  cb = B(c) (lnum_pool_bf16); step 5  KV4 of the BF16 centroid per group of 16 dims:
//   half-warp exact amax, native E4M3 scale encoding,
//           and exact E2M1 midpoint comparisons per lane. Adjacent lanes pack the even/odd nibbles
//           into one payload byte.
// Deterministic by construction (no atomics, fixed order), so the compact rows are bitwise
// reproducible across replays. The caller arrives kCntKReady afterwards (its barrier orders these
// stores before the release): the SCORE tiles of the tokens whose scoring domain contains b* (P mod
// 16 >= 9) copy the rows (b*, 0..3) only after that arrival.
// =====================================================================================================================
__device__ __forceinline__ void idx_compress_block(const MegaArgs &args, int P, int lane,
                                                   int warp) {
  consumer_sync(); // the 8 ring rows of this call are visible CTA-wide
  if (!lnum_pool_completes_block(P, kQ))
    return; // CTA-uniform: the call completes no block
  if (warp >= LNUM_POOL_NC)
    return; // warps 0..3 = the four centroid windows
  const int b = lnum_pool_completed_block(P);
  const int r = warp;
  float k[LNUM_POOL_WT][4]; // member j, dims lane + 32 i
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
  for (int j = 0; j < LNUM_POOL_WT; ++j) { // step 1 (the lane-strided order of lnum_pool_dot_lane)
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      acc = LNUM_ADD(acc, LNUM_MUL(k[j][i], u[i]));
    t[j] = lnum_pool_logit_from_dot(lnum_warp_sum_xor(acc));
  }
  // Finite BF16 products can exceed FP32 range. Recover the affected window
  // in FP64 and center its logits before returning to the FP32 softmax path.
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
  // Each four-lane group evaluates the four full-precision exponentials and
  // IEEE divisions concurrently. Broadcasts preserve the scalar softmax's
  // chained max and denominator order, hence every weight is bit-identical.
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
  for (int i = 0; i < 4; ++i) { // steps 3-4
    c[i] = lnum_bf16_to_f32(
        lnum_pool_bf16(lnum_pool_centroid_dim(w, k[0][i], k[1][i], k[2][i], k[3][i])));
  }
  uint8_t *crow = args.idx_cache + (size_t(b) * LNUM_POOL_NC + r) * 64;
  uint8_t *srow = args.idx_cache_scales + (size_t(b) * LNUM_POOL_NC + r) * 8;
#pragma unroll
  for (int i = 0; i < 4; ++i) { // step 5: group g = 2 i + (lane >> 4) = dims 16 g .. 16 g + 15
    float amax = fabsf(c[i]);
#pragma unroll
    for (int d = 8; d >= 1; d >>= 1)
      amax = fmaxf(amax, __shfl_xor_sync(kFull, amax, d, 16));
    // fabs and max are exact for the finite BF16 centroid, so the reduction
    // order cannot change the scale. Both codecs exploit the BF16 centroid
    // lattice to preserve the exact quotient's final code without division.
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

// =====================================================================================================================
constexpr uint32_t kIdxActOff = 0;
constexpr uint32_t kIdxActStride = kH + 16; // 7184 B: pad -> the 8 token rows hit distinct banks
constexpr uint32_t kIdxActScaleOff = kQ * kIdxActStride;                  // 57472
constexpr uint32_t kXqStageBarOff = kIdxActScaleOff + uint32_t(kG) * kQ;  // 59264 (8 B aligned)
constexpr uint32_t kXqStageBytes = uint32_t(kQ) * kH + uint32_t(kG) * kQ; // 59136
constexpr uint32_t kProjFoldOff = 59392;
constexpr uint32_t kProjLastOff =
    kProjFoldOff + uint32_t(kConsumerWarps) * kQ * kIdxProjRowsPerCta * 4; // 63488
// The exact-rounding guard covers every token, not only MMA column zero. Its
// compensation and bound planes occupy scratch that SCORE uses only after QKFIN.
constexpr uint32_t kProjGuardPlaneBytes = uint32_t(kConsumerWarps) * kQ * kIdxProjRowsPerCta * 4;
constexpr uint32_t kProjEbOff = kProjGuardOff;
constexpr uint32_t kProjCorrOff = kProjEbOff + kProjGuardPlaneBytes;
constexpr uint32_t kProjFlagOff = kProjCorrOff + kProjGuardPlaneBytes;
static_assert(kProjFlagOff + uint32_t(kQ) * kIdxProjRowsPerCta * 4 <= kOpScratchBytes,
              "all-token projection guard fits the op scratch");

// Permute each 8-token x 16-row fold plane within its footprint.
// The four MMA token subgroups store to disjoint banks; paired-token fold
// readers still touch all 32 banks exactly once per warp instruction.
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

// Same compensated FP32 arithmetic and BF16 midpoint guard as the Q = 1 kernel.
__device__ __forceinline__ void two_sum_acc(float &s, float &c, float p) {
  const float t = __fadd_rn(s, p);
  const bool sb = fabsf(s) >= fabsf(p);
  const float big = sb ? s : p, small = sb ? p : s;
  c = __fadd_rn(c, __fadd_rn(__fsub_rn(big, t), small));
  s = t;
}
// Pair independent compensated sums on Blackwell's native FP32x2 datapath.
// Each component keeps precisely the scalar add/sub/add/add order and RN
// rounding, including subnormals; only the instruction issue width changes.
__device__ __forceinline__ void two_sum_acc_pair(float &s0, float &s1, float &c0, float &c1,
                                                 float p0, float p1) {
  const bool b0 = fabsf(s0) >= fabsf(p0), b1 = fabsf(s1) >= fabsf(p1);
  const float big0 = b0 ? s0 : p0, small0 = b0 ? p0 : s0;
  const float big1 = b1 ? s1 : p1, small1 = b1 ? p1 : s1;
  asm volatile("{\n"
               " .reg .b64 vs, vc, vp, vb, vm, vt, ve;\n"
               " mov.b64 vs, {%0, %1};\n"
               " mov.b64 vc, {%2, %3};\n"
               " mov.b64 vp, {%4, %5};\n"
               " mov.b64 vb, {%6, %7};\n"
               " mov.b64 vm, {%8, %9};\n"
               " add.rn.f32x2 vt, vs, vp;\n"
               " sub.rn.f32x2 ve, vb, vt;\n"
               " add.rn.f32x2 ve, ve, vm;\n"
               " add.rn.f32x2 vc, vc, ve;\n"
               " mov.b64 {%0, %1}, vt;\n"
               " mov.b64 {%2, %3}, vc;\n"
               "}"
               : "+f"(s0), "+f"(s1), "+f"(c0), "+f"(c1)
               : "f"(p0), "f"(p1), "f"(big0), "f"(big1), "f"(small0), "f"(small1));
}

// A finite FP32 operand has an integer significand times 2^e, e >= -149.
// Products therefore share the 2^-298 lattice. Eighteen limbs cover that
// lattice through bit 575, including the carry from all 7168 finite products.
// This guard path handles scale-product under/overflow and large cancellation
// without introducing an intermediate FP32 or FP64 rounding.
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
static_assert(kXqStageBarOff + 8 <= kProjFoldOff && kProjGuardOff >= kProjLastOff + 128,
              "idx proj scratch fits");

__device__ __forceinline__ void proj_qkfin_16rows(const MegaArgs &args, uint8_t *arena,
                                                  ConsumerI &cons, uint8_t *scratch, int cta,
                                                  uint32_t epoch, int P, int tid, int lane,
                                                  int warp) {
  // QKFIN operands (gamma/rope/eps/scale) do not depend on the projection or on xq: fetch them at
  // entry so their global-load latency overlaps the ring stream instead of sitting between the fold
  // and the head atomic.
  const int h = cta >> 3;
  QkfinPre pre;
  qkfin_prefetch(args, h, lane, warp, pre);
  // XQ is staged into op scratch by one complete producer bulk group (which itself waits
  // kCntXqReady when NORM runs).  Keep only the current page's four activation fragments and
  // two packed scale pairs live: this preserves the page/group arithmetic order while
  // avoiding the 28-group register hoist.
  mbar_wait(smem_u32(scratch + kXqStageBarOff), 0u);
  const uint32_t act_s = smem_u32(scratch + kIdxActOff);
  const uint32_t scl_s = smem_u32(scratch + kIdxActScaleOff);
  const int tok = lane >> 2, kb = (lane & 3) * 4;
  float run[4] = {0.f, 0.f, 0.f, 0.f};
  float corr[4] = {0.f, 0.f, 0.f, 0.f};
  float eb[4] = {0.f, 0.f, 0.f, 0.f};
  constexpr uint32_t kScaleOff = page_scale_off(1, kProjPageK / 32);
  // Retain all seven pages until any exceptional-range recomputation retires.
  // The producer can fill slot seven, then waits for these consumer retirements.
  static_assert(kProjPages < kIdxRingSlots, "projection guard needs all pages resident");
  const uint32_t item0 = cons.item;
  // Keep the four-group body compact across pages. Every page, group and
  // compensated FP32 addition retains its original order.
#pragma unroll 1
  for (int p = 0; p < kProjPages; ++p) {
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
    const uint32_t sub_s = cons.acquire_item(item0 + uint32_t(p));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int tg = (warp << 2) + i;
      const uint4 a = lds_128(sub_s + uint32_t(tg) * kFragBytes + uint32_t(lane) * 16u);
      float sa_lo, sa_hi;
      wt_scale_pair(sub_s, kScaleOff, tg, lane, sa_lo, sa_hi);
      const uint32_t spair = (i & 1) ? (sp[i >> 1] >> 16) : (sp[i >> 1] & 0xffffu);
      const float sb_lo = ue8m0_to_f32(spair & 0xffu);
      const float sb_hi = ue8m0_to_f32(spair >> 8);
      float d[4];
      qmma_zero(d, a, b0[i], b1[i]);
      const float scales[4] = {sa_lo * sb_lo, sa_lo * sb_hi, sa_hi * sb_lo, sa_hi * sb_hi};
      float v[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        v[j] = __fmul_rn(d[j], scales[j]);
        // E4M3 products lie on the 2^-18 lattice. The lower limit keeps a
        // scaled nonzero dot normal. At the upper limit, all 28 per-warp
        // magnitudes total at most 28*32*448^2*2^100 < FLT_MAX, so eliminating
        // the midpoint error bound cannot hide absolute-sum overflow.
        if (scales[j] < 0x1p-108f || scales[j] > 0x1p+100f)
          eb[j] = INFINITY;
      }
      two_sum_acc_pair(run[0], run[1], corr[0], corr[1], v[0], v[1]);
      two_sum_acc_pair(run[2], run[3], corr[2], corr[3], v[2], v[3]);
    }
  }
  // Fold all eight warps with their compensation residuals. Any FP32 association is
  // permitted under the public-byte bands.
  float *fold = reinterpret_cast<float *>(scratch + kProjFoldOff);
  float *ebuf = reinterpret_cast<float *>(scratch + kProjEbOff);
  float *cbuf = reinterpret_cast<float *>(scratch + kProjCorrOff);
  idx_store_partial(fold, warp, lane, run);
  idx_store_partial(ebuf, warp, lane, eb);
  idx_store_partial(cbuf, warp, lane, corr);
  consumer_sync();
  __nv_bfloat16 *dst = reinterpret_cast<__nv_bfloat16 *>(arena + arena::kQkProj);
  int *flags = reinterpret_cast<int *>(scratch + kProjFlagOff);
  if (tid < kQ * kIdxProjRowsPerCta) {
    const int t = tid >> 4, row = tid & 15;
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
    // The compensated FP32 value is rounded once to BF16, including values
    // near a BF16 midpoint. Retain the exact path for nonfinite intermediates
    // and exceptional scale ranges, so finite-domain cancellation remains
    // supported without forcing BF16 midpoints onto the exact path.
    flags[tid] = nonfinite ? 2 : 0;
    if (!nonfinite)
      dst[size_t(t) * kProjCols + cta * kIdxProjRowsPerCta + row] =
          __ushort_as_bfloat16(f32_to_bf16_bits(v));
  }
  consumer_sync();
  // Each warp recomputes exceptional (token,row) pairs from the resident
  // E4M3 operands. Integer accumulation retains even a tiny remainder after
  // arbitrarily separated finite exponents cancel; one RN32 precedes BF16.
  constexpr int kReplayItemsPerWarp = kQ * kIdxProjRowsPerCta / kConsumerWarps;
  static_assert(kReplayItemsPerWarp <= 32, "one ballot covers each warp's replay items");
  // Collect each warp's flags once, then retain its original ascending replay order.
  uint32_t pending = __ballot_sync(0xffffffffu, lane < kReplayItemsPerWarp &&
                                                    flags[warp + kConsumerWarps * lane] != 0);
#pragma unroll 1
  while (pending) {
    const int item = warp + kConsumerWarps * (__ffs(pending) - 1);
    pending &= pending - 1u;
    const int t = item >> 4, row = item & 15;
    const uint8_t *xrow = scratch + kIdxActOff + uint32_t(t) * kIdxActStride;
    {
      ExactProjectionSum exact;
      exact.clear();
      // Keep the rare exact path compact; iteration and integer-add order
      // match the unrolled exact form while avoiding seven fully expanded scalar dot bodies.
#pragma unroll 1
      for (int p = 0; p < kProjPages; ++p) {
        const uint32_t page_s =
            cons.ring.ring_s + ((item0 + uint32_t(p)) & (kIdxRingSlots - 1)) * kIdxRingSlotBytes;
        const int g = p * 32 + lane;
        const uint32_t frag_s = page_s + uint32_t(lane) * kFragBytes;
        const int reg_row = row >> 3, lane_row = (row & 7) * 4;
        const uint32_t sw =
            lds_u8(page_s + kScaleOff + uint32_t(lane) * 16u + uint32_t(2 * (row & 7) + reg_row));
        const uint32_t sx = lds_u8(scl_s + uint32_t(g) * kQ + uint32_t(t));
        const float xs = ue8m0_to_f32(sx), ws = ue8m0_to_f32(sw);
#pragma unroll 1
        for (int q = 0; q < 8; ++q) {
          const uint32_t wv = lds_u32(frag_s + uint32_t(lane_row + (q & 3)) * 16u +
                                      uint32_t(reg_row + ((q >> 2) << 1)) * 4u);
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
        dst[size_t(t) * kProjCols + cta * kIdxProjRowsPerCta + row] =
            __ushort_as_bfloat16(f32_to_bf16_bits(exact.round_fp32()));
    }
  }
#pragma unroll
  for (int p = 0; p < kProjPages; ++p)
    cons.release_item(item0 + uint32_t(p), lane);
  cons.item = item0 + uint32_t(kProjPages);
  consumer_sync(); // orders the row publishes before the release-atomic below
  // Head fold: the 8th arrival of head h runs the head's QKFIN in place.
  uint32_t *last_flag = reinterpret_cast<uint32_t *>(scratch + kProjLastOff);
  if (tid == 0) {
    uint32_t *w = reinterpret_cast<uint32_t *>(arena + arena::kCounters +
                                               size_t(kCntHead + h) * arena::kCounterLine);
    const uint32_t old = atom_add_release_gpu(w, 1u);
    const bool last = old + 1u == 8u * epoch;
    *last_flag = last ? 1u : 0u;
    if (last)
      fence_acquire_gpu(); // the 7 siblings' releases happened-before; acquire their kQkProj rows
  }
  consumer_sync();
  if (*last_flag != 0u) {
    qkfin_head(args, arena, h, P, lane, warp, pre);
    if (h == kIdxHeads) {
      idx_compress_block(args, P, lane,
                         warp); // the 8 ring rows are stored; compress the completed block (if any)
      Counter::at(arena, kCntKReady)
          .arrive(tid, false); // ring rows + compact rows published (1 arrival per epoch)
    } else {
      Counter::at(arena, kCntQkReady).arrive(tid, false); // 16 Q heads per epoch
    }
  }
}

// Producer: the 7 projection sub-pages of CTA `proj_cta` (one per ring item, all in flight through
// the 8 slots), then the xq stage: the 8 padded token rows + the scale table as one bulk group into
// op scratch (1 arrival + kXqStageBytes tx). Warp 8 lanes 0..7 issue one row copy each; xq is
// L2-resident, so no eviction hint: it is re-read by every PROJ CTA. When NORM runs this launch its
// counter gates the arena reads.
__device__ __forceinline__ void produce_idx_proj_pages(const MegaArgs &args, uint8_t *arena,
                                                       uint8_t *scratch, ProducerI &prod,
                                                       uint32_t epoch, const uint32_t *epoch_w,
                                                       int proj_cta) {
  const uint8_t *base = args.qk_pages + size_t(proj_cta) * kProjPages * kIdxProjPageBytes;
#pragma unroll 1
  for (int p = 0; p < kProjPages; ++p)
    prod.page(base + size_t(p) * kIdxProjPageBytes, kIdxProjPageBytes);
  // Retire this CTA's NORM readers before XQ staging reuses their shared addresses.
  if (proj_cta < kQ * proj::kNormSlices)
    named_sync(10, kBlock);
  if (prod.ptid < kQ) {
    if (prod.ptid == 0)
      Counter::at(arena, kCntXqReady)
          .spin(uint32_t(kQ * proj::kNormSlices) * (epoch_w ? epoch_get(epoch_w) : epoch));
    __syncwarp(0x000000ffu);
    fence_proxy_async_global();
    const uint32_t bar = smem_u32(scratch + kXqStageBarOff);
    if (prod.ptid == 0)
      mbar_arrive_expect_tx(bar, kXqStageBytes);
    __syncwarp(0x000000ffu);
    bulk_g2s(smem_u32(scratch + kIdxActOff) + uint32_t(prod.ptid) * kIdxActStride,
             arena + arena::kXqAttn + size_t(prod.ptid) * kH, uint32_t(kH), bar);
    if (prod.ptid == 0)
      bulk_g2s(smem_u32(scratch + kIdxActScaleOff), arena + arena::kXqAttnScales, uint32_t(kG) * kQ,
               bar);
  }
}

// =====================================================================================================================
// SCORE producer: one ring item per tile. The centroid rows of a tile are contiguous (payload
// 128 x 64 B, scales 128 x 8 B), so the whole item is 2 bulk copies issued by producer thread 0
// (never many small copies). A tile copies its data rows only (rows < data_rows_of(P): the blocks
// some token of the call scores; whole blocks, so the scale rows always form 16-byte multiples).
// Rows below ready_rows_of(P) belong to blocks completed by earlier calls and are copied at once;
// the rows of the block this call completes (present iff P mod 16 >= 9: exactly [ready_rows_of(P),
// data_rows_of(P))) are copied after kCntKReady (the K head stored the ring rows and the compact
// rows) behind a generic -> async proxy fence. A tile without data rows arrives without bytes.
// expect_tx covers the total, the mbarrier completes when every byte has landed. Producer thread 0
// supplies all kProducerWarps arrivals of the item (the other producer warps take no part in
// SCORE).
// =====================================================================================================================
template <bool kSingleWave, bool kHalfWave = false, bool kQuarterWave = false>
__device__ __forceinline__ void produce_score_tiles(const MegaArgs &args, uint8_t *arena,
                                                    ProducerI &prod, int cta, uint32_t epoch,
                                                    const uint32_t *epoch_w, int P) {
  static_assert(!(kHalfWave && kQuarterWave), "SCORE tile specializations are exclusive");
  constexpr int kTK = kQuarterWave ? kQuarterTileKeys : (kHalfWave ? kHalfTileKeys : kTileKeys);
  const int ntiles =
      kQuarterWave ? ntiles_quarter_of(P) : (kHalfWave ? ntiles_half_of(P) : ntiles_of(P));
  const int nrows_data = data_rows_of(P);
  const int nrows_ready = ready_rows_of(P);
  bool ready = false;
  const int ptid = prod.ptid;
#pragma unroll 1
  for (int tile = first_tile_of(cta); tile < ntiles; tile += kGrid) {
    const int row0 = tile * kTK;
    const int nrows =
        max(0, min(kTK, nrows_data - row0)); // data rows of this tile (a multiple of 4)
    const int n_early =
        max(0, min(nrows, nrows_ready - row0)); // rows of blocks completed by earlier calls
    prod.wait_empty();
    const uint32_t slot = prod.item & (kIdxRingSlots - 1);
    const uint32_t full = prod.ring.full_s + slot * 8;
    const uint32_t dst = prod.ring.ring_s + slot * kIdxRingSlotBytes;
    if (ptid == 0) {
      if (nrows > 0) {
        mbar_arrive_expect_tx(full, uint32_t(nrows) * 64u + uint32_t(nrows) * 8u);
        mbar_arrive_count(full, kProducerWarps - 1);
        if (n_early > 0) {
          bulk_g2s_hint(dst, args.idx_cache + size_t(row0) * 64, uint32_t(n_early) * 64u, full,
                        prod.policy);
          bulk_g2s_hint(dst + kTileScaleOff, args.idx_cache_scales + size_t(row0) * 8,
                        uint32_t(n_early) * 8u, full, prod.policy);
        }
        if (n_early < nrows) { // the rows of the block this call completes
          if (!ready) {
            Counter::at(arena, kCntKReady)
                .spin(epoch_w ? epoch_get(epoch_w)
                              : epoch); // the compact rows come from the K head alone
            fence_proxy_async_global();
            ready = true;
          }
          bulk_g2s_hint(dst + uint32_t(n_early) * 64u, args.idx_cache + size_t(row0 + n_early) * 64,
                        uint32_t(nrows - n_early) * 64u, full, prod.policy);
          bulk_g2s_hint(dst + kTileScaleOff + uint32_t(n_early) * 8u,
                        args.idx_cache_scales + size_t(row0 + n_early) * 8,
                        uint32_t(nrows - n_early) * 8u, full, prod.policy);
        }
      } else {
        mbar_arrive_count(full, kProducerWarps); // no data row to copy (frontier-only tile)
      }
    }
    prod.gather_end();
    if constexpr (kSingleWave)
      break;
  }
}

// =====================================================================================================================
// SCORE consumers: the operand staging of one tile (all 256 consumer threads).
// =====================================================================================================================
// B tile: the item's raw centroid rows (key n at n * 64, K32 chunk kc at + 16 kc) rearranged by
// 16-B chunks into the core-matrix layout at b_s (chunk (n, kc) -> kc * kOpLbo + (n >> 3) * kOpSbo
// + (n & 7) * 16). A warp moves eight consecutive rows: 512 contiguous source bytes and four
// 128-B destination runs. Rows at or beyond the item's data rows carry stale bytes; their D
// columns are never read (score_readout_chunks). The proxy fence orders the generic stores before
// the tensor core's async-proxy reads (the issuing thread fences again after the CTA barrier).
template <int kTK>
__device__ __forceinline__ void score_stage_tile(uint32_t slot_s, uint32_t b_s, int tid) {
  constexpr int kChunks = kTK * 4;
#pragma unroll
  for (int j = 0; j < (kChunks + kConsumerThreads - 1) / kConsumerThreads; ++j) {
    const int i = tid + j * kConsumerThreads;
    if (i < kChunks) {
      const int n = i >> 2, kc = i & 3;
      sts_128(b_s + uint32_t(kc) * kOpLbo + uint32_t(n >> 3) * kOpSbo + uint32_t(n & 7) * 16u,
              lds_128(slot_s + uint32_t(n) * 64u + uint32_t(kc) * 16u));
    }
  }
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

// Per-CTA scorer state. TMEM D rows m = t*16 + h: the lane of warp w holds row (w&3)*32 + lane,
// i.e. token t = 2*(w&3) + (lane>>4), head h = lane & 15; warps 0..3 read D columns [0,64) (blocks
// 0..15 of the tile), warps 4..7 columns [64,128) (blocks 16..31). Every (token, block) is produced
// exactly once per tile.
struct ScoreCta {
  uint64_t adesc, bdesc0, bdesc1; // K-major descriptors of A and the two 8 KiB round B buffers
  uint32_t b0_s, b1_s;            // B staging targets (round r writes B[r & 1])
  uint32_t bar_s;                 // 2 mma-done mbarriers (count 1, one per round D buffer)
  int p_t;    // visible tokens P + t + 1 of this lane's token (C_t = ceil(p_t / 16) visible blocks)
  int bs_t;   // Bs_t = floor((P + t) / 16): this lane's token scores the blocks b < bs_t only
  int nb, ne; // candidate block range of this lane's token
  int select_forced; // overfull forced sets histogram forced scores, not the middle range
  uint32_t *ghist;   // this lane's token histogram row (kHistArenaOff): key >> 24 bins
  uint32_t *gfine;   // this lane's token fine histogram row (arena kIdxFineHist): key >> 16 bins
  uint32_t chist_s;  // CTA-private coarse row (paired warps); 0 keeps direct global RED
  uint32_t *keys_t;  // lossless order keys of this lane's FP16 block scores
};
template <bool kExtended, bool kSingleWave, bool kAllPrivateCoarse = false>
__device__ __forceinline__ void score_cta_prep(ScoreCta &sc, const MegaArgs &args, uint8_t *arena,
                                               uint8_t *scratch, uint32_t a_s, int lane, int warp,
                                               int P) {
  sc.b0_s = a_s + kQImgBytes;
  sc.b1_s = sc.b0_s + kBTileBytes;
  sc.adesc = smem_desc_kmajor(a_s);
  sc.bdesc0 = smem_desc_kmajor(sc.b0_s);
  sc.bdesc1 = smem_desc_kmajor(sc.b1_s);
  sc.bar_s = smem_u32(scratch + kMmaBarOff);
  const int t = 2 * (warp & 3) + (lane >> 4);
  sc.p_t = P + t + 1;
  sc.bs_t = (P + t) / kBlockTokens; // the compact rows < 4 bs_t are this token's scoring domain
  const int C =
      (sc.p_t + kBlockTokens - 1) / kBlockTokens; // visible blocks (same formula as topk_publish)
  const ForcePlan fp = force_plan(C, args.idx_force_begin, args.idx_force_end);
  sc.nb = fp.nb;
  sc.ne = fp.ne;
  sc.select_forced = fp.select_forced;
  // Per-token coarse (key >> 24) and fine (key >> 16) histogram rows of SCORE.
  sc.ghist = reinterpret_cast<uint32_t *>(arena + kHistArenaOff) + t * 256;
  sc.gfine = reinterpret_cast<uint32_t *>(arena + arena::kIdxFineHist) + t * 65536;
  // Privatization amortizes its fixed row clear/merge only once a CTA can receive a second
  // SCORE tile wave. The multi-wave image pairs both warp quads on each token row. All shorter
  // runtime lengths keep the base path.
  if constexpr (kSingleWave) {
    sc.chist_s = 0u;
  } else {
    const bool private_row = ntiles_of(P) > kGrid;
    sc.chist_s = private_row && (kAllPrivateCoarse || warp < 4)
                     ? smem_u32(scratch + kScoreCoarseHistOff) + uint32_t(t) * 1024u
                     : 0u;
  }
  if constexpr (kExtended)
    sc.keys_t = reinterpret_cast<uint32_t *>(arena + args.idx_scores_off) +
                size_t(t) * args.idx_score_stride;
  else
    sc.keys_t =
        reinterpret_cast<uint32_t *>(arena + arena::kIdxScores) + size_t(t) * kIdxInlineScoreBlocks;
}
__device__ __forceinline__ void score_clear_coarse_local(const ScoreCta &sc, int lane) {
  if (sc.chist_s == 0u)
    return;
#pragma unroll 1
  for (int j = 0; j < 4; ++j) {
    const int bin = 4 * (lane & 15) + 64 * j;
    sts_128(sc.chist_s + uint32_t(bin) * 4u, make_uint4(0u, 0u, 0u, 0u));
  }
  __syncwarp();
}
// The multi-wave image pairs warps w and w+4 on the same token rows.  Split the
// private-row clear across those two warps: the lower quad owns bins [0,128), the
// upper quad bins [128,256).  Round 0's consumer barrier publishes every zero
// before any shared RED; the split only divides the serial work per warp.
__device__ __forceinline__ void score_clear_coarse_local_paired(const ScoreCta &sc, int lane,
                                                                int warp) {
  if (sc.chist_s == 0u)
    return;
  const int j0 = (warp >> 2) * 2;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int bin = 4 * (lane & 15) + 64 * (j0 + j);
    sts_128(sc.chist_s + uint32_t(bin) * 4u, make_uint4(0u, 0u, 0u, 0u));
  }
  __syncwarp();
}
__device__ __forceinline__ void score_flush_coarse_local(const ScoreCta &sc, int lane) {
  if (sc.chist_s == 0u)
    return;
  // The caller retires every paired-warp shared RED before the lower warp enters this merge.
  // Merge nonzero bins before the all-consumer ScoreDone rendezvous.
  __syncwarp();
#pragma unroll 1
  for (int j = 0; j < 4; ++j) {
    const int bin = 4 * (lane & 15) + 64 * j;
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
// After the paired-writer retirement barrier, both consumer quads split the
// 256-bin merge exactly as they split the clear.  Every bin is loaded
// and globally reduced once; the caller's following 256-thread rendezvous
// orders all eight warps' REDs before ScoreDone.
__device__ __forceinline__ void score_flush_coarse_local_paired(const ScoreCta &sc, int lane,
                                                                int warp) {
  if (sc.chist_s == 0u)
    return;
  __syncwarp();
  const int j0 = (warp >> 2) * 2;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int bin = 4 * (lane & 15) + 64 * (j0 + j);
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
// Issue round r's GEMM (single thread): two chained K = 64 block-scaled MMAs into D[r&1] (the
// first overwrites, the second accumulates), then commit -> the round buffer's mma-done mbarrier.
// The MMA reads the round's B buffer and tile scales and the call's A image and index-Q scales.
template <bool kHalfWave = false, bool kQuarterWave = false>
__device__ __forceinline__ void score_issue_round(const ScoreCta &sc, uint32_t tmem, int r) {
  static_assert(!(kHalfWave && kQuarterWave), "SCORE tile specializations are exclusive");
  constexpr int kTK = kQuarterWave ? kQuarterTileKeys : (kHalfWave ? kHalfTileKeys : kTileKeys);
  constexpr uint32_t kIdesc = idesc_nvf4(kTK);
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
// Forced blocks carry the +inf sentinel and are excluded from the candidate histograms.
// If the plan ranks the forced set itself, publish its actual keys and histogram counts.
__device__ __forceinline__ void score_store_and_count(const ScoreCta &sc, float block_max, int b) {
  const bool forced = b < sc.nb || b >= sc.ne;
  const bool valid = b < (sc.p_t + kBlockTokens - 1) / kBlockTokens;
  const uint32_t key = block_score_key(block_max);
  sc.keys_t[b] = (forced && !sc.select_forced) ? 0xff800000u : key;
  if (valid && forced == bool(sc.select_forced)) {
    if (sc.chist_s != 0u)
      red_shared_add(sc.chist_s + (key >> 24) * 4u, 1u);
    else
      red_relaxed_gpu_add(sc.ghist + (key >> 24), 1u); // pass-1 bins: key bits 31..24
    red_relaxed_gpu_add(sc.gfine + (key >> 16),
                        1u); // pass-2 bins: key bits 31..16 (entry-zeroed each call)
  }
}
// Reduce sixteen head rows while scattering the sixteen block columns: lane h
// keeps column h. At each stage a lane sends the half its partner owns and
// retains its own half. All indices remain compile-time constants.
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

// Head-major readout: D columns are the tile's centroid rows, D rows the (token, head) pairs. One
// warp quad reads kChunks x 16 columns = 4 kChunks blocks (4 centroid rows per block). For each
// block the lane's (t, h) value is the maximum of the block's 4 columns when the block lies inside
// the token's scoring domain (b < Bs_t: complete and strictly before the token's own block; those
// rows are always data rows of the tile), else -INF (the frontier
// block and the blocks beyond the token's visible range; the forced window publishes the frontier
// as +inf through score_store_and_count, and the columns of dead rows are never read). The 16-lane
// head maximum follows (xor 1/2/4/8 over the token group) and lane (lane & 15) == k publishes block
// k of the quad's range: FP16 score key store + candidate histogram REDs.
template <int kChunks>
__device__ __forceinline__ void score_readout_chunks(const ScoreCta &sc, uint32_t taddr, int key0,
                                                     int nblocks, int lane) {
  static_assert(kChunks == 1 || kChunks == 2 || kChunks == 4,
                "16-column TMEM chunks per warp quad");
  constexpr int kBlocks = 4 * kChunks;
  float r[kChunks][16];
#pragma unroll
  for (int c = 0; c < kChunks; ++c)
    tmem_ld16(taddr + 16u * c, r[c]);
  tmem_ld_wait();
  const int sel = lane & 15;
  const int b0 = key0 / kRowsPerBlock; // first block of this quad's range
  if constexpr (kChunks == 4) {
    float maxima[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      maxima[k] = -INFINITY;
      if (b0 + k < sc.bs_t) {
        const float *rc = r[k >> 2];
        const int j0 = 4 * (k & 3);
        maxima[k] = fmaxf(fmaxf(rc[j0], rc[j0 + 1]), fmaxf(rc[j0 + 2], rc[j0 + 3]));
      }
    }
    const float mine = score_head_reduce_scatter(maxima, lane);
    const int b = b0 + sel;
    if (b < nblocks)
      score_store_and_count(sc, mine, b);
    return;
  }
  float mine = -INFINITY;
#pragma unroll
  for (int k = 0; k < kBlocks; ++k) {
    float v = -INFINITY;
    if (b0 + k < sc.bs_t) { // inside this token's scoring domain (whole blocks)
      const float *rc = r[k >> 2];
      const int j0 = 4 * (k & 3);
      v = fmaxf(fmaxf(rc[j0], rc[j0 + 1]), fmaxf(rc[j0 + 2], rc[j0 + 3]));
    }
#pragma unroll
    for (int o = 1; o <= 8; o <<= 1)
      v = fmaxf(v, __shfl_xor_sync(kFull, v, o)); // max over the 16 heads of the token group
    if (sel == k)
      mine = v;
  }
  if (sel < kBlocks) {
    const int b = b0 + sel;
    if (b < nblocks)
      score_store_and_count(sc, mine, b);
  }
}
// Read the quad's half of a tile's D columns and emit its block scores: full tile = 64 columns
// (16 blocks) per quad, half-wave 32 columns (8 blocks), quarter-wave 16 columns (4 blocks).
template <bool kHalfWave = false, bool kQuarterWave = false>
__device__ __forceinline__ void score_readout_half(const ScoreCta &sc, uint32_t taddr, int tile,
                                                   int nblocks, int lane, int warp) {
  static_assert(!(kHalfWave && kQuarterWave), "SCORE tile specializations are exclusive");
  const int key0 = kQuarterWave ? tile * kQuarterTileKeys + (warp >> 2) * 16
                                : (kHalfWave ? tile * kHalfTileKeys + (warp >> 2) * 32
                                             : tile * kTileKeys + (warp >> 2) * 64);
  if constexpr (kQuarterWave)
    score_readout_chunks<1>(sc, taddr, key0, nblocks, lane);
  else if constexpr (kHalfWave)
    score_readout_chunks<2>(sc, taddr, key0, nblocks, lane);
  else
    score_readout_chunks<4>(sc, taddr, key0, nblocks, lane);
}
// Wait round r's mma-done mbarrier (acquire ordering for the TMEM reads that follow); also the
// WAR gate before round r + 2 rewrites B[r & 1], its tile-scale columns and D[r & 1].
__device__ __forceinline__ void score_readout_wait(const ScoreCta &sc, int r) {
  mbar_wait(sc.bar_s + uint32_t(r & 1) * 8u, uint32_t(r >> 1) & 1u);
  tcgen05_fence_after_sync();
}
// Emit the block scores of round r's tile from D[r & 1]; the caller already waited mma-done(r).
template <bool kHalfWave = false, bool kQuarterWave = false>
__device__ __forceinline__ void score_readout_data(const ScoreCta &sc, uint32_t tmem, int r,
                                                   int tile, int nblocks, int lane, int warp) {
  static_assert(!(kHalfWave && kQuarterWave), "SCORE tile specializations are exclusive");
  const uint32_t q = uint32_t(r & 1);
  const uint32_t col = kQuarterWave
                           ? uint32_t(warp >> 2) * 16u
                           : (kHalfWave ? uint32_t(warp >> 2) * 32u : uint32_t(warp >> 2) * 64u);
  const uint32_t taddr = tmem + ((uint32_t(warp & 3) * 32u) << 16) + q * kTmemDStride + col;
  score_readout_half<kHalfWave, kQuarterWave>(sc, taddr, tile, nblocks, lane, warp);
  tcgen05_fence_before_sync();
}
// Wait round r's mma-done mbarrier and emit the block scores of its tile.
template <bool kHalfWave = false, bool kQuarterWave = false>
__device__ __forceinline__ void score_readout_round(const ScoreCta &sc, uint32_t tmem, int r,
                                                    int tile, int nblocks, int lane, int warp) {
  score_readout_wait(sc, r);
  score_readout_data<kHalfWave, kQuarterWave>(sc, tmem, r, tile, nblocks, lane, warp);
}

// =====================================================================================================================
// TOPK: exact selection for one token (256 consumer threads). candidates = [nb, ne)
// (non-forced ids);
//   needed = 128 - |forced|; a radix descent over the 32-bit encoding of the FP16 score (2
//   SCORE-built passes + up to 2 refinement passes) finds the threshold prefix and how many
//   equal-prefix ids to take (smallest ids first); a stable ascending compaction emits the 128 ids
//   in ascending order (set semantics, order free).
// =====================================================================================================================
__device__ __forceinline__ uint32_t block_excl_sum(uint32_t v, uint32_t &total,
                                                   uint32_t *wsum /* smem [9] */, int lane,
                                                   int warp) {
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
__device__ __forceinline__ uint32_t block_excl_sum_u32(uint32_t v, uint32_t &total,
                                                       uint32_t *wsum /* smem [9] */, int lane,
                                                       int warp) {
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
// Warp 0: the digit where the descending cumulative histogram first reaches `rank` (1 <= rank <=
// total), and the rank inside that digit. Lane l owns the 8 descending bins 255-8l .. 248-8l; one
// warp scan locates the lane, 8 shuffles the bin.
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
  int r = rank - (__shfl_sync(kFull, incl, wl) -
                  __shfl_sync(kFull, tot, wl)); // rank inside lane wl's 8 bins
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
// Warp-0 register form of digit_select_warp reading the 256 bins straight from a global histogram.
// Lane view v[j] = g[32j + lane], so all eight load instructions are fully coalesced (the 8-sector
// footprint of a 256-thread hist[tid] load). The strictly descending 255..0
// bin walk becomes: descending row walk on the eight __reduce_add_sync row totals, then an in-row
// descending lane suffix scan (shfl_down) with the crossing lane taken from the ballot's highest
// set bit. Selection arithmetic is identical bin for bin to digit_select_warp; additionally returns
// the selected bin's population (the hist[digit] operand of misc[3]). Every lane returns
// the same digit/rank/population, so no shared-memory publish or block barrier is required.
__device__ __forceinline__ void digit_select_warp_coal(const uint32_t *__restrict__ g, int rank,
                                                       int &out_digit, int &out_rank, int &out_pop,
                                                       int lane) {
  int v[8];
#pragma unroll
  for (int j = 0; j < 8; ++j)
    v[j] = int(g[32 * j + lane]);
  int R[8];
#pragma unroll
  for (int j = 0; j < 8; ++j)
    R[j] = __reduce_add_sync(kFull, v[j]);
  int jsel = 0, before = 0, rowcum = 0;
#pragma unroll
  for (int j = 7; j >= 0; --j) { // rowcum grows as j falls; the crossing row is unique
    if (rowcum < rank && rowcum + R[j] >= rank) {
      jsel = j;
      before = rowcum;
    }
    rowcum += R[j];
  }
  const int rprime = rank - before; // rank inside row jsel, 1 <= rprime <= R[jsel]
  int w = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j)
    if (j == jsel)
      w = v[j];
  int suffix = w; // suffix(l) = sum_{l' >= l} v[jsel][l']
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int p = __shfl_down_sync(kFull, suffix, o);
    if (lane + o < 32)
      suffix += p;
  }
  const uint32_t hit = __ballot_sync(kFull, suffix >= rprime); // contiguous from lane 0; nonempty
  const int lsel = 31 - __clz(hit);                            // largest lane with suffix >= rprime
  const int vsel = __shfl_sync(kFull, w, lsel);
  const int ssel = __shfl_sync(kFull, suffix, lsel);
  out_digit = 32 * jsel + lsel;
  out_rank = rprime - (ssel - vsel);
  out_pop = vsel;
}

// TopK takes keys above the radix threshold, then the smallest block ids tied at it.
// The coarse and fine histograms and the staged rows all use block_score_key.

// Digit histogram of the radix members i in [0, n) whose key bits above the digit equal `prefix`
// (no filter when shift == 24): hist[d] = |{i : member, key >> (shift + 8) == prefix, (key >>
// shift) & 255 == d}|. `row` is the encoded score row (shared stage or the global private image).
// Plain shared atomics into the 8 per-warp planes; ends with hist[256] reduced and visible to
// every consumer.
__device__ __forceinline__ void topk_digit_hist(const uint32_t *row, int n, const ForcePlan &fp,
                                                int shift, uint32_t prefix, int *hist, int *whist,
                                                int tid, int lane, int warp) {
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
        if (radix_member(i, fp)) {
          const uint32_t k = value[j];
          if (!filter || (k >> (shift + 8)) == prefix)
            atomicAdd(wh + int((k >> shift) & 255u), 1);
        }
      }
    }
    for (int i = (nvec << 2) + tid; i < n; i += kConsumerThreads) {
      if (radix_member(i, fp)) {
        const uint32_t k = row[i];
        if (!filter || (k >> (shift + 8)) == prefix)
          atomicAdd(wh + int((k >> shift) & 255u), 1);
      }
    }
  } else {
#pragma unroll 1
    for (int base = warp * 32; base < n; base += kConsumerWarps * 32) {
      const int i = base + lane;
      if (i < n && radix_member(i, fp)) {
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
// Quarter-local variant used by the split long-row path.  `row[0..n)` is the staged slice for
// global ids [base_id, base_id+n); forced membership therefore uses the global id while score loads
// stay quarter-local.
__device__ __forceinline__ void topk_digit_hist_slice(const uint32_t *row, int base_id, int n,
                                                      const ForcePlan &fp, int shift,
                                                      uint32_t prefix, int *hist, int *whist,
                                                      int tid, int lane, int warp) {
  const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
  uint4 *whist4 = reinterpret_cast<uint4 *>(whist);
  whist4[tid] = zero;
  whist4[tid + kConsumerThreads] = zero;
  consumer_sync();
  int *wh = whist + warp * 256;
  if (n >= 4 * kConsumerThreads) {
    const int nvec = n >> 2;
#pragma unroll 1
    for (int vi = tid; vi < nvec; vi += kConsumerThreads) {
      const uint4 key = reinterpret_cast<const uint4 *>(row)[vi];
      const uint32_t value[4] = {key.x, key.y, key.z, key.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int i = 4 * vi + j;
        const int gi = base_id + i;
        if (radix_member(gi, fp)) {
          const uint32_t k = value[j];
          if ((k >> (shift + 8)) == prefix)
            atomicAdd(wh + int((k >> shift) & 255u), 1);
        }
      }
    }
    for (int i = (nvec << 2) + tid; i < n; i += kConsumerThreads) {
      const int gi = base_id + i;
      if (radix_member(gi, fp)) {
        const uint32_t k = row[i];
        if ((k >> (shift + 8)) == prefix)
          atomicAdd(wh + int((k >> shift) & 255u), 1);
      }
    }
  } else {
#pragma unroll 1
    for (int base = warp * 32; base < n; base += kConsumerWarps * 32) {
      const int i = base + lane;
      const int gi = base_id + i;
      if (i < n && radix_member(gi, fp)) {
        const uint32_t k = row[i];
        if ((k >> (shift + 8)) == prefix)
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
// Warp 0 selects the digit of hist[] at which the descending cumulative count reaches `rank` and
// extends the threshold prefix by it: misc[0] = (misc[0] << 8) | digit, misc[1] = shift, misc[2] =
// rank inside the digit, misc[3] = the digit's population. Every consumer thread calls it; ends
// with a consumer barrier.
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
// Refinement passes 3 and 4 (key bits 15..8, then 7..0) inside the current threshold bin, each
// taken only while the bin's population exceeds the rank still needed (otherwise every member of
// the bin is selected and no finer threshold is required). On entry misc holds the pass-2 result
// (16-bit prefix) behind a consumer barrier.
__device__ __forceinline__ void topk_refine(const uint32_t *row, int n, const ForcePlan &fp,
                                            int *hist, int *whist, int *misc, int tid, int lane,
                                            int warp) {
#pragma unroll 1
  for (int shift = 8; shift >= 0; shift -= 8) {
    if (misc[2] >= misc[3])
      break; // take_all_equal at this prefix length
    topk_digit_hist(row, n, fp, shift, uint32_t(misc[0]), hist, whist, tid, lane, warp);
    topk_select_digit(hist, misc[2], shift, misc, lane, warp);
  }
}
// Fully distributed exchange of four slice-local histograms. Threads 0..127 publish paired bins
// before any poll; those same 128 threads each read one paired-bin record from the other three
// quarters, then update both bins. One thread per paired bin (rather than tid>>1) keeps the two
// threads of a pair from issuing identical B128 snapshots/retries. The payload is self-contained.
// The call epoch is unique per launch, so a stale record is never taken for this call's.
__device__ __forceinline__ void topk_hist_exchange(uint8_t *arena, int t, int qq, int pass,
                                                   uint32_t epoch, int *hist, int *misc, int tid) {
  uint32_t tag = epoch;
  uint8_t *base =
      arena + kTopkXchgOff + size_t(pass) * kTopkXchgPassBytes + size_t(t) * kTopkXchgTokBytes;
  if (tid < 128)
    st_rec(base + size_t(qq) * kTopkXchgQBytes + size_t(tid) * 16, uint32_t(hist[2 * tid]),
           uint32_t(hist[2 * tid + 1]), 0u, tag);
  consumer_sync();
  if (tid < 128) {
    const int rec = tid;
    const uint8_t *addr[kTopkSplit - 1];
    uint64_t lo[kTopkSplit - 1], hi[kTopkSplit - 1];
    uint32_t pending = 0u;
#pragma unroll
    for (int j = 0; j < kTopkSplit - 1; ++j) {
      const int q = (qq + j + 1) & (kTopkSplit - 1);
      addr[j] = base + size_t(q) * kTopkXchgQBytes + size_t(rec) * 16;
      ld_rec(addr[j], lo[j], hi[j]);
      pending |= uint32_t(uint32_t(hi[j] >> 32) != tag) << j;
    }
    while (pending) {
      __nanosleep(32);
#pragma unroll
      for (int j = 0; j < kTopkSplit - 1; ++j)
        if ((pending >> j) & 1u) {
          ld_rec(addr[j], lo[j], hi[j]);
          if (uint32_t(hi[j] >> 32) == tag)
            pending &= ~(1u << j);
        }
    }
    int sum0 = hist[2 * tid], sum1 = hist[2 * tid + 1];
#pragma unroll
    for (int j = 0; j < kTopkSplit - 1; ++j) {
      sum0 += int(uint32_t(lo[j]));
      sum1 += int(uint32_t(lo[j] >> 32));
    }
    hist[2 * tid] = sum0;
    hist[2 * tid + 1] = sum1;
  }
  consumer_sync();
}
// Cooperative passes 3/4: every quarter scans only its staged slice, exchanges partial bin counts
// in parallel, and performs the identical digit selection. All CTAs take the same early-exit
// decision from global pass state.
__device__ __forceinline__ void topk_refine_quarter(const uint32_t *row, int q0, int qn,
                                                    const ForcePlan &fp, uint8_t *arena, int t,
                                                    int qq, uint32_t epoch, int *hist, int *whist,
                                                    int *misc, int tid, int lane, int warp) {
#pragma unroll 1
  for (int pass = 0; pass < 2; ++pass) {
    if (misc[2] >= misc[3])
      break;
    const int shift = 8 - 8 * pass;
    topk_digit_hist_slice(row, q0, qn, fp, shift, uint32_t(misc[0]), hist, whist, tid, lane, warp);
    topk_hist_exchange(arena, t, qq, pass, epoch, hist, misc, tid);
    topk_select_digit(hist, misc[2], shift, misc, lane, warp);
  }
}
// Membership of one candidate against the threshold prefix.
__device__ __forceinline__ void topk_classify(uint32_t key, uint32_t thr, int shift, bool &sure,
                                              bool &eq) {
  const uint32_t kp = key >> shift;
  sure = kp > thr;
  eq = kp == thr;
}

// Capacity path for rows larger than the 16,384-block inline image: scans the setup-sized private
// lossless-key row in global memory directly (every pass, including the refinement passes) and uses
// only O(256 + TopK) shared state. One CTA per token owns the whole stable ascending walk, so
// arbitrary valid row lengths need no fixed compaction masks or additional inter-CTA workspace.
// Deliberately out of line to preserve hot-path registers.
__device__ __noinline__ void topk_select_streaming(const MegaArgs &args, uint8_t *arena, int cta,
                                                   const uint32_t *__restrict__ scores_t, int t,
                                                   int count, int fb, int fe, uint8_t *scratch,
                                                   int tid, int lane, int warp) {
  int *hist = reinterpret_cast<int *>(scratch + kHistOff);
  int *whist = reinterpret_cast<int *>(scratch + kWHistOff);
  int *ids = reinterpret_cast<int *>(scratch + kIdsOff);
  int *misc =
      reinterpret_cast<int *>(scratch + kMiscOff); // 0 thr, 1 shift, 2 equal_needed, 3 equal_total
  uint32_t *wsum = reinterpret_cast<uint32_t *>(misc + 8); // [9]
  const uint32_t *ghist = reinterpret_cast<const uint32_t *>(arena + kHistArenaOff) + t * 256;
  const ForcePlan fp = force_plan(count, fb, fe);
  const int needed = fp.rank;
  if (tid == 0) {
    misc[0] = 0;
    misc[1] = 16;
    misc[2] = needed;
    misc[3] = 0;
  }
  if (needed > 0) {
    hist[tid] = int(ghist[tid]);
    consumer_sync();
    topk_select_digit(hist, needed, 24, misc, lane, warp);
    hist[tid] = int(reinterpret_cast<const uint32_t *>(
        arena + arena::kIdxFineHist)[t * 65536 + ((misc[0] << 8) | tid)]);
    consumer_sync();
    topk_select_digit(hist, misc[2], 16, misc, lane, warp);
    topk_refine(scores_t, count, fp, hist, whist, misc, tid, lane, warp);
  } else {
    consumer_sync();
  }
  // direct global scan in place of staging
  const uint32_t thr = uint32_t(misc[0]);
  const int shift = misc[1];
  const int equal_needed = max(misc[2], 0);
  const bool take_all_equal = equal_needed >= misc[3];
  const int items = (count + kConsumerThreads - 1) / kConsumerThreads;
  const int i0 = tid * items;
  const int nitem = max(0, min(items, count - i0));
  uint32_t local_sure = 0, local_equal = 0;
#pragma unroll 1
  for (int j = 0; j < nitem; ++j) {
    const int i = i0 + j;
    const bool forced = forced_id(i, fp);
    bool sure = !fp.select_forced && forced;
    bool equal = false;
    if (radix_member(i, fp) && needed > 0)
      topk_classify(scores_t[i], thr, shift, sure, equal);
    local_sure += sure ? 1u : 0u;
    local_equal += equal ? 1u : 0u;
  }
  uint32_t total_sure, total_equal;
  const uint32_t pre_sure = block_excl_sum_u32(local_sure, total_sure, wsum, lane, warp);
  const uint32_t pre_equal = block_excl_sum_u32(local_equal, total_equal, wsum, lane, warp);
  int sb = int(pre_sure), eb = int(pre_equal);
#pragma unroll 1
  for (int j = 0; j < nitem; ++j) {
    const int i = i0 + j;
    const bool forced = forced_id(i, fp);
    bool sure = !fp.select_forced && forced;
    bool equal = false;
    if (radix_member(i, fp) && needed > 0)
      topk_classify(scores_t[i], thr, shift, sure, equal);
    int slot = -1;
    if (sure)
      slot = sb + (take_all_equal ? eb : min(eb, equal_needed));
    else if (equal && (take_all_equal || eb < equal_needed))
      slot = sb + eb;
    if (slot >= 0 && slot < kTopK)
      ids[slot] = i;
    sb += sure ? 1 : 0;
    eb += equal ? 1 : 0;
  }
  consumer_sync();
}
// count > 128. Leaves the 128 ascending ids in scratch[kIdsOff]. Radix passes 1/2 come from the
// SCORE-built arena histograms when SCORE ran this epoch (score_ran); the lossless-key row is
// bulk-staged into shared memory meanwhile and serves the refinement passes and the compaction.
template <bool kWarpAcquire>
__device__ __forceinline__ void topk_select(const MegaArgs &args, uint8_t *arena, int cta,
                                            const uint32_t *__restrict__ scores_t, int t, int count,
                                            int fb, int fe, uint8_t *scratch, uint32_t epoch,
                                            int tid, int lane, int warp) {
  const uint32_t *row =
      reinterpret_cast<const uint32_t *>(scratch + kKeysOff); // staged FP16 score key row
  int *hist = reinterpret_cast<int *>(scratch + kHistOff);
  int *whist = reinterpret_cast<int *>(scratch + kWHistOff);
  int *ids = reinterpret_cast<int *>(scratch + kIdsOff);
  int *misc =
      reinterpret_cast<int *>(scratch + kMiscOff); // 0 thr, 1 shift, 2 equal_needed, 3 equal_total
  uint32_t *wsum = reinterpret_cast<uint32_t *>(misc + 8); // [9]
  uint32_t *ghist = reinterpret_cast<uint32_t *>(arena + kHistArenaOff) + t * 256;
  const ForcePlan fp = force_plan(count, fb, fe);
  const int needed = fp.rank;
  if constexpr (kWarpAcquire) {
    // Only warp 0 consumes SCORE data before the staged-row publication barrier below.  Let its
    // leader acquire ScoreDone directly and propagate that acquire within the warp, avoiding the
    // caller's otherwise-redundant 256-thread Counter::wait barrier.  The final consumer_sync
    // still publishes the acquire, threshold words and completed key TMA to every compaction warp.
    if (warp == 0) {
      if (lane == 0)
        Counter::at(arena, kCntScoreDone).spin(uint32_t(kGrid) * epoch);
      __syncwarp();
    }
  }
  if (tid == 0) {
    misc[0] = 0;
    misc[1] = 16;
    misc[2] = needed;
    misc[3] = 0;
    // Bulk-stage the lossless FP16 score key row (one TMA copy, <= 64 KiB, overlapping pass 1).
    // ScoreDone was acquired either by the caller or by warp 0 above; order the async-proxy read
    // after those generic writes.
    fence_proxy_async_global();
    const uint32_t bar = smem_u32(misc + 18); // 8 B aligned one-shot mbarrier inside the misc words
    mbar_init(bar, 1);
    mbar_fence_init();
    const uint32_t bytes =
        (uint32_t(count) * 4u + 15u) & ~15u; // tail bytes stay inside the 16384-entry row
    mbar_arrive_expect_tx(bar, bytes);
    bulk_g2s(smem_u32(scratch + kKeysOff), scores_t, bytes, bar);
  }
  // ---- short-row passes 1/2: warp-0 register-resident digit selection
  // --------------------------- Both passes read only the SCORE-built candidate histograms
  // (coarse key>>24 bins at kHistArenaOff and the selected coarse digit's 256 fine key>>16 bins
  // at kIdxFineHist), whose visibility is ordered by either the caller's block-wide acquire or
  // warp 0's direct acquire above. Warp 0 loads each 256-bin histogram coalesced (v[j] = g[32j +
  // lane], a 256-thread load's sector footprint) and both digit selections run on warp
  // reductions/shuffles alone, with no smem hist[] publishes and no per-pass consumer barriers.
  // The single consumer barrier below jointly publishes the final misc control words (lane 0) and
  // the staged key row (tid 0's mbar_wait) to every consumer thread; hist[] and whist[] are first
  // touched again inside topk_refine, which zeroes and republishes them itself under its own
  // barriers.
  if (warp == 0 && needed > 0) {
    int d1, r1, pop1;
    digit_select_warp_coal(ghist, needed, d1, r1, pop1, lane);
    const uint32_t *fine = reinterpret_cast<const uint32_t *>(arena + arena::kIdxFineHist) +
                           size_t(t) * 65536 + (uint32_t(d1) << 8);
    int d2, r2, pop2;
    digit_select_warp_coal(fine, r1, d2, r2, pop2, lane);
    if (lane == 0) {
      misc[0] = (d1 << 8) | d2;
      misc[1] = 16;
      misc[2] = r2;
      misc[3] = pop2;
    }
    // needed <= 0 keeps tid 0's {0, 16, needed, 0} init: the control words for the
    // all-forced plan.
  }
  if (tid == 0)
    mbar_wait(smem_u32(misc + 18), 0u);
  consumer_sync(); // staged row + misc control words visible to every consumer thread
  if (needed > 0)
    topk_refine(row, count, fp, hist, whist, misc, tid, lane, warp);
  const uint32_t thr = uint32_t(misc[0]);
  const int shift = misc[1];
  const int equal_needed = max(misc[2], 0);
  const bool take_all_equal = equal_needed >= misc[3];
  // Stable ascending compaction. This single-CTA selector is reached only from topk_publish's
  // short-row path, count < kTopkSplitMinC == 4096, hence items <= 16: one membership-mask pair
  // suffices here; the two-mask, <=64-item implementation covers inline rows as large as
  // kMaxBlocks.
  const int items = (count + kConsumerThreads - 1) / kConsumerThreads;
  const int i0 = tid * items;
  const int nitem = max(0, min(items, count - i0));
  uint32_t sure_mask = 0u, eq_mask = 0u;
#pragma unroll 1
  for (int j = 0; j < nitem; ++j) {
    const int i = i0 + j;
    const bool forced = forced_id(i, fp);
    bool sure = !fp.select_forced && forced;
    bool eq = false;
    if (radix_member(i, fp) && needed > 0)
      topk_classify(row[i], thr, shift, sure, eq);
    const uint32_t bit = 1u << j;
    if (sure)
      sure_mask |= bit;
    if (eq)
      eq_mask |= bit;
  }
  const uint32_t packed = (uint32_t(__popc(sure_mask)) << 16) | uint32_t(__popc(eq_mask));
  uint32_t total;
  const uint32_t pre = block_excl_sum(packed, total, wsum, lane, warp);
  int sb = int(pre >> 16), eb = int(pre & 0xffffu);
#pragma unroll 1
  for (uint32_t m = sure_mask | eq_mask; m; m &= m - 1u) {
    const int j = __ffs(m) - 1;
    const bool sure = (sure_mask >> j) & 1u;
    int slot = -1;
    if (sure)
      slot = sb + (take_all_equal ? eb : min(eb, equal_needed));
    else if (take_all_equal || eb < equal_needed)
      slot = sb + eb;
    if (slot >= 0 && slot < kTopK)
      ids[slot] = i0 + j;
    sb += sure ? 1 : 0;
    eb += sure ? 0 : 1;
  }
  consumer_sync();
}

// Split form for long candidate rows: this CTA owns global candidate ids [q0, q1) of token t
// (quarter qq of kTopkSplit). Threshold selection reads the same SCORE-built histograms as the
// single-CTA form and, for the refinement passes, four quarter-local lossless-key slices. Every
// quarter publishes paired partial-bin records and sums the other three quarters in parallel, so
// all derive the identical threshold prefix, equal_needed and total-equal count without
// staging/scanning the complete row four times. Compaction then runs over the local slice, with
// selected ids stored directly into their global arena slots. A 16 B epoch-tagged record per
// quarter carries its (sure, equal) candidate counts, turning local prefix sums into global slot
// bases; because quarters partition the ids in ascending order, the global stable-ascending
// compaction and the smaller-id equal-tie representative are preserved exactly. The last-arriving
// quarter (release/acquire on kCntTopkQ + t) publishes the LL records and the length.
template <bool kWarpAcquire>
__device__ __forceinline__ void
topk_select_quarter(const MegaArgs &args, uint8_t *arena, int cta,
                    const uint32_t *__restrict__ scores_t, int t, int count, int fb, int fe,
                    uint8_t *scratch, uint32_t epoch, int q0, int q1, int qq, int *ids_g,
                    int *len_g, int tid, int lane, int warp) {
  const uint32_t *row =
      reinterpret_cast<const uint32_t *>(scratch + kKeysOff); // staged lossless key slice
  int *hist = reinterpret_cast<int *>(scratch + kHistOff);
  int *whist = reinterpret_cast<int *>(scratch + kWHistOff);
  int *misc = reinterpret_cast<int *>(
      scratch + kMiscOff); // 0 thr, 1 shift, 2 equal_needed, 3 equal_total, 20/21 bases, 22 last
  uint32_t *wsum = reinterpret_cast<uint32_t *>(misc + 8); // [9]
  const uint32_t *ghist = reinterpret_cast<const uint32_t *>(arena + kHistArenaOff) + t * 256;
  const ForcePlan fp = force_plan(count, fb, fe);
  const int needed = fp.rank;
  const int qn = q1 - q0;
  if constexpr (kWarpAcquire) {
    // Inline quarters need SCORE visibility first only in warp 0: lane 0 acquires the
    // counter and the warp rendezvous carries it to the coalesced coarse/fine histogram loads.
    // The consumer_sync after the key-TMA wait is the sole block-wide publication edge.
    if (warp == 0) {
      if (lane == 0)
        Counter::at(arena, kCntScoreDone).spin(uint32_t(kGrid) * epoch);
      __syncwarp();
    }
  }
  if (tid == 0) {
    misc[0] = 0;
    misc[1] = 16;
    misc[2] = needed;
    misc[3] = 0;
    // Bulk-stage only this quarter's lossless-key slice (q0 is 8-aligned; the rounded tail stays
    // inside the row).
    fence_proxy_async_global();
    const uint32_t bar = smem_u32(misc + 18);
    mbar_init(bar, 1);
    mbar_fence_init();
    const uint32_t bytes = (uint32_t(qn) * 4u + 15u) & ~15u;
    mbar_arrive_expect_tx(bar, bytes);
    bulk_g2s(smem_u32(scratch + kKeysOff), scores_t + q0, bytes, bar);
  }
  // ---- passes 1/2: the same warp-0 register-resident digit selection as the
  // short-row form. Every quarter CTA reads the identical acquired, read-only pass-1/pass-2 bins,
  // so all four derive the same digits deterministically. The
  // single consumer barrier below jointly publishes the misc control words and the staged key
  // slice; hist[]/whist[] are first touched again inside topk_refine_quarter, which zeroes and
  // republishes them itself.
  if (warp == 0 && needed > 0) {
    int d1, r1, pop1;
    digit_select_warp_coal(ghist, needed, d1, r1, pop1, lane);
    const uint32_t *fine = reinterpret_cast<const uint32_t *>(arena + arena::kIdxFineHist) +
                           size_t(t) * 65536 + (uint32_t(d1) << 8);
    int d2, r2, pop2;
    digit_select_warp_coal(fine, r1, d2, r2, pop2, lane);
    if (lane == 0) {
      misc[0] = (d1 << 8) | d2;
      misc[1] = 16;
      misc[2] = r2;
      misc[3] = pop2;
    }
    // needed <= 0 keeps tid 0's {0, 16, needed, 0} init: the control words for the
    // all-forced plan.
  }
  if (tid == 0)
    mbar_wait(smem_u32(misc + 18), 0u);
  consumer_sync(); // staged key slice + misc control words visible to every consumer thread
  if (needed > 0)
    topk_refine_quarter(row, q0, qn, fp, arena, t, qq, epoch, hist, whist, misc, tid, lane, warp);
  const uint32_t thr = uint32_t(misc[0]);
  const int shift = misc[1];
  const int equal_needed = max(misc[2], 0);
  const bool take_all_equal = equal_needed >= misc[3];
  // ---- stable ascending compaction over [q0, q1): per-thread contiguous segments of the quarter
  // ---- qcount is an 8-aligned quarter of C and this path is bounded by kMaxBlocks, so qn <= 4096
  // and each thread owns at most 16 items. Keep the complete local membership image in one mask
  // pair.
  const int items = (qn + kConsumerThreads - 1) / kConsumerThreads;
  const int i0 = tid * items;
  const int nitem = max(0, min(items, qn - i0));
  uint32_t sure_mask = 0u, eq_mask = 0u;
#pragma unroll 1
  for (int j = 0; j < nitem; ++j) {
    const int gi = q0 + i0 + j; // global candidate id (forced ranges are global)
    const bool forced = forced_id(gi, fp);
    bool sure = !fp.select_forced && forced;
    bool eq = false;
    if (radix_member(gi, fp) && needed > 0)
      topk_classify(row[i0 + j], thr, shift, sure, eq);
    const uint32_t bit = 1u << j;
    if (sure)
      sure_mask |= bit;
    if (eq)
      eq_mask |= bit;
  }
  const uint32_t packed = (uint32_t(__popc(sure_mask)) << 16) | uint32_t(__popc(eq_mask));
  uint32_t total;
  const uint32_t pre = block_excl_sum(packed, total, wsum, lane, warp);
  // ---- publish this quarter's totals, batch-poll lower quarters, and derive this quarter's
  // contiguous
  //      global stable-compaction slot interval [misc[23], misc[23]+misc[24]). ----
  uint8_t *qrec = arena + kTopkQOff + (size_t(t) * kTopkSplit) * 16;
  if (tid == 0) {
    uint32_t qtag = epoch;
    st_rec(qrec + size_t(qq) * 16, total >> 16, total & 0xffffu, 0u, qtag);
    int sb = 0, eb = 0;
    if (qq > 0) {
      uint64_t lo[kTopkSplit - 1], hi[kTopkSplit - 1];
      uint32_t pending = (1u << qq) - 1u;
#pragma unroll
      for (int j = 0; j < kTopkSplit - 1; ++j)
        if (j < qq) {
          ld_rec(qrec + size_t(j) * 16, lo[j], hi[j]);
          if (uint32_t(hi[j] >> 32) == qtag)
            pending &= ~(1u << j);
        }
      while (pending) {
        __nanosleep(32);
#pragma unroll
        for (int j = 0; j < kTopkSplit - 1; ++j)
          if ((pending >> j) & 1u) {
            ld_rec(qrec + size_t(j) * 16, lo[j], hi[j]);
            if (uint32_t(hi[j] >> 32) == qtag)
              pending &= ~(1u << j);
          }
      }
#pragma unroll
      for (int j = 0; j < kTopkSplit - 1; ++j)
        if (j < qq) {
          sb += int(uint32_t(lo[j]));
          eb += int(uint32_t(lo[j] >> 32));
        }
    }
    misc[20] = sb;
    misc[21] = eb;
    const int sure_q = int(total >> 16), eq_q = int(total & 0xffffu);
    const int a0 = sb + (take_all_equal ? eb : min(eb, equal_needed));
    const int b0 = (sb + sure_q) + (take_all_equal ? eb + eq_q : min(eb + eq_q, equal_needed));
    const int lo_c = min(a0, kTopK), hi_c = min(b0, kTopK);
    misc[23] = lo_c;
    misc[24] = hi_c - lo_c;
  }
  consumer_sync();
  int sb = misc[20] + int(pre >> 16), eb = misc[21] + int(pre & 0xffffu);
#pragma unroll 1
  for (uint32_t m = sure_mask | eq_mask; m; m &= m - 1u) {
    const int j = __ffs(m) - 1;
    const bool sure = (sure_mask >> j) & 1u;
    int slot = -1;
    if (sure)
      slot = sb + (take_all_equal ? eb : min(eb, equal_needed));
    else if (take_all_equal || eb < equal_needed)
      slot = sb + eb;
    if (slot >= 0 && slot < kTopK)
      ids_g[slot] = q0 + i0 + j;
    sb += sure ? 1 : 0;
    eb += sure ? 0 : 1;
  }
  // Direct LL push: each quarter owns the contiguous slots it just stored, so ids
  // leave as quarters finish.
  consumer_sync(); // ids_g stores ordered before record payload loads and release
  const int rec0 = misc[23], nrec = misc[24];
  if (nrec > 0) {
#pragma unroll 1
    for (int i = tid; i < (kWorld - 1) * nrec; i += kConsumerThreads) {
      const int peer = 1 + i / nrec, rec = rec0 + (i - (peer - 1) * nrec);
      st_rec(args.peers[peer] + arena::ll2_off(t, rec), uint32_t(ids_g[rec]), 0u, 0u, epoch);
    }
  }
  if (qq == 0 && tid == 0)
    *len_g = kTopK;
}

// TOPK, token t: dense prefix or exact TopK; arena ids/lengths; LL publish of the selected ids to
// every attention rank (peers 1..15) as tagged 16 B records (arena::ll4_off / ll2_off) when the
// token is sparse (C_t > 128). Long sparse rows (C >= kTopkSplitMinC, SCORE ran) are
// partitioned over kTopkSplit cooperating CTAs (qq = this CTA's quarter); short rows keep the
// single-CTA path on quarter 0's CTA.
template <bool kExtended>
__device__ __forceinline__ void topk_publish(const MegaArgs &args, uint8_t *arena, uint32_t epoch,
                                             int t, int P, uint8_t *scratch, int cta, int qq,
                                             int tid, int lane, int warp) {
  const int C = (P + t + 1 + kBlockTokens - 1) / kBlockTokens;
  int *ids_g = reinterpret_cast<int *>(arena + arena::kIdxIds) + t * kTopK;
  int *len_g = reinterpret_cast<int *>(arena + arena::kIdxLengths) + t;
  const uint32_t *scores_t;
  if constexpr (kExtended)
    scores_t = reinterpret_cast<const uint32_t *>(arena + args.idx_scores_off) +
               size_t(t) * args.idx_score_stride;
  else
    scores_t = reinterpret_cast<const uint32_t *>(arena + arena::kIdxScores) +
               size_t(t) * kIdxInlineScoreBlocks;
  // Rows beyond the inline image use one out-of-line streaming CTA per token. The other three
  // quarter CTAs reach this static role and return without touching a counter or ring slot. The
  // streaming CTA publishes the same 128 single-id LL2 records expected by Attention.
  if constexpr (kExtended) {
    if (C > kMaxBlocks) {
      if (qq != 0)
        return;
      topk_select_streaming(args, arena, cta, scores_t, t, C, args.idx_force_begin,
                            args.idx_force_end, scratch, tid, lane, warp);
      const int *ids = reinterpret_cast<const int *>(scratch + kIdsOff);
      if (tid < kTopK)
        ids_g[tid] = ids[tid];
      if (tid == 0)
        *len_g = kTopK;
      for (int i = tid; i < (kWorld - 1) * kTopK; i += kConsumerThreads) {
        const int peer = 1 + i / kTopK, rec = i - (peer - 1) * kTopK;
        st_rec(args.peers[peer] + arena::ll2_off(t, rec), uint32_t(ids[rec]), 0u, 0u, epoch);
      }
      return;
    }
  }
  const bool split = C >= kTopkSplitMinC;
  if (split) {
    // 8-aligned quarter bounds keep every staged slice 16 B aligned; quarters are never empty at
    // this C.
    const int qcount = ((C + 8 * kTopkSplit - 1) / (8 * kTopkSplit)) * 8;
    const int q0 = qq * qcount, q1 = min(C, q0 + qcount);
    topk_select_quarter<!kExtended>(args, arena, cta, scores_t, t, C, args.idx_force_begin,
                                    args.idx_force_end, scratch, epoch, q0, q1, qq, ids_g, len_g,
                                    tid, lane, warp);
    return;
  }
  if (qq != 0)
    return; // short row: quarters 1..3 have nothing to do
  if (C <= kTopK) {
    if (tid < kTopK)
      ids_g[tid] = tid < C ? tid : -1;
    if (tid == 0)
      *len_g = C;
    return;
  }
  topk_select<!kExtended>(args, arena, cta, scores_t, t, C, args.idx_force_begin,
                          args.idx_force_end, scratch, epoch, tid, lane, warp);
  const int *ids = reinterpret_cast<const int *>(scratch + kIdsOff);
  if (tid < kTopK)
    ids_g[tid] = ids[tid];
  if (tid == 0)
    *len_g = kTopK;
  // This path is exactly the short sparse domain C < kTopkSplitMinC == 4096, hence all 128 ids
  // are nonnegative and losslessly representable in 12 bits. Pack four into each atomic record.
  for (int i = tid; i < (kWorld - 1) * kLL4RecPerTok; i += kConsumerThreads) {
    const int peer = 1 + i / kLL4RecPerTok, rec = i - (peer - 1) * kLL4RecPerTok;
    const uint32_t p01 =
        uint32_t(uint16_t(ids[4 * rec])) | (uint32_t(uint16_t(ids[4 * rec + 1])) << 16);
    const uint32_t p23 =
        uint32_t(uint16_t(ids[4 * rec + 2])) | (uint32_t(uint16_t(ids[4 * rec + 3])) << 16);
    st_rec(args.peers[peer] + arena::ll4_off(t, rec), p01, p23, 0u, epoch);
  }
}

} // namespace idx
} // namespace m3
