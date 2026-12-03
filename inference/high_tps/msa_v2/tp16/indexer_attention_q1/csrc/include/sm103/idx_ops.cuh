// Device OP bodies of the rank-0 Indexer persistent kernel. Consumer-warp code unless stated.
//
// CTA roles (kGrid = 152 CTAs x 384 threads; warps 0..7 consumers, 8..11 producers; kQ = 1):
//    0..135 PROJ   16 idx rows each (rows 16c..16c+15 of [idx_wq; idx_wk]); head h = c/8,
//    CTAs 128..135 -> head 16 (K). Every CTA publishes its 16-row segment as payload records;
//                  the SCORE CTAs form the 16 index-Q heads from them (NVFP4 Q image), CTA 128
//                  finishes the K head: it stores the rotated K row into the raw ring and, when
//                  the call completes a 16-token block, compresses that block into its centroid
//                  rows (COMPRESS: warps 0..3, one softmax_pool window each).
//  0..135  NORM   every PROJ CTA forms the index-projection operand from its own replicated NORM:
//                  Qmx(Norm(x + residual, input_gamma)) (idx_lookahead == 0; CTA 0 alone writes
//                  residual_out / xq / xq_scales / arena::kXqAttn) or Qmx(Norm(FP32(x_idx),
//                  input_gamma)) (idx_lookahead != 0; CTA 0 writes xq_idx / xq_idx_scales and CTA
//                  kPubNormCta forms the shared image and writes its public bytes).
//   all     SCORE  128/64/32-row centroid tiles = 32/16/8 blocks (4 centroid rows per block, no
//   per-key causal mask;
//                     only the blocks strictly before the token's own block are scored).
//                     Short images use CTA (93+i) % kGrid; the multi-wave image rotates
//                     residue zero to CTA 137 so the four long-row TopK CTAs own the maximum SCORE
//                     wave. D rows are the tile's centroid rows (key-major readout); rows at or
//                     beyond the data rows (frontier block, stale item tail) are never published.
//  exchange receive: indexer_exchange (idx_kernel.cu), the programmatic dependent of this kernel,
//         one 64-column attn_out chunk per CTA; CTA 0 of this kernel publishes the ENTRY receipt.
//  kTopkQCta0..140+kQ-1 TOPK selection + LL publish (Q=1: quarters on 137..139, main on 140)
//  the remaining CTAs run SCORE only; completion is sealed through the coarse histogram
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

// ---- Indexer-local ring geometry --------------------------------------------------------------
// 8 slots x 0x4200 over the same ring region [88 KiB, 88 KiB + 0x21000) with the same full/empty
// mbarrier protocol (full: 4 producer arrivals + tx bytes; empty: 256 consumer arrivals). Every
// indexer item fits one slot (PROJ sub-page 0x4200, SCORE tile item 0x2400); all 7 PROJ sub-pages
// are in flight at once (118 KB, at the streaming knee) and the consumer's first MMA starts one
// sub-page (~17 KB) into the stream. The attention and MoE kernels use the shared 4 x 0x8400 ring
// of m3_ring.cuh.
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
  __device__ __forceinline__ void release(int lane) {
    const uint32_t slot = item & (kIdxRingSlots - 1);
    __syncwarp();
    if (lane == 0)
      mbar_arrive_count(ring.empty_s + slot * 8, 32);
    ++item;
  }
  __device__ __forceinline__ void skip_release() { ++item; }
  // Explicit-item forms (exact-rounding guard of PROJ): acquire item `it` without advancing,
  // release item `it` without advancing; the caller advances `item` itself once every deferred
  // release is done. Items map to distinct slots while fewer than kIdxRingSlots are held.
  __device__ __forceinline__ uint32_t acquire_item(uint32_t it) const {
    const uint32_t slot = it & (kIdxRingSlots - 1);
    mbar_wait(ring.full_s + slot * 8, (it >> 3) & 1u);
    return ring.ring_s + slot * kIdxRingSlotBytes;
  }
  __device__ __forceinline__ void release_item(uint32_t it, int lane) const {
    const uint32_t slot = it & (kIdxRingSlots - 1);
    __syncwarp();
    if (lane == 0)
      mbar_arrive_count(ring.empty_s + slot * 8, 32);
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
constexpr int kOwnerCta0 = 132;
constexpr int kTopkCta0 = 140;
constexpr int kScoreMultiCta0 = kTopkCta0 - 3 * kQ; // 137: long-row TopK quarter cohort begins here
static_assert(kGatherCta0 + kQ <= kGather4Cta0 && kGather4Cta0 + kQ <= kGather2Cta0 &&
                  kGather2Cta0 + kQ <= kGrid && kGather3Cta0 + kQ <= kGatherCta0,
              "four disjoint gather cohorts fit the 152-CTA grid");
constexpr int kTileKeys = 128;
constexpr int kIdxProjCtasPerHead = kIdxDim / kIdxProjRowsPerCta; // 8
constexpr int kKQkfinOwnerCta = kIdxHeads * kIdxProjCtasPerHead;  // 128: first K projection CTA
// idx_lookahead != 0: the PROJ CTAs form the private indexer image from x_idx, so one
// otherwise front-idle SCORE-only CTA publishes the shared image's public bytes (residual_out, xq,
// xq_scales, arena::kXqAttn) instead of CTA 0.
constexpr int kPubNormCta = 141;
static_assert(kQ == 1 && kKQkfinOwnerCta == 128 && kIdxRows == 17 * kIdxDim,
              "Q=1 fixed K-QKFIN owner geometry");
static_assert(kPubNormCta >= kProjCtas &&
                  (kPubNormCta < kScoreMultiCta0 || kPubNormCta >= kTopkCta0 + kQ) &&
                  kPubNormCta < kGrid,
              "the public-norm CTA has no PROJ or TopK role");
// The histogram-clear acquire (one thread per SCORE / TopK CTA) folds readiness detection and the
// acquire into one scoped load; the counter is monotonic, so the signed target test is identical to
// Counter::reached.
constexpr uint32_t kProdHistReadyArrivals = 128u;
__device__ __forceinline__ void hist_spin_acquire(uint8_t *arena, uint32_t target) {
  const uint32_t *word = Counter::at(arena, kCntHistReady).word;
  while (static_cast<int32_t>(ld_acquire_gpu(word) - target) < 0)
    __nanosleep(32);
}
constexpr int kMaxBlocks = kIdxInlineScoreBlocks; // latency-critical inline score/TopK path
constexpr int kProjCols = kIdxRows;               // 2176 bf16 per token row in arena::kQkProj
constexpr unsigned kFull = 0xffffffffu;

// NVFP4 index-Q image (formed by every SCORE CTA in its Q stage from the projection records; the B
// operand of the scorer): row n = head h of the one token. Codes: the
// 16-byte chunk j (dims 32 j .. 32 j + 31, even dim in the low nibble) of row n at kQImageLbo * j +
// 16 n, the K-major core-matrix order of a no-swizzle smem descriptor (LBO = kQImageLbo between the
// chunks of a K64 step, 8-row groups 128 B apart); scales: the eight E4M3 group-16 scale bytes of
// row n at kQImageScaleOff + 8 n (word s = the four block scales of K64 step s).
constexpr uint32_t kQImageLbo = uint32_t(kQ) * kIdxHeads * 16u;                    // 256
constexpr uint32_t kQImageScaleOff = 4u * kQImageLbo;                              // 1024
constexpr uint32_t kQImageBytes = kQImageScaleOff + uint32_t(kQ) * kIdxHeads * 8u; // 1152
static_assert(kQ == 1, "one 16-row Q image");

// Ring item of one centroid tile (producer gather): [0, 8192) = 128 idx_cache centroid rows x 64 B
// (packed E2M1, even dim low nibble; flat row 4b + r = block b, centroid r), [8192, 9216) = 128
// idx_cache_scales rows x 8 B (E4M3 group16 scales). Only the rows below the token's own block are
// copied (data rows); the rest of the item is never read as data.
constexpr uint32_t kTileScaleOff = kTileKeys * 64;
constexpr uint32_t kTileItemBytes = kTileScaleOff + kTileKeys * 8;
static_assert(kTileItemBytes <= kIdxRingSlotBytes, "tile item fits a ring slot");

// Op scratch (first kOpScratchBytes of dynamic smem). PROJ uses the private layout below;
// SCORE/TOPK reuse it after PROJ (the deferred K head stages its records at kProjRecStageOff).
constexpr uint32_t kTmemAddrOff = 2048; // SCORE: u32 TMEM base (tcgen05.alloc result)
constexpr uint32_t kScoreSealBinOff =
    kTmemAddrOff + 4; // SCORE: u32 withheld coarse bin for histogram-sealed completion
constexpr uint32_t kMmaBarOff = 2056; // SCORE: u64[2] mma-done mbarriers (one per round D buffer)
constexpr uint32_t kScoreBufOff =
    3072; // SCORE: Q stage + tile buffers, runtime 1024-aligned (pad < 1 KiB)
// SCORE operand buffers from the aligned base: the Q stage (the kQImageBytes image, then the
// staged projection rows the Q heads are formed from), then one tile buffer per (round, tile):
// the four 16-byte chunks of the tile's 128 rows as chunk planes kTileChunkStride apart (row r of
// chunk j at kTileChunkStride * j + 16 r; the stride exceeds the 2 KiB plane by 32 B so that the
// eight 16-byte stores of one warp phase -- two rows x four chunks -- hit eight distinct bank
// groups). The MMA descriptors read K64 step s from planes 2 s and 2 s + 1.
constexpr uint32_t kScoreQStageBytes = 8192;
constexpr uint32_t kTileChunkStride = kTileKeys * 16 + 32;                 // 2080
constexpr uint32_t kTileBufBytes = 4 * kTileChunkStride;                   // 8320
constexpr uint32_t kScoreBufBytes = kScoreQStageBytes + 4 * kTileBufBytes; // 41472
constexpr uint32_t kProjGuardOff = 63616; // PROJ exact guard, after the fold / flag area
// Final 32 bytes of the later projection-flag allotment.  Declared here because the
// the record helpers precede the exact-guard implementation in this header.
constexpr uint32_t kProjRowStashOff =
    kProjGuardOff + 2u * uint32_t(kConsumerWarps) * kIdxProjRowsPerCta * 4u + 96u;
__device__ __forceinline__ void proj_sts_u16(uint32_t a, uint32_t v) {
  asm volatile("st.shared.u16 [%0], %1;" ::"r"(a), "h"(uint16_t(v)) : "memory");
}
// Projection handoff.  Each 16-row projection CTA publishes three self-validating records
// (six BF16 values per record; the final two payload slots are padding).  Every SCORE CTA
// stages the 16 Q heads' segments from the records into its Q stage (two heads per warp);
// the K owner stages head 16's eight segments into the otherwise-unused 1 KiB gap between
// the SCORE coarse row and the exchange slab.  Records occupy unused token rows of
// arena::kQkProj.
constexpr int kProjRecPerSeg = 3;
constexpr int kProjRecPayloadBf16 = 6;
constexpr size_t kProjRecArenaOff = arena::kQkProj + size_t(kQ) * kProjCols * sizeof(__nv_bfloat16);
constexpr size_t kProjRecArenaBytes = size_t(kProjCtas) * kProjRecPerSeg * 16;
constexpr uint32_t kProjRecStageOff = 85u * 1024u;
constexpr uint32_t kProjRecStageBytes = kIdxDim * sizeof(__nv_bfloat16);
constexpr uint32_t kFineLocalBytes =
    256u * sizeof(uint32_t); // SCORE: private fine table, same stage
static_assert(kQ == 1 && kIdxProjRowsPerCta == 16 && kIdxProjCtasPerHead == 8,
              "projection records encode the Q=1 8x16 head partition");
static_assert(kProjRecArenaOff + kProjRecArenaBytes <= arena::kQkSumsq,
              "projection records fit unused kQkProj token rows");
static_assert(kProjRecStageOff + kProjRecStageBytes <= kOpScratchBytes &&
                  kProjRecStageOff + kFineLocalBytes <= kOpScratchBytes,
              "the staged projection row and the private fine table fit in op scratch");
constexpr uint32_t kKeysOff = 0; // TOPK: u32[16384] lossless FP16 score key row
constexpr uint32_t kHistOff = kKeysOff + kMaxBlocks * 4; // TOPK: int[256]
constexpr uint32_t kWHistOff =
    kHistOff + 256 * 4; // TOPK: int[8 warps][256] private histogram planes
constexpr uint32_t kIdsOff =
    kWHistOff + kConsumerWarps * 256 * 4;          // TOPK: int[128] selected ids (ascending)
constexpr uint32_t kMiscOff = kIdsOff + kTopK * 4; // TOPK: int[32] control words
constexpr uint32_t kScratchEnd = kMiscOff + 128;
static_assert(kHistOff + 2u * kConsumerWarps * sizeof(uint32_t) <= kWHistOff,
              "rank-one maximum/count pairs fit the histogram reservation");
static_assert((kIdsOff & 15u) == 0u && (arena::kIdxIds & 15u) == 0u,
              "vectorized TopK mirror endpoints are 16-byte aligned");
static_assert(kScratchEnd <= kOpScratchBytes &&
                  kScoreBufOff + 1024 + kScoreBufBytes <= kOpScratchBytes,
              "indexer scratch fits");
static_assert(kScoreSealBinOff + 4 <= kMmaBarOff,
              "SCORE seal bin uses only the padding after the TMEM address");
static_assert(16 * 464 <= kOpScratchBytes, "gather scratch fits");

// Block / row geometry of one call at past = P (device word): C = nblocks_of(P) visible blocks (the
// last one is the token's own, possibly incomplete, block = the frontier); the scorer reads the
// compact rows of the blocks strictly before the frontier only (data_rows_of = 4 * floor(P / 16)
// rows at kQ = 1); a tile covers kTileKeys rows = kTileKeys / kIdxCentroids blocks, and the tile
// count covers every visible block (the frontier block's key is published as a forced / empty
// block).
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
static_assert(kQ == 1, "data_rows_of: at kQ = 1 the only token's own block is floor(P / 16)");
template <bool kTopkTailAligned> __device__ __forceinline__ int base_score_residue(int cta) {
  if constexpr (kTopkTailAligned) {
    // Long-row role-aware permutation. Keep the accepted TopK-tail cohort first, then
    // assign residues to the remaining CTAs without a rank-0 exchange-receive role,
    // and place receiver CTAs 0..111 last. Thus any partial extra wave of at most
    // kGrid-kOprojCtas tiles cannot delay a receiver; every residue remains bijective.
    constexpr int kTailCtas = kGrid - kScoreMultiCta0;         // CTAs 137..151 -> residues 0..14
    constexpr int kNonRecvCtas = kScoreMultiCta0 - kOprojCtas; // CTAs 112..136 -> residues 15..39
    static_assert(kTailCtas + kNonRecvCtas == kGrid - kOprojCtas,
                  "role-aware SCORE prefix covers every non-receiver CTA");
    if (cta >= kScoreMultiCta0)
      return cta - kScoreMultiCta0;
    if (cta >= kOprojCtas)
      return kTailCtas + cta - kOprojCtas;
    return (kGrid - kOprojCtas) + cta;
  } else {
    return (cta + kGrid - kScoreCta0) % kGrid;
  }
}
// Every tile of a call reads history rows only (the compact rows of completed blocks, written by
// earlier calls), so the tile schedule has no in-call producer: the first tile of a CTA is its
// schedule residue.
// (multi-wave image only) on rows whose SCORE has at most kSoloSelectorMaxTiles
// tiles (C <= 4064 < kTopkSplitMinC: the single-CTA TopK path) the TopK CTA kTopkCta0 (aligned base
// residue kSoloSelectorResidue) is moved to the last residue kGrid - 1, so it owns no SCORE tile
// and stages the tagged keys / polls the seal while SCORE runs; base residues above it shift down
// by one and the quarter selectors 137..139 keep theirs. Bijective on [0, kGrid) for a given
// ntiles; every caller passes the same image tile count, so tiles, seal blocks and private fine
// tables stay consistent. Longer rows use the selector rotation below.
constexpr int kSoloSelectorResidue =
    kTopkCta0 - kScoreMultiCta0; // CTA 140's aligned base residue (3)
constexpr int kSoloSelectorMaxTiles = kLLSplitMinBlocks * kRowsPerBlock / kTileKeys - 1; // 127
constexpr int kSelectorResidues =
    kTopkCta0 + kQ - kScoreMultiCta0; // CTAs 137..140 (base residues 0..3)
static_assert(kSelectorResidues == 4 && kGrid - kScoreMultiCta0 >= kSelectorResidues,
              "the selectors hold the lowest aligned base residues 0..3");
template <bool kTopkTailAligned>
__device__ __forceinline__ int first_score_tile(int cta, int ntiles) {
  int r = base_score_residue<kTopkTailAligned>(cta);
  if constexpr (kTopkTailAligned) {
    static_assert(kSoloSelectorResidue == 3 && kSoloSelectorMaxTiles < kGrid - 1 &&
                      kSoloSelectorMaxTiles * kTileKeys / kRowsPerBlock < kLLSplitMinBlocks,
                  "the solo selector's moved residue owns no tile on single-CTA TopK rows");
    if (ntiles <= kSoloSelectorMaxTiles) {
      if (r >= kSoloSelectorResidue)
        r = r == kSoloSelectorResidue ? kGrid - 1 : r - 1;
    } else {
      // Selector rotation (quarter-TopK and longer rows): the four selectors 137..140 (base
      // residues 0..3) take the last residues kGrid - 4 .. kGrid - 1 and every other base residue
      // shifts down by four, so the selectors own no tile while ntiles <= kGrid - 4 and one tile
      // fewer than the most loaded CTAs on multi-wave rows: they stage their quarter's tagged keys
      // while the last SCORE round runs. Same bijection for every caller (the same residue
      // classes, rounds and pairs).
      r = r < kSelectorResidues ? r + (kGrid - kSelectorResidues) : r - kSelectorResidues;
    }
  }
  return r;
}
// Half-wave SCORE image: when even the 64-row half tiles fit one wave (ceil(4C/64) <= kGrid), each
// CTA scores one 64-row half tile instead of a 128-row tile, activating up to twice as many
// otherwise-idle CTAs. Tile index t covers rows [64t, 64t+64) = score blocks 16t..16t+15; the
// per-element arithmetic is that of the full-tile image (every D element is the same two-step
// block-scaled K128 dot product and every block maximum the same 4-row reduction, whichever CTA
// emits it; the tile rows beyond the half tile are dead M rows of the fixed M = 128 GEMM).
constexpr int kHalfTileKeys = 64;
__host__ __device__ __forceinline__ int ntiles_half_of(int past) {
  return (score_rows_of(past) + kHalfTileKeys - 1) / kHalfTileKeys;
}
// Quarter-wave SCORE image: when 32-row tiles fit one wave, each CTA owns eight complete score
// blocks, the smallest tile that preserves the selection granularity.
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
__device__ __forceinline__ int radix_population(int count, const ForcePlan &p) {
  return p.select_forced ? p.forced : count - p.forced;
}

// Per-token 256-bin candidate histogram (descending-key high byte), u32 [kQ tok][256] inside the
// group-private kIdxTopkWs region. SCORE accumulates it with relaxed REDs as it stores each
// candidate block score (all precede the CTA's terminal histogram seal); TOPK acquires it while
// performing radix pass 1 and the producer zeroes it for the next epoch, so it works at natural
// epochs without any reset help. Internal to SCORE/TOPK: producer and consumer are the same group,
// no external interface.
constexpr uint32_t kHistArenaOff = uint32_t(arena::kIdxTopkWs) + 0x10000u;
// SCORE coarse-histogram privatization.  Warps 0..3 own the lower 64-key half of every
// token's tile and accumulate those high-byte counts in one private 1-KiB row per token.
// Warps 4..7 retain the direct global RED path.  The rows occupy the 8 KiB above the
// worst-case aligned SCORE operand buffers (Q stage + tile buffers); they are private to this CTA
// and dead at the terminal SCORE seal.
constexpr uint32_t kScoreCoarseHistOff = 84 * 1024;
constexpr uint32_t kScoreCoarseHistBytes = kQ * 256 * 4;
static_assert(kScoreBufOff + 1024 + kScoreBufBytes <= kScoreCoarseHistOff,
              "SCORE coarse histogram follows the worst-case aligned operand buffers");
static_assert(kScoreCoarseHistOff + kScoreCoarseHistBytes <= kOpScratchBytes,
              "SCORE coarse histogram fits the op scratch carve-out");
static_assert(kScoreCoarseHistOff + kScoreCoarseHistBytes <= kProjRecStageOff,
              "projection record stage sits above the SCORE coarse histogram");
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
    kTopkCta0 -
    kQ * (kTopkSplit - 1); // 137 at Q=1 (116 at Q=8): quarters 1..3 of token t at +3t+(q-1)
static_assert(kTopkQCta0 >= 0 && kTopkQCta0 + kQ * (kTopkSplit - 1) == kTopkCta0,
              "quarter CTA range");
static_assert(kScoreMultiCta0 == kTopkQCta0,
              "multi-wave SCORE tail is hosted on the long-row TopK cohort");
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

// Clear this CTA's share of the 1-KiB exact-key rows with all four producer warps after they have
// issued the real projection pages. The clear then overlaps consumer PROJ/QKFIN rather than
// preceding NORM/PROJ on the consumer chain. CTAs 0..127 partition all kQ*256 (token, high-byte)
// rows (kQ*2 rows per CTA; 16 at Q=8) and the kQ*64 uint4 words of the coarse rows (CTAs 0..kQ*4-1,
// 16 words each); each CTA release-arrives kCntHistReady once (128 per call), acquired by one
// thread of every SCORE / TopK CTA before its first histogram RED.
constexpr int kFineRowsPerCta = kQ * 256 / 128;
static_assert(kFineRowsPerCta * 128 == kQ * 256 && kQ * 64 <= 128 * 16,
              "fine/coarse histogram clear partition");
__device__ __forceinline__ void score_clear_hist_producer(uint8_t *arena, int cta, int ptid) {
  uint4 *fine = reinterpret_cast<uint4 *>(arena + arena::kIdxFineHist);
#pragma unroll 1
  for (int j = ptid; j < kFineRowsPerCta * 64; j += kProducerThreads) {
    const int row = cta + 128 * (j >> 6), word = j & 63;
    fine[row * 64 + word] = make_uint4(0u, 0u, 0u, 0u);
  }
  if (ptid < 16 && cta * 16 + ptid < kQ * 64)
    reinterpret_cast<uint4 *>(arena + kHistArenaOff)[cta * 16 + ptid] = make_uint4(0u, 0u, 0u, 0u);
  producer_sync();
  if (ptid == 0)
    red_release_gpu_add(Counter::at(arena, kCntHistReady).word, 1u);
}

// =====================================================================================================================
// tcgen05 (SM100/SM103 5th-gen tensor core) primitives for the scorer: per centroid tile one
// block-scaled NVFP4 GEMM D[128 keys][16 heads] = Ktile x Q^T as two K64 steps of
// tcgen05.mma.kind::mxf4nvf4.block_scale.block16. A = the tile's E2M1 centroid rows, B = the E2M1
// index-Q image, both in K-major core-matrix order in smem (no swizzle); the E4M3 group-16 scales
// of both operands in TMEM; D f32 in TMEM. The tensor core forms every (code x scale) x (code x
// scale) product exactly and accumulates in FP32, so a D element is the exactly decoded dot
// product up to the FP32 accumulation order.
// =====================================================================================================================
// Shared-memory matrix descriptor, K-major, no swizzle: start address, LBO (byte distance between
// the two 16-byte core-matrix columns of a K64 step) and SBO (byte distance between 8-row groups),
// all in 16-byte units; bit 46 = descriptor version 1.
__device__ __forceinline__ uint64_t smem_desc_k(uint32_t addr, uint32_t lbo, uint32_t sbo) {
  return uint64_t((addr & 0x3FFFFu) >> 4) | (uint64_t((lbo & 0x3FFFFu) >> 4) << 16) |
         (uint64_t((sbo & 0x3FFFFu) >> 4) << 32) | (uint64_t(1) << 46);
}
// Instruction descriptor kind::mxf4nvf4: A and B E2M1 (bits 7, 10), UE4M3 scales (bit 23 clear),
// N = 16 index heads (bits 17..22 = N >> 3), M = 128 tile rows (bits 24..28 = M >> 4: 128 -> bit
// 27, the only one-CTA M of this kind), scale-factor ids 0, no negate / transpose.
constexpr uint32_t kIdescNvf4 =
    (1u << 7) | (1u << 10) | (uint32_t(kIdxHeads >> 3) << 17) | (1u << 27);
// TMEM columns: D of (round q, tile p) at 32 q + 16 p (16 f32 columns); the tile's scale factors at
// kTmemSfaCol + 8 (2 q + p), where K64 step s reads the four columns 4 s .. 4 s + 3 (column c =
// rows 32 c .. 32 c + 31, lane = row & 31, word = the step's four block scales); the Q scales at
// kTmemSfbCol + 2 s (lane = head, odd columns zero). Scale-factor words are replicated in all four
// lane quarters.
constexpr uint32_t kTmemSfaCol = 64;
constexpr uint32_t kTmemSfbCol = 96;
__device__ __forceinline__ uint32_t tmem_d_col(int q, int p) { return uint32_t(32 * q + 16 * p); }
__device__ __forceinline__ uint32_t tmem_sfa_col(int q, int p) {
  return kTmemSfaCol + uint32_t(8 * (2 * q + p));
}
__device__ __forceinline__ void umma_nvf4(uint32_t d_tmem, uint64_t adesc, uint64_t bdesc,
                                          uint32_t sfa_tmem, uint32_t sfb_tmem, bool acc) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %6, 0;\n\t"
               "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], %1, %2, %3, "
               "[%4], [%5], p;\n\t}" ::"r"(d_tmem),
               "l"(adesc), "l"(bdesc), "r"(kIdescNvf4), "r"(sfa_tmem), "r"(sfb_tmem),
               "r"(uint32_t(acc))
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
__device__ __forceinline__ void tmem_ld_wait() {
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}
// Warp-collective TMEM load: 32 lanes x 16 f32 columns (the readout takes its 4-row block maxima
// and the head maximum on the raw dot products, so all 16 values are needed unreduced).
__device__ __forceinline__ void tmem_ld16(uint32_t taddr, float (&r)[16]) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
               : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]), "=f"(r[4]), "=f"(r[5]), "=f"(r[6]),
                 "=f"(r[7]), "=f"(r[8]), "=f"(r[9]), "=f"(r[10]), "=f"(r[11]), "=f"(r[12]),
                 "=f"(r[13]), "=f"(r[14]), "=f"(r[15])
               : "r"(taddr));
}
// Warp-collective TMEM stores of this warp's lane quarter (32 lanes x 32-bit columns), retired by
// tmem_st_wait before the fence::before_thread_sync that publishes them to the MMA issuer.
__device__ __forceinline__ void tmem_st4(uint32_t taddr, uint32_t v0, uint32_t v1, uint32_t v2,
                                         uint32_t v3) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x4.b32 [%0], {%1,%2,%3,%4};" ::"r"(taddr), "r"(v0),
               "r"(v1), "r"(v2), "r"(v3)
               : "memory");
}
__device__ __forceinline__ void tmem_st8(uint32_t taddr, const uint32_t (&v)[8]) {
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};" ::"r"(taddr),
      "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]), "r"(v[6]), "r"(v[7])
      : "memory");
}
__device__ __forceinline__ void tmem_st_wait() {
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
}

// =====================================================================================================================
// QKFIN: the index K head (one warp, lane = dims {l, l+32, l+64, l+96} so the RoPE pair (l, l+32)
// lives in one thread) -> the BF16 raw ring row of position P (its block is compressed into the
// NVFP4 centroid rows when complete). The 16 index-Q heads are formed by every SCORE CTA itself
// (score_private_q) from the same projection records.
// =====================================================================================================================
// Operands that do not depend on the projection: fetched before the head-counter wait to shorten
// the critical path.
struct QkfinPre {
  float gamma[4];
  float cos, sin;
  float eps;
};
__device__ __forceinline__ void qkfin_prefetch(const MegaArgs &args, int h, int lane, int warp,
                                               QkfinPre &pre, int pos_hint = -1) {
  const bool is_k = (h == kIdxHeads);
  const __nv_bfloat16 *gamma = is_k ? args.k_gamma : args.q_gamma;
#pragma unroll
  for (int i = 0; i < 4; ++i)
    pre.gamma[i] = __bfloat162float(gamma[lane + 32 * i]);
  const int pos = pos_hint >= 0 ? pos_hint : (warp < kQ ? int(args.positions[warp]) : 0);
  pre.cos = args.rope[pos * kR + lane];
  pre.sin = args.rope[pos * kR + lane + 32];
  pre.eps = is_k ? args.idx_k_eps
                 : args.idx_q_eps; // == kRmsNormEps (host-asserted); kept as the ABI's eps source
}

// Projection records never leave rank 0, so GPU scope is sufficient for their
// aligned single-copy-atomic payload+epoch snapshots.  The cross-rank LL and
// exchange protocols continue using the common system-scope helpers.
__device__ __forceinline__ void proj_rec_store(void *a, uint32_t w0, uint32_t w1, uint32_t w2,
                                               uint32_t epoch) {
  const uint64_t lo = uint64_t(w0) | (uint64_t(w1) << 32);
  const uint64_t hi = uint64_t(w2) | (uint64_t(epoch) << 32);
  asm volatile("{\n\t.reg .b128 r;\n\tmov.b128 r, {%1, %2};\n\t"
               "st.relaxed.gpu.global.b128 [%0], r;\n\t}" ::"l"(a),
               "l"(lo), "l"(hi)
               : "memory");
}
__device__ __forceinline__ void proj_rec_load(const void *a, uint64_t &lo, uint64_t &hi) {
  asm volatile("{\n\t.reg .b128 r;\n\tld.relaxed.gpu.global.b128 r, [%2];\n\t"
               "mov.b128 {%0, %1}, r;\n\t}"
               : "=l"(lo), "=l"(hi)
               : "l"(a)
               : "memory");
}
__device__ __forceinline__ void proj_rec_wait(const void *a, uint32_t epoch, uint32_t &w0,
                                              uint32_t &w1, uint32_t &w2) {
  uint64_t lo, hi;
  proj_rec_load(a, lo, hi);
  while (uint32_t(hi >> 32) != epoch)
    proj_rec_load(a, lo, hi);
  w0 = uint32_t(lo);
  w1 = uint32_t(lo >> 32);
  w2 = uint32_t(hi);
}

// Publish one projection CTA's complete 16-value BF16 segment as three self-validating records
// (every SCORE CTA forms the Q heads from them, the K owner stages the K head from them), sourcing
// the exact bits from the 32-byte shared stash after the terminal ordering edge.
__device__ __forceinline__ void proj_segment_publish(uint8_t *arena, uint8_t *scratch, int cta,
                                                     uint32_t epoch, int tid) {
  if (tid >= kProjRecPerSeg)
    return;
  const int word0 = tid * (kProjRecPayloadBf16 / 2);
  const uint32_t stash_s = smem_u32(scratch + kProjRowStashOff);
  const uint32_t w0 = lds_u32(stash_s + uint32_t(word0) * 4u);
  const uint32_t w1 = lds_u32(stash_s + uint32_t(word0 + 1) * 4u);
  const uint32_t w2 = tid + 1 < kProjRecPerSeg ? lds_u32(stash_s + uint32_t(word0 + 2) * 4u) : 0u;
  proj_rec_store(arena + kProjRecArenaOff + size_t(cta * kProjRecPerSeg + tid) * 16, w0, w1, w2,
                 epoch);
}

// The K owner stages the head's eight projection segments: threads 0..1 copy its own 32-byte
// segment from the shared stash, threads 2..22 validate the 21 records of segments 1..7. The final
// record of each segment contributes only its first two words, yielding a packed 128-BF16 row with
// no padding between segments.
__device__ __forceinline__ const __nv_bfloat16 *
proj_head_stage(const uint8_t *arena, uint8_t *scratch, int h, uint32_t epoch, int tid) {
  const uint32_t stage_s = smem_u32(scratch + kProjRecStageOff);
  if (tid < 2) {
    const uint4 v = lds_128(smem_u32(scratch + kProjRowStashOff) + uint32_t(tid) * 16u);
    sts_128(stage_s + uint32_t(tid) * 16u, v);
  }
  if (tid >= 2 && tid < 2 + (kIdxProjCtasPerHead - 1) * kProjRecPerSeg) {
    const int seg = 1 + (tid - 2) / kProjRecPerSeg;
    const int rec = (tid - 2) - (seg - 1) * kProjRecPerSeg;
    const int proj_cta = h * kIdxProjCtasPerHead + seg;
    uint32_t w0, w1, w2;
    proj_rec_wait(arena + kProjRecArenaOff + size_t(proj_cta * kProjRecPerSeg + rec) * 16, epoch,
                  w0, w1, w2);
    const uint32_t dst_s =
        stage_s + uint32_t(seg * kIdxProjRowsPerCta * sizeof(__nv_bfloat16) + rec * 12);
    sts_u32(dst_s, w0);
    sts_u32(dst_s + 4u, w1);
    if (rec + 1 < kProjRecPerSeg)
      sts_u32(dst_s + 8u, w2);
  }
  consumer_sync();
  return reinterpret_cast<const __nv_bfloat16 *>(scratch + kProjRecStageOff);
}

// Quotient RN(x / u) without a division: y = RN(1 / u), q0 = RN(x y), q = RN(fma(fma(-u, q0, x),
// y, q0)). Correctly rounded for every normal result: verified exhaustively over every FP32
// significand of x for u = 6 and every positive E4M3 value u (the only divisors of the index
// codecs). A subnormal result may differ from RN(x / u) in its last bits; the codes are unaffected
// (|q| < 0.25 -> code 0). Branch-free, so the unrolled encoders of several groups interleave.
__device__ __forceinline__ float kv4_quotient_rn(float x, float u, float y) {
  const float q0 = __fmul_rn(x, y);
  return __fmaf_rn(__fmaf_rn(-u, q0, x), y, q0);
}
// RN(1 / U(sf)) of a nonzero E4M3 scale byte from a 16-entry table: entries 1..7 = RN(2^9 / k) of
// the subnormal values k 2^-9, entries 8..15 = RN(1 / (1 + m/8)) of the normal significands, scaled
// by the exact power of two 2^-(e-7) (no under/overflow for U in [2^-6, 448]); entry 0 gives 0.
static __constant__ uint32_t kKv4ScaleRcpBits[16] = {
    0u,          0x44000000u, 0x43800000u, 0x432AAAABu, 0x43000000u, 0x42CCCCCDu,
    0x42AAAAABu, 0x42924925u, 0x3F800000u, 0x3F638E39u, 0x3F4CCCCDu, 0x3F3A2E8Cu,
    0x3F2AAAABu, 0x3F1D89D9u, 0x3F124925u, 0x3F088889u};
__device__ __forceinline__ float kv4_scale_rcp(uint32_t sf) {
  const uint32_t e = sf >> 3;
  const uint32_t bits = kKv4ScaleRcpBits[e != 0u ? 8u + (sf & 7u) : sf];
  return __uint_as_float(e != 0u ? bits - ((e - 7u) << 23) : bits);
}
// Group16 scale byte from the BF16 amax of an index-Q row: E4M3(RN(amax / 6)) (RN-even,
// saturating), the value of the centroid encoder's lnum_kv4_scale_byte, always in [0x00, 0x7E] for
// finite non-negative amax. 0x00 (amax = 0, or amax/6 <= 2^-10) means "zero group": the codes are 0
// and the group contributes +-0 to every dot product through the scale 0.
__device__ __forceinline__ uint32_t kv4_scale_byte(float amax) {
  return e4m3_from_f32(kv4_quotient_rn(amax, 6.0f, 0x1.555556p-3f));
}
// Maximum of a non-negative FP32 value over the 16 lanes of this lane's half-warp (the bit patterns
// of non-negative floats order like unsigned integers): two full-warp reductions, one per half.
__device__ __forceinline__ float half_warp_max_nonneg(float v, int lane) {
  const uint32_t bits = __float_as_uint(v);
  const bool upper = (lane & 16) != 0;
  const uint32_t lo = __reduce_max_sync(kFull, upper ? 0u : bits);
  const uint32_t hi = __reduce_max_sync(kFull, upper ? bits : 0u);
  return __uint_as_float(upper ? hi : lo);
}
// NVFP4 encode of two BF16-valued index-Q rows n[r][] (lane l holds dims l + 32 i) into rows row0,
// row0 + 1 of the Q image at q_s: the KV4 group-16 codec of the centroid rows (scale byte
// E4M3(RN(amax / 6)), codes = RN-even E2M1 of RN(x / U(sf)) saturating at 6; sf = 0 -> every code
// 0) evaluated by the warp, group g = 2 i + (l >> 4) over the 16 lanes of one half-warp; every
// quotient is the branch-free kv4_quotient_rn, so the chains of both rows and all groups interleave
// and the stores follow them all. Codes of dim pair (d, d + 1) land at kQImageLbo * (d >> 5) +
// 16 row + ((d & 31) >> 1), the scale of group g at kQImageScaleOff + 8 row + g.
__device__ __forceinline__ void q_image_store_pair(const float (&n)[2][4], int row0, int lane,
                                                   uint32_t q_s) {
  uint32_t sf[2][4], packed[2][4];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float x = n[r][i];
      const uint32_t scale = kv4_scale_byte(half_warp_max_nonneg(fabsf(x), lane));
      // The quotient is formed on |x| and takes the sign of x, so x = -0 encodes as -0 (nibble
      // 0x8): the nibble the centroid encoder (lnum_kv4_encode_group16) writes for -0.
      const float q =
          copysignf(kv4_quotient_rn(fabsf(x), e4m3_to_f32(scale), kv4_scale_rcp(scale)), x);
      const uint32_t pair = e2m1x2_from_f32(q, __shfl_down_sync(kFull, q, 1));
      sf[r][i] = scale;
      packed[r][i] = scale != 0u ? pair : 0u; // a zero scale byte: every code 0
    }
  }
#pragma unroll
  for (int r = 0; r < 2; ++r) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if ((lane & 1) == 0)
        sts_u8(q_s + kQImageLbo * uint32_t(i) + 16u * uint32_t(row0 + r) + uint32_t(lane >> 1),
               packed[r][i]);
      if ((lane & 15) == 0)
        sts_u8(q_s + kQImageScaleOff + 8u * uint32_t(row0 + r) + uint32_t(2 * i + (lane >> 4)),
               sf[r][i]);
    }
  }
}

// The index K head of position P: warp 0 (the one token) normalises and rotates its staged BF16
// projection row and writes the BF16 ring row; the other warps own no token and return (only
// intra-warp collectives follow).
__device__ __forceinline__ void qkfin_k_head(const MegaArgs &args, int P, int lane, int warp,
                                             const QkfinPre &pre, const __nv_bfloat16 *row) {
  if (warp >= kQ)
    return;
  float v[4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    v[i] = __bfloat162float(row[lane + 32 * i]);
  // statistics in torch's order: k is normalized as [kQ, 1, 128] -> a 32-lane reduce row
  static_assert(torch_reduce_bw(kQ, kIdxDim) == 32, "idx norm layout");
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
  // the BF16 rotated index-K row n[] (dims lane + 32 i, every value already BF16-valued) is
  // the raw ring row of position P + warp: slot (P + warp) mod 32 of idx_tail. No per-token KV4 row
  // exists; the block this position completes is compressed from the ring afterwards
  // (idx_compress_block), the public bytes of the row are the BF16 values.
  __nv_bfloat16 *trow = args.idx_tail + size_t(lnum_pool_ring_slot(P + warp)) * kIdxDim;
#pragma unroll
  for (int i = 0; i < 4; ++i)
    trow[lane + 32 * i] = __ushort_as_bfloat16(f32_to_bf16_bits(n[i]));
}

// =====================================================================================================================
// COMPRESS: when this call completes 16-token block b* (kQ = 1: P mod 16 == 15, b* = P / 16),
// the 16 raw ring rows of the block are pooled into kIdxCentroids centroids (window r = positions
// 16 b* + 4 r .. + 3) and written as the compact rows (b*, r). All consumer warps of the K-head CTA
// enter (CTA-uniform predicate); warps 0..3 own one window each. Arithmetic = the fixed FP32 order
// of layer_numerics_cidx.cuh (steps 1-5):
//   step 1  t_j = RN(dot_j * SM_SCALE), dot_j = <k_j, u>: lane l accumulates d = l, l+32, l+64,
//   l+96 in increasing d as
//           acc = RN(acc + RN(k * u)) (no FMA) from acc = 0, then the xor butterfly 16/8/4/2/1
//           (lnum_warp_sum_xor);
//   step 2  softmax over the window's 4 logits (lnum_pool_softmax4: chained max, expf, chained Z,
//   IEEE division); step 3  c[d] = sequential 4-term weighted sum (lnum_pool_centroid_dim, no FMA);
//   step 4  cb = B(c) (lnum_pool_bf16); step 5  KV4 of the BF16 centroid per group of 16 dims
//   (lnum_kv4_encode_group16: E4M3(RN(amax/6)) scale, E2M1 RN-even codes).
// Deterministic by construction (no atomics, fixed order), so the compact rows are bitwise
// reproducible across replays. The ring row this call wrote (warp 0) is ordered before the window
// warps' loads by the CTA barrier below.
// =====================================================================================================================
__device__ __forceinline__ void idx_compress_block(const MegaArgs &args, int P, int lane,
                                                   int warp) {
  consumer_sync(); // the ring row of position P is visible CTA-wide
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
  float w[LNUM_POOL_WT];
  lnum_pool_softmax4<false>(t, w); // step 2 (expf, full precision)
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
    float grp[16];
#pragma unroll
    for (int d = 0; d < 16; ++d)
      grp[d] = __shfl_sync(kFull, c[i], (lane & 16) + d);
    if ((lane & 15) == 0) {
      uint8_t packed[8];
      const uint8_t sf = lnum_kv4_encode_group16(grp, packed);
      const int g = 2 * i + (lane >> 4);
#pragma unroll
      for (int j = 0; j < 8; ++j)
        crow[g * 8 + j] = packed[j];
      srow[g] = sf;
    }
  }
}

__device__ __forceinline__ void deferred_qkfin_k(const MegaArgs &args, uint8_t *arena,
                                                 uint8_t *scratch, uint32_t epoch, int P, int tid,
                                                 int lane, int warp) {
  QkfinPre pre;
  qkfin_prefetch(args, kIdxHeads, lane, warp, pre);
  const __nv_bfloat16 *row = proj_head_stage(arena, scratch, kIdxHeads, epoch, tid);
  qkfin_k_head(args, P, lane, warp, pre, row);
  idx_compress_block(args, P, lane, warp);
}
constexpr uint32_t kPrivQStageOff = 2048u;
static_assert(kPrivQStageOff >= kQImageBytes &&
                  kPrivQStageOff + 2u * uint32_t(kConsumerWarps) * kProjRecStageBytes <=
                      kScoreQStageBytes,
              "staged projection rows (two heads per warp) follow the Q image in the Q stage");
static_assert(2 * kConsumerWarps == kIdxHeads, "two Q heads per consumer warp");
struct PrivQSnap {
  uint64_t lo0, hi0, lo1, hi1;
};
__device__ __forceinline__ void score_private_q_issue(const uint8_t *arena, int lane, int warp,
                                                      PrivQSnap &q) {
  q.lo0 = q.hi0 = q.lo1 = q.hi1 = 0ull;
  if (lane < kIdxProjCtasPerHead * kProjRecPerSeg) {
    const int seg = lane / kProjRecPerSeg;
    const int rec = lane - seg * kProjRecPerSeg;
    const uint8_t *rec0 =
        arena + kProjRecArenaOff +
        size_t((2 * warp * kIdxProjCtasPerHead + seg) * kProjRecPerSeg + rec) * 16;
    const uint8_t *rec1 = rec0 + size_t(kIdxProjCtasPerHead * kProjRecPerSeg) * 16;
    proj_rec_load(rec0, q.lo0, q.hi0);
    proj_rec_load(rec1, q.lo1, q.hi1);
  }
}
__device__ __forceinline__ void score_private_q(uint8_t *arena, uint8_t *scratch, uint32_t q_s,
                                                uint32_t epoch, int lane, int warp,
                                                const QkfinPre &pre, const PrivQSnap &snap) {
  const uint32_t row_s0 = q_s + kPrivQStageOff + uint32_t(2 * warp) * kProjRecStageBytes;
  if (lane < kIdxProjCtasPerHead * kProjRecPerSeg) {
    const int seg = lane / kProjRecPerSeg;
    const int rec = lane - seg * kProjRecPerSeg;
    const uint8_t *rec0 =
        arena + kProjRecArenaOff +
        size_t((2 * warp * kIdxProjCtasPerHead + seg) * kProjRecPerSeg + rec) * 16;
    const uint8_t *rec1 = rec0 + size_t(kIdxProjCtasPerHead * kProjRecPerSeg) * 16;
    uint64_t lo0 = snap.lo0, hi0 = snap.hi0, lo1 = snap.lo1, hi1 = snap.hi1;
    bool st0 = uint32_t(hi0 >> 32) != epoch, st1 = uint32_t(hi1 >> 32) != epoch;
    while (st0 || st1) {
      if (st0)
        proj_rec_load(rec0, lo0, hi0);
      if (st1)
        proj_rec_load(rec1, lo1, hi1);
      st0 = uint32_t(hi0 >> 32) != epoch;
      st1 = uint32_t(hi1 >> 32) != epoch;
    }
    const uint32_t off = uint32_t(seg * kIdxProjRowsPerCta * sizeof(__nv_bfloat16) + rec * 12);
    const uint32_t dst0 = row_s0 + off, dst1 = row_s0 + kProjRecStageBytes + off;
    sts_u32(dst0, uint32_t(lo0));
    sts_u32(dst0 + 4u, uint32_t(lo0 >> 32));
    sts_u32(dst1, uint32_t(lo1));
    sts_u32(dst1 + 4u, uint32_t(lo1 >> 32));
    if (rec + 1 < kProjRecPerSeg) {
      sts_u32(dst0 + 8u, uint32_t(hi0));
      sts_u32(dst1 + 8u, uint32_t(hi1));
    }
  }
  __syncwarp();
  // the warp's two Q heads (2w, 2w+1; never the K head) are finished as two interleaved
  // dependency chains -- both rows' loads, both norm statistics (two independent shuffle trees),
  // both gemma / RoPE chains -- and only then encoded and stored, so no st.shared of the first head
  // (memory clobber) orders the second head's loads. Per head the operations and their order are
  // the K head's (same pre operands, same roundings) followed by the NVFP4 encode, so every
  // SCORE CTA forms the identical Q image.
  static_assert(kQ == 1 && 2 * kConsumerWarps == kIdxHeads,
                "two private Q heads per consumer warp");
  const __nv_bfloat16 *row0 =
      reinterpret_cast<const __nv_bfloat16 *>(scratch + (row_s0 - smem_u32(scratch)));
  const __nv_bfloat16 *row1 = reinterpret_cast<const __nv_bfloat16 *>(
      scratch + (row_s0 + kProjRecStageBytes - smem_u32(scratch)));
  float v[2][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[0][i] = __bfloat162float(row0[lane + 32 * i]);
    v[1][i] = __bfloat162float(row1[lane + 32 * i]);
  }
  const float ms0 = torch_mean_sq_warp<kIdxDim, 32>(ZSqBf16{row0}, lane);
  const float ms1 = torch_mean_sq_warp<kIdxDim, 32>(ZSqBf16{row1}, lane);
  const float rs0 = gemma_rs_mean(ms0, pre.eps), rs1 = gemma_rs_mean(ms1, pre.eps);
  float n[2][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    n[0][i] = gemma_apply(v[0][i], rs0, pre.gamma[i]);
    n[1][i] = gemma_apply(v[1][i], rs1, pre.gamma[i]);
  }
  {
    float a, b;
    rope_pair(n[0][0], n[0][1], pre.cos, pre.sin, a, b);
    n[0][0] = a;
    n[0][1] = b;
    rope_pair(n[1][0], n[1][1], pre.cos, pre.sin, a, b);
    n[1][0] = a;
    n[1][1] = b;
  }
  q_image_store_pair(n, 2 * warp, lane, q_s);
  fence_proxy_async();
}

// =====================================================================================================================
// PROJ activation image at the MMA-N pitch (kMmaTok token rows; only rows < kQ are staged -- the
// others feed mma.sync columns that are never folded) and the [group][kMmaTok] scale table image.
constexpr uint32_t kIdxActOff = 0;
constexpr uint32_t kIdxActStride = kH + 16; // 7184 B: pad -> the token rows hit distinct banks
constexpr uint32_t kIdxActScaleOff = kMmaTok * kIdxActStride;                 // 57472
constexpr uint32_t kXqStageBarOff = kIdxActScaleOff + uint32_t(kG) * kMmaTok; // 59264 (8 B aligned)
constexpr uint32_t kXqStageBytes =
    uint32_t(kQ) * kH + uint32_t(kG) * kMmaTok; // kQ rows + the 1792 B scale table (8960 at Q=1)
constexpr uint32_t kProjFoldOff = 59392;
constexpr uint32_t kProjLastOff =
    kProjFoldOff + uint32_t(kConsumerWarps) * kMmaTok * kIdxProjRowsPerCta * 4; // 63488
// Q=1 exact-guard fold record: one live token-0 contribution per
// (warp,row), packed as {partial, compensation, error bound, pad}.
constexpr uint32_t kProjGuardRecBytes = 16;
static_assert(uint32_t(kConsumerWarps) * kIdxProjRowsPerCta * kProjGuardRecBytes <=
                  kProjLastOff - kProjFoldOff,
              "packed Q=1 guard records fit the fold footprint");
// Exact-rounding guard of the projection: per-warp error bounds of the token-0
// accumulators, per-row flags + fast values, and the 224 exact group sums (FP64) of one recomputed
// row. Free scratch during PROJ/QKFIN (SCORE reuses [0, kOpScratchBytes) only after its own PROJ).
constexpr uint32_t kProjEbOff =
    kProjGuardOff; // f32 [8 warps][16 rows] bound, f32 [8][16] compensation
constexpr uint32_t kProjFlagOff =
    kProjEbOff + 2u * uint32_t(kConsumerWarps) * kIdxProjRowsPerCta * 4; // i32 [16] flags
constexpr uint32_t kProjExactOff =
    (kProjFlagOff + 128u + 15u) & ~15u; // float2 [16][kG] exact group images
// Projection-record source: the exact BF16 bits of this CTA's 16 rows.  It occupies
// padding in the flag allotment; flags use i32[17] = 68 bytes and the stash uses the final 32.
static_assert(kProjFlagOff + 17u * 4u <= kProjRowStashOff && kProjRowStashOff % 4u == 0u &&
                  kProjRowStashOff + uint32_t(kIdxProjRowsPerCta) * 2u <= kProjExactOff,
              "projection-record stash fits unused flag padding");
static_assert(kProjExactOff % 8 == 0 &&
                  kProjExactOff + uint32_t(kIdxProjRowsPerCta) * uint32_t(kG) * 8 <=
                      kOpScratchBytes,
              "all-row idx proj exact-group scratch fits");
constexpr float kMmaStepUlps = 1.0f; // allowance for the tensor core's rounding of one k32 product
// per lane, p = an exact E4M3 x E4M3 product (a multiple of 2^-18, |p| < 2^18). With M = 1.5 *
// 2^24 (ulp 2 on [2^24, 2^25)): t = RN(p + M) is a multiple of 2, hi = t - M and lo = p - hi (|lo|
// <= 1, a multiple of 2^-18) are exact, and for <= 32 terms H += hi (multiples of 2, |H| < 2^25)
// and L += lo (multiples of 2^-18, |L| <= 32) are exact FP32 sums. No FTZ (values are 0 or >=
// 2^-18).
__device__ __forceinline__ void split_acc_x2(uint64_t &h, uint64_t &l, uint64_t p) {
  asm("{\n\t.reg .b64 t, u, v;\n\t"
      "add.rn.f32x2 t, %2, %3;\n\t"
      "sub.rn.f32x2 u, t, %3;\n\t"
      "sub.rn.f32x2 v, %2, u;\n\t"
      "add.rn.f32x2 %0, %0, u;\n\t"
      "add.rn.f32x2 %1, %1, v;\n\t}"
      : "+l"(h), "+l"(l)
      : "l"(p), "l"(0x4BC000004BC00000ull));
}
// two exact E4M3 x E4M3 products (low byte pair of x2 / w2) as one packed BF16 multiply. Each
// product has at most 4 x 4 = 8 significant bits and magnitude 0 or in [2^-18, 448^2], so it is
// exact in BF16 (8-bit significand, FP32 exponent range); widening gives {x0*w0, x1*w1}, the same
// FP32 pair as an FP32 multiply of the widened operands (low element = low byte, as e4m3x4_to_f32).
__device__ __forceinline__ uint64_t e4m3x2_exact_prod_f32x2(uint32_t x2, uint32_t w2) {
  uint32_t xb, wb, pb;
  asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(xb) : "h"(uint16_t(x2 & 0xffffu)));
  asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(wb) : "h"(uint16_t(w2 & 0xffffu)));
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(pb) : "r"(xb), "r"(wb));
  return uint64_t(uint32_t(pb << 16)) | (uint64_t(pb & 0xffff0000u) << 32);
}
                                     // sum, in ulps of |d| (measured <= 0.5)
// Neumaier two-sum: (s, c) += p exactly to 2^-48 relative; p is exact (d x power-of-two scale).
__device__ __forceinline__ void two_sum_acc(float &s, float &c, float p) {
  const float t = __fadd_rn(s, p);
  const bool sb = fabsf(s) >= fabsf(p);
  const float big = sb ? s : p, small = sb ? p : s;
  c = __fadd_rn(c, __fadd_rn(__fsub_rn(big, t), small));
  s = t;
}
__device__ __forceinline__ float
ulp_expo(float x) { // 2^(exponent(x) - 23) = ulp of a normal FP32 x (0 for zero / subnormal; the
                    // callers add a floor)
  return __uint_as_float(__float_as_uint(x) & 0x7f800000u) * 0x1p-23f;
}
// True when the FP32 value v, known to lie within B of the exact dot product, cannot be
// BF16-rounded safely: the interval [v - B - ulp/2, v + B + ulp/2] (the exact value and its
// correctly rounded FP32 image) contains a BF16 rounding midpoint of |v|'s cell.
__device__ __forceinline__ bool bf16_knife_edge(float v, float B) {
  const float av = fabsf(v);
  const uint32_t bits = uint32_t(f32_to_bf16_bits(av)); // RN-even BF16 of |v| (sign bit clear)
  const float bfa = __uint_as_float(bits << 16);
  const float lo = bits > 0x0080u ? __uint_as_float((bits - 1u) << 16) : 0.f;
  const float hi = __uint_as_float((bits + 1u) << 16);
  const float m_lo = 0.5f * (lo + bfa),
              m_hi = 0.5f * (bfa + hi); // exact: midpoints of adjacent BF16 values are FP32 numbers
  const float T =
      B + ulp_expo(av) + 0.5f * ulp_expo(m_hi) +
      0x1p-140f; // |v - exact| <= B; RN32(exact) within ulp/2 of exact (one extra ulp/2 of slack)
  return (av - m_lo <= T) || (m_hi - av <= T);
}
static_assert(kXqStageBarOff + 8 <= kProjFoldOff && kProjGuardOff >= kProjLastOff + 128,
              "idx proj scratch fits");

template <bool kPackedGuard, bool kPrivateScaleSidecar>
__device__ __forceinline__ void proj_segment_16rows(uint8_t *arena, ConsumerI &cons,
                                                    uint8_t *scratch, int cta, uint32_t epoch,
                                                    int tid, int lane, int warp) {
  // The activation image and its scale table sit in op scratch: the replicated NORM has already
  // formed the complete operand in this CTA's private shared image. Keep only the current page's
  // four activation fragments and two packed scale pairs live: this preserves the page/group
  // arithmetic order while avoiding the 28-group register hoist.
  const uint32_t act_s = smem_u32(scratch + kIdxActOff);
  const uint32_t scl_s = smem_u32(scratch + kIdxActScaleOff);
  // All MMA N columns contain the one live Q=1 row. A
  // four-lane output group then assigns one independent K32 group per lane.
  const int tok = 0, kb = (lane & 3) * 4;
  float run[4] = {0.f, 0.f, 0.f, 0.f};
  float corr[2] = {
      0.f, 0.f}; // Neumaier residuals for the only live MMA column (token 0), rows g8 / g8+8
  float eb[2] = {
      0.f, 0.f}; // absolute tensor-core image error; compensated-add residual is kept in corr[]
  float abs_sum[2] = {0.f,
                      0.f}; // conservative roundoff envelope for the redistributed fold
  constexpr uint32_t kScaleOff = page_scale_off(1, kProjPageK / 32);
  // One 16-row x 1024-K sub-page per ring item (7 items, all in flight through the 8-slot ring).
  // The 7 pages occupy distinct slots; their releases are DEFERRED until the exact-rounding guard
  // has re-read the knife-edge rows from smem (the producer keeps one free slot for its first SCORE
  // tile meanwhile).
  static_assert(kProjPages < kIdxRingSlots,
                "the PROJ pages must all be resident for the exact-rounding guard");
  const uint32_t item0 = cons.item;
  // rolled page loop (same body, same page order, same FP32 chains): the last page(s) to land
  // run the instruction lines the earlier pages already fetched instead of a cold 7x-unrolled copy.
#pragma unroll 1
  for (int p = 0; p < kProjPages; ++p) {
    uint32_t b0[4], b1[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int g = p * 32 + (warp << 2) + i;
      const uint32_t a = act_s + uint32_t(tok) * kIdxActStride + uint32_t(g) * 32u + uint32_t(kb);
      b0[i] = lds_u32(a);
      b1[i] = lds_u32(a + 16u);
    }
    const uint32_t sub_s = cons.acquire_item(item0 + uint32_t(p));
    // Issue the four independent group dots before consuming their results.
    // Every individual K32 dot uses the original token-0 operand bytes.
    float dots[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int tg = (warp << 2) + i;
      const uint4 a = lds_128(sub_s + uint32_t(tg) * kFragBytes + uint32_t(lane) * 16u);
      qmma_zero(dots[i], a, b0[i], b1[i]);
    }
    const int quad_lane = lane & 3;
    const int tg = (warp << 2) + quad_lane;
    // Constant-index selections keep the batched MMA results in registers.
    const float d0lo = (lane & 1) ? dots[1][0] : dots[0][0];
    const float d0hi = (lane & 1) ? dots[3][0] : dots[2][0];
    const float d2lo = (lane & 1) ? dots[1][2] : dots[0][2];
    const float d2hi = (lane & 1) ? dots[3][2] : dots[2][2];
    const float d0 = (lane & 2) ? d0hi : d0lo;
    const float d2 = (lane & 2) ? d2hi : d2lo;
    float sa_lo, sa_hi;
    wt_scale_pair(sub_s, kScaleOff, tg, lane, sa_lo, sa_hi);
    float sb_lo;
    if constexpr (kPrivateScaleSidecar) {
      sb_lo = __uint_as_float(
          lds_u32(scl_s + uint32_t(p * 32 + tg) * kMmaTok + proj::kPrivateScaleF32Off));
    } else {
      sb_lo = ue8m0_to_f32(lds_u8(scl_s + uint32_t(p * 32 + tg) * kMmaTok));
    }
    const float p0 = d0 * (sa_lo * sb_lo), p2 = d2 * (sa_hi * sb_lo);
    two_sum_acc(run[0], corr[0], p0);
    two_sum_acc(run[2], corr[1], p2);
    eb[0] = __fadd_ru(eb[0], __fmul_ru(kMmaStepUlps, ulp_expo(p0)));
    eb[1] = __fadd_ru(eb[1], __fmul_ru(kMmaStepUlps, ulp_expo(p2)));
    abs_sum[0] = __fadd_ru(abs_sum[0], fabsf(p0));
    abs_sum[1] = __fadd_ru(abs_sum[1], fabsf(p2));
  }
  // Include an explicit second-order summation allowance. For N=224
  // compensated terms, 2^-29 exceeds 4*gamma_N^2 with u=2^-24;
  // 2^-132 covers gradual-underflow errors in the complete FP32 fold.
  // This only widens the exact-fallback trigger, never the output band.
#pragma unroll
  for (int j = 0; j < 2; ++j)
    eb[j] = __fadd_ru(eb[j], __fadd_ru(__fmul_ru(abs_sum[j], 0x1p-29f), 0x1p-132f));
#pragma unroll
  for (int off = 2; off > 0; off >>= 1) {
    const float s0 = __shfl_down_sync(kFull, run[0], off, 4);
    const float s2 = __shfl_down_sync(kFull, run[2], off, 4);
    const float c0 = __shfl_down_sync(kFull, corr[0], off, 4);
    const float c2 = __shfl_down_sync(kFull, corr[1], off, 4);
    const float b0 = __shfl_down_sync(kFull, eb[0], off, 4);
    const float b2 = __shfl_down_sync(kFull, eb[1], off, 4);
    if ((lane & 3) < off) {
      two_sum_acc(run[0], corr[0], s0);
      two_sum_acc(run[2], corr[1], s2);
      corr[0] = __fadd_rn(corr[0], c0);
      corr[1] = __fadd_rn(corr[1], c2);
      eb[0] = __fadd_ru(eb[0], b0);
      eb[1] = __fadd_ru(eb[1], b2);
    }
  }
  // Ordered 8-warp fold; the CTA's 16 BF16 rows go to the segment stash and the records.
  float *fold = reinterpret_cast<float *>(scratch + kProjFoldOff);
  float *ebuf = reinterpret_cast<float *>(
      scratch + kProjEbOff); // [warp][row] FP32 error bound of this warp's token-0 partial
  float *cbuf = ebuf + kConsumerWarps * kIdxProjRowsPerCta;
  if constexpr (!kPackedGuard) {
    store_partial(fold, kIdxProjRowsPerCta, warp, 0, lane, run);
    if ((lane & 3) == 0) {
      const int r0 = lane >> 2, r1 = r0 + 8;
      ebuf[warp * kIdxProjRowsPerCta + r0] = eb[0];
      ebuf[warp * kIdxProjRowsPerCta + r1] = eb[1];
      cbuf[warp * kIdxProjRowsPerCta + r0] = corr[0];
      cbuf[warp * kIdxProjRowsPerCta + r1] = corr[1];
    }
  } else if ((lane & 3) == 0) {
    // Q=1: only MMA token column zero is live.  Avoid spilling the seven
    // padding columns and keep the three values consumed by the guard in one
    // generic-proxy 16-byte record per live row.
    const uint32_t rec_s =
        smem_u32(scratch + kProjFoldOff) + uint32_t(warp * kIdxProjRowsPerCta) * kProjGuardRecBytes;
    const int r0 = lane >> 2, r1 = r0 + 8;
    sts_128(
        rec_s + uint32_t(r0) * kProjGuardRecBytes,
        make_uint4(__float_as_uint(run[0]), __float_as_uint(corr[0]), __float_as_uint(eb[0]), 0u));
    sts_128(
        rec_s + uint32_t(r1) * kProjGuardRecBytes,
        make_uint4(__float_as_uint(run[2]), __float_as_uint(corr[1]), __float_as_uint(eb[1]), 0u));
  }
  consumer_sync();
  int *flags = reinterpret_cast<int *>(scratch + kProjFlagOff);
  static_assert(kQ == 1, "the exact-rounding guard folds the single token row (kQ == 1)");
  bool knife = false;
  if (tid < kQ * kIdxProjRowsPerCta) {
    const int t = tid >> 4, row = tid & 15;
    float v = 0.f, vc = 0.f, B = 0.f;
#pragma unroll
    for (int w = 0; w < kConsumerWarps; ++w) {
      if constexpr (!kPackedGuard) {
        two_sum_acc(v, vc, fold[(size_t(w) * kMmaTok + t) * kIdxProjRowsPerCta + row]);
        vc = __fadd_rn(vc, cbuf[w * kIdxProjRowsPerCta + row]);
        B = __fadd_ru(B, ebuf[w * kIdxProjRowsPerCta + row]);
      } else {
        const uint32_t rec_s = smem_u32(scratch + kProjFoldOff) +
                               uint32_t(w * kIdxProjRowsPerCta + row) * kProjGuardRecBytes;
        const uint4 rec = lds_128(rec_s);
        two_sum_acc(v, vc, __uint_as_float(rec.x));
        vc = __fadd_rn(vc, __uint_as_float(rec.y));
        B = __fadd_ru(B, __uint_as_float(rec.z));
      }
    }
    v = __fadd_rn(v, vc);
    B = fmaf(B, 0x1p-16f, B) + 0x1p-140f;
    knife = bf16_knife_edge(v, B);
    knife = knife || ((__float_as_uint(v) & 0x7f800000u) == 0x7f800000u) ||
            ((__float_as_uint(B) & 0x7f800000u) == 0x7f800000u);
    if (!knife)
      proj_sts_u16(smem_u32(scratch + kProjRowStashOff) + 2u * uint32_t(row), f32_to_bf16_bits(v));
  }
  if (warp == 0) {
    const uint32_t knife_mask = __ballot_sync(0xffffffffu, lane < kIdxProjRowsPerCta && knife);
    if (lane < kIdxProjRowsPerCta && knife)
      flags[__popc(knife_mask & ((1u << lane) - 1u))] = lane;
    if (lane == 0)
      flags[kIdxProjRowsPerCta] = int(knife_mask);
    // a knife-free CTA's 16 stash rows were all written by this warp (lanes 0..15 above), so
    // warp 0 publishes the projection records here, before the flags barrier, rather than behind
    // two CTA barriers. Same stash bytes, same records, same publishers (tid < kProjRecPerSeg).
    if (knife_mask == 0u) {
      __syncwarp();
      proj_segment_publish(arena, scratch, cta, epoch, tid);
    }
  }
  consumer_sync();
  // Exact path for the knife-edge rows (rare): exact FP32 products (E4M3 x E4M3), compensated FP32
  // (two-sum) group sums scaled exactly by the UE8M0 powers of two, two-sum combination of the 224
  // groups, ONE FP32 rounding, then the BF16 rounding -- B(RN32(exact dot)) to ~2^-45 relative. The
  // weights come from the still-resident PROJ pages in the smem ring (fragment layout of m3_pack.cu
  // mode 0), the activation from the staged smem image: no HBM / L2 traffic. Warp tasks are ordered
  // page-major over (projection page, compact flagged-row slot): each task forms one row's 32 exact
  // products for that page. Once every flagged row has consumed a page, all eight warps release
  // that ring slot immediately, allowing the producer to stream SCORE KV4 tiles while later exact
  // pages are still computed. Group images stay in private scratch; after all pages are released,
  // up to eight warps reduce distinct rows concurrently with the exact same lane-wise page order
  // and shuffle tree as the serial form.
  {
    const uint8_t *xrow = scratch + kIdxActOff;      // token-0 E4M3 payload (7168 B)
    const uint8_t *xscl = scratch + kIdxActScaleOff; // [group][kMmaTok] UE8M0
    float2 *sbuf = reinterpret_cast<float2 *>(scratch + kProjExactOff); // [flagged-row slot][kG]
    const uint32_t knife_mask = uint32_t(flags[kIdxProjRowsPerCta]);
    const int nknife = __popc(knife_mask);
    if (nknife == 0) {
      // One warp-wide batched release: lane j arrives (count 32, this warp's share) on page j's
      // empty barrier after __syncwarp; the same arrivals as seven release_item.
      static_assert(kProjPages <= 32, "one lane per page");
      __syncwarp();
      if (lane < kProjPages)
        mbar_arrive_count(cons.ring.empty_s + ((item0 + uint32_t(lane)) & (kIdxRingSlots - 1)) * 8,
                          32);
    } else {
      // Each page's ring-empty mbarrier is the page-read retirement: every warp contributes
      // count=32 only after its final read of this page, so the producer cannot reuse the slot
      // until all 256 consumer lanes have arrived. Rotating row-slot ownership across pages
      // lets different warps advance on different resident pages without a CTA barrier.
#pragma unroll 1
      for (int p = 0; p < kProjPages; ++p) {
        const uint32_t page_s =
            cons.ring.ring_s + ((item0 + uint32_t(p)) & (kIdxRingSlots - 1)) * kIdxRingSlotBytes;
#pragma unroll 1
        for (int row_slot = (warp + kConsumerWarps - p) & (kConsumerWarps - 1); row_slot < nknife;
             row_slot += kConsumerWarps) {
          const int row = flags[row_slot];
          const int g = p * 32 + lane;
          const int reg_row = row >> 3, lane_row = (row & 7) * 4;
          // every lane reads its own 512 B (bank-aligned) fragment, so a common word offset
          // would put all 32 lanes on one bank (32-way conflict per load). Load i reads word (i +
          // lane) & 7 (eight distinct banks, <= 4 lanes per bank) and a 3-stage barrel rotation by
          // lane & 7 restores wv[q] = word q.
          const uint32_t frag_s = page_s + uint32_t(lane) * kFragBytes + uint32_t(lane_row) * 16u +
                                  uint32_t(reg_row) * 4u;
          uint32_t wv[8];
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const uint32_t w = uint32_t(i + lane) & 7u;
            wv[i] = lds_u32(frag_s + ((w & 3u) << 4) + ((w & 4u) << 1));
          }
#pragma unroll
          for (int k = 1; k < 8; k <<= 1) {
            const bool rot = (lane & k) != 0;
            uint32_t t[8];
#pragma unroll
            for (int q = 0; q < 8; ++q)
              t[q] = rot ? wv[(q - k) & 7] : wv[q];
#pragma unroll
          for (int q = 0; q < 8; ++q)
            wv[q] = t[q];
          }
          const uint4 xa = *reinterpret_cast<const uint4 *>(xrow + 32 * g);
          const uint4 xb = *reinterpret_cast<const uint4 *>(xrow + 32 * g + 16);
          const uint32_t xw[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
          // exact products; exact hi/lo split accumulation (split_acc_x2, packed lanes =
          // elements {0,1} / {2,3}): the group's 32 products are summed EXACTLY as H (multiples of
          // 2) + L
          // (|L| <= 32), then normalised once by TwoSum to (s, c) with s + c == the exact group
          // sum.
          uint64_t h01 = 0ull, h23 = 0ull, l01 = 0ull, l23 = 0ull;
#pragma unroll
          for (int q = 0; q < 8; ++q) {
            // Each packed conversion yields two exact BF16 values: two converts decode all four
            // bytes of each u32.
            split_acc_x2(h01, l01, e4m3x2_exact_prod_f32x2(xw[q], wv[q]));
            split_acc_x2(h23, l23, e4m3x2_exact_prod_f32x2(xw[q] >> 16, wv[q] >> 16));
            }
            const float hs = __fadd_rn(
                __fadd_rn(__uint_as_float(uint32_t(h01)), __uint_as_float(uint32_t(h01 >> 32))),
                __fadd_rn(__uint_as_float(uint32_t(h23)), __uint_as_float(uint32_t(h23 >> 32))));
            const float ls = __fadd_rn(
                __fadd_rn(__uint_as_float(uint32_t(l01)), __uint_as_float(uint32_t(l01 >> 32))),
                __fadd_rn(__uint_as_float(uint32_t(l23)), __uint_as_float(uint32_t(l23 >> 32))));
            float s = hs, c = 0.f;
            two_sum_acc(s, c, ls);
            const uint32_t sw = lds_u8(page_s + kScaleOff + uint32_t(lane) * 16u +
                                       uint32_t(2 * (row & 7) + reg_row));
            const uint32_t sx = uint32_t(xscl[g * kMmaTok]);
            const float sc = ue8m0_to_f32(sx) * ue8m0_to_f32(sw);
            sbuf[row_slot * kG + g] = make_float2(__fmul_rn(s, sc), __fmul_rn(c, sc));
        }
        cons.release_item(item0 + uint32_t(p), lane);
      }
      consumer_sync(); // every disjoint sbuf cell is visible before any warp reduces a row
      // The stored group pairs are identical to the serial sbuf[g]. Each lane visits pages 0..6
      // in the same order; distinct warps reduce up to eight flagged rows concurrently.
#pragma unroll 1
      for (int base = 0; base < nknife; base += kConsumerWarps) {
        const int row_slot = base + warp;
        if (row_slot < nknife) {
          const int row = flags[row_slot];
          float s = 0.f, c = 0.f;
#pragma unroll
          for (int p = 0; p < kProjPages; ++p) {
            const float2 v2 = sbuf[row_slot * kG + lane + 32 * p];
            two_sum_acc(s, c, v2.x);
            c = __fadd_rn(c, v2.y);
          }
#pragma unroll
          for (int off = 16; off > 0; off >>= 1) {
            const float os = __shfl_down_sync(0xffffffffu, s, off);
            const float oc = __shfl_down_sync(0xffffffffu, c, off);
            two_sum_acc(s, c, os);
            c = __fadd_rn(c, oc);
          }
          if (lane == 0)
            proj_sts_u16(smem_u32(scratch + kProjRowStashOff) + 2u * uint32_t(row),
                         f32_to_bf16_bits(__fadd_rn(s, c)));
        }
      }
    }
  }
  cons.item = item0 + uint32_t(kProjPages);
  // the stash is read only by warp 0's publishers. Knife-free: already published above (no
  // barrier). One knife row: warp 0 (row_slot 0) stashed it itself -> __syncwarp orders it. Two
  // or more: other warps stashed rows -> CTA barrier. nknife is CTA-uniform (flags, after the
  // barrier).
  const int nk = __popc(uint32_t(flags[kIdxProjRowsPerCta]));
  if (nk > 1)
    consumer_sync();
  else
    __syncwarp();
  if (nk > 0)
    proj_segment_publish(arena, scratch, cta, epoch, tid);
}

// Producer: the 7 projection sub-pages of CTA `proj_cta` (one per ring item, all in flight through
// the 8 slots). The replicated NORM has already formed the exact operand in this CTA's
// private shared image, so it issues no counter poll or arena round-trip.
template <bool kReplicatedXq>
__device__ __forceinline__ void
produce_idx_proj_pages(const MegaArgs &args, uint8_t *arena, uint8_t *scratch, ProducerI &prod,
                       uint32_t epoch, const uint32_t *epoch_w, int proj_cta) {
  const uint8_t *base = args.qk_pages + size_t(proj_cta) * kProjPages * kIdxProjPageBytes;
#pragma unroll 1
  for (int p = 0; p < kProjPages; ++p)
    prod.page(base + size_t(p) * kIdxProjPageBytes, kIdxProjPageBytes);
  if constexpr (!kReplicatedXq) {
    constexpr unsigned kRowLanes = (1u << kQ) - 1u; // lanes 0..kQ-1 of producer warp 8
    if (prod.ptid < kQ) {
      if (prod.ptid == 0)
        Counter::at(arena, kCntXqReady).spin(uint32_t(kQ) * (epoch_w ? epoch_get(epoch_w) : epoch));
      __syncwarp(kRowLanes);
      fence_proxy_async_global();
      const uint32_t bar = smem_u32(scratch + kXqStageBarOff);
      if (prod.ptid == 0)
        mbar_arrive_expect_tx(bar, kXqStageBytes);
      __syncwarp(kRowLanes);
      bulk_g2s(smem_u32(scratch + kIdxActOff) + uint32_t(prod.ptid) * kIdxActStride,
               arena + arena::kXqAttn + size_t(prod.ptid) * kH, uint32_t(kH), bar);
      if (prod.ptid == 0)
        bulk_g2s(smem_u32(scratch + kIdxActScaleOff), arena + arena::kXqAttnScales,
                 uint32_t(kG) * kMmaTok, bar);
    }
  }
}

// =====================================================================================================================
// SCORE producer: one ring item per tile. The centroid rows of a tile are contiguous (payload
// 128 x 64 B, scales 128 x 8 B), so the whole item is 2 bulk copies issued by producer thread 0
// (never many small copies). Every row a tile reads belongs to a block completed by an EARLIER call
// (rows < data_rows_of(P) = 4 * floor(P/16)): the block this call completes is the token's own
// (frontier) block, which is never scored, so no tile waits on the COMPRESS step and every item is
// issued at entry. The row count of a tile is a multiple of 4 (whole blocks), so the scale rows (8
// B each) always form 16-byte multiples. A tile with no data row (the frontier-only tile) arrives
// without bytes: its blocks are published as forced / empty from the readout. expect_tx covers the
// total, the mbarrier completes when every byte has landed. Warps 1..3 only arrive (their lane 0),
// exactly one arrival each.
// =====================================================================================================================
template <bool kTopkTailAligned, bool kSingleWave, bool kHalfWave = false,
          bool kQuarterWave = false, bool kEntryStream = false>
__device__ __forceinline__ void produce_score_tiles(const MegaArgs &args, ProducerI &prod, int cta,
                                                    int P) {
  static_assert(!(kHalfWave && kQuarterWave), "SCORE tile specializations are exclusive");
  constexpr int kTK = kQuarterWave ? kQuarterTileKeys : (kHalfWave ? kHalfTileKeys : kTileKeys);
  const int ntiles =
      kQuarterWave ? ntiles_quarter_of(P) : (kHalfWave ? ntiles_half_of(P) : ntiles_of(P));
  const int nrows_data = data_rows_of(P);
  const int ptid = prod.ptid;
  // Entry-time centroid stream. Under cold-cache calls idx_cache/idx_cache_scales stream from HBM
  // on every call, and this CTA's tiles beyond the ring depth cannot enter the 8-slot ring until
  // PROJ's seven page slots release, so their HBM fetch otherwise lands inside the SCORE round
  // loop. After the first wait_empty of this loop returns (at entry in every CTA: a PROJ CTA's
  // seven pages hold slots 0..6 and its first tile item takes the free eighth slot; a tile-only
  // CTA passes every slot), thread ptid 0 issues one unhinted L2 prefetch pair per REMAINING tile
  // over its data rows [row0, min(row0 + kTK, nrows_data)) -- current-call input bytes only,
  // streaming order (no eviction class raised: the later ring TMAs keep prod.policy evict_first; a
  // prefetched line already in flight from an entry TMA is deduplicated by the L2).
  int pf_round = 0;
#pragma unroll 1
  for (int tile = first_score_tile<kTopkTailAligned>(cta, ntiles); tile < ntiles; tile += kGrid) {
    const int row0 = tile * kTK;
    const int nrows =
        max(0, min(kTK, nrows_data - row0)); // data rows of this tile (a multiple of 4)
    prod.wait_empty();
    const uint32_t slot = prod.item & (kIdxRingSlots - 1);
    const uint32_t full = prod.ring.full_s + slot * 8;
    const uint32_t dst = prod.ring.ring_s + slot * kIdxRingSlotBytes;
    if (ptid == 0) {
      if (nrows > 0) {
        mbar_arrive_expect_tx(full, uint32_t(nrows) * 64u + uint32_t(nrows) * 8u);
        bulk_g2s_hint(dst, args.idx_cache + size_t(row0) * 64, uint32_t(nrows) * 64u, full,
                      prod.policy);
        bulk_g2s_hint(dst + kTileScaleOff, args.idx_cache_scales + size_t(row0) * 8,
                      uint32_t(nrows) * 8u, full, prod.policy);
      } else {
        mbar_arrive(full); // frontier-only tile: no data row to copy
      }
    }
    if constexpr (kEntryStream && !kSingleWave) {
      if (++pf_round == 1 && ptid == 0) {
#pragma unroll 1
        for (int pt = tile + kGrid; pt < ntiles; pt += kGrid) {
          const int prow0 = pt * kTK;
          const int pn = max(0, min(kTK, nrows_data - prow0));
          if (pn > 0) {
            prefetch_l2_bulk(args.idx_cache + size_t(prow0) * 64, uint32_t(pn) * 64u);
            prefetch_l2_bulk(args.idx_cache_scales + size_t(prow0) * 8, uint32_t(pn) * 8u);
          }
        }
      }
    }
    prod.gather_end();
    if constexpr (kSingleWave)
      break;
  }
}

// =====================================================================================================================
// SCORE operand staging (consumer warps). A raw tile item is copied into its tile buffer in the
// core-matrix order of the descriptors and its scale rows into the tile's TMEM scale-factor
// columns; no value is converted (the tensor core applies the group scales), so the item's bytes
// are the MMA operands.
// =====================================================================================================================
// Codes: item i = (row i >> 2, chunk i & 3) moves one 16-byte chunk; eight consecutive lanes take
// two rows x four chunks, so both the 64-byte-row loads and the plane stores of one warp phase are
// bank-conflict free. Rows beyond the tile's data rows are dead M rows (never read out).
template <int kTK>
__device__ __forceinline__ void score_stage_tile(uint32_t slot_s, uint32_t buf_s, int tid) {
#pragma unroll
  for (int i = tid; i < 4 * kTK; i += kConsumerThreads) {
    const uint32_t r = uint32_t(i >> 2), j = uint32_t(i & 3);
    sts_128(buf_s + kTileChunkStride * j + 16u * r, lds_128(slot_s + 64u * r + 16u * j));
  }
}
// Scales of one tile into the SFA columns tmem_sfa: lane l of this warp's lane quarter writes, for
// column group c and K64 step s, word s of scale row 32 c + l (the step's four block scales). The
// four warps of one quad call it so that every lane quarter holds the words.
__device__ __forceinline__ void score_stage_tile_scales(uint32_t slot_s, uint32_t tmem_sfa,
                                                        int lane, int warp) {
  uint32_t v[8];
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const uint2 w = lds_64(slot_s + kTileScaleOff + 8u * uint32_t(32 * c + lane));
    v[c] = w.x;
    v[4 + c] = w.y;
  }
  tmem_st8(tmem_sfa + ((uint32_t(warp & 3) * 32u) << 16), v);
}
// Q scales into the SFB columns: lane n < 16 writes head n's two step words `w` (its 8-byte scale
// row, zeros for the lanes without a B row) at kTmemSfbCol and kTmemSfbCol + 2 (odd columns zero).
// Warps 0..3 call it once per call.
__device__ __forceinline__ void score_stage_q_scales(uint2 w, uint32_t tmem, int lane, int warp) {
  if (lane >= kIdxHeads)
    w = make_uint2(0u, 0u);
  tmem_st4(tmem + kTmemSfbCol + ((uint32_t(warp & 3) * 32u) << 16), w.x, 0u, w.y, 0u);
}

// SCORE producer warps 9..11: the item sequence of produce_score_tiles again, one arrival per tile
// item (a full mbarrier expects kProducerWarps arrivals; warp 8 contributes its expect_tx arrival
// and the bytes). Tile items reuse the slots of this CTA's page items and of earlier tile items,
// so before arriving on item i >= kIdxRingSlots the warp waits the completion of the slot's
// previous phase (item i - kIdxRingSlots): an arrival in a still-pending phase would overflow it.
template <bool kTopkTailAligned, bool kSingleWave, bool kHalfWave = false,
          bool kQuarterWave = false>
__device__ __forceinline__ void produce_score_arrivals(ProducerI &prod, int cta, int P) {
  static_assert(!(kHalfWave && kQuarterWave), "SCORE tile specializations are exclusive");
  const int ntiles =
      kQuarterWave ? ntiles_quarter_of(P) : (kHalfWave ? ntiles_half_of(P) : ntiles_of(P));
#pragma unroll 1
  for (int tile = first_score_tile<kTopkTailAligned>(cta, ntiles); tile < ntiles; tile += kGrid) {
    const uint32_t full = prod.ring.full_s + (prod.item & (kIdxRingSlots - 1)) * 8;
    if (prod.item >= uint32_t(kIdxRingSlots))
      mbar_wait(full, ((prod.item >> 3) & 1u) ^ 1u);
    if ((prod.ptid & 31) == 0)
      mbar_arrive(full);
    prod.gather_end();
    if constexpr (kSingleWave)
      break;
  }
}

// Per-CTA scorer state. The key-major readout gives the lane of warp w the D row (w&3)*32 + lane of
// tile w>>2 of the round; the token-major lane map t = 2*(w&3) + (lane>>4), h = lane & 15 survives
// in sc.live for the private coarse-row clear / flush discipline (Q=1: one live token).
struct ScoreCta {
  uint32_t q_s;     // Q stage: the index-Q image (B operand codes, then its scale rows)
  uint32_t tiles_s; // first tile buffer (round q, tile p at (2 q + p) * kTileBufBytes)
  uint32_t bar_s;   // 2 mma-done mbarriers (count 1, one per round D buffer)
  int p_t;          // visible tokens P + kQ of the one live token (C = ceil(p_t / 16) blocks)
  int nrows_data; // centroid rows readable as data: 4 * (the token's own block index); rows beyond
                  // are dead
  int nb, ne;     // candidate block range of this lane's token
  int select_forced; // overfull forced sets histogram forced scores, not the middle range
  bool live; // this lane's token-major row belongs to a real token (t < kQ); the lane discipline
             // of the private coarse row
  uint32_t *ghist;  // this lane's token histogram row (kHistArenaOff): key >> 24 bins
  uint32_t *gfine;  // this lane's token fine histogram row (arena kIdxFineHist): key >> 16 bins
  uint32_t chist_s; // CTA-private coarse row (paired warps of the multi-wave image); 0 keeps
                    // direct global RED
  uint32_t *fine_local; // optional 256-entry packed bin/count table, private to this SCORE CTA
  uint32_t *keys_t;     // lossless order keys of this lane's FP16 block scores
  int seal_b; // one candidate block whose coarse increment is withheld to seal this CTA
  uint32_t seal_bin_s; // shared u32 carrying key(seal_b) >> 24 to the final release increment
  bool key_tagged;     // key b is the 8-byte word {key, key_tag} at keys_t + 2b (else u32
                       // keys_t[b])
  uint32_t key_tag;
  __device__ __forceinline__ uint32_t tile_s(int q, int p) const {
    return tiles_s + uint32_t(2 * q + p) * kTileBufBytes;
  }
};
template <bool kExtended, bool kSingleWave, bool kAllPrivateCoarse = false>
__device__ __forceinline__ void score_cta_prep(ScoreCta &sc, const MegaArgs &args, uint8_t *arena,
                                               uint8_t *scratch, uint32_t buf_s, int lane, int warp,
                                               int P) {
  sc.q_s = buf_s;
  sc.tiles_s = buf_s + kScoreQStageBytes;
  sc.bar_s = smem_u32(scratch + kMmaBarOff);
  // Token-major lane map (Q=1: lanes of tokens t >= kQ are dead for the private coarse row; their
  // pointers alias token 0 so that no address arithmetic leaves the [kQ] token layouts).
  const int t = 2 * (warp & 3) + (lane >> 4);
  sc.live = t < kQ;
  const int tt = sc.live ? t : 0;
  sc.p_t = P + kQ;
  sc.nrows_data =
      data_rows_of(P); // the compact rows of the blocks strictly before the token's own block
  // Every consumer lane can publish token-0 blocks and needs its force plan.
  {
    const int C =
        (sc.p_t + kBlockTokens - 1) / kBlockTokens; // visible blocks (same formula as topk_publish)
    const ForcePlan fp = force_plan(C, args.idx_force_begin, args.idx_force_end);
    sc.nb = fp.nb;
    sc.ne = fp.ne;
    sc.select_forced = fp.select_forced;
  }
  // Per-token coarse (key >> 24) and fine (key >> 16) histogram rows of SCORE.
  sc.ghist = reinterpret_cast<uint32_t *>(arena + kHistArenaOff) + tt * 256;
  sc.gfine = reinterpret_cast<uint32_t *>(arena + arena::kIdxFineHist) + tt * 65536;
  sc.fine_local = nullptr;
  if constexpr (kAllPrivateCoarse && !kSingleWave) {
    // At most four full tiles produce at most 128 block keys in this CTA.
    // A 256-slot table is then at most half full for arbitrary score values.
    static_assert(4 * kTileKeys / kRowsPerBlock < 256, "fine count fits low byte without carry");
    const int first_tile = first_score_tile<true>(int(blockIdx.x), ntiles_of(P));
    const int owned_tiles = 1 + (ntiles_of(P) - 1 - first_tile) / kGrid;
    // Amortize table setup across at least two tiles; larger workloads keep
    // the direct global path once this fixed private capacity is exceeded.
    if (owned_tiles >= 2 && owned_tiles <= 4)
      sc.fine_local = reinterpret_cast<uint32_t *>(scratch + kProjRecStageOff);
  }
  // The multi-wave image already carries the local clear/flush rendezvous.
  // Combine its coarse counts locally even for one live tile, avoiding globally
  // contended per-block increments. Single-wave images keep the
  // per-block increments. Dead token rows never clear or flush a private row.
  if constexpr (kSingleWave) {
    sc.chist_s = 0u;
  } else {
    const bool private_row = sc.live && (kAllPrivateCoarse || ntiles_of(P) > kGrid);
    sc.chist_s = private_row && (kAllPrivateCoarse || warp < 4)
                     ? smem_u32(scratch + kScoreCoarseHistOff) + uint32_t(tt) * 1024u
                     : 0u;
  }
  if constexpr (kExtended)
    sc.keys_t = reinterpret_cast<uint32_t *>(arena + args.idx_scores_off) +
                size_t(tt) * args.idx_score_stride;
  else
    sc.keys_t = reinterpret_cast<uint32_t *>(arena + arena::kIdxScores) +
                size_t(tt) * kIdxInlineScoreBlocks;
  sc.seal_b = -1;
  sc.seal_bin_s = smem_u32(scratch + kScoreSealBinOff);
  sc.key_tagged = false;
  sc.key_tag = 0u;
}

// Pick one candidate block owned by this CTA. Only that block's coarse-bin increment
// is withheld until the CTA's terminal consumer barrier, turning the histogram population
// into the ScoreDone predicate. Tile ownership is t0 + n*kGrid; the candidate population is [nb,ne)
// for the valid input domain, with the two forced ranges handled as well for general force plans.
__device__ __forceinline__ int score_seal_block_range(int t0, int ntiles, int blocks_per_tile,
                                                      int lo, int hi) {
  if (lo >= hi)
    return -1;
  const int lo_tile = lo / blocks_per_tile;
  int m = lo_tile > t0 ? (lo_tile - t0 + kGrid - 1) / kGrid : 0;
  const int tile = t0 + m * kGrid;
  if (tile >= ntiles)
    return -1;
  const int b = max(lo, tile * blocks_per_tile);
  return b < min(hi, (tile + 1) * blocks_per_tile) ? b : -1;
}
__device__ __forceinline__ int score_seal_block(const ScoreCta &sc, int first_tile, int ntiles,
                                                int blocks_per_tile, int nblocks) {
  if (!sc.select_forced)
    return score_seal_block_range(first_tile, ntiles, blocks_per_tile, sc.nb, sc.ne);
  int b = score_seal_block_range(first_tile, ntiles, blocks_per_tile, 0, sc.nb);
  return b >= 0 ? b : score_seal_block_range(first_tile, ntiles, blocks_per_tile, sc.ne, nblocks);
}
// Q=1: sc.chist_s is per LANE (a live warp holds token 0 in lanes 0..15 and the dead token 1 in
// lanes 16..31), so the private-row bodies below are lane-guarded and every __syncwarp() stays
// unconditional (a warp barrier behind a divergent early return is undefined). The live lanes alone
// cover all 256 bins of their row (bin = 4*(lane&15) + 64 j).
__device__ __forceinline__ void score_clear_coarse_local(const ScoreCta &sc, int lane) {
  if (sc.chist_s != 0u) {
#pragma unroll 1
    for (int j = 0; j < 4; ++j) {
      const int bin = 4 * (lane & 15) + 64 * j;
      sts_128(sc.chist_s + uint32_t(bin) * 4u, make_uint4(0u, 0u, 0u, 0u));
    }
  }
  __syncwarp();
}
// The multi-wave image pairs warps w and w+4 on the same token rows.  Split the
// private-row clear across those two warps: the lower quad owns bins [0,128), the
// upper quad bins [128,256).  The first staged barrier publishes every zero before any shared
// RED.
__device__ __forceinline__ void score_clear_coarse_local_paired(const ScoreCta &sc, int lane,
                                                                int warp) {
  if (sc.chist_s != 0u) {
    const int j0 = (warp >> 2) * 2;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int bin = 4 * (lane & 15) + 64 * (j0 + j);
      sts_128(sc.chist_s + uint32_t(bin) * 4u, make_uint4(0u, 0u, 0u, 0u));
    }
  }
  __syncwarp();
}
__device__ __forceinline__ void score_flush_coarse_local(const ScoreCta &sc, int lane) {
  // The caller retires every paired-warp shared RED before the lower warp enters this merge.
  // Merge nonzero bins before the all-consumer terminal SCORE rendezvous.
  __syncwarp();
  if (sc.chist_s == 0u)
    return; // per-lane, after the warp-wide sync (no collective follows)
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
// The Q=1 private row has exactly 256 bins. After the caller retires every
// readout RED, let all 256 consumers flush one disjoint bin each. row is the
// runtime privatization predicate; it is zero for a short device-past call.
__device__ __forceinline__ void score_flush_coarse_wide(const ScoreCta &sc, uint32_t row, int lane,
                                                        int warp) {
  __syncwarp();
  if (row == 0u)
    return;
  const int bin = warp * 32 + lane;
  const uint32_t count = lds_u32(row + uint32_t(bin) * 4u);
  if (count != 0u)
    red_relaxed_gpu_add(sc.ghist + bin, count);
}
// Issue round r's GEMMs (single thread): per tile the two K64 block-scaled MMAs into the tile's 16
// D columns of D[r&1] (the first overwrites, the second accumulates), A = the tile buffer, B = the
// Q image, scales from the tile's SFA columns and the SFB columns; then ONE commit binds both
// tiles' MMAs to the round buffer's mma-done mbarrier, so every wait, ring release and WAR gate
// keeps its single-round meaning.
__device__ __forceinline__ void score_issue_tile(const ScoreCta &sc, uint32_t tmem, int q, int p) {
  const uint32_t buf_s = sc.tile_s(q, p);
  const uint32_t d = tmem + tmem_d_col(q, p), sfa = tmem + tmem_sfa_col(q, p);
#pragma unroll
  for (int s = 0; s < 2; ++s)
    umma_nvf4(d, smem_desc_k(buf_s + 2u * uint32_t(s) * kTileChunkStride, kTileChunkStride, 128u),
              smem_desc_k(sc.q_s + 2u * uint32_t(s) * kQImageLbo, kQImageLbo, 128u),
              sfa + 4u * uint32_t(s), tmem + kTmemSfbCol + 2u * uint32_t(s), s != 0);
}
__device__ __forceinline__ void score_issue_round(const ScoreCta &sc, uint32_t tmem, int r,
                                                  bool pair) {
  tcgen05_fence_after_sync();
  const int q = r & 1;
  score_issue_tile(sc, tmem, q, 0);
  if (pair)
    score_issue_tile(sc, tmem, q, 1);
  umma_commit(sc.bar_s + uint32_t(q) * 8u);
}

// ---- Key-major readout and publish ------------------------------------------------------------
// D rows are tile centroid rows and D columns the 16 index heads, so every consumer warp reads one
// 16-column TMEM load. The head maximum and the 4-row block maximum are taken on the raw dot
// products before scaling and rounding. Publish: membership tests, key transform, store target and
// RED targets with the CTA-private coarse row passed explicitly (every lane may be a block leader
// in the key-major readout, while sc.chist_s keeps the token-major clear/flush lane discipline).
// The caller guarantees b < nblocks; all stores/REDs stay ordered before the CTA's histogram-seal
// release by the consumer rendezvous.
__device__ __forceinline__ void score_count_fine_local(uint32_t *table, uint32_t bin) {
  // Zero is empty; tag = bin+1 covers all 65536 fine bins. At most 128
  // contributions reach this table, so atomic count additions cannot carry
  // into the immutable tag. A successful insertion includes its first count.
  const uint32_t tag = bin + 1u;
  uint32_t slot = (bin ^ (bin >> 8)) & 255u;
  for (;;) {
    const uint32_t old = atomicCAS(table + slot, 0u, (tag << 8) | 1u);
    if (old == 0u)
      return;
    if ((old >> 8) == tag) {
      atomicAdd(table + slot, 1u);
      return;
    }
    slot = (slot + 1u) & 255u;
  }
}
// Forced blocks carry the +inf sentinel and are excluded from the candidate histograms.
// If the plan ranks the forced set itself, publish its actual keys and histogram counts.
__device__ __forceinline__ void score_store_and_count(const ScoreCta &sc, uint32_t chist_pub,
                                                      float block_max, int b) {
  const bool forced = b < sc.nb || b >= sc.ne;
  const bool valid = b < (sc.p_t + kBlockTokens - 1) / kBlockTokens;
  const uint32_t key = block_score_key(block_max);
  const uint32_t kv = (forced && !sc.select_forced) ? 0xff800000u : key;
  if (sc.key_tagged) // one single-copy-atomic 8-byte {key, epoch} word per block and call
    asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" ::"l"(sc.keys_t + 2 * b),
                 "l"(uint64_t(kv) | (uint64_t(sc.key_tag) << 32))
                 : "memory");
  else
    sc.keys_t[b] = kv;
  if (valid && forced == bool(sc.select_forced)) {
    if (b == sc.seal_b) {
      sts_u32(sc.seal_bin_s, key >> 24); // terminal release adds this withheld count
    } else if (chist_pub != 0u) {
      // Match the complete shared address among this branch's active contributors.
      // The seal lane stays excluded; every contributor still updates its fine bin below.
      const uint32_t addr = chist_pub + (key >> 24) * 4u;
      const uint32_t contributors = __activemask();
      const uint32_t same_bin = __match_any_sync(contributors, addr);
      if ((int(threadIdx.x) & 31) == __ffs(same_bin) - 1)
        red_shared_add(addr, uint32_t(__popc(same_bin)));
    } else {
      red_relaxed_gpu_add(sc.ghist + (key >> 24), 1u); // pass-1 bins: key bits 31..24
    }
    if (sc.fine_local != nullptr)
      score_count_fine_local(sc.fine_local, key >> 16);
    else
      red_relaxed_gpu_add(sc.gfine + (key >> 16), 1u); // pass-2 bins: key bits 31..16
  }
}
// Key-major readout of round r's one or two tiles of kTK rows: warp half (warp>>2) owns tile
// t0/t1, quad (warp&3) owns centroid rows [32q, 32q+32) of that tile (its TMEM lane quarter; quads
// beyond a 32 / 64-row tile own no row), lane l owns row 32q+l. One 16-column load gives the lane
// its row's 16 head sums; dead rows (row >= nrows_data: the frontier block and the stale item tail)
// retain -INF. Each group of four adjacent lanes covers one block. Its leader publishes the key
// of the four-lane maximum. Warps 4..7 skip the unissued tile in lone-tail rounds.
template <int kTK>
__device__ __forceinline__ void score_readout_data(const ScoreCta &sc, uint32_t chist_pub,
                                                   uint32_t tmem, int r, int t0, int t1,
                                                   int nblocks, int lane, int warp) {
  static_assert(kTK % 32 == 0 && kTK <= kTileKeys, "whole 32-row lane quarters");
  const int t = (warp >> 2) ? t1 : t0;
  if (t >= 0 && (warp & 3) < kTK / 32) {
    const uint32_t taddr = tmem + ((uint32_t(warp & 3) * 32u) << 16) + tmem_d_col(r & 1, warp >> 2);
    float s[16];
    tmem_ld16(taddr, s);
    tmem_ld_wait();
    const int row = t * kTK + (warp & 3) * 32 + lane;
    float m = -INFINITY;
    if (row < sc.nrows_data) {
      // Head maximum with four dependency levels on the raw dot products.
#pragma unroll
      for (int step = 8; step > 0; step >>= 1) {
#pragma unroll
        for (int hh = 0; hh < step; ++hh)
          s[hh] = fmaxf(s[hh], s[hh + step]);
      }
      m = s[0];
    }
    m = fmaxf(m, __shfl_xor_sync(kFull, m, 1)); // the block's 4 centroid rows = 4 adjacent lanes
    m = fmaxf(m, __shfl_xor_sync(kFull, m, 2));
    if ((lane & 3) == 0) {
      const int b = row >> 2;
      if (b < nblocks)
        score_store_and_count(sc, chist_pub, m, b);
    }
  }
  tcgen05_fence_before_sync();
}
// Wait round r's mma-done mbarrier (acquire ordering for the TMEM reads that follow). Also the
// WAR gate of round r + 2 on the tile buffers, the SFA columns and the D buffer of round r.
__device__ __forceinline__ void score_readout_wait(const ScoreCta &sc, int r) {
  mbar_wait(sc.bar_s + uint32_t(r & 1) * 8u, uint32_t(r >> 1) & 1u);
  tcgen05_fence_after_sync();
}
// Wait round r's mma-done mbarrier and emit the block scores of its one or two tiles (t1 < 0 = lone
// tail tile).
template <int kTK>
__device__ __forceinline__ void score_readout_round(const ScoreCta &sc, uint32_t chist_pub,
                                                    uint32_t tmem, int r, int t0, int t1,
                                                    int nblocks, int lane, int warp) {
  score_readout_wait(sc, r);
  score_readout_data<kTK>(sc, chist_pub, tmem, r, t0, t1, nblocks, lane, warp);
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
  // The eight warp totals stay immutable until the caller's terminal barrier.
  // Each warp derives its own prefix, eliminating the warp-0 rewrite and its
  // CTA publication edge. This helper has one scan per compaction; the streaming
  // two-scan helper below deliberately retains its separate retirement barriers.
  const uint32_t ws = lane < kConsumerWarps ? wsum[lane] : 0u;
  total = __reduce_add_sync(kFull, ws);
  const uint32_t before = __reduce_add_sync(kFull, lane < warp ? ws : 0u);
  return before + incl - v;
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
// topk_select_bins8's selection given the lanes' inclusive prefix of lane_total (descending
// bins). Identical owner / rank / digit / population to topk_select_bins8 whenever 1 <= rank <= the
// row total (a single live lane yields that lane with before == 0, exactly the skipped-scan case).
__device__ __forceinline__ void topk_finish_bins8(const int (&v)[8], int lane_total, int inclusive,
                                                  int rank, int &out_digit, int &out_rank,
                                                  int &out_pop, int lane) {
  const int owner = __ffs(__ballot_sync(kFull, inclusive >= rank)) - 1;
  int r = rank - (inclusive - lane_total);
  const int upper4 = v[4] + v[5] + v[6] + v[7];
  const bool high4 = r <= upper4;
  r -= high4 ? 0 : upper4;
  const int c0 = high4 ? v[4] : v[0], c1 = high4 ? v[5] : v[1];
  const int c2 = high4 ? v[6] : v[2], c3 = high4 ? v[7] : v[3];
  const int upper2 = c2 + c3;
  const bool high2 = r <= upper2;
  r -= high2 ? 0 : upper2;
  const int c_lo = high2 ? c2 : c0, c_hi = high2 ? c3 : c1;
  const bool high1 = r <= c_hi;
  r -= high1 ? 0 : c_hi;
  const int digit = 8 * (31 - lane) + 4 * int(high4) + 2 * int(high2) + int(high1);
  const int pop = high1 ? c_hi : c_lo;
  out_digit = __shfl_sync(kFull, digit, owner);
  out_rank = __shfl_sync(kFull, r, owner);
  out_pop = __shfl_sync(kFull, pop, owner);
}
// Each lane owns eight adjacent bins, descending across lanes. SM103's 32-byte
// vector load reads the same 256 monotonic u32 words with one issue per lane.
// Elements may be observed independently: the completion proof uses only their
// nonnegative monotonic counts, never vector atomicity. Both histogram bases
// and each selected fine row are 1024-byte aligned.
__device__ __forceinline__ void topk_load_bins8(const uint32_t *g, int lane, int (&v)[8]) {
  const uint32_t *p = g + 8 * (31 - lane);
  asm volatile("ld.relaxed.gpu.global.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
               : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]),
                 "=r"(v[7])
               : "l"(p)
               : "memory");
}
// One lane-prefix scan locates the eight-bin interval containing the rank.
// A one-interval histogram needs only a ballot; otherwise the full scan is
// exact. A three-level local descent replaces the eight-bin serial walk.
// Only the three final results are shuffled; no shared state is introduced.
__device__ __forceinline__ void topk_select_bins8(const int (&v)[8], int lane_total, int rank,
                                                  int &out_digit, int &out_rank, int &out_pop,
                                                  int lane) {
  const uint32_t live = __ballot_sync(kFull, lane_total != 0);
  int owner = __ffs(live) - 1, before = 0;
  if ((live & (live - 1u)) != 0u) {
    int inclusive = lane_total;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int prev = __shfl_up_sync(kFull, inclusive, o);
      if (lane >= o)
        inclusive += prev;
    }
    owner = __ffs(__ballot_sync(kFull, inclusive >= rank)) - 1;
    before = inclusive - lane_total;
  }
  int r = rank - before;
  const int upper4 = v[4] + v[5] + v[6] + v[7];
  const bool high4 = r <= upper4;
  r -= high4 ? 0 : upper4;
  const int c0 = high4 ? v[4] : v[0], c1 = high4 ? v[5] : v[1];
  const int c2 = high4 ? v[6] : v[2], c3 = high4 ? v[7] : v[3];
  const int upper2 = c2 + c3;
  const bool high2 = r <= upper2;
  r -= high2 ? 0 : upper2;
  const int c_lo = high2 ? c2 : c0, c_hi = high2 ? c3 : c1;
  const bool high1 = r <= c_hi;
  r -= high1 ? 0 : c_hi;
  const int digit = 8 * (31 - lane) + 4 * int(high4) + 2 * int(high2) + int(high1);
  const int pop = high1 ? c_hi : c_lo;
  out_digit = __shfl_sync(kFull, digit, owner);
  out_rank = __shfl_sync(kFull, r, owner);
  out_pop = __shfl_sync(kFull, pop, owner);
}
// The completed shared histogram uses the same exact integer selection tree
// as the global histogram. Two aligned vector loads replace eight scalar
// loads; the selected bin population stays in registers through publication.
__device__ __forceinline__ void digit_select_warp(const int *hist, int rank, int &out_digit,
                                                  int &out_rank, int &out_pop, int lane) {
  const uint32_t base = smem_u32(hist) + uint32_t(31 - lane) * 32u;
  const uint4 lo = lds_128(base);
  const uint4 hi = lds_128(base + 16u);
  const int v[8] = {int(lo.x), int(lo.y), int(lo.z), int(lo.w),
                    int(hi.x), int(hi.y), int(hi.z), int(hi.w)};
  const int lane_total = ((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7]));
  topk_select_bins8(v, lane_total, rank, out_digit, out_rank, out_pop, lane);
}
__device__ __forceinline__ void digit_select_warp_coal(const uint32_t *__restrict__ g, int rank,
                                                       int &out_digit, int &out_rank, int &out_pop,
                                                       int lane) {
  int v[8];
  topk_load_bins8(g, lane, v);
  int lane_total = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j)
    lane_total += v[j];
  topk_select_bins8(v, lane_total, rank, out_digit, out_rank, out_pop, lane);
}

// Score->TopK handoff fused with radix pass 1. The coarse histogram is monotonic after
// its epoch clear. Every candidate-producing SCORE CTA withholds one count and publishes it with a
// release RED only after its terminal consumer barrier; therefore a cooperative snapshot whose
// population equals `expected` has observed every CTA seal. The acquire fence orders all
// lossless-key/fine-histogram writes, and the same snapshot is immediately used for digit selection
// (no redundant ScoreDone round trip).
__device__ __forceinline__ void digit_select_warp_coal_wait(const uint32_t *__restrict__ g,
                                                            int expected, int rank, int &out_digit,
                                                            int &out_rank, int &out_pop, int lane) {
  int v[8], total, lane_total;
  do {
    topk_load_bins8(g, lane, v);
    lane_total = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j)
      lane_total += v[j];
    // Poll only the full population; retain the successful lane fragments for
    // the descending lane-prefix selection after the acquire.
    total = __reduce_add_sync(kFull, lane_total);
  } while (total != expected);
  fence_acquire_gpu();
  topk_select_bins8(v, lane_total, rank, out_digit, out_rank, out_pop, lane);
}
// (tagged images, warp 0) seal poll that also loads, in the same round trip, the fine row of
// the previous snapshot's provisional coarse digit. Fine bins only grow from the acquired clear and
// a complete row d sums to the final coarse bin d (every counted key adds one to coarse[key >> 24]
// and one to fine[key >> 16]), so a row snapshot whose population equals the sealed pop1 of d1 IS
// the final row: d2 needs no dependent load. Otherwise the row is re-polled until its population is
// pop1. The coarse row is exact once its total is the population (atomic counts), whatever the
// seal's ordering.
__device__ __forceinline__ void digit_select2_warp_coal_wait(const uint32_t *__restrict__ g,
                                                             const uint32_t *__restrict__ fine,
                                                             int expected, int rank, int &d1,
                                                             int &r1, int &pop1, int &d2, int &r2,
                                                             int &pop2, int lane) {
  int v[8], f[8] = {0, 0, 0, 0, 0, 0, 0, 0}, total, lane_total, dload = -1;
  topk_load_bins8(g, lane, v);
  while (true) {
    lane_total = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j)
      lane_total += v[j];
    total = __reduce_add_sync(kFull, lane_total); // tight re-poll (no backoff)
    if (total == expected)
      break;
    int vn[8], dn = -1;
    topk_load_bins8(g, lane, vn); // next coarse snapshot in flight first
    if (total >= rank) {
      int rr, pp;
      topk_select_bins8(v, lane_total, rank, dn, rr, pp, lane);
    }
    if (dn >= 0)
      topk_load_bins8(fine + (uint32_t(dn) << 8), lane, f);
    dload = dn;
#pragma unroll
    for (int j = 0; j < 8; ++j)
      v[j] = vn[j];
  }
  // no acquire fence here. The seal is a relaxed RED, so this fence paired with no
  // release; every value consumed after the seal validates itself (coarse total == population, fine
  // row population == pop1, key tags == epoch) and the histogram clear was acquired before polling.
  int f_lane = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j)
    f_lane += f[j];
  // the coarse and the speculative fine lane scans run as two independent SHFL chains, then
  // the coarse selection (needed <= population) and, when the speculative row is the sealed d1 row
  // with population pop1 (r1 <= pop1), the fine selection finish on them: same
  // d1/r1/pop1/d2/r2/pop2.
  int inc_c = lane_total, inc_f = f_lane;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int pc = __shfl_up_sync(kFull, inc_c, o);
    const int pf = __shfl_up_sync(kFull, inc_f, o);
    if (lane >= o) {
      inc_c += pc;
      inc_f += pf;
    }
  }
  const int f_pop = __reduce_add_sync(kFull, f_lane);
  topk_finish_bins8(v, lane_total, inc_c, rank, d1, r1, pop1, lane);
  if (dload == d1 && f_pop == pop1) {
    topk_finish_bins8(f, f_lane, inc_f, r1, d2, r2, pop2, lane);
    return;
  }
  {
    // the seal is relaxed, so the reloaded row is re-polled until its population is pop1.
    do {
      topk_load_bins8(fine + (uint32_t(d1) << 8), lane, f);
      f_lane = 0;
#pragma unroll
      for (int j = 0; j < 8; ++j)
        f_lane += f[j];
    } while (__reduce_add_sync(kFull, f_lane) != pop1);
  }
  topk_select_bins8(f, f_lane, r1, d2, r2, pop2, lane);
}
// (tagged images, TopK warps 1..7) stage n keys of a tagged row (key k = 8-byte word {key,
// epoch} at src + 2k, written once per call by its SCORE owner) into the u32 shared row,
// concurrently with warp 0's seal poll. Every 16-byte pair is re-polled (tight, stale pairs only)
// until each live key's tag is the call epoch; only this call's single-copy-atomic key words are
// consumed. Keys >= n are never awaited (the odd tail slot may stage a stale word that no reader
// uses).
static_assert(kQ == 1 &&
                  arena::kIdxScores + size_t(kIdxInlineScoreBlocks) * 8u <= arena::kArenaBytes,
              "TK1: the tagged key row (8 B per block) fits the inline score region");
template <int kBatch>
__device__ __forceinline__ void topk_stage_tagged(const uint32_t *src, int n, uint32_t epoch,
                                                  uint32_t *dst, int i0, int stride) {
  const int vectors = (n + 1) >> 1;
  uint64_t lo[kBatch], hi[kBatch];
  uint32_t pend = 0u;
#pragma unroll
  for (int b = 0; b < kBatch; ++b) {
    const int i = i0 + b * stride;
    if (i < vectors) {
      coll::ld_rec_gpu(src + 4 * i, lo[b], hi[b]);
      pend |= 1u << b;
    }
  }
  while (pend != 0u) {
#pragma unroll
    for (int b = 0; b < kBatch; ++b) {
      if (pend & (1u << b)) {
        const int i = i0 + b * stride;
        if (uint32_t(lo[b] >> 32) == epoch && (2 * i + 1 >= n || uint32_t(hi[b] >> 32) == epoch)) {
          *reinterpret_cast<uint2 *>(dst + 2 * i) = make_uint2(uint32_t(lo[b]), uint32_t(hi[b]));
          pend &= ~(1u << b);
        } else {
          coll::ld_rec_gpu(src + 4 * i, lo[b], hi[b]);
        }
      }
    }
  }
#pragma unroll 1
  for (int i = i0 + kBatch * stride; i < vectors; i += stride) { // beyond the static bound: serial
    uint64_t l, h;
    do
      coll::ld_rec_gpu(src + 4 * i, l, h);
    while (uint32_t(l >> 32) != epoch || (2 * i + 1 < n && uint32_t(h >> 32) != epoch));
    *reinterpret_cast<uint2 *>(dst + 2 * i) = make_uint2(uint32_t(l), uint32_t(h));
  }
}
// row-sized stager batches (vectors per stager lane): the smallest unrolled in-flight batch
// that still covers the row (or quarter) in one pass; the full bound is kept for larger rows.
constexpr int kStageSmallBatch = 3;
constexpr int kStageMidBatch = 7;
static_assert(kStageSmallBatch < kStageMidBatch &&
                  kStageMidBatch < (kMaxBlocks / kTopkSplit) / 2 / (kConsumerThreads - 32) + 1 &&
                  kStageMidBatch < kTopkSplitMinC / 2 / (kConsumerThreads - 32) + 1,
              "row-sized stager batches are strictly smaller than the full bounds");

// TopK takes keys above the radix threshold, then the smallest block ids tied at it.
// The coarse and fine histograms and the staged rows all use block_score_key.

// Digit histogram of the radix members i in [0, n) whose key bits above the digit equal `prefix`
// (no filter when shift == 24): hist[d] = |{i : member, key >> (shift + 8) == prefix, (key >>
// shift) & 255 == d}|. `row` is the encoded score row (shared stage or the global private image).
// Plain shared atomics into the 8 per-warp planes; ends with hist[256] reduced and visible to
// every consumer.
__device__ __forceinline__ void topk_digit_hist(const uint32_t *row, int n, const ForcePlan &fp,
                                                int shift, uint32_t prefix, int *hist, int *whist,
                                                int tid, int lane, int warp, bool direct = false) {
  // A completed prefix population <= 128 bounds direct-counter contention.
  // Count directly into the final histogram; larger prefixes retain the
  // warp-private planes. Both branches count the identical lossless keys.
  if (direct)
    hist[tid] = 0;
  else {
#pragma unroll
    for (int i = tid; i < kConsumerWarps * 256; i += kConsumerThreads)
      whist[i] = 0;
  }
  consumer_sync();
  int *wh = direct ? hist : whist + warp * 256;
  const bool filter = shift < 24;
  if (n >= 4 * kConsumerThreads) {
    const int nvec = n >> 2;
    uint4 vnext = tid < nvec ? reinterpret_cast<const uint4 *>(row)[tid]
                             : make_uint4(0u, 0u, 0u, 0u); // one-ahead staged-key load
#pragma unroll 1
    for (int vi = tid; vi < nvec; vi += kConsumerThreads) {
      const uint4 key = vnext;
      if (vi + kConsumerThreads < nvec)
        vnext = reinterpret_cast<const uint4 *>(row)[vi + kConsumerThreads];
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
  if (!direct) {
    int total = 0;
#pragma unroll
    for (int w = 0; w < kConsumerWarps; ++w)
      total += whist[w * 256 + tid];
    hist[tid] = total;
    consumer_sync();
  }
}
template <bool kGB = false>
// Quarter-local variant used by the split long-row path.  `row[0..n)` is the staged slice for
// global ids [base_id, base_id+n); forced membership therefore uses the global id while score loads
// stay quarter-local.
__device__ __forceinline__ void
topk_digit_hist_slice(const uint32_t *row, int base_id, int n, const ForcePlan &fp, int shift,
                      uint32_t prefix, int *hist, int *whist, int tid, int lane, int warp,
                      bool direct, int *gb = nullptr) {
  if (direct)
    hist[tid] = 0;
  else {
#pragma unroll
    for (int i = tid; i < kConsumerWarps * 256; i += kConsumerThreads)
      whist[i] = 0;
  }
  if constexpr (kGB) {
    if (tid == 0) {
      gb[0] = 0;
      gb[1] = 0;
    }
  }
  consumer_sync();
  int *wh = direct ? hist : whist + warp * 256;
  int g_cnt = 0, b_cnt = 0;
  if (n >= 4 * kConsumerThreads) {
    const int nvec = n >> 2;
    uint4 vnext = tid < nvec ? reinterpret_cast<const uint4 *>(row)[tid]
                             : make_uint4(0u, 0u, 0u, 0u); // one-ahead staged-key load
#pragma unroll 1
    for (int vi = tid; vi < nvec; vi += kConsumerThreads) {
      const uint4 key = vnext;
      if (vi + kConsumerThreads < nvec)
        vnext = reinterpret_cast<const uint4 *>(row)[vi + kConsumerThreads];
      const uint32_t value[4] = {key.x, key.y, key.z, key.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int i = 4 * vi + j;
        const int gi = base_id + i;
        if (radix_member(gi, fp)) {
          const uint32_t k = value[j];
          if ((k >> (shift + 8)) == prefix) {
            atomicAdd(wh + int((k >> shift) & 255u), 1);
            ++b_cnt;
          } else if ((k >> (shift + 8)) > prefix) {
            ++g_cnt;
          }
        }
      }
    }
    for (int i = (nvec << 2) + tid; i < n; i += kConsumerThreads) {
      const int gi = base_id + i;
      if (radix_member(gi, fp)) {
        const uint32_t k = row[i];
        if ((k >> (shift + 8)) == prefix) {
          atomicAdd(wh + int((k >> shift) & 255u), 1);
          ++b_cnt;
        } else if ((k >> (shift + 8)) > prefix) {
          ++g_cnt;
        }
      }
    }
  } else {
#pragma unroll 1
    for (int base = warp * 32; base < n; base += kConsumerWarps * 32) {
      const int i = base + lane;
      const int gi = base_id + i;
      if (i < n && radix_member(gi, fp)) {
        const uint32_t k = row[i];
        if ((k >> (shift + 8)) == prefix) {
          atomicAdd(wh + int((k >> shift) & 255u), 1);
          ++b_cnt;
        } else if ((k >> (shift + 8)) > prefix) {
          ++g_cnt;
        }
      }
    }
  }
  if constexpr (kGB) {
    g_cnt = __reduce_add_sync(kFull, g_cnt);
    b_cnt = __reduce_add_sync(kFull, b_cnt);
    if (lane == 0) {
      if (g_cnt != 0)
        atomicAdd(gb, g_cnt);
      if (b_cnt != 0)
        atomicAdd(gb + 1, b_cnt);
    }
  }
  consumer_sync();
  if (!direct) {
    int total = 0;
#pragma unroll
    for (int w = 0; w < kConsumerWarps; ++w)
      total += whist[w * 256 + tid];
    hist[tid] = total;
    consumer_sync();
  }
}
// Warp 0 selects the digit of hist[] at which the descending cumulative count reaches `rank` and
// extends the threshold prefix by it: misc[0] = (misc[0] << 8) | digit, misc[1] = shift, misc[2] =
// rank inside the digit, misc[3] = the digit's population. Every consumer thread calls it; ends
// with a consumer barrier.
__device__ __forceinline__ void topk_select_digit(const int *hist, int rank, int shift, int *misc,
                                                  int lane, int warp) {
  if (warp == 0) {
    int d, r, pop;
    digit_select_warp(hist, rank, d, r, pop, lane);
    if (lane == 0) {
      misc[0] = (misc[0] << 8) | d;
      misc[1] = shift;
      misc[2] = r;
      misc[3] = pop;
    }
  }
  consumer_sync();
}
template <bool kGB = false>
// Exact endpoint shortcut inside an already selected radix prefix. Each warp scans a
// disjoint strided subset of the lossless key row, reduces its extremum and multiplicity, then warp
// 0 reduces the eight pairs. hist[0..15] is dead scratch after the preceding digit-selection
// barrier. The complete key becomes the threshold (shift 0); complementing the lossless key gives
// an exact minimum without FP arithmetic.
__device__ __forceinline__ void
topk_prefix_extreme(const uint32_t *row, int base_id, int n, const ForcePlan &fp, uint32_t prefix,
                    int shift, bool largest, int *hist, uint32_t &key, uint32_t &count, int tid,
                    int lane, int warp, uint32_t *gcount = nullptr, uint32_t *bcount = nullptr) {
  uint32_t value = 0u, multiplicity = 0u, g_cnt = 0u, b_cnt = 0u;
  uint32_t rnext = tid < n ? row[tid] : 0u; // one-ahead staged-key load
#pragma unroll 1
  for (int i = tid; i < n; i += kConsumerThreads) {
    const uint32_t rcur = rnext;
    if (i + kConsumerThreads < n)
      rnext = row[i + kConsumerThreads];
    if (radix_member(base_id + i, fp)) {
      const uint32_t raw = rcur;
      if ((raw >> shift) == prefix) {
        ++b_cnt;
        const uint32_t k = largest ? raw : ~raw;
        if (k > value) {
          value = k;
          multiplicity = 1u;
        } else if (k == value)
          ++multiplicity;
      } else if ((raw >> shift) > prefix) {
        ++g_cnt;
      }
    }
  }
  const uint32_t warp_key = __reduce_max_sync(kFull, value);
  const uint32_t warp_count = __reduce_add_sync(kFull, value == warp_key ? multiplicity : 0u);
  if constexpr (kGB) {
    g_cnt = __reduce_add_sync(kFull, g_cnt);
    b_cnt = __reduce_add_sync(kFull, b_cnt);
  }
  if (lane == 0) {
    hist[2 * warp] = int(warp_key);
    hist[2 * warp + 1] = int(warp_count);
    if constexpr (kGB) {
      hist[16 + 2 * warp] = int(g_cnt);
      hist[17 + 2 * warp] = int(b_cnt);
    }
  }
  consumer_sync(); // retire every key-row scan and publish all eight maximum/count pairs
  if (warp == 0) {
    const uint32_t v = lane < kConsumerWarps ? uint32_t(hist[2 * lane]) : 0u;
    const uint32_t c = lane < kConsumerWarps ? uint32_t(hist[2 * lane + 1]) : 0u;
    const uint32_t winner = __reduce_max_sync(kFull, v);
    count = __reduce_add_sync(kFull, v == winner ? c : 0u);
    key = largest ? winner : ~winner;
    if constexpr (kGB) {
      *gcount =
          __reduce_add_sync(kFull, lane < kConsumerWarps ? uint32_t(hist[16 + 2 * lane]) : 0u);
      *bcount =
          __reduce_add_sync(kFull, lane < kConsumerWarps ? uint32_t(hist[17 + 2 * lane]) : 0u);
    }
  }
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
    if (misc[2] == 1 || misc[2] + 1 == misc[3]) {
      const bool largest = misc[2] == 1;
      uint32_t key = 0u, count = 0u;
      topk_prefix_extreme(row, 0, n, fp, uint32_t(misc[0]), misc[1], largest, hist, key, count, tid,
                          lane, warp);
      if (tid == 0) {
        misc[0] = int(key);
        misc[1] = 0;
        misc[2] = largest ? 1 : int(count) - 1;
        misc[3] = int(count);
      }
      consumer_sync(); // retire warp-0 pair reads and publish the complete threshold to compaction
      break;
    }
    topk_digit_hist(row, n, fp, shift, uint32_t(misc[0]), hist, whist, tid, lane, warp,
                    misc[3] > 0 && misc[3] <= 128);
    topk_select_digit(hist, misc[2], shift, misc, lane, warp);
  }
}
constexpr int kQhG = 1024, kQhB = 1028, kQhGPost = 1032, kQhBPost = 1036;
// Fully distributed exchange of four slice-local histograms. Threads 0..85 publish three bins per
// record before any poll, filling all three payload words of the atomic B128 transport. The final
// record contains bin 255 and two zero words. Each record owner then adds the corresponding three
// peer payloads. The payload is self-contained. The call epoch is unique per launch.
__device__ __forceinline__ void topk_hist_exchange(uint8_t *arena, int t, int qq, int pass,
                                                   uint32_t epoch, int *hist, int *misc, int tid,
                                                   int *qh = nullptr) {
  uint32_t tag = epoch;
  uint8_t *base =
      arena + kTopkXchgOff + size_t(pass) * kTopkXchgPassBytes + size_t(t) * kTopkXchgTokBytes;
  constexpr int kRecords = (256 + 2) / 3;
  static_assert(3 * (kRecords - 1) == 255, "the last exchange record holds bin 255 only");
  const int bin = 3 * tid;
  if (tid < kRecords) {
    const bool gb_rec = qh != nullptr && tid == kRecords - 1;
    coll::st_rec_gpu(base + size_t(qq) * kTopkXchgQBytes + size_t(tid) * 16, uint32_t(hist[bin]),
                     bin + 1 < 256 ? uint32_t(hist[bin + 1]) : (gb_rec ? uint32_t(misc[5]) : 0u),
                     bin + 2 < 256 ? uint32_t(hist[bin + 2]) : (gb_rec ? uint32_t(misc[6]) : 0u),
                     tag);
    if (qh != nullptr) {
      int *own = qh + qq * 256;
      own[bin] = hist[bin];
      if (bin + 1 < 256)
        own[bin + 1] = hist[bin + 1];
      if (bin + 2 < 256)
        own[bin + 2] = hist[bin + 2];
      if (gb_rec) {
        qh[kQhG + qq] = misc[5];
        qh[kQhB + qq] = misc[6];
      }
    }
  }
  // No barrier separates the record store from the polls: thread tid < 86 reads
  // and writes only its own bins 3tid..3tid+2 (and, for tid 85, its own quarter's / the other
  // quarters' disjoint kQhG / kQhB words) in both phases, and the posted record stores wait on
  // nothing.
  if (tid < kRecords) {
    const int rec = tid;
    const uint8_t *addr[kTopkSplit - 1];
    uint64_t lo[kTopkSplit - 1], hi[kTopkSplit - 1];
    uint32_t pending = 0u;
#pragma unroll
    for (int j = 0; j < kTopkSplit - 1; ++j) {
      const int q = (qq + j + 1) & (kTopkSplit - 1);
      addr[j] = base + size_t(q) * kTopkXchgQBytes + size_t(rec) * 16;
      coll::ld_rec_gpu(addr[j], lo[j], hi[j]);
      pending |= uint32_t(uint32_t(hi[j] >> 32) != tag) << j;
    }
    while (pending) {
#pragma unroll
      for (int j = 0; j < kTopkSplit - 1; ++j)
        if ((pending >> j) & 1u)
          coll::ld_rec_gpu(addr[j], lo[j], hi[j]);
      uint32_t still = 0u;
#pragma unroll
      for (int j = 0; j < kTopkSplit - 1; ++j)
        if (((pending >> j) & 1u) && uint32_t(hi[j] >> 32) != tag)
          still |= 1u << j;
      pending = still;
    }
    int sum0 = hist[bin];
    int sum1 = bin + 1 < 256 ? hist[bin + 1] : 0;
    int sum2 = bin + 2 < 256 ? hist[bin + 2] : 0;
#pragma unroll
    for (int j = 0; j < kTopkSplit - 1; ++j) {
      sum0 += int(uint32_t(lo[j]));
      sum1 += int(uint32_t(lo[j] >> 32));
      sum2 += int(uint32_t(hi[j]));
    }
    if (qh != nullptr) {
#pragma unroll
      for (int j = 0; j < kTopkSplit - 1; ++j) {
        const int q = (qq + j + 1) & (kTopkSplit - 1);
        int *qb = qh + q * 256;
        qb[bin] = int(uint32_t(lo[j]));
        if (bin + 1 < 256)
          qb[bin + 1] = int(uint32_t(lo[j] >> 32));
        else
          qh[kQhG + q] = int(uint32_t(lo[j] >> 32));
        if (bin + 2 < 256)
          qb[bin + 2] = int(uint32_t(hi[j]));
        else
          qh[kQhB + q] = int(uint32_t(hi[j]));
      }
    }
    hist[bin] = sum0;
    if (bin + 1 < 256)
      hist[bin + 1] = sum1;
    if (bin + 2 < 256)
      hist[bin + 2] = sum2;
  }
  consumer_sync();
}
// A prefix endpoint needs only one exact extremum and its multiplicity per quarter.
// Reuse record zero in the current pass plane; all quarters choose the same path.
__device__ __forceinline__ void
topk_endpoint_quarter(const uint32_t *row, int q0, int qn, const ForcePlan &fp, uint8_t *arena,
                      int t, int qq, int pass, uint32_t epoch, int *hist, int *misc, int tid,
                      int lane, int warp, int *qh = nullptr) {
  const bool largest = misc[2] == 1;
  uint32_t key = 0u, count = 0u, g_own = 0u, b_own = 0u;
  topk_prefix_extreme<true>(row, q0, qn, fp, uint32_t(misc[0]), misc[1], largest, hist, key, count,
                            tid, lane, warp, &g_own, &b_own);
  if (warp == 0) {
    const uint32_t tag = epoch;
    uint8_t *base =
        arena + kTopkXchgOff + size_t(pass) * kTopkXchgPassBytes + size_t(t) * kTopkXchgTokBytes;
    const uint32_t gb_own = (g_own | (b_own << 16));
    if (lane == 0)
      coll::st_rec_gpu(base + size_t(qq) * kTopkXchgQBytes, key, count, gb_own, tag);
    __syncwarp(); // the complete local record is issued before this warp polls
    uint32_t v = 0u, c = 0u, gbw = 0u;
    if (lane == 0) {
      v = largest ? key : ~key;
      c = count;
      gbw = gb_own;
    }
    if (lane > 0 && lane < kTopkSplit) {
      const int peer = (qq + lane) & (kTopkSplit - 1);
      const uint8_t *addr = base + size_t(peer) * kTopkXchgQBytes;
      uint64_t lo, hi;
      coll::ld_rec_gpu(addr, lo, hi);
      while (uint32_t(hi >> 32) != tag)
        coll::ld_rec_gpu(addr, lo, hi);
      const uint32_t other = uint32_t(lo);
      v = largest ? other : ~other;
      c = uint32_t(lo >> 32);
      gbw = uint32_t(hi);
    }
    const uint32_t winner = __reduce_max_sync(kFull, v);
    const uint32_t multiplicity = __reduce_add_sync(kFull, v == winner ? c : 0u);
    if (qh != nullptr && lane < kTopkSplit) {
      const int q = (qq + lane) & (kTopkSplit - 1);
      const uint32_t e = v == winner ? c : 0u;
      const uint32_t gpre = gbw & 0xffffu, bpre = gbw >> 16;
      qh[kQhGPost + q] = int(largest ? gpre : gpre + bpre - e);
      qh[kQhBPost + q] = int(e);
    }
    if (lane == 0) {
      misc[0] = int(largest ? winner : ~winner);
      misc[1] = 0;
      misc[2] = largest ? 1 : int(multiplicity) - 1;
      misc[3] = int(multiplicity);
      misc[4] = qh != nullptr ? 1 : 0;
    }
  }
  consumer_sync(); // retire extremum scratch readers and publish the exact threshold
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
    if (misc[2] == 1 || misc[2] + 1 == misc[3]) {
      topk_endpoint_quarter(row, q0, qn, fp, arena, t, qq, pass, epoch, hist, misc, tid, lane, warp,
                            whist);
      break;
    }
    const int shift = 8 - 8 * pass;
    topk_digit_hist_slice<true>(row, q0, qn, fp, shift, uint32_t(misc[0]), hist, whist, tid, lane,
                                warp, misc[3] > 0 && misc[3] <= 128, misc + 5);
    topk_hist_exchange(arena, t, qq, pass, epoch, hist, misc, tid, whist);
    topk_select_digit(hist, misc[2], shift, misc, lane, warp);
    if (warp < kTopkSplit) {
      const int d = misc[0] & 255;
      const int *hq = whist + warp * 256;
      int above = 0;
      // lane-interleaved bins (x = lane + 32k: one shared wavefront per load instead of the
      // 8-way conflict of x = 8 lane + k); integer sum, so the same total.
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int x = lane + 32 * k;
        above += x > d ? hq[x] : 0;
      }
      above = __reduce_add_sync(kFull, above);
      if (lane == 0) {
        whist[kQhGPost + warp] = whist[kQhG + warp] + above;
        whist[kQhBPost + warp] = hq[d];
      }
    }
    if (tid == 0)
      misc[4] = 1;
    consumer_sync();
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
    if (warp == 0) {
      int d, r, pop;
      digit_select_warp_coal_wait(ghist, radix_population(count, fp), needed, d, r, pop, lane);
      if (lane == 0) {
        misc[0] = d;
        misc[1] = 24;
        misc[2] = r;
        misc[3] = pop;
      }
    }
    consumer_sync(); // every key/fine write acquired by the seal scan before direct global row
                     // reads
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
template <bool kTagKeys = false>
__device__ __forceinline__ void topk_select(const MegaArgs &args, uint8_t *arena, int cta,
                                            const uint32_t *__restrict__ scores_t, int t, int count,
                                            int fb, int fe, uint8_t *scratch, int tid, int lane,
                                            int warp, uint32_t epoch = 0u) {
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
  if (tid == 0) {
    misc[0] = 0;
    misc[1] = 16;
    misc[2] = needed;
    misc[3] = 0;
  }
  if constexpr (kTagKeys) {
    // warp 0 polls the seal (+ speculative fine row) while warps 1..7 stage the tagged keys;
    // barrier 9 only orders the stagers' shared writes after warp 0's SCORE seal-bin read.
    if (warp == 0) {
      asm volatile("bar.arrive 9, %0;" ::"n"(kConsumerThreads) : "memory");
      if (needed > 0) {
        int d1, r1, pop1, d2, r2, pop2;
        digit_select2_warp_coal_wait(
            ghist,
            reinterpret_cast<const uint32_t *>(arena + arena::kIdxFineHist) + size_t(t) * 65536,
            radix_population(count, fp), needed, d1, r1, pop1, d2, r2, pop2, lane);
        if (lane == 0) {
          misc[0] = (d1 << 8) | d2;
          misc[1] = 16;
          misc[2] = r2;
          misc[3] = pop2;
        }
      }
    } else {
      named_sync(9, kConsumerThreads);
      if (needed > 0) {
        // size the unrolled in-flight batch to this row (cold once-per-call code: the
        // executed staging body shrinks with the row; the bound still covers every vector).
        uint32_t *const kdst = reinterpret_cast<uint32_t *>(scratch + kKeysOff);
        if (((count + 1) >> 1) <= kStageSmallBatch * (kConsumerThreads - 32))
          topk_stage_tagged<kStageSmallBatch>(scores_t, count, epoch, kdst, tid - 32,
                                              kConsumerThreads - 32);
        else
          topk_stage_tagged<kTopkSplitMinC / 2 / (kConsumerThreads - 32) + 1>(
              scores_t, count, epoch, kdst, tid - 32, kConsumerThreads - 32);
      }
    }
    consumer_sync();
  } else {
    // ---- passes 1/2: the pass-1 snapshot is also the ScoreDone acquire ------------------------
    // Every candidate-producing CTA withheld one coarse count until its terminal release RED. A
    // histogram population equal to the exact radix population therefore proves that all keys and
    // fine bins are visible. Use that successful snapshot for pass 1 and publish its acquire
    // through the consumer barrier. Warps 1..7 cooperatively stage the small key row through the
    // generic proxy while warp 0 selects pass 2. Each lane owns disjoint aligned uint4s; the
    // terminal barrier retires every copy.
    if (warp == 0 && needed > 0) {
      int d1, r1, pop1;
      digit_select_warp_coal_wait(ghist, radix_population(count, fp), needed, d1, r1, pop1, lane);
      if (lane == 0) {
        misc[0] = d1;
        misc[1] = 24;
        misc[2] = r1;
        misc[3] = pop1;
      }
    }
    consumer_sync(); // pass-1 acquire covers every generic key-row load below
    if (warp != 0 && needed > 0) {
      const uint4 *src4 = reinterpret_cast<const uint4 *>(scores_t);
      uint4 *dst4 = reinterpret_cast<uint4 *>(scratch + kKeysOff);
      const int vectors = (count + 3) >> 2;
      constexpr int kStageLanes = kConsumerThreads - 32;
      constexpr int kStageBatch = (kTopkSplitMinC / 4 + kStageLanes - 1) / kStageLanes;
      uint4 stage[kStageBatch];
#pragma unroll
      for (int k = 0; k < kStageBatch; ++k) {
        const int i = tid - 32 + k * kStageLanes;
        if (i < vectors)
          stage[k] = src4[i];
      }
#pragma unroll
      for (int k = 0; k < kStageBatch; ++k) {
        const int i = tid - 32 + k * kStageLanes;
        if (i < vectors)
          dst4[i] = stage[k];
      }
#pragma unroll 1
      for (int i = tid - 32 + kStageBatch * kStageLanes; i < vectors; i += kStageLanes)
        dst4[i] = src4[i];
    }
    if (warp == 0 && needed > 0) {
      const int d1 = misc[0], r1 = misc[2];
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
    }
    consumer_sync(); // staged row + misc control words visible to every consumer thread
  }
  if (needed > 0)
    topk_refine(row, count, fp, hist, whist, misc, tid, lane, warp);
  const uint32_t thr = uint32_t(misc[0]);
  const int shift = misc[1];
  const int equal_needed = max(misc[2], 0);
  const bool take_all_equal = equal_needed >= misc[3];
  // Stable ascending compaction: each thread owns one contiguous <=64-id segment, so one packed
  // block prefix scan orders every selected id. `equal` contributes only its first equal_needed ids
  // (smaller-id representative).
  const int items = (count + kConsumerThreads - 1) / kConsumerThreads;
  const int i0 = tid * items;
  const int nitem = max(0, min(items, count - i0));
  uint32_t sure0 = 0u, sure1 = 0u, eq0 = 0u, eq1 = 0u;
  // the rolled scan loads each staged key one trip ahead (indices < count are staged
  // shared words; a never-classified word is read but unused), so no trip waits on its own LDS.
  uint32_t knext = nitem > 0 ? row[i0] : 0u;
#pragma unroll 1
  for (int j = 0; j < nitem; ++j) {
    const int i = i0 + j;
    const uint32_t key = knext;
    if (j + 1 < nitem)
      knext = row[i + 1];
    const bool forced = forced_id(i, fp);
    bool sure = !fp.select_forced && forced;
    bool eq = false;
    if (radix_member(i, fp) && needed > 0)
      topk_classify(key, thr, shift, sure, eq);
    const uint32_t bit = 1u << (j & 31);
    if (j < 32) {
      if (sure)
        sure0 |= bit;
      if (eq)
        eq0 |= bit;
    } else {
      if (sure)
        sure1 |= bit;
      if (eq)
        eq1 |= bit;
    }
  }
  const uint32_t packed =
      (uint32_t(__popc(sure0) + __popc(sure1)) << 16) | uint32_t(__popc(eq0) + __popc(eq1));
  uint32_t total;
  const uint32_t pre = block_excl_sum(packed, total, wsum, lane, warp);
  int sb = int(pre >> 16), eb = int(pre & 0xffffu);
#pragma unroll 1
  for (uint32_t m = sure0 | eq0; m; m &= m - 1u) {
    const int j = __ffs(m) - 1;
    const bool sure = (sure0 >> j) & 1u;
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
#pragma unroll 1
  for (uint32_t m = sure1 | eq1; m; m &= m - 1u) {
    const int j = __ffs(m) - 1;
    const bool sure = (sure1 >> j) & 1u;
    int slot = -1;
    if (sure)
      slot = sb + (take_all_equal ? eb : min(eb, equal_needed));
    else if (take_all_equal || eb < equal_needed)
      slot = sb + eb;
    if (slot >= 0 && slot < kTopK)
      ids[slot] = i0 + 32 + j;
    sb += sure ? 1 : 0;
    eb += sure ? 0 : 1;
  }
  consumer_sync();
}

// Split form for long candidate rows: this CTA owns global candidate ids [q0, q1) of token t
// (quarter qq of kTopkSplit). Threshold selection reads the same SCORE-built histograms as the
// single-CTA form and, for the refinement passes, four quarter-local lossless-key slices. Every
// quarter publishes triplet partial-bin records and sums the other three quarters in parallel, so
// all derive the identical threshold prefix, equal_needed and total-equal count without
// staging/scanning the complete row four times. Compaction then runs over the local slice, with
// selected ids stored directly into their global arena slots. A 16 B epoch-tagged record per
// quarter carries its (sure, equal) candidate counts, turning local prefix sums into global slot
// bases; because quarters partition the ids in ascending order, the global stable-ascending
// compaction and the smaller-id equal-tie representative are preserved exactly. The last-arriving
// quarter (release/acquire on kCntTopkQ + t) publishes the LL records and the length.
template <bool kTagKeys = false>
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
  int *ids_m = reinterpret_cast<int *>(scratch + kIdsOff);
  const uint32_t *ghist = reinterpret_cast<const uint32_t *>(arena + kHistArenaOff) + t * 256;
  const ForcePlan fp = force_plan(count, fb, fe);
  const int needed = fp.rank;
  const int qn = q1 - q0;
  if (tid == 0) {
    misc[0] = 0;
    misc[1] = 16;
    misc[2] = needed;
    misc[3] = 0;
    misc[4] = 0;
  }
  if constexpr (kTagKeys) {
    // as topk_select -- seal poll (+ speculative fine row) on warp 0, this quarter's tagged
    // keys [q0, q1) staged concurrently by warps 1..7 (q0 is a multiple of 8: 64-byte aligned
    // source).
    if (warp == 0) {
      asm volatile("bar.arrive 9, %0;" ::"n"(kConsumerThreads) : "memory");
      if (needed > 0) {
        int d1, r1, pop1, d2, r2, pop2;
        digit_select2_warp_coal_wait(
            ghist,
            reinterpret_cast<const uint32_t *>(arena + arena::kIdxFineHist) + size_t(t) * 65536,
            radix_population(count, fp), needed, d1, r1, pop1, d2, r2, pop2, lane);
        if (lane == 0) {
          misc[0] = (d1 << 8) | d2;
          misc[1] = 16;
          misc[2] = r2;
          misc[3] = pop2;
        }
      }
    } else {
      named_sync(9, kConsumerThreads);
      if (needed > 0) {
        // as topk_select -- the smallest unrolled batch that keeps this quarter's vectors in
        // flight (3, 7, or the full bound).
        uint32_t *const kdst = reinterpret_cast<uint32_t *>(scratch + kKeysOff);
        const int qvec = (qn + 1) >> 1;
        if (qvec <= kStageSmallBatch * (kConsumerThreads - 32))
          topk_stage_tagged<kStageSmallBatch>(scores_t + 2 * q0, qn, epoch, kdst, tid - 32,
                                              kConsumerThreads - 32);
        else if (qvec <= kStageMidBatch * (kConsumerThreads - 32))
          topk_stage_tagged<kStageMidBatch>(scores_t + 2 * q0, qn, epoch, kdst, tid - 32,
                                            kConsumerThreads - 32);
        else
          topk_stage_tagged<(kMaxBlocks / kTopkSplit) / 2 / (kConsumerThreads - 32) + 1>(
              scores_t + 2 * q0, qn, epoch, kdst, tid - 32, kConsumerThreads - 32);
      }
    }
    consumer_sync();
    if (needed > 0)
      topk_refine_quarter(row, q0, qn, fp, arena, t, qq, epoch, hist, whist, misc, tid, lane, warp);
  } else {
    // Every quarter observes the same sealed pass-1 population. The acquire barrier precedes this
    // quarter's generic key-slice read; seven loader warps overlap pass 2 exactly as in the short
    // path.
    if (warp == 0 && needed > 0) {
      int d1, r1, pop1;
      digit_select_warp_coal_wait(ghist, radix_population(count, fp), needed, d1, r1, pop1, lane);
      if (lane == 0) {
        misc[0] = d1;
        misc[1] = 24;
        misc[2] = r1;
        misc[3] = pop1;
      }
    }
    consumer_sync();
    if (warp != 0 && needed > 0) {
      const uint4 *src4 = reinterpret_cast<const uint4 *>(scores_t + q0);
      uint4 *dst4 = reinterpret_cast<uint4 *>(scratch + kKeysOff);
      const int vectors = (qn + 3) >> 2;
      static_assert(kMaxBlocks % (8 * kTopkSplit) == 0, "quarter stage bound is exact");
      constexpr int kLoadThreads = kConsumerThreads - 32;
      constexpr int kMaxVectors = (kMaxBlocks / kTopkSplit + 3) / 4;
      constexpr int kBatches = (kMaxVectors + kLoadThreads - 1) / kLoadThreads;
      uint4 fragments[kBatches];
#pragma unroll
      for (int b = 0; b < kBatches; ++b) {
        const int i = tid - 32 + b * kLoadThreads;
        if (i < vectors)
          fragments[b] = src4[i];
      }
#pragma unroll
      for (int b = 0; b < kBatches; ++b) {
        const int i = tid - 32 + b * kLoadThreads;
        if (i < vectors)
          dst4[i] = fragments[b];
      }
    }
    if (warp == 0 && needed > 0) {
      const int d1 = misc[0], r1 = misc[2];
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
    }
    consumer_sync(); // staged key slice + misc control words visible to every consumer thread
    if (needed > 0)
      topk_refine_quarter(row, q0, qn, fp, arena, t, qq, epoch, hist, whist, misc, tid, lane, warp);
  }
  const uint32_t thr = uint32_t(misc[0]);
  const int shift = misc[1];
  const int equal_needed = max(misc[2], 0);
  const bool take_all_equal = equal_needed >= misc[3];
  // ---- stable ascending compaction over [q0, q1): per-thread contiguous segments of the quarter
  // ----
  const int items =
      (qn + kConsumerThreads - 1) / kConsumerThreads; // <= 17 for any quarter of a 16384 row
  const int i0 = tid * items;
  const int nitem = max(0, min(items, qn - i0));
  uint32_t sure0 = 0u, sure1 = 0u, eq0 = 0u, eq1 = 0u;
  uint32_t knext = nitem > 0 ? row[i0] : 0u; // one-ahead staged-key load
#pragma unroll 1
  for (int j = 0; j < nitem; ++j) {
    const int gi = q0 + i0 + j; // global candidate id (forced ranges are global)
    const uint32_t key = knext;
    if (j + 1 < nitem)
      knext = row[i0 + j + 1];
    const bool forced = forced_id(gi, fp);
    bool sure = !fp.select_forced && forced;
    bool eq = false;
    if (radix_member(gi, fp) && needed > 0)
      topk_classify(key, thr, shift, sure, eq);
    const uint32_t bit = 1u << (j & 31);
    if (j < 32) {
      if (sure)
        sure0 |= bit;
      if (eq)
        eq0 |= bit;
    } else {
      if (sure)
        sure1 |= bit;
      if (eq)
        eq1 |= bit;
    }
  }
  const uint32_t packed =
      (uint32_t(__popc(sure0) + __popc(sure1)) << 16) | uint32_t(__popc(eq0) + __popc(eq1));
  uint32_t total;
  const uint32_t pre = block_excl_sum(packed, total, wsum, lane, warp);
  // ---- publish this quarter's totals, batch-poll lower quarters, and derive this quarter's
  // contiguous
  //      global stable-compaction slot interval [misc[23], misc[23]+misc[24]). ----
  uint8_t *qrec = arena + kTopkQOff + (size_t(t) * kTopkSplit) * 16;
  // when the lower-quarter prefix is derived from the refinement exchange (qq == 0 or misc[4] != 0
  // -- misc[4] is the replicated refine state, identical in all four quarters, so no quarter polls
  // count records on this branch), every thread forms the slot base itself with tid 0's integer
  // arithmetic (same whist / misc / total operands, ordered by the barriers inside
  // topk_refine_quarter and block_excl_sum): no tid-0 serial step, no misc broadcast and no
  // consumer barrier before the slot loop. tid 0 stores its count record either way.
  const bool qs_derived = (qq == 0 || misc[4] != 0);
  int base_sb, base_eb, rec0_r, nrec_r;
  if (qs_derived) {
    int sb = 0, eb = 0;
    if (qq > 0) {
      const int qcount = ((count + 8 * kTopkSplit - 1) / (8 * kTopkSplit)) * 8;
#pragma unroll 1
      for (int j = 0; j < qq; ++j) {
        const int a = j * qcount, b = min(count, a + qcount);
        const int f = fp.select_forced ? 0 : max(0, min(b, fp.nb) - a) + max(0, b - max(a, fp.ne));
        sb += f + whist[kQhGPost + j];
        eb += whist[kQhBPost + j];
      }
    }
    if (tid == 0)
      coll::st_rec_gpu(qrec + size_t(qq) * 16, total >> 16, total & 0xffffu, 0u, epoch);
    const int sure_q = int(total >> 16), eq_q = int(total & 0xffffu);
    const int a0 = sb + (take_all_equal ? eb : min(eb, equal_needed));
    const int b0 = (sb + sure_q) + (take_all_equal ? eb + eq_q : min(eb + eq_q, equal_needed));
    const int lo_c = min(a0, kTopK), hi_c = min(b0, kTopK);
    base_sb = sb;
    base_eb = eb;
    rec0_r = lo_c;
    nrec_r = hi_c - lo_c;
  } else {
    if (tid == 0) {
      uint32_t qtag = epoch;
      coll::st_rec_gpu(qrec + size_t(qq) * 16, total >> 16, total & 0xffffu, 0u, qtag);
      int sb = 0, eb = 0;
      if (qq > 0 && misc[4] != 0) {
        const int qcount = ((count + 8 * kTopkSplit - 1) / (8 * kTopkSplit)) * 8;
        for (int j = 0; j < qq; ++j) {
          const int a = j * qcount, b = min(count, a + qcount);
          const int f =
              fp.select_forced ? 0 : max(0, min(b, fp.nb) - a) + max(0, b - max(a, fp.ne));
          sb += f + whist[kQhGPost + j];
          eb += whist[kQhBPost + j];
        }
      } else if (qq > 0) {
        uint64_t lo[kTopkSplit - 1], hi[kTopkSplit - 1];
        uint32_t pending = (1u << qq) - 1u;
        // every (stale) count record is issued before any tag check (one round trip per pass).
#pragma unroll 1
        while (pending) {
#pragma unroll
      for (int j = 0; j < kTopkSplit - 1; ++j)
        if ((pending >> j) & 1u)
          coll::ld_rec_gpu(qrec + size_t(j) * 16, lo[j], hi[j]);
      uint32_t still = 0u;
#pragma unroll
        for (int j = 0; j < kTopkSplit - 1; ++j)
          if (((pending >> j) & 1u) && uint32_t(hi[j] >> 32) != qtag)
            still |= 1u << j;
        pending = still;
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
  base_sb = misc[20];
  base_eb = misc[21];
  rec0_r = misc[23];
  nrec_r = misc[24];
  }
  int sb = base_sb + int(pre >> 16), eb = base_eb + int(pre & 0xffffu);
#pragma unroll 1
  for (uint32_t m = sure0 | eq0; m; m &= m - 1u) {
    const int j = __ffs(m) - 1;
    const bool sure = (sure0 >> j) & 1u;
    int slot = -1;
    if (sure)
      slot = sb + (take_all_equal ? eb : min(eb, equal_needed));
    else if (take_all_equal || eb < equal_needed)
      slot = sb + eb;
    if (slot >= 0 && slot < kTopK) {
      ids_m[slot] = q0 + i0 + j;
    }
    sb += sure ? 1 : 0;
    eb += sure ? 0 : 1;
  }
#pragma unroll 1
  for (uint32_t m = sure1 | eq1; m; m &= m - 1u) {
    const int j = __ffs(m) - 1;
    const bool sure = (sure1 >> j) & 1u;
    int slot = -1;
    if (sure)
      slot = sb + (take_all_equal ? eb : min(eb, equal_needed));
    else if (take_all_equal || eb < equal_needed)
      slot = sb + eb;
    if (slot >= 0 && slot < kTopK) {
      ids_m[slot] = q0 + i0 + 32 + j;
    }
    sb += sure ? 1 : 0;
    eb += sure ? 0 : 1;
  }
  // Direct LL push: each quarter owns the contiguous slots it just stored, so ids
  // leave as quarters finish.
  consumer_sync(); // ids_g stores ordered before record payload loads and release
  const int rec0 = rec0_r, nrec = nrec_r; // per-thread slot range (same values)
  if (nrec > 0) {
    // A warp owns one peer residue modulo eight; lanes own consecutive
    // records. Reuse each ID for both peers without dynamic i/nrec division.
#pragma unroll 1
    for (int j = lane; j < nrec; j += 32) {
      const int rec = rec0 + j;
      const uint32_t id = uint32_t(ids_m[rec]);
#pragma unroll
      for (int peer = 1 + warp; peer < kWorld; peer += kConsumerWarps)
        st_rec(args.peers[peer] + arena::ll2_off(t, rec), id, 0u, 0u, epoch);
    }
    for (int j = tid; j < nrec; j += kConsumerThreads)
      ids_g[rec0 + j] = ids_m[rec0 + j];
  }
  if (qq == 0 && tid == 0)
    *len_g = kTopK;
}

// TOPK, token t: dense prefix or exact TopK; arena ids/lengths; LL publish of the selected ids to
// every attention rank (peers 1..15) as tagged 16 B records (arena::ll4_off / ll2_off, per
// path below) when the token is sparse (C_t > 128). Long sparse rows (C >= kTopkSplitMinC, SCORE
// ran) are partitioned over kTopkSplit cooperating CTAs (qq = this CTA's quarter); short rows keep
// the single-CTA path on quarter 0's CTA.
template <bool kExtended, bool kShortScoreWave = false, bool kTagKeys = false>
__device__ __forceinline__ void topk_publish(const MegaArgs &args, uint8_t *arena, uint32_t epoch,
                                             int t, int P, uint8_t *scratch, int cta, int qq,
                                             int tid, int lane, int warp) {
  // Compact blocks contain four rows. The host explicitly bounds full single
  // waves below the LL4 cutoff; half/quarter waves imply that bound by geometry.
  static_assert(kGrid * kHalfTileKeys / kRowsPerBlock < kTopkSplitMinC,
                "half/quarter SCORE waves always use the short TopK path");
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
  // quarter CTAs reach this static role and return without touching a counter or
  // ring slot. The 128 single-id LL2 records expected by Attention are published either way.
  if constexpr (kExtended && !kShortScoreWave) {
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
  const bool split = !kShortScoreWave && C >= kTopkSplitMinC;
  if (split) {
    // 8-aligned quarter bounds keep every staged slice 16 B aligned; quarters are never empty at
    // this C.
    const int qcount = ((C + 8 * kTopkSplit - 1) / (8 * kTopkSplit)) * 8;
    const int q0 = qq * qcount, q1 = min(C, q0 + qcount);
    topk_select_quarter<kTagKeys>(args, arena, cta, scores_t, t, C, args.idx_force_begin,
                                  args.idx_force_end, scratch, epoch, q0, q1, qq, ids_g, len_g, tid,
                                  lane, warp);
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
  topk_select<kTagKeys>(args, arena, cta, scores_t, t, C, args.idx_force_begin, args.idx_force_end,
                        scratch, tid, lane, warp, epoch);
  const int *ids = reinterpret_cast<const int *>(scratch + kIdsOff);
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
  // The local mirror is state consumed only after kernel retirement. Let the
  // latency-critical peer records issue first, then copy its aligned 512 B with one warp of
  // STG.128 operations while other threads retire their final peer stores.
  if (tid < kTopK / 4)
    reinterpret_cast<uint4 *>(ids_g)[tid] = reinterpret_cast<const uint4 *>(ids)[tid];
  if (tid == 0)
    *len_g = kTopK;
}

} // namespace idx
} // namespace m3
