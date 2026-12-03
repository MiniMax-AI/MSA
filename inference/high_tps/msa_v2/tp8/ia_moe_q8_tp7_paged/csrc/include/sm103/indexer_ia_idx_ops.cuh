#pragma once
#include "indexer_fused.cuh"
#include "indexer_ia_layer_numerics_cidx.cuh"
#include "indexer_ia_m3_collective.cuh"
#include "indexer_ia_m3_mma.cuh"
#include "indexer_ia_m3_proj.cuh"
#include "indexer_ia_m3_quant.cuh"
#include "indexer_ia_m3_ring.cuh"

namespace m3idx {
namespace idx {

constexpr int kProjCtas = kIdxProjCtas;
constexpr int kResidCta0 = kIdxProjCtas;

constexpr int kScoreCta0 = 136;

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
  __device__ __forceinline__ void gather_begin(uint32_t warp_bytes) const {
    const uint32_t slot = item & (kIdxRingSlots - 1);
    if ((ptid & 31) == 0) {
      if (warp_bytes)
        mbar_arrive_expect_tx(ring.full_s + slot * 8, warp_bytes);
      else
        mbar_arrive(ring.full_s + slot * 8);
    }
    __syncwarp();
  }
  __device__ __forceinline__ void gather_row(uint32_t dst_off, const void *src,
                                             uint32_t bytes) const {
    const uint32_t slot = item & (kIdxRingSlots - 1);
    bulk_g2s_hint(ring.ring_s + slot * kIdxRingSlotBytes + dst_off, src, bytes,
                  ring.full_s + slot * 8, policy);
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
constexpr int kGatherCta0 = 72;
constexpr int kGather2Cta0 = 88;
constexpr int kGather3Cta0 = 64;
constexpr int kGather4Cta0 = 80;
constexpr int kTopkCta0 = 140;
static_assert(kGatherCta0 + kQ <= kGather4Cta0 && kGather4Cta0 + kQ <= kGather2Cta0 &&
                  kGather2Cta0 + kQ <= kGrid && kGather3Cta0 + kQ <= kGatherCta0,
              "four disjoint gather cohorts fit the 152-CTA grid");
constexpr int kTileKeys = 128;
static_assert(kTileKeys == kPageKeys, "a SCORE tile is the index-key rows of one page");
constexpr int kMaxBlocks = kIdxInlineScoreBlocks;
constexpr int kProjCols = kIdxRows;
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

constexpr uint32_t kTileScaleOff = kTileKeys * 64;
constexpr uint32_t kTileItemBytes = kTileScaleOff + kTileKeys * 8;
static_assert(kTileItemBytes <= kIdxRingSlotBytes, "tile item fits a ring slot");

constexpr uint32_t kTmemAddrOff = 2048;
constexpr uint32_t kMmaBarOff = 2056;
constexpr uint32_t kAStageBarOff = 2080;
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
static_assert(kAStageBarOff >= kMmaBarOff + 16 && kAStageBarOff + 8 <= kAStage0,
              "A-stage mbarrier fits the SCORE setup gap");
static_assert(16 * 464 <= kOpScratchBytes, "gather scratch fits");

constexpr int kRowsPerBlock = kIdxCentroids;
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

__host__ __device__ __forceinline__ int ready_rows_of(int past) {
  return kRowsPerBlock * (past / kBlockTokens);
}
__device__ __forceinline__ int first_tile_of(int cta) { return (cta + kGrid - kScoreCta0) % kGrid; }

// Extended multi-wave SCORE placement: a CTA's tiles are first, first + step, ... (count tiles).
// The default is the round-robin of first_tile_of. With enough tiles, CTAs 0 .. kScoreLightCtas - 1
// (the SMs the MoE kernel's routed CTAs take first) run one two-pipeline step fewer than the
// round-robin's busiest CTA and CTAs kScoreLightCtas .. kGrid - 1 (no OWNER role; the MoE kernel's
// shared-expert, TOPK and idle CTAs follow them) take the remaining tiles; split only when the
// layer's TOPK runs in the MoE kernel (an IA-side TOPK waits for every SCORE CTA). Every tile has
// exactly one CTA either way.
constexpr int kScoreLightCtas = 128;
constexpr int kScoreHeavyCtas = kGrid - kScoreLightCtas;
static_assert(kScoreLightCtas >= kQ * kOwnerGroups, "OWNER CTAs are light SCORE CTAs");
__host__ __device__ __forceinline__ int score_light_tiles(int ntiles) {
  const int per = (ntiles + kGrid - 1) / kGrid;
  const int steps = (per + 1) / 2;
  if (steps < 2)
    return 0;
  const int light = 2 * (steps - 1);
  const int rest = ntiles - kScoreLightCtas * light;
  const int heavy = (rest + kScoreHeavyCtas - 1) / kScoreHeavyCtas;
  if (rest <= 0 || heavy > 32 || (heavy + 1) / 2 > steps + 4)
    return 0;
  return light;
}
struct ScoreTiles {
  int first, step, count;
};
__device__ __forceinline__ ScoreTiles score_tiles_ext(int cta, int ntiles, bool split) {
  ScoreTiles s;
  const int light = split ? score_light_tiles(ntiles) : 0;
  if (light == 0) {
    s.first = first_tile_of(cta);
    s.step = kGrid;
  } else if (cta < kScoreLightCtas) {
    s.first = cta;
    s.step = kScoreLightCtas;
  } else {
    s.first = kScoreLightCtas * light + (cta - kScoreLightCtas);
    s.step = kScoreHeavyCtas;
  }
  s.count = s.first < ntiles ? (ntiles - s.first + s.step - 1) / s.step : 0;
  if (light != 0 && cta < kScoreLightCtas)
    s.count = light;
  return s;
}

constexpr int kHalfTileKeys = 64;
__host__ __device__ __forceinline__ int ntiles_half_of(int past) {
  return (score_rows_of(past) + kHalfTileKeys - 1) / kHalfTileKeys;
}

constexpr int kQuarterTileKeys = 32;
__host__ __device__ __forceinline__ int ntiles_quarter_of(int past) {
  return (score_rows_of(past) + kQuarterTileKeys - 1) / kQuarterTileKeys;
}

struct ForcePlan {
  int nb, ne;
  int forced;
  int rank;
  int select_forced;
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

constexpr uint32_t kHistArenaOff = uint32_t(arena::kIdxTopkWs) + 0x10000u;

constexpr int kFineCompactBins = 2048;
constexpr uint32_t kFineCompactMask = uint32_t(kFineCompactBins - 1);
constexpr uint32_t kFineCompactTokBytes = uint32_t(kFineCompactBins) * 4u;

constexpr uint32_t kFineStageOff = 76u * 1024u;
static_assert(kFineStageOff >= kScratchEnd && kFineStageOff % 1024u == 0u &&
                  kFineStageOff + kFineCompactTokBytes <= kOpScratchBytes,
              "compact fine stage fits the retired SCORE scratch above the TOPK words");

constexpr uint32_t kScoreCoarseHistOff = 84 * 1024;
constexpr uint32_t kScoreCoarseHistBytes = kQ * 256 * 4;
static_assert(kAStage0 + 1024 + kScoreOperandBytes <= kScoreCoarseHistOff,
              "SCORE coarse histogram follows the worst-case aligned A/B buffers");
static_assert(kScoreCoarseHistOff + kScoreCoarseHistBytes <= kOpScratchBytes,
              "SCORE coarse histogram fits the enlarged op scratch carve-out");

static_assert(coll::kIdxOwnerMultiStreamOff + 36 <= kTmemAddrOff,
              "multi-wave owner slab fits below the SCORE control words");
static_assert(coll::kIdxOwnerMultiStreamOff + 36 <= kScoreCoarseHistOff,
              "multi-wave owner slab is disjoint from SCORE coarse rows");
__device__ __forceinline__ void red_shared_add(uint32_t addr, uint32_t v) {
  asm volatile("red.shared.add.u32 [%0], %1;" ::"r"(addr), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t f32_desc_key(float v) {
  uint32_t b = __float_as_uint(v);
  if (b == 0x80000000u)
    b = 0u;
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

constexpr int kTopkSplit = 4;
constexpr int kTopkSplitMinC = kLLSplitMinBlocks;
constexpr int kTopkQCta0 = kTopkCta0 - kQ * (kTopkSplit - 1);
static_assert(kTopkQCta0 == 116 && kTopkQCta0 + kQ * (kTopkSplit - 1) == kTopkCta0,
              "quarter CTA range");
static_assert(kTopkCta0 + kQ <= kGrid, "TOPK CTAs exist");
static_assert(kGather2Cta0 + kQ <= kTopkQCta0 && kGather2Cta0 + kQ <= kQ * kOwnerGroups &&
                  kGather3Cta0 >= kQ * proj::kNormSlices,
              "GATHER cohorts on OWNER CTAs without a TOPK or NORM role");
constexpr uint32_t kTopkQOff = kHistArenaOff + 0x2000u;
static_assert(kTopkQOff + kQ * kTopkSplit * 16 <= uint32_t(arena::kIdxTopkWs) + 0x20000u,
              "topk quarter records fit");

constexpr uint32_t kTopkXchgOff = uint32_t(arena::kIdxTopkWs) + 0x14000u;
constexpr uint32_t kTopkXchgQBytes = 128u * 16u;
constexpr uint32_t kTopkXchgTokBytes = uint32_t(kTopkSplit) * kTopkXchgQBytes;
constexpr uint32_t kTopkXchgPassBytes = uint32_t(kQ) * kTopkXchgTokBytes;
static_assert(kTopkXchgOff + 2u * kTopkXchgPassBytes <= uint32_t(arena::kIdxTopkWs) + 8u * 65536u,
              "distributed TopK refinement exchange fits kIdxTopkWs");

__device__ __forceinline__ void fence_proxy_async_global() {
  asm volatile("fence.proxy.async.global;" ::: "memory");
}

// Full (extended-capacity) fine histogram of a token: the count of the 16-bit key prefix
// (d1 << 8) | d2 sits at word (d2 << 8) | d1, so the hot bins under one coarse digit d1
// (consecutive d2) are 1 KB apart and their SCORE reductions spread over many L2 lines and slices
// instead of a few adjacent lines. The compact (inline-capacity) histogram keeps its layout.
__host__ __device__ __forceinline__ uint32_t fine_full_word(uint32_t bin) {
  return ((bin & 0xffu) << 8) | (bin >> 8);
}

// Extended rows whose every token has more than kIdxLongMinBlocks blocks (C of token 0 is the
// smallest) are all selected by the long-history TopK, which derives its threshold from SCORE's
// group maxima: SCORE then counts no histogram and the producers skip clearing the full fine
// histogram.
__host__ __device__ __forceinline__ bool idx_long_rows(int past) {
  return (past + kBlockTokens) / kBlockTokens > kIdxLongMinBlocks;
}
static_assert(kRowsPerBlock * kIdxLongMinBlocks / kTileKeys > kGrid,
              "long-history rows take the multi-wave (key-major) SCORE");

template <bool kCompactFine = false>
__device__ __forceinline__ void score_clear_hist_producer(uint8_t *arena, int cta, int ptid,
                                                          bool clear_fine = true,
                                                          uint4 *sum4 = nullptr, int sum_n4 = 0) {
  // The group-maximum rows the key-major SCORE reduces into (red.max) start at 0 every call.
#pragma unroll 1
  for (int j = cta * kProducerThreads + ptid; j < sum_n4; j += 128 * kProducerThreads)
    sum4[j] = make_uint4(0u, 0u, 0u, 0u);
  uint4 *fine = reinterpret_cast<uint4 *>(arena + arena::kIdxFineHist);
  if constexpr (kCompactFine) {
    static_assert(kQ * kFineCompactBins / 4 == 128 * 32,
                  "compact fine rows partition over 128 CTAs");
    if (ptid < 32)
      fine[cta * 32 + ptid] = make_uint4(0u, 0u, 0u, 0u);
  } else if (clear_fine) {
#pragma unroll 1
    for (int j = ptid; j < 16 * 64; j += kProducerThreads) {
      const int row = cta + 128 * (j >> 6), word = j & 63;
      fine[row * 64 + word] = make_uint4(0u, 0u, 0u, 0u);
    }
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
// tmem_ld16 with the lane's maximum over its 16 columns (tcgen05.ld.red, sm_103a): the same
// max.f32 order (+0 above -0, NaN operands ignored) as fmax16_f32; mx, like r, is valid after
// tcgen05.wait::ld. tmem_ld_keep16 holds r live until then, so no register of the async load is
// reused before it lands.
__device__ __forceinline__ void tmem_ld16_max(uint32_t taddr, float (&r)[16], float &mx) {
  asm volatile("tcgen05.ld.red.sync.aligned.32x32b.x16.max.f32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, [%17];"
               : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]), "=f"(r[4]), "=f"(r[5]), "=f"(r[6]),
                 "=f"(r[7]), "=f"(r[8]), "=f"(r[9]), "=f"(r[10]), "=f"(r[11]), "=f"(r[12]),
                 "=f"(r[13]), "=f"(r[14]), "=f"(r[15]), "=f"(mx)
               : "r"(taddr));
}
__device__ __forceinline__ void tmem_ld_keep16(const float (&r)[16]) {
  asm volatile("" ::"f"(r[0]), "f"(r[1]), "f"(r[2]), "f"(r[3]), "f"(r[4]), "f"(r[5]), "f"(r[6]),
               "f"(r[7]), "f"(r[8]), "f"(r[9]), "f"(r[10]), "f"(r[11]), "f"(r[12]), "f"(r[13]),
               "f"(r[14]), "f"(r[15]));
}
template <int kN, bool kWait = true>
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
  if constexpr (kWait)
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

__device__ __forceinline__ uint32_t compact_scale_bf16(float amax) {
  return e4m3_from_f32(__fmul_rn(amax, 0x1.555556p-3f));
}

struct QkfinPre {
  float gamma[4];
  float cos, sin;
  float eps;
  // K head: the request id (request_id), read with the operands so that the ring row's address
  // (qkfin_head) and the completed block's slot (idx_compress_block) need no dependent load
  int rid;
};
__device__ __forceinline__ void qkfin_prefetch(const MegaArgs &args, int h, int lane, int warp,
                                               QkfinPre &pre) {
  const bool is_k = (h == kIdxHeads);
  const __nv_bfloat16 *gamma = is_k ? args.k_gamma : args.q_gamma;
#pragma unroll
  for (int i = 0; i < 4; ++i)
    pre.gamma[i] = __bfloat162float(__ushort_as_bfloat16(
        __ldcg(reinterpret_cast<const unsigned short *>(gamma) + lane + 32 * i)));
  const int pos = int(__ldcg(reinterpret_cast<const long long *>(args.positions) + warp));
  pre.cos = __ldcg(args.rope + pos * kR + lane);
  pre.sin = __ldcg(args.rope + pos * kR + lane + 32);
  pre.eps = is_k ? args.idx_k_eps : args.idx_q_eps;
  pre.rid = is_k ? request_id(args) : 0;
}
__device__ __forceinline__ void qkfin_head(const MegaArgs &args, uint8_t *arena, int h, int P,
                                           uint8_t *scratch, int lane, int warp,
                                           const QkfinPre &pre) {
  const bool is_k = (h == kIdxHeads);
  const int t = warp;
  const __nv_bfloat16 *row = reinterpret_cast<const __nv_bfloat16 *>(arena + arena::kQkProj) +
                             size_t(t) * kProjCols + h * kIdxDim;
  float v[4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    v[i] = __bfloat162float(row[lane + 32 * i]);

  static_assert(torch_reduce_bw(kQ * kIdxHeads, kIdxDim) == 32 &&
                    torch_reduce_bw(kQ, kIdxDim) == 32,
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

  __nv_bfloat16 *trow = request_ring(args, pre.rid) + size_t(lnum_pool_ring_slot(P + t)) * kIdxDim;
#pragma unroll
  for (int i = 0; i < 4; ++i)
    trow[lane + 32 * i] = __ushort_as_bfloat16(f32_to_bf16_bits(n[i]));
}

// rid: the request id (QkfinPre::rid). The completed block's page (one block-table load) is loaded
// before the barrier, so its round trip overlaps the K head's ring-row stores of the other warps.
__device__ __forceinline__ void idx_compress_block(const MegaArgs &args, int P, int rid, int lane,
                                                   int warp) {
  const bool completes = lnum_pool_completes_block(P, kQ);
  const int b = completes ? lnum_pool_completed_block(P) : 0;
  const int page = completes && warp < LNUM_POOL_NC ? request_page(args, rid, b / kPageBlocks) : 0;
  consumer_sync();
  if (!completes)
    return;
  if (warp >= LNUM_POOL_NC)
    return;
  const int r = warp;
  const __nv_bfloat16 *ring = request_ring(args, rid);
  float k[LNUM_POOL_WT][4];
#pragma unroll
  for (int j = 0; j < LNUM_POOL_WT; ++j) {
    const __nv_bfloat16 *row =
        ring + size_t(lnum_pool_ring_slot(kBlockTokens * b + LNUM_POOL_WT * r + j)) * kIdxDim;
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
  // the completed block's slot in the request's page of the index-key pools (pool_block_slot's
  // formula on the page loaded before the barrier)
  const size_t slot = size_t(page) * kPageBlocks + size_t(b % kPageBlocks);
  uint8_t *crow = args.idx_cache + (slot * LNUM_POOL_NC + r) * 64;
  uint8_t *srow = args.idx_cache_scales + (slot * LNUM_POOL_NC + r) * 8;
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
              "all-token projection guard fits existing op scratch");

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
static_assert(kXqStageBarOff + 8 <= kProjFoldOff && kProjGuardOff >= kProjLastOff + 128 &&
                  kProjGuardOff <= kOpScratchBytes,
              "idx proj scratch fits");

__device__ __forceinline__ bool proj_qkfin_16rows(const MegaArgs &args, uint8_t *arena,
                                                  ConsumerI &cons, uint8_t *scratch, int cta,
                                                  uint32_t epoch, int P, int tid, int lane,
                                                  int warp) {

  const int h = cta >> 3;
  QkfinPre pre;
  qkfin_prefetch(args, h, lane, warp, pre);

  mbar_wait(smem_u32(scratch + kXqStageBarOff), 0u);
  const uint32_t act_s = smem_u32(scratch + kIdxActOff);
  const uint32_t scl_s = smem_u32(scratch + kIdxActScaleOff);
  const int tok = lane >> 2, kb = (lane & 3) * 4;
  float run[4] = {0.f, 0.f, 0.f, 0.f};
  float corr[4] = {0.f, 0.f, 0.f, 0.f};
  float eb[4] = {0.f, 0.f, 0.f, 0.f};
  constexpr uint32_t kScaleOff = page_scale_off(1, kProjPageK / 32);

  static_assert(kProjPages < kIdxRingSlots, "projection guard needs all pages resident");
  const uint32_t item0 = cons.item;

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

        if (scales[j] < 0x1p-108f || scales[j] > 0x1p+100f)
          eb[j] = INFINITY;
      }
      two_sum_acc_pair(run[0], run[1], corr[0], corr[1], v[0], v[1]);
      two_sum_acc_pair(run[2], run[3], corr[2], corr[3], v[2], v[3]);
    }
  }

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

    flags[tid] = nonfinite ? 2 : 0;
    if (!nonfinite)
      dst[size_t(t) * kProjCols + cta * kIdxProjRowsPerCta + row] =
          __ushort_as_bfloat16(f32_to_bf16_bits(v));
  }
  consumer_sync();

  constexpr int kReplayItemsPerWarp = kQ * kIdxProjRowsPerCta / kConsumerWarps;
  static_assert(kReplayItemsPerWarp <= 32, "one ballot covers each warp's replay items");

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
  consumer_sync();

  uint32_t *last_flag = reinterpret_cast<uint32_t *>(scratch + kProjLastOff);
  if (tid == 0) {
    uint32_t *w = reinterpret_cast<uint32_t *>(arena + arena::kCounters +
                                               size_t(kCntHead + h) * arena::kCounterLine);
    const uint32_t old = atom_add_release_gpu(w, 1u);
    const bool last = old + 1u == 8u * epoch;
    *last_flag = last ? 1u : 0u;
    if (last)
      fence_acquire_gpu();
  }
  consumer_sync();

  const bool defer_k = h == kIdxHeads && *last_flag != 0u && data_rows_of(P) <= ready_rows_of(P);
  if (defer_k)
    return true;
  if (*last_flag != 0u) {
    qkfin_head(args, arena, h, P, scratch, lane, warp, pre);
    if (h == kIdxHeads) {
      idx_compress_block(args, P, pre.rid, lane, warp);
      Counter::at(arena, kCntKReady).arrive(tid, false);
    } else {
      consumer_sync();
      rep_arrive(arena, kCntQkReady, tid);
    }
  }
  return false;
}

__device__ __forceinline__ void deferred_k_head(const MegaArgs &args, uint8_t *arena,
                                                uint8_t *scratch, int P, int tid, int lane,
                                                int warp) {
  QkfinPre pre;
  qkfin_prefetch(args, kIdxHeads, lane, warp, pre);
  qkfin_head(args, arena, kIdxHeads, P, scratch, lane, warp, pre);
  idx_compress_block(args, P, pre.rid, lane, warp);
  Counter::at(arena, kCntKReady).arrive(tid, false);
}

__device__ __forceinline__ void produce_idx_proj_pages(const MegaArgs &args, uint8_t *arena,
                                                       uint8_t *scratch, ProducerI &prod,
                                                       uint32_t epoch, const uint32_t *epoch_w,
                                                       int proj_cta, bool wait_pred = true) {
  const uint8_t *base = args.qk_pages + size_t(proj_cta) * kProjPages * kIdxProjPageBytes;
  // Every PROJ CTA requests its own seven pages at launch (all CTAs of this standalone launch start
  // together), so no CTA L2-prefetches the other CTAs' pages: those duplicate requests only
  // competed with the pages themselves.
#pragma unroll 1
  for (int p = 0; p < kProjPages; ++p)
    prod.page(base + size_t(p) * kIdxProjPageBytes, kIdxProjPageBytes);

  if (wait_pred)
    idx1_pdl_wait();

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

// Extended multi-wave SCORE: lane l of the producer warp asks L2 for the CTA's tile l (rows already
// in the cache only), so the index cache streams from HBM while NORM / PROJ run and the ring's TMA
// loads of the tiles hit L2. A hint only: no data or synchronization depends on it.
__device__ __forceinline__ void score_prefetch_tiles_l2(const MegaArgs &args, int cta, int P,
                                                        int lane, bool split) {
  const int ntiles = ntiles_of(P);
  if (ntiles <= kGrid)
    return;
  const ScoreTiles st = score_tiles_ext(cta, ntiles, split);
  if (lane >= st.count)
    return;
  const int tile = st.first + lane * st.step;
  const int row0 = tile * kTileKeys;
  const int n = max(0, min(kTileKeys, ready_rows_of(P) - row0));
  if (n > 0) {
    const size_t prow0 = pool_key_row(args, row0);
    prefetch_l2_bulk(args.idx_cache + prow0 * 64, uint32_t(n) * 64u);
    prefetch_l2_bulk(args.idx_cache_scales + prow0 * 8, uint32_t(n) * 8u);
  }
}

template <bool kSingleWave, bool kHalfWave = false, bool kQuarterWave = false,
          bool kExtMulti = false>
__device__ __forceinline__ void
produce_score_tiles(const MegaArgs &args, uint8_t *arena, ProducerI &prod, int cta, uint32_t epoch,
                    const uint32_t *epoch_w, int P, int rid, bool split = false) {
  static_assert(!(kHalfWave && kQuarterWave), "SCORE tile specializations are exclusive");
  static_assert(!kExtMulti || (!kSingleWave && !kHalfWave && !kQuarterWave),
                "the extended placement is a multi-wave full-tile option");
  constexpr int kTK = kQuarterWave ? kQuarterTileKeys : (kHalfWave ? kHalfTileKeys : kTileKeys);
  static_assert(kPageKeys % kTK == 0, "a SCORE tile never crosses a page");
  const int ntiles =
      kQuarterWave ? ntiles_quarter_of(P) : (kHalfWave ? ntiles_half_of(P) : ntiles_of(P));
  const int nrows_data = data_rows_of(P);
  const int nrows_ready = ready_rows_of(P);
  bool ready = false;
  const int ptid = prod.ptid;
  // Extended multi-wave rows: the tiles of score_tiles_ext, in the consumers' item order.
  int tile0 = first_tile_of(cta), tstep = kGrid, tend = ntiles;
  if constexpr (kExtMulti) {
    const ScoreTiles st = score_tiles_ext(cta, ntiles, split);
    tile0 = st.first;
    tstep = st.step;
    tend = st.first + st.count * st.step;
  }
#pragma unroll 1
  for (int tile = tile0; tile < tend; tile += tstep) {
    const int row0 = tile * kTK;
    const int nrows = max(0, min(kTK, nrows_data - row0));
    const int n_early = max(0, min(nrows, nrows_ready - row0));
    // a tile (kTK <= kPageKeys rows, kTK-aligned) lies inside one page of the request: its pool
    // row, loaded before the slot wait so that its block-table round trip overlaps the wait
    const size_t prow0 = ptid == 0 && nrows > 0 ? pool_key_row(args, rid, row0) : 0;
    prod.wait_empty();
    const uint32_t slot = prod.item & (kIdxRingSlots - 1);
    const uint32_t full = prod.ring.full_s + slot * 8;
    const uint32_t dst = prod.ring.ring_s + slot * kIdxRingSlotBytes;
    if (ptid == 0) {
      if (nrows > 0) {
        mbar_arrive_expect_tx(full, uint32_t(nrows) * 64u + uint32_t(nrows) * 8u);
        mbar_arrive_count(full, kProducerWarps - 1);
        if (n_early > 0) {
          bulk_g2s_hint(dst, args.idx_cache + prow0 * 64, uint32_t(n_early) * 64u, full,
                        prod.policy);
          bulk_g2s_hint(dst + kTileScaleOff, args.idx_cache_scales + prow0 * 8,
                        uint32_t(n_early) * 8u, full, prod.policy);
        }
        if (n_early < nrows) {
          if (!ready) {
            Counter::at(arena, kCntKReady).spin(epoch_w ? epoch_get(epoch_w) : epoch);
            fence_proxy_async_global();
            ready = true;
          }
          bulk_g2s_hint(dst + uint32_t(n_early) * 64u,
                        args.idx_cache + (prow0 + size_t(n_early)) * 64,
                        uint32_t(nrows - n_early) * 64u, full, prod.policy);
          bulk_g2s_hint(dst + kTileScaleOff + uint32_t(n_early) * 8u,
                        args.idx_cache_scales + (prow0 + size_t(n_early)) * 8,
                        uint32_t(nrows - n_early) * 8u, full, prod.policy);
        }
      } else {
        mbar_arrive_count(full, kProducerWarps);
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
// Eight consecutive threads (one shared-memory wavefront of 16-B accesses) take rows 8 b .. 8 b + 7
// with chunk kc = ((n >> 1) + c) & 3: their source chunks (4 n + kc mod 8) and destination chunks
// (n mod 8) are eight distinct 16-B bank groups, so both the loads and the stores are
// conflict-free.
template <int kTK>
__device__ __forceinline__ void score_stage_tile(uint32_t slot_s, uint32_t b_s, int tid) {
  constexpr int kChunks = kTK * 4;
  static_assert(kTK % 8 == 0, "eight-row chunk groups");
#pragma unroll
  for (int j = 0; j < (kChunks + kConsumerThreads - 1) / kConsumerThreads; ++j) {
    const int i = tid + j * kConsumerThreads;
    if (i < kChunks) {
      const int lo = i & 7;
      const int n = ((i >> 5) << 3) | lo, kc = ((lo >> 1) + (i >> 3)) & 3;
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
template <int kCols, bool kWait = true>
__device__ __forceinline__ void score_stage_scales(uint32_t src_s, uint32_t taddr, int lane,
                                                   int warp) {
  const uint32_t step = uint32_t(warp >> 2);
  uint32_t v[kCols];
#pragma unroll
  for (int c = 0; c < kCols; ++c)
    v[c] = lds_u32(src_s + uint32_t(32 * c + lane) * 8u + 4u * step);
  tmem_st_scales<kCols, kWait>(taddr + ((uint32_t(warp & 3) * 32u) << 16) + step * kTmemSfStepCols,
                               v);
  if constexpr (kWait)
    tcgen05_fence_before_sync();
}
// Retires this thread's tcgen05.st (score_stage_scales<.., false>) before the CTA barrier.
__device__ __forceinline__ void tmem_st_wait() {
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
}

// Group forms of the two stagings above for the paired SCORE pipelines (one 128-thread warp group
// per tile): the group's threads move all chunks of the tile with the conflict-free lane mapping of
// score_stage_tile, and each warp writes both K steps of the scales into its own lane quarter (one
// tcgen05.wait::st for both stores).
template <int kTK>
__device__ __forceinline__ void score_stage_tile_group(uint32_t slot_s, uint32_t b_s, int gtid) {
  constexpr int kChunks = kTK * 4;
  constexpr int kGroupThreads = kConsumerThreads / 2;
  static_assert(kChunks % kGroupThreads == 0, "the group moves whole chunk rows");
  constexpr int kPer = kChunks / kGroupThreads;
  const int lane = gtid & 31, j8 = lane & 7;
  const int kc = ((j8 >> 1) + (lane >> 3)) & 3;
  uint4 v[kPer];
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    const int n = (((gtid & ~31) + j * kGroupThreads) >> 2) + j8;
    v[j] = lds_128(slot_s + uint32_t(n) * 64u + uint32_t(kc) * 16u);
  }
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    const int n = (((gtid & ~31) + j * kGroupThreads) >> 2) + j8;
    sts_128(b_s + uint32_t(kc) * kOpLbo + uint32_t(n >> 3) * kOpSbo + uint32_t(n & 7) * 16u, v[j]);
  }
  fence_proxy_async();
}
__device__ __forceinline__ void score_stage_scales_group(uint32_t src_s, uint32_t taddr, int lane,
                                                         int warp) {
  uint32_t v0[4], v1[4];
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const uint2 w = lds_64(src_s + uint32_t(32 * c + lane) * 8u);
    v0[c] = w.x;
    v1[c] = w.y;
  }
  const uint32_t t = taddr + ((uint32_t(warp & 3) * 32u) << 16);
  asm volatile("tcgen05.st.sync.aligned.32x32b.x4.b32 [%0], {%1,%2,%3,%4};" ::"r"(t), "r"(v0[0]),
               "r"(v0[1]), "r"(v0[2]), "r"(v0[3])
               : "memory");
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x4.b32 [%0], {%1,%2,%3,%4};" ::"r"(t + kTmemSfStepCols),
      "r"(v1[0]), "r"(v1[1]), "r"(v1[2]), "r"(v1[3])
      : "memory");
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
  tcgen05_fence_before_sync();
}

__device__ __forceinline__ void score_readout_wait_bar(uint32_t bar_s, int r) {
  const uint32_t q = uint32_t(r & 1);
  mbar_wait(bar_s + q * 8u, uint32_t(r >> 1) & 1u);
  tcgen05_fence_after_sync();
}

struct ScoreCta {
  uint64_t adesc, bdesc0, bdesc1;
  uint32_t b0_s, b1_s;
  uint32_t bar_s;
  int p_t;
  int bs_t;
  int nb, ne;
  int select_forced;
  uint32_t *ghist;
  uint32_t *gfine;
  uint32_t fine_mask;
  uint32_t chist_s;
  uint32_t *keys_t;
  uint32_t *sum_t;
  bool count;
};
template <bool kExtended, bool kSingleWave, bool kAllPrivateCoarse = false,
          bool kPrivateSingleWave = false>
__device__ __forceinline__ void score_cta_prep(ScoreCta &sc, const MegaArgs &args, uint8_t *arena,
                                               uint8_t *scratch, uint32_t a_s, int lane, int warp,
                                               int P) {
  sc.b0_s = a_s + kQImgBytes;
  sc.b1_s = sc.b0_s + kBTileBytes;
  sc.adesc = smem_desc_kmajor(a_s);
  sc.bdesc0 = smem_desc_kmajor(sc.b0_s);
  sc.bdesc1 = smem_desc_kmajor(sc.b1_s);
  sc.bar_s = smem_u32(scratch + kMmaBarOff);
  sc.count = !(kExtended && idx_long_rows(P));
  const int t = 2 * (warp & 3) + (lane >> 4);
  sc.p_t = P + t + 1;
  sc.bs_t = (P + t) / kBlockTokens;

  const int C = (sc.p_t + kBlockTokens - 1) / kBlockTokens;
  const ForcePlan fp = force_plan(C, args.idx_force_begin, args.idx_force_end);
  sc.nb = fp.nb;
  sc.ne = fp.ne;
  sc.select_forced = fp.select_forced;

  sc.ghist = reinterpret_cast<uint32_t *>(arena + kHistArenaOff) + t * 256;
  if constexpr (kAllPrivateCoarse && !kExtended) {
    sc.gfine = reinterpret_cast<uint32_t *>(arena + arena::kIdxFineHist) + t * kFineCompactBins;
    sc.fine_mask = kFineCompactMask;
  } else {
    sc.gfine = reinterpret_cast<uint32_t *>(arena + arena::kIdxFineHist) + t * 65536;
    sc.fine_mask = 0xffffu;
  }

  if constexpr (kSingleWave && !kPrivateSingleWave) {
    sc.chist_s = 0u;
  } else {
    bool private_row = sc.ghist != nullptr;
    if constexpr (!kSingleWave && kAllPrivateCoarse)
      private_row = private_row && ntiles_of(P) > kGrid;
    sc.chist_s = private_row && (kAllPrivateCoarse || warp < 4)
                     ? smem_u32(scratch + kScoreCoarseHistOff) + uint32_t(t) * 1024u
                     : 0u;
  }
  if constexpr (kExtended) {
    sc.keys_t = reinterpret_cast<uint32_t *>(arena + args.idx_scores_off) +
                size_t(t) * args.idx_score_stride;
    sc.sum_t = reinterpret_cast<uint32_t *>(arena + args.idx_scores_off +
                                            size_t(kQ) * size_t(args.idx_score_stride) * 4u) +
               size_t(t) * size_t(idx_sum_stride(args.idx_score_stride));
  } else {
    sc.keys_t =
        reinterpret_cast<uint32_t *>(arena + arena::kIdxScores) + size_t(t) * kIdxInlineScoreBlocks;
    sc.sum_t = nullptr;
  }
}

__device__ __forceinline__ float score_zero_lse_v(float mb, bool visible) {
  const float score = __fmul_rn(mb, __uint_as_float(kIdxSmScaleBits));
  return visible ? __half2float(__float2half_rn(fminf(fmaxf(score, -65504.f), 65504.f))) : -INFINITY;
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

__device__ __forceinline__ void score_store_and_count_warp(const ScoreCta &sc, float v, int b,
                                                           bool pub, int lane) {
  const bool forced = b < sc.nb || b >= sc.ne;
  const bool valid = b < (sc.p_t + kBlockTokens - 1) / kBlockTokens;
  const uint32_t key = f32_desc_key(v);
  if (pub)
    sc.keys_t[b] = (forced && !sc.select_forced) ? 0xff800000u : key;
  if (!sc.count)
    return;
  const bool cnt = pub && sc.ghist != nullptr && valid && forced == bool(sc.select_forced);
  if (sc.chist_s != 0u) {
    if (cnt)
      red_shared_add(sc.chist_s + (key >> 24) * 4u, 1u);
  } else {
    const uint32_t tag = cnt ? ((uint32_t(lane >> 4) << 8) | (key >> 24)) : 0xffffffffu;
    const uint32_t peers = __match_any_sync(kFull, tag);
    if (cnt && __ffs(peers) - 1 == lane)
      red_relaxed_gpu_add(sc.ghist + (key >> 24), uint32_t(__popc(peers)));
  }
  if (cnt)
    red_relaxed_gpu_add(sc.gfine + (sc.fine_mask == 0xffffu ? fine_full_word(key >> 16)
                                                            : ((key >> 16) & sc.fine_mask)),
                        1u);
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

// Full-tile readout of a warp's 64 D columns in two halves, so the TMEM loads can be in flight
// while the next tile is staged: issue the loads, then (after tcgen05.wait::ld) reduce and store.
__device__ __forceinline__ void score_readout_issue4(uint32_t taddr, float (&r)[4][16]) {
#pragma unroll
  for (int c = 0; c < 4; ++c)
    tmem_ld16(taddr + 16u * c, r[c]);
}
// Key-major readout half with the head maxima taken by the TMEM loads themselves: hm[c] = the
// maximum of token c's 16 head columns (score_swap_headmax), valid after score_readout_wait4_max.
__device__ __forceinline__ void score_readout_issue4_max(uint32_t taddr, float (&r)[4][16],
                                                         float (&hm)[4]) {
#pragma unroll
  for (int c = 0; c < 4; ++c)
    tmem_ld16_max(taddr + 16u * c, r[c], hm[c]);
}
__device__ __forceinline__ void score_readout_wait4_max(const float (&r)[4][16]) {
  tmem_ld_wait();
#pragma unroll
  for (int c = 0; c < 4; ++c)
    tmem_ld_keep16(r[c]);
}
__device__ __forceinline__ void score_readout_finish4(const ScoreCta &sc, const float (&r)[4][16],
                                                      int key0, int nblocks, int lane) {
  const int sel = lane & 15;
  const int b0 = key0 / kRowsPerBlock;
  {
    float maxima[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      const float *rc = r[k >> 2];
      const int j0 = 4 * (k & 3);
      maxima[k] = fmaxf(fmaxf(rc[j0], rc[j0 + 1]), fmaxf(rc[j0 + 2], rc[j0 + 3]));
    }
    const int b = b0 + sel;
    const float mine = score_zero_lse_v(score_head_reduce_scatter(maxima, lane), b < sc.bs_t);
    score_store_and_count_warp(sc, mine, b, b < nblocks, lane);
    if (sc.sum_t != nullptr) {
      // The group of kIdxSumBlocks = 16 blocks b0 .. b0 + 15 of each half-warp's token: the max of
      // the keys stored above (b0 is a multiple of 16; blocks >= nblocks are not stored).
      static_assert(kIdxSumBlocks == 16, "one summary group per half-warp");
      const bool forced = b < sc.nb || b >= sc.ne;
      uint32_t gk =
          b < nblocks ? ((forced && !sc.select_forced) ? 0xff800000u : f32_desc_key(mine)) : 0u;
      gk = max(gk, __shfl_xor_sync(kFull, gk, 8));
      gk = max(gk, __shfl_xor_sync(kFull, gk, 4));
      gk = max(gk, __shfl_xor_sync(kFull, gk, 2));
      gk = max(gk, __shfl_xor_sync(kFull, gk, 1));
      if (sel == 0 && b < nblocks)
        sc.sum_t[b / kIdxSumBlocks] = gk;
    }
  }
}

template <int kChunks>
__device__ __forceinline__ void score_readout_chunks(const ScoreCta &sc, uint32_t taddr, int key0,
                                                     int nblocks, int lane) {
  static_assert(kChunks == 1 || kChunks == 2 || kChunks == 4,
                "16-column TMEM chunks per warp quad");
  constexpr int kBlocks = 4 * kChunks;
  if constexpr (kChunks == 4) {
    float r4[4][16];
    score_readout_issue4(taddr, r4);
    tmem_ld_wait();
    score_readout_finish4(sc, r4, key0, nblocks, lane);
    return;
  }
  float r[kChunks][16];
#pragma unroll
  for (int c = 0; c < kChunks; ++c)
    tmem_ld16(taddr + 16u * c, r[c]);
  tmem_ld_wait();
  const int sel = lane & 15;
  const int b0 = key0 / kRowsPerBlock;
  float mine = -INFINITY;
#pragma unroll
  for (int k = 0; k < kBlocks; ++k) {
    const float *rc = r[k >> 2];
    const int j0 = 4 * (k & 3);
    float v = fmaxf(fmaxf(rc[j0], rc[j0 + 1]), fmaxf(rc[j0 + 2], rc[j0 + 3]));
#pragma unroll
    for (int o = 1; o <= 8; o <<= 1)
      v = fmaxf(v, __shfl_xor_sync(kFull, v, o));
    if (sel == k)
      mine = score_zero_lse_v(v, b0 + k < sc.bs_t);
  }
  const int b = b0 + sel;
  score_store_and_count_warp(sc, mine, b, sel < kBlocks && b < nblocks, lane);
}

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
__device__ __forceinline__ void score_readout_wait(const ScoreCta &sc, int r) {
  score_readout_wait_bar(sc.bar_s, r);
}

// D columns of round r read by this warp (full tiles; as score_readout_data).
__device__ __forceinline__ uint32_t score_readout_taddr_full(uint32_t tmem, int r, int warp) {
  return tmem + ((uint32_t(warp & 3) * 32u) << 16) + uint32_t(r & 1) * kTmemDStride +
         uint32_t(warp >> 2) * 64u;
}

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

template <bool kHalfWave = false, bool kQuarterWave = false>
__device__ __forceinline__ void score_readout_round(const ScoreCta &sc, uint32_t tmem, int r,
                                                    int tile, int nblocks, int lane, int warp) {
  score_readout_wait(sc, r);
  score_readout_data<kHalfWave, kQuarterWave>(sc, tmem, r, tile, nblocks, lane, warp);
}

// =====================================================================================================================
// Key-major SCORE (extended multi-wave rows): each round's MMA takes the centroid tile as A (M =
// 128 keys on the TMEM lanes) and the index-Q image as B (N = 128 = token x head columns), the same
// exact block-scaled products as the token-major form. A lane's 64 D columns of a round are then
// the 16 head products of four tokens (4 (warp >> 2) .. + 3) for one centroid row, so the maximum
// over the heads is a register reduction (three-input max.f32), and the maximum over a block's
// four centroids (four adjacent lanes) a 4-lane reduce-scatter that leaves lane l with token
// 4 (warp >> 2) + (l & 3) of the tile's block 8 (warp & 3) + (l >> 2). max is exact and
// order-free, so keys, stores and histogram counts equal the token-major readout's; a group
// maximum (16 blocks = two warps' lane quarters) is reduced into its cleared word by red.max.
// =====================================================================================================================
__device__ __forceinline__ float fmax3_f32(float a, float b, float c) {
  float d;
  asm("max.f32 %0, %1, %2, %3;" : "=f"(d) : "f"(a), "f"(b), "f"(c));
  return d;
}
__device__ __forceinline__ float fmax16_f32(const float (&v)[16]) {
  const float a0 = fmax3_f32(v[0], v[1], v[2]);
  const float a1 = fmax3_f32(v[3], v[4], v[5]);
  const float a2 = fmax3_f32(v[6], v[7], v[8]);
  const float a3 = fmax3_f32(v[9], v[10], v[11]);
  const float a4 = fmax3_f32(v[12], v[13], v[14]);
  return fmaxf(fmax3_f32(a0, a1, a2), fmax3_f32(a3, a4, v[15]));
}
__device__ __forceinline__ void red_relaxed_gpu_max(uint32_t *a, uint32_t v) {
  asm volatile("red.relaxed.gpu.global.max.u32 [%0], %1;" ::"l"(a), "r"(v) : "memory");
}
__device__ __forceinline__ int score_swap_token(int lane, int warp) {
  return 4 * (warp >> 2) + (lane & 3);
}
// The per-token fields of a prepared extended ScoreCta rebound to token t (the private coarse rows
// are on for every warp or for none, so the rebinding keeps that choice).
__device__ __forceinline__ void score_cta_rebind_ext(ScoreCta &sc, const MegaArgs &args,
                                                     uint8_t *arena, uint8_t *scratch, int t,
                                                     int P) {
  sc.p_t = P + t + 1;
  sc.bs_t = (P + t) / kBlockTokens;
  const int C = (sc.p_t + kBlockTokens - 1) / kBlockTokens;
  const ForcePlan fp = force_plan(C, args.idx_force_begin, args.idx_force_end);
  sc.nb = fp.nb;
  sc.ne = fp.ne;
  sc.select_forced = fp.select_forced;
  sc.ghist = reinterpret_cast<uint32_t *>(arena + kHistArenaOff) + t * 256;
  sc.gfine = reinterpret_cast<uint32_t *>(arena + arena::kIdxFineHist) + t * 65536;
  sc.fine_mask = 0xffffu;
  if (sc.chist_s != 0u)
    sc.chist_s = smem_u32(scratch + kScoreCoarseHistOff) + uint32_t(t) * 1024u;
  sc.keys_t =
      reinterpret_cast<uint32_t *>(arena + args.idx_scores_off) + size_t(t) * args.idx_score_stride;
  sc.sum_t = reinterpret_cast<uint32_t *>(arena + args.idx_scores_off +
                                          size_t(kQ) * size_t(args.idx_score_stride) * 4u) +
             size_t(t) * size_t(idx_sum_stride(args.idx_score_stride));
}
__device__ __forceinline__ void score_issue_round_swap(const ScoreCta &sc, uint32_t tmem, int r) {
  constexpr uint32_t kIdesc = idesc_nvf4(kTileKeys);
  static_assert(kTileKeys == kQ * 16, "key-major SCORE: M = N = 128");
  tcgen05_fence_after_sync();
  const uint32_t q = uint32_t(r & 1);
  const uint32_t d = tmem + q * kTmemDStride;
  const uint32_t sf_tile = tmem + kTmemSfbCol + q * kTmemSfbStride, sf_q = tmem + kTmemSfaCol;
  const uint64_t a = q ? sc.bdesc1 : sc.bdesc0, b = sc.adesc;
#pragma unroll
  for (int ks = 0; ks < 2; ++ks)
    umma_nvf4(d, a + kDescKStep * ks, b + kDescKStep * ks, kIdesc, sf_tile + kTmemSfStepCols * ks,
              sf_q + kTmemSfStepCols * ks, ks != 0);
  umma_commit(sc.bar_s + q * 8u);
}
// score_store_and_count_warp for the key-major lane mapping (the shared coarse aggregation is
// tagged by the lane's token).
__device__ __forceinline__ void score_store_and_count_swap(const ScoreCta &sc, float v, int b,
                                                           bool pub, int lane) {
  const bool forced = b < sc.nb || b >= sc.ne;
  const bool valid = b < (sc.p_t + kBlockTokens - 1) / kBlockTokens;
  const uint32_t key = f32_desc_key(v);
  if (pub)
    sc.keys_t[b] = (forced && !sc.select_forced) ? 0xff800000u : key;
  if (!sc.count)
    return;
  const bool cnt = pub && valid && forced == bool(sc.select_forced);
  if (sc.chist_s != 0u) {
    if (cnt)
      red_shared_add(sc.chist_s + (key >> 24) * 4u, 1u);
  } else {
    const uint32_t tag = cnt ? ((uint32_t(lane & 3) << 8) | (key >> 24)) : 0xffffffffu;
    const uint32_t peers = __match_any_sync(kFull, tag);
    if (cnt && __ffs(peers) - 1 == lane)
      red_relaxed_gpu_add(sc.ghist + (key >> 24), uint32_t(__popc(peers)));
  }
  if (cnt)
    red_relaxed_gpu_add(sc.gfine + fine_full_word(key >> 16), 1u);
}
// rd[c][h] = D column 64 (warp >> 2) + 16 c + h (token 4 (warp >> 2) + c, head h) of the warp's
// 32 key lanes for the tile `tile`.
// The head maxima of a key-major readout half (rd[c] = token c's 16 head products) and the rest
// of its readout (centroid reduce-scatter, key store, group maximum) from them.
__device__ __forceinline__ void score_swap_headmax(const float (&rd)[4][16], float (&hm)[4]) {
#pragma unroll
  for (int c = 0; c < 4; ++c)
    hm[c] = fmax16_f32(rd[c]);
}
__device__ __forceinline__ void score_readout_emit_swap(const ScoreCta &sw, const float (&hm)[4],
                                                        int tile, int nblocks, int lane, int warp);
__device__ __forceinline__ void score_readout_finish4_swap(const ScoreCta &sw,
                                                           const float (&rd)[4][16], int tile,
                                                           int nblocks, int lane, int warp) {
  float hm[4];
  score_swap_headmax(rd, hm);
  score_readout_emit_swap(sw, hm, tile, nblocks, lane, warp);
}
__device__ __forceinline__ void score_readout_emit_swap(const ScoreCta &sw, const float (&hm)[4],
                                                        int tile, int nblocks, int lane, int warp) {
  const bool u2 = (lane & 2) != 0, u1 = (lane & 1) != 0;
  float k0 = u2 ? hm[2] : hm[0], k1 = u2 ? hm[3] : hm[1];
  const float s0 = u2 ? hm[0] : hm[2], s1 = u2 ? hm[1] : hm[3];
  k0 = fmaxf(k0, __shfl_xor_sync(kFull, s0, 2));
  k1 = fmaxf(k1, __shfl_xor_sync(kFull, s1, 2));
  const float keep = u1 ? k1 : k0, send = u1 ? k0 : k1;
  float mb = fmaxf(keep, __shfl_xor_sync(kFull, send, 1));
  const int b = tile * (kTileKeys / kRowsPerBlock) + 8 * (warp & 3) + (lane >> 2);
  const float mine = score_zero_lse_v(mb, b < sw.bs_t);
  score_store_and_count_swap(sw, mine, b, b < nblocks, lane);
  static_assert(kIdxSumBlocks == 16 && kTileKeys / kRowsPerBlock == 32,
                "a warp's eight blocks lie in one summary group");
  const bool forced = b < sw.nb || b >= sw.ne;
  uint32_t gk =
      b < nblocks ? ((forced && !sw.select_forced) ? 0xff800000u : f32_desc_key(mine)) : 0u;
  gk = max(gk, __shfl_xor_sync(kFull, gk, 4));
  gk = max(gk, __shfl_xor_sync(kFull, gk, 8));
  gk = max(gk, __shfl_xor_sync(kFull, gk, 16));
  if (lane < 4 && gk != 0u)
    red_relaxed_gpu_max(sw.sum_t + b / kIdxSumBlocks, gk);
}
// Both readout halves of a key-major tile emitted together (sw0 / hm0: tokens 0..3, sw1 / hm1:
// tokens 4..7): the same reductions, stores and group maxima as two score_readout_emit_swap calls,
// with the two halves' shuffle chains interleaved.
__device__ __forceinline__ void score_readout_emit_swap2(const ScoreCta &sw0, const ScoreCta &sw1,
                                                         const float (&hm0)[4],
                                                         const float (&hm1)[4], int tile,
                                                         int nblocks, int lane, int warp) {
  const bool u2 = (lane & 2) != 0, u1 = (lane & 1) != 0;
  float a0 = u2 ? hm0[2] : hm0[0], a1 = u2 ? hm0[3] : hm0[1];
  float c0 = u2 ? hm1[2] : hm1[0], c1 = u2 ? hm1[3] : hm1[1];
  const float as0 = u2 ? hm0[0] : hm0[2], as1 = u2 ? hm0[1] : hm0[3];
  const float cs0 = u2 ? hm1[0] : hm1[2], cs1 = u2 ? hm1[1] : hm1[3];
  a0 = fmaxf(a0, __shfl_xor_sync(kFull, as0, 2));
  a1 = fmaxf(a1, __shfl_xor_sync(kFull, as1, 2));
  c0 = fmaxf(c0, __shfl_xor_sync(kFull, cs0, 2));
  c1 = fmaxf(c1, __shfl_xor_sync(kFull, cs1, 2));
  const float akeep = u1 ? a1 : a0, asend = u1 ? a0 : a1;
  const float ckeep = u1 ? c1 : c0, csend = u1 ? c0 : c1;
  float mba = fmaxf(akeep, __shfl_xor_sync(kFull, asend, 1));
  float mbc = fmaxf(ckeep, __shfl_xor_sync(kFull, csend, 1));
  const int b = tile * (kTileKeys / kRowsPerBlock) + 8 * (warp & 3) + (lane >> 2);
  const float va = score_zero_lse_v(mba, b < sw0.bs_t);
  const float vc = score_zero_lse_v(mbc, b < sw1.bs_t);
  score_store_and_count_swap(sw0, va, b, b < nblocks, lane);
  score_store_and_count_swap(sw1, vc, b, b < nblocks, lane);
  static_assert(kIdxSumBlocks == 16 && kTileKeys / kRowsPerBlock == 32,
                "a warp's eight blocks lie in one summary group");
  const bool fa = b < sw0.nb || b >= sw0.ne, fc = b < sw1.nb || b >= sw1.ne;
  uint32_t ga = b < nblocks ? ((fa && !sw0.select_forced) ? 0xff800000u : f32_desc_key(va)) : 0u;
  uint32_t gc = b < nblocks ? ((fc && !sw1.select_forced) ? 0xff800000u : f32_desc_key(vc)) : 0u;
  ga = max(ga, __shfl_xor_sync(kFull, ga, 4));
  gc = max(gc, __shfl_xor_sync(kFull, gc, 4));
  ga = max(ga, __shfl_xor_sync(kFull, ga, 8));
  gc = max(gc, __shfl_xor_sync(kFull, gc, 8));
  ga = max(ga, __shfl_xor_sync(kFull, ga, 16));
  gc = max(gc, __shfl_xor_sync(kFull, gc, 16));
  if (lane < 4 && ga != 0u)
    red_relaxed_gpu_max(sw0.sum_t + b / kIdxSumBlocks, ga);
  if (lane < 4 && gc != 0u)
    red_relaxed_gpu_max(sw1.sum_t + b / kIdxSumBlocks, gc);
}
__device__ __forceinline__ void score_readout_round_swap(const ScoreCta &sw, uint32_t tmem, int r,
                                                         int tile, int nblocks, int lane,
                                                         int warp) {
  score_readout_wait(sw, r);
  float rd[4][16];
  score_readout_issue4(score_readout_taddr_full(tmem, r, warp), rd);
  tmem_ld_wait();
  score_readout_finish4_swap(sw, rd, tile, nblocks, lane, warp);
  tcgen05_fence_before_sync();
}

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
__device__ __forceinline__ uint32_t block_excl_sum_u32(uint32_t v, uint32_t &total, uint32_t *wsum,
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

template <int kStride = 1>
__device__ __forceinline__ void digit_select_warp_coal(const uint32_t *__restrict__ g, int rank,
                                                       int &out_digit, int &out_rank, int &out_pop,
                                                       int lane) {
  int v[8];
#pragma unroll
  for (int j = 0; j < 8; ++j)
    v[j] = int(__ldcg(g + (32 * j + lane) * kStride));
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

__device__ __forceinline__ void topk_refine(const uint32_t *row, int n, const ForcePlan &fp,
                                            int *hist, int *whist, int *misc, int tid, int lane,
                                            int warp) {
#pragma unroll 1
  for (int shift = 8; shift >= 0; shift -= 8) {
    if (misc[2] >= misc[3])
      break;
    topk_digit_hist(row, n, fp, shift, uint32_t(misc[0]), hist, whist, tid, lane, warp);
    topk_select_digit(hist, misc[2], shift, misc, lane, warp);
  }
}

__device__ __forceinline__ void topk_classify(uint32_t key, uint32_t thr, int shift, bool &sure,
                                              bool &eq) {
  const uint32_t kp = key >> shift;
  sure = kp > thr;
  eq = kp == thr;
}

// Extended rows (C > kIdxLongMinBlocks), one CTA per token. The SCORE pass's coarse and fine
// histograms fix the 16-bit threshold bucket. The listing pass then appends, per warp over a
// contiguous range of ids and in id order, the ids that are surely selected (forced, or a 16-bit
// prefix above the bucket; bit 31 of the id word) and the bucket's members with their keys.
// Normally it reads the group maxima SCORE stored for every kIdxSumBlocks blocks (their first batch
// issued before the histogram selections) and loads only the groups whose maximum reaches the
// bucket or that touch the forced ranges; when a warp's group list overflows it streams the whole
// row instead (a group of four keys classified only when its largest key reaches the bucket). The
// bucket is refined in shared memory by the same 8-bit digit selections topk_refine makes over the
// row, the last digit's ties taken in id order, and the 128 ids are placed in ascending id order by
// ballot scans: ids and order equal those of the full-row passes below, which stay the path when a
// warp's list overflows (or the listed counts disagree with the histograms).
constexpr int kStreamLoads = 12;
constexpr int kSumLoads = 4;
constexpr int kGroupLoads = 4;
constexpr int kStreamCapW = 768;
constexpr int kGroupCapW = 448;
constexpr uint32_t kStreamListOff = 0;
constexpr uint32_t kStreamCntOff = kStreamListOff + uint32_t(kConsumerWarps) * kStreamCapW * 8u;
constexpr uint32_t kStreamGroupOff = kStreamCntOff + 64u * 4u;
constexpr uint32_t kStreamSelBit = 0x80000000u;
static_assert(kStreamGroupOff + uint32_t(kConsumerWarps) * kGroupCapW * 4u <= kHistOff,
              "streaming TopK lists fit below the TOPK histogram words");

__device__ __forceinline__ uint32_t stream_lanemask_lt() {
  uint32_t m;
  asm("mov.u32 %0, %%lanemask_lt;" : "=r"(m));
  return m;
}

// Lists the keys of ids i0 .. i0 + 3 (ids >= iend are skipped) behind the warp's earlier entries,
// lanes in id order (warp-collective).
__device__ __forceinline__ void stream_list_quad(const uint4 &kv, int i0, int iend,
                                                 const ForcePlan &fp, bool radix, uint32_t thr16,
                                                 uint2 *list, int &n, int &ns, int &nc, int lane) {
  const uint32_t key[4] = {kv.x, kv.y, kv.z, kv.w};
  uint32_t ms = 0u, mc = 0u;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int i = i0 + j;
    if (i < iend) {
      if (radix_member(i, fp)) {
        if (radix) {
          const uint32_t kp = key[j] >> 16;
          ms |= (kp > thr16 ? 1u : 0u) << j;
          mc |= (kp == thr16 ? 1u : 0u) << j;
        }
      } else if (!fp.select_forced) {
        ms |= 1u << j;
      }
    }
  }
  const uint32_t fm = ms | mc;
  const int c = __popc(fm);
  int incl = c;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int q = __shfl_up_sync(kFull, incl, o);
    if (lane >= o)
      incl += q;
  }
  int pos = n + incl - c;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    if ((fm >> j) & 1u) {
      if (pos < kStreamCapW)
        list[pos] = make_uint2(uint32_t(i0 + j) | (((ms >> j) & 1u) ? kStreamSelBit : 0u), key[j]);
      ++pos;
    }
  }
  n += __shfl_sync(kFull, incl, 31);
  ns += int(__reduce_add_sync(kFull, uint32_t(__popc(ms))));
  nc += int(__reduce_add_sync(kFull, uint32_t(__popc(mc))));
}

// Group-maximum words of the warp's range: [q0, q1) in uint4 units (four groups each).
struct StreamSumSeg {
  int ng, q0, q1;
};
__device__ __forceinline__ StreamSumSeg stream_sum_seg(int count, int warp) {
  StreamSumSeg g;
  g.ng = (count + kIdxSumBlocks - 1) / kIdxSumBlocks;
  const int nq = (g.ng + 3) >> 2;
  const int segq = ((nq + kConsumerWarps * 32 - 1) / (kConsumerWarps * 32)) * 32;
  g.q0 = warp * segq;
  g.q1 = min(g.q0 + segq, nq);
  return g;
}
__device__ __forceinline__ void stream_sum_prefetch(const uint32_t *__restrict__ sum,
                                                    const StreamSumSeg &g, int lane,
                                                    uint4 (&sv)[kSumLoads]) {
  const uint4 *sum4 = reinterpret_cast<const uint4 *>(sum);
#pragma unroll
  for (int u = 0; u < kSumLoads; ++u) {
    const int q = g.q0 + 32 * u + lane;
    sv[u] = q < g.q1 ? __ldcg(sum4 + q) : make_uint4(0u, 0u, 0u, 0u);
  }
}

// Listing from the group maxima: false (CTA-uniform) when a warp's group list overflows.
__device__ __forceinline__ bool stream_list_by_sum(const uint32_t *__restrict__ row,
                                                   const uint32_t *__restrict__ sum, int count,
                                                   const ForcePlan &fp, bool radix, uint32_t thr16,
                                                   uint8_t *scratch, const StreamSumSeg &gs,
                                                   uint4 (&sv)[kSumLoads], int &n, int &ns, int &nc,
                                                   int lane, int warp) {
  uint2 *list = reinterpret_cast<uint2 *>(scratch + kStreamListOff) + warp * kStreamCapW;
  int *glist = reinterpret_cast<int *>(scratch + kStreamGroupOff) + warp * kGroupCapW;
  int *cnt = reinterpret_cast<int *>(scratch + kStreamCntOff);
  const uint32_t lo = thr16 << 16;
  const uint4 *sum4 = reinterpret_cast<const uint4 *>(sum);
  int nh = 0;
#pragma unroll 1
  for (int qb = gs.q0; qb < gs.q1; qb += 32 * kSumLoads) {
    uint4 nxt[kSumLoads];
#pragma unroll
    for (int u = 0; u < kSumLoads; ++u) {
      const int q = qb + 32 * (kSumLoads + u) + lane;
      nxt[u] = q < gs.q1 ? __ldcg(sum4 + q) : make_uint4(0u, 0u, 0u, 0u);
    }
#pragma unroll
    for (int u = 0; u < kSumLoads; ++u) {
      const int q = qb + 32 * u + lane;
      const int g0 = 4 * q;
      const uint32_t m[4] = {sv[u].x, sv[u].y, sv[u].z, sv[u].w};
      uint32_t hm = 0u;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int g = g0 + j;
        const int e = g * kIdxSumBlocks;
        const bool hit = q < gs.q1 && g < gs.ng &&
                         ((radix && m[j] >= lo) || e < fp.nb || e + kIdxSumBlocks - 1 >= fp.ne);
        hm |= (hit ? 1u : 0u) << j;
      }
      if (!__any_sync(kFull, hm != 0u))
        continue;
      const int c = __popc(hm);
      int incl = c;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int t = __shfl_up_sync(kFull, incl, o);
        if (lane >= o)
          incl += t;
      }
      int pos = nh + incl - c;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if ((hm >> j) & 1u) {
          if (pos < kGroupCapW)
            glist[pos] = g0 + j;
          ++pos;
        }
      }
      nh += __shfl_sync(kFull, incl, 31);
    }
#pragma unroll
    for (int u = 0; u < kSumLoads; ++u)
      sv[u] = nxt[u];
  }
  if (lane == 0)
    cnt[5 * kConsumerWarps + warp] = nh;
  consumer_sync();
  bool over = false;
#pragma unroll
  for (int w = 0; w < kConsumerWarps; ++w)
    over = over || cnt[5 * kConsumerWarps + w] > kGroupCapW;
  if (over)
    return false;
  // The listed groups' keys, kIdxSumBlocks / 4 lanes per group, kGroupLoads groups per lane batch.
  const uint4 *row4 = reinterpret_cast<const uint4 *>(row);
  constexpr int kQuads = kIdxSumBlocks / 4;
  constexpr int kGroupsPerPass = 32 / kQuads;
#pragma unroll 1
  for (int it = 0; it < nh; it += kGroupsPerPass * kGroupLoads) {
    uint4 kv[kGroupLoads];
    int ia[kGroupLoads];
#pragma unroll
    for (int u = 0; u < kGroupLoads; ++u) {
      const int gi = it + kGroupsPerPass * u + lane / kQuads;
      kv[u] = make_uint4(0u, 0u, 0u, 0u);
      ia[u] = count;
      if (gi < nh) {
        const int i0 = glist[gi] * kIdxSumBlocks + 4 * (lane % kQuads);
        if (i0 < count) {
          ia[u] = i0;
          kv[u] = __ldcg(row4 + (i0 >> 2));
        }
      }
    }
#pragma unroll
    for (int u = 0; u < kGroupLoads; ++u)
      stream_list_quad(kv[u], ia[u], count, fp, radix, thr16, list, n, ns, nc, lane);
  }
  return true;
}

// Listing from the whole row (the warp's contiguous range of uint4 words).
__device__ __forceinline__ void stream_list_by_row(const uint32_t *__restrict__ row, int count,
                                                   const ForcePlan &fp, bool radix, uint32_t thr16,
                                                   uint8_t *scratch, int &n, int &ns, int &nc,
                                                   int lane, int warp) {
  uint2 *list = reinterpret_cast<uint2 *>(scratch + kStreamListOff) + warp * kStreamCapW;
  const uint32_t lo = thr16 << 16;
  const int nvec = (count + 3) >> 2;
  const int segv = ((nvec + kConsumerWarps * 32 - 1) / (kConsumerWarps * 32)) * 32;
  const int v0 = warp * segv;
  const int v1 = min(v0 + segv, nvec);
  const int iend = min(4 * v1, count);
  const uint4 *row4 = reinterpret_cast<const uint4 *>(row);
  uint4 cur[kStreamLoads];
#pragma unroll
  for (int u = 0; u < kStreamLoads; ++u) {
    const int v = v0 + 32 * u + lane;
    cur[u] = v < v1 ? __ldcg(row4 + v) : make_uint4(0u, 0u, 0u, 0u);
  }
#pragma unroll 1
  for (int vb = v0; vb < v1; vb += 32 * kStreamLoads) {
    uint4 nxt[kStreamLoads];
#pragma unroll
    for (int u = 0; u < kStreamLoads; ++u) {
      const int v = vb + 32 * (kStreamLoads + u) + lane;
      nxt[u] = v < v1 ? __ldcg(row4 + v) : make_uint4(0u, 0u, 0u, 0u);
    }
    // A batch inside the range and clear of the forced ranges holds radix members only.
    const bool bulk = !fp.select_forced && 4 * vb >= fp.nb &&
                      4 * (vb + 32 * kStreamLoads) <= fp.ne && vb + 32 * kStreamLoads <= v1;
#pragma unroll
    for (int u = 0; u < kStreamLoads; ++u) {
      const int i0 = 4 * (vb + 32 * u + lane);
      const uint32_t kmax = max(max(cur[u].x, cur[u].y), max(cur[u].z, cur[u].w));
      const bool reach = radix && kmax >= lo;
      const bool maybe = bulk ? reach : (i0 < iend && (reach || i0 < fp.nb || i0 + 3 >= fp.ne));
      if (!__any_sync(kFull, maybe))
        continue;
      stream_list_quad(cur[u], i0, iend, fp, radix, thr16, list, n, ns, nc, lane);
    }
#pragma unroll
    for (int u = 0; u < kStreamLoads; ++u)
      cur[u] = nxt[u];
  }
}

// Whether the 32 list entries [p0, p0 + 32) of a warp are selected (warp-collective); eqr counts
// the bucket keys equal to the final threshold before the chunk in id order and is advanced.
__device__ __forceinline__ bool stream_entry_selected(const uint2 *list, int n, int p0,
                                                      uint32_t thr, int shift, int equal_needed,
                                                      bool take_all_equal, int &eqr, uint32_t lt,
                                                      int lane, int &id) {
  const int p = p0 + lane;
  bool sel = false, eq = false;
  id = 0;
  if (p < n) {
    const uint2 en = list[p];
    id = int(en.x & ~kStreamSelBit);
    if (en.x & kStreamSelBit) {
      sel = true;
    } else {
      const uint32_t kp = en.y >> shift;
      sel = kp > thr;
      eq = kp == thr;
    }
  }
  const uint32_t eb = __ballot_sync(kFull, eq);
  if (eq)
    sel = take_all_equal || eqr + __popc(eb & lt) < equal_needed;
  eqr += __popc(eb);
  return sel;
}

// kBySum: list from the group maxima (sv holds their first batch), else from the whole row.
template <bool kBySum>
__device__ __forceinline__ bool
topk_stream_fast(const uint32_t *__restrict__ row, const uint32_t *__restrict__ sum, int count,
                 const ForcePlan &fp, int needed, uint8_t *scratch, int *hist, int *whist,
                 int *misc, int *ids, const StreamSumSeg &gs, uint4 (&sv)[kSumLoads], int tid,
                 int lane, int warp) {
  const bool radix = needed > 0;
  const int m0 = misc[0], m1 = misc[1], m2 = misc[2], m3 = misc[3];
  const uint32_t thr16 = uint32_t(m0);
  if (radix && m3 > kConsumerWarps * (kStreamCapW - kTopK))
    return false;
  uint2 *list = reinterpret_cast<uint2 *>(scratch + kStreamListOff) + warp * kStreamCapW;
  int *cnt = reinterpret_cast<int *>(scratch + kStreamCntOff);
  const uint32_t lt = stream_lanemask_lt();
  int n = 0, ns = 0, nc = 0;
  if constexpr (kBySum) {
    if (!stream_list_by_sum(row, sum, count, fp, radix, thr16, scratch, gs, sv, n, ns, nc, lane,
                            warp))
      return false;
  } else {
    stream_list_by_row(row, count, fp, radix, thr16, scratch, n, ns, nc, lane, warp);
  }
  if (lane == 0) {
    cnt[warp] = n;
    cnt[kConsumerWarps + warp] = ns;
    cnt[2 * kConsumerWarps + warp] = nc;
  }
  consumer_sync();
  int tot_s = 0, tot_c = 0;
  bool over = false;
#pragma unroll
  for (int w = 0; w < kConsumerWarps; ++w) {
    over = over || cnt[w] > kStreamCapW;
    tot_s += cnt[kConsumerWarps + w];
    tot_c += cnt[2 * kConsumerWarps + w];
  }
  if (over || (radix ? (tot_c != m3 || tot_s + m2 != kTopK) : tot_s != kTopK)) {
    consumer_sync();
    return false;
  }
  const int n_w = cnt[warp];
  if (radix) {
#pragma unroll 1
    for (int shift = 8; shift >= 0; shift -= 8) {
      if (misc[2] >= misc[3])
        break;
      const uint32_t prefix = uint32_t(misc[0]);
      uint4 *whist4 = reinterpret_cast<uint4 *>(whist);
      whist4[tid] = make_uint4(0u, 0u, 0u, 0u);
      whist4[tid + kConsumerThreads] = make_uint4(0u, 0u, 0u, 0u);
      consumer_sync();
      int *wh = whist + warp * 256;
#pragma unroll 1
      for (int p = lane; p < n_w; p += 32) {
        const uint2 en = list[p];
        if (!(en.x & kStreamSelBit) && (en.y >> (shift + 8)) == prefix)
          atomicAdd(wh + int((en.y >> shift) & 255u), 1);
      }
      consumer_sync();
      int total = 0;
#pragma unroll
      for (int w = 0; w < kConsumerWarps; ++w)
        total += whist[w * 256 + tid];
      hist[tid] = total;
      consumer_sync();
      topk_select_digit(hist, misc[2], shift, misc, lane, warp);
    }
  }
  const uint32_t thr = uint32_t(misc[0]);
  const int shift = misc[1];
  const int equal_needed = max(misc[2], 0);
  const bool take_all_equal = equal_needed >= misc[3];
  // Bucket keys equal to the final threshold, per warp.
  int neq = 0;
#pragma unroll 1
  for (int p0 = 0; p0 < n_w; p0 += 32) {
    const int p = p0 + lane;
    bool eq = false;
    if (p < n_w) {
      const uint2 en = list[p];
      eq = !(en.x & kStreamSelBit) && (en.y >> shift) == thr;
    }
    neq += __popc(__ballot_sync(kFull, eq));
  }
  if (lane == 0)
    cnt[3 * kConsumerWarps + warp] = neq;
  consumer_sync();
  int eq0 = 0;
  for (int w = 0; w < warp; ++w)
    eq0 += cnt[3 * kConsumerWarps + w];
  // Selected entries per warp.
  int nsel = 0;
  {
    int eqr = eq0;
#pragma unroll 1
    for (int p0 = 0; p0 < n_w; p0 += 32) {
      int id;
      const bool sel = stream_entry_selected(list, n_w, p0, thr, shift, equal_needed,
                                             take_all_equal, eqr, lt, lane, id);
      nsel += __popc(__ballot_sync(kFull, sel));
    }
  }
  if (lane == 0)
    cnt[4 * kConsumerWarps + warp] = nsel;
  consumer_sync();
  int slot0 = 0, total_sel = 0;
#pragma unroll
  for (int w = 0; w < kConsumerWarps; ++w) {
    const int c = cnt[4 * kConsumerWarps + w];
    slot0 += w < warp ? c : 0;
    total_sel += c;
  }
  if (total_sel != kTopK) {
    // Not reachable with consistent histograms: restore the 16-bit selection for the row passes.
    consumer_sync();
    if (tid == 0) {
      misc[0] = m0;
      misc[1] = m1;
      misc[2] = m2;
      misc[3] = m3;
    }
    consumer_sync();
    return false;
  }
  {
    int eqr = eq0;
#pragma unroll 1
    for (int p0 = 0; p0 < n_w; p0 += 32) {
      int id;
      const bool sel = stream_entry_selected(list, n_w, p0, thr, shift, equal_needed,
                                             take_all_equal, eqr, lt, lane, id);
      const uint32_t sb = __ballot_sync(kFull, sel);
      if (sel)
        ids[slot0 + __popc(sb & lt)] = id;
      slot0 += __popc(sb);
    }
  }
  consumer_sync();
  return true;
}

// Long-history TopK without SCORE histograms (every token of the call has C > kIdxLongMinBlocks).
// A pure group lies inside the radix range [nb, ne): its stored maximum is a radix key. The
// `needed` largest pure maxima are distinct radix keys, so the needed-th largest radix key is at
// least the needed-th largest pure maximum; with lo16 a 16-bit prefix at or below that maximum,
// every key the selection can take lies in a group whose maximum reaches lo16 << 16 or that
// touches the forced ranges. Those groups are listed (forced ids marked selected, radix keys with
// a prefix >= lo16 kept with their keys), the threshold's 16-bit prefix is selected among the
// listed keys by their distance below the largest one, and the bucket is refined and placed as in
// topk_stream_fast: ids and order equal those of the full-row passes, which remain the fallback.

// Lists the forced ids (bit 31) and the radix members with a 16-bit prefix >= lo16 of ids
// i0 .. i0 + 3 (ids >= iend skipped) behind the warp's earlier entries, lanes in id order.
__device__ __forceinline__ void stream_cand_quad(const uint4 &kv, int i0, int iend,
                                                 const ForcePlan &fp, uint32_t lo16, uint2 *list,
                                                 int &n, int &ns, int &nc, uint32_t &kmax,
                                                 int lane) {
  const uint32_t key[4] = {kv.x, kv.y, kv.z, kv.w};
  uint32_t ms = 0u, mc = 0u;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int i = i0 + j;
    if (i < iend) {
      if (radix_member(i, fp)) {
        if ((key[j] >> 16) >= lo16) {
          mc |= 1u << j;
          kmax = max(kmax, key[j]);
        }
      } else if (!fp.select_forced) {
        ms |= 1u << j;
      }
    }
  }
  const uint32_t fm = ms | mc;
  const int c = __popc(fm);
  int incl = c;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int q = __shfl_up_sync(kFull, incl, o);
    if (lane >= o)
      incl += q;
  }
  int pos = n + incl - c;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    if ((fm >> j) & 1u) {
      if (pos < kStreamCapW)
        list[pos] = make_uint2(uint32_t(i0 + j) | (((ms >> j) & 1u) ? kStreamSelBit : 0u), key[j]);
      ++pos;
    }
  }
  n += __shfl_sync(kFull, incl, 31);
  ns += int(__reduce_add_sync(kFull, uint32_t(__popc(ms))));
  nc += int(__reduce_add_sync(kFull, uint32_t(__popc(mc))));
}

// Listing from the group maxima (sv holds the warp's first batch): false (CTA-uniform) when a
// warp's group list overflows.
__device__ __forceinline__ bool
stream_list_cand_by_sum(const uint32_t *__restrict__ row, const uint32_t *__restrict__ sum,
                        int count, const ForcePlan &fp, uint32_t lo16, uint8_t *scratch,
                        const StreamSumSeg &gs, uint4 (&sv)[kSumLoads], int &n, int &ns, int &nc,
                        uint32_t &kmax, int lane, int warp) {
  uint2 *list = reinterpret_cast<uint2 *>(scratch + kStreamListOff) + warp * kStreamCapW;
  int *glist = reinterpret_cast<int *>(scratch + kStreamGroupOff) + warp * kGroupCapW;
  int *cnt = reinterpret_cast<int *>(scratch + kStreamCntOff);
  const uint32_t lo = lo16 << 16;
  const uint4 *sum4 = reinterpret_cast<const uint4 *>(sum);
  int nh = 0;
#pragma unroll 1
  for (int qb = gs.q0; qb < gs.q1; qb += 32 * kSumLoads) {
    uint4 nxt[kSumLoads];
#pragma unroll
    for (int u = 0; u < kSumLoads; ++u) {
      const int q = qb + 32 * (kSumLoads + u) + lane;
      nxt[u] = q < gs.q1 ? __ldcg(sum4 + q) : make_uint4(0u, 0u, 0u, 0u);
    }
#pragma unroll
    for (int u = 0; u < kSumLoads; ++u) {
      const int q = qb + 32 * u + lane;
      const int g0 = 4 * q;
      const uint32_t m[4] = {sv[u].x, sv[u].y, sv[u].z, sv[u].w};
      uint32_t hm = 0u;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int g = g0 + j;
        const int e = g * kIdxSumBlocks;
        const bool hit =
            q < gs.q1 && g < gs.ng && (m[j] >= lo || e < fp.nb || e + kIdxSumBlocks - 1 >= fp.ne);
        hm |= (hit ? 1u : 0u) << j;
      }
      if (!__any_sync(kFull, hm != 0u))
        continue;
      const int c = __popc(hm);
      int incl = c;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int t = __shfl_up_sync(kFull, incl, o);
        if (lane >= o)
          incl += t;
      }
      int pos = nh + incl - c;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if ((hm >> j) & 1u) {
          if (pos < kGroupCapW)
            glist[pos] = g0 + j;
          ++pos;
        }
      }
      nh += __shfl_sync(kFull, incl, 31);
    }
#pragma unroll
    for (int u = 0; u < kSumLoads; ++u)
      sv[u] = nxt[u];
  }
  if (lane == 0)
    cnt[5 * kConsumerWarps + warp] = nh;
  consumer_sync();
  bool over = false;
#pragma unroll
  for (int w = 0; w < kConsumerWarps; ++w)
    over = over || cnt[5 * kConsumerWarps + w] > kGroupCapW;
  if (over)
    return false;
  const uint4 *row4 = reinterpret_cast<const uint4 *>(row);
  constexpr int kQuads = kIdxSumBlocks / 4;
  constexpr int kGroupsPerPass = 32 / kQuads;
#pragma unroll 1
  for (int it = 0; it < nh; it += kGroupsPerPass * kGroupLoads) {
    uint4 kv[kGroupLoads];
    int ia[kGroupLoads];
#pragma unroll
    for (int u = 0; u < kGroupLoads; ++u) {
      const int gi = it + kGroupsPerPass * u + lane / kQuads;
      kv[u] = make_uint4(0u, 0u, 0u, 0u);
      ia[u] = count;
      if (gi < nh) {
        const int i0 = glist[gi] * kIdxSumBlocks + 4 * (lane % kQuads);
        if (i0 < count) {
          ia[u] = i0;
          kv[u] = __ldcg(row4 + (i0 >> 2));
        }
      }
    }
#pragma unroll
    for (int u = 0; u < kGroupLoads; ++u)
      stream_cand_quad(kv[u], ia[u], count, fp, lo16, list, n, ns, nc, kmax, lane);
  }
  return true;
}

// Sum of the eight warp histograms into hist, then (warp 0) the digit of the rank-th largest
// key: misc[4] = digit, misc[5] = rank inside it, misc[6] = its population (CTA-wide).
__device__ __forceinline__ void stream_hist_select(int *hist, const int *whist, int rank, int *misc,
                                                   int tid, int lane, int warp) {
  int total = 0;
#pragma unroll
  for (int w = 0; w < kConsumerWarps; ++w)
    total += whist[w * 256 + tid];
  hist[tid] = total;
  consumer_sync();
  if (warp == 0) {
    int d, r;
    digit_select_warp(hist, rank, d, r, lane);
    if (lane == 0) {
      misc[4] = d;
      misc[5] = r;
      misc[6] = hist[d];
    }
  }
  consumer_sync();
}

// needed > 0, !fp.select_forced. False (CTA-uniform, behind a CTA barrier) sends the token to
// the full-row passes.
__device__ __forceinline__ bool
topk_stream_groupmax(const uint32_t *__restrict__ row, const uint32_t *__restrict__ sum, int count,
                     const ForcePlan &fp, int needed, uint8_t *scratch, int *hist, int *whist,
                     int *misc, int *ids, const StreamSumSeg &gs, uint4 (&sv)[kSumLoads], int tid,
                     int lane, int warp) {
  uint2 *list = reinterpret_cast<uint2 *>(scratch + kStreamListOff) + warp * kStreamCapW;
  int *cnt = reinterpret_cast<int *>(scratch + kStreamCntOff);
  const uint32_t lt = stream_lanemask_lt();
  const uint4 *sum4 = reinterpret_cast<const uint4 *>(sum);
  const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
  uint4 *whist4 = reinterpret_cast<uint4 *>(whist);
  int *wh = whist + warp * 256;

  // The largest pure-group maximum and the number of pure groups.
  whist4[tid] = zero;
  whist4[tid + kConsumerThreads] = zero;
  uint32_t gmax = 0u;
  int npure = 0;
#pragma unroll 1
  for (int qb = gs.q0; qb < gs.q1; qb += 32 * kSumLoads) {
#pragma unroll
    for (int u = 0; u < kSumLoads; ++u) {
      const int q = qb + 32 * u + lane;
      const uint4 v = qb == gs.q0 ? sv[u] : (q < gs.q1 ? __ldcg(sum4 + q) : zero);
      const uint32_t m[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int e = (4 * q + j) * kIdxSumBlocks;
        if (q < gs.q1 && e >= fp.nb && e + kIdxSumBlocks <= fp.ne) {
          gmax = max(gmax, m[j]);
          ++npure;
        }
      }
    }
  }
  gmax = __reduce_max_sync(kFull, gmax);
  npure = int(__reduce_add_sync(kFull, uint32_t(npure)));
  if (lane == 0) {
    cnt[6 * kConsumerWarps + warp] = int(gmax);
    cnt[7 * kConsumerWarps + warp] = npure;
  }
  consumer_sync();
  uint32_t top = 0u;
  int tot_pure = 0;
#pragma unroll
  for (int w = 0; w < kConsumerWarps; ++w) {
    top = max(top, uint32_t(cnt[6 * kConsumerWarps + w]));
    tot_pure += cnt[7 * kConsumerWarps + w];
  }
  if (tot_pure < needed || top == 0u)
    return false;
  // The pure maxima by 16-bit prefix distance below the largest (bin 255 - d; d >= 255 in bin 0).
  const uint32_t top16 = top >> 16;
#pragma unroll 1
  for (int qb = gs.q0; qb < gs.q1; qb += 32 * kSumLoads) {
#pragma unroll
    for (int u = 0; u < kSumLoads; ++u) {
      const int q = qb + 32 * u + lane;
      const uint4 v = qb == gs.q0 ? sv[u] : (q < gs.q1 ? __ldcg(sum4 + q) : zero);
      const uint32_t m[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int e = (4 * q + j) * kIdxSumBlocks;
        if (q < gs.q1 && e >= fp.nb && e + kIdxSumBlocks <= fp.ne) {
          const uint32_t d = top16 - (m[j] >> 16);
          atomicAdd(wh + int(d >= 255u ? 0u : 255u - d), 1);
        }
      }
    }
  }
  consumer_sync();
  stream_hist_select(hist, whist, needed, misc, tid, lane, warp);
  const int da = misc[4];
  if (da <= 0)
    return false;
  const uint32_t lo16 = top16 - uint32_t(255 - da);

  int n = 0, ns = 0, nc = 0;
  uint32_t kmax = 0u;
  if (!stream_list_cand_by_sum(row, sum, count, fp, lo16, scratch, gs, sv, n, ns, nc, kmax, lane,
                               warp))
    return false;
  kmax = __reduce_max_sync(kFull, kmax);
  if (lane == 0) {
    cnt[warp] = n;
    cnt[kConsumerWarps + warp] = ns;
    cnt[2 * kConsumerWarps + warp] = nc;
    cnt[6 * kConsumerWarps + warp] = int(kmax);
  }
  whist4[tid] = zero;
  whist4[tid + kConsumerThreads] = zero;
  consumer_sync();
  int tot_s = 0, tot_c = 0;
  bool over = false;
  uint32_t ktop = 0u;
#pragma unroll
  for (int w = 0; w < kConsumerWarps; ++w) {
    over = over || cnt[w] > kStreamCapW;
    tot_s += cnt[kConsumerWarps + w];
    tot_c += cnt[2 * kConsumerWarps + w];
    ktop = max(ktop, uint32_t(cnt[6 * kConsumerWarps + w]));
  }
  if (over || tot_s != fp.forced || tot_c < needed)
    return false;
  const int n_w = cnt[warp];
  // The threshold's 16-bit prefix among the listed keys (all >= lo16 << 16, the largest ktop).
  const uint32_t ktop16 = ktop >> 16;
#pragma unroll 1
  for (int p = lane; p < n_w; p += 32) {
    const uint2 en = list[p];
    if (!(en.x & kStreamSelBit)) {
      const uint32_t d = ktop16 - (en.y >> 16);
      atomicAdd(wh + int(d >= 255u ? 0u : 255u - d), 1);
    }
  }
  consumer_sync();
  stream_hist_select(hist, whist, needed, misc, tid, lane, warp);
  if (misc[4] <= 0)
    return false;
  if (tid == 0) {
    misc[0] = int(ktop16 - uint32_t(255 - misc[4]));
    misc[1] = 16;
    misc[2] = misc[5];
    misc[3] = misc[6];
  }
  consumer_sync();
#pragma unroll 1
  for (int shift = 8; shift >= 0; shift -= 8) {
    if (misc[2] >= misc[3])
      break;
    const uint32_t prefix = uint32_t(misc[0]);
    whist4[tid] = zero;
    whist4[tid + kConsumerThreads] = zero;
    consumer_sync();
#pragma unroll 1
    for (int p = lane; p < n_w; p += 32) {
      const uint2 en = list[p];
      if (!(en.x & kStreamSelBit) && (en.y >> (shift + 8)) == prefix)
        atomicAdd(wh + int((en.y >> shift) & 255u), 1);
    }
    consumer_sync();
    int total = 0;
#pragma unroll
    for (int w = 0; w < kConsumerWarps; ++w)
      total += whist[w * 256 + tid];
    hist[tid] = total;
    consumer_sync();
    topk_select_digit(hist, misc[2], shift, misc, lane, warp);
  }
  const uint32_t thr = uint32_t(misc[0]);
  const int shift = misc[1];
  const int equal_needed = max(misc[2], 0);
  const bool take_all_equal = equal_needed >= misc[3];
  int neq = 0;
#pragma unroll 1
  for (int p0 = 0; p0 < n_w; p0 += 32) {
    const int p = p0 + lane;
    bool eq = false;
    if (p < n_w) {
      const uint2 en = list[p];
      eq = !(en.x & kStreamSelBit) && (en.y >> shift) == thr;
    }
    neq += __popc(__ballot_sync(kFull, eq));
  }
  if (lane == 0)
    cnt[3 * kConsumerWarps + warp] = neq;
  consumer_sync();
  int eq0 = 0;
  for (int w = 0; w < warp; ++w)
    eq0 += cnt[3 * kConsumerWarps + w];
  int nsel = 0;
  {
    int eqr = eq0;
#pragma unroll 1
    for (int p0 = 0; p0 < n_w; p0 += 32) {
      int id;
      const bool sel = stream_entry_selected(list, n_w, p0, thr, shift, equal_needed,
                                             take_all_equal, eqr, lt, lane, id);
      nsel += __popc(__ballot_sync(kFull, sel));
    }
  }
  if (lane == 0)
    cnt[4 * kConsumerWarps + warp] = nsel;
  consumer_sync();
  int slot0 = 0, total_sel = 0;
#pragma unroll
  for (int w = 0; w < kConsumerWarps; ++w) {
    const int c = cnt[4 * kConsumerWarps + w];
    slot0 += w < warp ? c : 0;
    total_sel += c;
  }
  if (total_sel != kTopK) {
    consumer_sync();
    return false;
  }
  {
    int eqr = eq0;
#pragma unroll 1
    for (int p0 = 0; p0 < n_w; p0 += 32) {
      int id;
      const bool sel = stream_entry_selected(list, n_w, p0, thr, shift, equal_needed,
                                             take_all_equal, eqr, lt, lane, id);
      const uint32_t sb = __ballot_sync(kFull, sel);
      if (sel)
        ids[slot0 + __popc(sb & lt)] = id;
      slot0 += __popc(sb);
    }
  }
  consumer_sync();
  return true;
}

__device__ __noinline__ void topk_select_streaming(const MegaArgs &args, uint8_t *arena, int cta,
                                                   const uint32_t *__restrict__ scores_t, int t,
                                                   int count, int fb, int fe, uint8_t *scratch,
                                                   int tid, int lane, int warp) {
  int *hist = reinterpret_cast<int *>(scratch + kHistOff);
  int *whist = reinterpret_cast<int *>(scratch + kWHistOff);
  int *ids = reinterpret_cast<int *>(scratch + kIdsOff);
  int *misc = reinterpret_cast<int *>(scratch + kMiscOff);
  uint32_t *wsum = reinterpret_cast<uint32_t *>(misc + 8);
  const ForcePlan fp = force_plan(count, fb, fe);
  const int needed = fp.rank;
  const uint32_t *sum_t =
      reinterpret_cast<const uint32_t *>(arena + args.idx_scores_off +
                                         size_t(kQ) * size_t(args.idx_score_stride) * 4u) +
      size_t(t) * size_t(idx_sum_stride(args.idx_score_stride));
  const StreamSumSeg gs = stream_sum_seg(count, warp);
  uint4 sv[kSumLoads];
  stream_sum_prefetch(sum_t, gs, lane, sv);
  if (tid == 0) {
    misc[0] = 0;
    misc[1] = 16;
    misc[2] = needed;
    misc[3] = 0;
  }
  consumer_sync();
  if (needed == 0) {
    if (topk_stream_fast<true>(scores_t, sum_t, count, fp, needed, scratch, hist, whist, misc, ids,
                               gs, sv, tid, lane, warp))
      return;
  } else if (!fp.select_forced) {
    if (topk_stream_groupmax(scores_t, sum_t, count, fp, needed, scratch, hist, whist, misc, ids,
                             gs, sv, tid, lane, warp))
      return;
  }
  // Full-row passes: the 8-bit digit selections of the threshold from the row itself.
  consumer_sync();
  if (tid == 0) {
    misc[0] = 0;
    misc[1] = 16;
    misc[2] = needed;
    misc[3] = 0;
  }
  consumer_sync();
  if (needed > 0) {
    topk_digit_hist(scores_t, count, fp, 24, 0u, hist, whist, tid, lane, warp);
    topk_select_digit(hist, needed, 24, misc, lane, warp);
    if (misc[2] < misc[3]) {
      topk_digit_hist(scores_t, count, fp, 16, uint32_t(misc[0]), hist, whist, tid, lane, warp);
      topk_select_digit(hist, misc[2], 16, misc, lane, warp);
    }
    topk_refine(scores_t, count, fp, hist, whist, misc, tid, lane, warp);
  }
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

__device__ __forceinline__ void topk_pass12_compact(const uint32_t *__restrict__ ghist,
                                                    const uint32_t *row, int count,
                                                    const ForcePlan &fp, int needed,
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
      topk_digit_hist(row, count, fp, 16, uint32_t(misc[0]), hist, whist, tid, lane, warp);
      topk_select_digit(hist, misc[2], 16, misc, lane, warp);
    }
  }
}

__device__ __forceinline__ void topk_stage_fine_compact(const uint8_t *arena, int t, uint32_t bar,
                                                        uint8_t *scratch) {
  bulk_g2s(smem_u32(scratch + kFineStageOff),
           arena + arena::kIdxFineHist + size_t(t) * kFineCompactTokBytes, kFineCompactTokBytes,
           bar);
}

template <bool kWarpAcquire>
__device__ __forceinline__ void topk_select(const MegaArgs &args, uint8_t *arena, int cta,
                                            const uint32_t *__restrict__ scores_t, int t, int count,
                                            int fb, int fe, uint8_t *scratch, uint32_t epoch,
                                            int tid, int lane, int warp) {
  const uint32_t *row = reinterpret_cast<const uint32_t *>(scratch + kKeysOff);
  int *hist = reinterpret_cast<int *>(scratch + kHistOff);
  int *whist = reinterpret_cast<int *>(scratch + kWHistOff);
  int *ids = reinterpret_cast<int *>(scratch + kIdsOff);
  int *misc = reinterpret_cast<int *>(scratch + kMiscOff);
  uint32_t *wsum = reinterpret_cast<uint32_t *>(misc + 8);
  uint32_t *ghist = reinterpret_cast<uint32_t *>(arena + kHistArenaOff) + t * 256;
  const ForcePlan fp = force_plan(count, fb, fe);
  const int needed = fp.rank;
  if constexpr (kWarpAcquire) {

    if (warp == 0) {
      if (lane == 0) {
        misc[0] = 0;
        misc[1] = 16;
        misc[2] = needed;
        misc[3] = 0;
        misc[5] = 0;
        mbar_init(smem_u32(misc + 18), 1);
        mbar_fence_init();
        Counter::at(arena, kCntScoreDone).spin(uint32_t(kGrid) * epoch);
      }
      __syncwarp();
    }
  }
  if (tid == 0) {
    const uint32_t bar = smem_u32(misc + 18);
    if constexpr (!kWarpAcquire) {
      misc[0] = 0;
      misc[1] = 16;
      misc[2] = needed;
      misc[3] = 0;
    }

    fence_proxy_async_global();
    if constexpr (!kWarpAcquire) {
      mbar_init(bar, 1);
      mbar_fence_init();
    }
    const uint32_t bytes = (uint32_t(count) * 4u + 15u) & ~15u;
    if constexpr (kWarpAcquire) {
      mbar_arrive_expect_tx(bar, bytes + kFineCompactTokBytes);
      bulk_g2s(smem_u32(scratch + kKeysOff), scores_t, bytes, bar);
      topk_stage_fine_compact(arena, t, bar, scratch);
    } else {
      mbar_arrive_expect_tx(bar, bytes);
      bulk_g2s(smem_u32(scratch + kKeysOff), scores_t, bytes, bar);
    }
  }
  bool fast = false;
  fast = true;
  if (fast) {

    if constexpr (kWarpAcquire) {
      topk_pass12_compact(ghist, row, count, fp, needed, scratch, hist, whist, misc, tid, lane,
                          warp);
    } else {
      if (warp == 0 && needed > 0) {
        int d1, r1, pop1;
        digit_select_warp_coal(ghist, needed, d1, r1, pop1, lane);
        const uint32_t *fine = reinterpret_cast<const uint32_t *>(arena + arena::kIdxFineHist) +
                               size_t(t) * 65536 + uint32_t(d1);
        int d2, r2, pop2;
        digit_select_warp_coal<256>(fine, r1, d2, r2, pop2, lane);
        if (lane == 0) {
          misc[0] = (d1 << 8) | d2;
          misc[1] = 16;
          misc[2] = r2;
          misc[3] = pop2;
        }
      }
      if (tid == 0)
        mbar_wait(smem_u32(misc + 18), 0u);
      consumer_sync();
    }
    if (needed > 0)
      topk_refine(row, count, fp, hist, whist, misc, tid, lane, warp);
  } else {

    hist[tid] = int(__ldcg(ghist + tid));
    consumer_sync();
    if (needed > 0) {
      topk_select_digit(hist, needed, 24, misc, lane, warp);
    }

    int fine_cnt = 0;
    if (needed > 0)
      fine_cnt = int(__ldcg(reinterpret_cast<const uint32_t *>(arena + arena::kIdxFineHist) +
                            t * 65536 + fine_full_word((uint32_t(misc[0]) << 8) | uint32_t(tid))));

    if (tid == 0)
      mbar_wait(smem_u32(misc + 18), 0u);
    consumer_sync();
    if (needed > 0) {
      hist[tid] = fine_cnt;
      consumer_sync();
      topk_select_digit(hist, misc[2], 16, misc, lane, warp);
      topk_refine(row, count, fp, hist, whist, misc, tid, lane, warp);
    }
  }
  const uint32_t thr = uint32_t(misc[0]);
  const int shift = misc[1];
  const int equal_needed = max(misc[2], 0);
  const bool take_all_equal = equal_needed >= misc[3];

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

template <bool kWarpAcquire>
__device__ __forceinline__ void
topk_select_quarter(const MegaArgs &args, uint8_t *arena, int cta,
                    const uint32_t *__restrict__ scores_t, int t, int count, int fb, int fe,
                    uint8_t *scratch, uint32_t epoch, int q0, int q1, int qq, int *ids_g,
                    int *len_g, int tid, int lane, int warp, bool staged = false) {
  const uint32_t *row = reinterpret_cast<const uint32_t *>(scratch + kKeysOff);
  int *hist = reinterpret_cast<int *>(scratch + kHistOff);
  int *whist = reinterpret_cast<int *>(scratch + kWHistOff);
  int *misc = reinterpret_cast<int *>(scratch + kMiscOff);
  uint32_t *wsum = reinterpret_cast<uint32_t *>(misc + 8);
  const uint32_t *ghist = reinterpret_cast<const uint32_t *>(arena + kHistArenaOff) + t * 256;

  int *ids_s = reinterpret_cast<int *>(scratch + kIdsOff);
  const ForcePlan fp = force_plan(count, fb, fe);
  const int needed = fp.rank;
  const int qn = q1 - q0;
  if (staged) {
    if (tid == 0) {
      misc[26] = 0;
      misc[27] = 0;
    }
    consumer_sync();
  } else {
    if constexpr (kWarpAcquire) {

      if (warp == 0) {
        if (lane == 0) {
          misc[0] = 0;
          misc[1] = 16;
          misc[2] = needed;
          misc[3] = 0;
          misc[5] = 0;
          misc[26] = 0;
          misc[27] = 0;
          mbar_init(smem_u32(misc + 18), 1);
          mbar_fence_init();
          Counter::at(arena, kCntScoreDone).spin(uint32_t(kGrid) * epoch);
        }
        __syncwarp();
      }
    }
    if (tid == 0) {
      if constexpr (!kWarpAcquire) {
        misc[0] = 0;
        misc[1] = 16;
        misc[2] = needed;
        misc[3] = 0;
        misc[26] = 0;
        misc[27] = 0;
      }

      fence_proxy_async_global();
      const uint32_t bar = smem_u32(misc + 18);
      if constexpr (!kWarpAcquire) {
        mbar_init(bar, 1);
        mbar_fence_init();
      }
      const uint32_t bytes = ((uint32_t(count) * 4u + 15u) & ~15u);
      if constexpr (kWarpAcquire) {
        mbar_arrive_expect_tx(bar, bytes + kFineCompactTokBytes);
        bulk_g2s(smem_u32(scratch + kKeysOff), scores_t, bytes, bar);
        topk_stage_fine_compact(arena, t, bar, scratch);
      } else {
        mbar_arrive_expect_tx(bar, bytes);
        bulk_g2s(smem_u32(scratch + kKeysOff), scores_t, bytes, bar);
      }
    }
    if constexpr (kWarpAcquire) {
      topk_pass12_compact(ghist, row, count, fp, needed, scratch, hist, whist, misc, tid, lane,
                          warp);
    } else {
      if (warp == 0 && needed > 0) {
        int d1, r1, pop1;
        digit_select_warp_coal(ghist, needed, d1, r1, pop1, lane);
        const uint32_t *fine = reinterpret_cast<const uint32_t *>(arena + arena::kIdxFineHist) +
                               size_t(t) * 65536 + uint32_t(d1);
        int d2, r2, pop2;
        digit_select_warp_coal<256>(fine, r1, d2, r2, pop2, lane);
        if (lane == 0) {
          misc[0] = (d1 << 8) | d2;
          misc[1] = 16;
          misc[2] = r2;
          misc[3] = pop2;
        }
      }
      if (tid == 0)
        mbar_wait(smem_u32(misc + 18), 0u);
      consumer_sync();
    }

    if (needed > 0)
      topk_refine(row, count, fp, hist, whist, misc, tid, lane, warp);
  }
  const uint32_t thr = uint32_t(misc[0]);
  const int shift = misc[1];
  const int equal_needed = max(misc[2], 0);
  const bool take_all_equal = equal_needed >= misc[3];

  const int items = (qn + kConsumerThreads - 1) / kConsumerThreads;
  const int i0 = tid * items;
  const int nitem = max(0, min(items, qn - i0));
  uint32_t sure_mask = 0u, eq_mask = 0u;
#pragma unroll 1
  for (int j = 0; j < nitem; ++j) {
    const int gi = q0 + i0 + j;
    const bool forced = forced_id(gi, fp);
    bool sure = !fp.select_forced && forced;
    bool eq = false;
    if (radix_member(gi, fp) && needed > 0)
      topk_classify(row[gi], thr, shift, sure, eq);
    const uint32_t bit = 1u << j;
    if (sure)
      sure_mask |= bit;
    if (eq)
      eq_mask |= bit;
  }
  uint32_t bs = 0u, be = 0u;
  const bool use_upper = (count - q1) < q0;
  const int s0 = use_upper ? q1 : 0, s1 = use_upper ? count : q0;
  const int nvec = (s1 - s0) >> 2;
#pragma unroll 1
  for (int vi = tid; vi < nvec; vi += kConsumerThreads) {
    const uint4 key = reinterpret_cast<const uint4 *>(row + s0)[vi];
    const uint32_t value[4] = {key.x, key.y, key.z, key.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int gi = s0 + 4 * vi + k;
      bool sure = !fp.select_forced && forced_id(gi, fp);
      bool eq = false;
      if (radix_member(gi, fp) && needed > 0)
        topk_classify(value[k], thr, shift, sure, eq);
      bs += sure ? 1u : 0u;
      be += eq ? 1u : 0u;
    }
  }
#pragma unroll 1
  for (int gi = s0 + (nvec << 2) + tid; gi < s1; gi += kConsumerThreads) {
    bool sure = !fp.select_forced && forced_id(gi, fp);
    bool eq = false;
    if (radix_member(gi, fp) && needed > 0)
      topk_classify(row[gi], thr, shift, sure, eq);
    bs += sure ? 1u : 0u;
    be += eq ? 1u : 0u;
  }
  bs = __reduce_add_sync(kFull, bs);
  be = __reduce_add_sync(kFull, be);
  if (lane == 0 && (bs | be) != 0u) {
    atomicAdd(reinterpret_cast<unsigned int *>(misc + 26), bs);
    atomicAdd(reinterpret_cast<unsigned int *>(misc + 27), be);
  }
  const uint32_t packed = (uint32_t(__popc(sure_mask)) << 16) | uint32_t(__popc(eq_mask));
  uint32_t total;
  const uint32_t pre = block_excl_sum(packed, total, wsum, lane, warp);
  int base_s, base_e, rec0 = 0, nrec = 0;
  const int sure_q = int(total >> 16), eq_q = int(total & 0xffffu);
  if ((count - q1) < q0) {
    base_s = (fp.select_forced ? 0 : fp.forced) + (needed > 0 ? needed - misc[2] : 0) - sure_q -
             misc[26];
    base_e = (needed > 0 ? misc[3] : 0) - eq_q - misc[27];
  } else {
    base_s = misc[26];
    base_e = misc[27];
  }
  const int a0 = base_s + (take_all_equal ? base_e : min(base_e, equal_needed));
  const int b0 =
      (base_s + sure_q) + (take_all_equal ? base_e + eq_q : min(base_e + eq_q, equal_needed));
  rec0 = min(a0, kTopK);
  nrec = min(b0, kTopK) - rec0;
  int sb = base_s + int(pre >> 16), eb = base_e + int(pre & 0xffffu);
#pragma unroll 1
  for (uint32_t m = sure_mask | eq_mask; m; m &= m - 1u) {
    const int j = __ffs(m) - 1;
    const bool sure = (sure_mask >> j) & 1u;
    int slot = -1;
    if (sure)
      slot = sb + (take_all_equal ? eb : min(eb, equal_needed));
    else if (take_all_equal || eb < equal_needed)
      slot = sb + eb;
    if (slot >= 0 && slot < kTopK) {
      ids_g[slot] = q0 + i0 + j;
      ids_s[slot] = q0 + i0 + j;
    }
    sb += sure ? 1 : 0;
    eb += sure ? 0 : 1;
  }

  consumer_sync();
  if (nrec > 0) {
#pragma unroll 1
    for (int i = tid; i < (kWorld - 1) * nrec; i += kConsumerThreads) {
      const int peer = 1 + i / nrec, rec = rec0 + (i - (peer - 1) * nrec);
      (void)peer;
    }
  }
  if (qq == 0 && tid == 0)
    *len_g = kTopK;
}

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

  if constexpr (kExtended) {
    if (C > kIdxLongMinBlocks) {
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
        (void)peer;
      }
      return;
    }
  }
  const bool split = C >= kTopkSplitMinC;
  if (split) {

    const int qcount = ((C + 8 * kTopkSplit - 1) / (8 * kTopkSplit)) * 8;
    const int q0 = qq * qcount, q1 = min(C, q0 + qcount);
    topk_select_quarter<!kExtended>(args, arena, cta, scores_t, t, C, args.idx_force_begin,
                                    args.idx_force_end, scratch, epoch, q0, q1, qq, ids_g, len_g,
                                    tid, lane, warp);
    return;
  }
  if (qq != 0)
    return;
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
  for (int i = tid; i < (kWorld - 1) * kLL4RecPerTok; i += kConsumerThreads) {
    const int peer = 1 + i / kLL4RecPerTok, rec = i - (peer - 1) * kLL4RecPerTok;
    const uint32_t p01 =
        uint32_t(uint16_t(ids[4 * rec])) | (uint32_t(uint16_t(ids[4 * rec + 1])) << 16);
    const uint32_t p23 =
        uint32_t(uint16_t(ids[4 * rec + 2])) | (uint32_t(uint16_t(ids[4 * rec + 3])) << 16);
    (void)peer;
  }
}

template <bool kExtended>
__device__ __noinline__ void topk_moe_job(const MegaArgs &args, int t, uint8_t *scratch, int tid,
                                          int lane, int warp) {
  uint8_t *arena = args.peers[args.rank];
  const int P = past_of(args);
  const int C = (P + t + 1 + kBlockTokens - 1) / kBlockTokens;
  const uint32_t epoch =
      ld_relaxed_gpu(reinterpret_cast<const uint32_t *>(arena + arena::kEpochAttn) + kTopkCta0 + t);
  int *ids_g = reinterpret_cast<int *>(arena + arena::kIdxIds) + t * kTopK;
  int *len_g = reinterpret_cast<int *>(arena + arena::kIdxLengths) + t;
  if (C <= kTopK) {
    if (tid < kTopK)
      ids_g[tid] = tid < C ? tid : -1;
    if (tid == 0)
      *len_g = C;
    return;
  }
  const uint32_t *scores_t;
  if constexpr (kExtended)
    scores_t = reinterpret_cast<const uint32_t *>(arena + args.idx_scores_off) +
               size_t(t) * args.idx_score_stride;
  else
    scores_t = reinterpret_cast<const uint32_t *>(arena + arena::kIdxScores) +
               size_t(t) * kIdxInlineScoreBlocks;
  const int fb = args.idx_force_begin, fe = args.idx_force_end;
  if (kExtended && C > kIdxLongMinBlocks) {
    topk_select_streaming(args, arena, kTopkCta0 + t, scores_t, t, C, fb, fe, scratch, tid, lane,
                          warp);
    const int *ids = reinterpret_cast<const int *>(scratch + kIdsOff);
    if (tid < kTopK)
      ids_g[tid] = ids[tid];
    if (tid == 0)
      *len_g = kTopK;
    for (int i = tid; i < (kWorld - 1) * kTopK; i += kConsumerThreads) {
      const int peer = 1 + i / kTopK, rec = i - (peer - 1) * kTopK;
      (void)peer;
    }
    return;
  }
  if (C >= kTopkSplitMinC) {
    const int qcount = ((C + 8 * kTopkSplit - 1) / (8 * kTopkSplit)) * 8;
#pragma unroll 1
    for (int qq = 0; qq < kTopkSplit; ++qq) {
      const int q0 = qq * qcount, q1 = min(C, q0 + qcount);
      topk_select_quarter<!kExtended>(args, arena, kTopkCta0 + t, scores_t, t, C, fb, fe, scratch,
                                      epoch, q0, q1, qq, ids_g, len_g, tid, lane, warp, qq > 0);
    }
    return;
  }
  topk_select<!kExtended>(args, arena, kTopkCta0 + t, scores_t, t, C, fb, fe, scratch, epoch, tid,
                          lane, warp);
  const int *ids = reinterpret_cast<const int *>(scratch + kIdsOff);
  if (tid < kTopK)
    ids_g[tid] = ids[tid];
  if (tid == 0)
    *len_g = kTopK;
  for (int i = tid; i < (kWorld - 1) * kLL4RecPerTok; i += kConsumerThreads) {
    const int peer = 1 + i / kLL4RecPerTok, rec = i - (peer - 1) * kLL4RecPerTok;
    const uint32_t p01 =
        uint32_t(uint16_t(ids[4 * rec])) | (uint32_t(uint16_t(ids[4 * rec + 1])) << 16);
    const uint32_t p23 =
        uint32_t(uint16_t(ids[4 * rec + 2])) | (uint32_t(uint16_t(ids[4 * rec + 3])) << 16);
    (void)peer;
  }
}
} // namespace idx
} // namespace m3idx
