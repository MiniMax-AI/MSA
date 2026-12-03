#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace m3idx {

constexpr int kGrid = 148;
constexpr int kBlock = 384;
constexpr int kConsumerWarps = 8;
constexpr int kConsumerThreads = kConsumerWarps * 32;
constexpr int kProducerWarps = 4;
constexpr int kProducerThreads = kProducerWarps * 32;
constexpr int kWorld = 16; // Private reference arena slots; every pointer is local on rank 0.
constexpr int kConsumerRegs = 216;
constexpr int kProducerRegs = 72;

constexpr int kQ = 8;
constexpr int kH = 7168;
constexpr int kG = kH / 32;
constexpr int kD = 256;
constexpr int kV = 192;
constexpr int kR = 64;
constexpr int kBlockTokens = 16;
constexpr int kTopK = 128;

constexpr float kRmsNormEps = 1.0e-6f;

constexpr uint32_t kIdxSmScaleBits = 0x3E0293EEu;
constexpr uint32_t kAttnLog2ScaleBits = 0x3DB8AA3Bu;

constexpr int kIdxInlineScoreBlocks = 16384;
constexpr int kMaxHeads = 9;
constexpr int kIdxHeads = 16;
constexpr int kIdxDim = 128;

constexpr int kIdxCentroids = 4;
constexpr int kIdxCentroidTokens = kBlockTokens / kIdxCentroids;
constexpr int kIdxRingSlots32 = 32;
static_assert(kIdxCentroids * kIdxCentroidTokens == kBlockTokens,
              "centroid windows tile the block");
__host__ __device__ constexpr int idx_compact_blocks(int64_t cache_capacity) {
  return int((cache_capacity + kBlockTokens - 1) / kBlockTokens);
}
// Extended score rows (stride > kIdxLongMinBlocks, stored after the arena; idx_extended_rows):
// after the kQ rows, rank 0's arena holds per token one max key per group of kIdxSumBlocks blocks
// (SCORE writes it, the long-history TOPK reads it); the per-token stride is a multiple of four
// entries. A call whose every token has more than kIdxLongMinBlocks blocks takes the long-history
// path (key-major SCORE without histograms, group-maximum TOPK); kIdxLongMinBlocks keeps that path
// on multi-wave SCORE rows (more than kGrid tiles of 128 keys).
constexpr int kIdxSumBlocks = 16;
constexpr int kIdxLongMinBlocks = 8192;
static_assert(kIdxLongMinBlocks <= kIdxInlineScoreBlocks, "inline rows cover the short histories");
__host__ __device__ constexpr int64_t idx_sum_stride(int64_t score_stride) {
  return ((score_stride + 4 * kIdxSumBlocks - 1) / (4 * kIdxSumBlocks)) * 4;
}
constexpr int kIdxRows = kIdxHeads * kIdxDim + kIdxDim;
constexpr int kExperts = 384;
constexpr int kExpertSlots = 385;
constexpr int kTopExperts = 4;
constexpr int kLocalF = 320;
constexpr int kLocalFGroups = kLocalF / 32;
constexpr int kGateUpRows = 2 * kLocalF;
constexpr int kOwnerRows = kH / kWorld;
constexpr int kOwnerGroups = kOwnerRows / 32;

constexpr int kMoeActQRowStride = kLocalF + 16;
constexpr int kMoeActQScaleOff = kLocalF;
constexpr int kMoeActQSlotBytes = kQ * kMoeActQRowStride;
constexpr int kMoeQStampBase = kGrid;
constexpr int kMoeQAllStamp = kMoeQStampBase + (kTopExperts + 1) * kQ * kLocalFGroups;
constexpr int kMoeStampCount = 576;
static_assert(kMoeQAllStamp <= kMoeStampCount,
              "MoE stamp indices fit (kGrid + 400 <= kMoeStampCount)");

__host__ __device__ constexpr int heads_of_rank(int rank) {
  return (rank >= 1 && rank <= 8) ? 9 : 8;
}
__host__ __device__ constexpr int head_base_of_rank(int rank) {
  return rank <= 8 ? (rank - 1) * 9 : 72 + (rank - 9) * 8;
}

constexpr int kFragBytes = 512;
constexpr int kTileScaleBytes = 16;
constexpr int kTileScaleBytesBf = 32;
__host__ __device__ constexpr uint32_t page_bytes(int tiles, int groups) {
  return uint32_t(tiles) * uint32_t(groups) * (kFragBytes + kTileScaleBytes);
}
__host__ __device__ constexpr uint32_t page_bytes_bf(int tiles, int groups) {
  return uint32_t(tiles) * uint32_t(groups) * (kFragBytes + kTileScaleBytesBf);
}
__host__ __device__ constexpr uint32_t page_scale_off(int tiles, int groups) {
  return uint32_t(tiles) * uint32_t(groups) * kFragBytes;
}
__host__ __device__ constexpr uint32_t frag_byte(int rr, int kk) {
  return uint32_t(((rr & 7) * 4 + ((kk & 15) >> 2)) * 16 + (((kk >> 4) * 2 + (rr >> 3)) * 4) +
                  (kk & 3));
}

constexpr int kProjRowsPerCta = 32;
constexpr int kProjPageK = 1024;
constexpr int kProjPages = kH / kProjPageK;
constexpr uint32_t kProjPageBytes = page_bytes(2, kProjPageK / 32);

constexpr int kIdxProjRowsPerCta = 16;
constexpr uint32_t kIdxProjPageBytes = page_bytes(1, kProjPageK / 32);
constexpr int kIdxProjCtas = kIdxRows / kIdxProjRowsPerCta;

constexpr int kQkRowsPerPage = 16;
// Attention QK pages carry bf16 weight scales (packer mode 3): the PROJ step reads a scale pair
// with one shift and one mask instead of two UE8M0 decodes (bits identical, see ue8m0_to_f32).
constexpr uint32_t kQkPageBytes = page_bytes_bf(1, kProjPageK / 32);
constexpr uint32_t kQkFragBytes = page_scale_off(1, kProjPageK / 32);
constexpr int kOprojRowsPerCta = 64;
constexpr int kOprojCtas = kH / kOprojRowsPerCta;
constexpr int kOprojTilesPerCta = kOprojRowsPerCta / 16;
__host__ __device__ constexpr int oproj_k(int heads) { return heads * kV; }
__host__ __device__ constexpr int oproj_groups(int heads) { return heads * kV / 32; }
__host__ __device__ constexpr uint32_t oproj_page_bytes(int heads) {
  return page_bytes_bf(1, oproj_groups(heads));
}
constexpr int kGuPageK = 1792;
constexpr int kGuPages = kH / kGuPageK;
constexpr uint32_t kGuPageBytes = page_bytes_bf(1, kGuPageK / 32);
constexpr int kGuTilesPerExpert = kLocalF / 8;
constexpr int kDownRowsPerPage = 64;
constexpr int kDownWeightPages = kH / kDownRowsPerPage;
constexpr int kDownPagesPerSlice = kOwnerRows / kDownRowsPerPage;
constexpr uint32_t kDownPageBytes = page_bytes(4, kLocalFGroups);
static_assert(kOwnerRows % kDownRowsPerPage == 0, "Down pages partition each output-owner slice");
constexpr int kRouterTileExperts = 16;
constexpr int kRouterPageK = 896;
constexpr int kRouterSplits = 4;
constexpr int kRouterTiles = kExperts / kRouterTileExperts;
constexpr int kRouterCtas = kRouterTiles * kRouterSplits;
constexpr uint32_t kRouterPageBytes = kRouterTileExperts * kRouterPageK * 2;

constexpr int kRingSlots = 4;
constexpr uint32_t kRingSlotBytes = 0x8400;
static_assert(kQkPageBytes + kQkFragBytes == kRingSlotBytes,
              "QK page 0 + page 1's fragments fill one ring slot");
constexpr uint32_t kRingBytes = kRingSlots * kRingSlotBytes;
constexpr uint32_t kOpScratchBytes = 92 * 1024;
constexpr uint32_t kDynamicSmemBytes = kOpScratchBytes + kRingBytes;
static_assert(kProjPageBytes <= kRingSlotBytes && kGuPageBytes <= kRingSlotBytes &&
                  kDownPageBytes <= kRingSlotBytes && kRouterPageBytes <= kRingSlotBytes &&
                  oproj_page_bytes(9) <= kRingSlotBytes,
              "every page fits one ring slot");
static_assert(kDynamicSmemBytes <= 232448, "dynamic smem fits sm_100/103");

constexpr int kRecBytes = 16;
constexpr int kRsRecPerTok = 22;
constexpr int kAttnRsRecElems = 6;
constexpr int kAttnRsRecPerTok = (64 + kAttnRsRecElems - 1) / kAttnRsRecElems;
static_assert(kAttnRsRecElems == 6 && 48 % kAttnRsRecElems == 0,
              "main/helper boundary is record aligned");

constexpr int kAgRecPerGroup = 6;
constexpr int kAgRecPerTok = kOwnerGroups * kAgRecPerGroup;
constexpr int kAgGroupStreamBytes = kAgRecPerGroup * 12;
static_assert(kAgGroupStreamBytes >= 64, "six 12 B records carry one 64 B bf16 group");
constexpr int kAgRecPerGroupBf16 = kAgRecPerGroup;
constexpr int kAgRecPerTokBf16 = kAgRecPerTok;

constexpr int kAgGatherBatchBf16 = ((kWorld - 1) * kAgRecPerTok + kBlock - 1) / kBlock;
static_assert(kAgGatherBatchBf16 == 4, "bf16 all-gather batch (plan IA-1)");

constexpr int kMoeAgRecPerTok = 75;

constexpr int kLL4RecPerTok = kTopK / 4;

constexpr int kLLSplitMinBlocks = 4096;

namespace arena {
constexpr size_t kCounters = 0x000000;
constexpr size_t kCounterLine = 128;
constexpr size_t kEpochAttn = 0x002000;
constexpr size_t kEpochMoe = 0x002400;
constexpr size_t kStamps = 0x002800;
static_assert(kEpochAttn + size_t(kGrid) * 4 <= kEpochMoe &&
                  kEpochMoe + size_t(kGrid) * 4 <= kStamps,
              "per-CTA epoch counters fit");
constexpr size_t kQkProj = 0x010000;
constexpr size_t kQkSumsq = 0x01A000;
constexpr size_t kQ8 = 0x020000;
constexpr size_t kLLInbox = 0x030000;

constexpr size_t kAttnPart = 0x040000;

constexpr size_t kQkPart = kAttnPart;
constexpr size_t kActQ = kAttnPart;
constexpr size_t kAttnStats = 0x1C0000;
constexpr size_t kOPayload = 0x1D0000;
// 0x1D4000..0x1E0000 is reserved.
constexpr size_t kXqAttn = 0x1E0000;
constexpr size_t kXqAttnScales = 0x1EE000;
constexpr size_t kXqAttnPk = 0x1EE800;
// Packed xq: group words stored w0 w4 w1 w5 w2 w6 w3 w7 (a PROJ lane's B words = one 8-B load);
// pitch 1056 keeps the 8-B loads of a half-warp (4 rows) on 32 distinct banks.
constexpr uint32_t kXqPkRow = kProjPageK + 32;
constexpr uint32_t kXqPkScaleOff = kQ * kXqPkRow;
constexpr uint32_t kXqPkPage = kXqPkScaleOff + (kProjPageK / 32) * kQ * 2; // bf16 scales
constexpr size_t kKvPad = 0x1FF000;
constexpr size_t kInbox1 = 0x200000;
constexpr size_t kInbox2 = 0x250000;

constexpr size_t kRouterPart = 0x2D0000;
constexpr size_t kNormBf = 0x2E0000;
constexpr size_t kXq = 0x300000;
constexpr size_t kXqScales = 0x30E000;
constexpr size_t kAct = 0x310000;
constexpr size_t kMoeInbox1 = 0x340000;
constexpr size_t kMoeInbox2 = 0x650000;
constexpr size_t kAttnRec = kMoeInbox1;
constexpr int kAttnRecPerHead = 48;
// Unused: the split lse travels in word 2 of each PV record; the region only keeps its place in the
// arena layout.
constexpr size_t kAttnRecStats = kAttnRec + size_t(kQ) * 16 * kMaxHeads * kAttnRecPerHead * 16;
constexpr uint32_t kAttnRecStatsBytes = uint32_t(kQ * kMaxHeads * 16 * 16);
__host__ __device__ constexpr size_t attn_rec_off(int tok, int split, int h) {
  return kAttnRec + ((size_t(tok) * 16 + split) * kMaxHeads + h) * (kAttnRecPerHead * 16);
}
static_assert(kAttnRecStats + kAttnRecStatsBytes <= kMoeInbox2 && (kAttnRecPerHead * 16) % 256 == 0,
              "attention split records: unused attention-rank IA-arena range, 256-B aligned heads");
constexpr size_t kORec = 0x420000;
constexpr uint32_t kORecBytes = uint32_t(oproj_groups(kMaxHeads) * kQ * 4 * 16);
static_assert(kORec >= kAttnRecStats + kAttnRecStatsBytes && kORec + kORecBytes <= kMoeInbox2 &&
                  kORec % 512 == 0,
              "O records: unused attention-rank IA-arena range");
constexpr size_t kIdxTopkWs = 0x6E0000;
constexpr size_t kIdxIds = 0x760000;
constexpr size_t kQkRec = kIdxTopkWs;
__host__ __device__ constexpr size_t q8_rec_off(int tok, int h, int lane) {
  return kQkRec + ((size_t(tok) * kMaxHeads + h) * 32 + lane) * 16;
}
__host__ __device__ constexpr size_t k8_rec_off(int tok, int lane) {
  return kQkRec + (size_t(kQ) * kMaxHeads * 32 + size_t(tok) * 32 + lane) * 16;
}
static_assert(kQkRec + size_t(kQ) * (kMaxHeads + 1) * 32 * 16 <= kIdxIds,
              "attention-rank Q8 / K-row records: indexer-only arena range, unused on ranks 1..15");
constexpr size_t kIdxLengths = 0x761000;
constexpr size_t kLLInbox2 = 0x770000;

constexpr size_t kIdxFineHist = 0x780000;
constexpr size_t kIdxScores = 0x980000;

constexpr size_t kArenaBytes = 0xA00000;

static_assert(kXqAttnScales + size_t(kG) * kQ <= kXqAttnPk && kXqPkPage % 16 == 0 &&
                  kXqAttnPk + size_t(kProjPages) * kXqPkPage <= kInbox1,
              "packed attention xq image fits between the xq scales and inbox1");
static_assert(kXqAttnPk + size_t(kProjPages) * kXqPkPage <= kKvPad &&
                  kKvPad + size_t(kBlockTokens - 1) * kD <= kInbox1,
              "KV padding rows fit before inbox1");
static_assert(kInbox1 + size_t(2) * 16 * 7 * 8 * kAttnRsRecPerTok * 16 <= kInbox2, "inbox1 fits");
static_assert(kInbox2 + size_t(2) * 16 * 8 * kAgRecPerTok * 16 <= kRouterPart,
              "inbox2 (bf16 84-record format) fits");
static_assert(kMoeInbox1 + size_t(2) * 16 * 7 * 8 * 5 * kRsRecPerTok * 16 <= kMoeInbox2,
              "moe inbox1 fits");
static_assert(kMoeInbox2 + size_t(2) * 16 * 8 * kMoeAgRecPerTok * 16 <= kIdxTopkWs,
              "moe inbox2 fits");
static_assert(kAttnPart + size_t(8) * 16 * 16 * 192 * 4 <= kAttnStats, "partials fit");
static_assert(kStamps + size_t(kMoeStampCount) * 4 <= kQkProj, "MoE stamps fit");
static_assert(kActQ + size_t(kTopExperts + 1) * kMoeActQSlotBytes <= kAttnStats,
              "Qmx act fits dead attention partials");
static_assert(kIdxTopkWs + size_t(8) * 65536 <= kIdxIds && kIdxIds + 8 * 128 * 4 <= kIdxLengths &&
                  kIdxLengths + 64 <= kLLInbox2 &&
                  kLLInbox2 + size_t(kQ) * kTopK * 16 <= kIdxFineHist &&
                  kIdxFineHist + size_t(8) * 65536 * 4 <= kIdxScores &&
                  kIdxScores + size_t(kQ) * kIdxInlineScoreBlocks * sizeof(uint32_t) <= kArenaBytes,
              "arena fits (score keys)");

__host__ __device__ constexpr size_t inbox1_off(uint32_t epoch, int src, int cprime, int tok,
                                                int rec) {
  return kInbox1 +
         ((((size_t(epoch & 1u) * 16 + src) * 7 + cprime) * 8 + tok) * kAttnRsRecPerTok + rec) * 16;
}
__host__ __device__ constexpr size_t inbox2_off(uint32_t epoch, int owner, int tok, int rec) {
  return kInbox2 + (((size_t(epoch & 1u) * 16 + owner) * 8 + tok) * kAgRecPerTok + rec) * 16;
}
__host__ __device__ constexpr size_t moe_inbox1_off(uint32_t epoch, int src, int cprime, int tok,
                                                    int slot, int rec) {
  return kMoeInbox1 +
         (((((size_t(epoch & 1u) * 16 + src) * 7 + cprime) * 8 + tok) * 5 + slot) * kRsRecPerTok +
          rec) *
             16;
}
__host__ __device__ constexpr size_t moe_inbox2_off(uint32_t epoch, int owner, int tok, int rec) {
  return kMoeInbox2 + (((size_t(epoch & 1u) * 16 + owner) * 8 + tok) * kMoeAgRecPerTok + rec) * 16;
}
__host__ __device__ constexpr size_t ll4_off(int tok, int rec) {
  return kLLInbox + (size_t(tok) * kLL4RecPerTok + rec) * 16;
}
__host__ __device__ constexpr size_t ll2_off(int tok, int rec) {
  return kLLInbox2 + (size_t(tok) * kTopK + rec) * 16;
}
} // namespace arena

enum CounterId : int {

  kCntHead = 0,
  kCntQkReady = 17,
  kCntSplit = 18,
  kCntOReady = 26,
  kCntScoreDone = 27,
  kCntXqReady = 28,
  kCntTopkQ = 34,
  kCntKReady = 42,

  kCntHistReady = 43,
  kCntTopkRefine = 44,

  kCntNorm = 32,
  kCntRouter = 33,
  kCntRestX =
      60, // rank 0: the layer's attention residual X rows are complete (64 NORM CTAs per call)
  kCntCount = 64,
};

struct MegaArgs {
  int rank;
  int heads;
  int past;

  const int32_t *past_dev;
  // The step's request: its resident request id (a request-table word) and the block tables
  // (m3ia::MegaArgs); idx_cache / idx_cache_scales are the index-key pools, idx_tail the ring pool.
  const int32_t *req_id;
  const int32_t *block_tables;
  int table_pitch;

  uint8_t *peers[kWorld];

  float softmax_scale;
  float idx_score_scale, idx_q_eps, idx_k_eps;
  int idx_force_begin, idx_force_end;
  uint64_t idx_scores_off;

  int idx_score_stride;

  const __nv_bfloat16 *x;
  const __nv_bfloat16 *residual;
  const __nv_bfloat16 *input_gamma;
  const __nv_bfloat16 *q_gamma;
  const __nv_bfloat16 *k_gamma;
  const int64_t *positions;
  const float *rope;
  uint8_t *cache;

  uint8_t *idx_cache;
  uint8_t *idx_cache_scales;
  __nv_bfloat16 *idx_tail;

  const __nv_bfloat16 *idx_compress_query;
  const __nv_bfloat16 *x_idx;
  int idx_lookahead;

  const uint8_t *qk_pages;
  const uint8_t *wo_pages;

  __nv_bfloat16 *attn_out;

  __nv_bfloat16 *attn_residual_out;

  int ids_early;
  const uint8_t *qk_pages_next;
  const uint8_t *moe_ag;
  const uint8_t *moe_router_pages;
  const uint8_t *moe_shared_gu;
  const uint8_t *moe_shared_down;
};

constexpr int kIaHasIdx = 1, kIaHasRest = 2, kIaSame = 4, kIaRestNorm = 8, kIaPreWait = 16,
              kIaTopkInMoe = 32;

struct MoeArgs {
  int rank;
  int past;
  uint8_t *peers[kWorld];
  const __nv_bfloat16 *residual_in;
  const __nv_bfloat16 *norm_weight;
  const float *bias;
  const uint8_t *router_pages;
  const uint8_t *gu_pages;
  const uint8_t *down_pages;
  uint8_t *attn_payload;
  uint8_t *attn_scales;
  __nv_bfloat16 *hidden_states;
  __nv_bfloat16 *residual_out;
  __nv_bfloat16 *output;
};

// Score rows of the extended layout (planned for caches of more than kIdxLongMinBlocks blocks).
__host__ __device__ inline bool idx_extended_rows(const MegaArgs &a) {
  return a.idx_scores_off != arena::kIdxScores;
}

// Paged index-key pools: pages of kPageBlocks blocks (m3ia::kPageBlocks), four centroid rows per
// block, so kPageKeys rows per page.
constexpr int kPageBlocks = 32;
constexpr int kPageKeys = kPageBlocks * kIdxCentroids; // 128

#ifdef __CUDACC__

__device__ __forceinline__ int past_of(const MegaArgs &a) {
#ifdef __CUDA_ARCH__
  return a.past_dev != nullptr ? __ldcg(a.past_dev) : a.past;
#else
  return a.past_dev != nullptr ? *a.past_dev : a.past;
#endif
}
// Block b of the request lies in block slot page * kPageBlocks + b % kPageBlocks of the index-key
// pools, page = its block-table entry b / kPageBlocks. The request table and the block tables are
// written before the call (by the host between replays, or by work ordered ahead of it on the
// stream: the first layer's attention and index kernels are not programmatic dependents) and are
// read-only for every kernel of the call (non-coherent loads, also before a kernel's grid wait).
// The overloads taking rid use a request id the caller loaded once.
__device__ __forceinline__ int request_id(const MegaArgs &a) {
#ifdef __CUDA_ARCH__
  return __ldg(a.req_id);
#else
  return *a.req_id;
#endif
}
__device__ __forceinline__ int request_page(const MegaArgs &a, int rid, int page) {
#ifdef __CUDA_ARCH__
  return __ldg(a.block_tables + int64_t(rid) * a.table_pitch + page);
#else
  return a.block_tables[int64_t(rid) * a.table_pitch + page];
#endif
}
__device__ __forceinline__ int pool_block_slot(const MegaArgs &a, int b) {
  return request_page(a, request_id(a), b / kPageBlocks) * kPageBlocks + b % kPageBlocks;
}
// The pool entry of the request's index-key row r: rows of one page are contiguous in the pools.
__device__ __forceinline__ size_t pool_key_row(const MegaArgs &a, int rid, int r) {
  return size_t(request_page(a, rid, r / kPageKeys)) * kPageKeys + r % kPageKeys;
}
__device__ __forceinline__ size_t pool_key_row(const MegaArgs &a, int r) {
  return pool_key_row(a, request_id(a), r);
}
// The request's raw index-key ring: row rid of the ring pool.
__device__ __forceinline__ __nv_bfloat16 *request_ring(const MegaArgs &a, int rid) {
  return a.idx_tail + size_t(rid) * kIdxRingSlots32 * kIdxDim;
}
__device__ __forceinline__ __nv_bfloat16 *request_ring(const MegaArgs &a) {
  return request_ring(a, request_id(a));
}
#endif

} // namespace m3idx
