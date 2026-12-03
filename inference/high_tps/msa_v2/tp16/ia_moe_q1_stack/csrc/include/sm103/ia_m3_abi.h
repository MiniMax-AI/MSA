#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace m3ia {

constexpr int kGrid = 152;
constexpr int kBlock = 384;
constexpr int kConsumerWarps = 8;
constexpr int kConsumerThreads = kConsumerWarps * 32;
constexpr int kProducerWarps = 4;
constexpr int kProducerThreads = kProducerWarps * 32;
constexpr int kWorld = 16;
constexpr int kConsumerRegs = 216;
constexpr int kProducerRegs = 72;

constexpr int kQ = 1;

constexpr int kMmaTok = 8;

static_assert(kQ >= 1 && kQ <= kMmaTok, "kQ tokens fit the n8 MMA columns");
constexpr int kH = 7168;
constexpr int kG = kH / 32;
constexpr int kD = 256;
constexpr int kV = 192;
constexpr int kR = 64;
constexpr int kBlockTokens = 16;
constexpr int kTopK = 128;

constexpr float kRmsNormEps = 1.0e-6f;

// RN(F32(128^-0.5) * F32(log2(e))) for the FP16 index scores.
constexpr uint32_t kIdxScoreScaleBits = 0x3E0293EEu;
constexpr uint32_t kAttnLog2ScaleBits = 0x3DB8AA3Bu;

constexpr int kIdxInlineScoreBlocks = 16384;
constexpr int kMaxHeads = 9;
constexpr int kIdxHeads = 16;
constexpr int kIdxDim = 128;

constexpr int kIdxCentroids = 4;
constexpr int kIdxCentroidTokens = kBlockTokens / kIdxCentroids;
constexpr int kIdxRingSlots32 = 32;
static_assert(kIdxCentroids * kIdxCentroidTokens == kBlockTokens, "centroid windows tile the block");
__host__ __device__ constexpr int idx_compact_blocks(int64_t cache_capacity) {
  return int((cache_capacity + kBlockTokens - 1) / kBlockTokens);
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
static_assert(kMoeQAllStamp <= kMoeStampCount, "MoE stamp indices fit (kGrid + 400 <= kMoeStampCount)");

__host__ __device__ constexpr int heads_of_rank(int rank) { return (rank >= 1 && rank <= 8) ? 9 : 8; }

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
  return uint32_t(((rr & 7) * 4 + ((kk & 15) >> 2)) * 16 + (((kk >> 4) * 2 + (rr >> 3)) * 4) + (kk & 3));
}

constexpr int kProjRowsPerCta = 32;
constexpr int kProjPageK = 1024;
constexpr int kProjPages = kH / kProjPageK;
constexpr uint32_t kProjPageBytes = page_bytes(2, kProjPageK / 32);

constexpr int kIdxProjRowsPerCta = 16;
constexpr uint32_t kIdxProjPageBytes = page_bytes(1, kProjPageK / 32);
constexpr int kIdxProjCtas = kIdxRows / kIdxProjRowsPerCta;

constexpr int kQkRowsPerPage = 16;
constexpr uint32_t kQkPageBytes = page_bytes(1, kProjPageK / 32);
constexpr int kOprojRowsPerCta = 64;
constexpr int kOprojCtas = kH / kOprojRowsPerCta;
constexpr int kOprojTilesPerCta = kOprojRowsPerCta / 16;
__host__ __device__ constexpr int oproj_k(int heads) { return heads * kV; }
__host__ __device__ constexpr int oproj_groups(int heads) { return heads * kV / 32; }
__host__ __device__ constexpr uint32_t oproj_page_bytes(int heads) { return page_bytes(1, oproj_groups(heads)); }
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
static_assert(2 * kQkPageBytes == kRingSlotBytes, "two attention QK pages fill one ring slot");
constexpr uint32_t kRingBytes = kRingSlots * kRingSlotBytes;
constexpr uint32_t kOpScratchBytes = 92 * 1024;
constexpr uint32_t kDynamicSmemBytes = kOpScratchBytes + kRingBytes;
static_assert(kProjPageBytes <= kRingSlotBytes && kGuPageBytes <= kRingSlotBytes && kDownPageBytes <= kRingSlotBytes &&
                  kRouterPageBytes <= kRingSlotBytes && oproj_page_bytes(9) <= kRingSlotBytes,
              "every page fits one ring slot");
static_assert(kDynamicSmemBytes <= 232448, "dynamic smem fits sm_100/103");

constexpr int kRecBytes = 16;
constexpr int kRsRecPerTok = 22;
constexpr int kAttnRsRecElems = 6;
constexpr int kAttnRsRecPerTok = (64 + kAttnRsRecElems - 1) / kAttnRsRecElems;
static_assert(kAttnRsRecElems == 6 && 48 % kAttnRsRecElems == 0, "main/helper boundary is record aligned");

constexpr int kExchMainRecs = 48 / kAttnRsRecElems;
constexpr int kExchHelperRecs = kAttnRsRecPerTok - kExchMainRecs;
static_assert(kExchMainRecs == 8 && kExchHelperRecs == 3, "split wire layout covers every live record");

constexpr int kMoeAgRecPerTok = 75;
constexpr int kLLRecPerTok = kTopK / 2;

constexpr int kLL4RecPerTok = kTopK / 4;

constexpr int kLLSplitMinBlocks = 4096;

namespace arena {
constexpr size_t kCounters = 0x000000;
constexpr size_t kCounterLine = 128;
constexpr size_t kEpochAttn = 0x002000;
constexpr size_t kEpochMoe = 0x002400;
constexpr size_t kStamps = 0x002800;
static_assert(kEpochAttn + size_t(kGrid) * 4 <= kEpochMoe && kEpochMoe + size_t(kGrid) * 4 <= kStamps,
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
constexpr size_t kOScales = 0x1D4000;

constexpr size_t kXqAttn = 0x1E0000;
constexpr size_t kXqAttnScales = 0x1EE000;

constexpr size_t kExch = 0x200000;
constexpr size_t kExchTail = 0x270000;

constexpr size_t kExchReceipt = 0x29A000;
// attn_out of this call as epoch-tagged 16-B records (exchange receive, chunk-major, kAttnRsRecPerTok per 64 columns:
// six BF16 per record, the last four), read by the layer's MoE NORM / router CTAs (kLaunchInReady).
constexpr size_t kMoeInRec = 0x2A0000;

constexpr size_t kRouterPart = 0x2D0000;
constexpr size_t kNormBf = 0x2E0000;
constexpr size_t kXq = 0x300000;
constexpr size_t kXqScales = 0x30E000;
constexpr size_t kAct = 0x310000;
constexpr size_t kMoeInbox1 = 0x340000;
constexpr size_t kMoeInbox2 = 0x650000;
constexpr size_t kIdxTopkWs = 0x6E0000;
constexpr size_t kIdxIds = 0x760000;
constexpr size_t kIdxLengths = 0x761000;
// [0x762000, 0x770000) reserved.

constexpr size_t kLLInbox2 = 0x770000;

constexpr size_t kIdxFineHist = 0x780000;
constexpr size_t kIdxScores = 0x980000;

constexpr size_t kArenaBytes = 0xA00000;

static_assert(kExch + size_t(2) * kOprojCtas * kQ * kWorld * kExchMainRecs * 16 == kExchTail,
              "chunk-major exchange main plane fits exactly");
static_assert(kExchTail + size_t(2) * kWorld * kOprojCtas * kQ * kExchHelperRecs * 16 <= kExchReceipt,
              "source-major exchange helper plane fits");
static_assert(kExchReceipt + 16 <= kMoeInRec && kMoeInRec + size_t(kOprojCtas) * kAttnRsRecPerTok * 16 <= kRouterPart,
              "exchange region, receipt record and attn_out records fit");
static_assert(kMoeInbox1 + size_t(2) * 16 * 7 * 8 * 5 * kRsRecPerTok * 16 <= kMoeInbox2, "moe inbox1 fits");
static_assert(kMoeInbox2 + size_t(2) * 16 * 8 * kMoeAgRecPerTok * 16 <= kIdxTopkWs, "moe inbox2 fits");
static_assert(kAttnPart + size_t(kQ) * 16 * 16 * 192 * 4 <= kAttnStats, "partials fit");
static_assert(kStamps + size_t(kMoeStampCount) * 4 <= kQkProj, "MoE stamps fit");
static_assert(kActQ + size_t(kTopExperts + 1) * kMoeActQSlotBytes <= kAttnStats,
              "Qmx act fits dead attention partials");
static_assert(kIdxLengths + 64 <= kLLInbox2, "idx lengths fit below the long-row records");
static_assert(kIdxTopkWs + size_t(8) * 65536 <= kIdxIds && kIdxIds + kQ * 128 * 4 <= kIdxLengths &&
                  kIdxLengths + 64 <= kLLInbox2 && kLLInbox2 + size_t(kQ) * kTopK * 16 <= kIdxFineHist &&
                  kIdxFineHist + size_t(kQ) * 65536 * 4 <= kIdxScores &&
                  kIdxScores + size_t(kQ) * kIdxInlineScoreBlocks * sizeof(uint32_t) <= kArenaBytes,
              "arena fits (score keys)");

__host__ __device__ constexpr size_t exch_off(uint32_t epoch, int src, int chunk, int tok, int rec) {
  return rec < kExchMainRecs
             ? kExch +
                   (((((size_t(epoch & 1u) * kOprojCtas + chunk) * kQ + tok) * kWorld + src) * kExchMainRecs + rec) *
                    16)
             : kExchTail + (((((size_t(epoch & 1u) * kWorld + src) * kOprojCtas + chunk) * kQ + tok) * kExchHelperRecs +
                             (rec - kExchMainRecs)) *
                            16);
}
__host__ __device__ constexpr size_t moe_inbox1_off(uint32_t epoch, int src, int cprime, int tok, int slot, int rec) {
  return kMoeInbox1 +
         (((((size_t(epoch & 1u) * 16 + src) * 7 + cprime) * 8 + tok) * 5 + slot) * kRsRecPerTok + rec) * 16;
}
__host__ __device__ constexpr size_t moe_inbox2_off(uint32_t epoch, int owner, int tok, int rec) {
  return kMoeInbox2 + (((size_t(epoch & 1u) * 16 + owner) * 8 + tok) * kMoeAgRecPerTok + rec) * 16;
}
__host__ __device__ constexpr size_t ll_off(int tok, int rec) {
  return kLLInbox + (size_t(tok) * kLLRecPerTok + rec) * 16;
}
__host__ __device__ constexpr size_t ll4_off(int tok, int rec) {
  return kLLInbox + (size_t(tok) * kLL4RecPerTok + rec) * 16;
}
__host__ __device__ constexpr size_t ll2_off(int tok, int rec) { return kLLInbox2 + (size_t(tok) * kTopK + rec) * 16; }
} // namespace arena

enum CounterId : int {

  kCntHead = 0,
  kCntQkReady = 17, // reserved in this module (counter slot shared with the other msa_v2 kernels; the indexer forms
                    // its index-Q image in shared memory)

  kCntSplit = 18,

  kCntOReady = 26,
  kCntScoreDone = 27,

  kCntXqReady = 28,

  kCntTopkQ = 34,

  kCntKReady = 42,
  kCntHistReady = 43,

  kCntTopkRefine = 44,
  // The attention residual X_l of this call is stored: one red.release arrival per call by the CTA writing it.
  kCntMoeIn = 50,

  kCntNorm = 32,
  kCntRouter = 33,
  kCntCount = 64,
};

constexpr uint32_t kMoeInArrivals = 1u;


enum LaunchFlag : uint32_t {
  kLaunchPdlWait = 1u << 0,
  kLaunchPdlTrigger = 1u << 1,

};
// Rank-0 roles (0 = index + rest NORM of one layer; rest NORM reads rest_*); kIaIdsEarly: attention, ids published early.
enum IaFlag : uint32_t {
  kIaNoIdx = 1u << 0,
  kIaNoRest = 1u << 1,
  kIaExchRest = 1u << 2,
  kIaIdsEarly = 1u << 3,
  // Rank 0, a lookahead index computed one layer ahead: its TOPK writes the ids locally only; the following MoE pushes
  // them to the attention ranks' id inboxes (the grid does not end with remote stores).
  kIaIdsDeferred = 1u << 4,
  // Rank 0, lookahead source ffn: x_idx is the Y row of the previous MoE (args.x_rec = its arena), still running when
  // this kernel starts; the index stages it after that MoE's NORM stamp (release / acquire, epoch-tagged).
  kIaIdxAfterY = 1u << 5,
};


struct MegaArgs {
  int rank;
  int heads;
  int past;

  const int32_t *past_dev;

  uint32_t launch_flags;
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

  uint32_t ia_flags;
  const __nv_bfloat16 *rest_x;
  const __nv_bfloat16 *rest_residual;
  const __nv_bfloat16 *rest_gamma;
  __nv_bfloat16 *rest_res_out;
  uint8_t *rest_arena;
  // Value-free L2 prefetches at the end of this kernel (nullptr = none): the next MoE's router image, rank 0's next
  // index PROJ pages, the MoE's shared-expert slot and its small cold lines (norm weight, bias, arena control region).
  const uint8_t *pf_next;
  uint32_t pf_next_bytes;
  const uint8_t *pf_next2;
  uint32_t pf_next2_bytes;
  const uint8_t *pf_sh[2];
  uint32_t pf_sh_bytes[2];
  const uint8_t *pf_vec[3];
  uint32_t pf_vec_bytes[3];
  // MoE arena of the previous layer (TAIL skipped): x = own slice + its all-gather records; nullptr: x read whole.
  const uint8_t *x_rec;

};

// The all-gather record layout of the MoE arena (moe_m3_abi.h, checked in ia_moe_api.cpp) read through x_rec.
namespace moe_ag {
constexpr size_t kEpochMoe = 0x002000;
// Stamp word published (st.release.gpu, value = the MoE epoch) after the NORM CTA's residual_out (Y) store completed.
constexpr size_t kNormStamp = 0x002400;
constexpr size_t kInbox2 = 0x360000;
constexpr int kTokCap = 4;
constexpr int kParts = 7;
constexpr int kRecStride = 16;
constexpr int kRecPerTok = kParts * kRecStride;
constexpr int kRecPerPart = 11;
constexpr int kRecElems = 6;
constexpr int kRemoteRecs = (kWorld - 1) * kParts * kRecPerPart;
__host__ __device__ constexpr size_t rec_off(uint32_t epoch, int owner, int rec) {
  return kInbox2 + ((size_t(epoch & 1u) * kWorld + owner) * kTokCap * kRecPerTok + rec) * 16;
}
static_assert(kParts * 64 == kOwnerRows && kRecPerPart * kRecElems >= 64 && (kRecPerPart - 1) * kRecElems < 64 &&
                  kQ == 1,
              "eleven 6-element records cover one 64-row part of a 448-row owner slice (token 0)");
} // namespace moe_ag

#ifdef __CUDACC__

__device__ __forceinline__ int past_of(const MegaArgs &a) { return a.past_dev != nullptr ? *a.past_dev : a.past; }
#endif


} // namespace m3ia
