#pragma once
#include "batch_layout.h"
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace m3ia {

constexpr int kGrid = 148; // one persistent CTA per SM (B300: 148 SMs)
constexpr int kBlock = 384;
constexpr int kConsumerWarps = 8;
constexpr int kConsumerThreads = kConsumerWarps * 32;
constexpr int kProducerWarps = 4;
constexpr int kProducerThreads = kProducerWarps * 32;
constexpr int kWorld = 8; // DCP8 + TP8: one 8-GPU node
constexpr bool kHeadParallelAttention = true;
constexpr int kConsumerRegs = 216;
constexpr int kProducerRegs = 72;

// Tokens of one call: kQ, the eight rows of one request; the arena layout holds kNCap tokens (kMaxB
// requests, batch_layout.h).
constexpr int kTokensPerRequest = m3batch::kTokensPerRequest;
constexpr int kNCap = m3batch::kNCap;
constexpr int kMaxB = m3batch::kMaxB;
constexpr int kQ = m3batch::kTokens;
constexpr int kH = 7168;
constexpr int kG = kH / 32;
constexpr int kD = 256;
constexpr int kV = 192;
constexpr int kR = 64;
constexpr int kBlockTokens = 16;
constexpr int kTopK = 128;

constexpr float kRmsNormEps = 1.0e-6f;

constexpr uint32_t kIdxSmScaleBits = 0x3E0293EEu;

constexpr int kIdxInlineScoreBlocks = 16384;
constexpr int kMaxHeads = 16;       // query heads per rank (TP8: 128 / 8)
constexpr int kQHeads = 128;        // query heads of the model
constexpr int kIdxHeadsPerRank = 2; // index heads per rank (TP8: 16 / 8)
constexpr int kIdxHeads = 16;
constexpr int kIdxDim = 128;

constexpr int kIdxCentroids = 4;
constexpr int kIdxCentroidTokens = kBlockTokens / kIdxCentroids;
constexpr int kIdxRingSlots32 = 32;
static_assert(kIdxCentroids * kIdxCentroidTokens == kBlockTokens,
              "centroid windows tile the block");
constexpr int kIdxRowsLocal =
    kIdxHeadsPerRank * kIdxDim + kIdxDim; // this rank's two index Q heads + the index K head
constexpr int kExperts = 384;
constexpr int kTopExperts = 4;
constexpr int kLocalF = 320;
constexpr int kLocalFGroups = kLocalF / 32;
constexpr int kOwnerRows = kH / kWorld;
constexpr int kOwnerGroups = kOwnerRows / 32;
constexpr int kOwnerChunks = kOwnerRows / 64; // 64-row OPROJ chunks per owner (14)

__host__ __device__ constexpr int head_base_of_rank(int rank) { return rank * kMaxHeads; }

// ---- K / index-key pools ------------------------------------------------------------------------
// The attention split of the request's 16-token blocks: block b belongs to owner rank b % 8 (its
// local block id b / 8), whose items attend it. Every attention rank holds every block.
__host__ __device__ constexpr int block_owner(int b) { return b % kWorld; }
// The pools are the multi-request stack's: pages of kPageBlocks blocks, page i of resident request
// rid at physical page block_tables[rid * table_pitch + i] of every pool. Block b of the request
// lies in block slot page * kPageBlocks + b % kPageBlocks: K rows slot * 16 .. + 15 (ranks 1..7),
// index-key entries slot * 4 .. + 3 (rank 0). The raw index-key ring of the request is row rid of
// the ring pool ([rid][32][128]).
constexpr int kPageBlocks = 32;
constexpr int kPageTokens = kPageBlocks * kBlockTokens; // 512
// The request table (int32 words; the multi-request stack's RequestTableTp7): n_tokens, n_requests,
// two reserved words, past[64], req_id[64]. A call of this stack carries one request: n_tokens = 8,
// n_requests = 1, its past at word kWordPast and its resident request id at word kWordReqId.
constexpr int kTableMaxRequests = 64;
constexpr int kTableWords = 4 + 2 * kTableMaxRequests; // 132
constexpr int kWordNTokens = 0, kWordNRequests = 1, kWordPast = 4,
              kWordReqId = 4 + kTableMaxRequests;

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
constexpr int kIdxProjItemsLocal =
    kIdxRowsLocal / kIdxProjRowsPerCta; // 24 sixteen-row projection items per rank

constexpr int kQkRowsPerPage = 16;
// Attention QK pages carry bf16 weight scales (packer mode 3): the PROJ step reads a scale pair
// with one shift and one mask instead of two UE8M0 decodes (bits identical, see ue8m0_to_f32).
constexpr uint32_t kQkPageBytes = page_bytes_bf(1, kProjPageK / 32);
constexpr uint32_t kQkFragBytes = page_scale_off(1, kProjPageK / 32);
constexpr int kOprojRowsPerCta = 64;
constexpr int kOprojCtas = kH / kOprojRowsPerCta;
constexpr int kOprojTilesPerCta = kOprojRowsPerCta / 16;
__host__ __device__ constexpr int oproj_groups(int heads) { return heads * kV / 32; }
__host__ __device__ constexpr uint32_t oproj_page_bytes(int heads) {
  return page_bytes_bf(1, oproj_groups(heads));
}
constexpr int kGuPageK = 1792;
constexpr int kGuPages = kH / kGuPageK;
constexpr uint32_t kGuPageBytes = page_bytes_bf(1, kGuPageK / 32);
constexpr int kGuTilesPerExpert = kLocalF / 8;
constexpr int kDownRowsPerPage = 64;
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
constexpr int kAttnRsRecElems = 6;
constexpr int kAttnRsRecPerTok = (64 + kAttnRsRecElems - 1) / kAttnRsRecElems;
static_assert(kAttnRsRecElems == 6 && 48 % kAttnRsRecElems == 0,
              "main/helper boundary is record aligned");

constexpr int kAgRecPerGroup = 6;
constexpr int kAgRecPerTok = kOwnerGroups * kAgRecPerGroup;
constexpr int kAgGroupStreamBytes = kAgRecPerGroup * 12;
static_assert(kAgGroupStreamBytes >= 64, "six 12 B records carry one 64 B bf16 group");

constexpr int kAgGatherBatchBf16 = ((kWorld - 1) * kAgRecPerTok + kBlock - 1) / kBlock;
static_assert(kAgGatherBatchBf16 == 4, "bf16 all-gather batch");

// Counter lines of the IA arena (kCntCount x 128 B per set). 45..53 hold the replicas of
// kCntXqReady / kCntQkReady / kCntOReady and 65..67 those of kCntXqAttnReady (cnt_rep). kCntPvIn /
// kCntCombDone are reserved for a counter-based COMBINE.
enum CounterId : int {

  kCntHead = 0,
  kCntQkReady = 17,
  kCntSplit = 18,
  kCntOReady = 26,
  kCntScoreDone = 27,
  kCntXqReady = 28, // index line: the next layer's index input image (kXqIdx) is complete (64 NORM
                    // CTAs per call)
  kCntTopkQ = 34,
  kCntScoreTile = 35, // index line: SCORE tile claims of the call (zeroed by the histogram clear,
                      // one add per claim)
  kCntKReady = 42,

  kCntHistReady = 43,

  kCntNorm = 32,
  kCntRouter = 33,
  kCntXqAttnReady = 64, // attention line: the layer's attention image (kXqAttn / kXqAttnPk) is
                        // complete (16 per call)
  kCntPvIn = 68,        // [token][epoch & 1]: PV records of the token arrived (reserved)
  kCntCombDone = 84,    // [token]: COMBINE CTAs of the token done (reserved)
  kCntCount = 96,
};

// ---- the IA arena -------------------------------------------------------------------------------
// One arena serves one layer call; a slab holds a pool of them (the API assigns layer n the pool
// slot n mod the pool size). The layout is a function of kNCap alone (batch_layout.h), in two
// parts:
//   - the header: persistent words that outlive a call. The counter sets (one set of kCntCount
//     lines per request count B: a counter of set B - 1 counts the arrivals of the calls with B
//     requests, so its target is the per-call arrival count of that B times the set's use count),
//     the per-CTA epoch words (kEpochAttn: the slot's epoch, advanced once per use, the tag of
//     every record and the bank selector of every inbox), the per-CTA use counts of every B
//     (kEpochB: the number of uses of this slot with B requests, the multiplier of every counter
//     target), the KV padding rows and the zero panel. The IA arena and the MoE arena of a layer
//     form one pool slot and carry the same words, all advanced by the kernel that runs the layer's
//     index half (ia_moe_kernel.cu, "Arenas and epochs").
//   - the record regions: every region holds kNCap tokens and is token-major ([token][...]), so a
//     call of N tokens touches the first N / kNCap of each region whatever kNCap is; the images
//     that a kernel bulk-copies as one block (the packed xq pages, the xq / index-input scales)
//     keep the instance's own format inside their region.
// Every offset is a compile-time constant; kArenaBytes is the pool slot size.
namespace arena {
constexpr size_t kAlign = 4096;
__host__ __device__ constexpr size_t align_up(size_t x) {
  return (x + kAlign - 1) / kAlign * kAlign;
}

// header
constexpr size_t kCounters = 0x000000;
constexpr size_t kCounterLine = 128;
constexpr size_t kCounterSetBytes = size_t(kCntCount) * kCounterLine; // 12 KB
__host__ __device__ constexpr size_t counter_set_off(int b) {
  return kCounters + size_t(b - 1) * kCounterSetBytes;
}
constexpr size_t kEpochAttn = kCounters + size_t(kMaxB) * kCounterSetBytes; // [kGrid] u32
constexpr size_t kEpochWordsBytes = 1024;
static_assert(size_t(kGrid) * 4 <= kEpochWordsBytes, "per-CTA epoch words fit their 1 KB");
constexpr size_t kEpochB = kEpochAttn + kEpochWordsBytes; // [kMaxB][kGrid] u32 (1 KB per B)
__host__ __device__ constexpr size_t epoch_b_off(int b) {
  return kEpochB + size_t(b - 1) * kEpochWordsBytes;
}
constexpr size_t kKvPad =
    kEpochB + size_t(kMaxB) * kEpochWordsBytes; // 15 zero K rows (the pad of a partial block)
constexpr size_t kZeroPanel =
    align_up(kKvPad + size_t(kBlockTokens - 1) * kD); // 16 zero K rows, never written
constexpr size_t kHeaderBytes = align_up(kZeroPanel + size_t(kBlockTokens) * kD);

// record regions (per-token bytes, then the region offsets in layout order)
constexpr size_t kQkProjTok = size_t(kIdxRowsLocal) * 2; // bf16 [384]: index projection row
constexpr size_t kQ8ReqBytes =
    2 * size_t(kIdxHeads * kTokensPerRequest) * 6 * 16; // index Q records: [bank 2][row 128][6]
constexpr size_t kQkPartTok =
    size_t(kMaxHeads + 1) * 3 * kD * 8;        // PROJ partials [17 heads][3 slots][256] x 8 B
constexpr size_t kXqAttnTok = size_t(kH);      // MXFP8 attention image row
constexpr size_t kXqScalesTok = size_t(kG);    // its 224 group scales
constexpr uint32_t kXqPkRow = kProjPageK + 32; // packed xq row pitch (1056)
constexpr size_t kXqPkPageTok =
    size_t(kXqPkRow) + 2 * (kProjPageK / 32); // one packed page: row + bf16 scales
constexpr size_t kInbox1Tok =
    2 * size_t(kWorld) * kOwnerChunks * kAttnRsRecPerTok * 16; // RS records [bank][src][chunk][11]
constexpr size_t kInbox2Tok =
    2 * size_t(kWorld) * kAgRecPerTok * 16; // AG records [bank][owner][168]
constexpr size_t kORecTok = size_t(oproj_groups(kMaxHeads)) * 4 * 16; // O records [96 groups][4]
constexpr int kTopkHalves = 2; // TOPK: the token's local slots in two halves
constexpr size_t kIdxCoarseHistTok =
    size_t(kTopkHalves) * 256 * 4; // SCORE coarse histogram [half][256]
constexpr size_t kIdxFineHistTok =
    size_t(kTopkHalves) * 2048 * 4; // TOPK compact fine histogram [half][2048]
constexpr size_t kIdxScoresTok = size_t(kIdxInlineScoreBlocks) * 4; // local key row
constexpr size_t kQAgTok = size_t(kQHeads) * 32 * 16;               // Q8 records of all 128 heads
constexpr int kMaxGlobalSplits = 24; // sum over the 8 ranks of ceil(n_r / 8) <= 128 / 8 + 7
// Each PV record holds BF16 pairs for dims 16 w + 2 c + {0,1,8,9}, FP32 LSE and epoch.
constexpr int kAttnRecPerHead = 48;
constexpr size_t kPvInTok = size_t(kMaxGlobalSplits) * kMaxHeads * kAttnRecPerHead * 16;
__host__ __device__ constexpr int pv_record_of(int d) { return (d >> 4) * 4 + ((d & 7) >> 1); }
static_assert(pv_record_of(0) == 0 && pv_record_of(1) == 0 && pv_record_of(8) == 0 &&
                  pv_record_of(15) == 3 && pv_record_of(16) == 4 &&
                  pv_record_of(kV - 1) == kAttnRecPerHead - 1 && 4 * kAttnRecPerHead == kV,
              "four BF16 value dims per PV record");
constexpr int kSelRecPerTok = 23;
constexpr int kSelRecSlots = 6;
static_assert((kSelRecPerTok - 1) * kSelRecSlots >= kTopK, "22 slot records carry 128 local slots");
constexpr size_t kSelRecTok = size_t(kSelRecPerTok) * 16;
constexpr size_t kCandTok = size_t(kWorld) * kTopK * 16; // candidate records [src 8][128]
constexpr size_t kTopkHalfTok = size_t(kTopK) * 16;      // TOPK lower-half selection records [128]
constexpr size_t kK8RecTok = 32 * 16;                    // the step's K row as records

constexpr size_t kQkProj = kHeaderBytes;
constexpr size_t kQ8 = kQkProj + align_up(kQkProjTok * kNCap);
constexpr size_t kQkPart = kQ8 + align_up(kQ8ReqBytes * kMaxB);
constexpr size_t kXqAttn = kQkPart + align_up(kQkPartTok * kNCap);
constexpr size_t kXqAttnScales = kXqAttn + align_up(kXqAttnTok * kNCap);
constexpr size_t kXqAttnPk = kXqAttnScales + align_up(kXqScalesTok * kNCap);
constexpr size_t kInbox1 = kXqAttnPk + align_up(size_t(kProjPages) * kXqPkPageTok * kNCap);
constexpr size_t kInbox2 = kInbox1 + align_up(kInbox1Tok * kNCap);
constexpr size_t kORec = kInbox2 + align_up(kInbox2Tok * kNCap);
constexpr size_t kIdxCoarseHist = kORec + align_up(kORecTok * kNCap);
constexpr size_t kIdxFineHist = kIdxCoarseHist + align_up(kIdxCoarseHistTok * kNCap);
constexpr size_t kIdxScores = kIdxFineHist + align_up(kIdxFineHistTok * kNCap);
constexpr size_t kQAg = kIdxScores + align_up(kIdxScoresTok * kNCap);
constexpr size_t kPvIn = kQAg + align_up(kQAgTok * kNCap);
constexpr size_t kSelRec = kPvIn + align_up(kPvInTok * kNCap);
constexpr size_t kCand = kSelRec + align_up(kSelRecTok * kNCap);
constexpr size_t kTopkHalf = kCand + align_up(kCandTok * kNCap);
constexpr size_t kK8Rec = kTopkHalf + align_up(kTopkHalfTok * kNCap);
constexpr size_t kXqIdx = kK8Rec + align_up(kK8RecTok * kNCap);
// The index input image mirrors the attention image pair: the NORM store routine writes it through
// the rebased region.
constexpr size_t kXqIdxScales = kXqIdx + (kXqAttnScales - kXqAttn);
constexpr size_t kArenaBytes = align_up(kXqIdxScales + align_up(kXqScalesTok * kNCap));
static_assert(kXqIdxScales - kXqIdx == kXqAttnScales - kXqAttn && kArenaBytes % kAlign == 0,
              "arena layout");

// The compile-time instance's image formats inside their regions (kQ tokens).
constexpr uint32_t kXqPkScaleOff = uint32_t(kQ) * kXqPkRow; // packed page: kQ rows,
                                                            // then bf16 scales
constexpr uint32_t kXqPkPage = kXqPkScaleOff + (kProjPageK / 32) * uint32_t(kQ) * 2;
static_assert(size_t(kXqPkPage) == kXqPkPageTok * kQ &&
                  size_t(kProjPages) * kXqPkPage <= kInbox1 - kXqAttnPk,
              "the packed xq pages of the instance fit the region");

// Record offsets. Every per-token region is token-major; the inbox banks alternate inside the
// token's block.
__host__ __device__ constexpr size_t k8_rec_off(int tok, int lane) {
  return kK8Rec + (size_t(tok) * 32 + lane) * 16;
}
__host__ __device__ constexpr size_t qag_off(int tok, int head, int lane) {
  return kQAg + ((size_t(tok) * kQHeads + head) * 32 + lane) * 16;
}
__host__ __device__ constexpr size_t pvin_off(int tok, int slot, int h) {
  return kPvIn + ((size_t(tok) * kMaxGlobalSplits + slot) * kMaxHeads + h) * (kAttnRecPerHead * 16);
}
__host__ __device__ constexpr size_t selrec_off(int tok, int rec) {
  return kSelRec + (size_t(tok) * kSelRecPerTok + rec) * 16;
}
__host__ __device__ constexpr size_t cand_off(int src, int tok, int i) {
  return kCand + ((size_t(tok) * kWorld + src) * kTopK + i) * 16;
}
__host__ __device__ constexpr size_t topk_half_off(int tok, int i) {
  return kTopkHalf + (size_t(tok) * kTopK + i) * 16;
}
__host__ __device__ constexpr size_t orec_off(int group, int tok, int rec) {
  return kORec + ((size_t(tok) * oproj_groups(kMaxHeads) + group) * 4 + rec) * 16;
}
__host__ __device__ constexpr size_t qk_part_off(int head, int slot, int tok) {
  return kQkPart + ((size_t(tok) * (kMaxHeads + 1) + head) * 3 + slot) * (kD * 8);
}
__host__ __device__ constexpr size_t inbox1_off(uint32_t epoch, int src, int cprime, int tok,
                                                int rec) {
  return kInbox1 + (((((size_t(tok) * 2 + (epoch & 1u)) * kWorld + src) * kOwnerChunks + cprime) *
                     kAttnRsRecPerTok) +
                    rec) *
                       16;
}
__host__ __device__ constexpr size_t inbox2_off(uint32_t epoch, int owner, int tok, int rec) {
  return kInbox2 +
         ((((size_t(tok) * 2 + (epoch & 1u)) * kWorld + owner) * kAgRecPerTok) + rec) * 16;
}
// Index Q record inbox of request slot req: [bank 2][row m 128][6 records], row m = 16 t + 2 rank +
// head of the request's token t (ia_idx_ops.cuh).
__host__ __device__ constexpr size_t qrec_off(int req, uint32_t epoch, int m, int r) {
  return kQ8 + size_t(req) * kQ8ReqBytes + size_t(epoch & 1u) * (kQ8ReqBytes / 2) +
         (size_t(m) * 6 + r) * 16;
}
static_assert(inbox1_off(1u, 0, 0, 0, 0) - inbox1_off(0u, 0, 0, 0, 0) == kInbox1Tok / 2 &&
                  inbox2_off(1u, 0, 0, 0) - inbox2_off(0u, 0, 0, 0) == kInbox2Tok / 2 &&
                  inbox1_off(0u, 0, 0, 1, 0) - inbox1_off(0u, 0, 0, 0, 0) == kInbox1Tok &&
                  inbox2_off(0u, 0, 1, 0) - inbox2_off(0u, 0, 0, 0) == kInbox2Tok &&
                  inbox1_off(1u, kWorld - 1, kOwnerChunks - 1, kNCap - 1, kAttnRsRecPerTok - 1) +
                          16 <=
                      kInbox2 &&
                  inbox2_off(1u, kWorld - 1, kNCap - 1, kAgRecPerTok - 1) + 16 <= kORec &&
                  orec_off(oproj_groups(kMaxHeads) - 1, kNCap - 1, 3) + 16 <= kIdxCoarseHist &&
                  qk_part_off(kMaxHeads, 2, kNCap - 1) + kD * 8 <= kXqAttn &&
                  pvin_off(kNCap - 1, kMaxGlobalSplits - 1, kMaxHeads - 1) + kAttnRecPerHead * 16 <=
                      kSelRec &&
                  cand_off(kWorld - 1, kNCap - 1, kTopK - 1) + 16 <= kTopkHalf &&
                  topk_half_off(kNCap - 1, kTopK - 1) + 16 <= kK8Rec &&
                  qrec_off(kMaxB - 1, 1u, kIdxHeads *kTokensPerRequest - 1, 5) + 16 <= kQkPart,
              "the record offsets of the last token lie inside their regions");
// Every token count of the layout fits every token-major region (the regions hold kNCap tokens; the
// instance uses its first kQ), and every request count has its counter set and use-count words.
__host__ __device__ constexpr bool regions_hold(int n) {
  return size_t(n) * kQkProjTok <= kQ8 - kQkProj &&
         size_t(n) * kXqAttnTok <= kXqAttnScales - kXqAttn &&
         size_t(n) * kXqScalesTok <= kXqAttnPk - kXqAttnScales &&
         size_t(kProjPages) * kXqPkPageTok * size_t(n) <= kInbox1 - kXqAttnPk &&
         size_t(n) * kIdxCoarseHistTok <= kIdxFineHist - kIdxCoarseHist &&
         size_t(n) * kIdxFineHistTok <= kIdxScores - kIdxFineHist &&
         size_t(n) * kIdxScoresTok <= kQAg - kIdxScores && size_t(n) * kQAgTok <= kPvIn - kQAg &&
         size_t(n) * kSelRecTok <= kCand - kSelRec && size_t(n) * kK8RecTok <= kXqIdx - kK8Rec &&
         size_t(n) * kXqAttnTok <= kXqIdxScales - kXqIdx &&
         size_t(n) * kXqScalesTok <= kArenaBytes - kXqIdxScales;
}
__host__ __device__ constexpr bool header_holds(int b) {
  return counter_set_off(b) + kCounterSetBytes <= kEpochAttn &&
         epoch_b_off(b) + size_t(kGrid) * 4 <= kKvPad;
}
static_assert(m3batch::for_each_n(regions_hold),
              "every token count of the layout fits the token-major regions");
static_assert(m3batch::for_each_b(header_holds),
              "every request count of the layout has its counter set and use-count words");
} // namespace arena

struct MegaArgs {
  int rank;

  // The request table of the step (kTableWords int32 device words, written by the host between
  // replays): past = table + kWordPast, the request's committed rows (the call's eight rows are the
  // positions past .. past + 7), req_id = table + kWordReqId, its resident request id.
  const int32_t *table;
  const int32_t *past;
  const int32_t *req_id;
  // Block tables [rows][table_pitch] int32: page i of resident request rid is physical page
  // block_tables[rid * table_pitch + i] of every pool.
  const int32_t *block_tables;
  int table_pitch;

  uint8_t *peers[kWorld];
  // The layer's MoE arena on this rank: the kernel that runs the layer's index half advances its
  // epoch and use-count words together with those of peers[rank] (nullptr: none).
  uint8_t *moe_arena;

  float softmax_scale;
  float idx_score_scale, idx_q_eps, idx_k_eps;
  int idx_force_begin, idx_force_end;

  const __nv_bfloat16 *x;
  const __nv_bfloat16 *residual;
  const __nv_bfloat16 *input_gamma;
  const __nv_bfloat16 *q_gamma;
  const __nv_bfloat16 *k_gamma;
  const int64_t *positions;
  const float *rope;
  // The layer's pools on this rank: cache the K pool (ranks 1..7: 16 E4M3 K rows of 256 bytes per
  // block slot), idx_cache / idx_cache_scales the index-key pools (rank 0: four centroid entries of
  // 64 / 8 bytes per block slot), idx_tail the raw index-key ring pool (rank 0: [rid][32][128]).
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

  // Index half of the layer (the rank's two index heads and the replicated index K head): the
  // projection pages, the index q / k norms (the attention norms are q_gamma / k_gamma).
  const uint8_t *idx_pages;
  const __nv_bfloat16 *idx_q_gamma;
  const __nv_bfloat16 *idx_k_gamma;

  const uint8_t *moe_ag;

  uint8_t *result_peers[kWorld];
  float *panel_partial;
  uint32_t *panel_barrier;
  const uint8_t *selection_records;
  const uint32_t *selection_ready;
  uint32_t *selection_ack;
  int panel;
  int active_heads;
};

// IA launch flags. kIaHasIdx: the kernel runs the index half of the layer of its first argument
// block (ix) and advances that layer's arena epoch; kIaHasRest: it runs the attention half of the
// layer of its second block (ir), whose arena epoch it only reads. kIaChained: the x rows of the
// attention NORM come from the predecessor MoE's all-gather packets (MegaArgs::moe_ag) and that
// MoE's NORM stamps gate the residual rows; the consumers' grid wait then follows OPROJ.
// kIaEntryWait: every thread executes the grid wait at entry (the kernel that advanced the
// attention half's arena epoch is the direct predecessor, so its word is read only after that grid
// completed).
constexpr int kIaHasIdx = 1, kIaHasRest = 2, kIaChained = 64, kIaEntryWait = 256;

#ifdef __CUDACC__

// The committed rows of the step (its rows are the positions past .. past + 7).
__device__ __forceinline__ int past_of(const MegaArgs &a) {
#ifdef __CUDA_ARCH__
  return __ldcg(a.past);
#else
  return *a.past;
#endif
}
// The resident request id of the step. The request table and the block tables are written before
// the call (by the host between replays, or by work ordered ahead of it on the stream: the first
// layer's attention and index kernels are not programmatic dependents) and are read-only for every
// kernel of the call (non-coherent loads, also before a kernel's grid wait).
__device__ __forceinline__ int request_id(const MegaArgs &a) {
#ifdef __CUDA_ARCH__
  return __ldg(a.req_id);
#else
  return *a.req_id;
#endif
}
// The pool block slot of block b of request rid (one block-table load).
__device__ __forceinline__ int pool_block_slot(const MegaArgs &a, int rid, int b) {
#ifdef __CUDA_ARCH__
  return __ldg(a.block_tables + int64_t(rid) * a.table_pitch + b / kPageBlocks) * kPageBlocks +
         b % kPageBlocks;
#else
  return a.block_tables[int64_t(rid) * a.table_pitch + b / kPageBlocks] * kPageBlocks +
         b % kPageBlocks;
#endif
}
// The pool block slot of block b of the step's request.
__device__ __forceinline__ int pool_block_slot(const MegaArgs &a, int b) {
  return pool_block_slot(a, request_id(a), b);
}
// A call carries exactly one request: any other table shape stops the kernel before its work.
__device__ __forceinline__ void check_single_request(const MegaArgs &a) {
  if (__ldcg(a.table + kWordNTokens) != kQ || __ldcg(a.table + kWordNRequests) != 1)
    __trap();
}
#endif

} // namespace m3ia
