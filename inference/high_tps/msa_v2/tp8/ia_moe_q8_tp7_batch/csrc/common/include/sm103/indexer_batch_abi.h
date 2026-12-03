#pragma once
// Rank-0 multi-request indexer: geometry and the private per-layer arena.
// The request table, the per-request derived quantities (m3batch: blocks_of, row_blocks, is_long,
// score_stride, group_stride, index_key_words) and the plan arguments of the index kernel
// (m3ia::IndexerBatchArgs) come from the shared ABI headers; this file adds what only the index
// kernel uses. Plan code sizes the arena from these functions and the device code addresses it
// with the same functions, so the host and the kernel agree on every offset.
#include <cstddef>
#include <cstdint>

#include "ia_m3_abi.h"
#include "request_table.h"

namespace m3idxb {

// ---------------------------------------------------------------------------------------------
// Batch geometry (shared ABI)
using m3batch::kBlockTokens;
using m3batch::kGrid;
using m3batch::kMaxB;
using m3batch::kNCap;
using m3batch::kPageBlocks;
using m3batch::kSelRecPerTok;
using m3batch::kTokensPerRequest;
using m3batch::kTopK;
constexpr int kBlock = 384;
constexpr int kConsumerWarps = 8;
constexpr int kConsumerThreads = kConsumerWarps * 32;
constexpr int kProducerWarps = 4;
static_assert(kNCap == kMaxB * kTokensPerRequest, "token capacity is eight rows per request");

// Model geometry of the index projection
constexpr int kH = 7168;
constexpr int kIdxHeads = 16;
constexpr int kIdxDim = 128;
constexpr int kIdxRows = (kIdxHeads + 1) * kIdxDim; // 16 query heads + the key head
constexpr int kProjHeads = kIdxHeads + 1;
static_assert(kIdxRows == 2176, "index PROJ rows");

// tcgen05 PROJ geometry of the index kernel's unit engine: 17 tiles of 128 rows (tile h < 16 =
// index Q head h, tile 16 = the K head) x 28 pages of 256 K; the call's token image holds the
// activation codes [56 K blocks][kNCap][128 B] (16-B chunk c of token t at chunk c ^ (t & 7)) and
// the UE8M0 scales [28 pages][kNCap][8 B].
constexpr int kTcTileRows = 128;
constexpr int kTcTiles = kIdxRows / kTcTileRows;
constexpr int kTcPageK = 256;
constexpr int kTcPagesK = kH / kTcPageK;
constexpr int kTcPassTokens = 128;
constexpr int kTcMaxPasses = kNCap / kTcPassTokens;
constexpr uint32_t kTokImgCodeBytes = uint32_t(kH / 128) * uint32_t(kNCap) * 128u;
constexpr uint32_t kTokImgScaleBytes = uint32_t(kTcPagesK) * uint32_t(kNCap) * 8u;
// FP32 PROJ partials of the K splits: the plan's shared scratch (IndexerBatchArgs::
// proj_partial_scratch, [split][kNCap][kIdxRows]); a call reads only the partials it stored.
constexpr int kProjSplitsMax = m3ia::kProjPartialSplitsMax;
static_assert(m3ia::kProjPartialRows == kIdxRows, "the scratch rows are the index PROJ rows");
__host__ __device__ constexpr uint64_t proj_partial_bytes(int splits) {
  return uint64_t(splits) * uint64_t(kNCap) * uint64_t(kIdxRows) * 4u;
}
__host__ __device__ constexpr size_t proj_partial_index(int split, int token) {
  return (size_t(split) * size_t(kNCap) + size_t(token)) * size_t(kIdxRows);
}
static_assert(proj_partial_bytes(kProjSplitsMax) == m3ia::kProjPartialScratchBytes,
              "the shared scratch holds the largest split count");
static_assert(kTcTiles == kProjHeads && kTcPagesK == 28 && kTcMaxPasses == 4, "a tile is one head");

// Index Q image of one request: [K32 chunk 4][row 128][16 B] NVFP4 codes + [row 128][8 B] scales.
constexpr uint32_t kQImageBytes = 128u * 64u + 128u * 8u;

// SCORE / TOPK geometry
constexpr int kIdxCentroids = m3batch::kKiCentroids;
constexpr int kIdxSumBlocks = m3batch::kSumBlocks;
constexpr int kIdxLongMinBlocks = m3batch::kLongMinBlocks; // C above this: streaming TOPK
constexpr int kTopkSplitMinBlocks = 4096; // C at or above this may split into quarters
constexpr int kTopkSplit = 4;
constexpr int kCoarseBins = 256;
constexpr int kFineCompactBins = 2048;
constexpr int kTrivialMaxBlocks = kTopK; // C <= 128: every visible block is selected
constexpr int kTrivialMaxPast = 2040;    // past <= 2040: all eight tokens have C <= 128
static_assert(m3batch::row_blocks(kTrivialMaxPast, kTokensPerRequest - 1) == kTrivialMaxBlocks &&
                  m3batch::row_blocks(kTrivialMaxPast + 1, kTokensPerRequest - 1) ==
                      kTrivialMaxBlocks + 1,
              "trivial requests");

// Collective geometry of the rank-0 owner role
constexpr int kOwnerChunks = m3ia::kOwnerChunks; // 64-row OPROJ chunks per owner row slice (14)
constexpr int kResidHalves = 2;  // residual rows are stored as two half-row items

// ---------------------------------------------------------------------------------------------
// Private arena of one layer. Everything below is rank-0 local; no peer reads it.
namespace priv {

constexpr size_t kLine = 128;
__host__ __device__ constexpr size_t align_up(size_t v, size_t a) { return (v + a - 1) / a * a; }

// Claim words of one call: each on its own line. One set per request count B (index 0 unused):
// the last of the kGrid exits of a call resets its set.
enum ClaimWord : int {
  kClaimProj = 0,
  kClaimScore = 1,
  kClaimTopkHead = 2,
  kClaimTopkTail = 3,
  kClaimOwner = 4,
  kClaimExit = 5,
  kClaimQkfin = 6,
  kClaimNorm = 7,
  kClaimWords = 8,
};
constexpr size_t kClaimSetBytes = size_t(kClaimWords) * kLine;

// Header region: fixed size.
constexpr size_t kHdrEpoch = 0;                                      // u32 [kGrid]
constexpr size_t kHdrClaims = align_up(kHdrEpoch + kGrid * 4, 1024); // [kMaxB + 1] sets
constexpr size_t kHdrTicketXq = align_up(kHdrClaims + size_t(kMaxB + 1) * kClaimSetBytes, kLine);
constexpr size_t kHdrTicketProj = align_up(kHdrTicketXq + kMaxB * 4, kLine); // [17][4] splits
constexpr size_t kHdrTicketQ =
    align_up(kHdrTicketProj + size_t(kTcTiles) * kTcMaxPasses * 4, kLine);
constexpr size_t kHdrTicketScore = align_up(kHdrTicketQ + kMaxB * 4, kLine);
constexpr size_t kHdrTicketTok = align_up(kHdrTicketScore + kMaxB * 4, kLine); // [kNCap]
constexpr size_t kHdrTicketOwner = align_up(kHdrTicketTok + kNCap * 4, kLine);
constexpr size_t kHdrStampX = align_up(kHdrTicketOwner + 4, kLine); // u32 [kMaxB], = call epoch
constexpr size_t kHdrStampQ = align_up(kHdrStampX + kMaxB * 4, kLine);
constexpr size_t kHdrStampK = align_up(kHdrStampQ + kMaxB * 4, kLine);
constexpr size_t kHdrStampS = align_up(kHdrStampK + kMaxB * 4, kLine);
constexpr size_t kHdrStampOwner = align_up(kHdrStampS + kMaxB * 4, kLine);
constexpr int kReadyEntries = kNCap * kTopkSplit;                   // TOPK ready queue entries
constexpr size_t kHdrStampTp = align_up(kHdrStampOwner + 4, kLine); // u32 [17][4] PROJ (tile, pass)
constexpr size_t kHdrReady =
    align_up(kHdrStampTp + size_t(kTcTiles) * kTcMaxPasses * 4, kLine); // u32 [kReadyEntries]
constexpr size_t kHdrPathWord = align_up(kHdrReady + size_t(kReadyEntries) * 4, kLine); // [kNCap]
constexpr size_t kHdrBytes = align_up(kHdrPathWord + kNCap * 4, 4096);

// Per-request / per-token regions (fixed size).
constexpr size_t kTokImgCodes = kHdrBytes; // the call's activation token image (NORM output)
constexpr size_t kTokImgScales = align_up(kTokImgCodes + kTokImgCodeBytes, 4096);
constexpr size_t kQkRows = align_up(kTokImgScales + kTokImgScaleBytes, 4096); // bf16
constexpr size_t kQkRowBytes = size_t(kIdxRows) * 2;
constexpr size_t kQImage = align_up(kQkRows + size_t(kNCap) * kQkRowBytes, 4096);
constexpr size_t kIds = align_up(kQImage + size_t(kMaxB) * kQImageBytes, 4096);  // i32 [N][128]
constexpr size_t kIdLengths = align_up(kIds + size_t(kNCap) * kTopK * 4, kLine); // i32 [N]
constexpr size_t kCoarseHist = align_up(kIdLengths + kNCap * 4, 4096);           // [N][256]
constexpr size_t kFineHist = align_up(kCoarseHist + size_t(kNCap) * kCoarseBins * 4, 4096);
constexpr size_t kQuarterRec = align_up(kFineHist + size_t(kNCap) * kFineCompactBins * 4, 4096);
constexpr size_t kQuarterRecTokBytes = size_t(kTopkSplit) * 16;
constexpr size_t kQuarterXchg = align_up(kQuarterRec + size_t(kNCap) * kQuarterRecTokBytes, 4096);
constexpr size_t kQuarterXchgQBytes = size_t(kTopK) * 16;
constexpr size_t kQuarterXchgPassBytes = size_t(kNCap) * kTopkSplit * kQuarterXchgQBytes;
constexpr size_t kGroupMax = align_up(kQuarterXchg + 2 * kQuarterXchgPassBytes, 4096);

} // namespace priv

// Plan-dependent tail of the arena: the group-maximum rows (token-major, row pitch
// m3batch::group_stride(max_context), max_context = the largest past of a request) and the
// prefix-addressed key rows (index_key_capacity u32 entries: m3batch::index_key_words summed over
// the slots of a call).
struct PrivLayout {
  int32_t max_context;
  int64_t index_key_capacity;
  int64_t sum_stride; // u32 words per group-maximum row
  size_t group_max;   // u32 [kNCap][sum_stride]
  size_t keys;        // u32 [index_key_capacity]
  size_t bytes;       // total arena bytes of one layer
};

__host__ __device__ constexpr PrivLayout priv_layout(int32_t max_context,
                                                     int64_t index_key_capacity) {
  PrivLayout l{};
  l.max_context = max_context;
  l.index_key_capacity = index_key_capacity;
  l.sum_stride = m3batch::group_stride(max_context);
  l.group_max = priv::kGroupMax;
  l.keys = priv::align_up(l.group_max + size_t(kNCap) * size_t(l.sum_stride) * 4, 4096);
  l.bytes = priv::align_up(l.keys + size_t(index_key_capacity) * 4, 4096);
  return l;
}
__host__ __device__ constexpr PrivLayout priv_layout(const m3ia::IndexerBatchArgs &a) {
  return priv_layout(a.max_context, a.index_key_capacity);
}

// Byte offsets of the per-request and per-token records.
__host__ __device__ constexpr size_t claim_off(int B, int word) {
  return priv::kHdrClaims + size_t(B) * priv::kClaimSetBytes + size_t(word) * priv::kLine;
}
__host__ __device__ constexpr size_t ticket_proj_off(int tile, int pass) {
  return priv::kHdrTicketProj + (size_t(tile) * kTcMaxPasses + size_t(pass)) * 4;
}

} // namespace m3idxb
