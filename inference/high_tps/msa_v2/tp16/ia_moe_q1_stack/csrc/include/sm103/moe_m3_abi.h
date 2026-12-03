#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace m3moe {

constexpr int kGrid = 152;
constexpr int kBlock = 384;
constexpr int kConsumerWarps = 8;
constexpr int kConsumerThreads = kConsumerWarps * 32;
constexpr int kProducerWarps = 4;
constexpr int kProducerThreads = kProducerWarps * 32;
constexpr int kWorld = 16;
constexpr int kConsumerRegs = 232;
constexpr int kProducerRegs = 40;
static_assert(kConsumerThreads * kConsumerRegs + kProducerThreads * kProducerRegs <= 65536, "register pool");

constexpr int kQ = 1;
constexpr int kQCap = 8;

static_assert(1 <= kQ && kQ <= kQCap, "live token count fits the 8-token layouts");
constexpr int kH = 7168;
constexpr int kG = kH / 32;
constexpr float kRmsNormEps = 1.0e-6f;
constexpr int kExperts = 384;
constexpr int kTopExperts = 4;
constexpr int kSharedSlot = kExperts;
constexpr int kExpertSlots = kExperts + 1;
constexpr int kMoeF = 5120;
constexpr int kRoutedF = kMoeF / kWorld;
constexpr int kRoutedFGroups = kRoutedF / 32;
constexpr int kRoutedGateUpRows = 2 * kRoutedF;
constexpr int kSharedF = kRoutedF;
constexpr int kSharedFGroups = kRoutedFGroups;
constexpr int kSharedGateUpRows = kRoutedGateUpRows;
static_assert(kMoeF % (kWorld * 32) == 0, "F must be a multiple of world x 32 (group-aligned slices)");
constexpr int kOwnerRows = kH / kWorld;
constexpr int kOwnerGroups = kOwnerRows / 32;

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

constexpr int kGuPageK = 1792;
constexpr int kGuPages = kH / kGuPageK;
constexpr int kGuPageGroups = kGuPageK / 32;
constexpr uint32_t kGuPageBytes = page_bytes(1, kGuPageGroups);
constexpr int kGuTilesPerExpert = kRoutedF / 8;
constexpr int kGuPagesPerExpert = kGuTilesPerExpert * kGuPages;
constexpr size_t kGuExpertBytes = size_t(kGuPagesPerExpert) * kGuPageBytes;
static_assert(kGuPageGroups == 7 * kConsumerWarps, "seven GU groups per consumer warp per page");
static_assert(kGuExpertBytes == size_t(kRoutedGateUpRows) * kH + size_t(kRoutedGateUpRows) * kG,
              "GU pages = raw bytes");

constexpr int kDownRowsPerPage = 64;
constexpr int kDownPageTiles = kDownRowsPerPage / 16;
constexpr uint32_t kDownPageBytes = page_bytes(kDownPageTiles, kRoutedFGroups);
constexpr int kDownPagesPerExpert = kH / kDownRowsPerPage;
constexpr int kDownPagesPerSlice = kOwnerRows / kDownRowsPerPage;
constexpr size_t kDownExpertBytes = size_t(kDownPagesPerExpert) * kDownPageBytes;
static_assert(kOwnerRows % kDownRowsPerPage == 0, "Down pages partition each output-owner slice");
static_assert(kDownExpertBytes == size_t(kH) * kRoutedF + size_t(kH) * kRoutedFGroups, "Down pages = raw bytes");
static_assert(kGuExpertBytes + kDownExpertBytes == 7096320, "per-expert byte budget per rank");

constexpr int kRouterTileExperts = 16;
constexpr int kRouterPageK = 896;
constexpr int kRouterSplits = 4;
constexpr int kRouterTiles = kExperts / kRouterTileExperts;
constexpr int kRouterCtas = kRouterTiles * kRouterSplits;
constexpr int kRouterPagesPerTile = kH / kRouterPageK;
constexpr uint32_t kRouterPageBytes = kRouterTileExperts * kRouterPageK * 2;
constexpr size_t kRouterPagesBytes = size_t(kRouterTiles) * kRouterPagesPerTile * kRouterPageBytes;

constexpr int kRouterJobExperts = 4;
constexpr uint32_t kRouterRowBytes = uint32_t(kH) * 2;

constexpr int kRouterHalfK = kH / 2;
constexpr uint32_t kRouterHalfBytes = uint32_t(kRouterHalfK) * 2;
constexpr uint32_t kRouterHalfOff = kRouterHalfBytes + 32;
static_assert(kRouterCtas * kRouterJobExperts == kExperts, "96 row jobs cover the 384 experts exactly once");
static_assert(2 * kRouterRowBytes == kRouterPageBytes && size_t(kExperts) * kRouterRowBytes == kRouterPagesBytes,
              "row pages = raw router bytes");

constexpr uint32_t kRouterPageStride = 4u * kRouterHalfOff;
constexpr size_t kRouterImageBytes = size_t(kRouterCtas) * 2 * kRouterPageStride;
static_assert(2 * kRouterHalfBytes == kRouterRowBytes && kRouterHalfOff % 128u == 32u && (kRouterHalfOff & 15u) == 0u &&
                  3u * kRouterHalfOff + kRouterHalfBytes <= kRouterPageBytes + 128u,
              "four half rows per page, 16-B aligned, bank spread");

// NVFP4 routed experts (sparse layers): two E2M1 codes per byte (low nibble = even K), one E4M3 scale per 16 K;
// tiles are mma.sync.m16n8k16 f16 A fragments after an exact E2M1 -> f16 decode. A fragment word (lane l, K16 block b):
// byte 0 = row l/4, K 2(l%4) .. +1; byte 1 = row l/4 + 8; bytes 2 / 3 = the same rows at K + 8.
//   GU page (16 rows x 1792 K): eight 2048-B consumer-warp regions (warp w: K16 blocks 14 w .. 14 w + 13, pair i = its
//     blocks 2i, 2i + 1), each four [lane 32][16 B] groups: group g = 0..2 holds the lane's two words of pair 2g, then
//     of pair 2g + 1; group 3 holds its two words of pair 6, then scale words q and 4 + q (q = lane & 3) of its row
//     pair p = lane >> 2, scale word i = {s[p][2i], s[p+8][2i], s[p][2i+1], s[p+8][2i+1]} (word 7 = zero pad); the
//     routed worker page permutation of the MXFP8 pages.
//   Down page (64 rows x 320 K): payload [tile 4][pair 10][lane 32][2 words], then [tile 4][pair p 8][10 x 4 B] scale
//     panels (pair j = blocks 2j, 2j + 1); the routed worker page permutation.
constexpr int kG16 = kH / 16;
constexpr int kRoutedFBlocks = kRoutedF / 16;
constexpr uint32_t kGuPage4PayloadBytes = 16u * kGuPageK / 2u;
constexpr uint32_t kGuPage4Bytes = kGuPage4PayloadBytes + 8u * 8u * 32u;
constexpr size_t kGuExpert4Bytes = size_t(kGuPagesPerExpert) * kGuPage4Bytes;
constexpr uint32_t kDownPage4PayloadBytes = uint32_t(kDownRowsPerPage) * kRoutedF / 2u;
constexpr uint32_t kDownPage4PanelBytes = uint32_t(kRoutedFBlocks / 2) * 4u;
constexpr uint32_t kDownPage4Bytes = kDownPage4PayloadBytes + 4u * 8u * kDownPage4PanelBytes;
constexpr size_t kDownExpert4Bytes = size_t(kDownPagesPerExpert) * kDownPage4Bytes;
static_assert(kGuPage4PayloadBytes == 8u * 7u * 32u * 8u && kGuPage4Bytes == 16384u, "NVFP4 GU page");
// Per consumer warp: 1792 B of code words plus its 256 B of scale words, interleaved per lane (see the packer).
constexpr uint32_t kGuPage4WarpBytes = kGuPage4Bytes / uint32_t(kConsumerWarps); // 2048: one consumer warp's region
static_assert(kGuPage4WarpBytes == 2048u, "four [lane][16 B] groups per warp");
static_assert(kDownPage4PayloadBytes == 4u * 10u * 32u * 8u && kDownPage4Bytes == 11520u && kRoutedFBlocks == 20,
              "NVFP4 Down page");
// Routed worker page permutations (both formats): a GU worker takes 8 pages (2 tiles x 4 K pages), a Down worker 4.
constexpr int kRoutedGuPagesPerWorker = 8;
constexpr int kRoutedDownPagesPerWorker = 4;

constexpr int kRingSlots = 5;
constexpr uint32_t kRingSlotBytes = kGuPageBytes;
static_assert(kDownPageBytes <= kRingSlotBytes && kRouterPageBytes <= kRingSlotBytes, "every page fits one ring slot");
static_assert((kRingSlotBytes & 127u) == 0u, "ring slots are 128-B aligned");
// Also a routed GU worker's flat NVFP4 staging (8 GU pages + its 4th Down page); the ops header asserts the fit.
constexpr uint32_t kRingBytes = kRingSlots * kRingSlotBytes;

constexpr int kRecBytes = 16;
constexpr int kRsRecPerTok = 22;
constexpr int kTokSlots = kTopExperts + 1;
constexpr int kRecElems = 6;
constexpr int kAgRecPerPage = (kDownRowsPerPage + kRecElems - 1) / kRecElems;

constexpr int kAgRecStride = 16;
constexpr int kAgTokCap = 4;
constexpr int kMoeAgRecPerTok = kDownPagesPerSlice * kAgRecStride;
static_assert(kAgRecPerPage <= kAgRecStride && kAgRecStride * kRecBytes == 256 && kQ <= kAgTokCap,
              "AG part blocks are 2 whole lines");

constexpr int kMoeActQRowStride = kRoutedF + 16;
constexpr int kMoeActQScaleOff = kRoutedF;

namespace arena {
constexpr size_t kCounters = 0x000000;
constexpr size_t kCounterLine = 128;
constexpr size_t kEpochMoe = 0x002000;
constexpr size_t kStamps = 0x002400;
constexpr int kStampWords = 256;
constexpr size_t kRouterPart = 0x003000;
constexpr size_t kNormBf = 0x010000;
constexpr size_t kAct = 0x03B000;
constexpr size_t kActRouted = 0x03D000;
constexpr size_t kMoeInbox1 = 0x050000;
constexpr size_t kMoeInbox2 = 0x360000;
constexpr size_t kArenaBytes = 0x400000;
static_assert(kEpochMoe + size_t(kGrid) * 4 <= kStamps && kStamps + size_t(kStampWords) * 4 <= kRouterPart,
              "epochs / stamps fit");
static_assert(kRouterPart + size_t(4) * kQCap * kExperts * 4 <= kNormBf,
              "the logit record region fits below the norm rows");

constexpr int kRouterRecCopies = 8;
constexpr size_t kRouterRecCopyBytes = size_t(kExperts) * 8;
static_assert(size_t(kRouterRecCopies) * kRouterRecCopyBytes <= size_t(4) * kQCap * kExperts * 4,
              "replicated logit records fit the logit region");
static_assert(kNormBf + size_t(kQCap) * kH * 2 <= kAct, "norm bf16 rows fit below the shared activation records");
static_assert(kAct + size_t(kQCap) * kSharedF * 2 <= kActRouted, "shared activation fits");
// Routed activation records at kActRouted: kActRecCopies identical copies [copy][selection 4][channel 320] of 8-B words
// {FP32 value bits | epoch << 32}, one st.relaxed.gpu per copy; a Down worker polls copy expert_local % kActRecCopies
// with ld.relaxed.gpu until the tag equals its epoch (28 workers per selection, 7 pollers per copy).
constexpr int kActRecCopies = 4;
static_assert(kActRouted + size_t(kActRecCopies) * kTopExperts * kRoutedF * 8 <= kMoeInbox1, "routed activation records fit");
static_assert(kMoeInbox1 + size_t(2) * kWorld * kDownPagesPerSlice * kQCap * kTokSlots * kRsRecPerTok * kRecBytes <=
                  kMoeInbox2,
              "inbox1 fits");
static_assert(kMoeInbox2 + size_t(2) * kWorld * kAgTokCap * kMoeAgRecPerTok * kRecBytes <= kArenaBytes &&
                  (kMoeInbox2 & 255) == 0,
              "inbox2 fits, 256-B aligned");

__host__ __device__ constexpr size_t moe_inbox1_off(uint32_t epoch, int src, int cp, int tok, int slot, int rec) {
  return kMoeInbox1 +
         (((((size_t(epoch & 1u) * kWorld + src) * kDownPagesPerSlice + cp) * kQCap + tok) * kTokSlots + slot) *
              kRsRecPerTok +
          rec) *
             kRecBytes;
}
__host__ __device__ constexpr size_t moe_inbox2_off(uint32_t epoch, int owner, int tok, int rec) {
  return kMoeInbox2 + (((size_t(epoch & 1u) * kWorld + owner) * kAgTokCap + tok) * kMoeAgRecPerTok + rec) * kRecBytes;
}
} // namespace arena

enum CounterId : int {
  kCntNorm = 0,
  kCntNormBf = 1,       // reserved: no BF16 n row is published (the router and shared GU CTAs form n privately)
  kCntRouter = 2,       // reserved: the logit records carry their own epoch tag
  kCntRouterLanded = 4, // reserved: the router CTAs publish through kCntRouterPub (one arrival per CTA and call)
  kCntRouterPub = 5,

  kCntGuTok0 = 8,

  kCntCount = 64,
};

__host__ __device__ constexpr int norm_token_stamp(int t) { return 32 * t; }
static_assert(norm_token_stamp(kQCap - 1) < arena::kStampWords, "token stamps fit");

enum LaunchFlag : uint32_t {
  kLaunchPdlWait = 1u << 0,
  kLaunchPdlTrigger = 1u << 1,
  // No TAIL: the next x reader takes the remote slices from this kernel's all-gather records.
  kLaunchNoTail = 1u << 2,
  // The NORM CTA, the router CTAs and the shared GU CTAs take attn_out from the IA receive's epoch-tagged records and
  // stage residual_in after the IA kernels' kCntMoeIn arrival (both in in_arena), not after griddepcontrol.wait; they
  // wait before their end (trigger / exit).
  kLaunchInReady = 1u << 3,

};

struct MoeArgsMx {
  int rank;
  uint32_t launch_flags;
  uint8_t *peers[kWorld];
  const __nv_bfloat16 *attn_out;
  const __nv_bfloat16 *residual_in;
  const __nv_bfloat16 *norm_weight;
  const float *bias;
  const uint8_t *router_pages;
  const uint8_t *gu_pages;

  const uint8_t *down_pages;

  __nv_bfloat16 *hidden_states;
  __nv_bfloat16 *residual_out;
  __nv_bfloat16 *output;
  int *route_ids;
  // Value-free L2 prefetches after the expert work (nullptr = none): the next IA kernel's projection pages.
  const uint8_t *pf_next;
  uint32_t pf_next_bytes;
  // kLaunchPdlTrigger: the history (device word or int) and the compact-block count from which the trigger fires.
  const int32_t *past_dev;
  int past;
  int early_min_blocks;
  // ... and its gammas and arena control lines (CTA 0).
  const uint8_t *pf_vec[4];
  uint32_t pf_vec_bytes[4];
  // Rank 0 after a kIaIdsDeferred kernel (nullptr = none): that index layer's own arena (ids, epoch word) and its peer
  // arenas; token CTAs 1..15 push the ids to the attention ranks' id inboxes.
  const uint8_t *ids_arena;
  uint8_t *ids_peers[kWorld];
  // kLaunchInReady: the IA arena of this layer (kCntMoeIn counter, attn_out records).
  const uint8_t *in_arena;
  // The shared expert's MXFP8 pages (one slot); routed slots of gu_pages / down_pages are NVFP4
  // pages when nvfp4 != 0 (sparse layers).
  const uint8_t *sh_gu_pages;
  const uint8_t *sh_down_pages;
  const float *g1;                // Per-expert reciprocal gate/up weight scale.
  const float *down_input_global; // FC2 activation encode scale.
  const float *alpha2;            // FC2 input and weight reciprocal scales multiplied in FP32.
  int nvfp4;
  int reserved; // explicit tail padding (sizeof stays a multiple of 8)
};
static_assert(sizeof(MoeArgsMx) == 496, "MoeArgsMx ABI");

} // namespace m3moe
