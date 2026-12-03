#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace m3idx_moe {

constexpr int kGrid = 152;
constexpr int kBlock = 384;
constexpr int kConsumerWarps = 8;
constexpr int kConsumerThreads = kConsumerWarps * 32;
constexpr int kProducerWarps = 4;
constexpr int kProducerThreads = kProducerWarps * 32;
constexpr int kWorld = 16;
constexpr int kConsumerRegs = 232;
constexpr int kProducerRegs = 40;
static_assert(kConsumerThreads * kConsumerRegs + kProducerThreads * kProducerRegs <= 65536,
              "register pool");

constexpr int kQ = 8;
constexpr int kQCap = 8;
static_assert(1 <= kQ && kQ <= kQCap, "the Q form lives inside the frozen 8-token capacity");
constexpr int kH = 7168;
constexpr int kG = kH / 32;
constexpr float kRmsNormEps = 1.0e-6f;
constexpr int kExperts = 384;
constexpr int kExpertSlots = kExperts + 1;
constexpr int kSharedSlot = kExperts;
constexpr int kTopExperts = 4;
constexpr int kMoeF = 5120;
constexpr int kRoutedF = kMoeF / kWorld;
constexpr int kRoutedFGroups = kRoutedF / 32;
constexpr int kRoutedGateUpRows = 2 * kRoutedF;
constexpr int kSharedF = kRoutedF;
constexpr int kSharedFGroups = kRoutedFGroups;
constexpr int kSharedGateUpRows = kRoutedGateUpRows;
static_assert(kMoeF % (kWorld * 32) == 0 && kRoutedF % 32 == 0,
              "uniform group-aligned TP16 slices");
constexpr int kOwnerRows = kH / kWorld;
constexpr int kOwnerGroups = kOwnerRows / 32;

constexpr int kMoeActQRowStride = kRoutedF + 16;
constexpr int kMoeActQScaleOff = kRoutedF;
static_assert(kMoeActQScaleOff + kRoutedFGroups <= kMoeActQRowStride && kMoeActQRowStride % 16 == 0,
              "Qmx row layout");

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

__host__ __device__ constexpr uint32_t routed_gu_scale_offset(int group, int pair) {
  const int i = group % 7;
  return uint32_t(group / 7) * 112u + (i < 4   ? uint32_t(pair * 8 + i * 2)
                                       : i < 6 ? 64u + uint32_t(pair * 4 + (i - 4) * 2)
                                               : 96u + uint32_t(pair * 2));
}

__host__ __device__ constexpr uint32_t routed_down_scale_offset(int tile, int group, int pair) {
  const int i = group % 5;
  return uint32_t(2 * tile + group / 5) * 80u +
         (i < 4 ? uint32_t(pair * 8 + i * 2) : 64u + uint32_t(pair * 2));
}
__host__ __device__ constexpr uint32_t frag_byte(int rr, int kk) {
  return uint32_t(((rr & 7) * 4 + ((kk & 15) >> 2)) * 16 + (((kk >> 4) * 2 + (rr >> 3)) * 4) +
                  (kk & 3));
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
              "mode-1 pages = the raw bytes");

constexpr int kDownRowsPerPage = 64;
constexpr int kDownPageTiles = kDownRowsPerPage / 16;
constexpr uint32_t kDownPageBytes = page_bytes(kDownPageTiles, kRoutedFGroups);
constexpr int kDownPagesPerExpert = kH / kDownRowsPerPage;
constexpr int kDownPagesPerSlice = kOwnerRows / kDownRowsPerPage;
constexpr size_t kDownExpertBytes = size_t(kDownPagesPerExpert) * kDownPageBytes;
static_assert(kOwnerRows % kDownRowsPerPage == 0, "Down pages partition each owner slice");
static_assert(kDownExpertBytes == size_t(kH) * kRoutedF + size_t(kH) * kRoutedFGroups,
              "mode-0 pages = the raw bytes");
constexpr size_t kExpertBytesPerRank = kGuExpertBytes + kDownExpertBytes;

constexpr int kRoutedGuPackMode = 7;
constexpr int kSharedGuPackMode = 1;
constexpr int kRoutedDownPackMode = 5;
constexpr int kSharedDownPackMode = 0;
constexpr int kPageFormat = 3;
constexpr const char *kPackerFormatReceipt = "gu_mode7_panels421_slab1x_down_mode5_panels41_seq_v1";

static_assert(kGuPageGroups == 7 * kConsumerWarps &&
                  kConsumerWarps * 112 == kGuPageGroups * kTileScaleBytes,
              "eight 112-B GU scale panels (7 groups each) tile the page's scale bytes");
static_assert(kRoutedFGroups == 10 &&
                  kDownPageTiles * 2 * 80 == kDownPageTiles * kRoutedFGroups * kTileScaleBytes,
              "eight 80-B Down scale panels (5 groups each) tile the page's scale bytes");
static_assert(routed_gu_scale_offset(0, 0) == 0 && routed_gu_scale_offset(4, 0) == 64 &&
                  routed_gu_scale_offset(6, 0) == 96 && routed_gu_scale_offset(7, 0) == 112 &&
                  routed_gu_scale_offset(kGuPageGroups - 1, 7) + 2 ==
                      kGuPageGroups * kTileScaleBytes,
              "GU panel layout: 4 pairs at +0, 2 at +64, 1 at +96, 112 B per warp");
static_assert(routed_down_scale_offset(0, 0, 0) == 0 && routed_down_scale_offset(0, 4, 0) == 64 &&
                  routed_down_scale_offset(0, 5, 0) == 80 &&
                  routed_down_scale_offset(1, 0, 0) == 160 &&
                  routed_down_scale_offset(kDownPageTiles - 1, kRoutedFGroups - 1, 7) + 2 ==
                      kDownPageTiles * kRoutedFGroups * kTileScaleBytes,
              "Down panel layout: 4 pairs at +0, 1 at +64, 80 B per (tile, K-half)");

// NVFP4 routed experts (sparse layers): two E2M1 codes per byte (low nibble = even K) and one E4M3
// scale per 16 K, read as they lie in the ring slot by tcgen05.mma.cta_group::1.kind::mxf4nvf4
// (one M128 x K64 MMA per K64 group): codes as K-major 8-row x 16-B core matrices, block scales
// as 512-B SFA blocks [lane 32][c 4][4 B] (lane l, word c = the four K16 scales of tile row
// 32 c + l) that the consumer copies into TMEM. An expert image is exactly its code + scale bytes.
//   GU page (slab s, K page kp) at page index 4 kp + s: 160 rows = the slab's 80 gate channels
//     80 s .. +79, then its 80 up channels kRoutedF + 80 s .. +79, at K 256 kp .. +255. Codes
//     (20480 B): rows 0..127 as [kc 8][row 128][16 B] (K32 column kc, 2048 B each), then at
//     +16384 rows 128..159 as one 128-row K64 remainder tile [cj 8][r 32][16 B] holding K32
//     column 2 (cj % 4) + cj / 4 of row 128 + r, so tile rows 32 g .. +31 carry K64 group g of
//     rows 128..159 and a fifth MMA per page covers them. Scales (4 x 640 B, one per K64 group):
//     the SFA block of rows 0..127, then [r 32][4 B] for row 128 + r.
//   Down item i of sibling group g (pages 4 j + g): pages down_spread_page(g, rank, 2 i) and
//     (.., 2 i + 1) as one M128 x K320 tile (tile rows 0..63 = page a, 64..127 = page b); the 14
//     items of a group lie consecutively, 23040 B each, group g at +g x 14 x 23040. Codes
//     (2 x 10240 B): page a then page b, each [rb 8][kc 10][row 8][16 B] (8-row block rb every
//     1280 B, K32 column kc at +128 kc). Scales at +20480: five SFA blocks, one per K64 group.
//     The pairing follows the rank's spread order, so a packed Down image belongs to one rank.
constexpr int kG16 = kH / 16;
constexpr int kRoutedFBlocks = kRoutedF / 16;
// Threads 0..79 of a slab CTA own one channel each (the g1 gather and the fold), so the channel
// count is also a thread role.
constexpr int kGuTcSlabChannels = kRoutedF / 4;  // 80: gate (= up) channels of one slab CTA
constexpr int kGuTcRows = 2 * kGuTcSlabChannels; // 160: gate + up rows of a GU page
constexpr int kGuTcK = 256;                      // K per GU page
constexpr int kGuTcPages = kH / kGuTcK;          // 28 K pages per slab
constexpr int kGuTcGroups = kGuTcK / 64;         // 4 K64 groups (one MMA each) per page
constexpr uint32_t kTcSfBlockBytes = 32u * 16u;  // 512: one SFA block (M128 x K64)
constexpr uint32_t kGuTcGroupScaleBytes =
    kTcSfBlockBytes + 32u * 4u; // 640: the block of rows 0..127, then rows 128..159
constexpr uint32_t kGuPage4PayloadBytes = uint32_t(kGuTcRows) * kGuTcK / 2u; // 20480: codes
constexpr uint32_t kGuPage4Bytes =
    kGuPage4PayloadBytes + uint32_t(kGuTcGroups) * kGuTcGroupScaleBytes;   // 23040: codes + scales
constexpr size_t kGuExpert4Bytes = size_t(4) * kGuTcPages * kGuPage4Bytes; // 2580480: 112 pages
constexpr int kDownTcGroups = kRoutedF / 64;                    // 5 K64 groups (MMAs) per item
constexpr uint32_t kDownTcSbo = uint32_t(kRoutedF / 32) * 128u; // 1280: 8-row code block stride
constexpr uint32_t kDownPage4PayloadBytes = uint32_t(kDownRowsPerPage) * kRoutedF / 2u; // 10240
constexpr uint32_t kDownItem4ScaleOff = 2u * kDownPage4PayloadBytes; // 20480: two pages' codes
constexpr uint32_t kDownItem4Bytes =
    kDownItem4ScaleOff + uint32_t(kDownTcGroups) * kTcSfBlockBytes; // 23040: + five SFA blocks
constexpr int kDownItems4PerSlab = kDownPagesPerExpert / 8; // 14 pair items per sibling group
constexpr size_t kDownExpert4Bytes = size_t(4) * kDownItems4PerSlab * kDownItem4Bytes; // 1290240
static_assert(kGuTcSlabChannels == 80 && kGuTcRows == 160 && kGuTcPages == 28 && kGuTcGroups == 4 &&
                  kGuTcGroupScaleBytes == 640u &&
                  kGuPage4PayloadBytes == 8u * 128u * 16u + 8u * 32u * 16u &&
                  kGuPage4Bytes == 23040u && kGuPage4Bytes % 128u == 0u,
              "NVFP4 GU page: tile 0 = 128 rows x 8 K32 columns, rows 128..159 as one 128-row K64 "
              "remainder tile at +16384, then four 640-B K64 scale groups");
static_assert(kDownTcGroups == 5 && kDownTcSbo == 1280u && kTcSfBlockBytes == 512u &&
                  kRoutedFBlocks == 20 && kDownPage4PayloadBytes == 10240u &&
                  kDownItem4ScaleOff == 20480u && kDownItem4Bytes == 23040u &&
                  kDownItem4ScaleOff % 128u == 0u && kDownItem4Bytes % 128u == 0u &&
                  kDownItems4PerSlab == 14 && kDownExpert4Bytes == 1290240u,
              "NVFP4 Down item: two pages' codes, then five 512-B SFA blocks; 4 x 14 items per "
              "expert");
// Down page order of sibling group g (pages 4 j + g, j in 0..27) on a rank: j starts at the
// first page past the rank's own owner slice (pages 7 rank .. 7 rank + 6) and wraps to 0, so the
// own slice's pages come last. The Down producers issue pages in this order and the NVFP4 packer
// pairs pages 2 i and 2 i + 1 of it into Down item i, so the packer and the kernel share one
// definition.
__host__ __device__ constexpr int down_spread_page(int g, int rank, int k) {
  constexpr int kPages = kDownPagesPerSlice * kTopExperts; // 28: the sibling group's pages
  const int i1 = (7 * rank + 7 - g + 3) / 4 < kPages ? (7 * rank + 7 - g + 3) / 4 : kPages;
  const int nfront = kPages - i1;
  return g + 4 * (k < nfront ? i1 + k : k - nfront);
}
constexpr int kPageFormatNvfp4 = 5;
constexpr const char *kPackerFormatReceiptNvfp4 =
    "nvfp4_gu_tile128_rem32_scales640_down_rankpairs_sfa512_v1";

constexpr int kRouterTileExperts = 16;
constexpr int kRouterPageK = 896;
constexpr int kRouterSplits = 4;
constexpr int kRouterK = kRouterPageK * 2;
constexpr int kRouterPagesPerTile = kH / kRouterPageK;
constexpr int kRouterTiles = kExperts / kRouterTileExperts;
constexpr int kRouterCtas = kRouterTiles * kRouterSplits;
constexpr uint32_t kRouterPageBytes = kRouterTileExperts * kRouterPageK * 2;
constexpr size_t kRouterPagesBytes = size_t(kRouterTiles) * kRouterPagesPerTile * kRouterPageBytes;
static_assert(kRouterSplits * kRouterK == kH, "router splits cover K");

constexpr int kRingSlots = 4;
constexpr uint32_t kRingSlotBytes = kGuPageBytes;
static_assert(kDownPageBytes <= kRingSlotBytes && kRouterPageBytes <= kRingSlotBytes &&
                  kGuPage4Bytes <= kRingSlotBytes && kDownItem4Bytes <= kRingSlotBytes,
              "every page (NVFP4 Down: every two-page item) fits one ring slot");
static_assert((kRingSlotBytes & 127u) == 0u, "ring slots are 128-B aligned");
constexpr uint32_t kRingBytes = kRingSlots * kRingSlotBytes;

constexpr int kRecBytes = 16;
constexpr int kRsRecPerTok = 22;
constexpr int kTokSlots = kTopExperts + 1;
constexpr int kMoeAgRecPerPage = kDownRowsPerPage / 8;
constexpr int kMoeAgPacketRecPerPage = kMoeAgRecPerPage + 1;
constexpr int kMoeAgRecPerTok = kDownPagesPerSlice * kMoeAgPacketRecPerPage;
static_assert(3 * kRsRecPerTok >= kDownRowsPerPage && 8 * kMoeAgRecPerPage == kDownRowsPerPage,
              "records cover a 64-row page");

constexpr int kMoeStampCount = 576;
constexpr int kMoeQStampBase = kGrid;
constexpr int kNormTokenStampStride = 32;
__host__ __device__ constexpr int norm_token_stamp(int t) {
  return kMoeQStampBase + t * kNormTokenStampStride;
}
static_assert(norm_token_stamp(kQCap - 1) < kMoeStampCount, "token-local NORM stamps fit");

namespace arena {
constexpr size_t kCounters = 0x000000;
constexpr size_t kCounterLine = 128;
constexpr size_t kEpochMoe = 0x002400;
constexpr size_t kStamps = 0x002800;
constexpr int kActRoutedRecords = (kRoutedF / 16) * 6;
constexpr size_t kActRoutedStride = size_t(kActRoutedRecords) * 16;
constexpr size_t kActRouted = 0x040000;
constexpr size_t kRouterPart = 0x2C0000;
constexpr size_t kNormRs = 0x2D8000;
constexpr size_t kNormRsStride = 128;
constexpr size_t kXq = 0x300000;
constexpr size_t kXqScales = 0x30E000;
constexpr size_t kAct = 0x310000;
constexpr size_t kMoeInbox1 = 0x340000;
constexpr size_t kMoeInbox2 = 0x650000;
// NVFP4 image of the MoE input per token (sparse layers): E2M1 codes [3584], E4M3 block scales
// [448], the FP32 token scale s_t at +4032, then 60 unused bytes; one 4096-B row per token.
constexpr size_t kXq4 = 0x690000;
constexpr size_t kXq4Stride = 4096;
constexpr size_t kXq4ScaleOff = kH / 2;
constexpr size_t kXq4TokScaleOff = kXq4ScaleOff + kG16;
constexpr size_t kArenaBytes = 0xA00000;
static_assert(kXq4TokScaleOff + 4 <= kXq4Stride && kXq4 + kQCap * kXq4Stride <= kArenaBytes,
              "NVFP4 token rows fit the arena");
static_assert(kEpochMoe + size_t(kGrid) * 4 <= kStamps &&
                  kStamps + size_t(kMoeStampCount) * 4 <= kActRouted,
              "epochs / stamps fit");
static_assert(kActRouted + size_t(kTopExperts) * kQCap * kActRoutedStride <= kRouterPart,
              "tagged routed activation image fits");
static_assert(kRouterPart + size_t(kRouterSplits) * kQCap * kExperts * 8 <= kNormRs &&
                  kNormRs + size_t(kQCap) * kNormRsStride <= kXq,
              "tagged normalization factors have disjoint arena bytes");
static_assert(kXq + size_t(kQCap) * kH <= kXqScales, "xq image fits");
static_assert(kXqScales + size_t(kQCap) * kG <= kAct &&
                  kAct + size_t(kQCap) * kSharedF * 2 <= kMoeInbox1,
              "scales / a_s fit");
static_assert(kMoeInbox1 + size_t(2) * kWorld * kDownPagesPerSlice * kQCap * kTokSlots *
                               kRsRecPerTok * kRecBytes <=
                  kMoeInbox2,
              "inbox1 fits");
static_assert(kMoeInbox2 + size_t(2) * kWorld * kQCap * kMoeAgRecPerTok * kRecBytes <= kXq4,
              "inbox2 fits below the NVFP4 token rows");

__host__ __device__ constexpr size_t moe_inbox1_off(uint32_t epoch, int src, int cprime, int tok,
                                                    int slot, int rec) {
  return kMoeInbox1 +
         (((((size_t(epoch & 1u) * kWorld + src) * kDownPagesPerSlice + cprime) * kQCap + tok) *
               kTokSlots +
           slot) *
              kRsRecPerTok +
          rec) *
             kRecBytes;
}
__host__ __device__ constexpr size_t moe_inbox2_off(uint32_t epoch, int owner, int tok, int rec) {
  return kMoeInbox2 +
         (((size_t(epoch & 1u) * kWorld + owner) * kQCap + tok) * kMoeAgRecPerTok + rec) *
             kRecBytes;
}
} // namespace arena

enum CounterId : int {
  kCntNorm = 32,
  kCntRoutedIssued = 40,
  kCntGuShared = 48,
  kCntCount = 64,
};
static_assert(kCntNorm < kCntRoutedIssued && kCntRoutedIssued < kCntGuShared &&
                  kCntGuShared < kCntCount,
              "counter lines fit");

struct MoeArgsMx {
  int rank;
  int past;
  uint8_t *peers[kWorld];
  __nv_bfloat16 *attn_out;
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

  const uint8_t *ia_arena;
  __nv_bfloat16 *aux_out;
  // The shared expert's MXFP8 pages (one slot). nvfp4 != 0 (sparse layers): gu_pages / down_pages
  // hold the routed experts' NVFP4 pages, and g1 / g2 [kExperts] the FP32 dequantization factors,
  // the reciprocals of each expert's gate_up / down global encode scale (the GU applies s_t g1 to
  // its FP32 accumulators, the Down s2 g2).
  const uint8_t *sh_gu_pages;
  const uint8_t *sh_down_pages;
  const float *g1;
  const float *g2;
  int nvfp4;
  int reserved; // explicit padding to the struct's 8-byte alignment
};
static_assert(sizeof(MoeArgsMx) == 280, "MoeArgsMx ABI");

} // namespace m3idx_moe
