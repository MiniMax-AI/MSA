#pragma once
#include "batch_layout.h"
#include "ia_m3_abi.h"
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace m3moe {

constexpr int kGrid = 148;
constexpr int kBlock = 384;
constexpr int kConsumerWarps = 8;
constexpr int kConsumerThreads = kConsumerWarps * 32;
constexpr int kProducerWarps = 4;
constexpr int kProducerThreads = kProducerWarps * 32;
constexpr int kWorld = 8;
constexpr int kConsumerRegs = 232;
constexpr int kProducerRegs = 40;
static_assert(kConsumerThreads * kConsumerRegs + kProducerThreads * kProducerRegs <= 65536,
              "register pool");

// Tokens of one call: kQ, the eight rows of one request; kQCap the token capacity of the
// shared-memory layouts (the activation image, the route table, the folds); the arena layout holds
// kNCap tokens (batch_layout.h).
constexpr int kQ = m3batch::kTokens;
constexpr int kQCap = 8;
constexpr int kNCap = m3batch::kNCap;
constexpr int kMaxB = m3batch::kMaxB;
static_assert(1 <= kQ && kQ <= kQCap, "the Q form lives inside the frozen 8-token capacity");
constexpr int kH = 7168;
constexpr int kG = kH / 32;
constexpr float kRmsNormEps = 1.0e-6f;
constexpr int kExperts = 384;
constexpr int kTopExperts = 4;
constexpr int kMoeF = 5120;
constexpr int kRoutedF = kMoeF / kWorld;
constexpr int kRoutedFGroups = kRoutedF / 32;
constexpr int kRoutedGateUpRows = 2 * kRoutedF;
constexpr int kSharedF = kRoutedF;
constexpr int kSharedFGroups = kRoutedFGroups;
constexpr int kSharedGateUpRows = kRoutedGateUpRows;
static_assert(kMoeF % (kWorld * 32) == 0 && kRoutedF % 32 == 0,
              "uniform group-aligned rank slices");
constexpr int kOwnerRows = kH / kWorld;
constexpr int kOwnerGroups = kOwnerRows / 32;

// Qmx row pitch of the activation slices: the 640 code bytes, the 20 scale bytes and padding to
// 688 B = 172 words, so that eight rows read 4 words apart (act_frag) hit 32 distinct banks.
constexpr int kMoeActQRowStride = kRoutedF + 48;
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

// MXFP8 Down pages: 64 rows x K320 (one K half of the rank's 640-wide slice), so a 64-row block of
// the slice is two consecutive pages (K half 0, then K half 1) and a page fits one ring slot.
constexpr int kDownRowsPerPage = 64;
constexpr int kDownPageTiles = kDownRowsPerPage / 16;
constexpr int kDownPageK = 320;
constexpr int kDownPageGroups = kDownPageK / 32;
constexpr int kDownKPages = kRoutedF / kDownPageK;
constexpr uint32_t kDownPageBytes = page_bytes(kDownPageTiles, kDownPageGroups);
constexpr int kDownPagesPerExpert = kH / kDownRowsPerPage; // 64-row blocks per expert
constexpr int kDownPagesPerSlice = kOwnerRows / kDownRowsPerPage;
constexpr size_t kDownExpertBytes = size_t(kDownPagesPerExpert) * kDownKPages * kDownPageBytes;
static_assert(kOwnerRows % kDownRowsPerPage == 0, "Down pages partition each owner slice");
static_assert(kDownKPages * kDownPageK == kRoutedF && kDownKPages == 2,
              "two K320 half pages per 64-row block of the rank slice");
static_assert(kDownExpertBytes == size_t(kH) * kRoutedF + size_t(kH) * kRoutedFGroups,
              "mode-0 pages = the raw bytes");

constexpr int kRoutedGuPackMode = 7;
constexpr int kSharedGuPackMode = 1;
constexpr int kRoutedDownPackMode = 5;
constexpr int kSharedDownPackMode = 0;
constexpr int kPageFormat = 4;
constexpr const char *kPackerFormatReceipt =
    "gu_mode7_panels421_slab1x_down_mode5_panels41_khalf_v1";

static_assert(kGuPageGroups == 7 * kConsumerWarps &&
                  kConsumerWarps * 112 == kGuPageGroups * kTileScaleBytes,
              "eight 112-B GU scale panels (7 groups each) tile the page's scale bytes");
static_assert(kDownPageGroups == 10 &&
                  kDownPageTiles * 2 * 80 == kDownPageTiles * kDownPageGroups * kTileScaleBytes,
              "eight 80-B Down scale panels (5 groups each) tile the page's scale bytes");
static_assert(routed_gu_scale_offset(0, 0) == 0 && routed_gu_scale_offset(4, 0) == 64 &&
                  routed_gu_scale_offset(6, 0) == 96 && routed_gu_scale_offset(7, 0) == 112 &&
                  routed_gu_scale_offset(kGuPageGroups - 1, 7) + 2 ==
                      kGuPageGroups * kTileScaleBytes,
              "GU panel layout: 4 pairs at +0, 2 at +64, 1 at +96, 112 B per warp");
static_assert(routed_down_scale_offset(0, 0, 0) == 0 && routed_down_scale_offset(0, 4, 0) == 64 &&
                  routed_down_scale_offset(0, 5, 0) == 80 &&
                  routed_down_scale_offset(1, 0, 0) == 160 &&
                  routed_down_scale_offset(kDownPageTiles - 1, kDownPageGroups - 1, 7) + 2 ==
                      kDownPageTiles * kDownPageGroups * kTileScaleBytes,
              "Down panel layout: 4 pairs at +0, 1 at +64, 80 B per (tile, K-half)");

// NVFP4 routed experts (sparse layers): two E2M1 codes per byte (low nibble = even K) and one E4M3
// scale per 16 K, read as they lie in the ring slot by tcgen05.mma.cta_group::1.kind::mxf4nvf4
// (one M128 x K64 MMA per K64 group): codes as K-major 8-row x 16-B core matrices, block scales
// as 512-B SFA blocks [lane 32][c 4][4 B] (lane l, word c = the four K16 scales of tile row
// 32 c + l) that the consumer copies into TMEM. An expert image is exactly its code + scale bytes.
//   GU page (slab s, K page kp) at page index kGuTcSlabs kp + s: 160 rows = the slab's 80 gate
//     channels 80 s .. +79, then its 80 up channels kRoutedF + 80 s .. +79, at K 256 kp .. +255.
//     Codes (20480 B): rows 0..127 as [kc 8][row 128][16 B] (K32 column kc, 2048 B each), then at
//     +16384 rows 128..159 as one 128-row K64 remainder tile [cj 8][r 32][16 B] holding K32
//     column 2 (cj % 4) + cj / 4 of row 128 + r, so tile rows 32 g .. +31 carry K64 group g of
//     rows 128..159 and a fifth MMA per page covers them. Scales (4 x 640 B, one per K64 group):
//     the SFA block of rows 0..127, then [r 32][4 B] for row 128 + r.
//   Down item 2 i + h of sibling group g (pages 4 j + g): pages down_spread_page(g, rank, 2 i)
//     and (.., 2 i + 1) as one M128 x K320 tile (tile rows 0..63 = page a, 64..127 = page b) over
//     K half h of the slice (slice columns 320 h .. +319); the 28 items of a group lie
//     consecutively, 23040 B each, group g at +g x 28 x 23040. Codes (2 x 10240 B): page a then
//     page b, each [rb 8][kc 10][row 8][16 B] (8-row block rb every 1280 B, K32 column kc at
//     +128 kc). Scales at +20480: five SFA blocks, one per K64 group of the half. The pairing
//     follows the rank's spread order, so a packed Down image belongs to one rank.
constexpr int kG16 = kH / 16;
constexpr int kRoutedFBlocks = kRoutedF / 16;
// Threads 0..79 of a slab own one channel each (the g1 gather and the fold), so the channel count
// is also a thread role; a routed CTA owns two slabs (threads 0..159).
constexpr int kGuTcSlabs = 8;                            // 80-channel slabs of the rank slice
constexpr int kGuTcSlabsPerCta = 2;                      // slabs of one routed GU CTA
constexpr int kGuTcSlabChannels = kRoutedF / kGuTcSlabs; // 80: gate (= up) channels of one slab
constexpr int kGuTcCtaChannels = kGuTcSlabChannels * kGuTcSlabsPerCta; // 160 per CTA
constexpr int kGuTcRows = 2 * kGuTcSlabChannels;          // 160: gate + up rows of a GU page
constexpr int kGuTcK = 256;                               // K per GU page
constexpr int kGuTcPages = kH / kGuTcK;                   // 28 K pages per slab
constexpr int kGuTcItems = kGuTcPages * kGuTcSlabsPerCta; // 56 ring items per routed GU CTA
constexpr int kGuTcGroups = kGuTcK / 64;                  // 4 K64 groups (one MMA each) per page
constexpr uint32_t kTcSfBlockBytes = 32u * 16u;           // 512: one SFA block (M128 x K64)
constexpr uint32_t kGuTcGroupScaleBytes =
    kTcSfBlockBytes + 32u * 4u; // 640: the block of rows 0..127, then rows 128..159
constexpr uint32_t kGuPage4PayloadBytes = uint32_t(kGuTcRows) * kGuTcK / 2u; // 20480: codes
constexpr uint32_t kGuPage4Bytes =
    kGuPage4PayloadBytes + uint32_t(kGuTcGroups) * kGuTcGroupScaleBytes; // 23040: codes + scales
constexpr size_t kGuExpert4Bytes =
    size_t(kGuTcSlabs) * kGuTcPages * kGuPage4Bytes;              // 5160960: 224 pages
constexpr int kDownTcGroups = kDownPageK / 64;                    // 5 K64 groups (MMAs) per item
constexpr uint32_t kDownTcSbo = uint32_t(kDownPageK / 32) * 128u; // 1280: 8-row code block stride
constexpr uint32_t kDownPage4PayloadBytes = uint32_t(kDownRowsPerPage) * kDownPageK / 2u; // 10240
constexpr uint32_t kDownItem4ScaleOff = 2u * kDownPage4PayloadBytes; // 20480: two pages' codes
constexpr uint32_t kDownItem4Bytes =
    kDownItem4ScaleOff + uint32_t(kDownTcGroups) * kTcSfBlockBytes;  // 23040: + five SFA blocks
constexpr int kDownPairs4PerSlab = kDownPagesPerExpert / 8;          // 14 page pairs per sibling
constexpr int kDownItems4PerSlab = kDownPairs4PerSlab * kDownKPages; // 28 items per sibling
constexpr size_t kDownExpert4Bytes = size_t(4) * kDownItems4PerSlab * kDownItem4Bytes; // 2580480
static_assert(kGuTcSlabChannels == 80 && kGuTcRows == 160 && kGuTcPages == 28 &&
                  kGuTcSlabs * kGuTcSlabChannels == kRoutedF && kGuTcCtaChannels == 160 &&
                  kGuTcGroups == 4 && kGuTcGroupScaleBytes == 640u &&
                  kGuPage4PayloadBytes == 8u * 128u * 16u + 8u * 32u * 16u &&
                  kGuPage4Bytes == 23040u && kGuPage4Bytes % 128u == 0u &&
                  kGuExpert4Bytes == 5160960u,
              "NVFP4 GU page: tile 0 = 128 rows x 8 K32 columns, rows 128..159 as one 128-row K64 "
              "remainder tile at +16384, then four 640-B K64 scale groups; 8 x 28 pages");
static_assert(kDownTcGroups == 5 && kDownTcSbo == 1280u && kTcSfBlockBytes == 512u &&
                  kRoutedFBlocks == 40 && kDownPage4PayloadBytes == 10240u &&
                  kDownItem4ScaleOff == 20480u && kDownItem4Bytes == 23040u &&
                  kDownItem4ScaleOff % 128u == 0u && kDownItem4Bytes % 128u == 0u &&
                  kDownItems4PerSlab == 28 && kDownExpert4Bytes == 2580480u,
              "NVFP4 Down item: two pages' codes over one K half, then five 512-B SFA blocks; "
              "4 x 28 items per expert");
// Down page order of sibling group g (pages 4 j + g, j in 0..27) on a rank: j starts at the
// first page past the rank's own owner slice (pages kDownPagesPerSlice rank .. + 13) and wraps to
// 0, so the own slice's pages come last. The Down producers issue pages in this order and the
// NVFP4 packer pairs pages 2 i and 2 i + 1 of it into Down items, so the packer and the kernel
// share one definition.
__host__ __device__ constexpr int down_spread_page(int g, int rank, int k) {
  constexpr int kPages = kDownPagesPerExpert / 4; // 28: the sibling group's pages
  const int first = (kDownPagesPerSlice * (rank + 1) - g + 3) / 4;
  const int i1 = first < kPages ? first : kPages;
  const int nfront = kPages - i1;
  return g + 4 * (k < nfront ? i1 + k : k - nfront);
}
constexpr int kPageFormatNvfp4 = 6;
constexpr const char *kPackerFormatReceiptNvfp4 =
    "nvfp4_gu_tile128_rem32_scales640_slab8_down_rankpairs_khalf_sfa512_v1";

constexpr int kRouterTileExperts = 16;
constexpr int kRouterPageK = 896;
constexpr int kRouterSplits = 4;
constexpr int kRouterK = kRouterPageK * 2;
constexpr int kRouterPagesPerTile = kH / kRouterPageK;
constexpr int kRouterTiles = kExperts / kRouterTileExperts;
constexpr int kRouterCtas = kRouterTiles * kRouterSplits;
constexpr uint32_t kRouterPageBytes = kRouterTileExperts * kRouterPageK * 2;
constexpr size_t kRouterPagesBytes = size_t(kRouterTiles) * kRouterPagesPerTile * kRouterPageBytes;
static_assert(kRouterSplits * kRouterK == kH && kRouterPagesBytes == 5505024u,
              "BF16 router pages cover all experts and K splits");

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

// Stamp words: one per CTA (0 .. kGrid - 1), then one per token at a stride of 32 words (its own
// 128-B line).
constexpr int kMoeQStampBase = kGrid;
constexpr int kNormTokenStampStride = 32;
constexpr int kMoeStampCount = kMoeQStampBase + kNormTokenStampStride * kNCap;
__host__ __device__ constexpr int norm_token_stamp(int t) {
  return kMoeQStampBase + t * kNormTokenStampStride;
}
static_assert(norm_token_stamp(kNCap - 1) < kMoeStampCount,
              "token-local NORM stamps of every token fit");

// The attention kernel's arena bytes and counter lines that the MoE kernel reads (ia_m3_abi.h): the
// all-gather records of the attention output (inbox2: [token][bank 2][owner kWorld][kAgRecPerTok]
// 16-B records; record 6 g + p of an owner's token row holds elements 32 g + 6 p .. +5 of the
// owner's 896-row slice, the sixth record of a group its last two), the counter that releases the
// residual rows X (kAgNormCtas arrivals per call on each of its replica lines, in the counter set
// of the call's request count) and the IA arena's epoch and use-count words (the MoE kernel reads
// the IA arena's words for that counter's target: the two arenas of a layer advance at their own
// pace).
namespace ia {
constexpr int kOwnerRows = m3ia::kOwnerRows;
constexpr int kAgRecPerGroup = m3ia::kAgRecPerGroup;
constexpr int kAgRecPerTok = m3ia::kAgRecPerTok;
constexpr int kAgNormCtas = 16;
constexpr size_t kCounters = m3ia::arena::kCounters;
constexpr size_t kCounterLine = m3ia::arena::kCounterLine;
constexpr size_t kEpochAttn = m3ia::arena::kEpochAttn;
constexpr size_t kInbox2 = m3ia::arena::kInbox2;
constexpr size_t kArenaBytes = m3ia::arena::kArenaBytes;
constexpr int kCntXqAttnReady = m3ia::kCntXqAttnReady;
constexpr int kCntReps = 4;
__host__ __device__ constexpr int cnt_rep(int id, int r) { return id + r; }
__host__ __device__ constexpr size_t counter_set_off(int b) {
  return m3ia::arena::counter_set_off(b);
}
__host__ __device__ constexpr size_t epoch_b_off(int b) { return m3ia::arena::epoch_b_off(b); }
__host__ __device__ constexpr size_t inbox2_off(uint32_t epoch, int owner, int tok, int rec) {
  return m3ia::arena::inbox2_off(epoch, owner, tok, rec);
}
static_assert(kAgRecPerTok == 168 && kOwnerRows == m3moe::kOwnerRows &&
                  cnt_rep(kCntXqAttnReady, 3) == kCntXqAttnReady + 3 &&
                  inbox2_off(2u, 0, 0, 0) == kInbox2 &&
                  inbox2_off(1u, 0, 0, 0) - kInbox2 == size_t(kWorld) * kAgRecPerTok * 16,
              "attention all-gather inbox: per token two banks of 8 owners x 168 records");
} // namespace ia

// ---- the MoE arena ------------------------------------------------------------------------------
// Laid out like the IA arena (ia_m3_abi.h): a header of persistent words (the counter sets, one of
// kCntCount lines per request count; the per-CTA epoch words; the per-CTA use counts of every
// request count; the stamps), then token-major record regions of kNCap tokens each, so a call of N
// tokens touches the first N / kNCap of every region. The layout is a function of kNCap alone
// (batch_layout.h).
namespace arena {
constexpr size_t kAlign = m3ia::arena::kAlign;
__host__ __device__ constexpr size_t align_up(size_t x) { return m3ia::arena::align_up(x); }

// header
constexpr size_t kCounters = 0x000000;
constexpr size_t kCounterLine = 128;
constexpr int kCounterLines = 64;                                         // kCntCount
constexpr size_t kCounterSetBytes = size_t(kCounterLines) * kCounterLine; // 8 KB
__host__ __device__ constexpr size_t counter_set_off(int b) {
  return kCounters + size_t(b - 1) * kCounterSetBytes;
}
constexpr size_t kEpochMoe = kCounters + size_t(kMaxB) * kCounterSetBytes; // [kGrid] u32
constexpr size_t kEpochWordsBytes = 1024;
static_assert(size_t(kGrid) * 4 <= kEpochWordsBytes, "per-CTA epoch words fit their 1 KB");
constexpr size_t kEpochB = kEpochMoe + kEpochWordsBytes; // [kMaxB][kGrid] u32
__host__ __device__ constexpr size_t epoch_b_off(int b) {
  return kEpochB + size_t(b - 1) * kEpochWordsBytes;
}
constexpr size_t kStamps = kEpochB + size_t(kMaxB) * kEpochWordsBytes; // [kMoeStampCount] u32
constexpr size_t kHeaderBytes = align_up(kStamps + size_t(kMoeStampCount) * 4);

// record regions (per-token bytes, then the region offsets)
constexpr int kActRoutedRecords = (kRoutedF / 16) * 6;
constexpr size_t kActRoutedStride =
    size_t(kActRoutedRecords) * 16; // the tagged NVFP4 activation image of one (token, selection)
constexpr size_t kActRoutedTok = size_t(kTopExperts) * kActRoutedStride; // [selection 4]
constexpr size_t kRouterPartTok =
    size_t(kRouterSplits) * kExperts * 8; // router partial records [split 4][384] x 8 B
constexpr size_t kNormRsStride = 128;
constexpr int kNormRsReps = 4;
constexpr size_t kNormRsTok =
    size_t(kNormRsReps) * kNormRsStride; // tagged normalization factor, 4 replicas
constexpr size_t kXqTok = size_t(kH);    // MXFP8 image row of the MoE input
constexpr size_t kXqScalesTok = size_t(kG);
constexpr size_t kActTok = size_t(kSharedF) * 2; // the shared expert's bf16 activation row
constexpr size_t kMoeInbox1Tok =
    2 * size_t(kWorld) * kDownPagesPerSlice * kTokSlots * kRsRecPerTok * kRecBytes; // RS records
constexpr size_t kMoeInbox2Tok = 2 * size_t(kWorld) * kMoeAgRecPerTok * kRecBytes;  // AG packets
// NVFP4 image of the MoE input per token (sparse layers): E2M1 codes [3584], E4M3 block scales
// [448], the FP32 token scale s_t at +4032, then 60 unused bytes; one 4096-B row per token.
constexpr size_t kXq4Stride = 4096;
constexpr size_t kXq4ScaleOff = kH / 2;
constexpr size_t kXq4TokScaleOff = kXq4ScaleOff + kG16;

constexpr size_t kActRouted = kHeaderBytes;
constexpr size_t kRouterPart = kActRouted + align_up(kActRoutedTok * kNCap);
constexpr size_t kNormRs = kRouterPart + align_up(kRouterPartTok * kNCap);
constexpr size_t kXq = kNormRs + align_up(kNormRsTok * kNCap);
constexpr size_t kXqScales = kXq + align_up(kXqTok * kNCap);
constexpr size_t kAct = kXqScales + align_up(kXqScalesTok * kNCap);
constexpr size_t kMoeInbox1 = kAct + align_up(kActTok * kNCap);
constexpr size_t kMoeInbox2 = kMoeInbox1 + align_up(kMoeInbox1Tok * kNCap);
constexpr size_t kXq4 = kMoeInbox2 + align_up(kMoeInbox2Tok * kNCap);
constexpr size_t kArenaBytes = align_up(kXq4 + align_up(kXq4Stride * kNCap));
static_assert(kXq4TokScaleOff + 4 <= kXq4Stride && kArenaBytes % kAlign == 0,
              "NVFP4 token rows fit their stride");

__host__ __device__ constexpr size_t act_routed_off(int sel, int tok) {
  return kActRouted + (size_t(tok) * kTopExperts + sel) * kActRoutedStride;
}
__host__ __device__ constexpr size_t router_part_off(int split, int tok) {
  return kRouterPart + (size_t(tok) * kRouterSplits + split) * size_t(kExperts) * 8;
}
__host__ __device__ constexpr size_t norm_rs_off(int tok, int rep) {
  return kNormRs + (size_t(tok) * kNormRsReps + (rep & (kNormRsReps - 1))) * kNormRsStride;
}
__host__ __device__ constexpr size_t moe_inbox1_off(uint32_t epoch, int src, int cprime, int tok,
                                                    int slot, int rec) {
  return kMoeInbox1 +
         ((((((size_t(tok) * 2 + (epoch & 1u)) * kWorld + src) * kDownPagesPerSlice + cprime) *
                kTokSlots +
            slot) *
           kRsRecPerTok) +
          rec) *
             kRecBytes;
}
__host__ __device__ constexpr size_t moe_inbox2_off(uint32_t epoch, int owner, int tok, int rec) {
  return kMoeInbox2 +
         ((((size_t(tok) * 2 + (epoch & 1u)) * kWorld + owner) * kMoeAgRecPerTok) + rec) *
             kRecBytes;
}
static_assert(moe_inbox1_off(1u, 0, 0, 0, 0, 0) - moe_inbox1_off(0u, 0, 0, 0, 0, 0) ==
                      kMoeInbox1Tok / 2 &&
                  moe_inbox2_off(1u, 0, 0, 0) - moe_inbox2_off(0u, 0, 0, 0) == kMoeInbox2Tok / 2 &&
                  moe_inbox1_off(0u, 0, 0, 1, 0, 0) - moe_inbox1_off(0u, 0, 0, 0, 0, 0) ==
                      kMoeInbox1Tok &&
                  moe_inbox2_off(0u, 0, 1, 0) - moe_inbox2_off(0u, 0, 0, 0) == kMoeInbox2Tok &&
                  moe_inbox1_off(1u, kWorld - 1, kDownPagesPerSlice - 1, kNCap - 1, kTokSlots - 1,
                                 kRsRecPerTok - 1) +
                          16 <=
                      kMoeInbox2 &&
                  moe_inbox2_off(1u, kWorld - 1, kNCap - 1, kMoeAgRecPerTok - 1) + 16 <= kXq4 &&
                  act_routed_off(kTopExperts - 1, kNCap - 1) + kActRoutedStride <= kRouterPart &&
                  router_part_off(kRouterSplits - 1, kNCap - 1) + size_t(kExperts) * 8 <= kNormRs &&
                  norm_rs_off(kNCap - 1, kNormRsReps - 1) + kNormRsStride <= kXq,
              "the record offsets of the last token lie inside their regions");
__host__ __device__ constexpr bool regions_hold(int n) {
  return size_t(n) * kXqTok <= kXqScales - kXq && size_t(n) * kXqScalesTok <= kAct - kXqScales &&
         size_t(n) * kActTok <= kMoeInbox1 - kAct && size_t(n) * kXq4Stride <= kArenaBytes - kXq4;
}
__host__ __device__ constexpr bool header_holds(int b) {
  return counter_set_off(b) + kCounterSetBytes <= kEpochMoe &&
         epoch_b_off(b) + size_t(kGrid) * 4 <= kStamps;
}
static_assert(m3batch::for_each_n(regions_hold),
              "every token count of the layout fits the token-major regions");
static_assert(m3batch::for_each_b(header_holds),
              "every request count of the layout has its counter set and use-count words");
} // namespace arena

enum CounterId : int {
  kCntNorm = 32,
  kCntRoutedIssued = 40,
  kCntGuSharedClaim = 56, // the shared GU tile claims of the call: zero between calls,
                          // one add per claim
  kCntCount = 64,
};
static_assert(kCntNorm < kCntRoutedIssued && kCntRoutedIssued < kCntGuSharedClaim &&
                  kCntGuSharedClaim < kCntCount && kCntCount == arena::kCounterLines,
              "counter lines fit");

struct MoeArgsMx {
  int rank;
  int nvfp4; // the routed experts' pages are NVFP4 (sparse layers); 0: MXFP8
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
  // hold FP4 codes and E4M3 block scales. Gate/up scales its FP32 accumulators by s_t * g1[e].
  // Down encodes its input with down_input_global[e] and scales its accumulators by alpha2[e].
  const uint8_t *sh_gu_pages;
  const uint8_t *sh_down_pages;
  const float *g1;
  const float *alpha2;
  const float *down_input_global;
};
static_assert(sizeof(MoeArgsMx) == 216, "MoeArgsMx ABI");

} // namespace m3moe
