#pragma once
// ABI of the multi-request MoE layer: the MoE weights' page formats (the packer formats of the
// single-request stack, ia_moe_q8_tp7), the MoE arena, the attention arena words the MoE kernel
// reads, the MoE kernel's arguments and the expert-major layer's arena regions and counter lines.
//
// MoE arena counter lines: one set of kCounterLines = 128 lines per request count B
// (arena::counter_set_off(B)):
//   0..31     the expert-major kernel's per-call tickets and done counts (moeb::Counter, the last
//             CTA of a call zeroes 0..30; 31 = kCntExit, monotonic)
//   32..63    unused (arena::kUnusedLine0 ..): no kernel arrives on them
//   64..95    the expert-major kernel's word arrays (moeb::Counter kCntDownTok .. kCntEnd)
//   96..127   the segment copies' own lines (kReservedLine0 ..), listed in each copy's expert-major
//             kernel (e.g. moe_b2_4/include/sm103/moe_expert_major.cuh); the whole-range
//             instances do not use them
#include "batch_layout.h"
#include "ia_m3_abi.h"
#include "request_table.h"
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

// kQ: the rows of one request; kQCap: the token capacity of the shared-memory layouts of the
// token-parallel operators (moe/include/sm103/moe_moe_mxfp8_ops.cuh). The expert-major layer serves
// N = 8 B tokens from the request table; the arena layout holds kNCap tokens (batch_layout.h).
constexpr int kQ = m3batch::kTokensPerRequest;
constexpr int kQCap = 8;
constexpr int kNCap = m3batch::kNCap;
constexpr int kMaxB = m3batch::kMaxB;
static_assert(1 <= kQ && kQ <= kQCap, "one request's rows fit the 8-token capacity");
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
// 688 B = 172 words, so that eight rows read 4 words apart (the MMA A-fragment loads) hit 32
// distinct banks.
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
// owner's 896-row slice, the sixth record of a group its last two; a segment whose instances use
// the attention-rank owner geometry, AttnOwners / attn_owner_count, reads 7 owners x 192 records
// of 1024-row slices in the same bytes), the counter that releases the
// residual rows X (x_ready_arrivals(N) = 2 N arrivals per call on each of its four replica lines,
// in the counter set of the call's request count) and the IA arena's counter sets (the MoE kernel
// multiplies the per-call count by the use count of B in its own arena's words, which the layer's
// receive call writes with the IA arena's value: ia_m3_abi.h, "Epochs and use counts").
namespace ia {
constexpr int kOwnerRows = m3ia::kOwnerRows;
constexpr int kAgRecPerGroup = m3ia::kAgRecPerGroup;
constexpr int kAgRecPerTok = m3ia::kAgRecPerTok;
__host__ __device__ constexpr uint32_t x_ready_arrivals(int n) { return m3ia::x_ready_arrivals(n); }
static_assert(x_ready_arrivals(8) == 16u && x_ready_arrivals(kNCap) == 2u * kNCap,
              "X-ready: two arrivals per token on each replica line");
constexpr size_t kCounters = m3ia::arena::kCounters;
constexpr size_t kCounterLine = m3ia::arena::kCounterLine;
constexpr size_t kEpochAttn = m3ia::arena::kEpochAttn;
constexpr size_t kInbox2 = m3ia::arena::kInbox2;
constexpr size_t kArenaBytes = m3ia::arena::kArenaBytes;
constexpr int kCntXqAttnReady = m3ia::kCntXqAttnReady;
constexpr int kCntReps = m3ia::kCntReps;
__host__ __device__ constexpr int cnt_rep(int id, int r) { return id + r; }
__host__ __device__ constexpr size_t counter_set_off(int b) {
  return m3ia::arena::counter_set_off(b);
}
__host__ __device__ constexpr size_t epoch_b_off(int b) { return m3ia::arena::epoch_b_off(b); }
__host__ __device__ constexpr size_t inbox2_off(uint32_t epoch, int owner, int tok, int rec) {
  return m3ia::arena::inbox2_off(epoch, owner, tok, rec);
}
// The owner geometry of the attention output of a segment's instances (ia_m3_abi.h AttnOwners).
template <int kCount> using AttnOwners = m3ia::AttnOwners<kCount>;
__host__ __device__ constexpr int attn_owner_count(int segment) {
  return m3ia::attn_owner_count(segment);
}
static_assert(kAgRecPerTok == 168 && kOwnerRows == m3moe::kOwnerRows &&
                  cnt_rep(kCntXqAttnReady, 3) == kCntXqAttnReady + 3 &&
                  inbox2_off(2u, 0, 0, 0) == kInbox2 &&
                  inbox2_off(1u, 0, 0, 0) - kInbox2 == size_t(kWorld) * kAgRecPerTok * 16,
              "attention all-gather inbox: per token two banks of 8 owners x 168 records");
} // namespace ia

// ---- the MoE arena ------------------------------------------------------------------------------
// Laid out like the IA arena (ia_m3_abi.h): a header of persistent words (the counter sets, one of
// kCounterLines lines per request count; the per-CTA epoch words; the per-CTA use counts of every
// request count; the stamps), then token-major record regions of kNCap tokens each, so a call of N
// tokens touches the first N / kNCap of every region. The layout is a function of kNCap alone.
namespace arena {
constexpr size_t kAlign = m3ia::arena::kAlign;
__host__ __device__ constexpr size_t align_up(size_t x) { return m3ia::arena::align_up(x); }

// header
constexpr size_t kCounters = 0x000000;
constexpr size_t kCounterLine = 128;
// Lines of one request count's set (the registry at the top of this file): the expert-major
// kernel's (moeb::Counter: 0..31 and its per-token / per-block word lines 64..95), the unused
// lines 32..63 and the segment copies' lines kReservedLine0 .. kCounterLines - 1.
constexpr int kCounterLines = 128;
constexpr int kUnusedLine0 = 32; // lines kUnusedLine0 .. + kUnusedLines - 1: no kernel arrives
constexpr int kUnusedLines = 32;
constexpr int kReservedLine0 = 96;
constexpr size_t kCounterSetBytes = size_t(kCounterLines) * kCounterLine; // 16 KB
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
// The expert-major kernel's scratch lies inside kMoeInbox1 (moeb::arena below lays it out: its RS
// inbox, the Down and shared partials, the BF16 router rows, the packed group rows, the split-major
// router rows, the pitched MXFP8 rows, the compact h rows, the Down B images, the shared Down
// images). Its length for a token capacity is a function of these early constants, and the
// region takes the larger of kNCap RS inbox rows (kMoeInbox1Tok) and this scratch
// (kMoeInbox1Bytes).
constexpr int kMoebRsRecPerSlice = (kOwnerRows + 2) / 3; // 299 records of 3 FP32 per owner slice
constexpr size_t kMoebPackRowBytes = 4096; // a packed token row (codes 3584, scales 448, s_t)
constexpr size_t kMoebNSplitPitch =
    size_t(kH / kRouterSplits) * 2 + 16;         // 3600: one K split of a BF16 router row
constexpr size_t kMoebXqPitch = size_t(kH) + 16; // 7184: an MXFP8 row at the staging pitch
constexpr size_t kMoebHRowBytes =
    size_t(kRoutedF) * 2;         // 1280: a compact BF16 h row of the rank slice
constexpr int kMoebTokBlock = 64; // tokens per router job / Down chunk / shared block
constexpr int kMoebGroupCap = 32; // tokens per expert group (tcgen05 N <= 32)
// A group's NVFP4 Down B image: codes [K32 column 20][kMoebGroupCap][16 B], block scales (the 40
// E4M3 block scales of token j at byte 40 j, contiguous; 48 B per token reserved); a 64-token
// chunk's MXFP8 Down B image: Qmx rows [64][kMoeActQRowStride], the BF16 scale words
// [kRoutedFGroups][64].
constexpr size_t kMoebDnImgBytes =
    size_t(kRoutedF / 32) * kMoebGroupCap * 16 + size_t(kMoebGroupCap) * 48; // 11776
constexpr size_t kMoebDnQmxBytes =
    size_t(kMoebTokBlock) * kMoeActQRowStride + size_t(kRoutedFGroups) * kMoebTokBlock * 2; // 46592
// Capacity bounds over the routings of n tokens (sum_e n_e = 4 n over m = min(kExperts, 4 n)
// non-empty experts): packed 8-row sub-blocks sum_e ceil(n_e / 8) <= n / 2 + 7 m / 8; groups of 32
// sum_e ceil(n_e / 32) <= m + 4 n / 32; chunks of 64 sum_e ceil(n_e / 64) <= m + 4 n / 64 (every
// non-empty expert adds at most one partial group / chunk).
__host__ __device__ constexpr int moeb_packed_subblocks_cap(int n) {
  const int m = kExperts < 4 * n ? kExperts : 4 * n;
  return n / 2 + (7 * m) / 8;
}
__host__ __device__ constexpr int moeb_groups_cap(int n) {
  const int m = kExperts < 4 * n ? kExperts : 4 * n;
  return m + (4 * n) / 32;
}
__host__ __device__ constexpr int moeb_chunks_cap(int n) {
  const int m = kExperts < 4 * n ? kExperts : 4 * n;
  return m + (4 * n) / kMoebTokBlock;
}
__host__ __device__ constexpr size_t moeb_scratch_bytes(int ncap) {
  const size_t rs = align_up(2 * size_t(kWorld) * kMoebRsRecPerSlice * kRecBytes * ncap);
  const size_t partial = align_up(size_t(kTopExperts) * kH * 4 * ncap);
  const size_t sh_partial = align_up(size_t(kH) * 4 * ncap);
  const size_t n_rows = align_up(size_t(kH) * 2 * ncap);
  const size_t packed = size_t(moeb_packed_subblocks_cap(ncap)) * 8 * kMoebPackRowBytes;
  const size_t n_split = size_t(kRouterSplits) * ncap * kMoebNSplitPitch;
  const size_t xq_pitched = size_t(ncap) * kMoebXqPitch;
  const size_t h_rows = size_t(kTopExperts) * ncap * kMoebHRowBytes;
  const size_t dn_nv = size_t(moeb_groups_cap(ncap)) * kMoebDnImgBytes;
  const size_t dn_mx = size_t(moeb_chunks_cap(ncap)) * kMoebDnQmxBytes;
  const size_t sh_q = size_t((ncap + kMoebTokBlock - 1) / kMoebTokBlock) * kMoebDnQmxBytes;
  return rs + partial + sh_partial + n_rows + packed + n_split + xq_pitched + h_rows +
         (dn_nv > dn_mx ? dn_nv : dn_mx) + sh_q;
}
constexpr size_t kMoeInbox1Bytes = align_up(kMoeInbox1Tok * kNCap) >
                                           align_up(moeb_scratch_bytes(kNCap))
                                       ? align_up(kMoeInbox1Tok * kNCap)
                                       : align_up(moeb_scratch_bytes(kNCap));
constexpr size_t kMoeInbox2 = kMoeInbox1 + kMoeInbox1Bytes;
constexpr size_t kXq4 = kMoeInbox2 + align_up(kMoeInbox2Tok * kNCap);
// The expert-major kernel's route records: two tagged 16-B records per token ({ids01, ids23, w0,
// epoch}, {w1, w2, w3, epoch}).
constexpr size_t kRouteTok = 32;
constexpr size_t kRoute = kXq4 + align_up(kXq4Stride * kNCap);
constexpr size_t kArenaBytes = align_up(kRoute + align_up(kRouteTok * kNCap));
static_assert(kXq4TokScaleOff + 4 <= kXq4Stride && kArenaBytes % kAlign == 0,
              "NVFP4 token rows fit their stride");
static_assert(kCounterSetBytes == 16384 && kEpochMoe == 1048576 && kStamps == 1115136 &&
                  kHeaderBytes == 1183744 && kMoeInbox2 == 221892608 && kRoute == 240504832 &&
                  kArenaBytes == 240521216,
              "the MoE arena layout of kNCap = 512");
__host__ __device__ constexpr size_t route_off(int tok) { return kRoute + size_t(tok) * kRouteTok; }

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
         size_t(n) * kActTok <= kMoeInbox1 - kAct && size_t(n) * kXq4Stride <= kRoute - kXq4 &&
         size_t(n) * kRouteTok <= kArenaBytes - kRoute;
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

struct MoeArgsMx {
  int rank;
  int nvfp4; // the routed experts' pages are NVFP4 (sparse layers); 0: MXFP8
  const m3batch::RequestTableTp7
      *requests; // the step's request table (the token / request counts of the call)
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
  // The shared expert's MXFP8 pages (one slot); sh_gu_pages == sh_down_pages == nullptr: the
  // layer has no shared expert (the dense-FFN layers), the kernel runs no shared units and adds
  // +0 in their place. nvfp4 != 0 (sparse layers): gu_pages / down_pages hold the routed
  // NVFP4 expert pages. g1 scales FC1, down_input_global encodes its BF16 output, and
  // alpha2 scales the completed FP32 Down dot product.
  const uint8_t *sh_gu_pages;
  const uint8_t *sh_down_pages;
  const float *g1;
  const float *alpha2;
  const float *down_input_global;
  // Diagnostic and fault-injection words; the host API always passes nullptr / 0.
  uint64_t *trace; // [kGrid][32] %globaltimer phase stamps of the layer's MoE half (nullptr: off)
  int delay_ns;    // hold the NORM rows and the OWNER all-gather publish back by this many ns
  int reserved;
};
static_assert(sizeof(MoeArgsMx) == 240, "MoeArgsMx ABI");

// ---- Expert-major MoE layer (N = 8 B tokens, B <= kMaxB) ---------------------------------------
// The weights, page formats and record formats above, with the work organised by expert
// (moe/include/sm103/moe_expert_major.cuh). It runs on the arena above: the attention all-gather
// records of the IA arena (ia::inbox2_off, N tokens), this arena's token-major regions (the router
// partials, the normalization factors, the images xq / xq4 / the shared activation, the h records
// in kActRouted, the all-gather packets in kMoeInbox2, the NORM stamps) and, inside the RS inbox
// region kMoeInbox1 (a slot serves one MoE structure per call; every record in it carries the
// slot's epoch tag, and the scratch below is written and read within one call, ordered by the
// call's counters), its own RS inbox, Down partials, the shared expert's partials, the BF16 router
// rows, the packed group rows and the staging copies / images past them (arena::kNSplit .. kEnd2).
// The route records live in kRoute. Its counters are the lines 0..31 and 64.. of the call's request
// count's set (moeb::Counter).
namespace moeb {
constexpr int kTokCap = kNCap;                    // tokens a call may hold (the layout's capacity)
constexpr int kTokTile = 8;                       // token tile of the BF16 router MMAs
constexpr int kGroupCap = 32;                     // tokens per expert group (tcgen05 N <= 32)
constexpr int kGroupsCap = kTopExperts * kTokCap; // groups at most (one token each)
constexpr int kPackRowBytes = 4096; // a packed token row (codes 3584, scales 448, s_t)
constexpr int kRouterBlock = 64;    // tokens per router job (8 tiles)
constexpr int kRsRecPerSlice =
    (kOwnerRows + 2) / 3;                          // 299 records of 3 FP32 per owner slice row set
constexpr int kDownPiecesPerTok = kTopExperts * 4; // 4 selections x 4 sibling slabs
constexpr int kShDownUnitsPerBlock = kDownPagesPerExpert; // 112 pages x 64 tokens per block
static_assert(kTokCap % kTokTile == 0 && kTokCap >= kTokTile, "whole token tiles");

// Counter lines of the call's request count's set (arena::counter_set_off(B)). The per-call lines
// (tickets, done counts, the per-token Down piece counts and the per-block shared Down counts) are
// zeroed by the last CTA to leave a call; kCntExit is monotonic (kGrid arrivals per call, so the
// last CTA of a call is the one that completes a multiple of kGrid).
enum Counter : int {
  kCntNormTicket = 0,
  kCntNormDone = 1,
  kCntRouterTicket = 2,
  kCntRouterDone = 3,
  kCntRouteTicket = 4,
  kCntRouteDone = 5,
  kCntPackTicket = 6,
  kCntPackDone = 7,
  kCntGuTicket = 8,
  kCntDownTicket = 9,
  kCntShGuTicket = 10,
  kCntShGuDone = 11,
  kCntShDownTicket = 12,
  kCntFinTicket = 13,
  kCntOwnerTicket = 14,
  kCntTailTicket = 15,
  kCntPerCall = 31, // lines 0 .. kCntPerCall - 1 are zeroed per call
  kCntExit = 31,    // monotonic
  kCntDownTok =
      64, // [kTokCap] u32, 32 per line: Down pieces of a token (target kDownPiecesPerTok), per call
  kCntShBlk = kCntDownTok +
      (kTokCap + 31) / 32, // [kTokCap / 64] u32: shared Down units of a token block, per call
  // [group / chunk] u32, 32 per line: the GU slab epilogues of an expert group (NVFP4) or the GU
  // units of a 64-token chunk (MXFP8) that have stored their compact h rows, then the release of
  // the group's / chunk's Down B image.
  kCntGroupDone = kCntShBlk + 1,
  kCntShQ = kCntGroupDone + (m3moe::arena::moeb_groups_cap(kTokCap) + 31) /
                                32, // [kTokCap / 64] u32: shared Down image per block
  kCntEnd = kCntShQ + 1,
};
static_assert(kCntTailTicket < kCntPerCall && kCntExit >= kCntPerCall &&
                  int(kCntExit) < arena::kUnusedLine0 &&
                  int(kCntDownTok) >= arena::kUnusedLine0 + arena::kUnusedLines &&
                  int(kCntEnd) <= arena::kCounterLines &&
                  (kTokCap + 63) / 64 * 4 <= int(arena::kCounterLine) &&
                  m3moe::arena::moeb_chunks_cap(kTokCap) <= m3moe::arena::moeb_groups_cap(kTokCap),
              "the expert-major counter lines 0..31 and 64.. leave lines 32..63 unused in every "
              "request count's set");
static_assert(kTokCap != 512 ||
                  (int(kCntGroupDone) == 81 && int(kCntShQ) == 95 && int(kCntEnd) == 96),
              "the 512-token layout's counter lines");
static_assert(int(kCntEnd) <= arena::kReservedLine0 &&
                  arena::kReservedLine0 + 32 == arena::kCounterLines,
              "the expert-major lines end below the reserved lines 96..127");

namespace arena {
using m3moe::arena::act_routed_off;
using m3moe::arena::moe_inbox2_off;
using m3moe::arena::route_off;
using m3moe::arena::router_part_off;
// Inside kMoeInbox1 (token-major sub-regions of kTokCap tokens each, then the packed rows).
constexpr size_t kInbox1Tok =
    2 * size_t(kWorld) * kRsRecPerSlice * kRecBytes;         // RS records [bank 2][src 8][299]
constexpr size_t kPartialTok = size_t(kTopExperts) * kH * 4; // Down partials [4][kH] f32
constexpr size_t kShPartialTok = size_t(kH) * 4;             // shared Down partial [kH] f32
constexpr size_t kNTok = size_t(kH) * 2;                     // the BF16 router row
constexpr size_t kInbox1 = m3moe::arena::kMoeInbox1;
constexpr size_t kPartial = kInbox1 + m3moe::arena::align_up(kInbox1Tok * kTokCap);
constexpr size_t kShPartial = kPartial + m3moe::arena::align_up(kPartialTok * kTokCap);
constexpr size_t kN = kShPartial + m3moe::arena::align_up(kShPartialTok * kTokCap);
constexpr size_t kPacked = kN + m3moe::arena::align_up(kNTok * kTokCap);
// Packed rows: every group's rows padded to a multiple of 8; sum_e ceil(n_e / 8) over the experts
// with sum_e n_e = 4 N is at most N / 2 + 7 m / 8 with m = min(kExperts, 4 N) non-empty experts
// (each adds at most 7 / 8 of a sub-block).
__host__ __device__ constexpr int packed_subblocks_cap(int n) {
  const int m = kExperts < 4 * n ? kExperts : 4 * n;
  return n / 2 + (7 * m) / 8;
}
constexpr size_t kPackedBytes = size_t(packed_subblocks_cap(kTokCap)) * 8 * kPackRowBytes;
constexpr size_t kEnd = kPacked + kPackedBytes;
// Staging copies and images past the packed rows (the same bytes the token-major regions above
// hold, laid out so that one bulk copy stages a whole token tile / group):
//   kNSplit    [split 4][kTokCap][kNSplitPitch]: the BF16 router row of a token split-major
//              (K split s = elements 1792 s .. +1791, 16 B of padding), so a router job's eight
//              consecutive tokens of a split are one copy;
//   kXqPitched [kTokCap][kXqPitch]: the MXFP8 row xq at the shared GU's staging pitch (eight
//              consecutive tokens are one copy);
//   kHBuf      [kGroupsCap][kHBufRowBytes]: the compact BF16 h row of table list position p
//              (the 640 h values of the rank slice, slab s chunk c at channels 80 s + 16 c), the
//              Down units' B source;
//   kDnImg     the Down B images, one per expert group (NVFP4: codes [20][npad][16 B], block
//              scales at kDnImgScalesRel (token j's 40 E4M3 scales at byte 40 j, 48 B per token
//              reserved); kDnImgBytes each, at most
//              kDnImgGroupsCap groups) or one per 64-token chunk (MXFP8: Qmx rows
//              [64][kMoeActQRowStride], BF16 scale words [20][64] at kDnQmxSclRel; kDnQmxBytes
//              each, at most kDnChunksCap chunks); a call runs one of the two forms;
//   kShQB      [kTokCap / 64][kDnQmxBytes]: the shared Down's Qmx image of a 64-token block.
constexpr size_t kNSplitPitch = m3moe::arena::kMoebNSplitPitch;            // 3600
constexpr size_t kXqPitch = m3moe::arena::kMoebXqPitch;                    // 7184
constexpr size_t kHBufRowBytes = m3moe::arena::kMoebHRowBytes;             // 1280
constexpr size_t kDnImgBytes = m3moe::arena::kMoebDnImgBytes;              // 11776
constexpr size_t kDnImgScalesRel = size_t(kRoutedF / 32) * kGroupCap * 16; // 10240
constexpr size_t kDnQmxBytes = m3moe::arena::kMoebDnQmxBytes;              // 46592
constexpr size_t kDnQmxSclRel = size_t(kRouterBlock) * kMoeActQRowStride;  // 44032
constexpr int kDnImgGroupsCap = m3moe::arena::moeb_groups_cap(kTokCap);    // 448
constexpr int kDnChunksCap = m3moe::arena::moeb_chunks_cap(kTokCap);       // 416
constexpr int kBlocksCap = (kTokCap + kRouterBlock - 1) / kRouterBlock;    // 8
constexpr size_t kNSplit = kEnd;
constexpr size_t kXqPitched = kNSplit + size_t(kRouterSplits) * kTokCap * kNSplitPitch;
constexpr size_t kHBuf = kXqPitched + size_t(kTokCap) * kXqPitch;
constexpr size_t kDnImg = kHBuf + size_t(kGroupsCap) * kHBufRowBytes;
constexpr size_t kDnImgBytesNv = size_t(kDnImgGroupsCap) * kDnImgBytes;
constexpr size_t kDnImgBytesMx = size_t(kDnChunksCap) * kDnQmxBytes;
constexpr size_t kShQB = kDnImg + (kDnImgBytesNv > kDnImgBytesMx ? kDnImgBytesNv : kDnImgBytesMx);
constexpr size_t kEnd2 = kShQB + size_t(kBlocksCap) * kDnQmxBytes;
static_assert(kEnd2 <= m3moe::arena::kMoeInbox1 + m3moe::arena::kMoeInbox1Bytes &&
                  kEnd2 - kInbox1 == m3moe::arena::moeb_scratch_bytes(kTokCap),
              "the expert-major scratch lies inside the RS inbox region kMoeInbox1, as its "
              "early bound lays it out");
static_assert(kInbox1 % 128 == 0 && kPartial % 128 == 0 && kShPartial % 128 == 0 && kN % 128 == 0 &&
                  kPacked % 128 == 0 && kNSplit % 128 == 0 && kXqPitched % 128 == 0 &&
                  kHBuf % 128 == 0 && kDnImg % 128 == 0 && kShQB % 128 == 0 && kEnd2 % 128 == 0 &&
                  kDnImgBytes % 128 == 0 && kDnQmxBytes % 128 == 0 && kNSplitPitch % 16 == 0 &&
                  kXqPitch % 16 == 0,
              "expert-major arena regions are 128-B aligned, the staging rows 16-B granules");
static_assert(packed_subblocks_cap(8) == 32 && packed_subblocks_cap(512) == 592,
              "packed row bound");
static_assert(kRsRecPerSlice == m3moe::arena::kMoebRsRecPerSlice &&
                  size_t(kPackRowBytes) == m3moe::arena::kMoebPackRowBytes &&
                  kRouterBlock == m3moe::arena::kMoebTokBlock &&
                  kGroupCap == m3moe::arena::kMoebGroupCap &&
                  kDnImgScalesRel + size_t(kGroupCap) * 40 <= kDnImgBytes &&
                  kDnQmxSclRel + size_t(kRoutedFGroups) * kRouterBlock * 2 == kDnQmxBytes,
              "the early scratch constants are the expert-major kernel's");
static_assert(kTokCap != 512 ||
                  (kEnd == 159371264 && kNSplit == 159371264 && kXqPitched == 166744064 &&
                   kHBuf == 170422272 && kDnImg == 173043712 && kShQB == 192425984 &&
                   kEnd2 == 192798720 && kDnImgGroupsCap == 448 && kDnChunksCap == 416 &&
                   m3moe::arena::kMoeInbox2 == 221892608),
              "the 512-token layout's expert-major regions");
__host__ __device__ constexpr size_t n_split_off(int split, int tok) {
  return kNSplit + (size_t(split) * kTokCap + size_t(tok)) * kNSplitPitch;
}
__host__ __device__ constexpr size_t xq_pitched_off(int tok) {
  return kXqPitched + size_t(tok) * kXqPitch;
}
__host__ __device__ constexpr size_t h_row_off(uint32_t pos) {
  return kHBuf + size_t(pos) * kHBufRowBytes;
}
__host__ __device__ constexpr size_t dn_img_off(int gid) {
  return kDnImg + size_t(gid) * kDnImgBytes;
}
__host__ __device__ constexpr size_t dn_qmx_off(int cid) {
  return kDnImg + size_t(cid) * kDnQmxBytes;
}
__host__ __device__ constexpr size_t sh_q_off(int blk) { return kShQB + size_t(blk) * kDnQmxBytes; }
__host__ __device__ constexpr size_t inbox1_off(uint32_t epoch, int src, int tok, int rec) {
  return kInbox1 + size_t(tok) * kInbox1Tok +
         ((size_t(epoch & 1u) * kWorld + src) * kRsRecPerSlice + rec) * kRecBytes;
}
__host__ __device__ constexpr size_t hrec_off(int tok, int sel) { return act_routed_off(sel, tok); }
__host__ __device__ constexpr size_t partial_off(int tok, int sel) {
  return kPartial + (size_t(tok) * kTopExperts + sel) * kH * 4;
}
__host__ __device__ constexpr size_t sh_partial_off(int tok) {
  return kShPartial + size_t(tok) * kShPartialTok;
}
__host__ __device__ constexpr size_t n_row_off(int tok) { return kN + size_t(tok) * kNTok; }
__host__ __device__ constexpr bool regions_hold(int n) {
  return size_t(n) * kInbox1Tok <= kPartial - kInbox1 &&
         size_t(n) * kPartialTok <= kShPartial - kPartial &&
         size_t(n) * kShPartialTok <= kN - kShPartial && size_t(n) * kNTok <= kPacked - kN &&
         size_t(packed_subblocks_cap(n)) * 8 * kPackRowBytes <= kPackedBytes &&
         n_split_off(kRouterSplits - 1, n - 1) + kNSplitPitch <= kXqPitched &&
         size_t(n) * kXqPitch <= kHBuf - kXqPitched &&
         size_t(kTopExperts) * n * kHBufRowBytes <= kDnImg - kHBuf &&
         size_t(m3moe::arena::moeb_groups_cap(n)) * kDnImgBytes <= kShQB - kDnImg &&
         size_t(m3moe::arena::moeb_chunks_cap(n)) * kDnQmxBytes <= kShQB - kDnImg &&
         size_t((n + kRouterBlock - 1) / kRouterBlock) * kDnQmxBytes <= kEnd2 - kShQB &&
         m3moe::arena::moeb_groups_cap(n) <= kDnImgGroupsCap &&
         m3moe::arena::moeb_chunks_cap(n) <= kDnChunksCap;
}
static_assert(m3batch::for_each_n(regions_hold),
              "every token count of the layout fits the expert-major regions");
static_assert(inbox1_off(1u, 0, 0, 0) - inbox1_off(0u, 0, 0, 0) == kInbox1Tok / 2 &&
                  inbox1_off(0u, 1, 0, 0) - inbox1_off(0u, 0, 0, 0) ==
                      size_t(kRsRecPerSlice) * kRecBytes &&
                  inbox1_off(1u, kWorld - 1, kTokCap - 1, kRsRecPerSlice - 1) + 16 <= kPartial,
              "expert-major RS inbox: per token two banks of 8 sources x 299 records");
} // namespace arena

// The kernel's view of its arguments: MoeArgsMx plus the step's token and request counts (read from
// the request table at entry); assembled in shared memory by one thread, read by every phase.
struct Args {
  int rank;
  int tokens;   // N = 8 B, 8 <= N <= kTokCap, a multiple of 8
  int requests; // B: the counter set and use-count words of the call
  int nvfp4;
  uint8_t *peers[kWorld];
  const uint8_t *ia_arena;
  __nv_bfloat16 *attn_out;
  const __nv_bfloat16 *residual_in;
  const __nv_bfloat16 *norm_weight;
  const float *bias;
  const uint8_t *router_pages;
  const uint8_t *gu_pages;
  const uint8_t *down_pages;
  const uint8_t *sh_gu_pages;
  const uint8_t *sh_down_pages;
  const float *g1;
  const float *alpha2;
  const float *down_input_global;
  __nv_bfloat16 *hidden_states;
  __nv_bfloat16 *residual_out;
  __nv_bfloat16 *output;
  __nv_bfloat16 *aux_out;
  int *route_ids;
  uint64_t *trace;
  int delay_ns;
  int reserved;
};
} // namespace moeb

} // namespace m3moe
