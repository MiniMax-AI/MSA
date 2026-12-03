#pragma once
// Geometry of the tensor core projection units of the multi-request TP7 attention (PROJ and OPROJ):
// the unit page format, the weight tables (QK main, QK tail, Wo), the unit -> (tile, page range)
// maps, the token image (B operand) layout, the tensor memory columns and the op scratch map of a
// unit phase, and the page packer's per-item function. Host and device: no CUDA intrinsics, so host
// code compiles it with a plain C++ compiler.
//
// One unit multiplies a 128-row weight tile over a range of whole 256-wide K pages with the tokens
// of a 128-token pass: tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale, M128 x N128 x K32 (E4M3
// x E4M3, one UE8M0 scale per row and K32 block). A page is one ring slot: the codes [K block
// 2][row 128][128 B] (the 16-B chunk c of row r at chunk c ^ (r & 7), the SWIZZLE_128B K-major
// atom), then the scales [row 128][8 B] (byte k = K32 block k of the page).
#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define M3IA_UNIT_HD __host__ __device__
#else
#define M3IA_UNIT_HD
#endif

namespace m3ia {
namespace unit_geom {

// ---- page ----
constexpr int kTileRows = 128;   // M: weight rows of a tile
constexpr int kPassTokens = 128; // N: tokens of a pass
constexpr int kPageK = 256;      // K elements of a page
constexpr int kKBlock = 128;     // K elements (bytes of E4M3) of one SW128 K block
constexpr int kKBlocksPerPage = kPageK / kKBlock;
constexpr int kSfK = 32;                                         // K elements per UE8M0 scale
constexpr int kSfPerRow = kPageK / kSfK;                         // scale bytes of a row per page
constexpr int kKSteps = kPageK / kSfK;                           // MMAs (K32 steps) per page
constexpr uint32_t kKBlockBytes = uint32_t(kTileRows) * kKBlock; // 16,384
constexpr uint32_t kPageCodeBytes = uint32_t(kKBlocksPerPage) * kKBlockBytes; // 32,768
constexpr uint32_t kPageSfBytes = uint32_t(kTileRows) * kSfPerRow;            // 1,024
constexpr uint32_t kPageBytes = kPageCodeBytes + kPageSfBytes;                // 33,792
static_assert(kPageCodeBytes == 32768 && kPageSfBytes == 1024 && kPageBytes == 33792,
              "unit page bytes");

// Byte offset of element (row, k) (k < kPageK) inside a page, and of scale byte kb (< kSfPerRow) of
// a row.
M3IA_UNIT_HD constexpr uint32_t code_off(int row, int k) {
  return uint32_t(k / kKBlock) * kKBlockBytes + uint32_t(row) * kKBlock +
         uint32_t(((((k % kKBlock) >> 4) ^ (row & 7)) << 4) | (k & 15));
}
M3IA_UNIT_HD constexpr uint32_t sf_off(int row, int kb) {
  return kPageCodeBytes + uint32_t(row) * kSfPerRow + uint32_t(kb);
}
static_assert(code_off(0, 0) == 0 && code_off(1, 16) == kKBlock &&
                  code_off(0, kKBlock) == kKBlockBytes &&
                  code_off(kTileRows - 1, kPageK - 1) == kPageCodeBytes - 1 - 7 * 16 &&
                  sf_off(kTileRows - 1, kSfPerRow - 1) == kPageBytes - 1,
              "page layout: two swizzled K blocks, then the scale rows");

// ---- token image (B operand of a pass) ----
// codes [K block][ncap][128 B] (the 16-B chunk c of token t at chunk c ^ (t & 7)), scales
// [page][ncap][8 B]. A pass's page j is three 1-D bulk copies of ntok rows each into a B stage of
// the page's geometry ([K block 2][token 128][128 B], then [token 128][8 B]); tok0 is a multiple of
// 8 so that the stage rows keep the image's swizzle phase.
constexpr uint32_t kBRowBytes =
    uint32_t(kKBlocksPerPage) * kKBlock + kSfPerRow; // 264 bytes per token and page
M3IA_UNIT_HD constexpr size_t img_code_off(int tok, int kpos, int ncap) {
  return (size_t(kpos / kKBlock) * size_t(ncap) + size_t(tok)) * kKBlock +
         size_t(((((kpos % kKBlock) >> 4) ^ (tok & 7)) << 4) | (kpos & 15));
}
M3IA_UNIT_HD constexpr size_t img_sf_off(int tok, int kpos, int ncap) {
  return (size_t(kpos / kPageK) * size_t(ncap) + size_t(tok)) * kSfPerRow +
         size_t((kpos % kPageK) / kSfK);
}
static_assert(kBRowBytes == 264 && img_code_off(0, 0, 512) == 0 &&
                  img_code_off(1, 0, 512) == 128 + 16 &&
                  img_code_off(0, kKBlock, 512) == 512u * kKBlock &&
                  img_sf_off(1, kPageK, 512) == (512u + 1u) * 8u,
              "token image: K-block-major codes, page-major scales");

// ---- instruction descriptor (kind::mxf8f6f4) ----
// E4M3 A and B (bits 7-12 = 0), K-major (bits 15-16 = 0), N >> 3 at bits 17-22, UE8M0 scales (bit
// 23 = 1, the only valid value of the kind; 0 traps), M >> 7 at bits 27-28; the scale factor ids
// (B: bits 4-5, A: bits 29-30) select the byte of the bank word = the K32 block inside its group of
// four.
constexpr uint32_t kIdescBase =
    (uint32_t(kPassTokens >> 3) << 17) | (1u << 23) | (uint32_t(kTileRows >> 7) << 27);
M3IA_UNIT_HD constexpr uint32_t idesc_k(int k) {
  return kIdescBase | (uint32_t(k & 3) << 4) | (uint32_t(k & 3) << 29);
}
M3IA_UNIT_HD constexpr uint32_t idesc_kn(int k, int n) {
  return (kIdescBase & ~(63u << 17)) | (uint32_t(n >> 3) << 17) | (uint32_t(k & 3) << 4) |
         (uint32_t(k & 3) << 29);
}
static_assert(kIdescBase == 0x08A00000u && idesc_k(1) == 0x28A00010u && idesc_k(3) == 0x68A00030u &&
                  idesc_kn(2, kPassTokens) == idesc_k(2) && idesc_kn(0, 16) == 0x08840000u,
              "unit instruction descriptor");

// ---- tensor memory of a unit CTA (one 512-column allocation, lane = weight row) ----
constexpr uint32_t kTmemCols = 512;
constexpr uint32_t kTmemAcc = 0; // accumulator 0 [0, 128)
constexpr uint32_t kTmemAcc1 =
    kTmemAcc + uint32_t(kPassTokens);  // accumulator 1 [128, 256) (promoted passes)
constexpr uint32_t kTmemSfBank = 8;    // a page's two K32 groups x four columns
constexpr uint32_t kRingSlotsUnit = 4; // SFA banks = ring slots
constexpr uint32_t kTmemSfa = 256;     // [256, 288)
constexpr uint32_t kTmemSfb = kTmemSfa + kRingSlotsUnit * kTmemSfBank; // [288, 304)
constexpr uint32_t kTmemEnd = kTmemSfb + 2u * kTmemSfBank;             // 304
constexpr uint32_t kTmemSum = kTmemEnd; // running sum of a promoted pass [304, 432)
constexpr uint32_t kTmemSfbC = kTmemSum + uint32_t(kPassTokens); // compact SFB banks [432, 464)
static_assert(kTmemAcc1 + kPassTokens <= kTmemSfa && kTmemSfb == 288 && kTmemEnd == 304 &&
                  kTmemSfbC == 432 && kTmemSfbC + 4u * kTmemSfBank <= kTmemCols,
              "unit tensor memory: two accumulators, SFA / SFB banks, the promoted sum, the "
              "compact SFB banks");

// ---- op scratch map of a unit phase (offsets from the op scratch base, 1 KiB aligned) ----
constexpr uint32_t kBStages = 2;
constexpr uint32_t kBStageOff = 0;
constexpr uint32_t kBStageEnd = kBStageOff + kBStages * kPageBytes; // 67,584
constexpr uint32_t kPromoteBarOff = kBStageEnd; // PromoteBars: full[2], read[2] (32 B)
constexpr uint32_t kCBarOff = 69632;            // compact stage barriers (96 B)
constexpr uint32_t kStagingOff = 70656;         // bf16 staging [64 tokens][128 rows]
constexpr uint32_t kStagingTokens = 64;
constexpr uint32_t kStagingBytes = kStagingTokens * uint32_t(kTileRows) * 2u; // 16,384
constexpr uint32_t kScratchEnd = kStagingOff + kStagingBytes;                 // 87,040
static_assert(kBStageEnd == 67584 && kPromoteBarOff + 32u <= kCBarOff &&
                  kCBarOff + 96u <= kStagingOff && kStagingOff % 1024u == 0 &&
                  kScratchEnd <= 92u * 1024u,
              "unit op scratch: B stages, promotion and compact barriers, the bf16 staging, inside "
              "the 92 KiB op scratch");

// ---- model geometry of one attention rank ----
constexpr int kHidden = 7168;
constexpr int kHeadDim = 256;
constexpr int kVDim = 192;
constexpr int kMainHeads = 16;
constexpr int kTailMaxHeads = 4;

// QK main table: the 16 main Q heads and the K head, two tiles per head (tile 2 h + half), K = the
// hidden size.
constexpr int kQkMainTiles = (kMainHeads + 1) * kHeadDim / kTileRows; // 34
constexpr int kQkPages = kHidden / kPageK;                            // 28
constexpr int kQkMainKSplits = 4;                                     // 7 pages per unit
constexpr int kQkMainUnitPages = kQkPages / kQkMainKSplits;
constexpr int kQkMainUnits = kQkMainTiles * kQkMainKSplits; // 136
// QK tail table: the tail Q heads (padded to kTailMaxHeads, zero rows beyond the rank's active
// ones), two tiles each; the tail K head is the main K head. Units: ks = 14 K splits of 2 pages;
// only the 2 ta tiles of the active heads run.
constexpr int kQkTailTiles = kTailMaxHeads * kHeadDim / kTileRows; // 8
constexpr int kQkTailKSplits = 14;
constexpr int kQkTailUnitPages = kQkPages / kQkTailKSplits;
// Wo table: 56 tiles of 128 output rows; K = the O image's 30 K blocks: blocks 0..23 the main heads
// (head h, dim d at K position 192 h + d), blocks 24..29 the tail heads (tail head t at 3072 + 192
// t + d), the inactive tail heads zero.
constexpr int kWoTiles = kHidden / kTileRows;                // 56
constexpr int kOImgMainK = kMainHeads * kVDim;               // 3072
constexpr int kOImgK = (kMainHeads + kTailMaxHeads) * kVDim; // 3840
constexpr int kWoPages = kOImgK / kPageK;                    // 15
constexpr int kWoMainPages = kOImgMainK / kPageK;            // 12
constexpr int kWoKHalves = 2;                                // K split 2
constexpr int kWoHalfPages0 = (kWoPages + 1) / 2;            // kh = 0: pages 0..7
constexpr int kWoHalfPages1 = kWoPages - kWoHalfPages0;      // kh = 1: pages 8..14
constexpr int kWoUnitsPerGroup = kWoTiles * kWoKHalves;      // 112
static_assert(kQkMainTiles == 34 && kQkPages == 28 && kQkMainUnitPages == 7 &&
                  kQkMainUnits == 136 && kQkTailTiles == 8 && kQkTailUnitPages == 2 &&
                  kWoTiles == 56 && kWoPages == 15 && kWoMainPages == 12 && kWoHalfPages0 == 8 &&
                  kWoHalfPages1 == 7 && kOImgK % kPageK == 0,
              "TP7 unit tables");
constexpr size_t kQkMainTableBytes = size_t(kQkMainTiles) * kQkPages * kPageBytes;
constexpr size_t kQkTailTableBytes = size_t(kQkTailTiles) * kQkPages * kPageBytes;
constexpr size_t kWoTableBytes = size_t(kWoTiles) * kWoPages * kPageBytes;
static_assert(kQkMainTableBytes == 32169984 && kWoTableBytes == 28385280, "unit table bytes");

// Page p of tile t of a table whose tiles hold `pages` pages each.
M3IA_UNIT_HD constexpr size_t table_page_off(int tile, int p, int pages) {
  return (size_t(tile) * pages + p) * kPageBytes;
}

struct UnitPages {
  int tile;   // weight tile of the table
  int page0;  // first page of the unit (also the image page of its first K block pair)
  int npages; // pages of the unit
};
// PROJ main unit u < 136: tile u / 4, pages 7 (u % 4) .. + 6.
M3IA_UNIT_HD constexpr UnitPages qk_main_unit(int u) {
  return UnitPages{u / kQkMainKSplits, (u % kQkMainKSplits) * kQkMainUnitPages, kQkMainUnitPages};
}
// PROJ tail unit u < 28 ta: tile u / 14 (< 2 ta), pages 2 (u % 14), + 1.
M3IA_UNIT_HD constexpr UnitPages qk_tail_unit(int u) {
  return UnitPages{u / kQkTailKSplits, (u % kQkTailKSplits) * kQkTailUnitPages, kQkTailUnitPages};
}
M3IA_UNIT_HD constexpr int qk_tail_units(int ta) { return 2 * ta * kQkTailKSplits; }
// OPROJ unit u of a token group (u < 112): tile u / 2, K half u % 2 (kh = 0: pages 0..7, kh = 1:
// pages 8..14).
M3IA_UNIT_HD constexpr UnitPages wo_unit(int u) {
  return (u & 1) ? UnitPages{u >> 1, kWoHalfPages0, kWoHalfPages1}
                 : UnitPages{u >> 1, 0, kWoHalfPages0};
}
// K position of (head, dim) in the O image: main heads h < 16, tail heads t at 16 + t.
M3IA_UNIT_HD constexpr int oimg_kpos(int head, int dim) { return head * kVDim + dim; }
static_assert(oimg_kpos(kMainHeads, 0) == kOImgMainK &&
                  oimg_kpos(kMainHeads + kTailMaxHeads - 1, kVDim - 1) == kOImgK - 1,
              "the tail heads follow the main heads in the O image");

// ---- page packer (one work item = one 16-B code chunk or one 8-B scale row of a page) ----
// Source: a [rows][K] E4M3 matrix with row pitch ld (bytes) and its UE8M0 scales [rows][K / 32]
// with row pitch ld_sf; destination: tile t, page p of the source go to table page (t, page0 + p)
// of a table with tile_pages pages per tile. So one table can be filled from several sources: the
// QK main table from Wq (tiles 0..31) and Wk (tiles 32, 33), the Wo table from the main Wo columns
// (pages 0..11) and the tail Wo columns (pages 12..14).
constexpr uint32_t kPackCodeChunks = kPageCodeBytes / 16; // 2,048
constexpr uint32_t kPackItems = kPackCodeChunks + uint32_t(kTileRows);
struct PackSrc {
  const uint8_t *payload;
  size_t ld;
  const uint8_t *scales;
  size_t ld_sf;
  int rows; // multiple of kTileRows
  int K;    // multiple of kPageK
};
M3IA_UNIT_HD constexpr uint64_t pack_items(int rows, int K) {
  return uint64_t(rows / kTileRows) * uint64_t(K / kPageK) * kPackItems;
}
M3IA_UNIT_HD inline void pack_unit_item(const PackSrc &s, uint64_t idx, uint8_t *table,
                                        int tile_pages, int page0) {
  const int k_pages = s.K / kPageK;
  const uint64_t page = idx / kPackItems;
  const uint32_t rem = uint32_t(idx - page * kPackItems);
  const int tile = int(page / uint64_t(k_pages)), p = int(page % uint64_t(k_pages));
  const int row0 = tile * kTileRows, k0 = p * kPageK;
  uint8_t *dst = table + table_page_off(tile, page0 + p, tile_pages);
  if (rem < kPackCodeChunks) {
    // chunk slot rem = (K block, row r, swizzled slot) holds the row's logical chunk slot ^ (r & 7)
    const int r = int(rem >> 3) & (kTileRows - 1);
    const int k = int(rem >> 10) * kKBlock + ((int(rem & 7) ^ (r & 7)) << 4);
    const uint8_t *src = s.payload + size_t(row0 + r) * s.ld + size_t(k0 + k);
    uint8_t *d = dst + code_off(r, k);
    for (int i = 0; i < 16; ++i)
      d[i] = src[i];
  } else {
    const int r = int(rem - kPackCodeChunks);
    const uint8_t *src = s.scales + size_t(row0 + r) * s.ld_sf + size_t(k0 / kSfK);
    uint8_t *d = dst + sf_off(r, 0);
    for (int i = 0; i < kSfPerRow; ++i)
      d[i] = src[i];
  }
}

} // namespace unit_geom
} // namespace m3ia
