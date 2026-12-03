#pragma once
// Geometry of the index kernel's tcgen05 projection unit engine (namespace m3idxtc::unit_geom): the
// unit page format, the token image (B operand) layout, the instruction descriptor, the tensor
// memory columns and the op scratch map of a unit phase. Host and device (no CUDA intrinsics): the
// weight page packer (csrc/idx/src/indexer_batch_pack.cu) and the kernel address pages with the
// same functions.
//
// One unit multiplies a 128-row weight tile over a range of whole 256-wide K pages with the tokens
// of a 128-token pass: tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale, M128 x N128 x K32 (E4M3
// x E4M3, one UE8M0 scale per row and K32 block). A page is one ring slot: the codes [K block
// 2][row 128][128 B] (the 16-B chunk c of row r at chunk c ^ (r & 7), the SWIZZLE_128B K-major
// atom), then the scales [row 128][8 B] (byte k = K32 block k of the page).
#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define M3IDXTC_UNIT_HD __host__ __device__
#else
#define M3IDXTC_UNIT_HD
#endif

namespace m3idxtc {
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
M3IDXTC_UNIT_HD constexpr uint32_t code_off(int row, int k) {
  return uint32_t(k / kKBlock) * kKBlockBytes + uint32_t(row) * kKBlock +
         uint32_t(((((k % kKBlock) >> 4) ^ (row & 7)) << 4) | (k & 15));
}
M3IDXTC_UNIT_HD constexpr uint32_t sf_off(int row, int kb) {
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
M3IDXTC_UNIT_HD constexpr size_t img_code_off(int tok, int kpos, int ncap) {
  return (size_t(kpos / kKBlock) * size_t(ncap) + size_t(tok)) * kKBlock +
         size_t(((((kpos % kKBlock) >> 4) ^ (tok & 7)) << 4) | (kpos & 15));
}
M3IDXTC_UNIT_HD constexpr size_t img_sf_off(int tok, int kpos, int ncap) {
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
M3IDXTC_UNIT_HD constexpr uint32_t idesc_k(int k) {
  return kIdescBase | (uint32_t(k & 3) << 4) | (uint32_t(k & 3) << 29);
}
M3IDXTC_UNIT_HD constexpr uint32_t idesc_kn(int k, int n) {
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
constexpr uint32_t kStagingOff = 70656; // 16 KiB no PROJ pass writes (SCORE: A image 1, tables)
constexpr uint32_t kStagingTokens = 64;
constexpr uint32_t kStagingBytes = kStagingTokens * uint32_t(kTileRows) * 2u; // 16,384
constexpr uint32_t kScratchEnd = kStagingOff + kStagingBytes;                 // 87,040
// The engine's mbarriers in the op scratch, in bytes that no phase of the call writes (above every
// phase's buffers, below the index kernel's claim-ahead words, SCORE's second load barrier and
// ticket ring: indexer_batch_body.cuh static_asserts), so they are never repurposed within a launch
// (no mbarrier.inval needed): PromoteBars full[2], read[2] (32 B), then the compact stage barriers
// bfull[4] bempty[4] sfb[4] (96 B).
constexpr uint32_t kPromoteBarOff = 93760;
constexpr uint32_t kCBarOff = kPromoteBarOff + 32u; // 93,792
constexpr uint32_t kUnitBarEnd = kCBarOff + 96u;    // 93,888
static_assert(
    kBStageEnd == 67584 && kStagingOff >= kBStageEnd && kStagingOff % 1024u == 0 &&
        kScratchEnd <= 92u * 1024u && kPromoteBarOff >= kScratchEnd && kPromoteBarOff % 8u == 0 &&
        kUnitBarEnd <= 92u * 1024u,
    "unit op scratch: B stages, the window above them, then the promotion and compact barriers "
    "above them, inside the 92 KiB op scratch");

} // namespace unit_geom
} // namespace m3idxtc
