#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda.h>

#include "include/sm100/common/config.hpp"

// MiniMax-M3.1 dense-layer MLP TP8 behind attention DP2 x TP4: group g holds n_g >= 1 requests; the
// call tokens are group 0's 8 n_0 then group 1's 8 n_1 (T = 8 (n_0 + n_1) <= TCAP). Hidden 6144,
// global intermediate 12288, this rank's slice I = 1536 channels of the gate and of the up
// projection.
namespace DENSE_NS {
constexpr int Q = 8, H = 6144, I = 1536, WORLD = 8, GROUPS = 2, GROUP_RANKS = WORLD / GROUPS;
constexpr int TCAP = DENSE_TOKEN_CAPACITY;
static_assert(TCAP == 32);

struct Args {
  // This rank's group's 8 n_g rows, [8 n_g, H] BF16 each: the normalized hidden state and the
  // residual.
  const uint16_t *post_attention_norm, *attention_residual;
  // FC1 rows: this rank's 1536 gate rows, then its 1536 up rows (E4M3 [2I, H], row-major UE8M0 [2I,
  // H/32]); FC2: E4M3 [H, I], row-major UE8M0 [H, I/32].
  const uint8_t *fc1, *fc1_sf, *fc2, *fc2_sf;
  // This rank's group's output rows, [8 n_g, H] BF16.
  uint16_t *out;
  uint8_t *arena[WORLD];
  int32_t rank;
  int32_t requests[GROUPS];
};
} // namespace DENSE_NS

namespace DENSE_NS::kernels {
// One persistent cooperative launch of kGrid CTAs, one per SM. CTA b serves FC1 unit b / 6 (64
// channels: a full M128 tile of 64 gate and 64 up rows) over K split b % 6 (1024), then FC2 tile b
// / 3 (128 output rows) over K split b % 3 (512). Split partials, the intermediate and the peer
// group's input travel as generation-tagged 64-bit words (payload | generation << 32): the reader
// polls the words themselves, no fence or flag. Token t's split reductions are owned by split t % 6
// (FC1) and t % 3 (FC2), summed in split order 0, 1, ...; the FC2 owner also pushes the tile's BF16
// partial rows of t to the four ranks of t's group (generation-tagged words, polled by the owner).
constexpr int kFc1Units = 24, kFc1Splits = 6, kFc2Units = 48, kFc2Splits = 3, kGrid = 144;
constexpr int kConsumers = 256, kProducers = 128, kThreads = kConsumers + kProducers;
constexpr int kFc1Channels = I / kFc1Units,
              kFc1Pages = H / kFc1Splits / 128; // 64 channels, 8 K128 pages
constexpr int kTileRows = H / kFc2Units, kFc2Panels = I / kFc2Splits / 128,
              kFc2Groups = I / kFc2Splits / 32;
constexpr int kPages = H / 128, kGroups = I / 32; // 48 input pages, 48 intermediate groups
static_assert(kFc1Units * kFc1Splits == kGrid && kFc2Units * kFc2Splits == kGrid);
static_assert(kFc1Channels == 64 && kFc1Pages == 8 && kTileRows == 128 && kFc2Panels == 4 &&
              kFc2Groups == 16);

// Shared memory (one CTA per SM): control, the CTA's resident FC1 weights (8 pages of 64 gate + 64
// up rows, 16 KiB, SW128), the FC1 weight-scale staging, the CTA's FC1 input (8 pages of TCAP rows,
// SW128) and their scale panels, the FC2 intermediate-scale blocks, and the staged BF16 rows of
// this group's K split (cp.async at entry). FC2 overlays its weights on FC1 pages 0..3 (after
// their MMAs retired) and on the consumed staging, and its intermediate panels on the FC1 input
// pages (after FC1).
constexpr int kSmemBytes = 232448;
constexpr int kTmemSlot = 0;
// FC1 weights: three TMA boxes, pages 0..3 ([16 row groups][4 pages][8 rows][128 bytes], 512
// contiguous bytes per weight row, core-group stride 4 KiB), pages 4..5 and pages 6..7
// ([16][2][8][128], core-group stride 2 KiB); page p of a box starts at p * 1024. The second box
// landing marks three quarters of the CTA's FC1 stream.
constexpr int kFc1BoxPages = 4, kFc1TailPages = 2, kFc1Boxes = 3,
              kFc1BoxBytes = kFc1BoxPages * 128 * 128;
constexpr int kFc1TailBytes = kFc1TailPages * 128 * 128;
static_assert(kFc1BoxPages + 2 * kFc1TailPages == kFc1Pages);
constexpr int kBarA = 16;                      // [kFc1Boxes] FC1 weight boxes (TMA)
constexpr int kBarSfa = kBarA + 8 * kFc1Pages; // FC1 weight scales copied to TMEM
constexpr int kBarRetired = kBarSfa + 8;       // FC1 MMAs of box 0 (pages 0..3) retired
constexpr int kBarDone1 = kBarRetired + 8;     // every FC1 MMA retired
// Two reserved (unused) barrier slots; the slots below are placed past them.
constexpr int kBarReserved0 = kBarDone1 + 8;
constexpr int kBarReserved1 = kBarReserved0 + 8;
constexpr int kBarFc2Sfa =
    kBarReserved1 + 8; // FC2 weight scales stored to TMEM (four producer warps)
constexpr int kBarDone2 = kBarFc2Sfa + 8; // every FC2 MMA retired
constexpr int kBarReserved2 = kBarDone2 + 8; // reserved (unused) barrier slot
constexpr int kBarStaged =
    kBarReserved2 + 8; // the staging is consumed (one arrival per consumer warp)
constexpr int kBarSfaRaw =
    kBarStaged + 8; // the raw FC1 weight scales landed (TMA, ahead of the weights)
constexpr int kBarSfa2Raw =
    kBarSfaRaw + 8; // the raw FC2 weight scales landed (TMA, ahead of the weights)
constexpr int kBarPanel =
    kBarSfa2Raw + 8; // [kFc2Panels] FC2 intermediate panel gathered (two warps each)
constexpr int kBarFc2W =
    kBarPanel + 8 * 4; // [kFc2Panels] FC2 weight panel landed (one TMA box each)
constexpr int kA = 1024, kFc1PageBytes = 128 * 128;
constexpr int kSfaStage = kA + kFc1Pages * kFc1PageBytes;
constexpr int kB = kSfaStage + kFc1Pages * 512, kBPageBytes = TCAP * 128;
constexpr int kSfbPanels = kB + kFc1Pages * kBPageBytes;
constexpr int kSc2 =
    kSfbPanels + kFc1Pages * 512; // [4 panels][TCAP][16 bytes] FC2 intermediate-scale blocks
constexpr int kStaging =
    kSc2 + 4 * 512; // [3 Q rows][1024 BF16] this group's rows of the FC1 K split
constexpr int kStagingRowBytes = (H / kFc1Splits) * 2;
constexpr int kStagingEnd = kStaging + 3 * Q * kStagingRowBytes;
// The FC1 split owner's own partials ([owned token t / 6][128 rows] FP32) on retired FC1 box 1.
constexpr int kRed1Own = kA + kFc1BoxBytes;
// FC2 weights, one 16 KiB box per K128 panel ([16 row groups][8 rows][128 bytes], core-group stride
// 1 KiB): panels 0..2 (the first MMAs) in the staging once FC1 box 1 landed and the own rows there
// are quantized, panel 3 on FC1 box 0 once its MMAs retired.
constexpr int kFc2PanelBytes = kTileRows * 128, kFc2EarlyPanels = 3;
constexpr int kFc2B = kB, kFc2BPanelBytes = TCAP * 128;
// The raw FC1 weight scales ([128 MMA rows][32 bytes]) and raw FC2 weight scales ([128 rows][16
// bytes]) land past the staging by TMA; the producer warps read them once into TMEM, and no other
// use or overlay touches these two regions.
constexpr int kSfaRaw = kStagingEnd, kSfaRawBytes = 128 * 32;
constexpr int kSfa2Raw = kSfaRaw + kSfaRawBytes, kSfa2RawBytes = kTileRows * 16;
static_assert(kBarFc2W + 8 * kFc2Panels <= 512 && kA % 1024 == 0 && kB % 1024 == 0);
static_assert(kSfaRaw % 128 == 0 && kSfa2Raw % 128 == 0 && kSfa2Raw + kSfa2RawBytes <= kSmemBytes);
static_assert(kStaging % 16 == 0 && kStagingRowBytes == 2048 && kStagingEnd <= kSmemBytes);
static_assert(kStaging % 1024 == 0 && kStaging + kFc2EarlyPanels * kFc2PanelBytes <= kStagingEnd);
static_assert(kFc2PanelBytes <= kFc1BoxBytes && kFc2EarlyPanels + 1 == kFc2Panels);
static_assert(kFc2B + kFc2Panels * kFc2BPanelBytes <= kB + kFc1Pages * kBPageBytes);

// TMEM (512 columns): FC1 weight-scale panel p at kFc1Sfa + 4 p, input-scale panel p at kFc1Sfb + 4
// p, FC2 weight scales and intermediate scales (panel p at + 4 p), the two FP32 accumulators (N =
// the padded tokens).
constexpr int kTmemColumns = 512;
constexpr int kFc1Sfa = 8, kFc1Sfb = kFc1Sfa + 4 * kFc1Pages, kFc2Sfa = kFc1Sfb + 4 * kFc1Pages;
constexpr int kFc2Sfb = kFc2Sfa + 4 * kFc2Panels, kFc1Acc = 128, kFc2Acc = 256;
static_assert(kFc2Sfb + 4 * kFc2Panels <= kFc1Acc && kFc1Acc + TCAP <= kFc2Acc &&
              kFc2Acc + TCAP <= kTmemColumns);

// Private arena per rank, zeroed once. Every word or flag carries the call generation (each CTA
// keeps its own generation line; all CTAs of all ranks advance together). Cross-rank records
// alternate by generation parity.
constexpr size_t kLine = 32; // one 32-byte sector per CTA generation line, written whole by its CTA
constexpr size_t kGenerations = 0;          // [kGrid] lines
constexpr size_t kInput = size_t(64) << 10; // [2][TCAP][kPages] 32 words of 4 codes
constexpr size_t kInputScale =
    kInput + size_t(2) * TCAP * kPages * 256; // [2][TCAP][kPages] word of 4 scales
// Intermediate records [kMidCopies][TCAP][kGroups] of 64 bytes: eight words of four codes (word i:
// the group's codes 4 i .. 4 i + 3), the group scale (byte 4) and an 8-bit call tag (byte 7). Every
// record is rewritten every call (padded tokens as zeros), so the tag only has to differ from the
// previous call's. Two copies of every record (FC2 tile u polls copy u % 2), so each record line
// has half as many pollers.
constexpr int kMidCopies = 2;
constexpr size_t kMid = size_t(896) << 10;
constexpr size_t kMidRecord = 64; // two full sectors, read as two 256-bit loads
constexpr size_t kMidCopyBytes = size_t(TCAP) * kGroups * kMidRecord;
constexpr size_t kRed1 = size_t(1152) << 10; // [24][6][TCAP][128] FP32 words
constexpr size_t kRed2 =
    kRed1 + size_t(kFc1Units) * kFc1Splits * TCAP * 128 * 8; // [48][3][TCAP][128]
// Combine records [2][48 tiles][8 senders][TCAP tokens of the group][64 words of two BF16 rows],
// received by the tile's owner rank of the group (rank % 4 == tile % 4); results [2][48 tiles][TCAP
// tokens of the group][64 words] broadcast by the owner to the group's other three ranks.
constexpr size_t kCombineRecord = 64 * 8;
constexpr size_t kCombine = kRed2 + size_t(kFc2Units) * kFc2Splits * TCAP * 128 * 8;
constexpr size_t kResult = kCombine + size_t(2) * kFc2Units * WORLD * TCAP * kCombineRecord;
constexpr size_t kArenaBytes =
    (kResult + size_t(2) * kFc2Units * TCAP * kCombineRecord + (size_t(1) << 20) - 1) &
    ~((size_t(1) << 20) - 1);
static_assert(kGenerations + kGrid * kLine <= kInput);
static_assert(kInputScale + size_t(2) * TCAP * kPages * 8 <= kMid);
static_assert(kMid + kMidCopies * kMidCopyBytes <= kRed1);
static_assert(kArenaBytes >= (size_t(1) << 20) && kArenaBytes <= (size_t(128) << 20));

enum MapId { Fc1Value, Fc2Value, Fc1Scale, Fc2Scale, Fc1Tail, MapCount };
struct Maps {
  CUtensorMap map[MapCount];
};
struct KernelArgs {
  Args a;
  Maps maps;
};
static_assert(sizeof(CUtensorMap) == 128);
} // namespace DENSE_NS::kernels
