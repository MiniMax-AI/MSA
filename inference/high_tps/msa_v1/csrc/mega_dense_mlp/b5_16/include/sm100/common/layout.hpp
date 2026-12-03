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
static_assert(TCAP % 32 == 0 && TCAP <= 128);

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
// One persistent cooperative launch of kGrid CTAs, one per SM. CTA b serves FC1 unit (channel group
// b / 3, K split b % 3): the three CTAs of a unit exchange FP32 partials and each reduces one
// contiguous third of the call tokens in a fixed split order. CTA b < kFc2Tiles then computes FC2
// tile b (output rows 48 b .. 48 b + 47, all call tokens, the full K = I, swap-AB: tokens are the
// MMA rows) and runs that tile's TP8 combine.
constexpr int kSplits = 3, kUnits = 48, kGrid = kUnits * kSplits;
constexpr int kConsumers = 256, kProducers = 128, kThreads = kConsumers + kProducers;
constexpr int kChannels = I / kUnits, kFc1Pages = H / kSplits / 128; // 32 channels, 16 K128 pages
// A tile row travels in the TP8 combine as kFc2Words self-validating words of four BF16 columns
// each.
constexpr int kFc2Rows = 48, kFc2Tiles = H / kFc2Rows, kFc2Panels = I / 128,
              kFc2Words = kFc2Rows / 4;
static_assert(kFc2Rows % 8 == 0 && kFc2Words == 12 && (TCAP & (TCAP - 1)) == 0);
static_assert(kChannels == 32 && kFc1Pages == 16 && kFc2Tiles == 128 && kFc2Tiles <= kGrid &&
              kFc2Panels == 12);

// Shared memory: control and barriers, then the CTA's resident FC1 weights (its 16 pages of 32 gate
// and 32 up rows, 8 KiB each, SW128; the M128 window of a page reads 8 KiB past it as unused
// rows 64..127), the 16 FC1 weight-scale panels, the split's 16 input-scale panels (one bulk copy),
// then the ring of FC1 input pages (padded call-token rows, SW128; as many slots as fit). FC2
// (after every FC1 MMA retired) overlays them: its twelve 48-row weight panels, the twelve
// intermediate-scale panels, then a ring of intermediate panels (padded token rows; the M128 window
// of a slot reads past it as unused token rows, inside shared memory).
constexpr int kSmemBytes = 232448;
constexpr int kTmemSlot = 0, kGenerationSlot = 8;
constexpr int kMaxSlots = 16;
constexpr int kBarAFull = 16, kBarSfFull = 24, kBarBFull = 32,
              kBarBEmpty = kBarBFull + 8 * kMaxSlots;
constexpr int kBarDone1 = kBarBEmpty + 8 * kMaxSlots, kBarW2Full = kBarDone1 + 8;
constexpr int kBarMFull = kBarW2Full + 8, kBarMEmpty = kBarMFull + 8 * kFc2Panels;
constexpr int kBarDone2 = kBarMEmpty + 8 * kFc2Panels;
// One barrier per FC1 weight box (four K128 pages): the MMAs of a box start as soon as its pages
// landed.
constexpr int kWeightBoxes = 4, kBarABox = kBarDone2 + 8;
// This CTA published its intermediate panel (FC1 epilogue done): the FC2 weight loads start after
// it.
constexpr int kBarPublished = kBarABox + 8 * kWeightBoxes;
constexpr int kPageBytes = 2 * kChannels * 128;
constexpr int kA = 1024; // the control block (TMEM slot, generation, barriers) ends below 1 KiB
constexpr int kSfaStage = kA + kFc1Pages * kPageBytes;
constexpr int kSfbStage = kSfaStage + kFc1Pages * 512;
constexpr int kBRing = kSfbStage + kFc1Pages * 512;
constexpr int kRingBytes = kSmemBytes - kBRing;
static_assert(kBarPublished + 8 <= 1024 && kA % 1024 == 0 && kBRing % 1024 == 0 &&
              kSfbStage % 128 == 0);
static_assert(kRingBytes >= 4 * TCAP * 128 && kSmemBytes == 227 * 1024);
// FC1 swap-AB drain: eight 32 x 33 FP32 warp tiles behind the staged own pairs (at most 22 pairs x
// 64 rows x 8 B) in the input ring, which is free once every FC1 MMA retired.
constexpr int kSwapTile = 12 * 1024;
static_assert((TCAP / 2 + kSplits - 1) / kSplits * 64 * 8 <= kSwapTile &&
              kSwapTile + 8 * 32 * 33 * 4 <= kRingBytes);
// The M128 window of the last FC1 page reads 8 KiB past it: into the weight-scale panels, never
// read back.
static_assert(kFc1Pages * kPageBytes + 8192 <= kSfbStage - kA);
// An FC2 ring slot holds an intermediate panel (padded token rows) and, 1 KiB-aligned after it, its
// 512-byte scale panel.
constexpr int kW2PanelBytes = kFc2Rows * 128, kW2 = kA;
constexpr int kMRing = kW2 + kFc2Panels * kW2PanelBytes, kMRingBytes = kSmemBytes - kMRing;
static_assert(kW2PanelBytes % 1024 == 0 && kMRing % 1024 == 0 &&
              kMRingBytes >= 8 * (TCAP * 128 + 1024));

// TMEM (512 columns): FC1 weight-scale panel p at 8 + 4 p, input-scale panel p at 72 + 4 p, the FC1
// accumulator at 256 (N = the padded call tokens); FC2: intermediate (token) scales of panel p at
// 136 + 4 p, weight scales at 184 + 4 p, the accumulator (128 token lanes x 48 columns) at 384.
constexpr int kTmemColumns = 512;
constexpr int kFc1Sfa = 8, kFc1Sfb = kFc1Sfa + 4 * kFc1Pages, kFc1Acc = 256;
constexpr int kFc2Sfa = kFc1Sfb + 4 * kFc1Pages, kFc2Sfb = kFc2Sfa + 4 * kFc2Panels, kFc2Acc = 384;
static_assert(kFc2Sfb + 4 * kFc2Panels <= kFc1Acc && kFc1Acc + TCAP <= kFc2Acc &&
              kFc2Acc + kFc2Rows <= kTmemColumns);

// Private arena per rank, zeroed once; every flag and counter carries the call generation (each
// CTA's own word). Records of the FC1 split reduction are self-validating: 8-byte words of a 32-bit
// payload and the 32-bit generation tag (single-copy atomic). Cross-rank records (the input
// exchange and the TP8 combine) are 8-byte complemented payload words that are never zero: the
// reader polls a word until it is nonzero and stores zero back in the same call; their regions are
// double-buffered by the call generation's parity.
constexpr size_t kLine = 16;
constexpr size_t kGenerations = 0;          // [kGrid] lines
constexpr size_t kInputCount = 4096;        // [kSplits] lines: CTAs whose split's rows are in place
constexpr size_t kMidCount = 4352;          // [I / 128] lines: FC1 CTAs that published a panel
constexpr size_t kInput = size_t(64) << 10; // E4M3 [TCAP][H], call-token order
// UE8M0 input and intermediate scales in the TMEM copy layout: K128 panel P (512 B) holds token t's
// four K32 codes at (t % 32) * 16 + (t / 32) * 4.
constexpr size_t kInputScale = kInput + size_t(TCAP) * H;
constexpr size_t kMid = kInputScale + size_t(TCAP) * (H / 32); // E4M3 [TCAP][I]
constexpr size_t kMidScale = kMid + size_t(TCAP) * I;          // [I / 128] panels
// The peer group's input rows as records [parity][row][256-column segment][36 words]: word j < 32
// holds lane j's complemented E4M3 bytes 8 j..8 j+7, word 32 the complemented UE8M0 codes of the
// segment's eight 32-column groups (written by the peer, zeroed back by the reader).
constexpr int kSegment = 256, kSegments = H / kSegment, kSegmentWords = 36;
constexpr size_t kInputRec = size_t(1152) << 10;
constexpr size_t kInputRecParity = size_t(TCAP) * kSegments * kSegmentWords * 8;
constexpr size_t kRed1 = size_t(4) << 20; // FP32x2 words [kUnits][kSplits][TCAP / 2][64]
// Combine words [parity][tile][sender][word][TCAP]: each sender's BF16 partial of a tile, per token
// of the group.
constexpr size_t kCombine = kRed1 + size_t(kUnits) * kSplits * (TCAP / 2) * 64 * 8;
constexpr size_t kCombineParity = size_t(kFc2Tiles) * WORLD * kFc2Words * TCAP * 8;
constexpr size_t kResult = kCombine + 2 * kCombineParity; // [parity][tile][word][TCAP]
constexpr size_t kResultParity = size_t(kFc2Tiles) * kFc2Words * TCAP * 8;
constexpr size_t kArenaBytes =
    (kResult + 2 * kResultParity + (size_t(1) << 20) - 1) & ~((size_t(1) << 20) - 1);
static_assert(kGenerations + kGrid * kLine <= kInputCount &&
              kInputCount + kSplits * kLine <= kMidCount);
static_assert(kMidCount + kFc2Panels * kLine <= kInput &&
              kMidScale + size_t(TCAP) * (I / 32) <= kRed1);
static_assert(TCAP * (H / 32) == (H / 128) * 512 && TCAP * (I / 32) == (I / 128) * 512 &&
              kMidScale % 16 == 0);
static_assert(kInputScale % 16 == 0 && kArenaBytes <= (size_t(128) << 20));
static_assert(kMidScale + size_t(TCAP) * (I / 32) <= kInputRec &&
              kInputRec + 2 * kInputRecParity <= kRed1);

enum MapId { Fc1Value, InputValue, Fc2Value, MidValue, MapCount };
struct Maps {
  CUtensorMap map[MapCount];
};
struct KernelArgs {
  Args a;
  Maps maps;
};
static_assert(sizeof(CUtensorMap) == 128);
} // namespace DENSE_NS::kernels
