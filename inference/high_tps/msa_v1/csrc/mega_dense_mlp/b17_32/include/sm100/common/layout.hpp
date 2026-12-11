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
// FC1 runs six token parts of at most NP tokens (a multiple of 8; part j holds tokens [j P, j P +
// P), P the call's padded part size), FC2 three pairs of them.
constexpr int kParts = 6, NP = DENSE_PART_TOKENS;
static_assert(NP % 16 == 0 && NP <= 96 && kParts * NP >= TCAP && TCAP % 32 == 0);
#ifdef __CUDACC__
#define DENSE_HD __host__ __device__
#else
#define DENSE_HD
#endif
// The call's padded part size (a multiple of 8, the MXF8 MMA N step, at most NP): the device layout
// and the host's tensor-map boxes.
DENSE_HD constexpr int part_size(int tokens) {
  return ((tokens + kParts - 1) / kParts + 7) / 8 * 8;
}
static_assert(part_size(136) == 24 && part_size(192) == 32 && part_size(256) == 48);
static_assert(part_size(TCAP) <= NP);

struct Args {
  const uint16_t *post_attention_norm,
      *attention_residual; // this rank's group's rows, [8 n_g, H] BF16
  const uint8_t *fc1, *fc1_sf, *fc2,
      *fc2_sf;   // E4M3 [2I, H] (gate rows, up rows), [2I, H/32]; [H, I], [H, I/32]
  uint16_t *out; // this rank's group's output rows, [8 n_g, H] BF16
  uint8_t *arena[WORLD];
  int32_t rank;
  int32_t requests[GROUPS];
};
} // namespace DENSE_NS

namespace DENSE_NS::kernels {
// One persistent cooperative launch of kGrid CTAs, one per SM. FC2: CTA u owns output row tile t =
// u / 3 for token parts 2 (u % 3) and 2 (u % 3) + 1 over the full K (one N = 2 P MMA per K32 step).
// FC1: CTA u owns 64-channel block u / 6 (two MXFP8 groups: 64 gate and 64 up rows fill the M128
// tile) for token part 2 (u % 3) + t % 2, one of the parts of its own FC2 pair, over the full K.
// The TP8 combine runs on every CTA.
constexpr int kBlocks = I / 64, kTiles = H / 128, kPairs = kParts / 2, kGrid = kBlocks * kParts;
static_assert(kBlocks == 24 && kTiles == 48 && kGrid == kTiles * kPairs && kGrid == 144);
constexpr int kConsumers = 256, kProducers = 128, kThreads = kConsumers + kProducers;
constexpr int kFc1Pages = H / 128, kFc2Panels = I / 128, kTileRows = 128;

// Shared memory: control and barriers, the CTA's raw weight-scale rows (FC1: 128 rows x H/32; FC2:
// 128 rows x I/32), the FC1 ring (weight page 16 KiB, input page NP rows, scale panels), which FC2
// reuses with its own slot geometry, and at the end the raw scale rows of the CTA's tokens (FC1: NP
// rows x H/32; FC2: 2 NP rows x I/32). The FC1 epilogue bridge and the FC2 staging overlay the ring
// once its MMAs retired; FC2 refills the ring only after the bridge was read.
constexpr int kSmemBytes = 232448;
constexpr int kTmemSlot = 0, kGenerationSlot = 8;
// The FC1 ring: kSlots1 slots of two K128 pages each (one weight box and one input box a slot);
// FC2: kSlots2 slots of two K128 panels each (likewise).
constexpr int kSlots1 = 4, kSlotPages1 = 2, kSlots2 = 3, kSlotPanels2 = 2;
constexpr int kBarFull = 16, kBarEmpty = kBarFull + 8 * kSlots1,
              kBarDone1 = kBarEmpty + 8 * kSlots1;
constexpr int kBarFull2 = kBarDone1 + 8, kBarEmpty2 = kBarFull2 + 8 * kSlots2,
              kBarDone2 = kBarEmpty2 + 8 * kSlots2;
constexpr int kBarRaw1 = kBarDone2 + 8, kBarRawX = kBarRaw1 + 8, kBarRaw2 = kBarRawX + 8,
              kBarBridge = kBarRaw2 + 8;
constexpr int kBarRaw2X =
    kBarBridge + 8; // FC2: the intermediate's raw scale rows (kBarRaw2: the weights')
static_assert(kBarRaw2X + 8 <= 512);
constexpr int kRaw = 1024; // u8 [128][H / 32] (FC1), then [128][I / 32] (FC2)
constexpr int kRing = kRaw + 128 * (H / 32);
constexpr int kRawX =
    (kSmemBytes - NP * (H / 32)) / 1024 * 1024; // u8 [NP][H / 32] (FC1), then [2 NP][I / 32]
static_assert(2 * NP * (I / 32) <= NP * (H / 32));
constexpr int kPage1 = 128 * 128, kInput1 = NP * 128;
// A slot: the two pages' weights, the two pages' inputs (part rows each, at most NP), then per page
// the weight and the input scale panel.
constexpr int kSlot1Panels = kSlotPages1 * (kPage1 + kInput1);
constexpr int kSlot1Bytes = (kSlot1Panels + kSlotPages1 * 1024 + 1023) / 1024 * 1024;
constexpr int kPanel2 = 128 * 128, kInput2 = 2 * NP * 128;
// A slot: the two panels' weights, the two panels' intermediate rows (2 P each, at most 2 NP), then
// per panel the weight and the intermediate scale panel (one for both parts).
constexpr int kSlot2Panels = kSlotPanels2 * (kPanel2 + kInput2);
constexpr int kSlot2Bytes = (kSlot2Panels + kSlotPanels2 * 1024 + 1023) / 1024 * 1024;
static_assert(kRing % 1024 == 0 && kRing + kSlots1 * kSlot1Bytes <= kRawX &&
              kRing + kSlots2 * kSlot2Bytes <= kRawX);
constexpr int kBridge =
    kRing; // FP32 [128 rows][kBridgeStride] (FC1 epilogue; the odd stride spreads the banks)
constexpr int kBridgeStride = NP + 1;
constexpr int kStage = kRing; // BF16 [2 NP tokens][128 rows] (FC2 epilogue)
static_assert(kBridge + 128 * kBridgeStride * 4 <= kRawX && kStage + 2 * NP * 128 * 2 <= kRawX);
// The pack's per-warp staging of a segment's record payload (free during the pack: past the FC1
// ring, before the input scale rows).
constexpr int kPackStage = kRing + kSlots1 * kSlot1Bytes, kPackStageBytes = 544;
static_assert(kPackStage + (kConsumers / 32) * kPackStageBytes <= kRawX &&
              19 * 28 <= kPackStageBytes);

// TMEM (512 columns): FC1 scale panels of page p at 8 + 8 (p % 8) (weights, then inputs at + 4),
// the FC1 accumulator at 128; the FC2 accumulator of both parts (2 NP columns) at 256, FC2 scale
// panels of panel p at 256 + 2 NP + 8 (p % 6) (weights; the pair's intermediate rows at + 4). No
// two regions share columns.
constexpr int kTmemColumns = 512;
constexpr int kSf1 = 8, kAcc1 = 128, kAcc2 = 256, kSf2 = kAcc2 + 2 * NP;
static_assert(kSf1 + 8 * kSlots1 * kSlotPages1 <= kAcc1 && kAcc1 + NP <= kAcc2 &&
              kSf2 + 8 * kSlots2 * kSlotPanels2 <= kTmemColumns);

// Every flag and counter owns a 128-byte line: the pollers of one flag never share an L2 line with
// another flag's pollers or writers.
constexpr size_t kLine = 128;
constexpr size_t kGenerations = 0;                                   // [kGrid] lines
constexpr size_t kInputCount = kGenerations + size_t(kGrid) * kLine; // [GROUPS] lines
constexpr size_t kMidReady = kInputCount + size_t(GROUPS) * kLine;   // [kBlocks][kParts] lines
constexpr size_t kInput = size_t(64) << 10;                    // E4M3 [TCAP][H], call-token order
constexpr size_t kInputScale = kInput + size_t(TCAP) * H;      // u8 [TCAP][H / 32]
constexpr size_t kMid = kInputScale + size_t(TCAP) * (H / 32); // E4M3 [TCAP][I]
constexpr size_t kMidScale = kMid + size_t(TCAP) * I;          // u8 [TCAP][I / 32]
// Tagged 32-byte records of 28 payload bytes (see device.cuh); a row's 128 BF16 (256 bytes) in ten
// records (the last one padded). The FC2 partials as such records, double-buffered by call parity,
// for this rank's twelve reduce tiles: [2][kTiles / 4][WORLD senders][TCAP rows][kRowRecords].
constexpr int kRowRecords = (kTileRows * 2 + 27) / 28;
constexpr size_t kCombine = size_t(8) << 20;
// Result records of the reducing rank for the other three ranks of its group:
// [kTiles][TCAP][kRowRecords].
constexpr size_t kResult =
    kCombine + size_t(2) * (kTiles / GROUP_RANKS) * WORLD * TCAP * kRowRecords * 32;
// The peer group's MXFP8 input as written by the peer rank: [TCAP][H / 512
// segments][kSegmentRecords] records of a segment's 512 E4M3 values and its sixteen group scales
// (528 payload bytes, the last record padded); this rank unpacks them into kInput / kInputScale.
constexpr int kSegmentRecords = (512 + 16 + 27) / 28;
constexpr size_t kStageIn = kResult + size_t(kTiles) * TCAP * kRowRecords * 32;
constexpr size_t kArenaBytes =
    (kStageIn + size_t(TCAP) * (H / 512) * kSegmentRecords * 32 + (size_t(1) << 20) - 1) &
    ~((size_t(1) << 20) - 1);
static_assert(kMidReady + size_t(kBlocks) * kParts * kLine <= kInput);
static_assert(kMidScale + size_t(TCAP) * (I / 32) <= kCombine);

enum MapId {
  Fc1Value,
  InputValue,
  Fc2Value,
  MidValue,
  Fc1Scale,
  InputScale,
  Fc2Scale,
  MidScale,
  MapCount
};
struct Maps {
  CUtensorMap map[MapCount];
};
struct KernelArgs {
  Args a;
  Maps maps;
};
static_assert(sizeof(CUtensorMap) == 128);
} // namespace DENSE_NS::kernels
