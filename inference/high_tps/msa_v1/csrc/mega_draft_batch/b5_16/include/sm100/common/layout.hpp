#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda.h>

#include "include/sm100/common/config.hpp"

// MiniMax-M3.1 DSpark draft backbone on the TP4 group of one attention data-parallel group, B
// requests of seven block rows each (rows request-major, R = 7 B): the vocab-parallel embedding,
// five dense decoder layers and the final norm in one cooperative launch per rank.
namespace DRAFT_NS {
constexpr int TP = 4, LAYERS = 5, ROWS = 7, H = 6144, HD = 128, QH = 16, ROT = 64;
constexpr int QKV = QH * HD + 2 * HD, OK = QH * HD, INTER = 3072, WINDOW = 4096, PAGE = 128,
              SB = 32;
constexpr int BCAP = DRAFT_MAX_REQUESTS, RCAP = ROWS * BCAP, NCAP = (RCAP + 15) / 16 * 16;
static_assert(NCAP <= 224);

struct LayerArgs {
  // This rank's MXFP8 weights (E4M3 [rows, K], row-major UE8M0 [rows, K / 32]): qkv [2304, 6144] (q
  // 16 heads, k, v), o [6144, 2048], gate_up [6144, 6144] (gate 3072 rows, then up 3072 rows), down
  // [6144, 3072].
  const uint8_t *qkv, *qkv_sf, *o, *o_sf, *gate_up, *gate_up_sf, *down, *down_sf;
  // Raw Gemma norm weights (applied as 1 + w), BF16: input / post-attention [6144], q / k [128].
  const uint16_t *input_norm, *post_norm, *q_norm, *k_norm;
  // The layer's BF16 paged caches of this rank's KV head, [slots, 128] (slot = page * 128 + row).
  uint16_t *k_cache, *v_cache;
};

struct Args {
  LayerArgs layer[LAYERS];
  const uint16_t *embed;      // this rank's vocab rows, BF16 [vocab_rows, 6144]
  const uint16_t *final_norm; // [6144]
  const int64_t *input_ids, *positions, *slot_mapping; // [R]; slot -1 skips the row's cache write
  const int32_t *page_table;                           // [B, page_stride]
  const int32_t *kv_len;                               // [B]: cached tokens including the block
  const float *cos_sin;                                // FP32 [positions, 64]: cos 32 | sin 32
  uint16_t *out;                                       // [R, 6144] BF16, the final-normed hidden
  uint8_t *arena[TP];
  int64_t vocab_rows; // rank r owns ids [r vocab_rows, (r + 1) vocab_rows)
  float eps;
  int32_t page_stride, rank, requests;
};
} // namespace DRAFT_NS

namespace DRAFT_NS::kernels {
// One persistent cooperative launch of kGrid CTAs. Every GEMM is cut into kGrid units (tile = u /
// splits, K split = u % splits): qkv 18 tiles x 8, o / gate_up / down 48 x 3; the splits of a tile
// then reduce the tile's FP32 partials in a fixed order, each for one slice of the call's rows.
constexpr int kGrid = 144;
constexpr int kConsumers = 256, kProducers = 128, kThreads = kConsumers + kProducers;
enum Gemm { kQkv = 0, kO = 1, kGateUp = 2, kDown = 3 };
__host__ __device__ constexpr int gemm_splits(int g) { return g == kQkv ? 8 : 3; }
__host__ __device__ constexpr int gemm_tiles(int g) { return g == kQkv ? QKV / 128 : H / 128; }
__host__ __device__ constexpr int gemm_pages(int g) {
  return g == kO ? OK / 128 : g == kDown ? INTER / 128 : H / 128;
}
static_assert(gemm_tiles(kQkv) * gemm_splits(kQkv) == kGrid &&
              gemm_tiles(kO) * gemm_splits(kO) == kGrid);

// Shared memory: barriers and control, the weight ring (16 KiB page + the 128-row scale panel), the
// activation ring (N rows of one K128 page + the scale panels of up to two 128-row parts), then the
// scratch of the non-GEMM phases (it overlays the activation ring when that is large enough).
constexpr int kSmemBytes = 232448;
// The rings: kLowSlotsA weight and kLowSlotsB activation slots of their own, then high slots above
// them in the attention scratch: kSlotsA - kLowSlotsA weight slots (a page of a phase after the
// layer's qkv enters one only once this CTA's attention of the layer retired), then kSlotsB -
// kLowSlotsB activation slots (every GEMM input is published after this CTA's attention of the
// layer, and consumed before its next one).
constexpr int kSlotsA = 6, kLowSlotsA = 4, kSlotsB = 8, kLowSlotsB = 4, kParts = (NCAP + 127) / 128;
constexpr int kSlotABytes = 16384 + 1024;
constexpr int kSlotBBytes = (NCAP * 128 + kParts * 512 + 1023) / 1024 * 1024;
// The call's request table, filled at entry. Attention: request b's window [kv_len - keys, kv_len)
// in absolute 64-position chunks (a chunk never crosses a page), cut into segments at multiples of
// kSegChunks chunks (256 positions: a compile-time constant, so a segment never depends on the
// call's other requests); a window of 4096 keys has at most kMaxSegments segments. The combine
// merges a request's segments in two fixed levels: segments (2 k, 2 k + 1) into pair k, then the
// pairs in order. A work item is one segment or, when the call has more than kGrid segments, the
// two segments of one pair (it then also does the pair's merge, with the combine's arithmetic):
// either way the bits are the same, so every CTA takes at most one item per layer. seg_base[b] /
// item_base[b]: request b's first segment / item.
constexpr int kAttnChunk = 64, kSegChunks = 4,
              kMaxSegments = WINDOW / (kSegChunks * kAttnChunk) + 1;
constexpr int kCallSegments = BCAP * kMaxSegments, kMaxPairs = (kMaxSegments + 1) / 2;
static_assert(BCAP * kMaxPairs <= kGrid && PAGE % kAttnChunk == 0 && kMaxSegments <= 32);
struct Control {
  int kv_len[BCAP], keys[BCAP], segments[BCAP], seg_base[BCAP + 1], item_base[BCAP + 1];
  int pair; // segments per work item of the call (1 or 2)
  int pages[8],
      page0; // the page-table entries of this CTA's attention item: pages page0, page0 + 1, ...
  float red[8];
  int64_t slots[RCAP];  // the call's slot_mapping (staged for the scan below)
  uint8_t writes[RCAP]; // row n writes its cache slot: a valid slot no later row of the call writes
};
constexpr int kControl = 512;
constexpr int kRingA = (kControl + int(sizeof(Control)) + 1023) / 1024 * 1024,
              kRingB = kRingA + kLowSlotsA * kSlotABytes;
constexpr int kHighA = kRingB + kLowSlotsB * kSlotBBytes,
              kHighB = kHighA + (kSlotsA - kLowSlotsA) * kSlotABytes;
// The attention scratch overlays the activation ring (idle between a GEMM's last MMA and the next
// GEMM's input): Q [2 pages (dims 0-63, 64-127)][128 rows][128 B], a ring of kAttnStages 64-key
// chunks [K 2 pages | V 2 pages] (each page [64 keys][128 B] SW128: K is the K-major B operand of S
// = Q K^T, V the MN-major B operand of O += P V), then 16 KiB at kAttnP that the scratch reserves
// but the attention does not use (P is held in TMEM at kAttnPT).
constexpr int kAttnStages = 3, kAttnStageBytes = 32768;
constexpr int kAttnQ = 0, kAttnKV = 32768, kAttnP = kAttnKV + kAttnStages * kAttnStageBytes;
constexpr int kScratchBytes = kAttnP + 16384;
constexpr int kScratch = kRingB;
static_assert(kScratch + kScratchBytes <= kSmemBytes &&
              kHighA >= kRingB + kLowSlotsB * kSlotBBytes);
static_assert(kHighA % 1024 == 0 && kHighB % 1024 == 0 &&
              kHighB + (kSlotsB - kLowSlotsB) * kSlotBBytes <= kSmemBytes);
// barriers (8 bytes each) and control words in the first KiB
// kProgressSlot: the consumers' finished-phase count of the call at their latest attention step
// (consumer thread 0 publishes it; the weight producers follow it before filling a high slot)
constexpr int kTmemSlot = 0, kGenerationSlot = 8, kProgressSlot = 12;
constexpr int kBarFullA = 16, kBarEmptyA = kBarFullA + 8 * kSlotsA,
              kBarFullB = kBarEmptyA + 8 * kSlotsA;
constexpr int kBarEmptyB = kBarFullB + 8 * kSlotsB, kBarDone = kBarEmptyB + 8 * kSlotsB;
// attention: K/V stage landed (TMA + the loaders' arrivals) / retired (PV commit), S buffer written
// (MMA) / read (softmax), P written (softmax) / retired (PV commit)
constexpr int kBarKvFull = kBarDone + 8, kBarKvEmpty = kBarKvFull + 8 * kAttnStages;
constexpr int kBarSFull = kBarKvEmpty + 8 * kAttnStages, kBarSFree = kBarSFull + 16;
constexpr int kBarPFull = kBarSFree + 16, kBarPFree = kBarPFull + 16; // per P buffer (chunk parity)
// kBarStaged: a unit's staged weight pages (gate_up 8, down 2: stage_pages) were copied from their
// ring slots into TMEM; the scale producer commits it once per staged GEMM (two completions per
// layer: gate_up, then down), the MMA thread waits on parity 0 for gate_up and 1 for down
constexpr int kBarStaged = kBarPFree + 16;
static_assert(kBarStaged + 8 <= kControl);

// TMEM (512 columns): weight scale panels of A slot s at 4 s (0-23), activation panels of B slot s
// at 40 + 8 s (40-103, 8 columns per slot: kParts == 1 fills the first 4), the accumulator (one
// M128 x N part) at 256-383. Staged weight pages (stage_data_col / stage_panel_col below): data at
// 128-255 (pages 0-3) and 384-511 (pages 4-7), scale panels at 24-31 (pages 0-1) and 104-127
// (pages 2-7). Attention (no GEMM accumulator, activation panel or staged page is live): S buffers
// at 256 and 320, P at 64 and 96 (kAttnPT), the output of an item's first segment at 384, of its
// second at 128.
constexpr int kTmemColumns = 512, kSfA = 0, kSfB = 40, kAcc = 256, kAttnS = 256, kAttnO = 384,
              kAttnO2 = 128;
// Attention P (BF16 pairs, the PV MMA's A operand) double-buffered at kAttnPT and kAttnPT + 32:
// columns of the activation scale panels, which no GEMM uses while the attention runs (the weight
// panels of the low slots stay live).
constexpr int kAttnPT = 64;
static_assert(kAttnPT >= kSfA + 4 * kSlotsA && kAttnPT + 64 <= kAttnO2);
// gate_up weight pages staged in TMEM ahead of the GEMM's input (the A operand of their MMAs,
// K-major E4M3 rows: lane = weight row, 32 columns per K128 page), with their scale panels: columns
// no GEMM phase and no live attention uses while the pages wait (the push and the norm between
// o_proj and gate_up; consumed before the layer's down GEMM).
constexpr int kStagePages = 8;
// the staged pages of a GEMM unit: gate_up 8 of its 16 (staged during the o_proj push and norm),
// down 2 of its 8 (during the gate_up epilogue: with the ring's 6 slots no down page streams after
// the down input)
__host__ __device__ constexpr int stage_pages(int gemm) {
  return gemm == 2 ? kStagePages : gemm == 3 ? 2 : 0;
}
__host__ __device__ constexpr int stage_data_col(int j) {
  return j < 4 ? 128 + 32 * j : 384 + 32 * (j - 4);
}
__host__ __device__ constexpr int stage_panel_col(int j) {
  return j < 2 ? 24 + 4 * j : 104 + 4 * (j - 2);
}
static_assert(kSfA + 4 * kSlotsA <= 24 && kSfB == 40 && kSfB + 8 * kSlotsB <= 104 && kAcc == 256);
static_assert(stage_panel_col(1) + 4 <= kSfB &&
              stage_panel_col(kStagePages - 1) + 4 <= stage_data_col(0));
static_assert(stage_data_col(3) + 32 <= kAcc && stage_data_col(4) == kAcc + 128 &&
              stage_data_col(7) + 32 <= kTmemColumns);
static_assert(kSfA + 4 * kSlotsA <= kSfB && kSfB + 8 * kSlotsB <= kAcc &&
              kSfB + 8 * kSlotsB <= kAttnO2);
static_assert(kAttnS == kAcc && kAttnO == kAcc + 128 && kAttnO2 + 128 == kAcc &&
              kAttnO + 128 == kTmemColumns);

// Private arena per rank (zeroed once; every flag and counter carries the call generation).
constexpr size_t kLine = 16;
constexpr size_t kGenerations = 0; // [kGrid] lines
constexpr size_t kCounters = 4096; // [LAYERS + 1][kPhases] lines
// kPhAct + s: the gate_up epilogues of down split s's channels (gate_up tiles 16 s .. 16 s + 15)
// published kPhPrep + s: the qkv epilogues of row split s (its 18 tiles) published the split's q
// rows and block K / V rows
enum Phase {
  kPhComb = 0,
  kPhInboxO,
  kPhNorm1,
  kPhInboxDown,
  kPhNorm2,
  kPhAct,
  kPhPrep = kPhAct + 3,
  kPhases = kPhPrep + 8
};
constexpr size_t kUnitFlags = 8192; // [LAYERS * 4 GEMMs][kGrid] lines
constexpr size_t kItemFlags =
    kUnitFlags + size_t(LAYERS) * 4 * kGrid * kLine; // [LAYERS][kGrid items] lines
constexpr size_t kEmbedFlags = kItemFlags + size_t(LAYERS) * kGrid * kLine; // [RCAP] lines
constexpr size_t kAct = size_t(1) << 20;
// MXFP8 activations of the four GEMMs: E4M3 [NCAP][K], then the scales in panel layout [K /
// 128][kParts][512] (byte k of word j of lane l: row 128 part + 32 j + l, group k of the page).
__host__ __device__ constexpr size_t act_bytes(int k) {
  return size_t(NCAP) * k + size_t(k / 128) * kParts * 512;
}
constexpr size_t kActQkv = kAct, kActO = kActQkv + act_bytes(H), kActGateUp = kActO + act_bytes(OK);
constexpr size_t kActDown = kActGateUp + act_bytes(H);
// The GEMM units' FP32 partials [kGrid][NCAP][128] as self-validating words (see enc_word), two
// buffers: qkv and gate_up write kPartials, o and down kPartialsB (a unit's next writer never races
// the previous phase's consumers).
constexpr size_t kPartials = (kActDown + act_bytes(INTER) + 4095) / 4096 * 4096;
constexpr size_t kPartialsB = kPartials + size_t(kGrid) * NCAP * 128 * 4;
constexpr size_t kQ = kPartialsB + size_t(kGrid) * NCAP * 128 * 4; // BF16 [NCAP][16 heads][128]
constexpr size_t kAttnPartial =
    kQ + size_t(NCAP) * OK * 2; // FP32 words [kCallSegments segments][112][128]
constexpr size_t kAttnStats =
    kAttnPartial + size_t(kCallSegments) * 112 * 128 * 4; // FP32 words [segments][112][2]
constexpr size_t kResidual = kAttnStats + size_t(kCallSegments) * 112 * 2 * 4; // BF16 [NCAP][H]
constexpr size_t kEmbedInbox = kResidual + size_t(NCAP) * H * 2;               // BF16 [NCAP][H]
constexpr size_t kInboxO = kEmbedInbox + size_t(NCAP) * H * 2;     // BF16 [TP sender][NCAP][H]
constexpr size_t kInboxDown = kInboxO + size_t(TP) * NCAP * H * 2; // BF16 [TP sender][NCAP][H]
constexpr size_t kArenaBytes =
    (kInboxDown + size_t(TP) * NCAP * H * 2 + (size_t(1) << 20) - 1) & ~((size_t(1) << 20) - 1);
static_assert(kCounters + size_t(LAYERS + 1) * kPhases * kLine <= kUnitFlags);
static_assert(kEmbedFlags + size_t(RCAP) * kLine <= kAct);

enum MapId {
  kMapA = 0,          // weights: [layer * 4 + gemm]
  kMapB = LAYERS * 4, // activations: [gemm]
  kMapKv = LAYERS * 4 +
      4, // the layers' K / V caches: [layer * 2 + (0 K, 1 V)], 128-byte halves of 64 slot rows
  kMapCount = kMapKv + 2 * LAYERS
};
struct Maps {
  CUtensorMap map[kMapCount];
};
struct KernelArgs {
  Args a;
  Maps maps;
};
static_assert(sizeof(CUtensorMap) == 128);
} // namespace DRAFT_NS::kernels
