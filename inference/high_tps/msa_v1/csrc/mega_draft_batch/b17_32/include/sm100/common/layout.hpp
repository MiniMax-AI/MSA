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
constexpr int kSlotsA = 4, kSlotsB = 5, kParts = (NCAP + 127) / 128;
constexpr int kSlotABytes = 16384 + 1024;
constexpr int kSlotBBytes = (NCAP * 128 + kParts * 512 + 1023) / 1024 * 1024;
// The call's request table, filled at entry. Attention works on 64-position chunks of each
// request's window (chunk i: positions [64 i, 64 i + 64), inside one cache page); a work item is up
// to `span` consecutive chunks of one request, `span` the smallest count that fits every item of
// the call in one wave of kGrid CTAs.
struct Control {
  int kv_len[BCAP], start[BCAP], chunk0[BCAP], chunks[BCAP], item_base[BCAP + 1];
  int span;
  float red[8];
  uint8_t writes[RCAP]; // row n writes its cache slot: a valid slot no later row of the call writes
};
constexpr int kControl = 512;
constexpr int kRingA = (kControl + int(sizeof(Control)) + 1023) / 1024 * 1024,
              kRingB = kRingA + kSlotsA * kSlotABytes;
// The attention scratch overlays the activation ring (idle between a GEMM's last MMA and the next
// GEMM's input): Q [2 halves][112 rows][128 B] (SW128; the MMA's rows 112-127 read the next 2 KiB),
// kAttnStages K stages and kAttnStages V stages of one 64-key chunk each ([2 halves][64 keys][128
// B], SW128, as TMA lands them), then the item's chunk slots [128].
constexpr int kAttnStages = 4, kAttnStageBytes = 16384, kAttnQBytes = 2 * 112 * 128;
constexpr int kScratch = kRingB;
constexpr int kAttnQ = kScratch, kAttnK = kAttnQ + kAttnQBytes,
              kAttnV = kAttnK + kAttnStages * kAttnStageBytes;
constexpr int kAttnRows = kAttnV + kAttnStages * kAttnStageBytes + 512;
constexpr int kAttnMaxChunks = 128;
static_assert(kAttnRows + 4 * kAttnMaxChunks <= kSmemBytes &&
              kRingB + kSlotsB * kSlotBBytes <= kSmemBytes);
static_assert(kAttnQ % 1024 == 0 && kAttnK % 1024 == 0 && kAttnV % 1024 == 0 &&
              WINDOW / 64 + 1 <= kAttnMaxChunks);
static_assert(kRingB + 8 * RCAP <=
              kAttnRows); // the call's staged slots (fill_control) below the chunk slots
// barriers (8 bytes each) and control words in the first KiB
constexpr int kTmemSlot = 0, kGenerationSlot = 8;
constexpr int kBarFullA = 16, kBarEmptyA = kBarFullA + 8 * kSlotsA,
              kBarFullB = kBarEmptyA + 8 * kSlotsA;
constexpr int kBarEmptyB = kBarFullB + 8 * kSlotsB, kBarDone = kBarEmptyB + 8 * kSlotsB;
// attention: K / V stages landed and free again, S/P buffers computed / free again, P written,
// output buffers accumulated, Q landed, the item's last MMA retired
constexpr int kAttnBuffers = 4; // S/P buffers in TMEM
constexpr int kBarAttnKFull = kBarDone + 8, kBarAttnKFree = kBarAttnKFull + 8 * kAttnStages;
constexpr int kBarAttnVFull = kBarAttnKFree + 8 * kAttnStages,
              kBarAttnVFree = kBarAttnVFull + 8 * kAttnStages;
constexpr int kBarAttnSFull = kBarAttnVFree + 8 * kAttnStages,
              kBarAttnSFree = kBarAttnSFull + 8 * kAttnBuffers;
constexpr int kBarAttnPFull = kBarAttnSFree + 8 * kAttnBuffers,
              kBarAttnODone = kBarAttnPFull + 8 * kAttnBuffers;
constexpr int kBarAttnQ = kBarAttnODone + 8 * 2, kBarAttnO = kBarAttnQ + 8;
static_assert(kBarAttnO + 8 <= kControl);

// TMEM (512 columns): weight scale panels of A slot s at 4 s, activation panels of B slot s, part p
// at 16 + 8 s + 4 p, the accumulator parts at 256 and 384. Attention (between the qkv drain and the
// o_proj MMAs) takes every column: S [4][64] at 0 (P of a chunk, BF16 pairs, overwrites the first
// 32 columns of its S) and the two softmax streams' output accumulators (even / odd chunks)
// [2][128] at 256; the o_proj weight scale panels are copied in once the item's last MMA retired.
constexpr int kTmemColumns = 512, kSfA = 0, kSfB = 16, kAcc = 256;
constexpr int kTmS = 0, kTmO = 256;
static_assert(kSfA + 4 * kSlotsA <= kSfB && kSfB + 8 * kSlotsB <= kAcc &&
              kTmS + kAttnBuffers * 64 <= kTmO);

// Private arena per rank (zeroed once; every flag and counter carries the call generation). Row n
// of the call is owned by rank n % TP: the TP4 sums reduce-scatter the BF16 partials to the owner,
// which keeps the row's residual, normalizes it and all-gathers the MXFP8 row (the final BF16 row)
// to the four ranks.
constexpr size_t kLine = 16;
constexpr size_t kGenerations = 0; // [kGrid] lines
constexpr size_t kCounters = 4096; // [LAYERS + 1][kPhases] lines
// kPhNorm1 / kPhNorm2: this rank's CTAs unpacked the boundary's gathered rows (the GEMM input, GPU
// scope); kPhDone1 / kPhDone2: every CTA of the four ranks finished the boundary's norm and unpack
// (system scope, off the critical path: the next writers of the cleared inbox words acquire it
// before they push again). kPhAct + s (s < 3): the gate_up epilogues of the 48 units feeding K
// split s of the down GEMM (gate_up tiles [16 s, 16 s + 16), every split) wrote their SwiGLU
// columns. kPhPrep + s (s < 8): the 18 qkv epilogues of K split s (the split's rows: Q rows and the
// block's cache rows) wrote their outputs (an attention item waits for the splits holding its
// request's rows).
enum Phase {
  kPhComb = 1,
  kPhInboxO,
  kPhNorm1,
  kPhAct,
  kPhAct1,
  kPhAct2,
  kPhInboxDown,
  kPhNorm2,
  kPhDone1,
  kPhDone2,
  kPhPrep,
  kPhases = kPhPrep + 8
};
constexpr size_t kUnitFlags = 8192; // [LAYERS * 4 GEMMs][kGrid] lines
constexpr size_t kItemFlags =
    kUnitFlags + size_t(LAYERS) * 4 * kGrid * kLine; // [LAYERS][kGrid items] lines
constexpr size_t kEmbedFlags = kItemFlags + size_t(LAYERS) * kGrid * kLine; // [RCAP] lines
constexpr size_t kOutFlags = kEmbedFlags + size_t(RCAP) * kLine;            // [RCAP] lines
constexpr size_t kAct = size_t(1) << 20;
// MXFP8 activations of the four GEMMs: E4M3 [NCAP][K], then the scales in panel layout [K /
// 128][kParts][512] (byte k of word j of lane l: row 128 part + 32 j + l, group k of the page).
__host__ __device__ constexpr size_t act_bytes(int k) {
  return size_t(NCAP) * k + size_t(k / 128) * kParts * 512;
}
constexpr size_t kActQkv = kAct, kActO = kActQkv + act_bytes(H), kActGateUp = kActO + act_bytes(OK);
constexpr size_t kActDown = kActGateUp + act_bytes(H);
constexpr size_t kPartials =
    (kActDown + act_bytes(INTER) + 4095) / 4096 * 4096;           // FP32 [kGrid][NCAP][128]
constexpr size_t kQ = kPartials + size_t(kGrid) * NCAP * 128 * 4; // BF16 [NCAP][16 heads][128]
constexpr size_t kAttnPartial = kQ + size_t(NCAP) * OK * 2;       // FP32 [kGrid items][112][128]
constexpr size_t kAttnStats =
    kAttnPartial + size_t(kGrid) * 112 * 128 * 4;                      // FP32 [kGrid items][112][2]
constexpr size_t kResidual = kAttnStats + size_t(kGrid) * 112 * 2 * 4; // BF16 [NCAP][H]
constexpr size_t kEmbedInbox = kResidual + size_t(NCAP) * H * 2;       // BF16 [NCAP][H]
// The TP4 inboxes hold LL words: 8-byte elements of four BF16 values (device.cuh), each written and
// read as one single-copy-atomic element, so a reader polls the data itself instead of a flag
// behind a system-scope fence.
constexpr size_t kInboxO = kEmbedInbox + size_t(NCAP) * H * 2;     // LL [TP sender][NCAP][H / 4]
constexpr size_t kInboxDown = kInboxO + size_t(TP) * NCAP * H * 2; // LL [TP sender][NCAP][H / 4]
constexpr size_t kOutInbox =
    kInboxDown + size_t(TP) * NCAP * H * 2; // LL [NCAP][H / 4]: the owners' final rows
// The all-gather of the norms' MXFP8 rows as self-validating words: per row, [3][256 threads] code
// words (the thread's four E4M3 codes of pieces 2 i and 2 i + 1), then [3][8 warps] scale words
// (the warp's four UE8M0 codes of the same two pieces); the row owner writes them into every rank's
// gather inbox, each rank's CTA n % kGrid unpacks row n into its GEMM input and clears the words.
constexpr int kGatherCodeWords = 3 * kConsumers, kGatherWords = kGatherCodeWords + 3 * 8;
constexpr size_t kGatherRow = size_t(kGatherWords) * 8;
constexpr size_t kGather = kOutInbox + size_t(NCAP) * H * 2; // [NCAP][kGatherWords] words
constexpr size_t kArenaBytes =
    (kGather + size_t(NCAP) * kGatherRow + (size_t(1) << 20) - 1) & ~((size_t(1) << 20) - 1);
static_assert(kCounters + size_t(LAYERS + 1) * kPhases * kLine <= kUnitFlags);
static_assert(kOutFlags + size_t(RCAP) * kLine <= kAct);

enum MapId {
  kMapA = 0,              // weights: [layer * 4 + gemm]
  kMapB = LAYERS * 4,     // activations: [gemm]
  kMapK = LAYERS * 4 + 4, // K caches: [layer], 64 slots x 2 halves of 128 B per box
  kMapV = kMapK + LAYERS, // V caches: [layer]
  kMapQ = kMapV + LAYERS, // the arena's Q rows: 112 rows x 2 halves per box
  kMapCount = kMapQ + 1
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
