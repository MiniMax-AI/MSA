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
// Attention work items: (request, ASEG-key segment of its window), one single-pass M128 x N128 tile
// each; a request has at most ASEGS items, so the combine merges at most one segment per lane.
constexpr int ASEG = 128, ASEGS = WINDOW / ASEG;
static_assert(ASEGS <= 32);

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
// A row's norm runs on kNormSplit CTAs (each reduces the whole row, normalizes and quantizes 6 /
// kNormSplit pieces)
constexpr int kNormSplit = 3;
static_assert(kNormSplit * RCAP <= kGrid);
constexpr int kConsumers = 256, kProducers = 128, kThreads = kConsumers + kProducers;
enum Gemm { kQkv = 0, kO = 1, kGateUp = 2, kDown = 3 };
__host__ __device__ constexpr int gemm_splits(int g) { return g == kQkv ? 8 : 3; }
__host__ __device__ constexpr int gemm_tiles(int g) { return g == kQkv ? QKV / 128 : H / 128; }
__host__ __device__ constexpr int gemm_pages(int g) {
  return g == kO ? OK / 128 : g == kDown ? INTER / 128 : H / 128;
}
static_assert(gemm_tiles(kQkv) * gemm_splits(kQkv) == kGrid &&
              gemm_tiles(kO) * gemm_splits(kO) == kGrid);
static_assert(BCAP * ASEGS <= kGrid); // every count's attention items run in one wave

// Shared memory: barriers and control, the weight ring (16 KiB page + the 128-row scale panel), the
// activation ring (N rows of one K128 page + the scale panels of up to two 128-row parts), then the
// scratch of the non-GEMM phases (it overlays the activation ring when that is large enough).
constexpr int kSmemBytes = 232448;
constexpr int kSlotsA = 7, kSlotsB = 8, kParts = (NCAP + 127) / 128;
constexpr int kSlotsO = 3; // the gate_up GEMM's overflow weight slots (see kBarFullO)
constexpr int kSlotABytes = 16384 + 1024;
constexpr int kSlotBBytes = (NCAP * 128 + kParts * 512 + 1023) / 1024 * 1024;
// The call's request table, filled at entry.
struct Control {
  int64_t slots[RCAP];     // the cache slot of row n (-1: no write)
  int64_t positions[RCAP]; // the position of row n (its RoPE table row)
  int kv_len[BCAP], keys[BCAP], segments[BCAP], item_base[BCAP + 1];
  int item_request, item_segment,
      entry[2]; // the CTA's attention item (request -1: none), its page-table entries
  float red[8];
  uint8_t writes[RCAP]; // row n writes its cache slot: a valid slot no later row of the call writes
  // per consumer thread, its keys of the item whose slot a row of the call writes (bit j: key (tid
  // >> 4) + 16 j)
  uint8_t late[kConsumers];
  int8_t late_row[ASEG]; // per key of the item: the row whose write of its slot wins, or -1
};
constexpr int kControl = 512;
constexpr int kRingA = (kControl + int(sizeof(Control)) + 1023) / 1024 * 1024,
              kRingB = kRingA + kSlotsA * kSlotABytes;
// The attention scratch overlays the activation ring (idle between a GEMM's last MMA and the next
// GEMM's input): Q [2 pages][128 rows][128 B], K [2 pages][128 keys][128 B], V likewise; the BF16
// probabilities P live in TMEM (kPTmem0 / kPTmem1 below).
constexpr int kScratchBytes = 3 * 32768;
constexpr int kScratch = kRingB;
// Activation slots [0, kSlotsBLow) overlay Q's part of the attention scratch; the others sit past
// the scratch.
constexpr int kSlotsBLow = 32768 / kSlotBBytes, kRingBHigh = kScratch + kScratchBytes;
// overflow slot i at kOverflow + i kSlotABytes: the K / V part of the scratch (past Q's part, which
// activation slots overlay)
constexpr int kOverflow = kScratch + 32768;
static_assert(kOverflow % 1024 == 0 && kSlotABytes % 1024 == 0 &&
              kOverflow + kSlotsO * kSlotABytes <= kRingBHigh);
static_assert(kScratch + kScratchBytes <= kSmemBytes && kSlotsBLow <= kSlotsB &&
              kRingBHigh + (kSlotsB - kSlotsBLow) * kSlotBBytes <= kSmemBytes);
// barriers (8 bytes each) and control words in the first KiB
constexpr int kTmemSlot = 0, kCountCallSlot = 4, kGenerationSlot = 8;
constexpr int kBarFullA = 16, kBarEmptyA = kBarFullA + 8 * kSlotsA,
              kBarFullB = kBarEmptyA + 8 * kSlotsA;
constexpr int kBarEmptyB = kBarFullB + 8 * kSlotsB, kBarDone = kBarEmptyB + 8 * kSlotsB;
constexpr int kBarAttnS = kBarDone + 8,
              kBarAttnPV = kBarAttnS + 8; // tcgen05 attention: S and PV MMAs retired
// The consumers' own arrival at each GEMM input counter (one phase per GEMM of the call): the
// activation producer polls the global counter only after it, since the counter cannot complete
// before the CTA's own arrival.
constexpr int kBarArrived = kBarAttnPV + 8;
// Consumer progress the weight producer waits for (timing only; no data depends on it), one phase
// per layer: the CTA's combine finished (a layer's gate_up pages are held until then, keeping their
// HBM stream out of the attention and combine) and its down GEMM drained (the next layer's qkv
// pages are held until then, so the down GEMM's page past the ring streams without them). The
// consumers cannot complete a layer's phase before the producer passed the previous one (they need
// pages the producer issues only after its wait), so the producer's parity waits never fall behind.
constexpr int kBarCombined = kBarArrived + 8, kBarDownDone = kBarCombined + 8;
// The CTA's qkv epilogue finished (a layer's o_proj pages are held until then, keeping their HBM
// stream out of the qkv epilogue); the same one-phase-per-layer argument as above.
constexpr int kBarQkvEpi = kBarDownDone + 8;
// Overflow weight slots of the gate_up GEMM: its unit's pages [kSlotsA, kSlotsA + kSlotsO) (the
// ones after the ring's first pass) land in the attention's K / V scratch, idle from the CTA's
// attention of a layer until the next layer's K / V prefetch (issued after the norm that feeds the
// next qkv GEMM, so after the gate_up GEMM drained); the unit's pages past ring and overflow then
// stream in one refill wave instead of two. Each overflow slot is filled once per layer: its full
// barrier (the page transfer, the scale copy) completes one phase per layer, and the producers
// wait, one phase per layer, for kBarScratchFree (the CTA's attention of the layer done) before
// writing into the scratch.
constexpr int kBarFullO = kBarQkvEpi + 8, kBarScratchFree = kBarFullO + 8 * kSlotsO;
static_assert(kBarScratchFree + 8 <= kControl);

// The TMEM weight ring behind the shared-memory ring: every ring page, once landed (full A
// barrier), is copied into the next TMEM page slot (tcgen05.cp) by producer warp 3, which frees the
// shared-memory slot (the copy's commit arrives on its empty barrier); the MMAs read the page as
// the A operand from TMEM. Full: the copy retired (the stager's commit); empty: the slot's MMAs
// retired (the consuming MMA thread's commit).
constexpr int kSlotsT = 8;
constexpr int kBarFullT = kBarScratchFree + 8, kBarEmptyT = kBarFullT + 8 * kSlotsT;
// The CTA's post-attention norm finished (a layer's down pages are held until then, keeping their
// HBM stream out of the o_proj push and norm); one phase per layer, like the holds above.
constexpr int kBarNorm1 = kBarEmptyT + 8 * kSlotsT;
static_assert(kBarNorm1 + 8 <= kControl);

// TMEM (512 columns): activation scale panels of B slot s, part p at 4 (kParts s + p); the weight
// scale panels of TMEM page slot t at kSfT + 4 t and of overflow slot i at kSfO + 4 i; TMEM page
// slot t (128 weight rows x 128 K bytes) at kW + 32 t; the GEMM accumulators at kAcc (attention: S,
// then O over S).
constexpr int kTmemColumns = 512, kSfB = 0, kSfT = kSfB + 4 * kParts * kSlotsB,
              kSfO = kSfT + 4 * kSlotsT;
constexpr int kW = 128, kAcc = kW + 32 * kSlotsT;
static_assert(kSfO + 4 * kSlotsO <= kW && kAcc + 128 <= kTmemColumns);
// The attention's BF16 probabilities P (the A operand of P V): keys 0-63 over the activation scale
// panels (idle between GEMMs: no activation panel is copied or read during the attention), keys
// 64-127 in the free columns before kW.
constexpr int kPTmem0 = kSfB, kPTmem1 = kW - 32;
static_assert(kPTmem0 + 32 <= kSfT && kSfO + 4 * kSlotsO <= kPTmem1);
// A GEMM unit's MMAs are issued by kMmaThreads threads (page p by thread p % kMmaThreads), each
// into its own accumulator (kAcc + kAccStride thread): four independent chains; the drain sums them
// in a fixed order.
constexpr int kMmaThreads = 4, kChunks = 4, kAccChains = kMmaThreads, kAccStride = 32;
static_assert(NCAP <= kAccStride && kAcc + kAccChains * kAccStride <= kTmemColumns);

// Private arena per rank (zeroed once; every flag and counter carries the call generation).
constexpr size_t kLine = 16;
constexpr size_t kGenerations = 0; // [kGrid] lines
constexpr size_t kCounters = 4096; // [LAYERS + 1][kPhases] lines
enum Phase { kPhPrep = 0, kPhComb, kPhInboxO, kPhNorm1, kPhAct, kPhInboxDown, kPhNorm2, kPhases };
constexpr size_t kUnitFlags = 8192; // [LAYERS * 4 GEMMs][kGrid] lines
constexpr size_t kItemFlags =
    kUnitFlags + size_t(LAYERS) * 4 * kGrid * kLine; // [LAYERS][BCAP][ASEGS] lines
constexpr size_t kEmbedFlags = kItemFlags + size_t(LAYERS) * BCAP * ASEGS * kLine; // [RCAP] lines
constexpr size_t kAct = size_t(1) << 20;
// MXFP8 activations of the four GEMMs, page-major in the image of an activation-ring slot: per K128
// page, the E4M3 rows [NCAP][128 B] with the 128-byte swizzle of the MMA operand (16-byte chunk c
// of row n at chunk c ^ (n & 7)), then the scale panel [512] (byte k of word j of lane l: row 32 j
// + l, group k of the page); one bulk copy loads a page.
constexpr int kActPage = NCAP * 128 + 512, kActPageStride = kSlotBBytes;
static_assert(kParts == 1 && kActPage <= kActPageStride && kActPageStride % 1024 == 0);
__host__ __device__ constexpr size_t act_bytes(int k) { return size_t(k / 128) * kActPageStride; }
constexpr size_t kActQkv = kAct, kActO = kActQkv + act_bytes(H), kActGateUp = kActO + act_bytes(OK);
constexpr size_t kActDown = kActGateUp + act_bytes(H);
// GEMM units' FP32 partials as self-validating 8-byte pairs, two buffers by GEMM parity:
// [2][kGrid][NCAP][64]
constexpr size_t kPartials = (kActDown + act_bytes(INTER) + 4095) / 4096 * 4096;
// q rows after norm + RoPE as self-validating BF16 pairs [NCAP][16 heads][32] (zeroed back by the
// combine), then the block's k and v rows as LL words [2][NCAP][64] (the cache rows' values, for
// the late keys); tag = inbox_tag(generation, layer)
constexpr size_t kQ = kPartials + size_t(kGrid) * NCAP * 128 * 8;
constexpr size_t kBlockKV = kQ + size_t(NCAP) * OK * 4;
constexpr size_t kAttnPartial =
    kBlockKV + size_t(2) * NCAP * HD * 4; // FP32 [BCAP][ASEGS][112][128]
// per (request, segment, row) the stats record {max, tag, sum, tag} (two LL words,
// release-published after the row's partial)
constexpr size_t kAttnStats = kAttnPartial + size_t(BCAP) * ASEGS * 112 * 128 * 4;
// BF16 [2][NCAP][H]: the residual stream, double-buffered by norm phase (norm1 reads 0 and writes
// 1, norm2 the reverse) since a row's norm is split over kNormSplit CTAs that read the whole row
// and write their own pieces
constexpr size_t kResidual = kAttnStats + size_t(BCAP) * ASEGS * 112 * 16;
constexpr size_t kEmbedInbox =
    kResidual +
    size_t(2) * NCAP * H * 2; // LL words of BF16 pairs [NCAP][H / 2], tag = embed_tag(generation)
// The TP4 inboxes (o_proj and down) hold 8-byte LL words {BF16 of columns c, c + 2048, c + 4096 of
// the sender's partial (bits 0-47), tag (bits 48-63)}, [TP sender][NCAP rows][H / 3 words], one
// inbox per request count B (1 .. BCAP): every word of a count's inbox (rows < 7 B) is rewritten at
// every layer of every call of that count, so a word holds either the previous step's tag or the
// current one, and the tag (the count's call number and layer, 16 bits) only has to tell
// consecutive steps apart.
constexpr int kInboxWords = H / 3;
constexpr size_t kInboxSender = size_t(NCAP) * kInboxWords * 8;
constexpr size_t kInboxCount = size_t(TP) * kInboxSender;
constexpr size_t kInboxO = kEmbedInbox + size_t(NCAP) * H * 4;      // [BCAP counts] inboxes
constexpr size_t kInboxDown = kInboxO + size_t(BCAP) * kInboxCount; // likewise
constexpr size_t kArenaBytes =
    (kInboxDown + size_t(BCAP) * kInboxCount + (size_t(1) << 20) - 1) & ~((size_t(1) << 20) - 1);
static_assert(kCounters + size_t(LAYERS + 1) * kPhases * kLine <= kUnitFlags);
static_assert(kEmbedFlags + size_t(RCAP) * kLine <= kAct);
// per request count, per CTA: the count's calls so far (the TP4 inboxes' tags)
constexpr size_t kCountCalls = 131072; // [BCAP + 1][kGrid] lines
// The o_proj and down inputs' per-split counters [LAYERS][2: combine, gate_up epilogue][3 splits],
// one 128-byte line each (in the unused unit / item flag space): split s of o_proj reads the heads
// the combine of CTAs [48 s, 48 s + 48) writes, split s of down the gate_up tiles of those CTAs, so
// each counter takes kGrid / 3 arrivals.
constexpr size_t kSplitCounters = kUnitFlags, kSplitCounterStride = 128;
static_assert(kSplitCounters + size_t(LAYERS) * 2 * 3 * kSplitCounterStride <= kCountCalls);
static_assert(kEmbedFlags + size_t(RCAP) * kLine <= kCountCalls &&
              kCountCalls + size_t(BCAP + 1) * kGrid * kLine <= kAct);
static_assert(H % 3 == 0 && kInboxWords == 2048 && H / 128 == 48);

enum MapId {
  kMapA = 0,          // weights: [layer * 4 + gemm]
  kMapB = LAYERS * 4, // four unused entries (the activation pages load by bulk copies, not TMA)
  kMapCount = LAYERS * 4 + 4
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
