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
// Attention work items: (request, ASEG-key segment of its window, head group), one single-pass M128
// x N64 tile each; a request has at most 2 ASEGS items (one per CTA), merged by the combine eight
// segments per warp.
constexpr int ASEG = 64, ASEGS = WINDOW / ASEG;
static_assert(ASEGS <= 64);
// An item covers one group of eight q heads (the request's 7 x 8 query rows of the group): two
// items per segment.
constexpr int kHeadGroups = 2, kGroupHeads = QH / kHeadGroups, kGroupRows = ROWS * kGroupHeads;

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
static_assert(BCAP * ASEGS * kHeadGroups <= kGrid); // every count's attention items run in one wave

// Shared memory: barriers and control, the weight ring (16 KiB page + the 128-row scale panel), the
// activation ring (N rows of one K128 page + the scale panels of up to two 128-row parts), then the
// scratch of the non-GEMM phases (it overlays the activation ring when that is large enough).
constexpr int kSmemBytes = 232448;
// (nine weight slots: the attention's K / V pages hold 64 keys, so the scratch shrinks to Q 32 KiB
// + K / V 32 KiB)
constexpr int kSlotsA = 9, kSlotsB = 8, kParts = (NCAP + 127) / 128;
constexpr int kSlotABytes = 16384 + 1024;
constexpr int kSlotBBytes = (NCAP * 128 + kParts * 512 + 1023) / 1024 * 1024;
// The call's request table, filled at entry.
struct Control {
  int64_t slots[RCAP]; // the cache slot of row n (-1: no write)
  int kv_len[BCAP], keys[BCAP], segments[BCAP], item_base[BCAP + 1];
  int item_request, item_segment, item_group,
      entry[2]; // the CTA's attention item (request -1: none), its pages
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
// GEMM's input): Q [2 pages][128 rows][128 B], K [2 pages][64 keys][128 B] (then P [128 rows][128
// B] over both), V likewise.
constexpr int kKvPage = ASEG * 128, kScratchBytes = 32768 + 4 * kKvPage;
static_assert(ASEG == 64 && 2 * kKvPage == 16384);
constexpr int kScratch = kRingB;
// Activation slots [0, kSlotsBLow) overlay Q's part of the attention scratch; the others sit past
// the scratch. (one request: a slot is 3 KiB, so every activation slot fits in Q's part)
constexpr int kSlotsBLow = 32768 / kSlotBBytes < kSlotsB ? 32768 / kSlotBBytes : kSlotsB;
constexpr int kRingBHigh = kScratch + kScratchBytes;
static_assert(kScratch + kScratchBytes <= kSmemBytes && kSlotsBLow <= kSlotsB &&
              kRingBHigh + (kSlotsB - kSlotsBLow) * kSlotBBytes <= kSmemBytes);
// The GEMM phase's activation pages (up to 16 per split): N = 16 rows of one K128 page (SW128, 2
// KiB) each in Q's part of the attention scratch (idle in every GEMM phase), their scale panels
// (512 bytes) past the scratch.
constexpr int kActSlots = 16, kActSlotBytes = 2048, kActData = kScratch, kActPanels = kRingBHigh;
static_assert(kActSlots * kActSlotBytes <= 32768 && kActPanels + kActSlots * 512 <= kSmemBytes &&
              NCAP == 16);
// barriers (8 bytes each) and control words in the first KiB
constexpr int kTmemSlot = 0, kGenerationSlot = 8;
constexpr int kBarFullA = 16, kBarEmptyA = kBarFullA + 8 * kSlotsA,
              kBarFullB = kBarEmptyA + 8 * kSlotsA;
constexpr int kBarEmptyB = kBarFullB + 8 * kSlotsB, kBarDone = kBarEmptyB + 8 * kSlotsB;
constexpr int kBarAttnS = kBarDone + 8,
              kBarAttnPV = kBarAttnS + 8; // tcgen05 attention: S and PV MMAs retired
// TMEM weight slots (kWSlots): a page copied in from its smem slot (full), its MMAs retired
// (empty). A split sends at most kWSlots pages through them, so no slot is used twice within a GEMM
// phase; uses in different phases are ordered by the drain (kBarDone) and the consumer barriers.
constexpr int kWSlots = 10;
constexpr int kBarTFull = kBarAttnPV + 8, kBarTEmpty = kBarTFull + 8 * kWSlots;
// the GEMM phase (layer * 4 + gemm) whose activation pages the consumers hold (a pacing hint for
// the weight stream)
constexpr int kConsumerPhaseSlot = kBarTEmpty + 8 * kWSlots;
static_assert(kConsumerPhaseSlot + 4 <= kControl);

// TMEM (512 columns): the GEMM accumulators at 0 (four chains of 16 columns) and the activation
// scale panels of activation slot s at 64 + 4 s; the attention's S at 0 and then O at 0 (128
// columns: the PV MMA is issued once every thread's S load retired) overlay them (no GEMM MMA is in
// flight during the attention). The weight ring's TMEM slots follow: slot t holds a weight page
// (the MMA's A operand, 128 lanes x 32 columns of four E4M3 codes) at kWa + 32 t and its scale
// panel at kSfA + 4 t, so a page leaves its smem slot (copied by tcgen05.cp) before its activation
// arrives: the ring holds kSlotsA + kWSlots pages ahead of the MMAs.
constexpr int kTmemColumns = 512, kAcc = 0, kSfB = 64, kAttnS = 0, kAttnO = 0;
constexpr int kWa = 128, kSfA = kWa + 32 * kWSlots;
// A split's pages past its first kWSlots (gate_up's last six) are read by their MMAs from the smem
// ring slot; the issuing thread copies such a page's scale panel to kSfD + 4 (index - kWSlots).
constexpr int kSfD = kSfA + 4 * kWSlots, kDirectPages = H / 128 / 3 - kWSlots;
// Only gate_up's split exceeds kWSlots pages: it alone has direct pages, kDirectPages of them.
static_assert((gemm_pages(kQkv) + gemm_splits(kQkv) - 1) / gemm_splits(kQkv) <= kWSlots &&
              (gemm_pages(kO) + gemm_splits(kO) - 1) / gemm_splits(kO) <= kWSlots &&
              (gemm_pages(kDown) + gemm_splits(kDown) - 1) / gemm_splits(kDown) <= kWSlots &&
              gemm_pages(kGateUp) % gemm_splits(kGateUp) == 0 &&
              gemm_pages(kGateUp) / gemm_splits(kGateUp) - kWSlots == kDirectPages);
// direct page d's hand-off from the stage thread (which waits the page's full barrier) to its MMA
// issuer: barrier kBarDirect + 8 d, one phase per GEMM phase with direct pages (the activation
// ring's B barriers, otherwise unused)
constexpr int kBarDirect = kBarFullB;
static_assert(kDirectPages <= kSlotsB);
static_assert(kSfB + 4 * kActSlots <= kWa && kAttnO + 128 <= kWa && kAttnS + ASEG <= kWa &&
              kSfD + 4 * kDirectPages <= kTmemColumns);
// A GEMM unit's MMAs are issued by kIssuers threads (consumer warps 0 .. kIssuers - 1), issuer i
// the split's pages i, i + kIssuers, ...; it accumulates the K32 chunk kk of each of its pages into
// its accumulator (one of the chains, kAcc + kAccStride (kChainsPerIssuer i + kk %
// kChainsPerIssuer)): four independent MMA chains; the drain sums them in a fixed order.
constexpr int kIssuers = 4, kAccChains = 4, kChainsPerIssuer = kAccChains / kIssuers,
              kAccStride = 16;
static_assert(kAccChains % kIssuers == 0 && 4 % kChainsPerIssuer == 0);
static_assert(NCAP <= kAccStride && kAcc + kAccChains * kAccStride <= kSfB);

// Private arena per rank (zeroed once). Line kGenerations + u holds CTA u's call generation; the
// regions from kAct on are the phases' exchange words (tagged LL words or self-validating words,
// polled by their readers) and the norm CTAs' residual copies.
constexpr size_t kLine = 16;
constexpr size_t kGenerations = 0;  // [kGrid] lines
constexpr size_t kUnitFlags = 8192; // [LAYERS * 4 GEMMs][kGrid] lines
constexpr size_t kAct = size_t(1) << 20;
// MXFP8 activations of the four GEMMs as LL words {data, act tag of the call, layer and GEMM in the
// low 24 bits | the UE8M0 scale of the word's 32-value group in the high 8 bits} (64-bit elements,
// .b64 / .v2.b64 accesses): per K128 page the E4M3 codes [8 rows][32 words] (word w: K bytes 4 w ..
// 4 w + 3 of the page). Rows 0 .. RCAP - 1 are written.
constexpr size_t kActPageWords = size_t(8) * 32 * 8;
static_assert(RCAP <= 8);
__host__ __device__ constexpr size_t act_bytes(int k) { return size_t(k / 128) * kActPageWords; }
constexpr size_t kActQkv = kAct, kActO = kActQkv + act_bytes(H), kActGateUp = kActO + act_bytes(OK);
constexpr size_t kActDown = kActGateUp + act_bytes(H);
// GEMM units' FP32 partials as 8-byte LL words {value, tag of the call, layer and GEMM}:
// [kGrid][NCAP][128]
constexpr size_t kPartials = (kActDown + act_bytes(INTER) + 4095) / 4096 * 4096;
// q rows after norm + RoPE as LL words of BF16 pairs [NCAP][16 heads][64], then the block's k and v
// rows likewise [2][NCAP][64] (the cache rows' values, for the attention of the call's late keys);
// tag = inbox_tag(generation, layer) (two buffers by GEMM parity: qkv / gate_up in buffer 0, o_proj
// / down in buffer 1. A unit's drain into a buffer comes causally after a norm phase that consumed
// every CTA's push, each pushed after that CTA's last poll of the buffer's previous partials, so no
// drain overwrites words a reducer still polls.)
constexpr size_t kPartialBuffer = size_t(kGrid) * NCAP * 128 * 8;
constexpr size_t kQ = kPartials + 2 * kPartialBuffer;
constexpr size_t kBlockKV = kQ + size_t(NCAP) * OK * 4;
// The attention items' unnormalized outputs and row stats, one buffer per layer: partials
// [BCAP][ASEGS][112][128], stats [BCAP][ASEGS][112][2] (row max, row sum), as self-validating
// 32-bit words (the FP32 bits complemented: a finite or canonical-NaN value never encodes to 0),
// written and polled as 64-bit elements of two words (st / ld .relaxed.gpu .b64 / .v2.b64). The
// combine that reads a word stores it back to 0 in the same call; a buffer's next writer is the
// next call.
constexpr size_t kAttnPartialLayer = size_t(BCAP) * ASEGS * 112 * 128 * 4,
                 kAttnStatsLayer = size_t(BCAP) * ASEGS * 112 * 2 * 4;
constexpr size_t kAttnPartial = kBlockKV + size_t(2) * NCAP * HD * 4;
constexpr size_t kAttnStats = kAttnPartial + size_t(LAYERS) * kAttnPartialLayer;
// The residual stream, one BF16 copy per norm CTA of a row (the row's norm CTAs each keep the whole
// row): [kNormCtas][NCAP][H]
constexpr size_t kResidual = kAttnStats + size_t(LAYERS) * kAttnStatsLayer;
constexpr int kNormCtas = 6; // norm CTAs per row
constexpr size_t kEmbedInbox =
    kResidual + size_t(kNormCtas) * NCAP * H *
                    2; // LL words of BF16 pairs [NCAP][H / 2], tag = embed_tag(generation)
// The TP4 inboxes hold 8-byte LL words: a BF16 pair of columns 2 i, 2 i + 1 and the tag of the
// boundary that wrote it (call generation and layer), [TP sender][NCAP][H / 2] words.
constexpr size_t kInboxO = kEmbedInbox + size_t(NCAP) * H * 4;
constexpr size_t kInboxDown = kInboxO + size_t(TP) * NCAP * H * 4;
constexpr size_t kArenaBytes =
    (kInboxDown + size_t(TP) * NCAP * H * 4 + (size_t(1) << 20) - 1) & ~((size_t(1) << 20) - 1);
static_assert(kGenerations + size_t(kGrid) * kLine <= kUnitFlags &&
              kUnitFlags + size_t(LAYERS) * 4 * kGrid * kLine <= kAct);

enum MapId {
  kMapA = 0,          // weights: [layer * 4 + gemm]
  kMapB = LAYERS * 4, // activations: [gemm]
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
