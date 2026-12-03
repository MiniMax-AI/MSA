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
// FC1 runs six token parts of at most NP tokens, FC2 three pairs of them (windows): parts 0 and 1
// of po tokens, parts 2..5 of pt tokens. Each rank's local token order holds its own group's R rows
// at [0, R), then the other group's O rows at [R', R' + O). split_parts chooses, from the runtime
// layout:
// - uniform parts (the call's tokens T = R + O in six parts of P = T / 6 rounded up to a multiple
// of 16, R' = R), when
//   P < 64: small parts, whose per-CTA cost is dominated by the block's weight stream, are balanced
//   by size;
// - own/other parts otherwise: parts 0 and 1 hold the own group's rows (po = R / 2 rounded up to a
// multiple of 8: they
//   need no cross-rank exchange), parts 2..5 the other group's (pt = O / 4 rounded up to a multiple
//   of 8), R' = 2 po (R or R + 8, the gap rows never written in a call): FC2 window 0 is all own
//   rows, windows 1 and 2 all exchanged rows, so the exchange-dependent work of every CTA is as
//   small as the other group's rows allow.
constexpr int kParts = 6, NP = DENSE_PART_TOKENS;
static_assert(NP % 16 == 0 && NP <= 128 && kParts * NP >= TCAP && TCAP % 32 == 0);
__host__ __device__ constexpr int own_part_size(int rows) { return ((rows + 1) / 2 + 7) / 8 * 8; }
__host__ __device__ constexpr int other_part_size(int rows) { return ((rows + 3) / 4 + 7) / 8 * 8; }
__host__ __device__ constexpr int uniform_part_size(int tokens) {
  return ((tokens + kParts - 1) / kParts + 15) / 16 * 16;
}
constexpr int kUniformBelow = 64;
// The part sizes (po, pt) and the other group's first local row rp of a rank's layout (R own, O
// other rows).
__host__ __device__ inline void split_parts(int own, int other, int &po, int &pt, int &rp) {
  int const uniform = uniform_part_size(own + other);
  if (uniform < kUniformBelow) {
    po = pt = uniform;
    rp = own;
  } else {
    po = own_part_size(own);
    pt = other_part_size(other);
    rp = 2 * po;
  }
}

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
// One persistent cooperative launch of kGrid CTAs, one per SM. FC1: CTA u owns 64-channel block u /
// 6 (two MXFP8 groups: 64 gate and 64 up rows fill the M128 tile) for token part u % 6 over the
// full K. FC2: CTA u = 6 m + 2 p + r owns output row tile 2 m + r for token parts 2 p and 2 p + 1
// over the full K (one MMA of N = 2 part per K32 step, the weight tile read once). The TP8 combine
// is sliced over every CTA (kSlices below).
constexpr int kBlocks = I / 64, kTiles = H / 128, kPairs = kParts / 2, kGrid = kBlocks * kParts;
static_assert(kBlocks == 24 && kTiles == 48 && kGrid == kTiles * kPairs && kGrid == 144);
constexpr int kConsumers = 256, kProducers = 128, kThreads = kConsumers + kProducers;
// Clusters of two CTAs (u even, u + 1): the same FC1 block for token parts 2 k and 2 k + 1. FC1
// has no cluster coupling (each CTA fetches its own weight pages). FC2: CTA u = 6 m + 2 p + r
// owns tile 2 m + r for token-part pair p, so a cluster's two tiles share the pair's
// intermediate: panel q is fetched by CTA q % 2 and multicast to both.
constexpr int kClusterCtas = 2;
constexpr uint16_t kClusterMask = 0b11;
static_assert(kParts % kClusterCtas == 0 && kGrid % kClusterCtas == 0);
constexpr int kFc1Pages = H / 128, kFc2Panels = I / 128, kTileRows = 128;

// Shared memory: control and barriers, the ring, then the scale staging area. Ring slots hold
// operands only (FC1: weight page 16 KiB and the part's input page; FC2: weight panel 16 KiB and
// the pair's intermediate panel): every scale factor lives in TMEM, written once by the consumer
// warps 4..7 from raw scale rows that one TMA stages (FC1: the block's 128 weight rows, then the
// part's token rows; FC2: the tile's 128 weight rows and the pair's token rows), so both rings are
// as deep as the part allows. The FC1 epilogue bridge and the FC2 staging overlay the ring once its
// MMAs retired; FC2 refills the ring only after the bridge was read.
constexpr int kSmemBytes = 232448;
constexpr int kTmemSlot = 0, kGenerationSlot = 8;
constexpr int kMaxSlots1 = 10, kMaxSlots2 = 8;
constexpr int kBarFull = 16, kBarEmpty = kBarFull + 8 * kMaxSlots1,
              kBarDone1 = kBarEmpty + 8 * kMaxSlots1;
constexpr int kBarFull2 = kBarDone1 + 8, kBarEmpty2 = kBarFull2 + 8 * kMaxSlots2;
constexpr int kBarDone2 = kBarEmpty2 + 8 * kMaxSlots2, kBarBridge = kBarDone2 + 8;
// Staged raw scale rows: FC1 weights (TMA), FC1 weights read (consumer warps 4..7), FC1 inputs
// (TMA), FC2 weights (TMA), FC2 intermediate (TMA); TMEM scale factors of FC1 pages [16 g, 16 g +
// 16) and of every FC2 panel written.
constexpr int kBarRaw1 = kBarBridge + 8, kBarRaw1Read = kBarRaw1 + 8, kBarRawX = kBarRaw1Read + 8;
constexpr int kBarRaw2 = kBarRawX + 8, kBarRawX2 = kBarRaw2 + 8, kBarScales = kBarRawX2 + 8;
// FC1: one barrier per 4 pages' scale factors (12); FC2: one per 4 panels' (3).
constexpr int kBarScales2 = kBarScales + (H / 128 / 4) * 8;
// The FC1 inputs' staged raw scale rows were read (consumer warps 4..7): the FC1 ring's tail may
// overwrite them.
constexpr int kBarRawXRead = kBarScales2 + (I / 128 / 4) * 8;
static_assert(kBarRawXRead + 8 <= 1024);
// The FC2 ring's releases alternate between two barriers a slot: use u of slot s is released on
// kBarEmpty2 + 8 s (u even) or kBarEmpty2Odd + 8 s (u odd), as that barrier's phase u / 2. Both
// CTAs of the cluster arrive on each (count 2), and the peer's arrival for use u + 1 may precede
// this CTA's observation of use u's release; on use u's barrier the next arrivals are those of use
// u + 2, which need this CTA's release of use u + 1, i.e. its refill of use u + 1, issued once it
// observed use u's release.
constexpr int kBarEmpty2Odd = kBarRawXRead + 8;
static_assert(kBarEmpty2Odd + 8 * kMaxSlots2 <= 1024);
constexpr int kScaleRows = 128 * (H / 32); // the largest staging use: FC1's 128 weight rows
constexpr int kRaw = kSmemBytes - kScaleRows;
static_assert(kRaw % 1024 == 0 && NP * (H / 32) <= kScaleRows &&
              (128 + 2 * NP) * (I / 32) <= kScaleRows);
constexpr int kRaw2X =
    kRaw + 128 * (I / 32); // FC2: the pair's intermediate rows after the tile's weight rows
// FC2's ring ends at the staging area; FC1's spans it too (its slots past kRaw are first filled
// once the staged scale rows were read).
constexpr int kRing = 1024, kRingBytes = kRaw - kRing, kRingBytes1 = kSmemBytes - kRing;
constexpr int kPage1 = 128 * 128, kPanel2 = 128 * 128;
// FC1 slots are K256 double pages: the block's weight rows of two K128 pages (one 32 KiB box), then
// the part's input rows of the same two pages (one box).
__host__ __device__ constexpr int slot1_bytes(int part) { return 2 * (kPage1 + part * 128); }
__host__ __device__ constexpr int slots1_of(int part) {
  return kRingBytes1 / slot1_bytes(part) < kMaxSlots1 ? kRingBytes1 / slot1_bytes(part)
                                                      : kMaxSlots1;
}
// The FC1 slots wholly below the staging area (filled before the exchange; the others once the
// scale rows were read).
__host__ __device__ constexpr int early_slots1_of(int part) {
  return kRingBytes / slot1_bytes(part) < slots1_of(part) ? kRingBytes / slot1_bytes(part)
                                                          : slots1_of(part);
}
__host__ __device__ constexpr int slot2_bytes(int part) { return kPanel2 + 2 * part * 128; }
__host__ __device__ constexpr int slots2_of(int part) {
  return kRingBytes / slot2_bytes(part) < kMaxSlots2 ? kRingBytes / slot2_bytes(part) : kMaxSlots2;
}
static_assert(slot1_bytes(8) % 1024 == 0 && slots1_of(NP) >= 3 && slots1_of(48) >= 5 &&
              early_slots1_of(NP) >= 3 && early_slots1_of(48) >= 4);
static_assert(slot2_bytes(8) % 1024 == 0 && slots2_of(NP) >= 4 && slots2_of(48) >= 6);
// The FC1 bridge, FP32 [128 rows][part + 4]: rows of 16-byte chunks, its row-wise 16-byte writes
// (eight consecutive rows a phase) and its channel-wise 16-byte reads (four tokens of eight
// consecutive channels a phase) free of bank conflicts (the stride is 4 modulo 8 words).
__host__ __device__ constexpr int bridge_stride(int part) { return part + 4; }
constexpr int kBridge = kRing;
constexpr int kStage = kRing; // BF16 [2 NP tokens][128 rows] (FC2 epilogue)
static_assert(bridge_stride(8) % 8 == 4 && kBridge + 128 * bridge_stride(NP) * 4 <= kRaw &&
              kStage + 2 * NP * 128 * 2 <= kRaw);

// TMEM (512 columns). Each K128 page's (FC2: panel's) four columns hold the native 32x128b scale
// panel replicated to the four lane quadrants (lane 32 q + i, column j: the word of row i + 32 j).
// FC1: the weights' panels at 4 p (192 columns), the inputs' at 192 + 4 p, the accumulator (part
// columns) at 384. FC2 (written once FC1's MMAs retired): the weights' panels at 4 q (48 columns),
// the intermediate's two 128-row panels at 48 + 8 q and + 4, the accumulator (2 part columns) at
// 144; a 256-column FC2 accumulator reaches into FC1's: FC2's MMAs are issued only after every FC1
// accumulator load completed (tcgen05 fences around the CTA barrier that follows the bridge).
constexpr int kTmemColumns = 512;
constexpr int kSfa1 = 0, kSfb1 = 4 * (H / 128), kAcc1 = 8 * (H / 128);
constexpr int kSfa2 = 0, kSfb2 = 4 * (I / 128), kAcc2 = 12 * (I / 128);
static_assert(kAcc1 + NP <= kTmemColumns && kAcc2 + 2 * NP <= kTmemColumns);

// The TP8 combine: tile t of group g is reduced on rank 4 g + t % 4 in kSlices row slices; CTA u
// reduces slice u % 12 of tile 4 (u / 12) + rank % 4 and copies the same slice of the band's three
// other tiles.
constexpr int kSlices = kGrid / (kTiles / GROUP_RANKS);
static_assert(kSlices == 12 && kSlices * (kTiles / GROUP_RANKS) == kGrid);

constexpr size_t kLine = 16;
// Every polled flag or counter on its own 128-byte line: index i of a flag array is line
// kFlagStride i.
constexpr int kFlagStride = int(128 / kLine);
constexpr size_t kGenerations = 0;   // [kGrid] lines (each read and written by its CTA)
constexpr size_t kInputCount = 4096; // [GROUPS] flag lines
constexpr size_t kMidReady = 8192;   // [kBlocks][kParts] flag lines
// No cross-rank flag: the packed input rows, the partials and the reduced rows all travel as sealed
// 64-bit elements (below). The input exchange in kXChunks K chunks: this rank's CTAs release
// counter c of kXDecoded (GPU scope, +1 a CTA a call) once their share of the partner's rows' chunk
// c (the codes of segments [kXChunkSegs c, kXChunkSegs c + kXChunkSegs); chunk 0 also every scale)
// was decoded into the packed input.
constexpr int kXChunks = 4;
constexpr size_t kXDecoded = 32768; // [kXChunks] counter lines, local
// The packed inputs are double-buffered by the parity of the call generation. A rank writes its
// group's rows into the partner rank's buffer of call c + 1 at the start of that call, without
// waiting, while the partner may still read (FC1 TMA) its buffer of call c: a part holding only the
// partner's own group's tokens is not on this rank's dependency chain of call c. The buffer of call
// c is rewritten only in call c + 2, which this rank enters after completing call c + 1, i.e. after
// receiving the partner's partials of call c + 1, which the partner sends after completing call c.
constexpr size_t kInputBytes = size_t(TCAP) * H, kInputScaleBytes = size_t(TCAP) * (H / 32);
constexpr size_t kInput = size_t(64) << 10; // E4M3 [2 parities][TCAP][H], call-token order
constexpr size_t kInputScale = kInput + 2 * kInputBytes;    // u8 [2 parities][TCAP][H / 32]
constexpr size_t kMid = kInputScale + 2 * kInputScaleBytes; // E4M3 [TCAP][I]
constexpr size_t kMidScale = kMid + size_t(TCAP) * I;       // u8 [TCAP][I / 32]
// The TP8 combine travels as sealed 64-bit elements: four BF16 values each, stored complemented (an
// element is never zero: the one value whose complement would be zero, four 0xFFFF NaNs, is sent
// with its first value's NaN payload replaced by 0x7FFF, consistently on every rank), each element
// its own single-copy-atomic access (.v2.b64 vectors of two elements, validated element by
// element). The reader polls an element until it is nonzero, consumes it and stores zero back in
// the same call. Both regions are double-buffered by the call generation's parity: buffer p of call
// c is written again only in call c + 2, whose writers causally follow the reader's call c + 1 (the
// writer waited for the reader's call c + 1 records: reduced rows, or the partner's packed input,
// which the partner sends after completing call c + 1), and the reader's call c + 1 kernel starts
// only after its call c kernel, zero-backs included, completed (stream order). Element e of a
// 128-value tile row carries values 4 e .. 4 e + 3; a row is kRowVecs 16-byte vectors. Partials: [2
// parities][kBands bands][WORLD senders][kGroupRows rows of the group][kRowVecs], on the tile's
// reducing rank of the group (tile t = 4 band + t % 4 is reduced on rank 4 g + t % 4). Reduced
// rows: [2 parities][kTiles] [kGroupRows][kRowVecs], on the group's three other ranks.
constexpr int kGroupRows = Q * 32, kRowVecs = kTileRows * 2 / 16, kBands = kTiles / GROUP_RANKS;
constexpr size_t kRowBytes = size_t(kRowVecs) * 16;
constexpr size_t kPartialBytes = size_t(kBands) * WORLD * kGroupRows * kRowBytes; // one parity
constexpr size_t kResultBytes = size_t(kTiles) * kGroupRows * kRowBytes;          // one parity
constexpr size_t kCombine = size_t(8) << 20;
constexpr size_t kResult = kCombine + 2 * kPartialBytes;
// The input exchange: the partner rank's group rows (its local pack) as sealed 64-bit elements, [2
// parities][row i of the partner's group][kXRowElems]: element e < kXCodeElems carries the E4M3
// codes of values 8 e .. 8 e + 7, element kXCodeElems + s the eight UE8M0 scales of the 256-value
// segment s. Complemented (never zero: the one value whose complement is zero, eight 0xFF codes, is
// sent with its first code's sign flipped, a NaN either way, consistently in the local copy),
// written once a call by the partner's pack (st.relaxed.sys), polled, decoded into this rank's
// packed input and zeroed back (st.relaxed.sys) by this rank's decoder warps in the same call.
// Parity double-buffered: buffer p of call c is written again in call c + 2, whose writer (the
// partner's pack) causally follows this rank's call c + 1 partials (the partner completed call c +
// 1), sent after this rank's call c kernel, zero-backs included, completed; this rank's call c + 2
// decoders run after its call c kernel completed (stream order).
constexpr int kXCodeElems = H / 8, kXScaleElems = H / 256, kXRowElems = kXCodeElems + kXScaleElems;
constexpr size_t kXParityBytes = size_t(kGroupRows) * kXRowElems * 8;
constexpr size_t kXRecv = kResult + 2 * kResultBytes;
constexpr size_t kArenaBytes =
    (kXRecv + 2 * kXParityBytes + (size_t(1) << 20) - 1) & ~((size_t(1) << 20) - 1);
static_assert(kRowVecs == 16 && kBands == 12 && kArenaBytes <= (size_t(128) << 20));
static_assert(kGenerations + size_t(kGrid) * kLine <= kInputCount &&
              kInputCount + GROUPS * 128 <= kMidReady &&
              kMidReady + size_t(kBlocks) * kParts * 128 <= kXDecoded);
static_assert(kXDecoded + kXChunks * 128 <= kInput);
static_assert(kMidScale + size_t(TCAP) * (I / 32) <= kCombine);

// Maps of the own group's parts (window 0) and of the other group's (suffix O: parts 2..5, windows
// 1 and 2).
enum MapId {
  Fc1Value,
  InputValue,
  Fc2Value,
  MidValue,
  Fc1Scale,
  InputScale,
  Fc2Scale,
  MidScale,
  InputValueO,
  InputScaleO,
  MidValueO,
  MidScaleO,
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
