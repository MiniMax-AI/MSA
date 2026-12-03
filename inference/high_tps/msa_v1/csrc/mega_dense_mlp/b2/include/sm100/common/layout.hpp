#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda.h>

// MiniMax-M3.1 dense-layer MLP TP8 behind attention DP2 x TP4, one request per data-parallel group:
// the sixteen call tokens are group 0's eight (call tokens 0..7) then group 1's eight (8..15).
// Hidden 6144, global intermediate 12288, this rank's slice I = 1536 channels of the gate and of
// the up projection.
namespace mega_dense_mlp_b2 {
constexpr int Q = 8, T = 16, H = 6144, I = 1536, WORLD = 8, GROUPS = 2,
              GROUP_RANKS = WORLD / GROUPS;

struct Args {
  // This rank's group's eight rows, [Q, H] BF16 each: the normalized hidden state and the residual.
  const uint16_t *post_attention_norm, *attention_residual;
  // FC1 rows: this rank's 1536 gate rows, then its 1536 up rows (E4M3 [2I, H], row-major UE8M0 [2I,
  // H/32]); FC2: E4M3 [H, I], row-major UE8M0 [H, I/32].
  const uint8_t *fc1, *fc1_sf, *fc2, *fc2_sf;
  // This rank's group's eight output rows, [Q, H] BF16.
  uint16_t *out;
  // The private arenas of all eight ranks.
  uint8_t *arena[WORLD];
  int32_t rank;
};
} // namespace mega_dense_mlp_b2

namespace mega_dense_mlp_b2::kernels {
// One persistent cooperative launch of kGrid CTAs, one per SM, in two fixed roles (by block index
// only): CTAs 0..47 are FC2 CTAs (tile t = b: 128 output rows over the full K = I; they also pack
// this group's input for the peer group, the head of the critical path, so they are dispatched
// first), CTAs 48..143 are FC1 CTAs (unit u = (b - 48) / 4: 64 intermediate channels = 64 gate + 64
// up rows, one full M128 MMA tile; K split s = (b - 48) % 4 of H / 4). Every CTA holds its whole
// 192 KiB weight slice in shared memory, so no split reduction exists for FC2 and the FC1 split
// partials are reduced by token owner (split s owns call tokens 4 s .. 4 s + 3).
constexpr int kFc1Units = 24, kFc1Splits = 4, kFc1Ctas = kFc1Units * kFc1Splits, kFc2Ctas = H / 128;
constexpr int kGrid = kFc1Ctas + kFc2Ctas;
constexpr int kConsumers = 256, kProducers = 128, kThreads = kConsumers + kProducers;
constexpr int kUnitChannels = I / kFc1Units, kFc1K = H / kFc1Splits,
              kPages = 12;                       // K128 pages per CTA
constexpr int kTileRows = 128, kGroups = I / 32; // intermediate groups
static_assert(kUnitChannels == 64 && kFc1K == kPages * 128 && I == kPages * 128 && kGrid == 144);
static_assert(kFc1Splits * 4 == T && kGroups == 48);

// Dynamic shared memory (both roles): control words and barriers, the call tokens' B-operand scale
// table, the FC1 own partial / FC2 BF16 stage, then twelve 16 KiB SW128 weight pages and twelve 2
// KiB B-operand pages.
constexpr int kSmemBytes = 232448;
constexpr int kTmemSlot = 0, kGenerationSlot = 8;
// Each CTA's twelve weight pages arrive as two TMA boxes, one mbarrier each. FC2 CTAs: the head box
// (pages 0..kHeadPages - 1), then the short tail box (pages kHeadPages..11) that bounds the MMA
// tail. FC1 CTAs: page 0 alone at entry (map Fc1Tail), then pages 1..11 as one box kFc1Hold cycles
// later (map Fc1Value).
constexpr int kHeadPages = 9, kWeightBoxes = 2;
// Cycles between an FC1 CTA's entry (its page 0 request) and its request of pages 1..11: the entry
// loads of the input exchange reach HBM first.
constexpr int kFc1Hold = 700;
constexpr int kBarWeights = 16; // [kWeightBoxes] mbarriers: one weight box each
constexpr int kBarSfa = kBarWeights + 8 * kPages, kBarDone = kBarSfa + 8;
// kBarACopied: [kPages / 2] mbarriers, one per weight page pair in TMEM. FC2: the copier's commit
// per pair (count 1). FC1: slot 0 for page 0 and slot s for pages 2 s - 1, 2 s up to s =
// kTmemAPages / 2, one arrival per producer warp (count 4). kBarMid (FC2): [kPages / 2] mbarriers,
// one per intermediate page pair landed in shared memory.
constexpr int kBarACopied = kBarDone + 8, kBarMid = kBarACopied + 8 * (kPages / 2);
static_assert(kBarMid + 8 * (kPages / 2) <= 1024);
// B scale panels (native 32x128b layout, 512 bytes per page: token row r < T at 16 r holds the
// page's four K32 codes, every other word zero), copied to TMEM by the MMA issuers. The epilogue
// regions reuse the same bytes once every MMA retired (the copies precede the MMAs in each issuer's
// tcgen05 pipeline).
constexpr int kScalePanels = 1024, kScalePanelBytes = 512;
constexpr int kOwnPartial = 1024; // FC1 epilogue: FP32 [128 rows][4 owned tokens]
constexpr int kWeights = 8192, kWeightPageBytes = 128 * 128;
constexpr int kOperand = kWeights + kPages * kWeightPageBytes, kOperandPageBytes = T * 128;
static_assert(kScalePanels + kPages * kScalePanelBytes <= kWeights);
static_assert(kOwnPartial + 128 * 4 * 4 <= kWeights &&
              kOperand + kPages * kOperandPageBytes <= kSmemBytes);
static_assert(kWeights % 1024 == 0 && kOperand % 1024 == 0);

// FC1 TMEM (512 columns): weight pages 0..kTmemAPages - 1 as the MMA A operand (K32 block b of page
// p at 8 (4 p + b), copied from shared memory by a producer thread as their boxes land, while the
// input is still in flight), the A scale panels at kTmemSfa + 4 p (rows 32 j + lane in column 4 p +
// j), each MMA issuer's own copy of the B scale panels (token lane in column base + 4 p; chains 0,
// 1 and chains 2, 3) and four K32-phase accumulator chains at kTmemAcc + 16 k. Pages kTmemAPages..
// are read straight from shared memory.
constexpr int kTmemColumns = 512;
constexpr int kTmemAPages = 9;
constexpr int kTmemA = 0, kTmemSfa = 32 * kTmemAPages, kTmemSfb0 = kTmemSfa + 4 * kPages;
constexpr int kTmemSfb1 = kTmemSfb0 + 4 * kPages, kTmemAcc = kTmemSfb1 + 4 * kPages;
static_assert(kTmemAPages % 2 == 1 && kTmemAPages < kPages && kTmemAcc % 16 == 0);
static_assert(kTmemAcc + 4 * T <= kTmemColumns);
// FC2 CTAs (512 columns): the whole weight tile as the MMA A operand (K32 block b of page p at 8 (4
// p + b), copied from the shared pages by tcgen05.cp while the intermediate is still in flight),
// the A scale panels, the B scale panels (each issuer copies its own six pages) and the two
// issuers' accumulators (pages 0..5 and 6..11).
constexpr int kTmemColumnsFc2 = 512;
constexpr int kFc2TmemA = 0, kFc2TmemSfa = 384, kFc2TmemSfb = 432, kFc2TmemAcc = 480;
static_assert(kFc2TmemA + 8 * 4 * kPages <= kFc2TmemSfa && kFc2TmemSfa + 4 * kPages <= kFc2TmemSfb);
static_assert(kFc2TmemSfb + 4 * kPages <= kFc2TmemAcc && kFc2TmemAcc + 2 * T <= kTmemColumnsFc2);

// Private arena per rank, zeroed once at workspace creation. Every handoff between CTAs and ranks
// is a stream of LL words: one 64-bit store {32 data bits, the 32-bit call generation} that is
// single-copy atomic, so a reader that sees its generation in a word owns that word's data (no
// flags, fences or per-call clearing). Each CTA's call generation lives in its own line. The
// cross-rank buffers alternate by generation parity: a rank can run at most one call ahead of a
// reader that still drains a buffer (it must have received that reader's combine contributions).
// The CTA-to-CTA buffers of one rank need no parity: the kernel boundary orders consecutive calls.
constexpr size_t kArenaBytes = size_t(16) << 20;
constexpr size_t kLine = 16;
constexpr size_t kGenerations = 0; // [kGrid] lines
// Peer group's input: E4M3 [T][H] as [T][H / 4] words (four codes) and UE8M0 [T][H / 32] as [T][H /
// 128] words.
constexpr size_t kLLInputBytes = size_t(T) * (H / 4) * 8,
                 kLLInputScaleBytes = size_t(T) * (H / 128) * 8;
constexpr size_t kLLInput = size_t(64) << 10;                  // [2 parities]
constexpr size_t kLLInputScale = kLLInput + 2 * kLLInputBytes; // [2 parities]
// Intermediate: E4M3 [T][kGroups][8] words (four channels each, the group's UE8M0 code in each
// tag).
constexpr size_t kLLMid = size_t(512) << 10;
constexpr size_t kLLMidScale =
    kLLMid + size_t(T) * kGroups * 8 * 8; // end of the intermediate words
// FC1 split partials: FP32 [unit][owner split][source split][owned token 4][128 rows] words (one
// value each).
constexpr size_t kLLRed1UnitBytes = size_t(kFc1Splits) * kFc1Splits * 4 * 128 * 8;
constexpr size_t kLLRed1 = size_t(1) << 20;
// Combine: a row's BF16 partials of one group's eight tokens as two self-validating 64-bit chunks
// (tokens 0..3, 4..7; complement words, never 0, zeroed back by their reader),
// [tile][sender][row][chunk], one buffer per generation parity.
constexpr size_t kLLCombineBytes = size_t(kFc2Ctas) * WORLD * 2 * kTileRows * 8;
constexpr size_t kLLCombine = size_t(4) << 20; // [2 parities]
static_assert(size_t(kGrid) * kLine <= kLLInput &&
              kLLInputScale + 2 * kLLInputScaleBytes <= kLLMid);
static_assert(kLLMidScale + size_t(T) * kGroups * 8 <= kLLRed1);
static_assert(kLLRed1 + size_t(kFc1Units) * kLLRed1UnitBytes <= kLLCombine);
static_assert(kLLCombine + 2 * kLLCombineBytes <= kArenaBytes);

enum MapId {
  Fc1Value,
  Fc2Value,
  Fc1Tail,
  Fc2Tail,
  MapCount
}; // FC1: pages 1..11 (Value), page 0 (Tail); FC2: pages 0..kHeadPages - 1 (Value), the rest (Tail)
struct Maps {
  CUtensorMap map[MapCount];
};
struct KernelArgs {
  Args a;
  Maps maps;
};
static_assert(sizeof(CUtensorMap) == 128);
} // namespace mega_dense_mlp_b2::kernels
