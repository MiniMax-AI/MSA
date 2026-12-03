#pragma once

// Launch geometry, arena layout and shared-memory layout of the draft kernels, shared by every OP:
// no OP chooses its own offsets.

#include "common/draft_args.h"
#include <cstddef>
#include <cuda.h>
#include <cudaTypedefs.h>

namespace dspark_draft {
namespace {

constexpr int kConsumerWarps = 8;
constexpr int kConsumerThreads = kConsumerWarps * 32;
constexpr int kThreads = kConsumerThreads + 32; // + the weight-streaming warp
constexpr int kGemms = 4;                       // qkv, o, gate_up, down
constexpr int kTallRows = 16;                   // weight rows of a unit
constexpr int kPairRows = kTallRows / 2;      // gate_up unit: 8 gate rows + the matching 8 up rows
constexpr int kStageRow = 2048;               // K bytes of a weight row per full stage
constexpr int kKBlock = 128;                  // K bytes of one swizzled box row
constexpr int kSlotW = kTallRows * kStageRow; // [K block][16 rows][128 B]
                                              // (gate_up: two 8-row boxes)
constexpr int kMaxSfRow = kHidden / kScaleBlock; // 224 scale bytes of a weight row (largest K)
constexpr int kSlotBytes = (kSlotW + kTallRows * kMaxSfRow + 1023) / 1024 * 1024; // 36864
constexpr int kRing = 3;   // stages in shared memory (head_dim 256 attention leaves room for three)
constexpr int kChunk = 64; // keys of one attention work item
constexpr int kMaxChunks = kWindow / kChunk; // 32
constexpr int kAttnRows = kRows * kQHeads;   // 112: row = token * kQHeads + head
// An attention work item takes one chunk for a group of four heads: 28 query rows (local row
// token * 4 + head % 4) in two 16-row tiles, the last padded with 4 zero rows. The items of a chunk
// are its kHeadGroups groups (4).
constexpr int kGroupHeads = 4;
constexpr int kHeadGroups = kQHeads / kGroupHeads; // 4
constexpr int kItemRows = kRows * kGroupHeads;     // 28
constexpr int kItemTiles = (kItemRows + 15) / 16;  // 2
static_assert(kQHeads % kGroupHeads == 0, "whole head groups");
// TP sums of one call: o_proj, down per layer (stage 0 is the embedding, read locally: the table is
// replicated)
constexpr int kSums = 2 * kLayers + 1;
constexpr int kLLWords = kHidden / 2; // TP words (bf16 pairs) of one token row
constexpr float kSoftmaxScaleLog2 = 0.0625f * 1.4426950408889634f; // 256^-1/2 log2(e)
constexpr float kNegInf = -__builtin_huge_valf();
constexpr unsigned long long kWaitTimeoutNs = 10ull * 1000 * 1000 * 1000;

enum : int { kGemmQkv = 0, kGemmO = 1, kGemmGateUp = 2, kGemmDown = 3 };
enum : int { kSigAttn = 0, kSigKinds };

// ------- backbone arena (bytes; zeroed once; counters and words carry the call generation) -------
constexpr size_t kCallWord = 0;    // u32: completed backbone calls
constexpr size_t kStartWord = 128; // u32: CTAs that read the generation, every call
constexpr size_t kSignals = 4096;  // u32 per 128-byte line: [kind][16][kSignalSubs]
constexpr int kSignalSlots = 16;
constexpr int kSignalSubs = 8;
constexpr size_t kLL = size_t(1) << 20;       // u64 [2][kTp sender][kRows][kLLWords]:
                                              // (bf16 pair | (generation + 1) << 32)
constexpr size_t kResidual = size_t(8) << 20; // bf16 [kRows][kHidden]
// kActLL: reserved (sized as 2 kLayers rows of [1792 words of 4 e4m3 bytes | 56 scale words]).
// LL4 words (low 32 bits payload, high 32 bits the call generation), one buffer per use, written
// once per call: the attention o_proj input, [kRows][1024 words of 4 e4m3 bytes] then [kRows][128
// scale words]. LL6 words (48 payload bits, 16-bit tag): the raw qkv rows (bf16 pairs).
constexpr int kActWordsRow = kHidden / 4;                                // 1792
constexpr int kActLLRowWords = kActWordsRow + kHidden / kScaleBlock / 4; // 1848
constexpr int kActLLWords = kRows * kActLLRowWords;
constexpr int kQkvLLRowWords = kQkvRows / 2; // 2304
constexpr int kQkvLLWords = kRows * kQkvLLRowWords;
constexpr int kSwiGroups = kInter / kScaleBlock;       // 80
constexpr int kSwiLLRowWords = kInter / kPairRows * 3; // 960
constexpr int kSwiLLWords = kRows * kSwiLLRowWords;
constexpr size_t kActLL = kResidual + (size_t(128) << 10);
constexpr size_t kQkvLL = kActLL + size_t(2 * kLayers) * kActLLWords * 8;
constexpr size_t kSwiLL = kQkvLL + size_t(kLayers) * kQkvLLWords * 8;
// The attention regions follow each other on MiB boundaries (their sizes grow with kQHeads).
constexpr size_t round_mib(size_t bytes) { return (bytes + (size_t(1) << 20) - 1) >> 20 << 20; }
constexpr size_t kAttnPartial = size_t(12) << 20; // f32 [kMaxChunks][kAttnRows][kHeadDim]
constexpr size_t kAttnStats = kAttnPartial + round_mib(size_t(kMaxChunks) * kAttnRows * kHeadDim *
                                                       4); // f32 [kAttnRows][kMaxChunks][2]
constexpr int kAttnActWords = kRows * (kQSize / 4);
constexpr int kAttnLLWords = kAttnActWords + kRows * (kQSize / kScaleBlock);
constexpr size_t kAttnLL = kAttnStats + round_mib(size_t(kMaxChunks) * kAttnRows * 2 * 4);
constexpr size_t kBackboneEnd = kAttnLL + round_mib(size_t(kLayers) * kAttnLLWords * 8); // 18 MiB
static_assert(kSignals + size_t(kSigKinds) * kSignalSlots * kSignalSubs * 128 <= kLL);
static_assert(kLL + size_t(2) * kTp * kRows * kLLWords * 8 <= kResidual);
static_assert(kResidual + size_t(kRows) * kHidden * 2 <= kActLL);
static_assert(kSwiLL + size_t(kLayers) * kSwiLLWords * 8 <= kAttnPartial);
static_assert(kAttnPartial + size_t(kMaxChunks) * kAttnRows * kHeadDim * 4 <= kAttnStats);
static_assert(kAttnStats + size_t(kMaxChunks) * kAttnRows * 2 * 4 <= kAttnLL);
static_assert(kAttnLL + size_t(kLayers) * kAttnLLWords * 8 <= kBackboneEnd);
// The block keys' scores of every query row, f32 [kAttnRows][8] (keys 0 .. 6, log2 units), written
// by the layer's block items (op_attention.cuh block_item) and read by the combine rows after the
// attention signal; in the stats region's MiB, behind the chunk stats.
constexpr size_t kAttnBlockS = kAttnStats + (size_t(1) << 19);
static_assert(kAttnStats + size_t(kMaxChunks) * kAttnRows * 2 * 4 <= kAttnBlockS &&
                  kAttnBlockS + size_t(kAttnRows) * 8 * 4 <= kAttnLL,
              "block key scores");

// ---------------- commit arena region ----------------
constexpr size_t kCommitBase = kBackboneEnd;
constexpr size_t kCommitCall = kCommitBase;        // u32: completed commit calls
constexpr size_t kCommitStart = kCommitBase + 128; // u32: commit CTAs that read the generation
// Commit kernel hand-overs (draft_commit.cu):
//  - fc outputs, pushed to every rank: u64 [kTp sender][kCommitRows][kFcRows / 2] (bf16 pair |
//    epoch << 32);
//  - fc feature partials: u64 [kFeatures][kCommitRows][kFcRows] (f32 bits | epoch << 32), summed by
//    the unit's feature-0 CTA;
//  - hidden-norm item sums of squares: u64 [kCommitRows * 224] (f32 bits | epoch << 32);
//  - the MXFP8 hidden_norm(h) activation: e4m3 [kCommitRows][kHidden] | ue8m0 [kCommitRows][224];
//  - raw k rows (bf16 [kLayers][kCommitRows][kHeadDim]) for the per-layer k norm + RoPE of the last
//    arriving k unit;
//  - counters (u32 per 128-byte line): the activation (line kFcUnits; lines 0 .. kFcUnits - 1 are
//    not used), then the kLayers k layers.
constexpr size_t kCmFc = kCommitBase + 4096;
constexpr size_t kCmPart = kCmFc + size_t(kTp) * kCommitRows * (kFcRows / 2) * 8;
constexpr size_t kCmSs = kCmPart + size_t(kFeatures) * kCommitRows * kFcRows * 8;
constexpr size_t kCmAct = kCmSs + size_t(kCommitRows) * kMaxSfRow * 8;
constexpr size_t kCmActBytes = size_t(kCommitRows) * kHidden + size_t(kCommitRows) * kMaxSfRow;
constexpr size_t kCmKv = kCmAct + kCmActBytes;
constexpr size_t kCmCount = kCmKv + size_t(kLayers) * kCommitRows * kHeadDim * 2;
constexpr int kFcUnits = kFcRows / kTallRows; // 56
constexpr int kCmCountAct = kFcUnits, kCmCountK = kFcUnits + 1,
              kCmCountLines = kFcUnits + 1 + kLayers;
constexpr size_t kCmEnd = kCmCount + size_t(kCmCountLines) * 128;
constexpr size_t kCommitEnd = kCommitBase + (size_t(4) << 20);
static_assert(kCmAct % 128 == 0 && kCmKv % 128 == 0 && kCmCount % 128 == 0 && kCmEnd <= kCommitEnd,
              "commit arena");

// ---------------- head arena region ----------------
constexpr size_t kHeadBase = kCommitEnd;
// The final-normed rows' BF16 pairs in lm_head B-fragment order (op_tp_norm.cuh head_frag_index),
// u32 [8 warps][kLmStages][8 k-steps][8 tokens][4 tig][2], in a region of kRows x kLLWords u64
// words.
constexpr size_t kHeadFrag = kHeadBase + 4096;
constexpr size_t kHeadCta =
    kHeadFrag +
    size_t(kRows) * kLLWords * 8; // u64 [kRows step][256 CTA][2]: a CTA's best (value, index)
constexpr size_t kHeadRank =
    kHeadCta +
    size_t(kRows) * 256 * 16; // u64 [kRows][kTp]: (value, index | tag) per rank, two words
constexpr size_t kHeadLogits =
    kHeadRank + size_t(kRows) * kTp * 16; // f32 [kRows][kVocabShard]: base logits (bf16-rounded)
// u64 [kRows step][kTp sender * grid + CTA]: every CTA's best markov candidate of a step, pushed to
// every rank (op_head.cuh)
constexpr size_t kHeadSlots = (kHeadLogits + size_t(kRows) * kVocabShard * 4 + 4095) / 4096 * 4096;
constexpr int kHeadSlotStep = kTp * 256; // slot words per step (grid <= 256)
constexpr size_t kHeadEnd = kHeadSlots + size_t(kRows) * kHeadSlotStep * 8;
constexpr size_t kHeadRegionEnd = kHeadBase + (size_t(4) << 20);
static_assert(kHeadEnd <= kHeadRegionEnd && kHeadRegionEnd <= kArenaBytes);

// ---------------- head plan: lm_head stream and markov rows ----------------
// CTA c owns the vocab rows of the 8-row groups [c * kLmGroups / grid, (c + 1) * kLmGroups / grid)
// of this rank's shard for both the lm_head GEMM and the markov steps. lm_head stages: two 8-row
// boxes x 16 K blocks of 128 bytes (32 KB, 128-byte swizzle), 7 stages per unit of 16 rows (the
// CTA's last unit is one box when its group count is odd).
constexpr int kLmGroups = kVocabShard / 8; // 3126
// the smallest grid the per-CTA slots are sized for: 143 (22 groups per CTA, B300: 148 SMs), which
// leaves the shared memory for a 4-stage lm_head ring (kLmRing) next to the CTA's markov_w2 rows
constexpr int kLmMinGrid = 143;
constexpr int kLmMaxGroups = (kLmGroups + kLmMinGrid - 1) / kLmMinGrid; // per CTA: 22
constexpr int kLmMaxRows = kLmMaxGroups * 8;                            // 176
constexpr int kLmPasses = (kLmMaxRows + 31) / 32;         // markov row passes of the eight warps
                                                          // (4 rows each): 6
constexpr int kLmStageBlocks = 16;                        // K blocks per stage
constexpr int kLmStageK = kLmStageBlocks * kKBlock / 2;   // 1024 bf16 values of a row per stage
constexpr int kLmStages = kHidden / kLmStageK;            // 7
constexpr int kLmBoxBytes = 8 * kLmStageBlocks * kKBlock; // 16384
constexpr int kLmSlotBytes = 2 * kLmBoxBytes;             // 32768
static_assert(kVocabShard % 8 == 0 && kHidden % kLmStageK == 0 && kLmStageBlocks == 2 * 8,
              "two K blocks per consumer warp");

// ---------------- distributed TP sum / norm hand-over ----------------
// Item = (token row, 32-column group); every CTA owns a contiguous item range (op_tp_norm.cuh
// norm_dist). Per stage: an item's sum of squares (tagged word), the CTA arrivals of the published
// activation (counter), the activation (e4m3 rows | ue8m0 codes).
constexpr int kNormGroups = kHidden / kScaleBlock;     // 224
constexpr int kNormItems = kRows * kNormGroups;        // 1568
constexpr int kNormItemsPerCta = kConsumerThreads / 8; // 32: eight threads per item (norm_dist)
constexpr int kNormCtas =
    (kNormItems + kNormItemsPerCta - 1) / kNormItemsPerCta; // 49: the CTAs with norm items
// The norm items of every stage of the layer kernels and the HEAD sit on CTAs 0 .. kNormCtas - 1
// (op_tp_norm.cuh norm_dist). The weight-stream warp of a CTA without norm items starts at kernel
// entry, right after the barrier init, before the generation read (draft_layers.cu kernel_entry):
// such a CTA has no latency-critical first loads for the issue gate to protect, so neither side of
// the gate is used; CTAs with norm items keep the issue gate.
__host__ __device__ constexpr bool has_norm_items(int cta) {
  return cta * kNormItemsPerCta < kNormItems;
}
constexpr size_t kDistBase = kHeadRegionEnd + (size_t(1) << 20); // 27 MiB
constexpr size_t kDistCount = kDistBase;                         // u32 per 128-byte line [kSums]
constexpr size_t kDistSs = kDistBase + 4096; // u64 [kSums][kNormItems]: f32 bits | epoch << 32
constexpr size_t kDistAct = kDistSs + size_t(kSums) * kNormItems * 8; // per stage < 2 kLayers
constexpr size_t kDistActBytes =
    size_t(kRows) * kHidden + kNormItems; // e4m3 [kRows][kHidden] | ue8m0 [kRows][224]
constexpr size_t kDistEnd = kDistAct + size_t(2 * kLayers) * kDistActBytes;
static_assert(kSums * 128 <= 4096 && kDistActBytes % 16 == 0 && kDistAct % 16 == 0 &&
              kDistEnd <= kArenaBytes);
// The SwiGLU rows of layer l (the down GEMM's input before its MXFP8 quantization): bf16
// [kRows][kInter], plain stores of the gate_up epilogues (in the kSwiLL region), published by one
// release arrival per CTA on counter line kSwiCountLine + l of the kDistCount region; the down
// prologue acquires the full count and bulk-copies the rows.
constexpr size_t kSwiPlain = kSwiLL;
constexpr size_t kSwiPlainBytes = size_t(kRows) * kInter * 2;
constexpr int kSwiCountLine = 16;
static_assert(kSwiPlain % 16 == 0 && kSwiPlainBytes % 16 == 0 && (kInter * 2) % 16 == 0 &&
                  kSwiPlain + size_t(kLayers) * kSwiPlainBytes <= kAttnPartial &&
                  (kSwiCountLine + kLayers) * 128 <= 4096 && kSwiCountLine >= kSums,
              "plain SwiGLU rows and counters");
// TP sums in one shot: the o_proj / down epilogues push a unit's bf16 pairs to every rank (the kLL
// buffers, sender-indexed); a norm item (row, 32-column group) adds the kTp senders in rank order
// itself (op_tp_norm.cuh norm_dist). The items' sums of squares of a stage are exchanged between
// the item CTAs of a rank as tagged words (tag = generation + 1).
constexpr size_t kItemSs = size_t(7876) << 10; // u64 [kRows][kNormGroups]: item sums of squares
static_assert(kLL + size_t(2) * kTp * kRows * kLLWords * 8 <= kItemSs &&
                  kItemSs + size_t(kRows) * kNormGroups * 8 <= kResidual,
              "item sums of squares between the TP words and the residual");

// ---------------- shared memory (backbone) ----------------
constexpr int kSmemRing = 0; // [kRing][kSlotBytes], 1024-byte aligned (128-byte swizzle)
constexpr int kSmemUnion = kSmemRing + kRing * kSlotBytes;
// op_attention slice.
constexpr int kARow = kHeadDim + 8; // attention row (bf16 elements)
constexpr int kSmemQ = kSmemUnion;
constexpr int kSmemK = kSmemQ + kItemTiles * 16 * kARow * 2;
constexpr int kSmemV = kSmemK + kChunk * kARow * 2;
constexpr int kSmemFresh = kSmemV + kChunk * kARow * 2; // bf16 [2][kRows][kHeadDim]: block K | V
// The chunk's softmax numerators (bf16 [kItemTiles][16][kPRow], the PV A operand) and the warps'
// per-row max / sum partials (f32 [2][kItemTiles][4 key quarters][16]).
constexpr int kPRow = kChunk + 8;
constexpr int kSmemP = kSmemFresh + 2 * kRows * kHeadDim * 2;
constexpr int kSmemPStat = kSmemP + kItemTiles * 16 * kPRow * 2;
constexpr int kSmemAttnEnd = kSmemPStat + 2 * kItemTiles * 4 * 16 * 4;
// op_tp_norm slice: e4m3 [kHidden] then ue8m0 [kHidden / 32] of the row, the bf16 norm weight and
// residual rows.
constexpr int kSmemNormRow = kSmemUnion;
constexpr int kSmemNormW = kSmemNormRow + 8192;
constexpr int kSmemNormRes = kSmemNormW + kHidden * 2;
constexpr int kSmemNormEnd = kSmemNormRes + kHidden * 2;
// op_gemm slice: activation rows (bytes; 16 mod 128; a row also stages the BF16 SwiGLU row behind
// its e4m3 codes, see load_swiglu_ll), the warp reductions, the decoded activation scales.
constexpr int kActRowData = kHidden > 3 * kInter ? kHidden : 3 * kInter; // 7680
constexpr int kActRow = (kActRowData + 127) / 128 * 128 + 16;            // 7696
constexpr int kSmemAct = kSmemUnion; // [kRows + 1][kActRow]; row kRows: zeros (padding token 7)
constexpr int kSmemRed =
    (kSmemAct + (kRows + 1) * kActRow + 127) / 128 * 128; // f32 [2][8 warps][32][4]
constexpr int kXfStride = kMaxSfRow + 2;
constexpr int kSmemXf = kSmemRed + 2 * kConsumerWarps * 32 * 4 * 4; // float2 [4 tig][kXfStride]
constexpr int kSmemActEnd = kSmemXf + 4 * kXfStride * 8;
// op_combine slice: f32 [4 chunk groups][kHeadDim], then (bytes 4096 .. 11775 of the slice are not
// used) the block keys' scores (f32 [0, 7), log2 units) and softmax numerators (f32 [8, 15)).
constexpr int kSmemCombAcc = kSmemUnion;
constexpr int kSmemCombS = kSmemCombAcc + 4 * kHeadDim * 4 + 7680;
constexpr int kSmemCombEnd = kSmemCombS + 16 * 4;
constexpr int kMax2(int a, int b) { return a > b ? a : b; }
static_assert(kSlotBytes % 1024 == 0 && kSlotW % 1024 == 0);
static_assert(kSmemK % 16 == 0 && kSmemV % 16 == 0 && kSmemFresh % 16 == 0 && kSmemRed % 128 == 0 &&
              kSmemXf % 128 == 0);
static_assert(kSmemP % 16 == 0 && kSmemPStat % 16 == 0 && (kPRow * 2) % 16 == 0,
              "attention P / stats slices");

constexpr int kRingMax = 6; // barrier slots in SmemMisc
                            // (a kernel's plan may use a deeper ring than kRing)
struct SmemMisc {
  unsigned long long full[kRingMax];  // stage landed (TMA transaction bytes)
  unsigned long long empty[kRingMax]; // stage released by the eight consumer warps
  unsigned long long go; // the latency-critical inputs are on their way: start the weight stream
  unsigned long long actbar;   // the GEMM activation's bulk copies landed
                               // (one phase per staged activation)
  unsigned long long attnfree; // ATTN plan: the attention slice over the ring's last slot is
                               // released (kPlanAttn)
  unsigned long long entry;    // the generation and the step inputs are in SmemMisc
                               // (kernel_entry, commit_publish_entry)
  int64_t positions[kRows];
  int64_t input_ids[kRows];
  uint32_t epoch;
  uint32_t bb_epoch; // commit kernel (commit_embed_norm): the backbone's generation of the step
  int kv_len;
  float red[kConsumerWarps];
  float ssred[2][kConsumerWarps]; // norm_dist: warp sums of the two rows' item partials
  float comb_l;
  float comb_stat[kMaxChunks][2];
  float comb_w[kMaxChunks];
  alignas(16) uint16_t qkraw[2][kHeadDim]; // the layer's raw q / k norm weights
                                           // (BF16; 1 + w is formed at use)
  alignas(16) float cs[kRows][kRotaryDim]; // the block rows' cos | sin
};
static_assert(offsetof(SmemMisc, cs) % 16 == 0 && offsetof(SmemMisc, qkraw) % 16 == 0,
              "vector-accessed SmemMisc rows");

// Per-kernel shared-memory plans. A kernel's OPs address their slices as Ctx::smem + kSmem<slice>;
// a plan with a deeper ring than kRing shifts that base by the extra stages. GEMM plan (the commit
// kernel): `ring` stages + the act / norm slices only, SmemMisc without its attention tail (qkraw,
// cs: written and read by the attention OPs only).
struct SmemPlan {
  int ring, shift, misc, bytes;
};
constexpr int align128(int x) { return (x + 127) / 128 * 128; }
constexpr int kGemmUnionBytes = kMax2(kSmemActEnd, kSmemNormEnd) - kSmemUnion;
constexpr SmemPlan gemm_plan(int ring) {
  return {ring, (ring - kRing) * kSlotBytes, align128(ring * kSlotBytes + kGemmUnionBytes),
          align128(ring * kSlotBytes + kGemmUnionBytes) + int(offsetof(SmemMisc, qkraw)) + 1024};
}
// ATTN plan (the layer kernel, both phases): kRing + 1 weight stages. The ring's last slot
// (kAttnSlot) is also the start of the attention slice: the attention OPs address their slices from
// the unshifted base (Ctx::asmem, slice kSmemQ = kAttnSlot * kSlotBytes), the other OP slices from
// the base shifted by one slot (Ctx::smem: their union follows the 4-stage ring). The slot holds
// qkv stages, then the attention slice (after the CTA's last qkv stage left it), then o_proj
// stages: the weight stream issues the slot's first o_proj stage only after the attention phase
// released the slice (SmemMisc::attnfree, op_weight_producer.cuh).
constexpr int kAttnRing = kRing + 1;
constexpr int kAttnSlot = kAttnRing - 1;
static_assert(kSmemQ == kAttnSlot * kSlotBytes && kSlotBytes % 1024 == 0,
              "the attention slice starts at the ring's last slot");
constexpr int kAttnPlanMisc = align128(
    kMax2(kSmemAttnEnd, kMax2(kMax2(kSmemActEnd, kSmemCombEnd), kSmemNormEnd) + kSlotBytes));
constexpr SmemPlan kPlanAttn{kAttnRing, kSlotBytes, kAttnPlanMisc,
                             kAttnPlanMisc + int(sizeof(SmemMisc)) + 1024};
static_assert(kPlanAttn.ring <= kRingMax && kPlanAttn.bytes <= 232448, "ATTN plan");

// HEAD plan: the 4-stage lm_head ring, the CTA's markov_w2 rows (bf16 [rows][256]), the lm_head
// reduction buffer (one: a barrier after each unit's epilogue, so that the 4-stage ring fits), the
// CTA's base logits (BF16 [kRows][kLmMaxRows]), the markov_w1 row of the step, SmemMisc without its
// attention tail.
constexpr int kHeadSmemFixed = kLmMaxRows * kMarkovRank * 2 + kConsumerWarps * 32 * 4 * 4 +
                               kRows * kLmMaxRows * 2 + kMarkovRank * 2 + kLmMaxRows * 4;
constexpr int head_plan_bytes(int ring) {
  return align128(ring * kLmSlotBytes + kHeadSmemFixed) + int(offsetof(SmemMisc, qkraw)) + 1024;
}
constexpr int kHeadStaticSmem = 1024; // head_kernel's static shared memory (ptxas)
constexpr int kLmRing = 4;
constexpr int kHeadSmemRing = 0;
constexpr int kHeadSmemW2 = kHeadSmemRing + kLmRing * kLmSlotBytes;
constexpr int kHeadSmemRed = kHeadSmemW2 + kLmMaxRows * kMarkovRank * 2;
constexpr int kHeadSmemLogit = kHeadSmemRed + kConsumerWarps * 32 * 4 * 4;
constexpr int kHeadSmemW1 = kHeadSmemLogit + kRows * kLmMaxRows * 2;
constexpr int kHeadSmemBias0 =
    kHeadSmemW1 + kMarkovRank * 2; // f32 [kLmMaxRows]: step 0's BF16 bias (prev = anchor)
constexpr int kHeadSmemMisc = align128(kHeadSmemBias0 + kLmMaxRows * 4);
constexpr SmemPlan kPlanHead{kLmRing, 0, kHeadSmemMisc,
                             kHeadSmemMisc + int(offsetof(SmemMisc, qkraw)) + 1024};
static_assert(kPlanHead.bytes == head_plan_bytes(kLmRing), "HEAD plan bytes");
static_assert(kLmRing <= kRingMax && kPlanHead.bytes + kHeadStaticSmem <= 232448 &&
                  kHeadSmemW2 % 1024 == 0 && kHeadSmemRed % 128 == 0 && kHeadSmemW1 % 16 == 0 &&
                  kHeadSmemBias0 % 4 == 0,
              "HEAD plan");

// Weight tensor maps: kMapsPerGemm slots per GEMM and layer (0: full 2048-byte stages, 1: the K
// tail stage); lm: the lm_head shard as (128 bytes, kVocabShard rows, 112 K blocks), boxes of 8
// rows x kLmStageBlocks blocks.
constexpr int kMapsPerGemm = 2;
struct WeightMaps {
  CUtensorMap map[kLayers][kGemms][kMapsPerGemm];
  CUtensorMap lm;
  CUtensorMap fc; // this rank's fc rows (128 bytes, kFcRows rows, kAuxK * 2 / 128 K blocks), boxes
                  // of 8 rows x kLmStageBlocks blocks
};
struct PlanState {
  int grid;                                   // one CTA per SM
  uint8_t maps_raw[sizeof(WeightMaps) + 128]; // the maps, 128-byte aligned inside
};
static_assert(sizeof(PlanState) <= kPlanStateBytes, "plan state");

// GEMM shapes (the weights' K and output rows).
__host__ __device__ constexpr int gemm_k(int g) {
  return g == kGemmO ? kQSize : g == kGemmDown ? kInter : kHidden;
}
__host__ __device__ constexpr int gemm_n(int g) {
  return g == kGemmQkv ? kQkvRows : g == kGemmGateUp ? kGateUpRows : kHidden;
}
// K stages of a GEMM: kFull stages of 2048 bytes, then one tail stage of kTail bytes (7168 = 3 x
// 2048 + 1024; kQSize; kInter).
__host__ __device__ constexpr int gemm_full_stages(int g) { return gemm_k(g) / kStageRow; }
__host__ __device__ constexpr int gemm_tail_bytes(int g) { return gemm_k(g) % kStageRow; }
__host__ __device__ constexpr int gemm_stage_count(int g) {
  return gemm_full_stages(g) + (gemm_tail_bytes(g) ? 1 : 0);
}
static_assert(gemm_tail_bytes(kGemmQkv) % (kConsumerWarps * kScaleBlock) == 0 &&
                  gemm_tail_bytes(kGemmDown) % (kConsumerWarps * kScaleBlock) == 0,
              "every warp takes whole groups of the tail");

// CTA roles of the OPs.
__host__ __device__ constexpr int first_gemm_unit(int cta, int grid) { return grid - 1 - cta; }
__host__ __device__ constexpr bool in_last_wave(int cta, int grid, int units) {
  return first_gemm_unit(cta, grid) < units &&
         (units - 1 - first_gemm_unit(cta, grid)) / grid == (units - 1) / grid;
}
__host__ __device__ constexpr int first_attention_item(int cta) { return cta; }
__host__ __device__ constexpr int item_chunk(int item) { return item / kHeadGroups; }
__host__ __device__ constexpr int item_group(int item) { return item % kHeadGroups; }
// The attention items of a layer at kv_len (the block's keys included): kHeadGroups x the chunks of
// the window's context keys.
__host__ __device__ constexpr int attention_items(int kv_len) {
  return kHeadGroups * (((kv_len < kWindow ? kv_len : kWindow) - kRows + kChunk - 1) / kChunk);
}
// combine rows on the CTAs right after the layer's attention items (items on CTAs 0 .. items - 1):
// a short context's few items leave their CTAs free of combine rows, a full window's 128 items put
// them after the 128 item CTAs.
__host__ __device__ constexpr int first_combine_row(int cta, int grid, int kv_len) {
  return (cta + grid - attention_items(kv_len) % grid) % grid;
}
// down's units go to the CTAs in index order from the first CTA without norm items (unit u on CTA
// (u + kNormCtas) % grid), so its last-wave units (448 = 3 x 148 + 4) land on CTAs kNormCtas ..
// kNormCtas + 3 (49 .. 52): they run two gate_up units (gate_up's third wave sits on CTAs >= grid -
// 24) and, having no norm items, start their weight ring at entry, so down's first units are in
// their ring when the SwiGLU rows land (CTAs 0 .. 48 open their ring only after their norm items).
// o_proj's units start at the first CTA after the combine rows (unit u on CTA (u + base) % grid,
// base = (items + kAttnRows) % grid: the CTA right after the last combine row's), so its last-wave
// units (448 = 3 x 148 + 4) land on CTAs without a combine row -- those start o_proj first (their
// LL4 poll runs while the combine rows are computed; a combine CTA first finishes its row, then
// reads the 8064 LL4 words). The weight stream (StageIter) and the consumers (gemm_prologue /
// gemm_phase) take the same function with the step's kv_len. The other GEMMs keep the reverse
// order. (prepare_plan: grid >= kLmMinGrid > items + kAttnRows - grid, so one subtraction reduces
// the base.)
__host__ __device__ constexpr int o_first_unit(int cta, int grid, int kv_len) {
  int base = attention_items(kv_len) + kAttnRows; // the CTA after the last combine row's:
                                                  // (items + kAttnRows) mod grid
  while (base >= grid)
    base -= grid;
  int const f = cta - base;
  return f < 0 ? f + grid : f;
}
// o_first: o_first_unit of the CTA at the step's kv_len (computed once per kernel by the weight
// stream and by gemm_phase) The device-resident step's ATTN(0): it has no norm stage (the commit
// ran it), and its last-dispatched CTAs land on the SMs of the commit's slowest CTAs (two k / v
// units). qkv's units then run in CTA order (unit u on CTA u % grid), so the CTAs with a single qkv
// unit (288 = 2 x 148 - 8) are the last-dispatched ones (140 .. 147) instead of CTAs 0 .. 7 (which
// in the layers with a norm stage are norm-item CTAs, whose weight stream starts after their items:
// they keep the reverse order there).
__host__ __device__ constexpr bool qkv_forward(int layer, int loop) {
  return layer == 0 && loop == 1;
}
__host__ __device__ constexpr int gemm_first_unit(int g, int cta, int grid, int o_first) {
  return g == kGemmDown ? (cta >= kNormCtas ? cta - kNormCtas : cta + grid - kNormCtas)
         : g == kGemmO  ? o_first
                        : first_gemm_unit(cta, grid);
}

} // namespace
} // namespace dspark_draft
