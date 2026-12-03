#pragma once

// Launch geometry, GEMM schedule, arena / scratch layout and shared-memory layout of the batched
// draft kernels, shared by every OP: no OP chooses its own offsets.

#include "common/draft_args.h"
#include <cstddef>
#include <cuda.h>
#include <cudaTypedefs.h>

namespace dspark_draft {
namespace {

constexpr int kConsumerWarps = 8;
constexpr int kConsumerThreads = kConsumerWarps * 32;
constexpr int kStreamWarp = kConsumerWarps;    // the weight-stream warp (A operands by bulk copy)
constexpr int kIssueWarp = kConsumerWarps + 1; // the MMA-issuing warp
constexpr int kStreamBWarp =
    kConsumerWarps +
    2; // the activation-stream warp (B operands by bulk copy, scale copies into tensor memory)
constexpr int kThreads = kConsumerThreads + 96; // + the three single-thread worker warps
constexpr int kTileRows = 128; // weight rows of a GEMM tile (M of the tensor-core MMA)
constexpr int kSw64 =
    64; // row bytes of the 64-byte-swizzled regions (attention operands, markov operands)
constexpr int kTokenBox = 64; // activation rows of one B-slot granule
constexpr int kMaxGrid = 160,
              kMinGrid = 120; // the schedule tables are sized for grids in this range (B300: 148)
constexpr int kMaxRing = 16;  // weight (A) ring slots; also the period of the stage `done` barriers
constexpr int kMaxSfBanks = 16; // scale-factor banks in tensor memory
constexpr unsigned long long kWaitTimeoutNs = 10ull * 1000 * 1000 * 1000;
constexpr float kSoftmaxScaleLog2 = 0.0625f * 1.4426950408889634f; // 256^-1/2 log2(e)
constexpr float kNegInf = -__builtin_huge_valf();

// ---------------- GEMMs ----------------
// kGemmQkv .. kGemmDown: the layer GEMMs (MXFP8, one per layer); kGemmLm: lm_head (bf16); kGemmFc:
// the commit's fc (bf16); kGemmKv: the commit's k / v projections of the five layers (MXFP8, the k
// | v rows of every layer's qkv weight).
enum : int {
  kGemmQkv = 0,
  kGemmO = 1,
  kGemmGateUp = 2,
  kGemmDown = 3,
  kGemmLm = 4,
  kGemmFc = 5,
  kGemmKv = 6,
  kGemmKinds = 7
};
__host__ __device__ constexpr bool gemm_bf16(int g) { return g == kGemmLm || g == kGemmFc; }
// K bytes of a weight row.
__host__ __device__ constexpr int gemm_k_bytes(int g) {
  return g == kGemmO      ? kQSize
         : g == kGemmDown ? kInter
         : g == kGemmLm   ? kHidden * 2
         : g == kGemmFc   ? kAuxK * 2
                          : kHidden;
}
__host__ __device__ constexpr int gemm_stages(int g) {
  return gemm_k_bytes(g) / kStageK;
} // 56 / 32 / 56 / 20 / 112 / 560 / 56
// Output rows (N of the weight) and tiles of kTileRows (the last lm_head tile holds 48 rows).
__host__ __device__ constexpr int gemm_n(int g) {
  return g == kGemmQkv      ? kQkvRows
         : g == kGemmGateUp ? kGateUpRows
         : g == kGemmLm     ? kVocabShard
         : g == kGemmFc     ? kFcRows
         : g == kGemmKv     ? kLayers * 2 * kHeadDim
                            : kHidden;
}
__host__ __device__ constexpr int gemm_tiles(int g) {
  return (gemm_n(g) + kTileRows - 1) / kTileRows;
} // 36 56 40 56 196 7 20
__host__ __device__ constexpr int gemm_tokens_cap(int g) {
  return g == kGemmFc || g == kGemmKv ? kCommitRowsCap : kRowsCap;
}
__host__ __device__ constexpr int gemm_total_stages(int g) {
  return gemm_tiles(g) * gemm_stages(g);
}
static_assert(gemm_k_bytes(kGemmQkv) % kStageK == 0 && gemm_k_bytes(kGemmO) % kStageK == 0 &&
                  gemm_k_bytes(kGemmDown) % kStageK == 0 && gemm_k_bytes(kGemmLm) % kStageK == 0 &&
                  gemm_k_bytes(kGemmFc) % kStageK == 0,
              "whole stages");
static_assert(kQkvRows % kTileRows == 0 && kHidden % kTileRows == 0 &&
                  kGateUpRows % kTileRows == 0 && kFcRows % kTileRows == 0 &&
                  kInter % (kTileRows / 2) == 0 && kQSize % kTileRows == 0 &&
                  kHeadDim % kTileRows == 0,
              "whole tiles (gate_up: 64 gate + 64 up rows)");
// The commit's k / v tiles: tile i = layer i / 4, qkv tile (kQSize / kTileRows) + i % 4 (k: 0-1, v:
// 2-3).
constexpr int kKvTilesPerLayer = 2 * kHeadDim / kTileRows; // 4
constexpr int kQkvKTile = kQSize / kTileRows; // 32: the first k tile of a layer's qkv weight

// Stream-K schedule of a GEMM over `ctas` CTAs: CTA c takes the linear stages [start(c), start(c +
// 1)) of the (tile, stage) sequence; a tile's partials are summed in CTA order (= K order) by its
// contributors. (32-bit unsigned arithmetic: every product is at most the largest GEMM's stage
// count (lm_head) x kMaxGrid, far below 2^32, so the quotients are those of the 64-bit expressions;
// no 64-bit division on the per-segment paths)
static_assert(uint64_t(gemm_total_stages(kGemmLm) + 1) * kMaxGrid < (uint64_t(1) << 32) &&
                  gemm_total_stages(kGemmLm) >= gemm_total_stages(kGemmFc) &&
                  gemm_total_stages(kGemmLm) >= gemm_total_stages(kGemmQkv) &&
                  gemm_total_stages(kGemmLm) >= gemm_total_stages(kGemmGateUp) &&
                  gemm_total_stages(kGemmLm) >= gemm_total_stages(kGemmO) &&
                  gemm_total_stages(kGemmLm) >= gemm_total_stages(kGemmDown) &&
                  gemm_total_stages(kGemmLm) >= gemm_total_stages(kGemmKv),
              "the schedule products fit 32 bits");
__host__ __device__ constexpr int sk_start(int g, int c, int ctas) {
  return int(uint32_t(c) * uint32_t(gemm_total_stages(g)) / uint32_t(ctas));
}
// The CTA whose range holds linear stage s.
__host__ __device__ constexpr int sk_cta_of(int g, int s, int ctas) {
  return int((uint32_t(s + 1) * uint32_t(ctas) - 1u) / uint32_t(gemm_total_stages(g)));
}
__host__ __device__ constexpr int sk_first_cta(int g, int tile, int ctas) {
  return sk_cta_of(g, tile * gemm_stages(g), ctas);
}
__host__ __device__ constexpr int sk_last_cta(int g, int tile, int ctas) {
  return sk_cta_of(g, (tile + 1) * gemm_stages(g) - 1, ctas);
}
__host__ __device__ constexpr int sk_contributors(int g, int tile, int ctas) {
  return sk_last_cta(g, tile, ctas) - sk_first_cta(g, tile, ctas) + 1;
}
// Upper bound of the contributors of a tile for grids in [kMinGrid, kMaxGrid] (every CTA's range
// has at least floor(total / kMaxGrid) stages).
__host__ __device__ constexpr int sk_max_contributors(int g) {
  return (gemm_stages(g) + gemm_total_stages(g) / kMaxGrid - 1) /
             (gemm_total_stages(g) / kMaxGrid) +
         1;
}
static_assert(gemm_total_stages(kGemmDown) / kMaxGrid >= 1 &&
                  gemm_total_stages(kGemmKv) / kMaxGrid >= 1,
              "every CTA gets a stage");
// Partial sums of a GEMM: f32 [tile][contributor][kTileRows][tokens cap] in the local scratch.
__host__ __device__ constexpr size_t gemm_partial_bytes(int g) {
  return size_t(kTileRows) * gemm_tokens_cap(g) * 4;
}
__host__ __device__ constexpr size_t gemm_partials_bytes(int g) {
  return size_t(gemm_tiles(g)) * sk_max_contributors(g) * gemm_partial_bytes(g);
}

// ---------------- arena (IPC memory, bytes; zeroed once; counters carry the call generation)
// ----------------
constexpr size_t kCallWord = 0;      // u32: completed backbone calls
constexpr size_t kStartWord = 128;   // u32: CTAs that read the generation, every call
constexpr size_t kCommitCall = 256;  // u32: completed commit calls
constexpr size_t kCommitStart = 384; // u32: commit CTAs that read the generation
// Counters, one u32 per 128-byte line (cumulative release arrivals; a consumer waits for generation
// x arrivals per call).
constexpr size_t kCounters = 4096;
constexpr int kSumStages = 2 * kLayers + 1; // norm stages 0 (embedding) .. 10 (final)
constexpr int kCntAct =
    0; // + stage: the stage's activation (e4m3 rows, or the final bf16 rows) landed
constexpr int kCntRs =
    kCntAct + kSumStages + 1; // (unused lines: the reduce-scatter travels as tagged records)
constexpr int kCntQkv = kCntRs + kSumStages + 1; // + layer: the layer's raw qkv rows landed
constexpr int kCntAttnAct =
    kCntQkv + kLayers; // + layer: the attention output (o_proj input) landed
constexpr int kCntSwi = kCntAttnAct + kLayers; // + layer: the SwiGLU rows (down input) landed
constexpr int kCntLogits = kCntSwi + kLayers;  // the lm_head logits landed
constexpr int kCntFc = kCntLogits + 1;      // the commit's fc outputs landed (this rank's columns)
constexpr int kCntHidden = kCntFc + 1;      // the commit's hidden-norm activation landed
constexpr int kCntKraw = kCntHidden + 1;    // + layer: the commit's raw k rows of the layer landed
constexpr int kCntAux = kCntKraw + kLayers; // the commit's aux rows unpacked into stage blocks
constexpr int kCntQprep =
    kCntAux + 1; // + layer: the layer's normed q images and block k rows landed
constexpr int kCntLlDone =
    kCntQprep +
    kLayers; // + stage: every CTA of the rank finished the MMAs of the stage's o / down pass
constexpr int kCntLines = kCntLlDone + kSumStages;
static_assert(kCounters + size_t(kCntLines) * 128 <= 16384, "counter lines");
// Owner tokens spread over the CTAs (warp w of CTA c: token c + w x grid, at most 8 per CTA). Every
// CTA arrives on every rank's activation counter (the counters are monotonic over calls of varying
// token counts): kTp x grid per call.
__host__ __device__ constexpr int owner_items(int tokens, int grid) {
  return tokens < grid ? tokens : grid;
}
__host__ __device__ constexpr uint32_t owner_arrivals(int grid) {
  return uint32_t(kTp) * uint32_t(grid);
}
static_assert(kCommitRowsCap <= 8 * kMinGrid, "at most eight owner tokens per CTA");
// Owner sums of squares, tagged u64 (f32 bits | generation << 32): [stage][token][rank] (the
// stage's TP sum, or the commit).
constexpr size_t kSsWords = 16384;
constexpr size_t kSsStageBytes =
    size_t(kRowsCap) * kTp * 8; // 28 KiB (commit: 8 x 64 = 512 tokens use two stage slots)
constexpr int kSsCommitStage = kSumStages; // + 1: the commit's hidden norm
constexpr size_t kSsEnd = kSsWords + size_t(kSumStages + 2) * kSsStageBytes;
// Attention items done: tagged u32 [kBatchCap][kAttnItemsStride] (generation), per layer: a
// request's item words in a 128-byte line of their own (the items' releases and the combine's polls
// of one request do not share a line with another request's).
constexpr int kAttnItemsStride = 32;
constexpr int kAttnItemKeys = 256;                  // keys of one attention item
constexpr int kAttnItems = kWindow / kAttnItemKeys; // 8 per request
constexpr size_t kAttnDone = (kSsEnd + 4095) / 4096 * 4096;
constexpr size_t kAttnDoneEnd = kAttnDone + size_t(kLayers) * kBatchCap * kAttnItemsStride * 4;
// Markov rank words: tagged u64 [step][request][rank] (every rank's best of the step), pushed to
// every rank.
constexpr size_t kMarkovRankWords = (kAttnDoneEnd + 4095) / 4096 * 4096;
constexpr int kMarkovRankStride =
    16; // u64 words per (step, request): its eight rank words in a 128-byte line of their own
constexpr size_t kMarkovRankEnd =
    kMarkovRankWords + size_t(kRows) * kBatchCap * kMarkovRankStride * 8;
// Activation buffers (the B operands of the GEMMs) are stage blocks like the weights: [K / 128
// stages][4 scale atoms][tokens cap rows x 128 B in 128-byte-swizzled order]; two bulk copies bring
// a stage's atoms and rows into the ring. The norm stages alternate between two buffers (parity of
// the stage).
constexpr int kActSfAtoms = 4;                          // 512 tokens
constexpr int kActSfBytes = kActSfAtoms * kSfAtomBytes; // 2048
__host__ __device__ constexpr int act_block_bytes(int cap) { return kActSfBytes + cap * kStageK; }
__host__ __device__ constexpr size_t act_bytes(int k, int cap) {
  return size_t(k / kStageK) * act_block_bytes(cap);
}
// Byte `off` of token `token`'s row (K index in bytes) inside an activation buffer of token
// capacity `cap`.
__host__ __device__ constexpr size_t act_data_off(int cap, int token, int off) {
  return size_t(off / kStageK) * act_block_bytes(cap) + kActSfBytes +
         swz128_off(token, (off % kStageK) >> 4) + uint32_t(off & 15);
}
// The scale byte of (token, 32-value group grp): stage grp / 4, atom token / 128.
__host__ __device__ constexpr size_t act_sf_off(int cap, int token, int grp) {
  return size_t(grp >> 2) * act_block_bytes(cap) + size_t(token >> 7) * kSfAtomBytes +
         sf_atom_off(token, grp & 3);
}
constexpr size_t kActDist = (kMarkovRankEnd + 4095) / 4096 * 4096;
constexpr size_t kActDistBytes = (act_bytes(kHidden, kRowsCap) + 4095) / 4096 * 4096;
constexpr size_t kActAttn = kActDist + 2 * kActDistBytes; // the attention output [448][4096]
constexpr size_t kActAttnBytes = (act_bytes(kQSize, kRowsCap) + 4095) / 4096 * 4096;
constexpr size_t kActSwi = kActAttn + kActAttnBytes; // the SwiGLU rows [448][2560]
constexpr size_t kActSwiBytes = (act_bytes(kInter, kRowsCap) + 4095) / 4096 * 4096;
constexpr size_t kActHidden = kActSwi + kActSwiBytes; // the commit's hidden-norm rows [512][7168]
constexpr size_t kActHiddenBytes = (act_bytes(kHidden, kCommitRowsCap) + 4095) / 4096 * 4096;
// The final-normed rows as bf16 stage blocks (lm_head's B operand: 112 stages of 64 values).
constexpr size_t kOutBlocks = kActHidden + kActHiddenBytes;
constexpr size_t kOutBlocksBytes = (act_bytes(kHidden * 2, kRowsCap) + 4095) / 4096 * 4096;
// The final-normed rows, bf16 [kRowsCap][kHidden] row-major (the host reads them as `hidden`; the
// head kernel unpacks the blocks).
constexpr size_t kOut = kOutBlocks + kOutBlocksBytes;
constexpr size_t kOutBytes = size_t(kRowsCap) * kHidden * 2;
constexpr int kOwnCols = kHidden / kTp;            // 896
constexpr int kOwnTiles = kOwnCols / kTileRows;    // 7
constexpr int kOwnGroups = kOwnCols / kScaleBlock; // 28
// Tagged records: u64 words, each written by one 8-byte store (or one 16-byte store of two words)
// and read by one 8-byte load (or one 16-byte load of two words): every word is single-copy atomic,
// so a reader sees a word's tag and payload of the same write. Each kind of record has a region of
// its own, so a record is only ever compared with tags of its own kind and never with other data:
//   TP records (kLlRecords) and reduce-scatter records (kRsRecords) of the layer stages are packed
//     word quads (sync.cuh: fifteen bf16 per four 8-byte words, a 4-bit tag in the top bits of each
//     word; calls of fewer than kQuadMinTokens rows: seven bf16 per 16-byte pair, the same tag
//     bits) whose tag is the stage (1 .. 10) alone (pack_tag); no tag is 0, the zeroed arena's
//     value. No stale word can carry a reader's tag, whatever the call count (structural: the tag
//     holds no call bits): every call that uses a record word writes it at every stage 1 .. 10 in
//     stage order (the word's token is below the call's token count, and the stage's owners /
//     senders write every such word), and the thread that polls the word at stage s is the one that
//     polled it at stage s - 1 (fixed thread mapping of a token's columns) or, at stage 1, causally
//     after the stage-10 poll of the last call that used the word (or the word is still zero). By
//     coherence the polled value is therefore the write of stage s - 1 of this call, or of stage 10
//     of an earlier call, or zero -- never a tag with stage bits s -- until the stage-s write
//     itself lands.
//   Commit records (kCmtRecords: tag << 32 | two bf16) carry the commit generation (the commit call
//     count, full 32 bits).
// A slot is rewritten (by a later stage or call) only with another stage's tag or a later call's,
// so a word read with the expected tag is this TP sum's (or this commit's) value; an older word is
// never accepted. Why a layer reader never takes a stale word -- structurally, not by the 2^12
// distance of the call bits: every call writes all ten stages, in stage order, into the same words
// of a slot (a stage's writers write the words of every token of the call, the words its readers
// poll; the token count, hence the reduce-scatter row stride, is the same for every stage of a
// call). So the word a stage-s reader of a call polls holds, until the call's stage-s write
// replaces it, either that call's stage s - 1 write (s > 1: the same reader thread read it at stage
// s - 1, and no stage-(s + 1) write precedes its stage-s read: those writers' inputs need the
// stage-s owner sums), or for s = 1 the stage-10 write of the last call that wrote the word (every
// call ends a word's writes with stage 10), or the zeroed arena's 0. Each of those carries other
// stage bits than s, so the stage bits alone exclude every stale word; the call bits are never
// needed to tell a stale word from a fresh one.
//
// TP records of every call (op_norm.cuh, norm_stage_ll): the owner of a column range publishes the
// BF16 all-reduce output (TP sum) of its columns of every token as tagged records into every rank's
// record slot, and every rank norms every row itself. One slot for every stage: packed words u64
// [kLlTokens][kTp owner][256 / 272 (seven-value pairs: 38-word rows)] (a (token, owner)'s seven
// tile rows of 36 words contiguous, words 252 .. 255 never written; op_norm.cuh, tp_word; stage s +
// 1's owners write it only after their inputs needed every reader of stage s done; the words carry
// their stage's tag).
constexpr int kLlTokens = kRowsCap;
constexpr int kLlPairs = kHidden / 2;
constexpr size_t kLlRecords = (kOut + kOutBytes + 4095) / 4096 * 4096;
constexpr size_t kLlRecordsBytes =
    size_t(kLlTokens) * kTp * kOwnTiles * 48 *
    8; // (holds kTpOwnerWords = 256 per (token, owner): op_norm.cuh checks)
// The reduce-scatter partials of every call travel as tagged records too (the owner polls the
// words: no counter, no release on the hop): one slot for every stage, packed words u64 [kTp
// sender][kOwnTiles][kRsLlTokens][kTileWordStride] (a (sender, tile)'s rows at the call's row
// stride; words 0 .. 35 of a row written, 36 .. 47 never).
constexpr int kRsLlTokens = kRowsCap;
constexpr int kRsSmallTokens =
    64; // the row stride of the records of calls with at most this many rows
constexpr size_t kRsRecParityBytes =
    size_t(kTp) * kOwnTiles * kRsLlTokens * 48 * 8; // (48 words per tile row, as above)
constexpr size_t kRsRecords = (kLlRecords + kLlRecordsBytes + 4095) / 4096 * 4096;
// The commit's hidden norm of at most kCommitRecTokens rows (draft_commit.cu, hidden_norm_rec):
// every rank's fc outputs of a row as tagged records into every rank's slot of the commit
// generation's parity, u64 [2][kCommitRecTokens][kHidden / 2].
constexpr int kCommitRecTokens =
    288; // (36 requests: the largest slot pair the arena holds, kArenaEnd below)
constexpr size_t kCmtRecords =
    (kRsRecords + kRsRecParityBytes + 4095) / 4096 * 4096; // (one reduce-scatter record slot)
constexpr size_t kCmtRecordsBytes = size_t(kCommitRecTokens) * kLlPairs * 8; // one slot
// The lm_head logits per tile: one cumulative counter per lm_head tile (one 128-byte line each),
// every contributor of the tile arrives once per call after its finalize of the tile (the CTAs
// owning the tile's vocab rows wait for this tile only).
constexpr size_t kLmTileCounters = (kCmtRecords + 2 * kCmtRecordsBytes + 4095) / 4096 * 4096;
constexpr size_t kLmTileCountersBytes = size_t(gemm_tiles(kGemmLm)) * 128;
// The done words of the attention items' dim parts 1 .. 3 (calls whose items run as 2 or 4 dim
// parts, attention_phase): u32 [part - 1][layer][request][kAttnItemsStride], the call generation,
// like kAttnDone's (part 0's word): a (part, request)'s item words in a 128-byte line of their own.
constexpr size_t kAttnDoneP = (kLmTileCounters + kLmTileCountersBytes + 4095) / 4096 * 4096;
constexpr size_t kAttnDonePEnd =
    kAttnDoneP + size_t(3) * kLayers * kBatchCap * kAttnItemsStride * 4;
// Calls of at most kPackMinTokens rows hand their layer stages' TP sums over as unpacked records
// (two BF16 and a 32-bit tag per word: the reduce-scatter partials and the TP sums, sync.cuh /
// op_norm.cuh) in regions of their own: TP records u64 [kPackMinTokens][kHidden / 2],
// reduce-scatter records u64 [kTp sender][kOwnTiles][kPackMinTokens][kTileRows / 2]. Larger calls
// use the packed words in kLlRecords / kRsRecords. Each region holds one record form only, so a
// word is only ever compared with its own form's tags.
constexpr int kPackMinTokens = 64; // calls of more rows: packed words
constexpr size_t kLlRecordsSmall = (kAttnDonePEnd + 4095) / 4096 * 4096;
constexpr size_t kLlRecordsSmallBytes = size_t(kPackMinTokens) * kLlPairs * 8;
constexpr size_t kRsRecordsSmall = (kLlRecordsSmall + kLlRecordsSmallBytes + 4095) / 4096 * 4096;
constexpr size_t kRsRecordsSmallBytes =
    size_t(kTp) * kOwnTiles * kPackMinTokens * (kTileRows / 2) * 8;
constexpr size_t kArenaEnd = kRsRecordsSmall + kRsRecordsSmallBytes;
static_assert(kArenaEnd <= kArenaBytes, "arena");
static_assert(kRsLlTokens >= kRowsCap && kLlTokens >= kRowsCap,
              "every call hands its TP sums over as records");
static_assert(kCommitRecTokens <= 3 * kMinGrid,
              "at most three commit record rows per CTA (hidden_norm_rec loops over them)");
static_assert(kOwnCols % kTileRows == 0 && kOwnCols % kScaleBlock == 0,
              "owner columns are whole tiles and scale groups");
static_assert(kConsumerWarps == kTp,
              "the row part of a record norm: consumer warp w takes rank w's columns");
static_assert(kOwnCols / 4 <= kConsumerThreads,
              "the owner part of a record norm: one consumer thread per four owner columns");
static_assert(
    kMaxSfBanks <= kMaxRing,
    "a scale bank's previous stage is waited on through its `done` barrier (period kMaxRing)");

// ---------------- local scratch (bytes) ----------------
// Five partial-sum regions: consecutive passes overlap (a pass's reducers may still read its
// partials while the next pass writes its own), so qkv and lm_head use region 0, o region 4,
// gate_up, down and the commit (fc, kv) regions 2 / 3; the attention partials and the logits alias
// region 1 (no pass of the kernel that writes one of them writes the region again, so the combine
// drops the attention partials after its output arrival). Then the raw qkv rows, the raw k rows of
// the commit, the markov CTA words.
constexpr size_t kMax2z(size_t a, size_t b) { return a > b ? a : b; }
constexpr size_t kAttnPartialBytes =
    size_t(kBatchCap) * kAttnItems * kRows * kQHeads * kHeadDim * 4; // f32 [b][item][112][256]
constexpr size_t kAttnStatsBytes =
    size_t(kBatchCap) * kAttnItems * kRows * kQHeads * 2 * 4;       // f32 [b][item][112][2]
constexpr size_t kLogitsBytes = size_t(kRowsCap) * kVocabShard * 2; // bf16 [448][25008]
constexpr size_t kScrPartial0 = 0;
constexpr size_t kScrPartial0Bytes =
    kMax2z(gemm_partials_bytes(kGemmQkv), gemm_partials_bytes(kGemmLm));
constexpr size_t kScrPartial1 = kScrPartial0 + (kScrPartial0Bytes + 4095) / 4096 * 4096;
constexpr size_t kScrPartial1Bytes = kMax2z(kAttnPartialBytes + kAttnStatsBytes, kLogitsBytes);
constexpr size_t kScrPartial2 = kScrPartial1 + (kScrPartial1Bytes + 4095) / 4096 * 4096;
// (the commit's second k / v pass writes its partials into region 2: the first pass's reducers may
// still read region 3)
constexpr size_t kScrPartial2Bytes =
    kMax2z(gemm_partials_bytes(kGemmGateUp),
           kMax2z(gemm_partials_bytes(kGemmFc), gemm_partials_bytes(kGemmKv)));
constexpr size_t kScrPartial3 = kScrPartial2 + (kScrPartial2Bytes + 4095) / 4096 * 4096;
constexpr size_t kScrPartial3Bytes =
    kMax2z(gemm_partials_bytes(kGemmDown), gemm_partials_bytes(kGemmKv));
constexpr size_t kScrPartial4 = kScrPartial3 + (kScrPartial3Bytes + 4095) / 4096 * 4096;
constexpr size_t kScrPartial4Bytes = gemm_partials_bytes(kGemmO);
// The partial region of a GEMM's pass: consecutive passes (within a kernel, or across two kernels
// overlapping under PDL) never share a region, since a pass's reducers may still read its partials
// while the next pass writes its own.
__host__ __device__ constexpr size_t gemm_partial_region(int g, int pass = 0) {
  return (g == kGemmQkv || g == kGemmLm)                                      ? kScrPartial0
         : g == kGemmO                                                        ? kScrPartial4
         : (g == kGemmGateUp || g == kGemmFc || (g == kGemmKv && (pass & 1))) ? kScrPartial2
                                                                              : kScrPartial3;
}
constexpr size_t kScrAttnPartial = kScrPartial1;
constexpr size_t kScrAttnStats = kScrAttnPartial + kAttnPartialBytes;
constexpr size_t kScrLogits = kScrPartial1;
constexpr size_t kScrQkvRows =
    kScrPartial4 + (kScrPartial4Bytes + 4095) / 4096 *
                       4096; // bf16 [kRowsCap][kQkvRows] (the v columns; q / k: kScrQkWords)
constexpr size_t kScrQkvRowsBytes = size_t(kRowsCap) * kQkvRows * 2;
constexpr size_t kScrResidual = kScrQkvRows + kScrQkvRowsBytes; // bf16 [kRowsCap][kOwnCols]
constexpr size_t kScrResidualBytes = size_t(kRowsCap) * kOwnCols * 2;
constexpr size_t kScrFcOut = kScrResidual + kScrResidualBytes; // bf16 [kCommitRowsCap][kFcRows]
constexpr size_t kScrFcOutBytes = size_t(kCommitRowsCap) * kFcRows * 2;
constexpr size_t kScrKraw = kScrFcOut + kScrFcOutBytes; // bf16 [kLayers][kCommitRowsCap][kHeadDim]
constexpr size_t kScrKrawBytes = size_t(kLayers) * kCommitRowsCap * kHeadDim * 2;
constexpr size_t kScrMarkovCta =
    kScrKraw + kScrKrawBytes; // tagged u64 [kRows][kBatchCap][kMaxGrid]
constexpr size_t kScrMarkovCtaBytes = size_t(kRows) * kBatchCap * kMaxGrid * 8;
constexpr size_t kScrAux = (kScrMarkovCta + kScrMarkovCtaBytes + 4095) / 4096 *
                           4096; // the commit's aux rows as bf16 stage blocks [1120][...]
constexpr size_t kScrAuxBytes = act_bytes(kAuxK * 2, kCommitRowsCap);
// The attention operands built once per layer (op_attention.cuh, attn_qprep): every request's
// normed and rotated Q rows as the shared-memory image of the attention items' A operand (bf16 [8
// regions of 32 dims][128 rows][64 B], 64-byte swizzled, rows m = 7 h + t, pad rows 112 .. 127
// zero), every block row's normed and rotated k row (bf16 [token][256], the combine's fresh keys),
// and the block scores of every query row against its request's 7 block keys (f32
// [request][112][8], log2 units).
constexpr size_t kAttnQImgBytes = size_t(kTileRows) * kHeadDim * 2; // 65536 per request
constexpr size_t kScrQImg = (kScrAux + kScrAuxBytes + 4095) / 4096 * 4096;
constexpr size_t kScrQImgBytes = size_t(kBatchCap) * kAttnQImgBytes;
constexpr size_t kScrKFresh = kScrQImg + kScrQImgBytes;
constexpr size_t kScrKFreshBytes = size_t(kRowsCap) * kHeadDim * 2;
constexpr size_t kScrBlockScores = kScrKFresh + kScrKFreshBytes;
constexpr size_t kScrBlockScoresBytes = size_t(kBatchCap) * kRows * kQHeads * 8 * 4;
constexpr size_t kScratchBytes = kScrBlockScores + kScrBlockScoresBytes;

// ---------------- shared memory ----------------
// [ring: the A slots then the B slots, also the union space of the attention / norm / combine /
// head phases][epilogue staging] [SmemMisc]. An A slot holds one weight stage block (codes
// [kTileRows][128 B] in 128-byte-swizzled order, then the scale atom of MXFP8 weights; a kernel
// whose weights are all BF16 packs its A slots at the 16384-byte codes); a B slot the activation
// stage's scale atoms (the atoms of the kernel's largest pass, 1024 or 2048 bytes; none for
// BF16-only kernels) and its rows [tokens rounded to 8][128 B]. The B slot stride follows the token
// count of the call; the A ring takes the rest (every swizzled region 1024-byte aligned: the
// 128-byte swizzle pattern).
constexpr int kStageABytes =
    (kStageBlockMx + 1023) / 1024 * 1024;          // 17408 (bf16 weights fill the first 16384)
constexpr int kStageABytesBf16 = kStageBlockCodes; // 16384: the A slot of a BF16-only kernel
constexpr int kSmemRing = 0;
constexpr int kSmemRingBytes = 211456;
constexpr int kSmemStage =
    kSmemRing + kSmemRingBytes; // epilogue staging: f32 [32 tokens][kTileRows + 4]
constexpr int kStagePitch = kTileRows + 4;
constexpr int kSmemStageBytes = 32 * kStagePitch * 4; // 16896
constexpr int kSmemMisc = kSmemStage + kSmemStageBytes;
// The B rows of a kernel: its tokens rounded up to 8 (at least 8); the scale atoms in front of them
// (1024-byte aligned rows).
__host__ __device__ constexpr int ring_b_rows(int tokens) {
  return tokens < 8 ? 8 : (tokens + 7) / 8 * 8;
}
__host__ __device__ constexpr int ring_b_rows_off(int tokens, bool bf16_only) {
  return bf16_only ? 0 : (ring_b_rows(tokens) + 127) / 128 <= 2 ? 1024 : 2048;
}
__host__ __device__ constexpr int ring_b_bytes(int tokens, bool bf16_only) {
  return ring_b_rows_off(tokens, bf16_only) + ring_b_rows(tokens) * kStageK;
}
__host__ __device__ constexpr int ring_boxes(int tokens) {
  return tokens <= kTokenBox ? 1 : (tokens + kTokenBox - 1) / kTokenBox;
}
// Ring depths: B slots (few, large at many tokens), the A slots fill the rest.
__host__ __device__ constexpr int ring_a_bytes(bool bf16_only) {
  return bf16_only ? kStageABytesBf16 : kStageABytes;
}
// The ring space of a kernel: the BF16-only head kernel's ring goes on over the epilogue staging
// buffer, which its lm_head pass never uses (every lm_head epilogue stores the logits or partials
// from registers) and its markov steps use only after every lm_head MMA completed (op_head.cuh:
// kSmemHeadBest) -- one more weight slot for its 148 stages per CTA (the B slot count follows the
// ring without the staging buffer, ring_b_depth).
__host__ __device__ constexpr int ring_space(bool bf16_only) {
  return bf16_only ? kSmemRingBytes + kSmemStageBytes : kSmemRingBytes;
}
// (65 .. 256 rows: MXFP8 kernels 5 / 4 B slots at the cost of A slots, a shorter ramp after each
// pass's activation wait (the weight ring is full by then; the A ring keeps at least four); above
// 256 rows a third B slot wherever the A ring still keeps three slots (the commit kernel's 360 ..
// 392 rows and the layer kernels' 357 .. 392 rows: three ~50 KB activation slots and three weight
// slots instead of two and six, one activation copy more in flight per MMA stage) -- in the
// BF16-only head, whose ring goes on over the staging buffer, the same rule over its larger ring:
// at 448 rows three 56 KB activation slots and three weight slots)
__host__ __device__ constexpr int ring_b_depth(int tokens, bool bf16_only) {
  return ring_boxes(tokens) <= 1
             ? (bf16_only ? 4
                          : 8) // (at most 64 rows: MXFP8 kernels 8 B slots of at most
                               // 9 KB -- at most 5 KB up to 32 rows, whose weight ring then keeps
                               // 9 .. 10 slots for the paced weight copies; the
                               // BF16-only head 4, its 148 lm_head stages per CTA keep the weight
                               // ring deep)
         : ring_boxes(tokens) == 2 ? (bf16_only ? 4 : 5)
         : ring_boxes(tokens) <= 4 ? (bf16_only ? 3 : 4)
         : bf16_only
             ? ((ring_space(true) - 3 * ring_b_bytes(tokens, true)) / ring_a_bytes(true) >= 3 ? 3
                                                                                              : 2)
         : (kSmemRingBytes - 3 * ring_b_bytes(tokens, bf16_only)) / ring_a_bytes(bf16_only) >= 3
             ? 3
             : 2;
}
__host__ __device__ constexpr int ring_a_depth(int tokens, bool bf16_only) {
  return (ring_space(bf16_only) -
          ring_b_depth(tokens, bf16_only) * ring_b_bytes(tokens, bf16_only)) /
                     ring_a_bytes(bf16_only) <
                 kMaxRing
             ? (ring_space(bf16_only) -
                ring_b_depth(tokens, bf16_only) * ring_b_bytes(tokens, bf16_only)) /
                   ring_a_bytes(bf16_only)
             : kMaxRing;
}
static_assert(kSmemStage + kSmemStageBytes == kSmemMisc &&
                  kSmemRing + ring_space(true) <= kSmemMisc,
              "the head's ring ends below SmemMisc");
static_assert(
    ring_a_depth(7, false) >= 7 && ring_a_depth(kRowsCap, false) >= 4 &&
        ring_a_depth(kCommitRowsCap, false) >= 3 && ring_a_depth(kRowsCap, true) >= 3,
    "A ring: 7 stages at one request, 4 at 64 (3 for the commit's 512 rows and the head's 448)");
static_assert(ring_b_rows_off(kCommitRowsCap, false) >=
                      kSfAtomBytes * ((kCommitRowsCap + 127) / 128) &&
                  ring_b_rows_off(256, false) >= kSfAtomBytes * 2 &&
                  ring_b_rows_off(128, false) >= kSfAtomBytes,
              "the scale atoms of a pass fit in front of the B rows");
// Attention slices (in the ring space): Q [kTileRows rows][512 B] as eight 64-byte-swizzled K
// regions of [128 rows][64 B], then the K panel and the V panel of 128 keys, each eight regions of
// [128 keys][64 B].
constexpr int kAttnPanelKeys = 128;
constexpr int kAttnRegionBytes = kTileRows * kSw64; // 8192: [128 rows][64 B]
constexpr int kAttnRegions = kHeadDim * 2 / kSw64;  // 8 regions of 32 dims
constexpr int kSmemAttnQ = kSmemRing;
constexpr int kSmemAttnK = kSmemAttnQ + kAttnRegions * kAttnRegionBytes;
constexpr int kSmemAttnV = kSmemAttnK + kAttnRegions * kAttnRegionBytes;
constexpr int kSmemAttnEnd = kSmemAttnV + kAttnRegions * kAttnRegionBytes; // 196608
constexpr int kSmemAttnPref = kSmemStage;         // int [kBatchCap + 1]: item prefix sums
constexpr int kSmemAttnRed = kSmemAttnPref + 512; // f32 [4][128]: softmax maxima and sums
constexpr int kSmemAttnKf =
    kSmemAttnRed + 4 * kTileRows * 4; // bf16 [kRows][256]: the item request's block k rows
static_assert(kSmemAttnKf + kRows * kHeadDim * 2 <= kSmemMisc,
              "the block k rows fit the staging buffer");
static_assert(kSmemAttnEnd <= kSmemRing + kSmemRingBytes &&
                  kSmemAttnRed + 4 * kTileRows * 4 <= kSmemMisc,
              "attention slices fit the ring space; the statistics the staging buffer");
// Combine slices (in the staging buffers): f32 [4 groups][kHeadDim] accumulators, the block's q / k
// / v rows, the item stats.
constexpr int kSmemCombAcc = kSmemStage;
constexpr int kSmemCombQ = kSmemCombAcc + 4 * kHeadDim * 4; // bf16 [256]
constexpr int kSmemCombK = kSmemCombQ + kHeadDim * 2;       // bf16 [kRows][256]
constexpr int kSmemCombV = kSmemCombK + kRows * kHeadDim * 2;
constexpr int kSmemCombS = kSmemCombV + kRows * kHeadDim * 2; // f32 [16]: block scores, numerators
constexpr int kSmemCombStat =
    kSmemCombS + 16 * 4; // f32 [kAttnItems][2] (m, l), then [kAttnItems] item weights
constexpr int kSmemCombEnd = kSmemCombStat + kAttnItems * 3 * 4;
static_assert(kSmemCombEnd <= kSmemStage + kSmemStageBytes,
              "combine slices fit the staging buffer");
// Head (markov) slices (in the ring space, free after the lm_head stages): this CTA's markov_w2
// rows (op_head.cuh).
constexpr int kLmGroupsMax =
    (kVocabShard + kMinGrid - 1) / kMinGrid; // vocab rows per CTA at the smallest grid: 209
constexpr int kLmRowsMax = (kLmGroupsMax + 7) / 8 * 8; // 216
constexpr int kSmemHeadW2 = kSmemRing;

struct SmemMisc {
  unsigned long long full[kMaxRing];  // the stage's A and B operands landed (the two streams'
                                      // arrivals + their bytes), by item % 16
  unsigned long long done[kMaxRing];  // the stage's MMAs completed (tcgen05.commit): its slots and
                                      // scale bank are free, by item % 16
  unsigned long long full1[kMaxRing]; // two-piece passes: the stage's second N piece's activation
                                      // rows landed (the activation stream's arrival and bytes; a
                                      // plain arrival in one-piece passes), by item % 16
  unsigned long long
      segbar[2]; // segment s's MMAs completed: barrier s % 2, one phase per segment of that parity
  unsigned long long accfree[2]; // segment s's accumulator was read out: barrier s % 2, one phase
                                 // per segment of that parity
  unsigned long long go;         // the ring space is free again (the weight stream resumes)
  unsigned long long go2; // layer kernels: the post-attention norm stage finished (gate_up's weight
                          // stream resumes); commit kernel: the CTA's fc finalize finished (layer
                          // 0's qkv weight stream resumes)
  unsigned long long
      go4; // layer kernels: the CTA's gate_up finalize finished (down's weight stream resumes)
  unsigned long long actbar;   // phase-local bulk copies landed
  unsigned long long abar[4];  // attention: the item's QK of panel 0 / of panel 1 / its PV MMAs /
                               // its panel-0 PV MMAs completed
  unsigned long long kvbar[4]; // attention: an item's K panel 0 / K panel 1 / V panel 0 / V panel 1
                               // tensor-map copies landed
  int32_t rid[kBatchCap];      // request slot b: its request id (its context ring)
  int32_t oslot[kBatchCap];    // request slot b: the slot whose aux / out / ids rows it uses
  int32_t pos0[kBatchCap];     // request slot b: the draft position P
  int32_t anchor[kBatchCap];   // request slot b: the anchor token
  int32_t cstart[kBatchCap];   // request slot b: the commit's first position
  int32_t crows[kBatchCap];    // request slot b: the commit's rows
  int32_t ctoken0;             // the commit's first aux row (8 x the first slot)
  int requests;                // B: the call's requests
  int tokens;                  // 7 B (commit: 8 B)
  int boxes;                   // token boxes of 64 rows
  int banks;                   // scale banks
  uint32_t epoch;
  uint32_t epoch_b; // commit kernel: the generation of the layer kernels of the same step (loop 1)
  uint32_t tmem;    // the CTA's tensor-memory allocation (512 columns)
  int flag;
  float red[kConsumerWarps];
  float red2[kConsumerWarps];
  uint64_t key[kConsumerWarps];
  unsigned long long win;
};
constexpr int kSmemBytes =
    kSmemMisc + int(sizeof(SmemMisc)) + 1024; // + alignment of the dynamic base
static_assert(kSmemBytes <= 232448, "shared memory");

// Tensor maps: markov_w2 (the head's per-CTA rows).
// The commit's aux rows as tensor maps (bf16 [kFeatures x aux rows][kHidden], boxes {64 values, 8
// << k rows}, 128-byte swizzle): the fc pass's activation stages are copied straight from them.
constexpr int kAuxBoxes = 6; // box rows 8 .. 256
struct WeightMaps {
  CUtensorMap w2; // markov_w2 bf16 [kVocabShard][256]: boxes {64 B, 128 rows}
  CUtensorMap
      aux[kAuxBoxes]; // (a box larger than the plan's aux rows is not encoded and never used)
  CUtensorMap kv[2 * kLayers]; // layer l's context K (2 l) / V (2 l + 1) rows, bf16 [kBatchCap x
                               // kCtxRing][256]: boxes {64 B, 128 rows}
};
struct PlanState {
  int grid;                     // one CTA per SM
  int contributors[kGemmKinds]; // the sum over tiles of a GEMM's contributors (arrivals of its
                                // output counter)
  uint8_t maps_raw[sizeof(WeightMaps) + 128]; // the maps, 128-byte aligned inside
};
static_assert(sizeof(PlanState) <= kPlanStateBytes, "plan state");
inline WeightMaps *plan_maps(void *state) {
  uintptr_t const raw = reinterpret_cast<uintptr_t>(static_cast<PlanState *>(state)->maps_raw);
  return reinterpret_cast<WeightMaps *>((raw + 127) & ~uintptr_t(127));
}

} // namespace
} // namespace dspark_draft
