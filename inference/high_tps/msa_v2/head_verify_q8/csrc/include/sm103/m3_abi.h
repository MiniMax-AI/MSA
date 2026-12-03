// M4 verify-step head (Q = 8): final Gemma norm + vocab-sharded BF16 lm_head + rank-ordered
// top-1 + greedy verify-accept. Shared host/device ABI of the three-kernel programmatic chain per
// rank (launch geometry, epochs, 8-B exchange records, arena). The numerics rules are stated at the
// OP bodies (head_ops.cuh, head_finish.cuh). The form constant below is the verify form; the
// single-row draft form is a separate module. The tensor-parallel width and the persistent grid are
// compile-time parameters: M3_WORLD ranks (16 on 16x GB300, 8 on one 8x B300 node) and M3_GRID CTAs
// (one per SM: 152 on GB300, 148 on B300); everything below derives from them.
#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstddef>
#include <cstdint>

#define M3_HEAD_FORM_DRAFT 0
#ifndef M3_WORLD
#define M3_WORLD 16
#endif
#ifndef M3_GRID
#define M3_GRID 152
#endif

namespace m3 {

// ---------------------------------------------------------------------------
// Launch geometry: one programmatic chain of three launches per rank per call -- head_norm (kQ x 128), head_persistent
// (kGrid x kBlock, the two launches after the first carry the programmatic stream-serialization attribute),
// head_finish_pdl (1 x kConsumerThreads); no clusters.
// ---------------------------------------------------------------------------
constexpr int kGrid = M3_GRID; // persistent grid (one CTA per SM: 152 on GB300, 148 on B300)
constexpr int kBlock = 384;                // 8 consumer warps + 4 producer warps
constexpr int kConsumerWarps = 8;
constexpr int kConsumerThreads = kConsumerWarps * 32;   // 256
constexpr int kProducerWarps = 4;
constexpr int kProducerThreads = kProducerWarps * 32;   // 128
constexpr int kWorld = M3_WORLD; // ranks of the tensor-parallel group (contiguous vocab shards)
static_assert(kWorld == 8 || kWorld == 16, "the head is built for 8 or 16 ranks");
constexpr int kPeersPerWarp =
    kWorld / kConsumerWarps; // FINISH: warp w publishes to peers w, w + 8, ... (2 / 1)
static_assert(kPeersPerWarp * kConsumerWarps == kWorld && kPeersPerWarp * 8 <= 32,
              "one FINISH lane per (peer, row)");
constexpr int kConsumerRegs = 232;         // setmaxnreg budgets (232 / 40 split: 8*32*232 + 4*32*40 = 64512)
constexpr int kProducerRegs = 40;
static_assert(kConsumerThreads * kConsumerRegs + kProducerThreads * kProducerRegs <= 65536, "register pool");

// ---------------------------------------------------------------------------
// Form and model geometry
// ---------------------------------------------------------------------------
constexpr bool kFormDraft = (M3_HEAD_FORM_DRAFT != 0);
constexpr int kQ = kFormDraft ? 1 : 8;     // live rows of one call (verify form: 8)
constexpr int kMmaTok = 8;                 // n8 columns of mma.sync.m16n8k16; columns >= kQ are zero B operands
constexpr int kVerifyTokens = 8;           // draft_tokens length = the accept chain length
constexpr int kH = 7168;                   // hidden
constexpr float kRmsNormEps = 1.0e-6f;     // rms_norm_eps
// vocab_size 200064 is a compile-time parameter (change kVocab and rebuild; everything below
// derives from it). Placement: vocab padded to a multiple of 64, contiguous per-rank ranges of V16
// = Vp / kWorld rows; ids >= kVocab (padding rows) never win.
constexpr int kVocab = 200064;
constexpr int kVocabPad = 64;
constexpr int kVocabPadded = ((kVocab + kVocabPad - 1) / kVocabPad) * kVocabPad;   // 200064
static_assert(kVocabPadded % kWorld == 0, "padded vocab must split into kWorld shards");
constexpr int kV16 =
    kVocabPadded /
    kWorld; // 12504 (16 ranks) / 25008 (8 ranks) lm_head rows per rank; row j = id rank * kV16 + j

// Packed rank-local key (head_ops.cuh packed_local_top1): [31:kLocalIdBits+1] the 16-bit order of
// the BF16 value, [kLocalIdBits:1] kLocalIdMask - local row, [0] the negative-zero flag. The
// local-id field is as wide as the shard needs (14 bits for 12504 rows, 15 bits for 25008), so the
// 16 + kLocalIdBits + 1 bits fit one u32. The cross-rank key (head_finish.cuh
// packed_cross_rank_top1) keeps the order above kRankBits reversed-rank bits.
__host__ __device__ constexpr int bits_for(int n) { return n <= 1 ? 0 : 1 + bits_for((n + 1) / 2); }
constexpr int kLocalIdBits = bits_for(kV16); // 14 / 15
constexpr uint32_t kLocalIdMask = (1u << kLocalIdBits) - 1u;
constexpr int kRankBits = bits_for(kWorld); // 4 / 3
static_assert(kV16 <= int(kLocalIdMask) + 1 && 16 + kLocalIdBits + 1 <= 32,
              "the local key holds order, local id and sign");
static_assert((1 << kRankBits) == kWorld, "kWorld is a power of two");

// ---------------------------------------------------------------------------
// lm_head pages (BF16, lossless) follow the original balanced 10/11-unit CTA ranges. Inside each range, adjacent
// 8-row units are paired into a 16-row page [step 56][lane 32][16 B] with a complete A fragment per lane. An odd
// range ends in one compact 8-row tail page [step 56][lane 32][8 B], avoiding both zero-padding traffic and any
// cross-CTA partial. The concatenated variable-size CTA segments contain exactly the public shard bytes.
// ---------------------------------------------------------------------------
constexpr int kUnitRows = 8;
constexpr int kUnits = (kV16 + kUnitRows - 1) / kUnitRows;      // 1563
constexpr int kTileRows = 16;
constexpr int kTiles = (kV16 + kTileRows - 1) / kTileRows;      // 782
constexpr int kSliceK = kH / kConsumerWarps;                    // 896 K per consumer warp (register-resident B operand)
constexpr int kSliceSteps = kSliceK / 16;                       // 56 K-steps of 16
constexpr int kPagesPerUnit = kConsumerWarps;
constexpr uint32_t kUnitPageBytes = uint32_t(kUnitRows) * kSliceK * 2;   // 14336
constexpr uint32_t kPageBytes = 2u * kUnitPageBytes;             // 28672 paired-page bytes
static_assert(kPageBytes == uint32_t(kSliceSteps) * 32u * 16u, "page = 56 steps x 32 lanes x 16 B");
static_assert(kH % (16 * kConsumerWarps) == 0, "K splits into eight 16-aligned warp slices");
constexpr size_t kPagesBytes = size_t(kUnits) * kPagesPerUnit * kUnitPageBytes;   // 179257344 exactly
static_assert(kPagesBytes == size_t(kV16) * kH * 2, "packed pages contain every shard BF16 exactly once");
__host__ __device__ constexpr int cta_unit_begin(int cta) { return int((long long)(kUnits) * cta / kGrid); }
__host__ __device__ constexpr int cta_unit_end(int cta) { return int((long long)(kUnits) * (cta + 1) / kGrid); }
__host__ __device__ constexpr int cta_units(int cta) { return cta_unit_end(cta) - cta_unit_begin(cta); }
__host__ __device__ constexpr int cta_full_tiles(int cta) { return cta_units(cta) / 2; }
__host__ __device__ constexpr bool cta_has_tail(int cta) { return (cta_units(cta) & 1) != 0; }
__host__ __device__ constexpr size_t cta_pages_off(int cta) {
  return size_t(cta_unit_begin(cta)) * kPagesPerUnit * kUnitPageBytes;
}
__host__ __device__ constexpr size_t full_page_off(int cta, int tile, int warp) {
  return cta_pages_off(cta) + (size_t(tile) * kConsumerWarps + warp) * kPageBytes;
}
__host__ __device__ constexpr size_t tail_page_off(int cta, int warp) {
  return cta_pages_off(cta) + size_t(cta_full_tiles(cta)) * kConsumerWarps * kPageBytes
         + size_t(warp) * kUnitPageBytes;
}
constexpr int kMaxUnitsPerCta =
    (kUnits + kGrid - 1) / kGrid; // 11 (12504 rows, 152 CTAs) / 22 (25008 rows, 148 CTAs)
constexpr int kMaxTilesPerCta =
    (kMaxUnitsPerCta + 1) / 2; // the pairs plus a compact odd tail: 6 / 11

// ---------------------------------------------------------------------------
// Shared-memory page ring: every physical slot has one producer and one consumer warp. Warps 0..6 each ping-pong two
// 14336-B / 28-step slots. Warp 7 ping-pongs two 7168-B / 14-step slots, splitting each regular item in two. Thus all
// eight K slices have depth two in 215040 B: seven regular pairs (200704 B) plus the special pair (14336 B).
// ring_slot(w,item) selects one of the owner's two barriers, ring_parity(item) advances only when that physical slot is
// reused, and ring_off(w,item) selects its variable-size byte range. Producer and consumer use the same owner-local item
// number. No slot is shared between warps, so the closed seven-shared-slot/per-warp-round parity fault cannot recur.
// ---------------------------------------------------------------------------
constexpr int kItemHalves = 2;                                  // K halves per page = regular items per warp per tile
constexpr int kHalfSteps = kSliceSteps / kItemHalves;           // 28 K-steps per regular item
constexpr uint32_t kHalfPageBytes = kPageBytes / kItemHalves;   // 14336 = 28 steps x 32 lanes x 16 B
constexpr int kSpecialWarp = kConsumerWarps - 1;                // warp 7 uses half-size items
constexpr int kSpecialSteps = kHalfSteps / 2;                   // 14 K-steps
constexpr uint32_t kSpecialItemBytes = kHalfPageBytes / 2;      // 7168
constexpr int kSlotsPerWarp = 2;
constexpr int kRingSlots = kConsumerWarps * kSlotsPerWarp;      // 16 owner-exclusive mbarriers
constexpr uint32_t kRegularRingBytes = uint32_t(kSpecialWarp) * 2u * kHalfPageBytes;  // 200704
constexpr uint32_t kRingBytes = kRegularRingBytes + 2u * kSpecialItemBytes;            // 215040
static_assert(kRingSlots == 16 && kSliceSteps % kItemHalves == 0 && kHalfSteps % 2 == 0,
              "hybrid ring has two slots per owner and whole K-step items");
static_assert(kHalfPageBytes == uint32_t(kHalfSteps) * 32u * 16u &&
              kSpecialItemBytes == uint32_t(kSpecialSteps) * 32u * 16u,
              "regular and special items are contiguous aligned K-step records");
static_assert(kUnitPageBytes == uint32_t(kSliceSteps) * 32u * 8u, "whole compact tail item geometry");
static_assert((kHalfPageBytes & 127u) == 0u && (kSpecialItemBytes & 127u) == 0u,
              "all hybrid-ring slots are 128-B aligned");
__host__ __device__ constexpr int ring_slot(int warp, int item) { return 2 * warp + (item & 1); }
__host__ __device__ constexpr uint32_t ring_parity(int item) { return uint32_t(item >> 1) & 1u; }
__host__ __device__ constexpr uint32_t ring_off(int warp, int item) {
  return warp < kSpecialWarp ? uint32_t(2 * warp + (item & 1)) * kHalfPageBytes
                             : kRegularRingBytes + uint32_t(item & 1) * kSpecialItemBytes;
}

// ---------------------------------------------------------------------------
// Normalized-row B-fragment image (NORM -> every GEMV CTA): [kstep 0..447][tok 0..kQ-1][lane-in-group t 0..3][8 B] =
// {b0 = (k0 + 2t, +1), b1 = (k0 + 8 + 2t, +1)} of token tok, k0 = 16 s. Lane l (tok = l >> 2, t = l & 3) of warp w reads
// its uint2 at step (56 w + j) * kBImgStepBytes + l * 8 when tok < kQ (zero B operand otherwise).
// ---------------------------------------------------------------------------
constexpr uint32_t kBImgStepBytes = 32u * uint32_t(kQ);        // 256 (Q = 8) / 32 (Q = 1)
constexpr int kBSteps = kH / 16;                                // 448
constexpr uint32_t kBImgBytes = kBImgStepBytes * uint32_t(kBSteps);   // 114688 / 14336

// ---------------------------------------------------------------------------
// Records: aligned 8 B {packed rank-local key, epoch}, st/ld.relaxed.sys.b64. Source rank is implicit in the inbox.
// Private CTA keys are u32 ordered-BF16/local-id winners, published by the completion of the head_persistent grid.
// ---------------------------------------------------------------------------
constexpr int kRecBytes = 8;
constexpr int kFragBytes = 512;            // MXFP8 16x32 e4m3 fragment tile of the generic MXFP8 step helper (m3_mma.cuh)

// ---------------------------------------------------------------------------
// Per-rank arena (one VMM fabric allocation, mapped by every peer). Byte offsets.
// ---------------------------------------------------------------------------
namespace arena {
constexpr size_t kCounters      = 0x000000;   // 64 x 128 B monotonic counters
constexpr size_t kCounterLine   = 128;
constexpr size_t kEpoch         = 0x002000;   // u32[kQ] FINISH-row epoch counters (reserved region remains larger)
constexpr size_t kStamps        = 0x002400;   // u32[64] stamp words of the generic primitives (no reader in this chain)
constexpr size_t kBImg          = 0x004000;   // normalized-row B-fragment image (kBImgBytes), written by the NORM CTAs
constexpr size_t kLocal         = 0x020000;   // u32[kQ row][kGrid] private CTA winners, published by the completion of head_persistent
constexpr size_t kInbox         = 0x024000;   // [2 parity][kWorld src][kQ row] x 8 B exchange records (peer-written)
constexpr size_t kArenaBytes    = 0x200000;   // 2 MiB (VMM rounds to its granularity; same size as the dense modules' arenas)
static_assert(kEpoch + size_t(kGrid) * 4 <= kStamps && kStamps + 64 * 4 <= kBImg, "epoch counters and stamps fit");
static_assert(kBImg + size_t(kBImgBytes) <= kLocal, "B image fits");
static_assert(kLocal + size_t(kQ) * kGrid * 4 <= kInbox, "private CTA keys fit");
static_assert(kInbox + size_t(2) * kWorld * kQ * kRecBytes <= kArenaBytes, "inbox fits");
__host__ __device__ constexpr size_t local_cta_off(int row, int cta) {
  return kLocal + (size_t(row) * kGrid + cta) * 4;
}
__host__ __device__ constexpr size_t inbox_off(uint32_t epoch, int src, int row) {
  return kInbox + ((size_t(epoch & 1u) * kWorld + src) * kQ + row) * kRecBytes;
}
}  // namespace arena

// Counter ids (u32 index of the 128 B line inside arena::kCounters) of the generic primitives. The chain has no
// counter wait: the programmatic dependencies order the three kernels.
enum CounterId : int {
  kCntNorm = 0,          // reserved
  kCntLocal = 1,         // reserved
  kCntCount = 64,
};

// ---------------------------------------------------------------------------
// Kernel arguments: hidden (x), residual, norm_gamma, lm_head pages (packed at setup), draft_tokens, accept_override ->
// target_predict, accept_len, hidden_norm, top_logit. Device words are read on the device (graph-replay safe).
// ---------------------------------------------------------------------------
struct HeadArgs {
  int rank;
  int rows;                          // rows of x (kQ)
  uint8_t* peers[kWorld];            // arena bases (peers[rank] == local)
  const __nv_bfloat16* x;            // [rows][kH] hidden
  const __nv_bfloat16* residual;     // [kQ][kH]
  const __nv_bfloat16* gamma;        // [kH] raw Gemma weight of the final norm (applied as 1 + gamma)
  const uint8_t* pages;              // variable CTA segments of paired pages plus compact odd-tail pages
  const int32_t* row_sel;            // unused (nullptr)
  const int32_t* draft_tokens;       // [8] = [bonus, d1..d7]
  const int32_t* accept_override;    // device word, 0 = greedy compare, k in [1, 8] = accept exactly k
  int32_t* predict;                  // [kQ] target_predict: the global argmax, identical on all ranks
  int32_t* accept_len;               // [1]
  __nv_bfloat16* hidden_norm;        // [kQ][kH] normalized live rows (bit-identical on all ranks)
  float* top_logit;                  // [kQ] FP32(B(logit[row, predict[row]]))
};
static_assert(sizeof(HeadArgs) == 96 + 8 * kWorld, "HeadArgs ABI");

}  // namespace m3
