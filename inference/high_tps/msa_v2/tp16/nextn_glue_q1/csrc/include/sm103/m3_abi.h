// TP16 NextN glue (one row per call): shared host / device ABI of the one cluster kernel per rank.
// The kernel gathers the embedding row, applies the two Gemma norms, multiplies the concatenated row
// against this rank's output-row slice of eh_proj and all-gathers the BF16 slices through the arena.
#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstddef>
#include <cstdint>

namespace m3 {

// ---------------------------------------------------------------------------
// Launch geometry: one launch of kGrid CTAs x kBlock threads per rank, in clusters of four CTAs (no PDL)
// ---------------------------------------------------------------------------
constexpr int kGrid = 128;                 // 28 four-CTA projection clusters + 15 receive CTAs + one inert CTA
constexpr int kBlock = 256;                // 7 math warps + one service warp
constexpr int kConsumerWarps = 7;
constexpr int kConsumerThreads = kConsumerWarps * 32;   // 224
constexpr int kWorld = 16;
static_assert(kBlock == kConsumerThreads + 32, "seven math warps and one service warp per CTA");

// ---------------------------------------------------------------------------
// Model geometry (V, the number of table rows, is a run-time quantity the kernel never depends on)
// ---------------------------------------------------------------------------
constexpr int kQ = 1;                      // token rows per call
constexpr int kH = 7168;                   // hidden
constexpr int kK2 = 2 * kH;                // 14336: eh_proj K = [enorm(e) | hnorm(prev_hidden)]
constexpr int kG = kH / 32;                // 224 norm threads, 32 elements of the hidden row each
constexpr float kRmsNormEps = 1.0e-6f;     // rms_norm_eps of enorm and hnorm
constexpr int kOwnerRows = kH / kWorld;    // 448 output columns of h owned per rank = rows of eh_proj_shard
static_assert(kQ == 1, "this kernel is the one-row form");
static_assert(kH % kWorld == 0 && kOwnerRows % 16 == 0, "uniform 16-row-aligned output-row slices");

// ---------------------------------------------------------------------------
// eh_proj page format: BF16 mma.sync.m16n8k16 A fragments (m3_pack.cu pack_bf16_kernel)
//   page = one 16-row tile x kPageK K: [k16 step 28][lane 32][16 B]; the lane's 16 B = {a0 = (row g8, k 2t..2t+1),
//   a1 = (row g8 + 8, same k), a2 = (row g8, k 2t+8..9), a3 = (row g8 + 8, k 2t+8..9)}, g8 = lane >> 2, t = lane & 3.
//   page index = tile * kPagesPerTile + kb (tile-major; kb = K block of kPageK).
// ---------------------------------------------------------------------------
constexpr int kPageRows = 16;
constexpr int kPageK = 448;
constexpr int kPageKSteps = kPageK / 16;                        // 28 k16 steps per page
constexpr uint32_t kPageBytes = uint32_t(kPageRows) * kPageK * 2;   // 14336
constexpr int kTiles = kOwnerRows / kPageRows;                  // 28 row tiles of the owned slice
constexpr int kPagesPerTile = kK2 / kPageK;                     // 32 K blocks
constexpr int kTotalPages = kTiles * kPagesPerTile;             // 896 pages = 12845056 B (the whole 12.8 MB shard)
// K split of a tile over the four CTAs of one cluster: kPagesPerSplit consecutive pages each; the FP32 split
// partials are merged in FP32 by cluster rank 0 through distributed shared memory before the single BF16 rounding.
constexpr int kSplits = 4;
constexpr int kPagesPerSplit = kPagesPerTile / kSplits;         // 8
constexpr int kSplitK = kPagesPerSplit * kPageK;                // 3584 K per CTA
constexpr int kKStepsPerWarpPage = kPageKSteps / kConsumerWarps;   // 4 k16 steps per math warp per page
constexpr int kGemmCtas = kTiles * kSplits;                     // 112
static_assert(kPagesPerTile % kSplits == 0 && kPageKSteps % kConsumerWarps == 0, "even split of pages and k-steps");
static_assert(kH % kSplitK == 0, "a split never straddles the enorm / hnorm halves (one norm half per split)");
static_assert(kTotalPages * kPageBytes == kOwnerRows * kK2 * 2, "all weight bytes stored exactly once");

// ---------------------------------------------------------------------------
// Shared-memory page ring: 8 slots of one eh_proj page each (one split = exactly one ring fill; no slot is refilled)
// ---------------------------------------------------------------------------
constexpr int kRingSlots = 8;
constexpr uint32_t kRingSlotBytes = kPageBytes;                 // 14336 = 112 x 128
static_assert((kRingSlotBytes & 127u) == 0u, "ring slots are 128-B aligned");
static_assert(kRingSlots == kPagesPerSplit, "a CTA's page sequence fills the ring exactly once (no slot reuse per call)");
constexpr uint32_t kRingBytes = kRingSlots * kRingSlotBytes;    // 114688

// ---------------------------------------------------------------------------
// All-gather records: 16 B {w0, w1, w2, epoch}, st/ld.relaxed.sys.b128 (a single-copy atomic access), six BF16 values
// of h per record; the owned 448 columns are 28 tiles of 16 columns x 3 records (record 2: 4 values + 2 zero pad)
// = 84 records per owner and call. Every record is matched independently by its receiver through its epoch word.
// ---------------------------------------------------------------------------
constexpr int kRecBytes = 16;
constexpr int kRecElems = 6;
constexpr int kAgGroupCols = 16;
constexpr int kRecPerGroup = (kAgGroupCols + kRecElems - 1) / kRecElems;   // 3
constexpr int kAgGroups = kOwnerRows / kAgGroupCols;                      // 28
constexpr int kAgRecPerTok = kAgGroups * kRecPerGroup;                    // 84
static_assert(kAgGroups * kAgGroupCols == kOwnerRows, "record groups tile the owned slice");
static_assert(kAgGroupCols == kPageRows, "one record group per 16-row output tile");

// ---------------------------------------------------------------------------
// Per-rank arena (one VMM fabric allocation, mapped by every peer). Byte offsets. The bytes outside the two regions
// below are not accessed by this kernel.
// ---------------------------------------------------------------------------
namespace arena {
constexpr size_t kEpoch         = 0x002000;   // u32[kGrid] per-CTA launch counters (the epoch consumers only)
constexpr size_t kInbox2        = 0x00D000;   // [2 parity][16 owner][kQ tok][84 rec] x 16 B tagged records
constexpr size_t kInbox2Bytes   = size_t(2) * kWorld * kQ * kAgRecPerTok * kRecBytes;   // 43008
constexpr size_t kArenaBytes    = 0x100000;   // 1 MiB (VMM rounds to its granularity)
static_assert(kEpoch + size_t(kGrid) * 4 <= kInbox2, "epoch counters fit below the inbox");
static_assert(kInbox2 + kInbox2Bytes <= kArenaBytes, "arena regions fit");
__host__ __device__ constexpr size_t inbox2_off(uint32_t epoch, int owner, int tok, int rec) {
  return kInbox2 + (((size_t(epoch & 1u) * kWorld + owner) * kQ + tok) * kAgRecPerTok + rec) * kRecBytes;
}
}  // namespace arena

// ---------------------------------------------------------------------------
// Kernel arguments
// ---------------------------------------------------------------------------
struct NextnGlueArgs {
  int rank;
  uint8_t* peers[kWorld];            // arena bases (peers[rank] == local)
  const int32_t* tokens;             // [kQ] token id of this call (identical on every rank), 0 <= id < V
  const __nv_bfloat16* prev_hidden;  // [kQ][kH] post-final-norm hidden row (hnorm input)
  const int64_t* positions;          // [kQ] position; == 0 -> the embedding row is zero before enorm
  const __nv_bfloat16* embed_table;  // [V][kH] replicated BF16 table (row gather by id; V unused by the kernel)
  const __nv_bfloat16* enorm_gamma;  // [kH] raw Gemma weight of enorm (applied as 1 + g)
  const __nv_bfloat16* hnorm_gamma;  // [kH] raw Gemma weight of hnorm
  const uint8_t* eh_pages;           // [kTotalPages][kPageBytes] BF16 HMMA pages of eh_proj_shard (plan, lossless)
  __nv_bfloat16* h;                  // [kQ][kH] = B(FP32 complete-K fold), identical bytes on every rank
};
static_assert(sizeof(NextnGlueArgs) == 200, "NextnGlueArgs ABI");

}  // namespace m3
