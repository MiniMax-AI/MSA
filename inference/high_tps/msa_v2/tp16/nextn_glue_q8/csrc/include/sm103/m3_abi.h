// M4 NEXTN-GLUE on 16x GB300 (Q = kQ): shared host/device ABI of the one persistent
// mega-kernel per rank. It reuses the dense MLP Q = 8 m3_abi.h framework (counters, epochs, 16-B
// records, page ring) without the MXFP8 geometry; the BF16 HMMA page format of the MoE ROUTER
// stage carries eh_proj. The Q = 8 (draft-extend) and Q = 1 (draft-chain) forms share every
// source; only the form constant kQ differs.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace m3 {

// ---------------------------------------------------------------------------
// Launch geometry: 16 NORM CTAs plus 112 paired-output GEMM CTAs. Retired non-winning GEMM CTAs
// receive the all-gather tiles.
// ---------------------------------------------------------------------------
constexpr int kGrid = 128;  // fully resident with twenty-four SMs of reserve on the 152-SM endpoint
constexpr int kBlock = 288; // 8 math warps + one B-staging service warp
constexpr int kConsumerWarps = 8;
constexpr int kConsumerThreads = kConsumerWarps * 32; // 256
constexpr int kProducerWarps = 1;
constexpr int kProducerThreads = kProducerWarps * 32; // 32
constexpr int kWorld = 16;
constexpr int kConsumerRegs =
    232; // setmaxnreg budgets (the 232 / 40 split of the MoE and dense modules)
constexpr int kProducerRegs = 40;
static_assert(kConsumerThreads * kConsumerRegs + kProducerThreads * kProducerRegs <= 65536,
              "register pool");

// ---------------------------------------------------------------------------
// Model geometry (axes Q, H, K2, R, W; V is a run-time axis the kernel never
// depends on)
// ---------------------------------------------------------------------------
constexpr int kQ = 8; // FORM CONSTANT: live token rows per call (8 = draft-extend, 1 = draft chain)
constexpr int kH = 7168;    // hidden
constexpr int kK2 = 2 * kH; // 14336: eh_proj K = [enorm(e) | hnorm(prev_hidden)]
constexpr int kG = kH / 32; // 224 norm thread groups of 32 elements per hidden row
constexpr float kRmsNormEps =
    1.0e-6f; // rms_norm_eps of enorm and hnorm (the model configuration value 1e-6)
constexpr int kOwnerRows =
    kH / kWorld; // 448 output columns of h owned per rank = rows of eh_proj_shard
static_assert(kQ == 8 || kQ == 1, "the axis Q is 8 (draft-extend) or 1 (draft chain)");
static_assert(kH % kWorld == 0 && kOwnerRows % 16 == 0, "uniform 16-row-aligned output-row slices");

// ---------------------------------------------------------------------------
// eh_proj page format: adjacent BF16 mma.sync.m16n8k16 A fragments share one aligned 256-bit lane
// record.
//   page = one 16-row tile x kPageK K: [k16 pair][lane 32][even 16 B | odd 16 B]; each 16-B half is
//   {a0 = (row g8, k 2t..2t+1),
//   a1 = (row g8 + 8, same k), a2 = (row g8, k 2t+8..9), a3 = (row g8 + 8, k 2t+8..9)}, g8 = lane
//   >> 2, t = lane & 3. page index = tile * kPagesPerTile + kb (tile-major; kb = K block of
//   kPageK).
// ---------------------------------------------------------------------------
constexpr int kPageRows = 16;
constexpr int kTileRows = 2 * kPageRows; // 32 logical output rows per GEMM CTA group
constexpr int kPageK = 896;
constexpr int kPageKSteps = kPageK / 16;                          // 56 k16 steps per page
constexpr uint32_t kPageBytes = uint32_t(kPageRows) * kPageK * 2; // 28672
constexpr int kPhysicalTiles = kOwnerRows / kPageRows;            // 28 packed 16-row tiles
constexpr int kTiles = kOwnerRows / kTileRows;                    // 14 paired logical tiles
constexpr int kPagesPerTile = kK2 / kPageK;                       // 16 K blocks
constexpr int kTotalPages = kPhysicalTiles * kPagesPerTile;       // 448 pages = whole 12.8 MB shard
// K split of a tile over CTAs: kSplits CTAs per tile, kPagesPerSplit consecutive pages each; FP32
// split partials are merged in FP32 by the OWNER before the single BF16 rounding
// (internal FP32 K-partials are free).
constexpr int kSplits = 8;
constexpr int kPagesPerSplit = kPagesPerTile / kSplits; // 2 pages per physical subtile
constexpr int kSplitK = kPagesPerSplit * kPageK;        // 1792 K per CTA
constexpr uint32_t kAbRowBytes = uint32_t(kSplitK) * 2; // 3584: 56 K32 groups x four b128 records
constexpr uint32_t kAbSplitBytes = uint32_t(kQ) * kAbRowBytes; // 28800: one contiguous B window
constexpr int kKStepsPerWarp =
    kSplitK / 16 / kConsumerWarps;                // 14 contiguous k16 steps per math warp
constexpr int kPairsPerWarp = kKStepsPerWarp / 2; // seven aligned 256-bit A loads per output half
constexpr int kGemmCtas = kTiles * kSplits;       // 112
static_assert(kPagesPerTile % kSplits == 0 && kKStepsPerWarp == 14 && kPairsPerWarp == 7,
              "each warp owns one contiguous 224-K segment");
static_assert(kH % kSplitK == 0,
              "a split never straddles the enorm / hnorm halves (one NORM counter per split)");

// MXFP8 page helpers: unused by this kernel, kept so the verbatim m3_pack.cu / m3_mma.cuh compile
// unchanged.
constexpr int kFragBytes = 512;
constexpr int kTileScaleBytes = 16;
constexpr int kTileScaleBytesBf = 32;
__host__ __device__ constexpr uint32_t page_bytes(int tiles, int groups) {
  return uint32_t(tiles) * uint32_t(groups) * (kFragBytes + kTileScaleBytes);
}
__host__ __device__ constexpr uint32_t page_bytes_bf(int tiles, int groups) {
  return uint32_t(tiles) * uint32_t(groups) * (kFragBytes + kTileScaleBytesBf);
}
__host__ __device__ constexpr uint32_t page_scale_off(int tiles, int groups) {
  return uint32_t(tiles) * uint32_t(groups) * kFragBytes;
}

// ---------------------------------------------------------------------------
// Page-ring geometry of the shared helpers, kept for source compatibility; the active path loads
// A directly.
// ---------------------------------------------------------------------------
constexpr int kRingSlots = kPagesPerSplit;
constexpr uint32_t kRingSlotBytes = kPageBytes; // 28672 = 224 x 128
static_assert((kRingSlotBytes & 127u) == 0u, "ring slots are 128-B aligned");
static_assert(kRingSlots == kPagesPerSplit,
              "a CTA's page sequence fills the ring exactly once (no slot reuse per call)");
constexpr uint32_t kRingBytes = kRingSlots * kRingSlotBytes;

// ---------------------------------------------------------------------------
// All-gather records (the MoE / dense OWNER-TAIL protocol verbatim): 16 B {w0,w1,w2,epoch},
// st/ld.relaxed.sys.b128, six BF16 h values per record; the owned 448 columns are 7 groups of 64
// columns x 11 records (record 10: 4 values + 2 zero pad) = 77 records per (owner, token) = 896
// live bytes + 28 pad bytes.
// ---------------------------------------------------------------------------
constexpr int kRecBytes = 16;
constexpr int kRecElems = 6;
constexpr int kAgGroupCols = 64;
constexpr int kRecPerGroup = (kAgGroupCols + kRecElems - 1) / kRecElems; // 11
constexpr int kAgGroups = kOwnerRows / kAgGroupCols;                     // 7
constexpr int kAgRecPerTok = kAgGroups * kRecPerGroup;                   // 77
static_assert(kAgGroups * kAgGroupCols == kOwnerRows, "record groups tile the owned slice");
// Tile exchange: thirty-two eight-BF16 payloads plus a sidecar preserving their displaced sign
// bits. The high bit of each payload is a parity-bank generation tag. The sidecar carries the full
// epoch.
constexpr int kTileDataRecords = kQ * kTileRows / 8;
constexpr int kTileRecords = kTileDataRecords + 1;
static_assert(kQ == 8 && kTileDataRecords == 32, "PAIR32 wire geometry");

// ---------------------------------------------------------------------------
// Per-rank arena (one VMM fabric allocation, mapped by every peer). Byte offsets.
// ---------------------------------------------------------------------------
namespace arena {
__host__ __device__ constexpr size_t align_up(size_t v, size_t a) { return (v + a - 1) / a * a; }
constexpr size_t kCounters = 0x000000; // 64 x 128 B monotonic counters
constexpr size_t kCounterLine = 128;
constexpr size_t kEpoch = 0x002000;  // u32[kGrid] per-CTA launch counters
constexpr size_t kStamps = 0x002400; // u32[64] (unused by this kernel; keeps m3_sync.cuh verbatim)
constexpr size_t kAb = 0x004000; // bf16 [kSplits][kQ][kAbRowBytes], paired-K16 B-fragment windows
constexpr size_t kAbBytes = size_t(kSplits) * kAbSplitBytes;
constexpr size_t kPart =
    align_up(kAb + kAbBytes, 0x1000); // f32 [kSplits][kQ][kOwnerRows] split partials
constexpr size_t kPartBytes = size_t(kSplits) * kQ * kOwnerRows * 4;
constexpr size_t kInbox2 =
    align_up(kPart + kPartBytes, 0x1000); // [2 parity][16 owner][28 tile][17 rec] x 16 B
constexpr size_t kInbox2Bytes = size_t(2) * kWorld * kTiles * kTileRecords * kRecBytes;
constexpr size_t kArenaBytes = 0x100000; // 1 MiB (VMM rounds to its granularity)
static_assert(kEpoch + size_t(kGrid) * 4 <= kStamps && kStamps + 64 * 4 <= kAb,
              "epoch counters and stamps fit");
static_assert(kInbox2 + kInbox2Bytes <= kArenaBytes, "arena regions fit");
__host__ __device__ constexpr size_t part_off(int split, int tok, int col) {
  return kPart + ((size_t(split) * kQ + tok) * kOwnerRows + col) * 4;
}
__host__ __device__ constexpr size_t ab_off(int split, int tok) {
  return kAb + (size_t(split) * kQ + tok) * kAbRowBytes;
}
__host__ __device__ constexpr size_t inbox2_off(uint32_t epoch, int owner, int tile, int rec) {
  return kInbox2 +
         (((size_t(epoch & 1u) * kWorld + owner) * kTiles + tile) * kTileRecords + rec) * kRecBytes;
}
} // namespace arena

// Counter ids (u32 index of the 128 B line inside arena::kCounters). Monotonic; wait target =
// arrivals x epoch.
enum CounterId : int {
  kCntNormE = 0, // eight arrivals: every enorm row for the current epoch
  kCntNormH = 1, // eight arrivals: every hnorm row for the current epoch
  kCntFold = 2,  // reserved (tile-local counters carry the fold)
  kCntTileBase =
      3, // 14 independent eight-arrival tile counters; the final arrival folds and publishes
  kCntCount = 64,
};
static_assert(kCntTileBase + kTiles <= kCntCount, "tile counters fit the counter region");

// ---------------------------------------------------------------------------
// Kernel arguments (argument order of the 7 public inputs; host arity 9 = 7 inputs + state + 1
// DPS output)
// ---------------------------------------------------------------------------
struct NextnGlueArgs {
  int rank;
  uint8_t *peers[kWorld];  // arena bases (peers[rank] == local)
  const int32_t *tokens;   // [kQ] token ids of this call (identical on every rank), 0 <= id < V
  const __nv_bfloat16 *prev_hidden; // [kQ][kH] post-final-norm hidden rows (hnorm input)
  const int64_t *positions; // [kQ] positions; == 0 -> the embedding row is zero before enorm
  const __nv_bfloat16
      *embed_table; // [V][kH] replicated BF16 table (row gather by id; V unused by the kernel)
  const __nv_bfloat16 *enorm_gamma; // [kH] raw Gemma weight of enorm (applied as 1 + g)
  const __nv_bfloat16 *hnorm_gamma; // [kH] raw Gemma weight of hnorm
  const uint8_t
      *eh_pages;    // [kTotalPages][kPageBytes] BF16 HMMA pages of eh_proj_shard (setup, lossless)
  __nv_bfloat16 *h; // [kQ][kH] = B(FP32 complete-K fold), identical bytes on every rank
};
static_assert(sizeof(NextnGlueArgs) == 200, "NextnGlueArgs ABI");

} // namespace m3
