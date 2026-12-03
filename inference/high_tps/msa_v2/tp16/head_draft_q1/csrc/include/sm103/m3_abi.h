// M4 draft-step head on 16x GB300 (Q = 1): final Gemma norm of the selected row + vocab-sharded BF16 lm_head +
// rank-ordered top-1. Shared host/device ABI of the one persistent kernel per rank per call (launch geometry, the
// lossless weight stream image, the shared-memory page ring, epochs, 8-B exchange records, arena). The numerics
// rules are stated at the OP bodies (head_ops.cuh, head_finish.cuh). The form constant below is the draft
// form; the eight-row verify form is a separate module.
#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstddef>
#include <cstdint>

#define M3_HEAD_FORM_DRAFT 1

namespace m3 {

// ---------------------------------------------------------------------------
// Launch geometry: one plain launch of kGrid x kBlock per rank per call (no clusters, no programmatic dependency).
// Consecutive calls must be fully ordered on their stream: the rank-key early-out (head_ops.cuh) and the end-of-call
// key reset (head_finish.cuh) rely on the kernel boundary between two calls.
// ---------------------------------------------------------------------------
constexpr int kGrid = 152;                 // persistent grid (GB300 exposes 152 SMs; one CTA per SM)
constexpr int kBlock = 384;                // 8 consumer warps + 4 producer warps
constexpr int kConsumerWarps = 8;
constexpr int kConsumerThreads = kConsumerWarps * 32;   // 256
constexpr int kProducerWarps = 4;
constexpr int kProducerThreads = kProducerWarps * 32;   // 128
constexpr int kWorld = 16;
constexpr int kConsumerRegs = 232;         // setmaxnreg budgets (232 / 40 split: 8*32*232 + 4*32*40 = 64512)
constexpr int kProducerRegs = 40;
static_assert(kConsumerThreads * kConsumerRegs + kProducerThreads * kProducerRegs <= 65536, "register pool");

// ---------------------------------------------------------------------------
// Form and model geometry
// ---------------------------------------------------------------------------
constexpr bool kFormDraft = (M3_HEAD_FORM_DRAFT != 0);
constexpr int kQ = kFormDraft ? 1 : 8;     // live rows of one call (draft form: the ONE row selected by row_sel)
constexpr int kMmaTok = 8;                 // n8 columns of mma.sync.m16n8k16: the base tiles use one, the tail four K-segment columns
constexpr int kH = 7168;                   // hidden
constexpr float kRmsNormEps = 1.0e-6f;     // rms_norm_eps
// vocab_size 200064 is a compile-time parameter. Placement: vocab padded to a multiple of 64, contiguous per-rank
// ranges of V16 = Vp / 16 rows; ids >= kVocab (padding rows) never win. The balanced stream map below is pinned
// to this vocabulary by static_asserts (kBaseUnitsPerCta, kExtraUnits, kTailTasks): another vocabulary fails to
// compile and needs the map re-derived (the rebuild path is stated at the map).
constexpr int kVocab = 200064;
constexpr int kVocabPad = 64;
constexpr int kVocabPadded = ((kVocab + kVocabPad - 1) / kVocabPad) * kVocabPad;   // 200064
static_assert(kVocabPadded % kWorld == 0, "padded vocab must split into 16 shards");
constexpr int kV16 = kVocabPadded / kWorld;   // 12504 rows of lm_head per rank; row j = global id rank * kV16 + j

// ---------------------------------------------------------------------------
// lm_head stream image (BF16, lossless). The shard [kV16][kH] is cut into UNITS of 8 vocab rows and K-SLICES of 896
// (one per consumer warp); the image of the two units u0, u0 + 1 of a 16-row tile starts at u0 * kUnitBytes. Inside
// it, item (K quarter h, producer group p) is one contiguous 14336-B block of two 7168-B member images (K slices 2p
// and 2p + 1), each 14 K16 steps x 512 B; one step holds the four row-major 8x8 BF16 matrices of the 16-row x 16-K
// ldmatrix.x4 A tile in the order [rows 0-7 | k 0-7][rows 8-15 | k 0-7][rows 0-7 | k 8-15][rows 8-15 | k 8-15].
// The 43 units after the 1520 base units are stored as two four-row tail tasks of 57344 B each (four 14336-B group
// items whose 16 A rows carry the four vocab rows x the four K224 segments of every warp slice; head_pack.cu). The
// total image is exactly kV16 * kH * 2 = 179,257,344 B.
// ---------------------------------------------------------------------------
constexpr int kUnitRows = 8;
constexpr int kUnits = (kV16 + kUnitRows - 1) / kUnitRows;      // 1563
constexpr int kSliceK = kH / kConsumerWarps;                    // 896 K per consumer warp (register-resident B operand)
constexpr int kSliceSteps = kSliceK / 16;                       // 56 K-steps of 16
constexpr int kPagesPerUnit = kConsumerWarps;                   // 8 (one K-slice page per warp)
constexpr uint32_t kPageBytes = uint32_t(kUnitRows) * kSliceK * 2;   // 14336
constexpr uint32_t kUnitBytes = uint32_t(kPagesPerUnit) * kPageBytes; // 114688, all eight K slices of one unit
static_assert(kPageBytes == uint32_t(kSliceSteps) * 32u * 8u, "page = 56 steps x 32 lanes x 8 B");
static_assert(kH % (16 * kConsumerWarps) == 0, "K splits into eight 16-aligned warp slices");
constexpr size_t kTotalPages = size_t(kUnits) * kPagesPerUnit;  // 12504
constexpr size_t kPagesBytes = kTotalPages * kPageBytes;        // 179257344
// Balanced stream map. Every CTA owns ten complete units (five full 16-row tiles), covering units [0,1520).
// The remaining 43 units are split by independent vocab rows into 86 four-row tasks; CTAs 0..85 own one task each.
// Thus the heaviest CTA streams 10.5 unit-equivalents instead of 11, with no cross-CTA numerical partial.
// Rebuild path for another vocabulary: re-derive kBaseUnitsPerCta (even), kExtraUnits and kTailTasks (<= kGrid) so
// that kBaseUnits + kExtraUnits == kUnits, and restore the handling of a ragged last unit (rows >= kV16 zero-filled
// by head_pack.cu) if kV16 % kUnitRows != 0; at 200064 every unit is complete (12504 = 1563 x 8).
constexpr int kBaseUnitsPerCta = 10;
constexpr int kBaseTilesPerCta = kBaseUnitsPerCta / 2;           // 5 full tiles on every CTA
constexpr int kBaseUnits = kGrid * kBaseUnitsPerCta;             // 1520
constexpr int kExtraUnits = kUnits - kBaseUnits;                 // 43 tail units
constexpr int kRowsPerTailTask = kUnitRows / 2;                  // four independent vocab rows
constexpr int kTailTasks = kExtraUnits * 2;                      // 86 row-half tasks
static_assert(kBaseUnitsPerCta % 2 == 0 && kExtraUnits == 43 && kTailTasks <= kGrid,
              "balanced stream constants match the 200064-wide vocabulary");
__host__ __device__ constexpr int base_unit_begin(int cta) { return cta * kBaseUnitsPerCta; }
__host__ __device__ constexpr int tail_task(int cta) { return cta < kTailTasks ? cta : -1; }
constexpr int kMaxTilesPerCta = kBaseTilesPerCta;                // deferred fold retains five full base tiles

// ---------------------------------------------------------------------------
// Shared-memory page ring: four producer-owned groups, each with three PHASE-SYNCHRONOUS slots shared by exactly two
// consumer warps (group p owns K slices 2p and 2p+1). Base item k = 4 T + h stores the two warps' lo-unit quarters
// contiguously, followed by their hi-unit quarters. The optional four-row tail uses one fourteen-step LDSM phase:
// four K224 segments occupy sixteen A rows and four B columns in each member's 7168-byte image.
// Each producer issues one 14336-B copy. The producer and both consumers observe every phase of their group; both
// consumer lane-zero threads release the empty barrier after their final reads. Thus no waiter can get a phase ahead
// of the barrier: ring_parity(k) is derived from the common group item index on both sides. No slot is shared
// between warps of different groups, and no warp advances an item stream of its own through a shared slot.
// ---------------------------------------------------------------------------
constexpr int kItemHalves = 4;                                  // four contiguous K quarters per page
constexpr int kHalfSteps = kSliceSteps / kItemHalves;           // 14 K-steps per item
constexpr uint32_t kHalfPageBytes = kPageBytes / kItemHalves;   // 3584 = steps [14 h, 14 h + 14) of a page
constexpr int kRingGroups = kProducerWarps;                     // producer p owns consumer warps 2p and 2p+1
constexpr int kWarpsPerRingGroup = kConsumerWarps / kRingGroups;// 2 consumers observe every group phase
constexpr int kSlotsPerWarp = 3;                                // group pipeline depth: current + two prefetched items
constexpr int kRingSlots = kRingGroups * kSlotsPerWarp;         // 12 grouped stages
constexpr uint32_t kMemberFullItemBytes = 2u * kHalfPageBytes;  // 7168: one member's LDSM-native 16-row quarter
constexpr uint32_t kGroupHalfItemBytes = uint32_t(kWarpsPerRingGroup) * kHalfPageBytes; // 7168, lo unit
constexpr uint32_t kRingSlotBytes = uint32_t(kWarpsPerRingGroup) * kMemberFullItemBytes; // 14336
constexpr int kTailSegments = 4;                              // four diagonal K segments per four-row tail
constexpr int kTailItems = 1;                                 // one complete diagonal tile per group
constexpr int kTailSteps = kSliceSteps / kTailSegments;        // 14 K16 steps, four live output columns
constexpr uint32_t kTailWarpItemBytes = uint32_t(kTailSteps) * 512u; // 7168: four rows x K896, lossless
constexpr uint32_t kTailGroupItemBytes = kWarpsPerRingGroup * kTailWarpItemBytes; // 14336
constexpr uint32_t kTailTaskBytes = kTailItems * kRingGroups * kTailGroupItemBytes; // 57344, four vocab rows
constexpr uint32_t kRingBytes = uint32_t(kRingSlots) * kRingSlotBytes;           // 172032 B
static_assert(kConsumerWarps % kRingGroups == 0 && kWarpsPerRingGroup == 2,
              "each producer-owned ring group has two consumer warps");
static_assert(kSliceSteps % kItemHalves == 0 && kPageBytes % kItemHalves == 0 && kHalfPageBytes == uint32_t(kHalfSteps) * 32u * 8u,
              "an item is a whole number of contiguous K-steps of the page");
static_assert(kSliceSteps % kTailSegments == 0 && kTailSteps == kHalfSteps &&
              kTailSegments * kRowsPerTailTask == 16 && kTailGroupItemBytes <= kRingSlotBytes,
              "four diagonal segments cover the complete warp K slice");
static_assert((kGroupHalfItemBytes & 127u) == 0u && (kRingSlotBytes & 127u) == 0u &&
              (kTailWarpItemBytes & 127u) == 0u && 2u * kTailTaskBytes == kUnitBytes,
              "group payloads and ring slots are 128-B aligned");
__host__ __device__ constexpr int ring_group(int warp) { return warp / kWarpsPerRingGroup; }
__host__ __device__ constexpr int ring_member(int warp) { return warp % kWarpsPerRingGroup; }
__host__ __device__ constexpr int group_ring_slot(int group, int k) {
  return group * kSlotsPerWarp + k % kSlotsPerWarp;
}
__host__ __device__ constexpr int ring_slot(int warp, int k) {
  return group_ring_slot(ring_group(warp), k);
}
__host__ __device__ constexpr uint32_t ring_parity(int k) { return uint32_t(k / kSlotsPerWarp) & 1u; }

// ---------------------------------------------------------------------------
// Records: one aligned 8 B scalar {ordered key, full epoch}, published and polled with matching
// st/ld.relaxed.sys.b64 operations so payload and epoch are observed together. The inbox source slot supplies rank.
// ---------------------------------------------------------------------------
constexpr int kRecBytes = 8;

// ---------------------------------------------------------------------------
// Per-rank arena (one VMM fabric allocation, mapped by every peer). Byte offsets.
// ---------------------------------------------------------------------------
namespace arena {
constexpr size_t kCounters      = 0x000000;   // 64 x 128 B monotonic counters (line kCntLocal is the only one used)
constexpr size_t kCounterLine   = 128;
constexpr size_t kEpoch         = 0x002000;   // u32[kGrid] per-CTA launch counters
constexpr size_t kLocalTop1Key  = 0x002480;   // u32: the rank's running top-1 key of the current call (0 between calls)
constexpr size_t kInbox         = 0x024000;   // [2 parity][kWorld src][kQ row] x 8 B exchange records (peer-written)
constexpr size_t kArenaBytes    = 0x200000;   // 2 MiB (VMM rounds to its granularity)
static_assert(kEpoch + size_t(kGrid) * 4 <= kLocalTop1Key && (kLocalTop1Key & 3) == 0 && kLocalTop1Key + 4 <= kInbox,
              "epoch counters and the rank-key word fit");
static_assert(kRecBytes == int(sizeof(uint64_t)) && (kInbox & 127u) == 0u,
              "compact records are aligned scalar b64 accesses");
static_assert(size_t(kWorld) * kQ * kRecBytes == 128, "one compact parity bank is one 128-byte line");
static_assert(kInbox + size_t(2) * kWorld * kQ * kRecBytes <= kArenaBytes, "inbox fits");
__host__ __device__ constexpr size_t inbox_off(uint32_t epoch, int src, int row) {
  return kInbox + ((size_t(epoch & 1u) * kWorld + src) * kQ + row) * kRecBytes;
}
}  // namespace arena

// Counter id (u32 index of the 128 B line inside arena::kCounters). Monotonic, never reset: kGrid arrivals per
// epoch, so the arrival that observes kGrid * epoch - 1 belongs to the last CTA of the call.
enum CounterId : int {
  kCntLocal = 1,
};

// ---------------------------------------------------------------------------
// Kernel arguments: x (the rows the draft step selects from), residual, norm_gamma, lm_head pages (packed at setup),
// row_sel -> token, hidden_norm, top_logit. The argument block is shared with the eight-row verify form; its
// draft_tokens / accept_override / accept_len members are nullptr in this module. Device words are read on the
// device (graph-replay safe).
// ---------------------------------------------------------------------------
struct HeadArgs {
  int rank;
  int rows;                          // rows of x (row_sel - 1 is clamped into [0, rows))
  uint8_t* peers[kWorld];            // arena bases (peers[rank] == local)
  const __nv_bfloat16* x;            // [rows][kH]
  const __nv_bfloat16* residual;     // [1][kH], added to the selected row (the all-zero row of the draft step)
  const __nv_bfloat16* gamma;        // [kH] raw Gemma weight of the final norm (applied as 1 + gamma)
  const uint8_t* pages;              // kPagesBytes lossless stream image built at setup (head_pack.cu)
  const int32_t* row_sel;            // device word: the selected row is row_sel - 1
  const int32_t* draft_tokens;       // verify form only (nullptr)
  const int32_t* accept_override;    // verify form only (nullptr)
  int32_t* predict;                  // [kQ] token: the global argmax, identical on all ranks
  int32_t* accept_len;               // verify form only (nullptr)
  __nv_bfloat16* hidden_norm;        // [kQ][kH] the normalized selected row (bit-identical on all ranks)
  float* top_logit;                  // [kQ] FP32(B(logit[predict]))
};
static_assert(sizeof(HeadArgs) == 224, "HeadArgs ABI");

}  // namespace m3
