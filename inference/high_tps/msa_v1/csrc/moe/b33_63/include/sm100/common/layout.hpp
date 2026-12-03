#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda.h>

#include "include/sm100/common/params.hpp"

// Launch geometry, shared/tensor memory, private arena layout and launch
// arguments, shared by the kernel and the host plan.
namespace moe_b33_63::kernels {
// The grid is device sized (one CTA per SM, read from the device at plan
// time; the combine kernel runs a multiple of it). The route kernel's first
// kMinRouted CTAs have stage-1 roles; in the FC1 kernel the last kShared CTAs
// run the shared up/gate and the others (at least kMinRouted) stream routed
// units; the FC2 kernel splits its grid by fc2_routed_ctas. kGrid is the
// minimum grid the host requires to be co-resident (the route kernel's
// cooperative launch). Every group splits into 6 FC1 units (64 gate + 64 up
// rows, full K) and 8 FC2 units (768 output rows, full K384).
constexpr int kMinRouted = 128, kShared = 18, kGrid = kMinRouted + kShared;
// The route kernel's routed CTAs are CTAs 0..kStreamCtas-1; its stage-1 CTAs
// L2-prefetch the first units of FC1 tickets 0..kStreamCtas-1
// (kFirstWaveGroups). The FC2 kernel splits its grid by fc2_routed_ctas.
constexpr int kStreamCtas = kMinRouted - 2;
constexpr int kFc1Units = I / 64, kFc2Rows = 768, kFc2Units = H / kFc2Rows;
constexpr int kFc2UnitPages = kFc2Rows / 256;
constexpr int kConsumers = 256, kProducers = 128, kThreads = 384;
constexpr int kSmemBytes = 232448;
static_assert(kSmemBytes == 227 * 1024 && kFc1Units == 6 && kFc2Units == 8 && kFc2UnitPages == 3);
// A group holds up to eight routes of one expert in token order; an expert
// with n routes forms ceil(n/8) groups. The bound is reached with 128 active
// experts, each holding one route or a remainder of a full group, plus the
// full groups of the remaining routes.
// Width buckets: an expert with n routes splits into groups of its split
// width w = 8 (n <= 8), 16 (n <= 16) or 32 (more): ceil(n/w) groups, one pass
// over its weights per group. A group's MMA width N is the bucket of its own
// size (a remainder group may be narrower). The N8 bound above still bounds
// the groups.
constexpr int kWideN = 2 * kChunk, kMaxWidth = 4 * kChunk;
__host__ __device__ constexpr int width_bucket(int n) {
  return n <= kChunk ? kChunk : n <= kWideN ? kWideN : kMaxWidth;
}
constexpr int kMaxGroups = (kMaxRoutes + 7 * E) / 8;
static_assert(kMaxGroups == 368 &&
              kMaxGroups < 8192); // group ids: 16-bit tables, 13-bit unit field
// Router jobs: 16 experts x one K512 split, looping over the token chunks of
// this rank's data-parallel group.
// The router jobs, the critical path of stage 1, run on the first-launched
// CTAs 0..95; CTAs kPackBase.. (96..127) pack this group's call tokens
// (op_input_pack.cuh).
constexpr int kRouterSplits = 12, kRouterJobs = (E / 16) * kRouterSplits, kRouterBase = 0;
constexpr int kPackBase = kRouterBase + kRouterJobs, kPackCtas = 32;
static_assert(kPackBase + kPackCtas == kMinRouted && kStreamCtas > kPackBase &&
              kStreamCtas <= kMinRouted);
// Route selection runs on the producers of router CTAs kSelectBase.. (done
// with their token chunks long before the router records exist), not on the
// pack CTAs 96..127: the route records crossing to the peer never queue
// behind the packed rows' stores to the peer. A rank selects the tokens it
// routes: with the router split (a group of at least two chunks) its chunks
// q, q + 4, ... (at most kMaxGroupTokens / 4 = 64 tokens); without the split
// (one chunk) all eight tokens. Select CTA kSelectBase + s takes token s % 8
// of the rank's chunks s / 8 and s / 8 + kSelectChunkStride, one of each
// router pass, in pass order (round x = the pass): the selections after the
// last pass, on the call's critical path, run the selection code the CTA's
// first round has already fetched (once-per-call code is fetched cold).
constexpr int kSelectRounds = 2, kSelectChunkStride = 4;
constexpr int kSelectCtas = kMaxGroupTokens / GROUP_RANKS / kSelectRounds;
constexpr int kSelectBase = kRouterBase + kRouterJobs - kSelectCtas;
static_assert(kSelectBase >= kRouterBase && kSelectCtas == 32 &&
              kSelectCtas == kChunk * kSelectChunkStride);
// The group token selected in round x on CTA `role` by group rank q (-1:
// none; may lie beyond the group).
__host__ __device__ constexpr int select_index(int role, int q, bool split, int x) {
  return role < kSelectBase || role >= kSelectBase + kSelectCtas ? -1
         : split                                                 ? kChunk * (q + GROUP_RANKS *
                                     ((role - kSelectBase) / kChunk + kSelectChunkStride * x)) +
                       (role - kSelectBase) % kChunk
         : x == 0 && role - kSelectBase < kChunk ? role - kSelectBase
                                                 : -1;
}
// The input pack, in pack items: this rank's group's call tokens only (item
// i is token group_begin + i, rows local at entry); the peer group's tokens
// arrive packed from the peer rank. Items p + kPackCtas r (r < kPackCtaRounds)
// on pack CTA 96 + p from the start of the call, by all 384 of its threads (a
// pack CTA has no other stage-1 role): every token of the group, so no pack
// waits for the router passes. Every pack row is bulk-copied into shared
// memory at the call's entry (kPackRows), so no round waits for its row's
// load. The shared CTAs pack nothing.
constexpr int kPackCtaRounds = kMaxGroupTokens / kPackCtas;
static_assert(kPackCtaRounds * kPackCtas == kMaxGroupTokens && kPackCtaRounds == 8);
// A packed row: shared input values and scales, routed input values and
// scales.
constexpr int kPackedRowBytes = H + H / 32 + H / 2 + H / 16;

// ---- Control region of every CTA (bytes 0..8191) ----
constexpr int kTmemSlot = 0, kGeneration = 8;
// A router CTA's completed router passes (int, written by its consumer thread
// 0 after each pass, zeroed at entry): its route selection starts once the
// pass of its token's chunk is done.
constexpr int kRouterPassesDone = 4;
// Routed barriers. Ring slots: EMPTY (MMAs retired), LOADED (values landed),
// RAW (scale panel landed), SCALED (native scales resident in TMEM).
constexpr int kRingSlots = 3;
constexpr int kBarEmpty = 16, kBarLoaded = kBarEmpty + 8 * kRingSlots;
constexpr int kBarRaw = kBarLoaded + 8 * kRingSlots, kBarScaled = kBarRaw + 8 * kRingSlots;
// Two accumulator buffers alternate between work units: FULL (unit MMAs
// complete) and FREE (drained by the epilogue warps).
constexpr int kBarAccFull = kBarScaled + 8 * kRingSlots, kBarAccFree = kBarAccFull + 16;
// Once per call: groups built (kBarGroups, reserved), router weight pages
// landed, router token buffers full (one write-once buffer per token chunk
// this rank routes: no producer ever waits for a pass to free one), router
// pages retired. A rank routes at most eight chunks (a group of one chunk is
// routed by each of its ranks; from two chunks the group's chunks are split
// over its four ranks, at most 32 chunks: 32 / 4 = 8), in passes of up to
// four (kRouterPass4).
constexpr int kRouterPassChunks = 2, kRouterBuffers = 8;
static_assert((kMaxGroupTokens / kChunk + GROUP_RANKS - 1) / GROUP_RANKS <= kRouterBuffers);
constexpr int kBarGroups = kBarAccFree + 16, kBarRouterPage = kBarGroups + 8;
constexpr int kBarXFull = kBarRouterPage + 16;
constexpr int kBarRouterRetired = kBarXFull + 8 * kRouterBuffers;
static_assert(kBarRouterRetired + 8 <= 256);
constexpr int kGroupTotal = 256, kScanTotals = 260;
// Dynamic stage-2 schedule (bytes 288..511): the producer thread claims
// tickets one unit ahead and publishes them through a four-entry unit queue.
// FULL: ticket written (count 1); EMPTY: read by the two scale formatter
// warps, the MMA issuer and the four epilogue warps (count 7). The FC1 units
// alone (then one end marker) also go through a four-entry stager queue,
// read by the four FC1 B stager warps (count 4).
constexpr int kFormatters = 2;
constexpr int kQueueDepth = 4, kQueueReaders = kFormatters + 1 + 4, kStagerReaders = 4;
constexpr int kBarUnitFull = 288, kBarUnitEmpty = kBarUnitFull + 8 * kQueueDepth;
// FC1 B chunk buffers (kFc1Buffers, chunk c of the CTA's sequence in buffer
// c % kFc1Buffers): READY (staged, to the MMA issuer) and FREE (the chunk's
// MMAs retired, to the epilogue). One phase per use of the buffer.
constexpr int kFc1Buffers = 3;
constexpr int kBarB = kBarUnitEmpty + 8 * kQueueDepth, kBarBFree = kBarB + 8 * kFc1Buffers;
// FC2 B operand double buffer (by FC2 unit ordinal): READY (scales stored),
// COPY (intermediate values landed) and FREE (the unit's MMAs retired).
constexpr int kBarFc2B = kBarBFree + 8 * kFc1Buffers, kBarFc2Copy = kBarFc2B + 16;
constexpr int kBarFc2Free = kBarFc2Copy + 16, kUnitQueue = kBarFc2Free + 16;
// Once per call: the own-first groups (this group's experts) are known.
constexpr int kBarGroupsOwn = kUnitQueue + 4 * kQueueDepth;
// Once per call: every call token's packed input (FC1 B source) is published.
constexpr int kBarInputs = kBarGroupsOwn + 8;
// The stager queue's codes (int[4]).
constexpr int kStagerQueue = kBarInputs + 8;
static_assert(kStagerQueue + 4 * kQueueDepth <= 512 && kBarGroupsOwn % 8 == 0);
// The route selection scratch, the per-expert token masks and the route ids
// of group construction are read in stage 1 only: they live in ring slot 2
// (kSelectScratch below). The route weights are read from the route records.
constexpr int kGroupExpert = 512;              // u8[368]
constexpr int kGroupSize = kGroupExpert + 384; // u8[368]
constexpr int kGroupN = kGroupSize + 384;      // u8[368]: 8, 16 or 32
constexpr int kGroupFirst = kGroupN + 384;     // u16[368]: first slot
// Route slots of the groups, packed: group g's routes (t*4+k) are slots
// group_first(g) .. + group_size(g) - 1 of one u16[2048] list.
constexpr int kGroupRoutes = kGroupFirst + 2 * 384; // u16[2048]: route t*4+k
static_assert(kMaxGroups <= 384);
// Group construction: per-warp ballots of the experts this rank's group
// selected, and their count (the own-first groups).
constexpr int kOwnBallot = kGroupRoutes + 2 * kMaxRoutes, kOwnGroups = kOwnBallot + 16;
static_assert(kGroupFirst % 2 == 0 && kOwnBallot % 4 == 0);
// Set by the epilogue once this CTA's routed units are drained: the combine
// pushers then poll at the drained rate (push_fast).
constexpr int kStage2Done = kOwnGroups + 4;
// Group construction: this group's tokens whose route records are adopted.
constexpr int kOwnAdopted = kStage2Done + 4;
// Reserved combine push slots (the pusher groups' claims are at kPushSlots).
constexpr int kPushGroups = 4;
constexpr int kPushNext = kOwnAdopted + 4, kPushClaim = kPushNext + 4;
// Set by the FC2 kernel's TMA producer once it has claimed a ticket of the
// call's last FC2 pass or past it (the stream is ending), and on a shared CTA
// when its pushes start: the combine pushers then poll at the drained rate.
constexpr int kTail = kPushClaim + 4 * kPushGroups;
// Group construction: per expert, the group of its first split and the base
// of its further splits (group of split s >= 1 is base + s), u16[128] each.
constexpr int kExpertGroup0 = kTail + 4, kExpertGroupN = kExpertGroup0 + 2 * E;
static_assert(kExpertGroup0 % 2 == 0);
// The combine push area (kPushOrder .. kBarStagerFull, sized for
// kMaxPushSegments segments per pusher group): the pusher groups' claim slots
// (kPushSlots), then the last-pass claim order (kLastPassOrder, below).
constexpr int kMaxPushSegments = 32;
static_assert(kFc2Units * kMaxTokens <= kMaxPushSegments * kMinRouted);
constexpr int kPushOrder = (kExpertGroupN + 2 * E + 3) & ~3;
// The push ticket each of a CTA's kPushGroupsMax (six) pusher groups claimed
// last.
constexpr int kPushGroupsMax = kThreads / 64, kPushSlots = kPushOrder;
// The stager queue's FULL (count 1) and EMPTY (count kStagerReaders) barriers.
constexpr int kBarStagerFull = (kPushOrder + 4 * 2 * kMaxPushSegments * kPushGroups + 7) & ~7;
constexpr int kBarStagerEmpty = kBarStagerFull + 8 * kQueueDepth;
static_assert(kBarStagerEmpty + 8 * kQueueDepth <= 8192);
// The claim order of the call's last FC2 pass (FC1 kernel: of its last claim
// wave; u16[group_total()]: the groups by width, N32 first, then N16, then
// N8, each in claim order), built by the epilogue warps at the start of the
// kernel's stream in the push area past the claim slots, its once-per-call
// barrier (READY, count 1) and the builder's four warp totals.
constexpr int kLastPassOrder = (kPushSlots + 4 * kPushGroupsMax + 15) & ~15;
constexpr int kBarLastPassOrder = (kLastPassOrder + 2 * kMaxGroups + 7) & ~7;
constexpr int kLastPassTotals = kBarLastPassOrder + 8;
static_assert(kLastPassTotals + 16 <= kBarStagerFull && kBarLastPassOrder % 8 == 0);
// Shared barriers.
constexpr int kSgSlots = 3;
constexpr int kSgFull = 16, kSgEmpty = kSgFull + 8 * kSgSlots;
constexpr int kSdPages = 3;
constexpr int kSdFull = kSgEmpty + 8 * kSgSlots, kSdEmpty = kSdFull + 8 * kSdPages;
constexpr int kSdLoaded = kSdEmpty + 8 * kSdPages, kSdScales = kSdLoaded + 8;
// TILE completes once per shared down job (the job's MMAs have read its token
// rows and scales).
constexpr int kSdTile = kSdScales + 8;
constexpr int kSharedBridge = 1024;
static_assert(kSdTile + 8 <= kSharedBridge && kSharedBridge + 1024 * 4 <= 8192);

// ---- Routed CTA payload ----
// A three-slot ring of uniform 54 KiB pages streams every weight page: an
// FC1 unit is eight K768 pages of 64 gate + 64 up rows, an FC2 unit three
// K384 pages of 256 rows (128 row pairs, below). Each page holds its values,
// then its raw scale panel (128 x 48 or 256 x 24 bytes).
constexpr int kPageValues = 49152, kPageScales = 6144, kPageBytes = kPageValues + kPageScales;
constexpr int kFc2PagePanel = 256 * 128; // SW128 panel bytes of one FC2 page
// An FC2 page as 128 row pairs of three 128-byte lines each (kFc2PairLine:
// one line of every pair).
constexpr int kFc2PairLine = 128 * 128;
static_assert(3 * kFc2PairLine == kPageValues && 2 * (I / 2) == 3 * 128);
// The page as loaded: 128 row pairs in sixteen groups of eight (one
// contiguous 3 KiB block of the weights each, loaded with its 24 lines
// together): SW128 atom (g, l) at 1 KiB (3 g + l) holds line l of pairs
// 8g..8g+7, so line l of every pair is a K-major SW128 operand at 1 KiB l
// with eight-row atoms 3 KiB apart (op_routed.cuh issue_page_pre).
constexpr int kFc2LineAtom = 1024, kFc2GroupStride = 3 * kFc2LineAtom;
static_assert(16 * kFc2GroupStride == kPageValues);
static_assert(kFc2PagePanel + 256 * 64 == kPageValues && 256 * (I / 16) == kPageScales);
constexpr int kFc1UnitPages = H / 768;
constexpr int kRing = 8192;
// Native 32x128b scale panels of a slot, the sources of tcgen05.cp: built
// in place over the slot's raw scale panel (same size), once both formatter
// warps have read it.
constexpr int kNativeBytes = 12 * 512;
static_assert(kNativeBytes == kPageScales);
// FC1 B operand: three 12 KiB buffers, chunk c of the CTA's sequence in
// buffer c % 3. An N8 group's token rows fill two chunks as its two K halves
// (K 3072h..3072h+3071), an N16 group's four chunks in K quarters, an N32
// group's eight chunks in K eighths (one per page). A chunk is K-major SW128
// like the A operand, page by page (op_routed_epilogue.cuh): page pp of the
// chunk at pp (N / 8) 3 KiB, its eight-column atoms 3 KiB apart, three K256
// panels 1 KiB apart each. The scale words go to tensor memory through a
// shared-memory staging slot (kFc1ScaleStage; resident over the whole K: lane
// n holds column n).
constexpr int kFc1Quarters = 4, kFc1QuarterPages = kFc1UnitPages / kFc1Quarters;
constexpr int kFc1QuarterChunks = (H / 32) / kFc1Quarters; // 16-byte K chunks per row
constexpr int kFc1Block = kFc1QuarterChunks * 128, kFc1QuarterBytes = 2 * kFc1Block;
static_assert(kFc1QuarterPages == 2 && kFc1QuarterChunks == 48 && kFc1Block == 6144);
constexpr int kFc1Input = kRing + kRingSlots * kPageBytes;
// FC1 B chunks per unit and the bytes per N8 column block of a chunk, by
// width.
__host__ __device__ constexpr int fc1_chunks(int width) { return width / 4; }
__host__ __device__ constexpr int fc1_block(int width) {
  return (H / 32 / fc1_chunks(width)) * 128;
}
static_assert(fc1_block(kWideN) == kFc1Block &&
              fc1_block(kMaxWidth) * kMaxWidth / kChunk == kFc1QuarterBytes &&
              fc1_chunks(kMaxWidth) == kFc1UnitPages);
// FC2 B operand: two buffers of up to 32 intermediate rows in the K-major,
// non-swizzled canonical layout (16-byte chunk c of column n at c*128 + n*16
// within an N8 block; an N16 operand is two N8 blocks kFc2Block apart, N32
// four).
constexpr int kFc2Block = kChunk * (I / 2);
constexpr int kFc2Input = kFc1Input + kFc1Buffers * kFc1QuarterBytes;
constexpr int kFc2InputStride = (kMaxWidth / kChunk) * kFc2Block;
static_assert(kFc2Block == 1536 && kFc2InputStride == 6144);
// The FC1 B stager's scale staging slot (one chunk's 96 16-byte pieces of
// K64 scale words, column n's at n * 1536 / N, written and read within the
// chunk's store) over FC2 B buffer 1, which the FC1 kernel never uses (it
// runs no FC2 unit).
constexpr int kFc1ScaleSlot = 1536, kFc1ScaleStage = kFc2Input + kFc2InputStride;
static_assert(2 * kFc1ScaleSlot <= kFc2InputStride && kFc1ScaleStage % 16 == 0 &&
              kFc1ScaleSlot == 32 * 48);
// The FC1 B stager's token list of the unit it stages (u16[kMaxWidth]: column
// n's call token, kMaxTokens past the group; two lists by unit parity), then
// the first unit's size (reserved), after the scale staging slots in the same
// FC2 B buffer 1.
constexpr int kStagerList = kFc1ScaleStage + 2 * kFc1ScaleSlot,
              kStagerSize = kStagerList + 4 * kMaxWidth;
static_assert(kStagerSize + 4 <= kFc2Input + 2 * kFc2InputStride && kStagerList % 16 == 0);
// FC1 accumulators of one unit, per epilogue warp (its lane quadrant holds
// the gate and up rows of its sixteen channels, see the RoutedFc1Value map):
// [column][lane] with a padded column stride (a quarter-warp reading 16-byte
// runs of eight columns hits 32 distinct banks), for the gate/up pairing, in
// rounds of kBridgeCols columns; warp w's bridge at w kBridgeWarp floats.
constexpr int kBridgeCols = kChunk, kBridgeStride = 32 + 4,
              kBridgeWarp = kBridgeCols * kBridgeStride;
constexpr int kBridge = kFc2Input + 2 * kFc2InputStride;
// Room for the scale panels of the two FC2 B buffers after the bridge (the
// cp-format source of tcgen05.cp.32x128b: three 512-byte panels per buffer,
// row n = column n's scale words {2k, -, 2k + 1, -} of panel k): the FC2
// kernel keeps its panels at kFc2KernelPanels (below), the FC1 kernel its
// PANEL / EMPTY_LO barriers past this area.
constexpr int kFc2PanelBytes = 3 * 512;
constexpr int kFc2Panels = (kBridge + 4 * kBridgeWarp * 4 + 127) & ~127;
static_assert(kFc2Panels + 2 * kFc2PanelBytes <= kSmemBytes);
// An FC1 ring page's values land as two loads: K256 panels 0-1 (32 KiB,
// each row's first 256 bytes, eight-row atoms 2 KiB apart) on the slot's
// PANEL barrier, then panel 2 (16 KiB, atoms 1 KiB apart) on its LOADED
// barrier, so the page's first eight MMAs run while panel 2 still lands. Its
// first eight MMAs also commit the slot's EMPTY_LO barrier: the producer
// requests the next FC1 page's panels 0-1 into the slot once they retire,
// while panel 2 may still be read, and its panel 2 and scales once EMPTY
// (every MMA of the page) completes. FC1 kernel only (every page of a slot
// there is an FC1 page, so a page's use of its slot is also its PANEL and
// EMPTY_LO phase).
constexpr int kFc1LoBytes = 2 * kPageValues / 3, kFc1HiBytes = kPageValues / 3;
constexpr int kBarPanel = kFc2Panels + 2 * kFc2PanelBytes, kBarEmptyLo = kBarPanel + 8 * kRingSlots;
static_assert(kFc1LoBytes == 32768 && kFc1HiBytes == 16384 && kBarPanel % 8 == 0 &&
              kBarEmptyLo + 8 * kRingSlots <= kSmemBytes);
// A pack CTA's BF16 input rows (12 KiB each, one per round), bulk-copied at
// entry into ring slots 0-1 (write-once barriers: the router token-buffer
// barriers, unused on a pack CTA).
constexpr int kPackRowBytes = H * 2, kPackRows = kRing;
static_assert(kPackRows + kPackCtaRounds * kPackRowBytes <= kRing + 2 * kPageBytes &&
              kPackCtaRounds <= kRouterBuffers && kPackRows % 128 == 0);
// A packed row crosses to the peer from a staging copy in shared memory as
// whole 16-byte pieces: two buffers (alternate rounds) over the FC2 B buffer
// and bridge area, which the route kernel does not use otherwise.
constexpr int kPackStage = kFc2Input;
static_assert(kPackStage + 2 * kPackedRowBytes <= kSmemBytes && kPackedRowBytes % 16 == 0 &&
              kPackStage % 16 == 0);
static_assert(kBridge + 4 * kBridgeWarp * 4 <= kSmemBytes && kBridge % 16 == 0 &&
              (kBridgeStride * 4) % 16 == 0 && kBridgeStride % 32 == 4 &&
              (kBridgeWarp * 4) % 16 == 0);
// Stage-1-only tables in ring slot 2, which the router does not use (its pages
// and token buffers end below it, its partials lie above the ring): on a
// route-selection CTA the selection scratch (f32 raw[128], score[128]); on the
// builder CTA the per-expert token masks of group construction
// (u64[kMaxTokens / 64][E], word-major: the 32 lanes of a warp reading one word
// of 32 experts hit distinct banks), the route ids (each token's 16-byte route
// record, below), and per (word, expert) the exclusive prefix counts of this
// group's / the other group's routes of the expert in the earlier words
// (u32[kMaxTokens / 64][E]: own | other << 16) and per expert its own and total
// route counts (u32[E]: own | all << 16), so a route's slot takes one mask word
// instead of a pass over all of them.
constexpr int kStage1Scratch = kRing + 2 * kPageBytes;
constexpr int kSelectScratch = kStage1Scratch, kExpertMask = kSelectScratch;
constexpr int kMaskWords = kMaxTokens / 64; // 64-bit mask words per expert
// The route ids are kept as the whole 16-byte route record of each token
// (only the ids are read back): its flag-in-data load must stay one 16-byte
// access, which a narrower use would let the assembler split.
constexpr int kRouteIds = kExpertMask + 8 * kMaskWords * E;
constexpr int kMaskPrefix = kRouteIds + 16 * kMaxTokens,
              kExpertCounts = kMaskPrefix + 4 * kMaskWords * E;
static_assert(kSelectScratch + 8 * E <= kRouteIds && kStage1Scratch % 8 == 0 &&
              kRouteIds % 16 == 0 && kMaskPrefix % 16 == 0 &&
              kExpertCounts + 4 * E <= kRing + 3 * kPageBytes);
// Group construction: this group's tokens of each 64-bit mask word (u64[8]),
// written once, so the once-per-call loops read them instead of each
// inlining the 64-bit bound arithmetic.
constexpr int kOwnWords = kExpertCounts + 4 * E;
static_assert(kOwnWords % 8 == 0 && kOwnWords + 8 * kMaskWords <= kRing + 3 * kPageBytes);
// Group construction: the four producer warps' totals of the claim-order
// scan (build_groups), after the own words.
constexpr int kScanTotalsC = kOwnWords + 8 * kMaskWords;
static_assert(kScanTotalsC % 16 == 0 && kScanTotalsC + 16 <= kRing + 3 * kPageBytes);
static_assert(kRing % 1024 == 0 && kPageBytes % 1024 == 0 && kPageValues % 1024 == 0 &&
              kFc1Input % 1024 == 0 && kFc2Input % 1024 == 0);
// Router jobs stage two 16-expert weight pages and one buffer per token chunk
// in ring slots 0-1, and the warp partials of a pass above the ring
// (kRouterPartials).
constexpr int kRouterStride = 260; // floats; 260 = 4 mod 32
constexpr int kRouterK = 256, kRouterWeightPage = 16 * kRouterStride * 4;
// The router weights land as 16 rows of both pages' K512 (one 2 KiB copy per
// row), 520 floats apart (520 = 8 mod 32: a warp's two row halves eh still
// read distinct banks); the same bytes as the two 16-row pages.
constexpr int kRouterRowStride = 2 * kRouterK + 8;
static_assert(16 * kRouterRowStride * 4 == 2 * kRouterWeightPage && kRouterRowStride % 32 == 8);
// A chunk's token buffer holds the eight tokens' BF16 codes of every K of the
// two pages, 16 bytes per K: [page][k][t0..t7]. The buffers lie
// kRouterXStride apart (64 bytes past a multiple of 128): a pass's four
// chunks' 64-byte runs of one K step then fill both halves of the banks in
// two wavefronts instead of sharing one half in four.
constexpr int kRouterXBuffer = 2 * kRouterK * 16, kRouterXStride = kRouterXBuffer + 64;
constexpr int kRouterX = kRing + 2 * kRouterWeightPage; // [buffer][page][k]
static_assert(kRouterX + kRouterBuffers * kRouterXStride <= kRing + 2 * kPageBytes &&
              kRouterXStride % 128 == 64);
static_assert(kRouterWeightPage % 16 == 0 && kRouterX % 16 == 0);
// Warp partials of up to four token chunks reduced in one pass (kRouterPass4),
// in the FC1 B buffer area (unused by the route kernel otherwise), not in
// ring slot 2: its route selection scratch is written while the last pass
// still runs.
constexpr int kRouterPass4 = 2 * kRouterPassChunks;
// Select round x is router pass x (select_index): the rank's chunk c is in
// pass c / kRouterPass4.
static_assert(kSelectChunkStride == kRouterPass4 && kRouterBuffers == kSelectRounds * kRouterPass4);
constexpr int kRouterPartials = kFc1Input;
static_assert(kRouterPartials + kRouterPass4 * 8 * 128 * 4 <= kFc2Input);
// A group holds at most kMaxGroupTokens / kChunk = 32 chunks.
static_assert(kMaxGroupTokens % kChunk == 0);

// The FC1 kernel's routed tensor memory columns: two 64-column accumulator
// buffers (an FC1 unit uses one: a single-tile unit its first N columns, a
// tile pair N columns per tile), the resident FC1 input scales (96 K64 groups
// at two-column spacing; lane n of every lane group holds column n, so N8,
// N16 and N32 share them), 32 columns it does not use (kFc2Sfb ..
// kSfaBank - 1), then one 48-column weight-scale bank per ring slot.
constexpr int kAccBuffer = 2 * kMaxWidth;
constexpr int kAcc = 0, kFc1Sfb = 2 * kAccBuffer, kFc2Sfb = kFc1Sfb + 2 * (H / 64);
constexpr int kFc2SfbStride = 16, kSfaBank = kFc2Sfb + 2 * kFc2SfbStride;
static_assert(kFc1Sfb == 128 && kFc2Sfb == 320 && kSfaBank == 352 &&
              kSfaBank + kRingSlots * 48 <= 512 && 6 * kChunk <= kAccBuffer &&
              6 * kWideN <= 2 * kAccBuffer && 6 * kMaxWidth <= kFc2Sfb && kMaxWidth <= 32);
// The FC2 kernel's routed tensor memory (it never holds FC1 input scales):
// two accumulator buffers of six accumulators of up to kMaxWidth columns
// (0..191, 192..383), so every FC2 unit, wide or not, drains from one buffer
// while the next unit's MMAs fill the other; the two FC2 B input scale
// buffers; then two 48-column weight-scale banks by page parity (page p's
// bank is reused by page p + 2 once page p's MMAs have retired).
constexpr int kFc2AccBuffer = 6 * kMaxWidth;
constexpr int kFc2KernelSfb = 2 * kFc2AccBuffer, kFc2KernelSfaBank = kFc2KernelSfb + 2 * kFc2SfbStride;
static_assert(kFc2AccBuffer == 192 && kFc2KernelSfb == 384 && kFc2KernelSfaBank == 416 &&
              kFc2KernelSfaBank + 2 * 48 <= 512);

// ---- Shared CTA payload ----
// Eighteen shared up/gate CTAs (FC1 kernel): part j = s / 6 of the call's
// tokens (three parts of whole chunks) and block b = s % 6 of the work. CTA s
// owns the 64-channel block b (two MXFP8 scale groups, so its quantization
// stays CTA-local; 64 gate + 64 up rows fill the M128 tile, no zero rows) for
// token part j, in waves of at most kWaveTokens tokens (N = the wave's
// tokens). Down runs on the FC2 kernel's shared down CTAs (shared down below).
constexpr int kGuBlocks = 6, kSharedParts = kShared / kGuBlocks, kGuChannels = I / kGuBlocks;
constexpr int kSharedRows = H / kGuBlocks, kSharedTiles = kSharedRows / 128;
static_assert(kSharedParts == 3 && kGuChannels == 64 && kSharedTiles == 8);
// Token part j of a call of T tokens: whole chunks, [part_first(j), part_first(j + 1)).
__host__ __device__ constexpr int part_first(int j, int tokens) {
  return kChunk * ((j * (tokens / kChunk)) / kSharedParts);
}
// The most tokens of any part (the B box rows of the shared TMA maps).
__host__ __device__ constexpr int part_max(int tokens) {
  return kChunk * ((tokens / kChunk + kSharedParts - 1) / kSharedParts);
}
static_assert(part_max(kMaxTokens) <= 3 * 64 && part_max(kMinTokens) == 8);
// Shared up/gate: three slots of two K128 pages: 128 weight rows (64 gate,
// 64 up), the token rows, then native weight and input scale panels.
constexpr int kSgPages = 2, kSgItems = H / 128 / kSgPages;
// The shared expert runs the call's tokens in waves of at most kWaveTokens
// (one pass over the CTA's weights per wave): N = the wave's tokens. A token
// part holds at most part_max(kMaxTokens) = 176 tokens (two waves).
constexpr int kWaveTokens = 96, kWaveLanes = kWaveTokens / 32;
// Per slot: two A pages, two B pages of the wave's T rows ([page][T][128 B],
// page stride T*128), one native SFA and one native SFB panel per page.
// Native SFB lane l carries wave tokens l, l+32 and l+64.
constexpr int kSgA = 16384, kSgB = 2 * kSgA, kSgSfa = kSgB + kSgPages * 128 * kWaveTokens;
constexpr int kSgSfb = kSgSfa + kSgPages * 512, kSgSlotBytes = kSgSfb + kSgPages * 512;
static_assert(kSgSlotBytes % 1024 == 0 && kRing + kSgSlots * kSgSlotBytes <= kSmemBytes);
// Every token's 48 K128 input scale words, staged once for the up/gate
// stream as [page][token / 32][token lane] (32-bit words).
constexpr int kSgInSf = kRing + kSgSlots * kSgSlotBytes;
static_assert(kSgInSf + (H / 128) * kWaveTokens * 4 <= kSmemBytes && kWaveTokens <= 96 &&
              kWaveTokens % 32 == 0);
// Shared down: jobs (FC2 unit u, token block b) = the 768 rows of FC2 unit u
// (six 128-row tiles, one K32 chain per tile and token) for call tokens
// 64b..64b+63, numbered unit-major (job x: unit x / B, block x % B,
// B = ceil(T / 64)); shared down CTA s of S (the FC2 kernel's CTAs past the
// routed ones) runs jobs s, s + S, ... in order, so the shared rows of the
// units complete in FC2 pass order. A three-page ring of K384 tiles (three K128
// SW128 panels), the block's token rows, the unit's raw weight scales and the
// block's input scales.
constexpr int kSdBlockTokens = 64, kSdUnitTiles = kFc2Rows / 128;
constexpr int kSdPageBytes = 3 * 16384;
constexpr int kSdB = kRing + kSdPages * kSdPageBytes;
constexpr int kSdRaw = kSdB + I * kSdBlockTokens;
constexpr int kSdInputScale = kSdRaw + kFc2Rows * (I / 32);
static_assert(kSdUnitTiles == 6 && kSdInputScale + (I / 32) * kSdBlockTokens <= kSmemBytes &&
              kSdB % 1024 == 0 && kSdRaw % 16 == 0 && kSdInputScale % 16 == 0);
// The FC2 kernel's routed CTAs for a call of `tokens` on a grid of `grid`
// CTAs: the others run the call's shared down jobs (FC2 units x 64-token
// blocks), two each (one on the last CTA of an odd count). The grid is device
// sized: on a device of more SMs than the routed streams of the route kernel
// (kStreamCtas), every further CTA streams routed FC2 units too.
__host__ __device__ constexpr int fc2_routed_ctas(int tokens, int grid) {
  return grid - (kFc2Units * ((tokens + kSdBlockTokens - 1) / kSdBlockTokens) + 1) / 2;
}
static_assert(fc2_routed_ctas(288, 160) == 140 && fc2_routed_ctas(480, 160) == 128 &&
              fc2_routed_ctas(512, 148) == 116 && fc2_routed_ctas(512, kGrid) >= kMinRouted - 14);
// Shared up/gate epilogue bridge, rounds of kSgRoundTokens tokens: the
// gate/up exchange ([token][64 channels] FP32), then the activated values
// (same shape). Beyond the up/gate ring and input-scale staging and beyond
// the down operands, so no stage of the shared CTA aliases it.
constexpr int kSgRoundTokens = 32;
constexpr int kSgBridgeAfter = kSdInputScale + (I / 32) * kSdBlockTokens >
                                       kSgInSf + (H / 128) * kWaveTokens * 4
                                   ? kSdInputScale + (I / 32) * kSdBlockTokens
                                   : kSgInSf + (H / 128) * kWaveTokens * 4;
constexpr int kSgBridge = (kSgBridgeAfter + 1023) & ~1023;
static_assert(kSgBridge >= kSgInSf + (H / 128) * kWaveTokens * 4 &&
              kSgBridge >= kSdInputScale + (I / 32) * kSdBlockTokens &&
              kSgBridge + 2 * kSgRoundTokens * kGuChannels * 4 <= kSmemBytes &&
              kWaveTokens <= 3 * kSgRoundTokens);
// Shared tensor memory: four K32-phase accumulator chains of up to 96
// columns, one 8-column scale bank (SFA, then SFB) per native page; shared
// down (FC2 kernel) accumulates its six tiles in the same columns, its scales
// over the up/gate scale banks.
constexpr int kSgChain = kWaveTokens, kSgBank = 4 * kSgChain;
// Shared down jobs: the six tiles' accumulators of 64 columns (below kSgBank),
// the unit's six tiles' weight scales (12 columns each) over the up/gate
// scale banks, then the block's input scales (4 columns per K128 panel:
// tokens lane and lane + 32).
constexpr int kSdAcc = 0, kSdSfa = kSgBank, kSdSfb = kSdSfa + kSharedTiles * 12;
static_assert(kSgBank + kSgSlots * kSgPages * 8 <= 512 && kSdSfb + 12 <= 512 &&
              4 * kSgChain == kSgBank && kSdUnitTiles * kSdBlockTokens <= kSgBank &&
              kSdUnitTiles <= kSharedTiles);

// ---- Private 232 MiB arena per rank, zeroed once at workspace creation ----
// Every flag and record carries the call generation; nothing is cleared per
// call.
// Call generations: the route kernel's CTA c counts the calls it executed in
// its own 32-bit word kGenerations + 4c (no shared atomic at entry; every
// kernel's words: kCallGenerations below). Every launch runs every CTA, so
// all CTAs (and all ranks executing the same call sequence) agree; the first
// call after the zeroing has generation 1.
constexpr size_t kGenerations = size_t(8) << 10;
constexpr int kMaxGrid = 1024;
// The call's ticket counters (one 32-bit counter per call parity, at +0 and
// +16 of the counter's own line) live at the top of the arena, kCounterStride
// bytes apart: each counter's atomics (from every CTA at the end of the
// stream: work, push and receive claims) go to its own L2 line.
constexpr size_t kCounterStride = size_t(8) << 10;
constexpr size_t kCounterBase = kArenaBytes - 8 * kCounterStride;
// FC1 work tickets (FC2: kWork2Counter below): a call claims from
// counter[parity] and the route kernel resets counter[parity ^ 1] (last used
// by the previous call, which has exited) for the next call.
constexpr size_t kWorkCounter = kCounterBase;
// Combine push tickets (reset like the work counters): every pusher group of
// every CTA claims the call's push indices m = u T + t (FC2 pass-major) from
// it.
constexpr size_t kPushCounter = kCounterBase + 2 * kCounterStride;
// Combine-kernel receive tickets (reset like the work counters): every
// receive unit of every CTA claims the call's receive indices of this rank's
// group from it (owned segments first, then the segments of the first
// kLocalPasses passes, then the others' results, each FC2 pass by pass).
constexpr size_t kReceiveCounter = kCounterBase + 3 * kCounterStride;
// Input-pack completion tickets (reset like the work counters): every pack
// CTA (kPackers) takes one after publishing its tokens' flags; the last one
// publishes the group's packed rows to the peer rank (kPackedFlags).
constexpr size_t kPackCounter = kCounterBase + 4 * kCounterStride;
constexpr int kPackers = kPackCtas;
constexpr size_t kInputFlags = 256, kGuFlags = kInputFlags + 16 * 32;
// Router weights landed, one 16-byte slot per K split of the last expert tile
// (in the input flag slots): the head-time L2 prefetches wait on it.
constexpr size_t kRouterLanded = kInputFlags;
constexpr size_t kDownFlags = kGuFlags + 16 * kShared;
// The route records of every call token (this group's written by this rank,
// the peer group's pushed by the peer rank rank ^ GROUP_RANKS) and the
// packed-input flags live in their own lines below (kRouteLines,
// kInputLines); the remaining flag slots at kInputFlags are reserved.
constexpr size_t kRouterRecords = size_t(32) << 10;
static_assert(kPackCounter + 32 <= kArenaBytes);
// Group g's packed-rows flag (one line per group, in the shared flag slots),
// written into the peer rank's arena by group g's last packing CTA: the peer
// group's tokens are all packed and their rows present.
constexpr size_t kPackedFlags = 1024;
static_assert(kPackedFlags >= kGuFlags && kPackedFlags + 2 * 128 <= kDownFlags + 16 * kShared);
static_assert(kDownFlags + 16 * kShared <= kGenerations &&
              kGenerations + 4 * size_t(kMaxGrid) <= kRouterRecords);
// Polled hand-offs of stage 1: the route records of every call token (16-byte
// records, eight per 128-byte line, parity double buffered in their own
// 128-byte-per-token regions) and the packed-input flag of every call token
// (one line each).
constexpr size_t kLine = 128;
constexpr size_t kRouteLines = kRouterRecords + 8 * size_t(kRouterSplits) * kMaxTokens * E;
constexpr size_t kRouteLineParity = kLine * kMaxTokens;
constexpr size_t kInputLines = kRouteLines + 2 * kRouteLineParity;
// Reserved: kShared 128-byte lines (kGuLines), then kShared more (kDownLines).
// The flag slots at kGuFlags and kDownFlags are reserved.
constexpr size_t kGuLines = kInputLines + kLine * kMaxTokens,
                 kDownLines = kGuLines + kLine * kShared;
constexpr size_t kSharedInput = (kDownLines + kLine * kShared + 0xffff) & ~size_t(0xffff);
constexpr size_t kSharedInputScale = kSharedInput + size_t(kMaxTokens) * H;
constexpr size_t kRoutedInput = kSharedInputScale + size_t(kMaxTokens) * (H / 32);
constexpr size_t kRoutedInputScale = kRoutedInput + size_t(kMaxTokens) * (H / 2);
constexpr size_t kSharedMid = kRoutedInputScale + size_t(kMaxTokens) * (H / 16);
constexpr size_t kSharedMidScale = kSharedMid + size_t(kMaxTokens) * I;
// Reserved: u16[kMaxRoutes] per routed CTA (kRouteGroupTable).
constexpr size_t kRouteGroupTable =
    (kSharedMidScale + size_t(kMaxTokens) * (I / 32) + 0xffff) & ~size_t(0xffff);
constexpr size_t kSharedPartials =
    (kRouteGroupTable + size_t(kMinRouted) * 2 * kMaxRoutes + (size_t(1) << 20) - 1) &
    ~((size_t(1) << 20) - 1);
static_assert(kSharedMidScale + size_t(kMaxTokens) * (I / 32) <= kRouteGroupTable);
static_assert(kRouteLines % 128 == 0 && kSharedInputScale % 16 == 0 && kRoutedInput % 16 == 0 &&
              kRoutedInputScale % 16 == 0 && kSharedMid % 128 == 0 && kSharedMidScale % 16 == 0);
// FC1 outputs (FC2 inputs) per group: N x 192 NVFP4 value bytes in the FC2 B
// canonical layout (N8 blocks of 1536 bytes), then N columns x 24 UE4M3 scale
// bytes (at N x 192), complete once the FC1 kernel has completed (no flags).
// The scale words follow the values as the FC2 B operand's three cp-format
// panels (kFc2PanelBytes, at kMidPanels): panel k, row n (16 bytes) = column
// n's scale words 2k and 2k + 1 at bytes 0 and 8 (bytes 4 and 12 zero).
constexpr size_t kMidGroup = 7680;
constexpr int kMidPanels = kMaxWidth * (I / 2);
constexpr size_t kMid = kSharedPartials + size_t(kMaxTokens) * H * 4;
// The shared expert's output: flag-in-data records {six BF16 rows 768u + j +
// 128m (m = 0..5), generation} indexed [token][FC2 unit u][j], the routed FC2
// records' layout (over the shared partials region).
constexpr size_t kSharedRecords = kSharedPartials;
static_assert(kSharedRecords + size_t(kMaxTokens) * kFc2Units * 128 * 16 <= kMid &&
              kSharedRecords % 128 == 0);
__host__ __device__ constexpr int mid_scales(int n) { return n * (I / 2); }
static_assert(kMidPanels + 3 * 512 <= int(kMidGroup) && kMidPanels % 128 == 0 &&
              kMidGroup % 128 == 0 && kMaxWidth <= 32 && I / 64 == 6);
static_assert(kSharedPartials + size_t(kMaxTokens) * H * 4 <= kMid);
// Reserved: one 128-byte line per group (kMidFlags).
constexpr size_t kMidFlags = kMid + kMidGroup * kMaxGroups, kMidFlagLine = 128;
// Routed FC2 outputs: flag-in-data records {six BF16 alpha-scaled rows
// 768u + j + 128m (m = 0..5), generation} indexed [route][unit u][j].
constexpr size_t kRoutedOut =
    (kMid + kMidGroup * kMaxGroups + kMidFlagLine * size_t(kMaxGroups) + (size_t(1) << 20) - 1) &
    ~((size_t(1) << 20) - 1);
static_assert(kMidFlags % kMidFlagLine == 0 && 16 * kFc1Units <= kMidFlagLine &&
              kMidFlags + kMidFlagLine * size_t(kMaxGroups) <= kRoutedOut);
constexpr size_t kRoutedOutRouteBytes = 16 * size_t(kFc2Units) * 128;
// The region of the packed inputs' parity-1 slab (kPackedParity below): two
// kGatherParityBytes from kGather.
constexpr size_t kGather = kRoutedOut + kRoutedOutRouteBytes * kMaxRoutes;
constexpr size_t kGatherParityBytes = 16 * size_t(kMaxTokens) * (H / 6);
// The packed inputs (shared input values and scales, routed input values and
// scales, kSharedInput .. kSharedMid, rows by call token) are parity double
// buffered by the call generation: parity 1 lies kPackedParity bytes above
// parity 0, in the region above. A peer writes call N's rows into slab N & 1
// only after its call N - 1 has exited, which needed every partial this rank
// computed from slab (N - 1) & 1 in call N - 1.
constexpr size_t kPackedParity = kGather - kSharedInput;
static_assert(kPackedParity % 1024 == 0 && kSharedMid - kSharedInput <= 2 * kGatherParityBytes);
// Pushed all-reduce records {6 BF16, generation}: [parity][segment][sender][j],
// segment = (token, FC2 unit), j = 0..127.
constexpr size_t kCombineRecords = kGather + 2 * kGatherParityBytes;
constexpr size_t kCombineParityBytes = 16 * size_t(kFc2Units * kMaxTokens) * WORLD * 128;
// Reduced rows of large calls {BF16 x6, generation}, pushed by a segment's
// owner rank to the other ranks of its group: [parity][segment][j].
constexpr size_t kResultRecords = kCombineRecords + 2 * kCombineParityBytes;
constexpr size_t kResultParityBytes = 16 * size_t(kFc2Units * kMaxTokens) * 128;
static_assert(kGather % 128 == 0 && kCombineRecords % 128 == 0 && kResultRecords % 128 == 0 &&
              kResultRecords + 2 * kResultParityBytes <= kCounterBase && kCounterBase % 128 == 0);

// ---- The call's four stream-ordered kernels (route, FC1, FC2, combine) ----
// Kernel x's CTA c counts the calls it executed in word kCallGenerations(x) + 4c
// (every kernel runs every call with the same grid, so all agree with
// kGenerations, the route kernel's own counters).
__host__ __device__ constexpr size_t kCallGenerations(int kernel) {
  return kGenerations + size_t(kernel) * 4 * kMaxGrid;
}
// The route kernel's group tables (built by its builder CTA), copied into the
// control region of every FC1 / FC2 CTA: words 0..7 = control bytes 256..287
// (group total, scan totals), then control bytes kGroupExpert ..
// kOwnGroups + 3 (group expert / size / width / first slot, the route slots,
// the own-first group count).
constexpr int kBuilder = 0;
constexpr int kTableWordsA = 8, kTableWordsB = (kOwnGroups + 4 - kGroupExpert) / 4;
constexpr size_t kTables = kCallGenerations(4);
static_assert(kGroupTotal == 256 && kGroupExpert % 4 == 0 &&
              (kOwnGroups + 4 - kGroupExpert) % 4 == 0 && kGroupExpert >= 288);
static_assert(kTables + 4 * size_t(kTableWordsA + kTableWordsB) <= kRouterRecords);
// The route kernel's region-1 prefix (one line, published by the builder once
// this group's routes are adopted): kRegion1Records single-copy-atomic
// 16-byte records {expert ids of region-1 groups 4r..4r+3, n, 0, generation},
// n = min(n_cold, kFirstWaveGroups), every record written every call (flag in
// data: a reader takes n and its expert from one load, no release fence).
// Region-1 group k < n is the group of FC1 tickets 6k..6k+5, the first units
// of FC1 CTAs 6k..6k+5: the other stage-1 CTAs prefetch those units' first
// weight pages into L2 while the builder completes the tables.
constexpr int kFirstWaveGroups = (kStreamCtas + kFc1Units - 1) / kFc1Units;
constexpr int kRegion1Records = (kFirstWaveGroups + 3) / 4;
constexpr size_t kRegion1 = kRouterRecords - kLine;
static_assert(kTables + 4 * size_t(kTableWordsA + kTableWordsB) <= kRegion1 &&
              16 * kRegion1Records <= int(kLine) && kRegion1 % 16 == 0);
// FC2 work tickets: the FC2 kernel claims from its own per-parity counter.
constexpr size_t kWork2Counter = kCounterBase + 5 * kCounterStride;
static_assert(kWork2Counter + 32 <= kArenaBytes);
// The FC2 kernel's B scale panels and dynamic shared memory. The FC2 kernel
// never runs an FC1 drain, so the FC1 epilogue bridge region holds its two
// B scale panels (the FC1 kernel keeps kFc2Panels, after the bridge, below
// its PANEL / EMPTY_LO barriers); its highest region is then those panels
// (routed CTAs: ring, B operands below them; shared down ends far below),
// and an FC2 CTA leaves an SM room for one combine CTA (below).
constexpr int kFc2KernelPanels = kBridge;
constexpr int kFc2SmemBytes = kFc2KernelPanels + 2 * kFc2PanelBytes;
static_assert(kFc2KernelPanels % 128 == 0 && kFc2KernelPanels >= kFc2Input + 2 * kFc2InputStride &&
              kFc2SmemBytes <= kSmemBytes && kFc2SmemBytes % 1024 == 0 &&
              kSdInputScale + (I / 32) * kSdBlockTokens <= kFc2SmemBytes &&
              kRing + kSdPages * kSdPageBytes <= kFc2SmemBytes);
// The combine kernel's dynamic shared memory: the generation word and the
// receive units' claim slots only.
constexpr int kCombineSlots = 16, kCombineSmemBytes = 128;
// The combine kernel: up to kCombineCtasPerSm CTAs per SM (the device-sized
// grid times kCombineCtasPerSm, at most kMaxGrid CTAs) of kCombineUnits
// 64-thread receive units each, so with a device-sized grid of up to 512
// CTAs every receive position of a call (owned, local and result positions:
// at most 1280, at kMaxTokens tokens) is some unit's static first position
// (its residual words requested before the wait, no claim round trip). One
// combine CTA fits beside an FC2 CTA: 228 KiB of shared memory per SM (1 KiB
// reserved per CTA), and the register file holds 384 FC2 threads of at most
// 136 registers (52224) plus 128 combine threads of at most 104 (13312; the
// launch bounds cap them at 102). So the first-dispatched combine CTAs,
// which take the owned positions (the forwards the other ranks of the group
// wait on), are resident and past their entry while the FC2 kernel still
// runs, instead of becoming resident only as its CTAs exit at its end (their
// pushers hold the call's last segments).
constexpr int kCombineUnits = 2, kCombineThreads = 64 * kCombineUnits, kCombineCtasPerSm = 5;
static_assert(kCombineThreads * kCombineCtasPerSm <= 2048 && kCombineUnits <= kPushGroupsMax);
static_assert(kCombineSlots + 4 * kCombineUnits <= kCombineSmemBytes &&
              kGeneration + 4 <= kCombineSlots);
static_assert(kFc2SmemBytes + 1024 + kCombineSmemBytes + 1024 <= 233472 &&
              kThreads * 136 + kCombineThreads * 104 <= 65536 &&
              65536 / (kCombineThreads * kCombineCtasPerSm) <= 104);

// Tensor maps encoded once per plan, and the device-sized grid.
enum MapId {
  RoutedFc1Value,
  RoutedFc1Scale,
  RoutedFc2Full,
  RoutedFc2K128, // reserved
  SharedFc1Value,
  SharedInputValue,
  SharedFc2Value,
  SharedMidValue,
  // The packed routed input rows of the call's slab (parity 0, 1): the FC1 B
  // stager's gathers.
  RoutedInput0,
  RoutedInput1,
  // An FC1 page's values as two loads: K256 panels 0-1, then panel 2.
  RoutedFc1Lo,
  RoutedFc1Hi,
  MapCount
};
struct Maps {
  CUtensorMap map[MapCount];
  int grid;
};
struct KernelArgs {
  Args a;
  Maps maps;
};
static_assert(sizeof(CUtensorMap) == 128);
} // namespace moe_b33_63::kernels
