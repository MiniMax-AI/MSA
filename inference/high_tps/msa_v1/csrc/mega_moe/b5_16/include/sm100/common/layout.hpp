#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda.h>

#include "include/sm100/common/params.hpp"

// Launch geometry, shared/tensor memory, private arena layout and launch
// arguments, shared by the kernel and the host plan.
namespace mega_moe_b5_16::kernels {
// The grid is device sized (one CTA per SM, read from the device at plan
// time): the last kShared CTAs own the shared expert, every other CTA (at
// least kMinRouted) streams routed expert work. kGrid is the minimum grid the
// host requires to be co-resident. Every group splits into 6 FC1 units
// (64 gate + 64 up rows, full K) and 8 FC2 units (768 output rows, full
// K384).
constexpr int kMinRouted = 128, kShared = 12, kGrid = kMinRouted + kShared;
// Calls of at most kWideGridTokens tokens stream on every non-shared CTA of
// the device (the further CTAs pack their call tokens first, then join the
// routed stream); larger calls stream on kMinRouted CTAs and the further
// CTAs idle after their pack: there, more streaming CTAs lengthen the HBM
// queues, the stage-1 polls and the first-page burst.
constexpr int kWideGridTokens = kMaxGroupTokens;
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
static_assert(kMaxGroups == 240 && kMaxGroups < 255); // group ids fit one byte
// Router jobs: 16 experts x one K512 split, looping over the token chunks of
// this rank's data-parallel group.
// The router jobs, the critical path of stage 1, run on the first-launched
// CTAs 0..95; CTAs kPackBase.. (96..127) push the entry gather and pack the
// first 32 call tokens.
constexpr int kRouterSplits = 12, kRouterJobs = (E / 16) * kRouterSplits, kRouterBase = 0;
constexpr int kPackBase = kRouterBase + kRouterJobs, kPackCtas = 32;
static_assert(kPackBase + kPackCtas == kMinRouted);
// Route selection of this group's token i runs on the producers of router
// CTA kSelectBase + (i + 32) % 64 (done with their token chunks long before the router
// records exist), not on CTAs 96..127, whose producers push the entry gather:
// the route records crossing to the peer never queue behind those stores.
// Tokens 0..31 select on CTAs 64..95, tokens 32..63 on CTAs 32..63. A group
// of more than 64 tokens (at least nine chunks) is always router split: rank
// q of the group selects the tokens 64.. of its chunks 8 + q and 12 + q on
// router CTAs 0..15 (8 (chunk - 8 - q) / 4 + token within the chunk).
constexpr int kSelectLow = 64, kSelectHigh = 16;
constexpr int kSelectBase = kRouterBase + kRouterJobs - kSelectLow;
static_assert(kSelectBase >= kRouterBase + kSelectHigh &&
              ((kMaxGroupTokens - kSelectLow) / kChunk + GROUP_RANKS - 1) / GROUP_RANKS * kChunk <=
                  kSelectHigh);
// The group token (below 64) selected on CTA `role` (the mapping is its own
// inverse).
__host__ __device__ constexpr int select_token(int role) { return (role - kSelectBase + 32) % 64; }
// The group token selected on CTA `role` by group rank q (-1: none; may lie
// beyond the group).
__host__ __device__ constexpr int select_index(int role, int q) {
  return role >= kSelectBase && role < kSelectBase + kSelectLow ? select_token(role)
         : role >= kRouterBase && role < kRouterBase + kSelectHigh
             ? kChunk * (kSelectLow / kChunk + GROUP_RANKS * ((role - kRouterBase) / kChunk) + q) +
                   (role - kRouterBase) % kChunk
             : -1;
}
// The input pack, one token per CTA and round: call tokens 0..31 on CTAs
// 96..127, 32..43 on the shared CTAs (32 + sh), 44 + j on router CTA j once
// its router passes have retired; a call of more than 140 tokens packs a
// second round on the routed pack and router CTAs (not the shared CTAs, whose
// up/gate starts right after their pack): tokens 140..171 on CTAs 96..127,
// every later token 172 + j on router CTA j.
constexpr int kPackLate = kPackCtas + kShared, kPackRound = kPackLate + kRouterJobs;
static_assert(kPackRound + kPackCtas + kRouterJobs >= kMaxTokens);
// Small calls (at most kWideGridTokens tokens): two rounds on the pack and
// shared CTAs (the further CTAs only add slots), then one token per router CTA.
static_assert(2 * (kPackCtas + kShared) + kRouterJobs >= kWideGridTokens);

// ---- Control region of every CTA (bytes 0..8191) ----
constexpr int kTmemSlot = 0, kGeneration = 8;
// Routed barriers. Ring slots: EMPTY (MMAs retired), LOADED (values landed),
// RAW (scale panel landed), SCALED (native scales resident in TMEM).
constexpr int kRingSlots = 3;
// Pages of a CTA requested and not yet landed, at most (past its first ring
// of pages; the ring itself would allow kRingSlots).
constexpr int kInFlightPages = 2;
static_assert(kInFlightPages >= 1 && kInFlightPages < kRingSlots);
// FC1 pages of an own-first first unit requested before the groups are
// complete (as soon as this group's routes are in).
constexpr int kEarlyPages = 2;
static_assert(kEarlyPages <= kRingSlots);
// SM clock cycles between the early-page requests of consecutive routed CTAs
// (two 54 KiB pages in about the time the DRAM delivers them: 136 CTAs over
// about two microseconds).
constexpr long long kEarlyPagePace = 32;
constexpr int kBarEmpty = 16, kBarLoaded = kBarEmpty + 8 * kRingSlots;
constexpr int kBarRaw = kBarLoaded + 8 * kRingSlots, kBarScaled = kBarRaw + 8 * kRingSlots;
// Two accumulator buffers alternate between work units: FULL (unit MMAs
// complete) and FREE (drained by the epilogue warps).
constexpr int kBarAccFull = kBarScaled + 8 * kRingSlots, kBarAccFree = kBarAccFull + 16;
// Once per call: groups built, router weight pages landed, router token
// buffers full (one write-once buffer per token chunk this rank routes: no
// producer ever waits for a pass to free one), router pages retired. A rank
// routes at most four chunks (a group of one chunk is routed by each of its
// ranks; from two chunks the group's chunks are split over its four ranks,
// at most sixteen chunks: ceil(16 / 4) = 4), in passes of up to two.
constexpr int kRouterPassChunks = 2, kRouterBuffers = 4;
static_assert((kMaxGroupTokens / kChunk + GROUP_RANKS - 1) / GROUP_RANKS <= kRouterBuffers);
constexpr int kBarGroups = kBarAccFree + 16, kBarRouterPage = kBarGroups + 8;
constexpr int kBarXFull = kBarRouterPage + 16;
constexpr int kBarRouterRetired = kBarXFull + 8 * kRouterBuffers;
static_assert(kBarRouterRetired + 8 <= 256);
constexpr int kGroupTotal = 256, kScanTotals = 260;
// Dynamic stage-2 schedule (bytes 288..511): the producer thread claims
// tickets one unit ahead and publishes them through a four-entry unit queue.
// FULL: ticket written (count 1); EMPTY: read by the two scale formatter
// warps, the MMA issuer and the four epilogue warps (count 7).
constexpr int kFormatters = 2;
constexpr int kQueueDepth = 4, kQueueReaders = kFormatters + 1 + 4;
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
// Once per call: every call token's routes are adopted (the per-expert token
// masks are final; the group tables are still being built). The CTA's first
// unit, an own-first N8 or N16 FC1 unit, is staged from the masks from here on.
constexpr int kBarMasks = kBarInputs + 8;
// Once per call: the group tables (count, expert, size, width of every group)
// are built; the route slots are still being filled. The TMA producer and the
// MMA issuer start stage 2 here (they read no route slot); every other role
// waits for kBarGroups.
constexpr int kBarTables = kBarMasks + 8;
static_assert(kBarTables + 8 <= 512 && kBarGroupsOwn % 8 == 0);
// The route selection scratch, the per-expert token masks and the route ids
// of group construction are read in stage 1 only: they live in the FC1 bridge
// (kSelectScratch below).
constexpr int kRouteWeights = 512;                           // u32[256][2]: BF16 weights 0|1, 2|3
constexpr int kGroupExpert = kRouteWeights + 8 * kMaxTokens; // u8[240]
constexpr int kGroupSize = kGroupExpert + kMaxGroups;        // u8[240]
constexpr int kGroupN = kGroupSize + kMaxGroups;             // u8[240]: 8 or 16
constexpr int kGroupFirst = kGroupN + kMaxGroups;            // u16[240]: first slot
// Route slots of the groups, packed: group g's routes (t*4+k) are slots
// group_first(g) .. + group_size(g) - 1 of one u16[1024] list.
constexpr int kGroupRoutes = kGroupFirst + 2 * kMaxGroups; // u16[1024]: route t*4+k
constexpr int kRouteGroup = kGroupRoutes + 2 * kMaxRoutes; // u8[1024]: group of a route
// Group construction: n_cold, the number of experts the local tokens selected
// (kOwnGroups: the own-first groups).
constexpr int kOwnGroups = kRouteGroup + kMaxRoutes;
static_assert(kGroupFirst % 2 == 0 && kOwnGroups % 4 == 0);
// Set by the epilogue once this CTA's stage-2 units are drained: the combine
// pushers then poll their route records without backing off.
constexpr int kStage2Done = kOwnGroups + 4;
// Combine push slots: the next unclaimed segment slot of this CTA (shared
// atomic counter, zeroed at entry) and the slot each of the four pusher
// groups claimed last.
constexpr int kPushGroups = 4;
constexpr int kPushNext = kStage2Done + 4, kPushClaim = kPushNext + 4;
// Set by the TMA producer once it has claimed past the last unit of the
// call (every unit is claimed, the stream is ending): the combine pushers
// then poll at the drained rate.
constexpr int kTail = kPushClaim + 4 * kPushGroups;
// Group construction: per expert, the group of its first split and the base
// of its further splits (group of split s >= 1 is base + s), u8[128] each.
constexpr int kExpertGroup0 = kTail + 4, kExpertGroupN = kExpertGroup0 + E;
// Combine push order: per pusher group, this CTA's segments in push order
// and their keys (int[kMaxPushSegments] each): routed CTA role pushes the
// segments (token, FC2 unit) role, role + R, ..., at most kMaxPushSegments.
constexpr int kMaxPushSegments = 16;
static_assert(kFc2Units * kMaxTokens <= kMaxPushSegments * kMinRouted);
constexpr int kPushOrder = (kExpertGroupN + E + 3) & ~3;
static_assert(kPushOrder + 4 * 2 * kMaxPushSegments * kPushGroups <= 8192);
// Calls of more than kClaimTokens tokens (up to 16 segments per routed CTA,
// pusher groups busy well after the epilogue warps are free) run the large
// combine (op_combine.cuh): push order ranked in registers, the shared down
// flags acquired once per CTA, record slots requested up front and no lane-0
// route probe once the stream is ending, receives claimed dynamically.
// Smaller calls run the small combine (op_push_all, op_receive).
constexpr int kClaimTokens = 128;
// Large combine: the next unclaimed received segment of this CTA (shared
// atomic counter, zeroed at entry), the slot each of the three 128-thread
// receive shares claimed last, and the CTA's shared-down-flags ready word
// (set by the first pusher group that acquired the twelve flags: the groups
// that join later skip their acquire round trip).
constexpr int kRecvNext = kPushOrder + 4 * 2 * kMaxPushSegments * kPushGroups;
constexpr int kRecvClaim = kRecvNext + 4, kDownsReady = kRecvClaim + 4 * 3;
// Large combine: the next unclaimed push slot of this CTA (as kPushNext).
constexpr int kPushNextLarge = kDownsReady + 4;
// Group construction: the local token set of the claim prefix (the call
// tokens whose route records this rank wrote itself), u32[kMaxTokens / 32].
constexpr int kLocalBits = kPushNextLarge + 4;
static_assert(kLocalBits % 4 == 0 && kLocalBits + 4 * (kMaxTokens / 32) <= 8192);
// Who requests the third page of an early first unit (0: nobody yet; 1:
// consumer warp 7, once the first two have landed, before stage 2; 2: the TMA
// producer at stage 2).
constexpr int kThirdPage = kLocalBits + 4 * (kMaxTokens / 32);
static_assert(kThirdPage + 4 <= 8192);
// Calls of more than kThirdPageTokens tokens request that third page early.
constexpr int kThirdPageTokens = 64;
// Shared barriers.
constexpr int kSgSlots = 4;
constexpr int kSgFull = 16, kSgEmpty = kSgFull + 8 * kSgSlots;
constexpr int kSdPages = 3;
constexpr int kSdFull = kSgEmpty + 8 * kSgSlots, kSdEmpty = kSdFull + 8 * kSdPages;
constexpr int kSdLoaded = kSdEmpty + 8 * kSdPages, kSdScales = kSdLoaded + 8;
constexpr int kSdTile = kSdScales + 8;
constexpr int kSharedBridge = 1024;
static_assert(kSdTile + 8 <= kSharedBridge && kSharedBridge + 1024 * 4 <= 8192);
// The routed CTAs' kThirdPage word lies past the shared CTAs' bridge (thread 0
// of every CTA clears it).
static_assert(kThirdPage >= kSharedBridge + 1024 * 4);

// ---- Routed CTA payload ----
// A three-slot ring of uniform 54 KiB pages streams every weight page: an
// FC1 unit is eight K768 pages of 64 gate + 64 up rows, an FC2 unit three
// K384 pages of 256 rows (a SW128 K256 panel of 256 rows, then a SW64 K128
// panel). Each page holds its values, then its raw scale panel (128 x 48 or
// 256 x 24 bytes).
constexpr int kPageValues = 49152, kPageScales = 6144, kPageBytes = kPageValues + kPageScales;
constexpr int kFc2PagePanel = 256 * 128; // SW128 panel bytes of one FC2 page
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
// (K 3072h..3072h+3071), in the K-major, non-swizzled canonical layout
// (16-byte chunk c of column n at c*128 + n*16); an N16 group's rows stream
// through four chunks in K quarters, each two N8 column blocks kFc1Block
// apart; an N32 group's through eight chunks in K eighths (one per page),
// each four N8 column blocks kFc1Block / 2 apart. The scales go from global
// memory straight to tensor memory (resident over the whole K: lane n holds
// column n).
constexpr int kFc1Quarters = 4, kFc1QuarterPages = kFc1UnitPages / kFc1Quarters;
constexpr int kFc1QuarterChunks = (H / 32) / kFc1Quarters; // 16-byte K chunks per row
constexpr int kFc1Block = kFc1QuarterChunks * 128, kFc1QuarterBytes = 2 * kFc1Block;
static_assert(kFc1QuarterPages == 2 && kFc1QuarterChunks == 48 && kFc1Block == 6144);
constexpr int kFc1Input = kRing + kRingSlots * kPageBytes;
// FC1 B chunks per unit and the stride of their N8 column blocks, by width.
__host__ __device__ constexpr int fc1_chunks(int width) { return width / 4; }
__host__ __device__ constexpr int fc1_block(int width) {
  return (H / 32 / fc1_chunks(width)) * 128;
}
static_assert(fc1_block(kWideN) == kFc1Block &&
              fc1_block(kMaxWidth) * kMaxWidth / kChunk == kFc1QuarterBytes &&
              fc1_chunks(kMaxWidth) == kFc1UnitPages);
// FC2 B operand: two buffers of up to 32 intermediate rows, the same
// canonical layout (an N16 operand is two N8 blocks kFc2Block apart, N32
// four).
constexpr int kFc2Block = kChunk * (I / 2);
constexpr int kFc2Input = kFc1Input + kFc1Buffers * kFc1QuarterBytes;
constexpr int kFc2InputStride = (kMaxWidth / kChunk) * kFc2Block;
static_assert(kFc2Block == 1536 && kFc2InputStride == 6144);
// FC1 accumulators of one unit, [column][row] with a padded column stride
// (a quarter-warp reading 16-byte runs of eight columns hits 32 distinct
// banks), for the gate/up pairing, in rounds of up to kBridgeCols columns
// (an N32 unit drains in two).
constexpr int kBridgeCols = kWideN, kBridgeStride = 128 + 4;
constexpr int kBridge = kFc2Input + 2 * kFc2InputStride;
static_assert(kBridge + kBridgeCols * kBridgeStride * 4 <= kSmemBytes && kBridge % 16 == 0 &&
              (kBridgeStride * 4) % 16 == 0 && kBridgeStride % 32 == 4);
// Stage-1-only tables in the bridge, which the epilogue first writes after
// kBarGroups (arrived after their last read): the route selection scratch
// (f32 raw[128], score[128]); later the per-expert token masks of group
// construction (u32[E][kMaxTokens / 32]: word w holds tokens 32w..32w+31),
// and the route ids (u32[256]: four packed expert ids).
constexpr int kSelectScratch = kBridge, kExpertMask = kSelectScratch;
constexpr int kMaskWords = kMaxTokens / 64; // 64-bit mask words per expert
constexpr int kRouteIds = kExpertMask + 8 * kMaskWords * E;
// Group construction: per expert, its own-group and other-group route counts
// of the mask words before word w (byte w of a u32 each: at most 192 routes),
// and its own-group and total route counts (u16 each).
constexpr int kExpertPrefix = kRouteIds + 4 * kMaxTokens; // uint2[E]: own | other
constexpr int kExpertCounts = kExpertPrefix + 8 * E;      // u32[E]: own | all << 16
static_assert(kSelectScratch + 8 * E <= kRouteIds && kBridge % 8 == 0 &&
              kExpertCounts + 4 * E <= kBridge + kBridgeCols * kBridgeStride * 4 &&
              (kMaskWords - 1) * 64 <= 255);
static_assert(kRing % 1024 == 0 && kPageBytes % 1024 == 0 && kPageValues % 1024 == 0 &&
              kFc1Input % 1024 == 0 && kFc2Input % 1024 == 0);
// Router jobs stage two 16-expert weight pages, one buffer per token chunk
// and the warp partials of a pass in the ring, before the first FC1 page.
// A weight page (16 experts x K256 FP32) is one tensor load: eight 128-byte
// column blocks of 16 rows (2 KiB each), 128-byte swizzled, so the router
// pass's column reads of eight rows hit distinct banks.
constexpr int kRouterK = 256, kRouterWeightPage = 16 * kRouterK * 4;
constexpr int kRouterBlock = 16 * 128; // bytes of one 32-column block
// A chunk's token buffer holds the eight tokens' BF16 codes of every K of the
// two pages, 16 bytes per K: [page][k][t0..t7].
constexpr int kRouterXBuffer = 2 * kRouterK * 16;
constexpr int kRouterX = kRing + 2 * kRouterWeightPage; // [buffer][page][k]
constexpr int kRouterPartials = kRouterX + kRouterBuffers * kRouterXBuffer;
static_assert(kRouterWeightPage % 1024 == 0 && kRing % 1024 == 0 && kRouterX % 16 == 0);
// Warp partials of up to two token chunks reduced in one pass.
static_assert(kRouterPartials + kRouterPassChunks * 8 * 128 * 4 <= kFc1Input);
// A group holds at most kMaxGroupTokens / kChunk = 16 chunks.
static_assert(kMaxGroupTokens % kChunk == 0);

// Routed tensor memory columns: two accumulator buffers of six N8
// accumulators (an FC1 unit uses the first, N columns wide; a wide FC2 unit
// takes both buffers as one of six N16 accumulators, or six N32 accumulators
// over columns 0..191: the FC1 scale columns 96..191 are free then, since a
// CTA's FC1 units precede its FC2 units and a wide FC2 unit first waits for
// both buffers to be drained, i.e. for every earlier MMA to complete), the
// resident FC1 input scales (96 K64 groups at two-column spacing; lane n of
// every lane group holds column n, so N8, N16 and N32 share them), two FC2
// input scale buffers (6 groups each at two-column spacing, 16 columns
// apart), then one 48-column weight-scale bank per ring slot.
constexpr int kAccBuffer = 6 * kChunk;
constexpr int kAcc = 0, kFc1Sfb = 2 * kAccBuffer, kFc2Sfb = kFc1Sfb + 2 * (H / 64);
constexpr int kFc2SfbStride = 16, kSfaBank = kFc2Sfb + 2 * kFc2SfbStride;
static_assert(kFc1Sfb == 96 && kFc2Sfb == 288 && kSfaBank == 320 &&
              kSfaBank + kRingSlots * 48 <= 512 && 6 * kWideN == 2 * kAccBuffer &&
              6 * kMaxWidth <= kFc2Sfb && kMaxWidth <= 32);

// ---- Shared CTA payload ----
// Shared CTA s owns intermediate channels 32s..32s+31 (one MXFP8 scale group,
// so its quantization is CTA-local) and output rows 512s..512s+511.
constexpr int kSharedChannels = I / kShared, kSharedRows = H / kShared;
constexpr int kSharedTiles = kSharedRows / 128;
static_assert(kSharedChannels == 32 && kSharedTiles == 4);
// Shared up/gate: CTA s owns the 64-channel block s % 6 (two MXFP8 scale
// groups, so its quantization stays CTA-local; 64 gate + 64 up rows fill the
// M128 tile, no zero rows) for one token half of the call: CTAs 0..5 tokens
// [0, T0), CTAs 6..11 tokens [T0, T), T0 = 8 ceil(T / 16) <= 128, in waves of
// at most 64 (N = the wave's tokens). Shared down keeps CTA s on output rows
// 512s..512s+511 for all tokens, in waves of at most 64.
constexpr int kGuBlocks = kShared / 2, kGuChannels = I / kGuBlocks;
static_assert(kGuChannels == 2 * kSharedChannels && kGuChannels == 64);
__host__ __device__ constexpr int gu_half_tokens(int tokens) { return 8 * ((tokens + 15) / 16); }
static_assert(gu_half_tokens(kMaxTokens) <= 128 && gu_half_tokens(kMinTokens) == 8);
// Shared up/gate: four slots of two K128 pages: 128 weight rows (64 gate,
// 64 up), the token rows, then native weight and input scale panels.
constexpr int kSgPages = 2, kSgItems = H / 128 / kSgPages;
// The shared expert runs the call's tokens in waves of at most kWaveTokens
// (one pass over the CTA's weights per wave): N = the wave's tokens.
constexpr int kWaveTokens = 64;
// Per slot: two A pages, two B pages of the wave's T rows ([page][T][128 B],
// page stride T*128), one native SFA and one native SFB panel per page.
// Native SFB lane l carries wave tokens l and l+32.
constexpr int kSgA = 16384, kSgB = 2 * kSgA, kSgSfa = kSgB + kSgPages * 128 * kWaveTokens;
constexpr int kSgSfb = kSgSfa + kSgPages * 512, kSgSlotBytes = kSgSfb + kSgPages * 512;
static_assert(kSgSlotBytes % 1024 == 0 && kRing + kSgSlots * kSgSlotBytes <= kSmemBytes);
// Every token's 48 K128 input scale words, staged once for the up/gate
// stream as [page][token / 32][token lane] (32-bit words).
constexpr int kSgInSf = kRing + kSgSlots * kSgSlotBytes;
static_assert(kSgInSf + (H / 128) * 64 * 4 <= kSmemBytes && kWaveTokens <= 64);
// Shared down: a three-page ring of K384 tiles (three K128 SW128 panels),
// the token rows, raw weight and input scales.
constexpr int kSdPageBytes = 3 * 16384, kSdItems = kSharedTiles;
constexpr int kSdB = kRing + kSdPages * kSdPageBytes;
constexpr int kSdRaw = kSdB + I * kWaveTokens;
constexpr int kSdInputScale = kSdRaw + kSharedRows * (I / 32);
static_assert(kSdInputScale + (I / 32) * kWaveTokens <= kSmemBytes && kSdB % 1024 == 0);
// Shared tensor memory: four K32-phase accumulator chains of up to 64
// columns, one 8-column scale bank (SFA, then SFB) per native page; shared
// down accumulates its four tiles in the drained chains.
constexpr int kSgChain = 64, kSgBank = 256;
constexpr int kSdAcc = 0, kSdSfa = 320, kSdSfb = kSdSfa + kSharedTiles * 12;
static_assert(kSgBank + kSgSlots * kSgPages * 8 == kSdSfa && kSdSfb + 12 <= 512 &&
              4 * kSgChain == kSgBank && kSharedTiles * kSgChain <= kSgBank);

// ---- Private 112 MiB arena per rank, zeroed once at workspace creation ----
// Every flag and record carries the call generation; nothing is cleared per
// call.
// Call generations: CTA c counts the calls it executed in its own 32-bit
// word kGenerations + 4c (no shared atomic at entry). Every launch runs every
// CTA, so all CTAs (and all ranks executing the same call sequence) agree;
// the first call after the zeroing has generation 1.
constexpr size_t kGenerations = size_t(8) << 10;
constexpr int kMaxGrid = 1024;
// Stage-2 work tickets, one 32-bit counter per call parity at 64 and 80: a
// call claims from counter[parity] and resets counter[parity ^ 1] (last used
// by the previous call, which has exited) for the next call.
constexpr size_t kWorkCounter = 64;
// Packed-input counters, one 32-bit word per call parity at 128 and 144 (a
// 128-byte line of their own): every input pack adds one with release
// semantics once its rows are published; a call counts on counter[parity]
// and resets counter[parity ^ 1] (last used by the previous call, which has
// exited) for the next call, as the work counter. A routed CTA's input relay
// and a shared CTA's up/gate wait for the call's token count on one word
// instead of acquiring every token's flag.
constexpr size_t kPackedCount = 128;
// Router weights landed, one 16-byte slot per K split of the last expert
// tile: the shared CTAs' L2 prefetch waits on it.
constexpr size_t kRouterLanded = 256;
// The route records of every call token (this group's written by this rank,
// the peer group's pushed by the peer rank rank ^ GROUP_RANKS) live in their
// own lines below (kRouteLines).
constexpr size_t kRouterRecords = size_t(32) << 10;
static_assert(kWorkCounter + 32 <= kPackedCount && kPackedCount + 128 <= kRouterLanded);
static_assert(kRouterLanded + 16 * kRouterSplits <= kGenerations &&
              kGenerations + 4 * size_t(kMaxGrid) <= kRouterRecords);
// Polled hand-offs of stage 1 each own a 128-byte line, so the CTAs polling
// one token's record do not queue behind the polls of the others on a few hot
// lines: the route records of every call token (two 16-byte records, parity
// double buffered).
constexpr size_t kLine = 128;
constexpr size_t kRouteLines = kRouterRecords + 8 * size_t(kRouterSplits) * kMaxTokens * E;
constexpr size_t kRouteLineParity = kLine * kMaxTokens;
// The shared up/gate and down publication flags of the twelve shared CTAs,
// one 128-byte line each.
constexpr size_t kGuLines = kRouteLines + 2 * kRouteLineParity,
                 kDownLines = kGuLines + kLine * kShared;
constexpr size_t kSharedInput = (kDownLines + kLine * kShared + 0xffff) & ~size_t(0xffff);
constexpr size_t kSharedInputScale = kSharedInput + size_t(kMaxTokens) * H;
constexpr size_t kRoutedInput = kSharedInputScale + size_t(kMaxTokens) * (H / 32);
constexpr size_t kRoutedInputScale = kRoutedInput + size_t(kMaxTokens) * (H / 2);
constexpr size_t kSharedMid = kRoutedInputScale + size_t(kMaxTokens) * (H / 16);
constexpr size_t kSharedMidScale = kSharedMid + size_t(kMaxTokens) * I;
constexpr size_t kSharedPartials = size_t(6) << 20;
static_assert(kSharedMidScale + size_t(kMaxTokens) * (I / 32) <= kSharedPartials);
static_assert(kRouteLines % 128 == 0 && kSharedInputScale % 16 == 0 && kRoutedInput % 16 == 0 &&
              kRoutedInputScale % 16 == 0 && kSharedMid % 128 == 0 && kSharedMidScale % 16 == 0);
// FC1 outputs (FC2 inputs) per group: N x 192 NVFP4 value bytes in the FC2 B
// canonical layout (N8 blocks of 1536 bytes), then N columns x 24 UE4M3 scale
// bytes (at N x 192). Published per (group, FC1 unit) by generation flags.
constexpr size_t kMid = size_t(12) << 20, kMidGroup = 7168;
__host__ __device__ constexpr int mid_scales(int n) { return n * (I / 2); }
static_assert(mid_scales(kMaxWidth) + kMaxWidth * (I / 16) <= int(kMidGroup));
static_assert(kSharedPartials + size_t(kMaxTokens) * H * 4 <= kMid);
// The six FC1 publication flags of a group share one 128-byte line of their
// own (polled by the CTAs staging the group's FC2 units).
constexpr size_t kMidFlags = kMid + kMidGroup * kMaxGroups, kMidFlagLine = 128;
// Routed FC2 outputs: flag-in-data records {six BF16 alpha-scaled rows
// 768u + j + 128m (m = 0..5), generation} indexed [route][unit u][j].
constexpr size_t kRoutedOut = size_t(16) << 20;
static_assert(kMidFlags % kMidFlagLine == 0 && 16 * kFc1Units <= kMidFlagLine &&
              kMidFlags + kMidFlagLine * size_t(kMaxGroups) <= kRoutedOut);
constexpr size_t kRoutedOutRouteBytes = 16 * size_t(kFc2Units) * 128;
// DP2 entry gather: the peer group's BF16 hidden rows, pushed by the peer
// rank ^ GROUP_RANKS as single-copy-atomic records {six BF16, generation}
// indexed [parity][call token][column / 6].
constexpr size_t kGather = kRoutedOut + kRoutedOutRouteBytes * kMaxRoutes;
constexpr size_t kGatherParityBytes = 16 * size_t(kMaxTokens) * (H / 6);
// Pushed all-reduce records {6 BF16, generation}: [parity][segment][sender][j],
// segment = (token, FC2 unit), j = 0..127.
constexpr size_t kCombineRecords = kGather + 2 * kGatherParityBytes;
constexpr size_t kCombineParityBytes = 16 * size_t(kFc2Units * kMaxTokens) * WORLD * 128;
// Reduced rows of large calls {BF16 x6, generation}, pushed by a segment's
// owner rank to the other ranks of its group: [parity][segment][j].
constexpr size_t kResultRecords = kCombineRecords + 2 * kCombineParityBytes;
constexpr size_t kResultParityBytes = 16 * size_t(kFc2Units * kMaxTokens) * 128;
static_assert(kGather % 128 == 0 && kCombineRecords % 128 == 0 && kResultRecords % 128 == 0 &&
              kResultRecords + 2 * kResultParityBytes <= kArenaBytes);

// Tensor maps encoded once per plan, and the device-sized grid.
enum MapId {
  RouterWeight,
  RoutedFc1Value,
  RoutedFc1Scale,
  RoutedFc2Full,
  RoutedFc2K128,
  SharedFc1Value,
  SharedInputValue,
  SharedFc2Value,
  SharedMidValue,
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
} // namespace mega_moe_b5_16::kernels
