#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda.h>

#include "include/sm100/common/params.hpp"

// Launch geometry, shared/tensor memory, private arena layout and launch
// arguments, shared by the kernel and the host plan.
namespace mega_moe_b3_4::kernels {
// The grid is fixed at kGrid CTAs (the host checks that they are
// co-resident): the last kShared CTAs own the shared expert, the other
// kMinRouted CTAs stream routed expert work. Every group splits into 6 FC1
// units (64 gate + 64 up rows, full K) and 8 FC2 units (768 output rows, full
// K384).
constexpr int kMinRouted = 128, kShared = 12, kGrid = kMinRouted + kShared;
constexpr int kFc1Units = I / 64, kFc2Rows = 768, kFc2Units = H / kFc2Rows;
constexpr int kFc2UnitPages = kFc2Rows / 256;
constexpr int kConsumers = 256, kProducers = 128, kThreads = 384;
constexpr int kSmemBytes = 232448;
static_assert(kSmemBytes == 227 * 1024 && kFc1Units == 6 && kFc2Units == 8 && kFc2UnitPages == 3);
// A group holds up to eight routes of one expert in token order; an expert
// with n routes forms ceil(n/8) groups. The bound is reached with 128 active
// experts, each holding one route or a remainder of a full group, plus the
// full groups of the remaining routes.
constexpr int kMaxGroups = (kMaxRoutes + 7 * E) / 8;
static_assert(kMaxGroups == 136);
// Router jobs: 16 experts x one K512 split, looping over the token chunks of
// this rank's data-parallel group.
// The router jobs, the critical path of stage 1, run on the first-launched
// CTAs 0..95; CTAs kPackBase.. (96..127) push the entry gather and pack the
// first 32 call tokens.
constexpr int kRouterSplits = 12, kRouterJobs = (E / 16) * kRouterSplits, kRouterBase = 0;
constexpr int kPackBase = kRouterBase + kRouterJobs, kPackCtas = kMaxGroupTokens;
static_assert(kPackBase + kPackCtas == kMinRouted);
// Route selection of this group's token i runs on the producers of router
// CTA kSelectBase + i (done with their token chunks long before the router
// records exist), not on CTAs 96..127, whose producers push the entry gather:
// the route records crossing to the peer never queue behind those stores.
constexpr int kSelectBase = kRouterBase + kRouterJobs - kMaxGroupTokens;
static_assert(kSelectBase >= kRouterBase);

// ---- Control region of every CTA (bytes 0..8191) ----
constexpr int kTmemSlot = 0, kGeneration = 8;
// Routed barriers. Ring slots: EMPTY (MMAs retired), LOADED (values landed),
// RAW (scale panel landed), SCALED (native scales resident in TMEM).
constexpr int kRingSlots = 3;
// FC1 pages of an own-first first unit requested before the groups are
// complete (as soon as this group's routes are in).
constexpr int kEarlyPages = 2;
static_assert(kEarlyPages <= kRingSlots);
constexpr int kBarEmpty = 16, kBarLoaded = kBarEmpty + 8 * kRingSlots;
constexpr int kBarRaw = kBarLoaded + 8 * kRingSlots, kBarScaled = kBarRaw + 8 * kRingSlots;
// Two accumulator buffers alternate between work units: FULL (unit MMAs
// complete) and FREE (drained by the epilogue warps).
constexpr int kBarAccFull = kBarScaled + 8 * kRingSlots, kBarAccFree = kBarAccFull + 16;
// Once per call: groups built, router weight pages landed, router token
// buffers full/free (three buffers: a pass reduces up to three chunks),
// router pages retired.
constexpr int kRouterBuffers = 3;
constexpr int kBarGroups = kBarAccFree + 16, kBarRouterPage = kBarGroups + 8;
constexpr int kBarXFull = kBarRouterPage + 16, kBarXFree = kBarXFull + 8 * kRouterBuffers;
constexpr int kBarRouterRetired = kBarXFree + 8 * kRouterBuffers;
static_assert(kBarRouterRetired + 8 <= 256);
constexpr int kGroupTotal = 256, kScanTotals = 260;
// Dynamic stage-2 schedule (bytes 288..511): the producer thread claims
// tickets one unit ahead and publishes them through a four-entry unit queue.
// FULL: ticket written (count 1); EMPTY: read by the two scale formatter
// warps, the MMA issuer and the four epilogue warps (count 7).
constexpr int kFormatters = 2;
constexpr int kQueueDepth = 4, kQueueReaders = kFormatters + 1 + 4;
constexpr int kBarUnitFull = 288, kBarUnitEmpty = kBarUnitFull + 8 * kQueueDepth;
// FC1 B operand halves (K 0..3071 and K 3072..6143): READY (staged for the
// next FC1 unit, to the MMA issuer) and FREE (the half's MMAs of the previous
// FC1 unit retired, to the epilogue). One phase per FC1 unit.
constexpr int kBarB = kBarUnitEmpty + 8 * kQueueDepth, kBarBFree = kBarB + 16;
// FC2 B operand double buffer (by FC2 unit ordinal): READY (scales stored),
// COPY (intermediate values landed) and FREE (the unit's MMAs retired).
constexpr int kBarFc2B = kBarBFree + 16, kBarFc2Copy = kBarFc2B + 16;
constexpr int kBarFc2Free = kBarFc2Copy + 16, kUnitQueue = kBarFc2Free + 16;
// Once per call: every call token's packed input (FC1 B source) is published.
constexpr int kBarInputs = kUnitQueue + 4 * kQueueDepth;
// Once per call: consumer warps 4-5 have adopted the other group's route
// records (count 64).
constexpr int kBarPeerAdopted = kBarInputs + 8;
static_assert(kBarPeerAdopted + 8 <= 512 && kBarInputs % 8 == 0);
// Route selection scratch (f32 raw[128], score[128]); later the per-expert
// 64-bit token masks of group construction.
constexpr int kSelectScratch = 512, kExpertMask = kSelectScratch;
constexpr int kRouteIds = 1536;                               // u32[48]: four packed expert ids
constexpr int kRouteWeights = kRouteIds + 4 * kMaxTokens;     // f32[48][4]
constexpr int kGroupExpert = kRouteWeights + 16 * kMaxTokens; // u16[136]
constexpr int kGroupSize = kGroupExpert + 2 * kMaxGroups;     // u16[136]
constexpr int kGroupRoutes = kGroupSize + 2 * kMaxGroups;     // u16[136][8]: route t*4+k
constexpr int kRouteGroup = kGroupRoutes + 16 * kMaxGroups;   // u16[192]: group slot of a route
// Group construction: per-warp ballots of the experts this rank's group
// selected, and their count (the own-first groups).
constexpr int kOwnBallot = kRouteGroup + 2 * kMaxRoutes, kOwnGroups = kOwnBallot + 16;
// Set by the epilogue once this CTA's stage-2 units are drained: the combine
// pushers then poll their route records without backing off.
constexpr int kStage2Done = kOwnGroups + 4;
// Combine push slots: the next unclaimed segment slot of this CTA (shared
// atomic counter, zeroed at entry) and the slot each of the three pusher
// groups claimed last.
constexpr int kPushGroups = 3;
constexpr int kPushNext = kStage2Done + 4, kPushClaim = kPushNext + 4;
// Set by the TMA producer once it has claimed past the last unit of the
// call (every unit is claimed, the stream is ending): the combine pushers
// then poll at the drained rate.
constexpr int kTail = kPushClaim + 4 * kPushGroups;
// Group construction: per expert, the group of its first split and the base
// of its further splits (group of split s >= 1 is base + s), u16[128] each.
constexpr int kExpertGroup0 = kTail + 4, kExpertGroupN = kExpertGroup0 + 2 * E;
// Combine: per segment slot n of this CTA (segment role + n R), set once this
// CTA has pushed its partial of the segment (zeroed at entry).
constexpr int kPushDone = kExpertGroupN + 2 * E;
// Combine: set (CTA-scope release) by the first pusher group that acquired
// the twelve shared down flags (zeroed at entry).
constexpr int kDownsNoted = kPushDone + 4 * kPushGroups;
// Group construction: the other group's per-expert 64-bit token masks,
// adopted by consumer warps 4-5 (merged into the expert masks once the
// own-first groups are published).
constexpr int kPeerMasks = (kDownsNoted + 4 + 7) / 8 * 8;
static_assert(kSelectScratch + 8 * E <= kRouteIds && kPeerMasks + 8 * E <= 8192);
// Shared barriers.
constexpr int kSgSlots = 4;
constexpr int kSgFull = 16, kSgEmpty = kSgFull + 8 * kSgSlots;
constexpr int kSdPages = 3;
constexpr int kSdFull = kSgEmpty + 8 * kSgSlots, kSdEmpty = kSdFull + 8 * kSdPages;
constexpr int kSdLoaded = kSdEmpty + 8 * kSdPages, kSdScales = kSdLoaded + 8;
constexpr int kSdTile = kSdScales + 8;
constexpr int kSharedBridge = 1024;
static_assert(kSdTile + 8 <= kSharedBridge && kSharedBridge + 1024 * 4 <= 8192);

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
// Native 32x128b scale panels per slot, the sources of tcgen05.cp.
constexpr int kNativeBytes = 12 * 512;
constexpr int kNative = kRing + kRingSlots * kPageBytes;
// FC1 B operand: eight token rows in the K-major, non-swizzled canonical
// layout (16-byte chunk c of column n at c*128 + n*16). Its scales go from
// global memory straight to tensor memory.
constexpr int kFc1Input = kNative + kRingSlots * kNativeBytes;
// FC2 B operand: two buffers of eight intermediate rows, the same canonical
// layout, 2 KiB apart.
constexpr int kFc2Input = kFc1Input + kChunk * (H / 2), kFc2InputStride = 2048;
static_assert(kChunk * (I / 2) <= kFc2InputStride);
// FC1 accumulators of one unit, [column][row], for the gate/up pairing.
constexpr int kBridge = kFc2Input + 2 * kFc2InputStride;
static_assert(kBridge + 128 * kChunk * 4 <= kSmemBytes);
// A drained FC1 tile's record words (288 bytes) and, per FC2 B buffer, the
// eight columns' six K64 scale words, staged in shared memory.
constexpr int kMidStage = kBridge + 128 * kChunk * 4;
constexpr int kFc2ScaleStage = kMidStage + 512;
static_assert(kFc2ScaleStage + 2 * kChunk * (I / 64) * 4 <= kSmemBytes);
static_assert(kRing % 1024 == 0 && kPageBytes % 1024 == 0 && kNative % 1024 == 0 &&
              kFc1Input % 1024 == 0 && kFc2Input % 1024 == 0);
// Router jobs stage two 16-expert weight pages, three token chunk buffers
// and the warp partials in the ring, before the first FC1 page.
constexpr int kRouterStride = 260; // floats; 260 = 4 mod 32
constexpr int kRouterK = 256, kRouterWeightPage = 16 * kRouterStride * 4;
// A chunk's token buffer holds the eight tokens' BF16 codes of every K of the
// two pages, 16 bytes per K: [page][k][t0..t7].
constexpr int kRouterXBuffer = 2 * kRouterK * 16;
constexpr int kRouterX = kRing + 2 * kRouterWeightPage; // [buffer][page][k]
constexpr int kRouterPartials = kRouterX + kRouterBuffers * kRouterXBuffer;
static_assert(kRouterWeightPage % 16 == 0 && kRouterX % 16 == 0);
// Warp partials of up to three token chunks reduced in one pass.
static_assert(kRouterPartials + kRouterBuffers * 8 * 128 * 4 <= kNative);
// A group holds at most kMaxGroupTokens / kChunk = 4 chunks: two passes.
static_assert(kMaxGroupTokens / kChunk <= 2 * kRouterBuffers);

// Routed tensor memory columns: two accumulator buffers of six N8
// accumulators (an FC1 unit uses the first), the resident FC1 input scales
// (96 K64 groups at two-column spacing), two FC2 input scale buffers (6
// groups each at two-column spacing, 16 columns apart), then one 48-column
// weight-scale bank per ring slot.
constexpr int kAccBuffer = 6 * kChunk;
constexpr int kAcc = 0, kFc1Sfb = 2 * kAccBuffer, kFc2Sfb = kFc1Sfb + 2 * (H / 64);
constexpr int kFc2SfbStride = 16, kSfaBank = kFc2Sfb + 2 * kFc2SfbStride;
static_assert(kFc1Sfb == 96 && kFc2Sfb == 288 && kSfaBank == 320 &&
              kSfaBank + kRingSlots * 48 <= 512);

// ---- Shared CTA payload ----
// Shared CTA s owns intermediate channels 32s..32s+31 (one MXFP8 scale group,
// so its quantization is CTA-local) and output rows 512s..512s+511.
constexpr int kSharedChannels = I / kShared, kSharedRows = H / kShared;
constexpr int kSharedTiles = kSharedRows / 128;
static_assert(kSharedChannels == 32 && kSharedTiles == 4);
// Shared up/gate: four slots of two K128 pages: 128 weight rows (32 gate,
// 32 zero, 32 up, 32 zero), the token rows, then native weight and input
// scale panels.
constexpr int kSgPages = 2, kSgItems = H / 128 / kSgPages;
// Per slot: two A pages, two B pages of T rows ([page][T][128 B], page
// stride T*128), one native SFA and one native SFB panel per page. Native
// SFB lane l carries tokens l and l+32.
constexpr int kSgA = 16384, kSgB = 2 * kSgA, kSgSfa = kSgB + kSgPages * 128 * kMaxTokens;
constexpr int kSgSfb = kSgSfa + kSgPages * 512, kSgSlotBytes = kSgSfb + kSgPages * 512;
static_assert(kSgSlotBytes % 1024 == 0 && kRing + kSgSlots * kSgSlotBytes <= kSmemBytes);
// Every token's 48 K128 input scale words, staged once for the up/gate
// stream as [page][token / 32][token lane] (32-bit words).
constexpr int kSgInSf = kRing + kSgSlots * kSgSlotBytes;
static_assert(kSgInSf + (H / 128) * 64 * 4 <= kSmemBytes && kMaxTokens <= 64);
// Shared down: a three-page ring of K384 tiles (three K128 SW128 panels),
// the token rows, raw weight and input scales.
constexpr int kSdPageBytes = 3 * 16384, kSdItems = kSharedTiles;
constexpr int kSdB = kRing + kSdPages * kSdPageBytes;
constexpr int kSdRaw = kSdB + I * kMaxTokens;
constexpr int kSdInputScale = kSdRaw + kSharedRows * (I / 32);
static_assert(kSdInputScale + (I / 32) * kMaxTokens <= kSmemBytes && kSdB % 1024 == 0);
// Shared tensor memory: four K32-phase accumulator chains of up to 64
// columns, one 8-column scale bank (SFA, then SFB) per native page; shared
// down accumulates its four tiles in the drained chains.
constexpr int kSgChain = 64, kSgBank = 256;
constexpr int kSdAcc = 0, kSdSfa = 320, kSdSfb = kSdSfa + kSharedTiles * 12;
static_assert(kSgBank + kSgSlots * kSgPages * 8 == kSdSfa && kSdSfb + 12 <= 512 &&
              4 * kSgChain == kSgBank && kSharedTiles * kSgChain <= kSgBank);

// ---- Private 32 MiB arena per rank, zeroed once at workspace creation ----
// Every flag and record carries the call generation; nothing is cleared per
// call.
// Call generations: CTA c counts the calls it executed in its own 32-bit
// word kGenerations + 4c (no shared atomic at entry). Every launch runs every
// CTA, so all CTAs (and all ranks executing the same call sequence) agree;
// the first call after the zeroing has generation 1.
constexpr size_t kGenerations = size_t(8) << 10;
// Stage-2 work tickets, one 32-bit counter per call parity at 64 and 80: a
// call claims from counter[parity] and resets counter[parity ^ 1] (last used
// by the previous call, which has exited) for the next call.
constexpr size_t kWorkCounter = 64;
// Router weights landed, one 16-byte slot per K split of the last expert
// tile: the shared CTAs' L2 prefetch waits on it.
constexpr size_t kRouterLanded = 256;
// The route records of every call token (this group's written by this rank,
// the peer group's pushed by the peer rank rank ^ GROUP_RANKS) and the
// packed-input flags live in their own lines below (kRouteLines,
// kInputLines).
constexpr size_t kRouterRecords = size_t(32) << 10;
static_assert(kRouterLanded + 16 * kRouterSplits <= kGenerations &&
              kGenerations + 4 * size_t(kGrid) <= kRouterRecords);
constexpr size_t kSharedInput = size_t(1) << 20;
static_assert(kRouterRecords + 8 * size_t(kRouterSplits) * kMaxTokens * E <= kSharedInput);
// Polled hand-offs of stage 1 each own a 128-byte line, so the CTAs polling
// one token's record or flag do not queue behind the polls of the others on a
// few hot lines: the route records of every call token (two 16-byte records,
// parity double buffered) and the packed-input flag of every call token.
constexpr size_t kLine = 128;
constexpr size_t kRouteLines = size_t(640) << 10;
constexpr size_t kRouteLineParity = kLine * kMaxTokens;
constexpr size_t kInputLines = kRouteLines + 2 * kRouteLineParity;
// The shared up/gate and down publication flags of the twelve shared CTAs,
// one 128-byte line each.
constexpr size_t kGuLines = kInputLines + kLine * kMaxTokens,
                 kDownLines = kGuLines + kLine * kShared;
static_assert(kDownLines + kLine * kShared <= kSharedInput);
static_assert(kRouterRecords + 8 * size_t(kRouterSplits) * kMaxTokens * E <= kRouteLines &&
              kInputLines + kLine * kMaxTokens <= kSharedInput);
constexpr size_t kSharedInputScale = kSharedInput + size_t(kMaxTokens) * H;
constexpr size_t kRoutedInput = kSharedInputScale + size_t(kMaxTokens) * (H / 32);
constexpr size_t kRoutedInputScale = kRoutedInput + size_t(kMaxTokens) * (H / 2);
constexpr size_t kSharedMid = kRoutedInputScale + size_t(kMaxTokens) * (H / 16);
constexpr size_t kSharedMidScale = kSharedMid + size_t(kMaxTokens) * I;
constexpr size_t kSharedPartials = size_t(2) << 20;
static_assert(kSharedMidScale + size_t(kMaxTokens) * (I / 32) <= kSharedPartials);
static_assert(kSharedInputScale % 16 == 0 && kRoutedInput % 16 == 0 &&
              kRoutedInputScale % 16 == 0 && kSharedMid % 128 == 0 && kSharedMidScale % 16 == 0);
// FC1 outputs (FC2 inputs) per group: 1536 NVFP4 value bytes in the FC2 B
// canonical layout, then eight columns x 24 UE4M3 scale bytes. Published
// per (group, FC1 unit) as the flag-in-data records below.
constexpr size_t kMid = size_t(4) << 20, kMidGroup = 1792, kMidScales = 1536;
static_assert(kMidScales == kChunk * (I / 2) && kMidScales + kChunk * (I / 16) <= kMidGroup);
static_assert(kSharedPartials + size_t(kMaxTokens) * H * 2 <= kMid);
// Routed FC2 outputs: flag-in-data records {six BF16 alpha-scaled rows
// 768u + j + 128m (m = 0..5), generation} indexed [route][unit u][j].
// FC1 outputs as flag-in-data records from kMid on (the image above gives
// their byte order): FC1 tile t of group g is 72 single-copy-atomic 8-byte
// records {word, generation}: words 0..63 are bytes 256t..256t+255 of the
// group's image (its value bytes), words 64+n the four scale bytes of column
// n, image bytes kMidScales + 24n + 4t.. .
constexpr int kMidRecords = 72;
constexpr size_t kMidTileBytes = size_t(kMidRecords) * 8;
static_assert(kMid + kMidTileBytes * kFc1Units * kMaxGroups <= (size_t(5) << 20));
constexpr size_t kRoutedOut = size_t(5) << 20;
constexpr size_t kRoutedOutRouteBytes = 16 * size_t(kFc2Units) * 128;
// DP2 entry gather: the peer group's BF16 hidden rows, pushed by the peer
// rank ^ GROUP_RANKS as single-copy-atomic records {six BF16, generation}
// indexed [parity][call token][column / 6].
constexpr size_t kGather = size_t(8) << 20;
static_assert(kRoutedOut + kRoutedOutRouteBytes * kMaxRoutes <= kGather);
constexpr size_t kGatherParityBytes = 16 * size_t(kMaxTokens) * (H / 6);
// Pushed all-reduce records {6 BF16, generation}: [parity][segment][sender][j],
// segment = (token, FC2 unit), j = 0..127.
constexpr size_t kCombineRecords = size_t(12) << 20;
static_assert(kGather + 2 * kGatherParityBytes <= kCombineRecords);
constexpr size_t kCombineParityBytes = 16 * size_t(kFc2Units * kMaxTokens) * WORLD * 128;
static_assert(kCombineRecords + 2 * kCombineParityBytes <= kArenaBytes);

// Tensor maps encoded once per plan, and the launch grid.
enum MapId {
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
} // namespace mega_moe_b3_4::kernels
