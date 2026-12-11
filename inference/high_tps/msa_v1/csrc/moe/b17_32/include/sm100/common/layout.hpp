#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda.h>

#include "include/sm100/common/params.hpp"

// Launch geometry, shared/tensor memory, private arena layout and launch
// arguments, shared by the kernel and the host plan.
namespace moe_b17_32::kernels {
// The grid is device sized (one CTA per SM, read from the device at plan
// time): the last shared_ctas(T) CTAs (at most kShared) own the shared
// expert, the other CTAs (at least kMinRouted) stream routed expert work or
// idle (below). kGrid is the minimum grid the host requires to be
// co-resident (the route kernel's cooperative launch). Every group splits
// into 6 FC1 units (64 gate + 64 up rows, full K) and 8 FC2 units (768
// output rows, full K384).
constexpr int kMinRouted = 128, kShared = 18, kGrid = kMinRouted + kShared;
// Calls of more than kWideGridTokens tokens stream on every non-shared CTA of
// the device (the further CTAs carry no stage-1 role: three more ring slots
// each in flight on the weight stream); smaller calls stream on kMinRouted
// CTAs and the further CTAs idle.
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
static_assert(kMaxGroups < 8192); // group ids: 16-bit tables, 13-bit unit field
// Router jobs: 16 experts x one K512 split, looping over the token chunks of
// this rank's data-parallel group.
// The router jobs, the critical path of stage 1, run on the first-launched
// CTAs 0..95; CTAs kPackBase.. (96..127) pack this group's call tokens.
constexpr int kRouterSplits = 12, kRouterJobs = (E / 16) * kRouterSplits, kRouterBase = 0;
// The builder CTA (it selects no route) warms its group construction code
// (build_groups, pass 0) only if it reaches it within this many cycles of its
// entry: later, the remote route records would wait for the warm-up.
constexpr long long kWarmBuildCycles = 16000;
constexpr int kPackBase = kRouterBase + kRouterJobs, kPackCtas = 32;
static_assert(kPackBase + kPackCtas == kMinRouted);
// Route selection runs on the producers of router CTAs kSelectBase.. (done
// with their token chunks long before the router records exist), not on CTAs
// 96..127, whose threads pack the input rows and push them to the peer: the
// route records crossing to the peer never queue behind those stores. A rank
// selects the tokens it routes: with the router split (a group of at least
// two chunks) its chunks q, q + 4, ... (at most kMaxGroupTokens / 4 = 32
// tokens), the j-th of them on CTA kSelectBase + j; without the split (one
// chunk) all eight tokens.
constexpr int kSelectCtas = kMaxGroupTokens / GROUP_RANKS;
constexpr int kSelectBase = kRouterBase + kRouterJobs - kSelectCtas;
static_assert(kSelectBase >= kRouterBase && kSelectCtas * GROUP_RANKS == kMaxGroupTokens);
// The group token selected on CTA `role` by group rank q (-1: none; may lie
// beyond the group).
__host__ __device__ constexpr int select_index(int role, int q, bool split) {
  return role < kSelectBase || role >= kSelectBase + kSelectCtas ? -1
         : split ? kChunk * (q + GROUP_RANKS * ((role - kSelectBase) / kChunk)) +
                       (role - kSelectBase) % kChunk
         : role - kSelectBase < kChunk ? role - kSelectBase
                                       : -1;
}
// The input pack, in pack items: this rank's group's call tokens only (item
// i is token group_begin + i, rows local at entry); the peer group's tokens
// arrive packed from the peer rank. Items p + kPackCtas r (r < kPackCtaRounds)
// on pack CTA 96 + p from the start of the call, by all 384 of its threads (a
// pack CTA has no other role): every token of the group, so no pack waits for
// the router passes. Every pack row is bulk-copied into shared memory at the
// call's entry (kPackRows), so no round waits for its row's load. The shared
// CTAs pack nothing (their shared expert runs in the FC1 / FC2 kernels).
constexpr int kPackCtaRounds = kMaxGroupTokens / kPackCtas;
static_assert(kPackCtaRounds * kPackCtas == kMaxGroupTokens);
// A packed row: shared input values and scales, routed input values and
// scales.
constexpr int kPackedRowBytes = H + H / 32 + H / 2 + H / 16;

// ---- Control region of every CTA (bytes 0..8191) ----
constexpr int kTmemSlot = 0, kGeneration = 8;
// A router CTA's completed router passes (int, written by its consumer thread
// 0 after each pass, zeroed at entry): its route selection starts once the
// pass of its token's chunk is done.
constexpr int kRouterPassesDone = 4;
// The next page of the stage-1 L2 prefetch of this CTA's expert's FC1 tile 0
// (int, 1 at entry), claimed by a shared-memory atomic by its issuer
// (routed_prefetch_first on a router CTA, prefetch_pack_round on a pack CTA),
// so no page is requested twice.
constexpr int kPrefetchNext = 12;
// Routed barriers. Ring slots: EMPTY (MMAs retired), LOADED (values landed),
// RAW (scale panel landed), SCALED (native scales resident in TMEM).
constexpr int kRingSlots = 3;
// FC1 pages of a CTA's first unit requested before the groups are complete
// (kEarlyPages) and its first ring fill (kFirstPages): no page is early (the
// route kernel requests no ring page), and the FC1 kernel's TMA producer
// requests the whole first ring fill.
constexpr int kEarlyPages = 0, kFirstPages = kRingSlots;
static_assert(kEarlyPages <= kFirstPages && kFirstPages <= kRingSlots);
constexpr int kBarEmpty = 16, kBarLoaded = kBarEmpty + 8 * kRingSlots;
constexpr int kBarRaw = kBarLoaded + 8 * kRingSlots, kBarScaled = kBarRaw + 8 * kRingSlots;
// Two accumulator regions alternate between work units (Acct): FULL (unit
// MMAs complete) and FREE (drained by the epilogue warps).
constexpr int kBarAccFull = kBarScaled + 8 * kRingSlots, kBarAccFree = kBarAccFull + 16;
// Once per call: groups built, router weight pages landed, router token
// buffers full (one write-once buffer per token chunk this rank routes: no
// producer ever waits for a pass to free one), router pages retired. A rank
// routes at most four chunks (a group of one chunk is routed by each of its
// ranks; from two chunks the group's chunks are split over its four ranks,
// at most sixteen chunks: ceil(16 / 4) = 4), in passes of up to four
// (kRouterPass4).
constexpr int kRouterPassChunks = 2, kRouterBuffers = 8;
static_assert((kMaxGroupTokens / kChunk + GROUP_RANKS - 1) / GROUP_RANKS <= kRouterBuffers);
constexpr int kBarGroups = kBarAccFree + 16, kBarRouterPage = kBarGroups + 8;
constexpr int kBarXFull = kBarRouterPage + 16;
constexpr int kBarRouterRetired = kBarXFull + 8 * kRouterBuffers;
// Once per call (kBarPacked): a pack CTA's input pack has read its row buffers
// (ring slots 0-1) for the last time (arrived by the pack; the route kernel
// requests no page into those slots, so nothing waits on it). kBarPackRow:
// reserved.
constexpr int kBarPackRow = kBarRouterRetired + 8, kBarPacked = kBarPackRow + 8;
static_assert(kBarPacked + 8 <= 256);
constexpr int kGroupTotal = 256, kScanTotals = 260;
// The number of region-2 (hot own) groups, after the scan totals.
constexpr int kHotGroups = kScanTotals + 16;
// Dynamic stage-2 schedule (bytes 288..511): the producer thread claims
// tickets one unit ahead and publishes them through a four-entry unit queue.
// FULL: ticket written (count 1); EMPTY: read by the two scale formatter
// warps, the MMA issuer and the four epilogue warps (count 7). The FC1 units
// alone (then one end marker) also go through a four-entry stager queue,
// read by the four FC1 B stager warps (count 4; the same warps push combine
// segments in the FC2 kernel).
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
// FC1 kernel, once per call: the four stager warps have issued the loads of
// the CTA's first two B chunks (count 4). The TMA producer requests the rest
// of its first ring fill only then: the chunks' input reads (L2) are ahead
// of the first-fill page burst in the memory system, while the weight stream
// does not wait for the chunks' stores and tensor-memory scale copies.
constexpr int kBarBIssued = kStagerQueue + 4 * kQueueDepth;
static_assert(kBarBIssued % 8 == 0 && kBarBIssued + 8 <= 512);
// FC2 kernel, once per call: the K256 value panel of the first page of the
// CTA's second FC2 unit has landed in kFc2Extra (EXTRA, count 1).
constexpr int kBarExtra = kBarBIssued + 8;
static_assert(kBarExtra % 8 == 0 && kBarExtra + 8 <= 512);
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
// Set by the epilogue once this CTA's stage-2 units are drained: the combine
// pushers then poll their route records without backing off.
constexpr int kStage2Done = kOwnGroups + 4;
// Group construction: this group's tokens whose route records are adopted.
constexpr int kOwnAdopted = kStage2Done + 4;
// Reserved push slots: kPushNext and one kPushClaim slot per pusher group.
// The pushers claim their segments from the arena's push counter (their
// claim slots: kPushSlots below).
constexpr int kPushGroups = 4;
constexpr int kPushNext = kOwnAdopted + 4, kPushClaim = kPushNext + 4;
// Stage 1: build_groups' warm-up decision (thread 0's, read by every
// producer thread after one barrier), in the reserved push slot kPushNext.
constexpr int kBuildWarm = kPushNext;
// Set by the TMA producer once it claims into the call's last FC2 pass or
// past the end (the stream is ending), and at the push start on a shared or
// idle CTA: the combine pushers then poll at the drained rate.
constexpr int kTail = kPushClaim + 4 * kPushGroups;
// Group construction: per expert, the first route slot of its run
// (kExpertGroup0, u16[128]); kExpertGroupN (u16[128]) is reserved.
constexpr int kExpertGroup0 = kTail + 4, kExpertGroupN = kExpertGroup0 + 2 * E;
static_assert(kExpertGroup0 % 2 == 0);
// The push-order area (per pusher group, int[kMaxPushSegments] of segments
// and of keys): it holds the pusher groups' claim slots (kPushSlots) and the
// claim order of the call's last FC2 pass (kLastPassOrder).
constexpr int kMaxPushSegments = 32;
static_assert(kFc2Units * kMaxTokens <= kMaxPushSegments * kMinRouted);
constexpr int kPushOrder = (kExpertGroupN + 2 * E + 3) & ~3;
// The push ticket each pusher group claimed last, one slot per group index
// (below kPushGroupsMax: groups 1 and 3 on a routed CTA, 0-1 on a shared CTA,
// 0-5 on an idle CTA, whose control region leaves this area unused otherwise).
constexpr int kPushGroupsMax = kThreads / 64, kPushSlots = kPushOrder;
// The stager queue's FULL (count 1) and EMPTY (count kStagerReaders) barriers.
constexpr int kBarStagerFull = (kPushOrder + 4 * 2 * kMaxPushSegments * kPushGroups + 7) & ~7;
constexpr int kBarStagerEmpty = kBarStagerFull + 8 * kQueueDepth;
static_assert(kBarStagerEmpty + 8 * kQueueDepth <= 8192);
// Ring slot s's value panels land on their own barriers so a page's first
// MMAs follow its first panel: an FC1 page's K256 panels 0 and 1 on PANEL
// (slot s, panel j at kBarPanel + 16 s + 8 j), panel 2 on LOADED; an FC2
// page's K256 panel on PANEL 0, its K128 panel on LOADED (PANEL 1 completes
// on its arrival alone). Each completes once per use of the slot.
constexpr int kPanelBarriers = 2;
constexpr int kBarPanel = (kBarStagerEmpty + 8 * kQueueDepth + 7) & ~7;
static_assert(kBarPanel + 8 * kPanelBarriers * kRingSlots <= 8192);
// The claim order of the call's last FC2 pass (u16[group_total()]: the
// groups by width, N32 first, then N16, then N8, each in claim order), built
// by the epilogue warps at the start of stage 2 in the push-order area past
// the claim slots (unused by routed CTAs otherwise), its once-per-call
// barrier (READY, count 1) and the four epilogue warps' totals of its build.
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
constexpr int kSdTile = kSdScales + 8;
// TILE completes once per shared down job (the job's MMAs have read its token
// rows and scales). PASS: reserved.
constexpr int kSdPass = kSdTile + 8;
constexpr int kSharedBridge = 1024;
static_assert(kSdPass + 8 <= kSharedBridge && kSharedBridge + 1024 * 4 <= 8192);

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
// FC2 kernel: the FC1 B buffers are unused; before the wait they take the K256
// value panel (SW128, 256 rows) of the first page of the CTA's already claimed
// second unit, so at the FC1 kernel's completion each CTA holds four pages'
// K256 panels, its three ring slots' and this one (that page's ring slot
// later takes its K128 panel alone).
constexpr int kFc2Extra = kFc1Input;
constexpr int kFc2InputStride = (kMaxWidth / kChunk) * kFc2Block;
static_assert(kFc2Block == 1536 && kFc2InputStride == 6144);
static_assert(kFc2Extra % 1024 == 0 && kFc2Extra + kFc2PagePanel <= kFc2Input);
// The FC1 B stager's scale staging slot (one chunk's 96 16-byte pieces of
// K64 scale words, column n's at n * 1536 / N, written and read within the
// chunk's store) over FC2 B buffer 1, which the FC1 kernel does not use (the
// FC2 B operands are staged in the FC2 kernel only).
constexpr int kFc1ScaleSlot = 1536, kFc1ScaleStage = kFc2Input + kFc2InputStride;
static_assert(2 * kFc1ScaleSlot <= kFc2InputStride && kFc1ScaleStage % 16 == 0 &&
              kFc1ScaleSlot == 32 * 48);
// FC1 accumulators of one unit, per epilogue warp (its lane quadrant holds
// the gate and up rows of its sixteen channels, see the RoutedFc1Value map):
// [column][lane] with a padded column stride (a quarter-warp reading 16-byte
// runs of eight columns hits 32 distinct banks), for the gate/up pairing, in
// rounds of kBridgeCols columns; warp w's bridge at w kBridgeWarp floats.
constexpr int kBridgeCols = kChunk, kBridgeStride = 32 + 4,
              kBridgeWarp = kBridgeCols * kBridgeStride;
constexpr int kBridge = kFc2Input + 2 * kFc2InputStride;
// The FC2 B operand's scale panels of the two FC2 B buffers (the cp-format
// source of tcgen05.cp.32x128b: three 512-byte panels per buffer, row n =
// column n's scale words {2k, -, 2k + 1, -} of panel k), after the bridge.
constexpr int kFc2PanelBytes = 3 * 512;
constexpr int kFc2Panels = (kBridge + 4 * kBridgeWarp * 4 + 127) & ~127;
static_assert(kFc2Panels + 2 * kFc2PanelBytes <= kSmemBytes);
// A pack CTA's BF16 input rows (12 KiB each, one per round), bulk-copied at
// entry into ring slots 0-1 (the route kernel requests no ring page;
// write-once barriers: the router token-buffer barriers, unused on a pack
// CTA).
constexpr int kPackRowBytes = H * 2, kPackRows = kRing;
static_assert(kPackRows + kPackCtaRounds * kPackRowBytes <= kRing + 2 * kPageBytes &&
              kPackCtaRounds <= kRouterBuffers && kPackRows % 128 == 0);
// A packed row crosses to the peer from a staging copy in shared memory as
// whole 16-byte pieces: two buffers (alternate rounds) over the routed CTA's
// FC2 B buffers and bridge, which the route kernel does not use otherwise.
constexpr int kPackStage = kFc2Input;
static_assert(kPackStage + 2 * kPackedRowBytes <= kSmemBytes && kPackedRowBytes % 16 == 0 &&
              kPackStage % 16 == 0);
static_assert(kBridge + 4 * kBridgeWarp * 4 <= kSmemBytes && kBridge % 16 == 0 &&
              (kBridgeStride * 4) % 16 == 0 && kBridgeStride % 32 == 4 &&
              (kBridgeWarp * 4) % 16 == 0);
// Stage-1-only tables in ring slot 2, which the router does not use (its
// pages and token buffers end below it, its partials lie above it) and the
// route kernel never fills with pages (kBarGroups is arrived after their last
// read, with an async-proxy fence): the route selection scratch (f32 raw[128],
// score[128]); on the builder CTA the per-expert token masks of group
// construction (u64[kMaxTokens / 64][E], word-major: the 32 lanes of a warp
// reading one word of 32 experts hit distinct banks), the route ids (each
// token's route record, below: four packed expert ids), and per (word,
// expert) the exclusive prefix counts of this group's / the other group's
// routes of the expert in the earlier words (u32[kMaxTokens / 64][E]: own |
// other << 16) and per expert its own and total route counts (u32[E]: own |
// all << 16), so a route's slot takes one mask word instead of a pass over
// all of them.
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
              kExpertCounts + 4 * E <= kRing + 3 * kPageBytes && kEarlyPages <= 2);
static_assert(kRing % 1024 == 0 && kPageBytes % 1024 == 0 && kPageValues % 1024 == 0 &&
              kFc1Input % 1024 == 0 && kFc2Input % 1024 == 0);
// Router jobs stage two 16-expert weight pages, one buffer per token chunk
// and the warp partials of a pass in the ring, before the first FC1 page.
constexpr int kRouterStride = 260; // floats; 260 = 4 mod 32
constexpr int kRouterK = 256, kRouterWeightPage = 16 * kRouterStride * 4;
// A chunk's token buffer holds the eight tokens' BF16 codes of every K of the
// two pages, 16 bytes per K: [page][k][t0..t7].
constexpr int kRouterXBuffer = 2 * kRouterK * 16;
constexpr int kRouterX = kRing + 2 * kRouterWeightPage; // [buffer][page][k]
static_assert(kRouterX + kRouterBuffers * kRouterXBuffer <= kRing + 2 * kPageBytes);
static_assert(kRouterWeightPage % 16 == 0 && kRouterX % 16 == 0);
// Warp partials of up to four token chunks reduced in one pass (kRouterPass4),
// over the FC1 B buffers (unused otherwise in the route kernel): ring slot
// 2's route selection scratch is written while the last pass still runs.
constexpr int kRouterPass4 = 2 * kRouterPassChunks;
constexpr int kRouterPartials = kFc1Input;
static_assert(kRouterPartials + kRouterPass4 * 8 * 128 * 4 <= kFc2Input);
// A group holds at most kMaxGroupTokens / kChunk = 16 chunks.
static_assert(kMaxGroupTokens % kChunk == 0);

// Routed tensor memory columns: two accumulator buffers of six N8
// accumulators (an FC1 unit uses the first, N columns wide; in the FC2
// kernel the FC2 units alternate region X, columns 0..191, and region Y,
// columns 192..287 (N8 / N16 only): the FC1 scale columns 96..287 hold
// nothing there; see Acct in op_routed.cuh), the resident FC1 input scales
// (FC1 kernel; 96 K64 groups at two-column spacing; lane n of every lane
// group holds column n, so N8, N16 and N32 share them), two FC2 input scale
// buffers (6 groups each at two-column spacing, 16 columns apart), then one
// 48-column weight-scale bank per ring slot.
constexpr int kAccBuffer = 6 * kChunk;
constexpr int kAcc = 0, kFc1Sfb = 2 * kAccBuffer, kFc2Sfb = kFc1Sfb + 2 * (H / 64);
constexpr int kFc2SfbStride = 16, kSfaBank = kFc2Sfb + 2 * kFc2SfbStride;
static_assert(kFc1Sfb == 96 && kFc2Sfb == 288 && kSfaBank == 320 &&
              kSfaBank + kRingSlots * 48 <= 512 && 6 * kWideN == 2 * kAccBuffer &&
              6 * kMaxWidth <= kFc2Sfb && kMaxWidth <= 32);

// ---- Shared CTA payload ----
// shared_ctas(T) shared CTAs (twelve or eighteen): part j = s / 6 of the
// call's tokens (shared_parts(T) parts of whole chunks) and block b = s % 6
// of the work. Up/gate: CTA s owns the 64-channel block b (two MXFP8 scale
// groups, so its quantization stays CTA-local; 64 gate + 64 up rows fill the
// M128 tile, no zero rows) for token part j, in one wave of at most
// kWaveTokens tokens (N = the wave's tokens). Down: CTA s runs the jobs s,
// s + shared_ctas(T), ... (shared down below).
constexpr int kGuBlocks = 6, kSharedParts = kShared / kGuBlocks, kGuChannels = I / kGuBlocks;
constexpr int kSharedRows = H / kGuBlocks, kSharedTiles = kSharedRows / 128, kSdPassTiles = 4;
static_assert(kSharedParts == 3 && kGuChannels == 64 && kSharedTiles == 8 &&
              kSharedTiles == 2 * kSdPassTiles);
// The up/gate wave's most tokens (kWaveTokens below).
constexpr int kPartWaveTokens = 96;
// Token parts of a call of T tokens: the fewest (two or three) whose part fits
// one up/gate wave (a second wave would read the block's weights again). A
// shared CTA has nothing to stream once its shared work is done, so a call of
// at most 2 kPartWaveTokens tokens takes twelve shared CTAs; the six further
// CTAs join the routed CTAs in the FC1 / FC2 kernels of calls of more than
// kWideGridTokens tokens and idle otherwise.
__host__ __device__ constexpr int shared_parts(int tokens) {
  return tokens > 2 * kPartWaveTokens ? kSharedParts : 2;
}
// The shared CTAs of a call: the last shared_ctas(T) CTAs of the grid.
__host__ __device__ constexpr int shared_ctas(int tokens) {
  return kGuBlocks * shared_parts(tokens);
}
// Token part j of a call of T tokens: whole chunks, [part_first(j), part_first(j + 1)).
__host__ __device__ constexpr int part_first(int j, int tokens) {
  return kChunk * ((j * (tokens / kChunk)) / shared_parts(tokens));
}
// The most tokens of any part (the B box rows of the shared TMA maps).
__host__ __device__ constexpr int part_max(int tokens) {
  return kChunk * ((tokens / kChunk + shared_parts(tokens) - 1) / shared_parts(tokens));
}
static_assert(part_max(kMaxTokens) <= kPartWaveTokens &&
              part_max(2 * kPartWaveTokens) <= kPartWaveTokens && part_max(kMinTokens) == 8 &&
              shared_ctas(kMaxTokens) == kShared);
// Shared up/gate: three slots of two K128 pages: 128 weight rows (64 gate,
// 64 up), the token rows, then native weight and input scale panels.
constexpr int kSgPages = 2, kSgItems = H / 128 / kSgPages;
// The shared expert runs the call's tokens in waves of at most kWaveTokens
// (one pass over the CTA's weights per wave): N = the wave's tokens. Every
// token part fits one wave (part_max(kMaxTokens) <= kWaveTokens).
constexpr int kWaveTokens = kPartWaveTokens, kWaveLanes = kWaveTokens / 32;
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
// (six 128-row tiles, one K32 chain per tile and token) for call
// tokens 64b..64b+63, numbered unit-major (job x: unit x / B, block x % B,
// B = ceil(T / 64)); shared CTA s runs jobs s, s + shared_ctas(T), ... in
// order, so the shared rows of the units complete in FC2 pass order. A
// three-page ring of K384 tiles (three K128 SW128 panels), the block's token
// rows, the unit's raw weight scales and the block's input scales.
constexpr int kSdBlockTokens = 64, kSdUnitTiles = kFc2Rows / 128;
constexpr int kSdPageBytes = 3 * 16384;
constexpr int kSdB = kRing + kSdPages * kSdPageBytes;
constexpr int kSdRaw = kSdB + I * kSdBlockTokens;
constexpr int kSdInputScale = kSdRaw + kFc2Rows * (I / 32);
static_assert(kSdUnitTiles == 6 && kSdInputScale + (I / 32) * kSdBlockTokens <= kSmemBytes &&
              kSdB % 1024 == 0 && kSdRaw % 16 == 0 && kSdInputScale % 16 == 0);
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
// down (FC2 kernel) accumulates its six tiles in the chains' columns, its
// scales over the up/gate scale banks (up/gate runs in the FC1 kernel).
constexpr int kSgChain = kWaveTokens, kSgBank = 4 * kSgChain;
// Shared down jobs: the six tiles' accumulators of 64 columns (below kSgBank),
// the unit's six tiles' weight scales (12 columns each) over the up/gate
// scale banks, then the block's input scales (4 columns per K128 panel:
// tokens lane and lane + 32).
constexpr int kSdAcc = 0, kSdSfa = kSgBank, kSdSfb = kSdSfa + kSharedTiles * 12;
static_assert(kSgBank + kSgSlots * kSgPages * 8 <= 512 && kSdSfb + 12 <= 512 &&
              4 * kSgChain == kSgBank && kSdUnitTiles * kSdBlockTokens <= kSgBank &&
              kSdUnitTiles <= kSharedTiles);

// ---- Private 112 MiB arena per rank, zeroed once at workspace creation ----
// Every flag and record carries the call generation; nothing is cleared per
// call.
// Call generations: CTA c counts the calls it executed in its own 32-bit
// word kGenerations + 4c (no shared atomic at entry). Every launch runs every
// CTA, so all CTAs (and all ranks executing the same call sequence) agree;
// the first call after the zeroing has generation 1.
constexpr size_t kGenerations = size_t(8) << 10;
constexpr int kMaxGrid = 1024;
// FC1 work tickets, one 32-bit counter per call parity at 64 and 80: a call
// claims from counter[parity] and resets counter[parity ^ 1] (last used by
// the previous call, which has exited) for the next call. (The FC2 kernel's:
// kWork2Counter below.)
constexpr size_t kWorkCounter = 64;
// Combine push tickets, one 32-bit counter per call parity at 128 and 144
// (reset like the work counters): every pusher group of every CTA claims the
// call's push indices m = u T + t (FC2 pass-major) from it.
constexpr size_t kPushCounter = 128;
// Input-pack completion tickets, one 32-bit counter per call parity at 192
// and 208 (reset like the work counters): every pack CTA (kPackers) takes one
// after publishing its tokens' flags; the last one publishes the group's
// packed rows to the peer rank (kPackedFlags).
constexpr size_t kPackCounter = 192;
constexpr int kPackers = kPackCtas;
constexpr size_t kInputFlags = 256, kGuFlags = kInputFlags + 16 * 32;
// Router weights landed, one 16-byte slot per K split of the last expert tile
// (in the input flag slots): the shared CTAs' L2 prefetch and the router
// CTAs' paced FC1 prefetch wait on it.
constexpr size_t kRouterLanded = kInputFlags;
constexpr size_t kDownFlags = kGuFlags + 16 * kShared;
// The route records of every call token (each written by the rank that
// selected the token: under the router split any rank of the token's group,
// otherwise this rank or, for the peer group's tokens, the peer rank rank ^
// GROUP_RANKS) and the packed-input flags live in their own lines below
// (kRouteLines, kInputLines); the remaining flag slots at kInputFlags are
// reserved.
constexpr size_t kRouterRecords = size_t(32) << 10;
static_assert(kWorkCounter + 32 <= kPushCounter && kPushCounter + 32 <= kPackCounter &&
              kPackCounter + 32 <= kInputFlags);
// Group g's packed-rows flag (one line per group, in the shared flag slots),
// written into the peer rank's arena by group g's last packing CTA: the peer
// group's tokens are all packed and their rows present.
constexpr size_t kPackedFlags = 1024;
static_assert(kPackedFlags >= kGuFlags && kPackedFlags + 2 * 128 <= kDownFlags + 16 * kShared);
static_assert(kDownFlags + 16 * kShared <= kGenerations &&
              kGenerations + 4 * size_t(kMaxGrid) <= kRouterRecords);
// Polled hand-offs of stage 1 each own a 128-byte line, so the CTAs polling
// one token's record or flag do not queue behind the polls of the others on a
// few hot lines: the route records of every call token (two 16-byte records,
// parity double buffered) and the packed-input flag of every call token.
constexpr size_t kLine = 128;
constexpr size_t kRouteLines = kRouterRecords + 8 * size_t(kRouterSplits) * kMaxTokens * E;
constexpr size_t kRouteLineParity = kLine * kMaxTokens;
constexpr size_t kInputLines = kRouteLines + 2 * kRouteLineParity;
// Two runs of kShared reserved 128-byte lines (kGuLines, kDownLines): the
// shared up/gate outputs reach shared down across the FC1 / FC2 kernel
// boundary, without flags. The flag slots at kGuFlags and kDownFlags are
// reserved.
constexpr size_t kGuLines = kInputLines + kLine * kMaxTokens,
                 kDownLines = kGuLines + kLine * kShared;
constexpr size_t kSharedInput = (kDownLines + kLine * kShared + 0xffff) & ~size_t(0xffff);
constexpr size_t kSharedInputScale = kSharedInput + size_t(kMaxTokens) * H;
constexpr size_t kRoutedInput = kSharedInputScale + size_t(kMaxTokens) * (H / 32);
constexpr size_t kRoutedInputScale = kRoutedInput + size_t(kMaxTokens) * (H / 2);
constexpr size_t kSharedMid = kRoutedInputScale + size_t(kMaxTokens) * (H / 16);
constexpr size_t kSharedMidScale = kSharedMid + size_t(kMaxTokens) * I;
// A reserved region of u16[kMaxRoutes] per routed CTA (kRouteGroupTable).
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
// bytes (at N x 192). Complete once the FC1 kernel has completed (no
// publication flag).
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
// One reserved 128-byte line per group after the FC1 outputs (kMidFlags).
constexpr size_t kMidFlags = kMid + kMidGroup * kMaxGroups, kMidFlagLine = 128;
// Routed FC2 outputs: flag-in-data records {six BF16 alpha-scaled rows
// 768u + j + 128m (m = 0..5), generation} indexed [route][unit u][j].
constexpr size_t kRoutedOut =
    (kMid + kMidGroup * kMaxGroups + kMidFlagLine * size_t(kMaxGroups) + (size_t(1) << 20) - 1) &
    ~((size_t(1) << 20) - 1);
static_assert(kMidFlags % kMidFlagLine == 0 && 16 * kFc1Units <= kMidFlagLine &&
              kMidFlags + kMidFlagLine * size_t(kMaxGroups) <= kRoutedOut);
constexpr size_t kRoutedOutRouteBytes = 16 * size_t(kFc2Units) * 128;
// The region at kGather, sized as two parities of [call token][column / 6]
// 16-byte records (kGatherParityBytes each), holds parity 1 of the packed
// inputs (below).
constexpr size_t kGather = kRoutedOut + kRoutedOutRouteBytes * kMaxRoutes;
constexpr size_t kGatherParityBytes = 16 * size_t(kMaxTokens) * (H / 6);
// The packed inputs (shared input values and scales, routed input values and
// scales, kSharedInput .. kSharedMid, rows by call token) are parity double
// buffered by the call generation: parity 1 lies kPackedParity bytes above
// parity 0, in the region at kGather. A peer writes call N's rows into slab
// N & 1 only after its call N - 1 has exited, which needed every partial this
// rank computed from slab (N - 1) & 1 in call N - 1.
constexpr size_t kPackedParity = kGather - kSharedInput;
static_assert(kPackedParity % 1024 == 0 && kSharedMid - kSharedInput <= 2 * kGatherParityBytes);
// Pushed all-reduce records {6 BF16, generation}: [parity][segment][sender][j],
// segment = (token, FC2 unit), j = 0..127.
constexpr size_t kCombineRecords = kGather + 2 * kGatherParityBytes;
constexpr size_t kCombineParityBytes = 16 * size_t(kFc2Units * kMaxTokens) * WORLD * 128;
// Reduced rows of the owned FC2 passes {BF16 x6, generation}, pushed by a
// segment's owner rank to the other ranks of its group: [parity][segment][j].
constexpr size_t kResultRecords = kCombineRecords + 2 * kCombineParityBytes;
constexpr size_t kResultParityBytes = 16 * size_t(kFc2Units * kMaxTokens) * 128;
static_assert(kGather % 128 == 0 && kCombineRecords % 128 == 0 && kResultRecords % 128 == 0 &&
              kResultRecords + 2 * kResultParityBytes <= kArenaBytes);

// ---- One call: four stream-ordered kernels (route, FC1, FC2, combine) ----
// Kernel x's CTA c counts the calls it executed in word kCallGenerations(x) +
// 4c (every kernel runs every call with the same grid, so all agree with
// kGenerations, the route kernel's own counters).
__host__ __device__ constexpr size_t kCallGenerations(int kernel) {
  return kGenerations + size_t(kernel) * 4 * kMaxGrid;
}
// The route kernel's group tables (built by its builder CTA), copied into the
// control region of every FC1 / FC2 CTA: words 0..7 = control bytes 256..287
// (group total, scan totals, hot groups), then control bytes kGroupExpert ..
// kOwnGroups - 1 (group expert / size / width / first slot, the route slots);
// then a reserved 16-byte slot at kBuilt (no completion flag: the tables are
// complete once the route kernel has).
// kBuilder: the builder CTA when the grid has no idle CTA (otherwise the
// first idle CTA, route_kernel).
constexpr int kBuilder = 0;
// FC1 kernel: set (int, zeroed at entry) by thread 0 once its pdl_wait has
// returned; the CTA's pre-wait L2 prefetch (fc1_prefetch_tile0) and the
// stager's and formatters' warm-up passes stop on it.
// The route kernel's router-pass count slot, unused by the FC1 kernel.
constexpr int kWaited = kRouterPassesDone;
constexpr int kTableWordsA = 8, kTableWordsB = (kOwnGroups + 4 - kGroupExpert) / 4;
constexpr size_t kTables = kCallGenerations(4);
constexpr size_t kBuilt = (kTables + 4 * size_t(kTableWordsA + kTableWordsB) + 127) & ~size_t(127);
static_assert(kGroupTotal == 256 && kHotGroups + 4 <= 288 && kGroupExpert % 4 == 0 &&
              (kOwnGroups + 4 - kGroupExpert) % 4 == 0 && kGroupExpert >= 288);
static_assert(kBuilt + 16 <= kRouterRecords);
// FC2 work tickets: the FC2 kernel claims from its own per-parity counter (96
// and 112, between the work and push counters).
constexpr size_t kWork2Counter = kWorkCounter + 32;
static_assert(kWork2Counter + 32 <= kPushCounter);
// The combine kernel's dynamic shared memory: the first 8 KiB of the control
// region (it holds the push claim slots).
constexpr int kCombineSmemBytes = 8192;
static_assert(kPushSlots + 4 * kPushGroupsMax <= kCombineSmemBytes &&
              kPushClaim + 12 <= kCombineSmemBytes);

// Tensor maps encoded once per plan, and the device-sized grid.
enum MapId {
  RoutedFc1Value,
  RoutedFc1Scale,
  RoutedFc2Full,
  RoutedFc2K128,
  RoutedFc1Panel,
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
} // namespace moe_b17_32::kernels
