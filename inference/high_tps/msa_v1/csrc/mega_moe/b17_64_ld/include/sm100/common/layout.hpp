#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda.h>

#include "include/sm100/common/params.hpp"

// Launch geometry, shared/tensor memory, private arena layout and launch
// arguments, shared by the kernel and the host plan.
namespace mega_moe_b17_64_ld::kernels {
// The grid is device sized (one CTA per SM, read from the device at plan
// time): the last kShared CTAs own the shared expert, CTAs 0..kMinRouted-1
// hold the stage-1 roles, and the first kStreamCtas of them stream routed
// expert work. kGrid is the minimum grid the host requires to be co-resident.
// Every group splits into 6 FC1 tiles (64 gate + 64 up rows, full K; claimed
// as single tiles or tile pairs, op_routed.cuh Fc1Plan) and 8 FC2 units (768
// output rows, full K384).
constexpr int kMinRouted = 128, kShared = 18;
// Every call streams on the first kStreamCtas CTAs; the stage-1 CTAs beyond
// them (pack CTAs only) issue a share of the head-time L2 prefetch and
// receive from the end of their pack on, as the device's CTAs beyond
// kMinRouted (no stage-1 role) do from the start of the call: fewer streams
// queue less at HBM, and the earlier FC2 passes' owner reductions leave under
// the stream. kDomainRouted = kStreamCtas / 2 entry-home CTAs per die.
constexpr int kStreamCtas = kMinRouted - 2, kGrid = kMinRouted + kShared;
// Locality domains: each domain's FC1 list is planned for the CTAs it is the
// home of after the re-homing (R_d, op_routed.cuh routed_produce, Fc1Plan);
// its first kDomainLead claim positions are single tiles (the first tickets
// of its kDomainRouted entry-home CTAs).
constexpr int kDomainRouted = kStreamCtas / 2;
constexpr int kFc1Units = I / 64, kFc2Rows = 768, kFc2Units = H / kFc2Rows;
constexpr int kDomainLead = (kDomainRouted + kFc1Units - 1) / kFc1Units;
constexpr int kFc2UnitPages = kFc2Rows / 256;
// Calls of at most kEntryReleaseTokens tokens release the head-time L2
// prefetch of the shared and idle CTAs (shared weights, FC1 weight scales) at
// entry rather than once the router weights have landed: their stage 1 is
// short, so the prefetch still ends ahead of the first weight pages.
// Scheduling only.
constexpr int kEntryReleaseTokens = 320;
constexpr int kConsumers = 256, kProducers = 128, kThreads = 384;
constexpr int kSmemBytes = 232448;
static_assert(kSmemBytes == 227 * 1024 && kFc1Units == 6 && kFc2Units == 8 && kFc2UnitPages == 3);
// Width buckets: an expert with n routes splits into groups of its split
// width w = 8 (n <= 8), 16 (n <= 16) or 32 (more): ceil(n/w) groups, one pass
// over its weights per group, each holding its routes in the route
// placement's order (op_router.cuh build_groups). A group's MMA width N is
// the bucket of its own size (a remainder group may be narrower). Since
// w >= 8, an expert forms at most ceil(n/8) groups: the bound kMaxGroups is
// reached with 128 active experts, each holding one route or a remainder of
// a full group of eight, plus the full groups of eight of the remaining
// routes.
constexpr int kWideN = 2 * kChunk, kMaxWidth = 4 * kChunk;
__host__ __device__ constexpr int width_bucket(int n) {
  return n <= kChunk ? kChunk : n <= kWideN ? kWideN : kMaxWidth;
}
constexpr int kMaxGroups = (kMaxRoutes + 7 * E) / 8;
static_assert(kMaxGroups == 368 &&
              kMaxGroups < 8192); // group ids: 16-bit tables, 13-bit unit field
// Router jobs: 16 experts x one K512 split, looping over the token chunks
// this rank routes (op_router.cuh router_chunks).
// The router jobs, the critical path of stage 1, run on the first-launched
// CTAs 0..kRouterJobs-1 (0..95); CTAs kPackBase.. (96..127) pack this rank's
// group's call tokens (at most kPackCtaRounds rounds each).
constexpr int kRouterSplits = 12, kRouterJobs = (E / 16) * kRouterSplits, kRouterBase = 0;
constexpr int kPackBase = kRouterBase + kRouterJobs, kPackCtas = 32;
static_assert(kPackBase + kPackCtas == kMinRouted && kStreamCtas > kPackBase &&
              kStreamCtas % 2 == 0);
// Route selection runs on the producers of router CTAs kSelectBase.. (done with
// their token chunks long before the router records exist), not on the pack
// CTAs, all of whose threads store the packed rows into this rank's and the
// peer's arenas: the route records crossing to the peer never queue behind
// those stores. A rank selects the tokens it routes: with the router split (a
// group of at least two chunks) its chunks q, q + 4, ... (at most
// kMaxGroupTokens / 4 = 64 tokens); without the split (one chunk) all eight
// tokens. Select CTA kSelectBase + s takes token s % 8 of the rank's chunks
// s / 8 and s / 8 + kSelectChunkStride, one of each router pass, in pass order
// (round x = the pass): the selections after the last pass, on the call's
// critical path, run the selection code the CTA's first round has already
// fetched (once-per-call code is fetched cold).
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
// on pack CTA kPackBase + p from the start of the call, by all kThreads of its
// threads (its producer warps have nothing to adopt before the route records
// exist): every token of the group, so no pack waits for the router passes.
// Every pack row is bulk-copied into shared memory at the call's entry
// (kPackRows), so every row's load is in flight from the entry on. The shared
// CTAs pack nothing: their shared expert starts as soon as their token part
// is packed.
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
// Routed barriers. Ring slots: EMPTY (MMAs retired), LOADED (values landed;
// an FC1 page's panel 2, its panels 0-1 land on PANEL below), RAW (scale
// panel landed), SCALED (native scales resident in TMEM).
constexpr int kRingSlots = 3;
// FC1 pages of an early first unit (op_router.cuh early_first_unit) requested
// before the groups are complete (as soon as this group's routes are in); its
// next page (ring slot 2, free: the group construction tables live outside the
// ring) is requested by the TMA producer at the route adoption, without
// waiting for the groups.
constexpr int kEarlyPages = 2;
static_assert(kEarlyPages <= kRingSlots);
constexpr int kBarEmpty = 16, kBarLoaded = kBarEmpty + 8 * kRingSlots;
constexpr int kBarRaw = kBarLoaded + 8 * kRingSlots, kBarScaled = kBarRaw + 8 * kRingSlots;
// Two accumulator buffers alternate between work units: FULL (unit MMAs
// complete) and FREE (drained by the epilogue warps).
constexpr int kBarAccFull = kBarScaled + 8 * kRingSlots, kBarAccFree = kBarAccFull + 16;
// Once per call: groups built, router weight pages landed, router token
// buffers full (one write-once buffer per token chunk this rank routes: no
// producer ever waits for a pass to free one), router pages retired. A rank
// routes at most kRouterBuffers chunks (a group of one chunk is routed by
// each of its ranks; from kRouterSplitChunks chunks on the group's chunks are
// split over its four ranks, at most kMaxGroupTokens / kChunk = 32 chunks:
// ceil(32 / 4) = 8), in passes of up to kRouterPass4.
constexpr int kRouterPassChunks = 2, kRouterBuffers = 8;
static_assert((kMaxGroupTokens / kChunk + GROUP_RANKS - 1) / GROUP_RANKS <= kRouterBuffers);
constexpr int kBarGroups = kBarAccFree + 16, kBarRouterPage = kBarGroups + 8;
constexpr int kBarXFull = kBarRouterPage + 16;
constexpr int kBarRouterRetired = kBarXFull + 8 * kRouterBuffers;
// Once per call: every call token's route record is adopted (the token masks
// are complete; the FC1 B stager then stages the CTA's first chunks while the
// group tables and route slots are still being built); a pack CTA's input
// pack has read its row buffers (ring slots 0-1) for the last time (a
// producer whose first pages are not early waits for it before its first
// request into those slots).
constexpr int kBarAdopted = kBarRouterRetired + 8, kBarPacked = kBarAdopted + 8;
static_assert(kBarPacked + 8 <= 256);
constexpr int kGroupTotal = 256, kScanTotals = 260;
// Domain 0's group count (op_router.cuh domain_groups0: domain 1's groups and
// claim positions start there), after the scan totals.
constexpr int kHotGroups = kScanTotals + 16;
// Per locality domain d (16-bit fields, domain 0 low): the region-1 group
// count (cold own experts of domain d, known at kBarGroupsOwn).
constexpr int kDomainCold = kHotGroups + 4;
static_assert(kDomainCold + 4 <= 288);
// Dynamic stage-2 schedule (bytes 288..511): the producer thread claims
// tickets one unit ahead and publishes them through a kQueueDepth-entry unit
// queue. FULL: unit code written (count 1); EMPTY: read by the two scale
// formatter warps, the MMA issuer and the four epilogue warps (count 7). The
// FC1 units alone (then one end marker) also go through a kQueueDepth-entry
// stager queue (its barriers at kBarStagerFull), read by the four FC1 B
// stager warps (count 4), who push combine segments once the CTA's FC1 units
// are staged.
constexpr int kFormatters = 2;
constexpr int kQueueDepth = 4, kQueueReaders = kFormatters + 1 + 4, kStagerReaders = 4;
constexpr int kBarUnitFull = 288, kBarUnitEmpty = kBarUnitFull + 8 * kQueueDepth;
// FC1 B chunk buffers (kFc1Buffers, chunk c of the CTA's sequence in buffer
// c % kFc1Buffers): READY (staged, to the MMA issuer) and FREE (the chunk's
// MMAs retired, to the FC1 B stager). One phase per use of the buffer.
constexpr int kFc1Buffers = 3;
constexpr int kBarB = kBarUnitEmpty + 8 * kQueueDepth, kBarBFree = kBarB + 8 * kFc1Buffers;
// FC2 B operand double buffer (by FC2 unit ordinal): READY (the operand's
// copies issued, op_routed.cuh issue_fc2_operand), COPY (its intermediate
// values and cp-format scale panels landed) and FREE (the unit's MMAs
// retired).
constexpr int kBarFc2B = kBarBFree + 8 * kFc1Buffers, kBarFc2Copy = kBarFc2B + 16;
constexpr int kBarFc2Free = kBarFc2Copy + 16, kUnitQueue = kBarFc2Free + 16;
// Once per call: region 1 (the cold own experts' first groups of each locality
// domain: kColdExperts, kDomainCold) is known (op_router.cuh own_tables).
constexpr int kBarGroupsOwn = kUnitQueue + 4 * kQueueDepth;
// Once per call: every call token's packed input (FC1 B source) is published.
constexpr int kBarInputs = kBarGroupsOwn + 8;
// The stager queue's codes (int[kQueueDepth]).
constexpr int kStagerQueue = kBarInputs + 8;
static_assert(kStagerQueue + 4 * kQueueDepth <= 512 && kBarGroupsOwn % 8 == 0);
// This CTA's locality domain (its SM's, scheduling only, written once at
// entry), and, stored at the start of group construction (before
// kBarGroupsOwn), its entry-home domain (whose FC1 list holds its first
// ticket; op_routed.cuh routed_produce may re-home its later claims) and its
// first FC1 ticket (its index among the entry-home domain's CTAs).
constexpr int kCtaDomain = kStagerQueue + 4 * kQueueDepth, kFirstTicket = kCtaDomain + 4;
constexpr int kCtaHome = kFirstTicket + 4;
static_assert(kCtaHome + 4 <= 512);
// The route selection scratch (ring slot 2), the per-expert token masks and
// the route ids of group construction (outside the ring: kRouteIds and
// kExpertMask below) are read in stage 1 only. The route weights are read
// from the route records (op_combine.cuh op_push).
constexpr int kGroupExpert = 512;              // u8[368]
constexpr int kGroupSize = kGroupExpert + 384; // u8[368]
constexpr int kGroupN = kGroupSize + 384;      // u8[368]: 8, 16 or 32
constexpr int kGroupFirst = kGroupN + 384;     // u16[368]: first slot
// Route slots of the groups, packed: group g's routes (t*4+k) are slots
// group_first(g) .. + group_size(g) - 1 of one u16[2048] list.
constexpr int kGroupRoutes = kGroupFirst + 2 * 384; // u16[2048]: route t*4+k
static_assert(kMaxGroups <= 384);
// Group construction: per-warp ballots of the cold own experts (region 1,
// u32[4]; later scan B's warp totals, op_router.cuh build_tables).
constexpr int kOwnBallot = kGroupRoutes + 2 * kMaxRoutes;
static_assert(kGroupFirst % 2 == 0 && kOwnBallot % 4 == 0);
// Set by the epilogue once this CTA's stage-2 units are drained: the combine
// pushers then poll their route records without backing off.
constexpr int kStage2Done = kOwnBallot + 16;
// Group construction: this group's tokens whose route records are adopted.
constexpr int kOwnAdopted = kStage2Done + 4;
// The receive index each of the three 128-thread stage-3 shares claimed last
// (op_combine.cuh op_receive_all).
constexpr int kPushClaim = kOwnAdopted + 4;
// Set by the TMA producer once it claims a unit of the call's last FC2 pass
// (op_routed.cuh kEarlyPushPass) or past the end of its stream (the stream is
// ending), and on the shared CTAs (no weight stream): the combine pushers
// then poll at the drained rate.
constexpr int kTail = kPushClaim + 4 * (kThreads / 128);
// Group construction: per expert, the group of its first split and the base
// of its further splits (group of split s >= 1 is base + s), u16[128] each.
constexpr int kExpertGroup0 = kTail + 4, kExpertGroupN = kExpertGroup0 + 2 * E;
static_assert(kExpertGroup0 % 2 == 0);
// The push index each pusher group (up to kPushGroupsMax: six on a routed
// CTA, groups 1 and 3 on a shared CTA) claimed last (op_combine.cuh
// op_push_global).
constexpr int kPushGroupsMax = kThreads / 64;
constexpr int kPushSlots = (kExpertGroupN + 2 * E + 3) & ~3;
// The claim order of the call's last FC2 pass (u16[group_total()], each
// locality domain's from its first group: the domain's groups by width
// bucket, N32 first, then N16, then N8, each in claim order; op_routed_epilogue.cuh
// build_last_pass_order), built by the epilogue warps at the start of stage 2
// past the pusher claim slots, its once-per-call barrier (READY, count 1) and
// the builder's four warp totals.
constexpr int kLastPassOrder = (kPushSlots + 4 * kPushGroupsMax + 15) & ~15;
constexpr int kBarLastPassOrder = (kLastPassOrder + 2 * kMaxGroups + 7) & ~7;
constexpr int kLastPassTotals = kBarLastPassOrder + 8;
static_assert(kBarLastPassOrder % 8 == 0);
// The cold own experts of each locality domain in region-1 order (u8[E]:
// domain d's rank r at 64 d + r), written before kBarGroupsOwn: the expert of
// an early first unit.
constexpr int kColdExperts = kLastPassTotals + 16;
// The stager queue's FULL (count 1) and EMPTY (count kStagerReaders) barriers.
constexpr int kBarStagerFull = (kColdExperts + E + 7) & ~7;
constexpr int kBarStagerEmpty = kBarStagerFull + 8 * kQueueDepth;
static_assert(kBarStagerEmpty + 8 * kQueueDepth <= 8192);
// Shared barriers.
constexpr int kSgSlots = 3;
constexpr int kSgFull = 16, kSgEmpty = kSgFull + 8 * kSgSlots;
constexpr int kSdPages = 3;
constexpr int kSdFull = kSgEmpty + 8 * kSgSlots, kSdEmpty = kSdFull + 8 * kSdPages;
constexpr int kSdLoaded = kSdEmpty + 8 * kSdPages, kSdScales = kSdLoaded + 8;
// TILE completes once per shared down job (the job's MMAs have read its token
// rows and scales).
constexpr int kSdTile = kSdScales + 8;
// The shared barriers, like the routed ones, end below byte 512.
static_assert(kSdTile + 8 <= 512);

// ---- Routed CTA payload ----
// A three-slot ring of uniform 54 KiB pages streams every weight page: an
// FC1 tile is eight K768 pages of 64 gate + 64 up rows (a tile pair sixteen),
// an FC2 unit three K384 pages of 256 rows (128 row pairs, below). Each page
// holds its values, then its raw scale panel (128 x 48 or 256 x 24 bytes).
constexpr int kPageValues = 49152, kPageScales = 6144, kPageBytes = kPageValues + kPageScales;
constexpr int kFc2PagePanel = 256 * 128; // with 256 x 64 bytes: an FC2 page's value bytes
// An FC2 page as 128 row pairs in sixteen groups of eight (3 KiB apart): the
// group's SW128 atom l (1 KiB, eight rows of 128 bytes) holds line l of its
// pairs (op_routed.cuh issue_page_pre).
constexpr int kFc2PairGroup = 3 * 1024;
static_assert(16 * kFc2PairGroup == kPageValues && 2 * (I / 2) == 3 * 128);
static_assert(kFc2PagePanel + 256 * 64 == kPageValues && 256 * (I / 16) == kPageScales);
constexpr int kFc1UnitPages = H / 768;
constexpr int kRing = 8192;
// Native 32x128b scale panels of a slot, the sources of tcgen05.cp: built
// in place over the slot's raw scale panel (same size), once both formatter
// warps have read it.
constexpr int kNativeBytes = 12 * 512;
static_assert(kNativeBytes == kPageScales);
// FC1 B operand: kFc1Buffers 12 KiB buffers, chunk c of the CTA's sequence
// in buffer c % kFc1Buffers. An N8 group's token rows fill two chunks as its
// two K halves (K 3072h..3072h+3071, four pages each), an N16 group's four
// chunks in K quarters (two pages each), an N32 group's eight chunks in K
// eighths (one page each). A chunk holds its K pages in the A operand's form,
// K-major with the 128-byte swizzle (op_routed_epilogue.cuh request_values):
// page pp of the chunk at pp (N / 8) 3 KiB, then per eight-column atom (3 KiB
// apart) its three K256 panels (1 KiB apart). The scales reach tensor memory
// through registers and the stager's scale staging slots (kFc1ScaleStage),
// resident over the whole K (lane n holds column n).
constexpr int kFc1Quarters = 4, kFc1QuarterPages = kFc1UnitPages / kFc1Quarters;
constexpr int kFc1QuarterChunks = (H / 32) / kFc1Quarters; // 16-byte K chunks per row
constexpr int kFc1Block = kFc1QuarterChunks * 128, kFc1QuarterBytes = 2 * kFc1Block;
static_assert(kFc1QuarterPages == 2 && kFc1QuarterChunks == 48 && kFc1Block == 6144);
constexpr int kFc1Input = kRing + kRingSlots * kPageBytes;
// FC1 B chunks per unit and the bytes of one N8 column block's share of a
// chunk, by width (every chunk fills kFc1QuarterBytes).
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
// The FC1 B stager's two scale staging slots (by chunk parity; each one
// chunk's 96 16-byte pieces of K64 scale words, column n's at n * 1536 / N,
// written and read within the chunk's store) over FC2 B buffer 1, which is
// dead while the CTA's FC1 chunks stage: a CTA's FC1 units precede its FC2
// units, and buffer 1 is first written for the CTA's second FC2 unit, once
// the MMAs of its last FC1 page have retired (op_routed.cuh format_stage_fc2).
constexpr int kFc1ScaleSlot = 1536, kFc1ScaleStage = kFc2Input + kFc2InputStride;
static_assert(2 * kFc1ScaleSlot <= kFc2InputStride && kFc1ScaleStage % 16 == 0 &&
              kFc1ScaleSlot == 32 * 48);
// The FC1 B stager's token list of the unit it stages (u16[kMaxWidth]: column
// n's call token, kMaxTokens past the group; two lists by unit parity), then
// the first unit's size, after the scale staging slots in the same dead FC2 B
// buffer 1.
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
// The FC2 B operand's scale panels of the two FC2 B buffers (the cp-format
// source of tcgen05.cp.32x128b: three 512-byte panels per buffer, row n =
// column n's scale words {2k, -, 2k + 1, -} of panel k), after the bridge.
constexpr int kFc2PanelBytes = 3 * 512;
constexpr int kFc2Panels = (kBridge + 4 * kBridgeWarp * 4 + 127) & ~127;
static_assert(kFc2Panels + 2 * kFc2PanelBytes <= kSmemBytes);
// The claim order of each locality domain's groups (u16[kMaxGroups], domain d's
// from its first group), built with the group tables (op_router.cuh
// build_tables), and the warp totals of its scan (scan C, u32[4]): past the
// FC2 B scale panels and past a pack CTA's staging copies (static_assert
// below).
constexpr int kClaimOrder = kFc2Panels + 2 * kFc2PanelBytes,
              kClaimTotals = kClaimOrder + 2 * kMaxGroups;
static_assert(kClaimOrder % 16 == 0 && kClaimTotals % 16 == 0 && kClaimTotals + 16 <= kSmemBytes);
// An FC1 ring page's values land as two loads: K256 panels 0-1 (32 KiB, each
// row's first 256 bytes, eight-row atoms 2 KiB apart) on the slot's PANEL
// barrier, then panel 2 (16 KiB, atoms 1 KiB apart) on its LOADED barrier, so
// the page's first eight MMAs run while panel 2 still lands. The PANEL barriers
// (one per ring slot) lie past the claim order, where no stage-1 role of a
// routed CTA writes (the pack stage ends below the claim order, the router
// partials below the FC2 B buffers). Only FC1 pages use them, and a CTA's FC1
// pages precede its FC2 pages, so an FC1 page's use of its slot is also its
// PANEL barrier's phase.
// An FC1 page's first eight MMAs (panels 0-1) also commit the slot's
// EMPTY_LO barrier: the producer requests the next FC1 page's panels 0-1 into
// the slot once they retire, while panel 2 may still be read, and its panel 2
// and scales once EMPTY (every MMA of the page) completes. Like PANEL, only
// FC1 pages use EMPTY_LO (a CTA's FC1 pages precede its FC2 pages).
constexpr int kFc1LoBytes = 2 * kPageValues / 3, kFc1HiBytes = kPageValues / 3;
constexpr int kBarPanel = kClaimTotals + 16, kBarEmptyLo = kBarPanel + 8 * kRingSlots;
// Once per call, on the non-selecting router CTAs: the FC1 B stager's
// warm-up pass (op_routed_epilogue.cuh routed_stage, dry) completes on its own
// barrier: its two chunks' four warp arrivals and expect-tx arrival each.
constexpr int kBarStageWarm = kBarEmptyLo + 8 * kRingSlots;
static_assert(kFc1LoBytes == 32768 && kFc1HiBytes == 16384 && kBarPanel % 8 == 0 &&
              kBarStageWarm + 8 <= kSmemBytes);
// Once per call: every route record of this rank's group is adopted (count 1,
// arrived by the producer thread whose adoption completes the group's count):
// the epilogue warps then derive region 1 (own_tables, kBarGroupsOwn) while
// the producers still adopt the other group's records.
constexpr int kBarOwnAdopted = kBarStageWarm + 8;
static_assert(kBarOwnAdopted + 8 <= kSmemBytes);
// A pack CTA's BF16 input rows (12 KiB each, one per round), bulk-copied at
// entry into ring slots 0-1 (the CTA's early weight pages follow its pack;
// write-once barriers: the router token-buffer barriers, unused on a pack
// CTA).
constexpr int kPackRowBytes = H * 2, kPackRows = kRing;
static_assert(kPackRows + kPackCtaRounds * kPackRowBytes <= kRing + 2 * kPageBytes &&
              kPackCtaRounds <= kRouterBuffers && kPackRows % 128 == 0);
// A packed row crosses to the peer from a staging copy in shared memory as
// whole 16-byte pieces: two buffers (alternate rounds) over the routed CTA's
// FC2 B buffers, bridge and FC2 B scale panels, which stage 2 first writes
// after the pack.
constexpr int kPackStage = kFc2Input;
static_assert(kPackStage + 2 * kPackedRowBytes <= kSmemBytes && kPackedRowBytes % 16 == 0 &&
              kPackStage % 16 == 0);
static_assert(kPackStage + 2 * kPackedRowBytes <=
              kClaimOrder); // the pack stage ends below the claim order and the PANEL barriers
static_assert(kBridge + 4 * kBridgeWarp * 4 <= kSmemBytes && kBridge % 16 == 0 &&
              (kBridgeStride * 4) % 16 == 0 && kBridgeStride % 32 == 4 &&
              (kBridgeWarp * 4) % 16 == 0);
// The route selection scratch (f32 raw[128], score[128]) lies in ring slot 2,
// which the router (pages, token buffers and partials end below it) never
// uses: the selecting producers are done with it before they build the groups
// (an async-proxy fence orders their accesses before kBarGroupsOwn, after
// which the early first unit's page 2 lands in the slot).
constexpr int kStage1Scratch = kRing + 2 * kPageBytes;
constexpr int kSelectScratch = kStage1Scratch;
constexpr int kMaskWords = kMaxTokens / 64; // 64-bit mask words per expert
// The group construction tables live outside the ring, in regions no routed
// CTA touches from the start of its group construction until the groups are
// published (kBarGroups): a pack CTA's staging copies end with its pack, the
// stager's first scale staging slots and token lists lie between them, and
// stage 2 writes FC2 B buffer 0, the bridge and the FC2 B scale panels only
// after kBarGroups (the epilogue warps' first drain follows their own route
// placement; every FC2 operand follows the producer's kBarGroups wait). So
// the early first unit's three pages (one per ring slot) and the producer's
// next requests never wait for the tables.
// In FC2 B buffer 0: the route ids (u32[512]: the four packed expert ids of
// each call token's route record), then per (word, expert) the exclusive
// prefix counts of this group's / the other group's routes of the expert in
// the earlier words (u32[kMaxTokens / 64][E]: own | other << 16), so a
// route's slot takes one mask word instead of a pass over all of them.
constexpr int kRouteIds = kFc2Input;
constexpr int kMaskPrefix = kRouteIds + 4 * kMaxTokens;
static_assert(kMaskPrefix + 4 * kMaskWords * E <= kFc2Input + kFc2InputStride &&
              kMaskPrefix % 16 == 0);
// Past the stager's scale staging slots and token lists (FC2 B buffer 1's
// head), over the rest of FC2 B buffer 1, the bridge and the FC2 B scale
// panels: the per-expert token masks of group construction (u64[kMaxTokens /
// 64][E], word-major: the 32 lanes of a warp reading one word of 32 experts
// hit distinct banks), per expert its own and total route counts (u32[E]: own
// | all << 16), and this group's tokens of each 64-bit mask word (u64[8]),
// written once, so the once-per-call loops read them instead of each inlining
// the 64-bit bound arithmetic.
constexpr int kExpertMask = (kStagerSize + 4 + 127) & ~127;
constexpr int kExpertCounts = kExpertMask + 8 * kMaskWords * E;
constexpr int kOwnWords = kExpertCounts + 4 * E;
// The adoption's sink of the route records' weight words (u32[128], one per
// producer thread, written once, never read: op_router.cuh adopt_record).
constexpr int kAdoptKeep = kOwnWords + 8 * kMaskWords;
static_assert(kExpertMask >= kStagerSize + 4 && kExpertMask % 8 == 0 && kOwnWords % 8 == 0 &&
              kAdoptKeep + 4 * kProducers <= kClaimOrder &&
              kSelectScratch + 8 * E <= kRing + 3 * kPageBytes);
static_assert(kRing % 1024 == 0 && kPageBytes % 1024 == 0 && kPageValues % 1024 == 0 &&
              kFc1Input % 1024 == 0 && kFc2Input % 1024 == 0);
// Router jobs stage two 16-expert weight pages and one buffer per token chunk
// in ring slots 0-1, before the first FC1 page, and the warp partials of a
// pass in the FC1 B buffers (below).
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
// over FC1 B buffers 0-1 (the stager's warm-up pass writes buffer 2 only; its
// real pass starts after the route adoption, which on a router CTA follows
// the router's retirement): ring slot 2's route selection scratch is written
// while the last pass still runs.
constexpr int kRouterPass4 = 2 * kRouterPassChunks;
// Select round x is router pass x (select_index): the rank's chunk c is in
// pass c / kRouterPass4.
static_assert(kSelectChunkStride == kRouterPass4 && kRouterBuffers == kSelectRounds * kRouterPass4);
constexpr int kRouterPartials = kFc1Input;
static_assert(kRouterPartials + kRouterPass4 * 8 * 128 * 4 <= kFc2Input);
// A data-parallel group holds at most kMaxGroupTokens / kChunk = 32 whole
// chunks.
static_assert(kMaxGroupTokens % kChunk == 0);

// Routed tensor memory columns: two 64-column accumulator buffers (an FC1
// unit uses one: a single-tile unit its first N columns, a tile pair N
// columns per tile; FC2 units use two 96-column regions over columns 0..191
// instead, op_routed.cuh kFc2Region: an N8 or N16 unit's six accumulators in
// one, alternating, an N32 unit's in both; the FC1 scale columns 128..191
// are free then, since a CTA's FC1 units precede its FC2 units and its first
// FC2 unit first waits for both buffers to be drained, i.e. for every
// earlier MMA to complete), the resident FC1 input scales (96 K64 groups at
// two-column spacing; lane n of every lane group holds column n, so N8, N16
// and N32 share them), two FC2 input scale buffers (6 groups each at
// two-column spacing, 16 columns apart), then one 48-column weight-scale bank
// per ring slot.
constexpr int kAccBuffer = 2 * kMaxWidth;
constexpr int kAcc = 0, kFc1Sfb = 2 * kAccBuffer, kFc2Sfb = kFc1Sfb + 2 * (H / 64);
constexpr int kFc2SfbStride = 16, kSfaBank = kFc2Sfb + 2 * kFc2SfbStride;
static_assert(kFc1Sfb == 128 && kFc2Sfb == 320 && kSfaBank == 352 &&
              kSfaBank + kRingSlots * 48 <= 512 && 6 * kChunk <= kAccBuffer &&
              6 * kWideN <= 2 * kAccBuffer && 6 * kMaxWidth <= kFc2Sfb && kMaxWidth <= 32);

// ---- Shared CTA payload ----
// Eighteen shared CTAs: part j = s / 6 of the call's tokens (three parts of
// whole chunks) and block b = s % 6 of the work. Up/gate: CTA s owns the
// 64-channel block b (two MXFP8 scale groups, so its quantization stays
// CTA-local; 64 gate + 64 up rows fill the M128 tile, no zero rows) for token
// part j, in waves of at most kWaveTokens tokens (N = the wave's tokens).
// Down: CTA s runs the jobs s, s + kShared, ... (shared down below).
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
// then 64 up), the token rows, then native weight and input scale panels.
constexpr int kSgPages = 2, kSgItems = H / 128 / kSgPages;
// A shared CTA runs its token part in waves of at most kWaveTokens tokens
// (one pass over the CTA's weights per wave): N = the wave's tokens. A token
// part holds at most part_max(kMaxTokens) = 176 tokens (two waves).
constexpr int kWaveTokens = 96, kWaveLanes = kWaveTokens / 32;
// Per slot: two A pages, two B pages of `box` = min(part_max(T), kWaveTokens)
// token rows ([page][box][128 B], page stride box * 128, sized for
// kWaveTokens), one native SFA and one native SFB panel per page. Native SFB
// lane l carries wave tokens l, l+32 and l+64.
constexpr int kSgA = 16384, kSgB = 2 * kSgA, kSgSfa = kSgB + kSgPages * 128 * kWaveTokens;
constexpr int kSgSfb = kSgSfa + kSgPages * 512, kSgSlotBytes = kSgSfb + kSgPages * 512;
static_assert(kSgSlotBytes % 1024 == 0 && kRing + kSgSlots * kSgSlotBytes <= kSmemBytes);
// The wave's tokens' 48 K128 input scale words, staged once per wave for the
// up/gate stream as [page][wave token / 32][token lane] (32-bit words).
constexpr int kSgInSf = kRing + kSgSlots * kSgSlotBytes;
static_assert(kSgInSf + (H / 128) * kWaveTokens * 4 <= kSmemBytes && kWaveTokens <= 96 &&
              kWaveTokens % 32 == 0);
// Shared down: jobs (FC2 unit u, token block b) = the 768 rows of FC2 unit u
// (six 128-row tiles, one K32 chain per tile and token) for call
// tokens 64b..64b+63, numbered unit-major (job x: unit x / B, block x % B,
// B = ceil(T / 64)); shared CTA s runs jobs s, s + kShared, ... in order, so the
// shared rows of the units complete in FC2 pass order. A three-page ring of
// K384 tiles (three K128 SW128 panels), the block's token rows, the unit's raw
// weight scales and the block's input scales.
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
constexpr int kSgBridge = (kSgInSf + (H / 128) * kWaveTokens * 4 + 1023) & ~1023;
static_assert(kSgBridge >= kSgInSf + (H / 128) * kWaveTokens * 4 &&
              kSgBridge >= kSdInputScale + (I / 32) * kSdBlockTokens &&
              kSgBridge + 2 * kSgRoundTokens * kGuChannels * 4 <= kSmemBytes &&
              kWaveTokens <= 3 * kSgRoundTokens);
// Shared tensor memory: four K32-phase accumulator chains of up to 96
// columns, one 8-column scale bank (SFA, then SFB) per native page; shared
// down accumulates its six tiles in the drained chains, its scales over the
// up/gate scale banks (dead once the up/gate ring has retired, which the down
// producer waits for before staging them).
constexpr int kSgChain = kWaveTokens, kSgBank = 4 * kSgChain;
// Shared down jobs: the six tiles' accumulators of 64 columns (below kSgBank),
// the unit's six tiles' weight scales (12 columns each) over the up/gate
// scale banks, then the block's input scales (4 columns per K128 panel:
// tokens lane and lane + 32).
constexpr int kSdAcc = 0, kSdSfa = kSgBank, kSdSfb = kSdSfa + kSharedTiles * 12;
static_assert(kSgBank + kSgSlots * kSgPages * 8 <= 512 && kSdSfb + 12 <= 512 &&
              4 * kSgChain == kSgBank && kSdUnitTiles * kSdBlockTokens <= kSgBank &&
              kSdUnitTiles <= kSharedTiles);

// ---- Private kArenaBytes (232 MiB) arena per rank, zeroed once at workspace creation ----
// Every flag and record carries the call generation; nothing is cleared per
// call.
// Call generations: CTA c counts the calls it executed in its own 32-bit
// word kGenerations + 4c (no shared atomic at entry). Every launch runs every
// CTA, so all CTAs (and all ranks executing the same call sequence) agree;
// the first call after the zeroing has generation 1.
constexpr size_t kGenerations = size_t(8) << 10;
constexpr int kMaxGrid = 1024;
// The call's ticket counters (one 32-bit counter per call parity, at +0 and
// +16 of the counter's own line) live at the top of the arena, kCounterStride
// bytes apart (the locality-domain counters kLdCounter 256 bytes apart): each
// counter's atomics (work claims, completion tickets, push and receive
// claims) go to its own L2 line. A call uses counter[parity] and resets
// counter[parity ^ 1] (last used by the previous call, which has exited) for
// the next call.
constexpr size_t kCounterStride = size_t(8) << 10;
constexpr size_t kCounterBase = kArenaBytes - 5 * kCounterStride;
// FC1 B stager completion tickets: every routed CTA's stager takes one once
// its last chunk is staged; the last one retires the call's routed input rows
// (op_routed_epilogue.cuh retire_routed_inputs).
constexpr size_t kStagedCounter = kCounterBase;
// Combine push tickets: every pusher group of the routed and shared CTAs
// claims the call's push indices m = u T + t (FC2 pass-major) from it.
constexpr size_t kPushCounter = kCounterBase + kCounterStride;
// Stage-3 receive tickets: every receiving share of every CTA claims the
// call's receive indices of this rank's group from it (in owner mode the
// owned segments and the others' results interleaved by FC2 pass,
// op_combine.cuh owner_position; otherwise FC2 pass by pass).
constexpr size_t kReceiveCounter = kCounterBase + 2 * kCounterStride;
// Input-pack completion tickets: every pack CTA (kPackers) takes one after
// publishing its tokens' flags; the last one publishes the group's packed
// rows to the peer rank (kPackedFlags).
constexpr size_t kPackCounter = kCounterBase + 3 * kCounterStride;
// Locality-domain claim counters c = domain, each at + 256 c, parity at
// + 16: one ticket list per domain (its FC1, then its FC2 tickets,
// op_routed.cuh routed_produce), whose claims follow the list's first
// min(P_d, kDomainRouted) tickets (the entry-home CTAs' first tickets).
// Then the arrival counters c = kLdArrival + domain: the streaming CTAs whose
// SM lies in the domain, in arrival order (each CTA's index, taken at entry).
constexpr size_t kLdCounter = kCounterBase + 4 * kCounterStride;
constexpr int kLdArrival = 2, kLdCounters = kLdArrival + 2;
static_assert(kLdCounter + kLdCounters * 256 <= kArenaBytes);
constexpr int kPackers = kPackCtas;
// Router weights landed, one 16-byte slot per K split of the last expert
// tile: the head-time L2 prefetches of calls of more than kEntryReleaseTokens
// tokens, and the tile-0 prefetch of a pack CTA without rows, wait on it.
constexpr size_t kRouterLanded = 256;
// The route records of every call token (each written by its token's routing
// rank: for this group's tokens this rank or a group mate, for the peer
// group's a rank of the peer group) and the packed-input flags live in their
// own lines below (kRouteLines, kInputLines).
constexpr size_t kRouterRecords = size_t(32) << 10;
static_assert(kPackCounter + 32 <= kArenaBytes);
// Group g's packed-rows flag (one line per group), written into the peer
// rank's arena by group g's last packing CTA: the peer group's tokens are all
// packed and their rows present.
constexpr size_t kPackedFlags = 1024;
static_assert(kRouterLanded + 16 * kRouterSplits <= kPackedFlags &&
              kPackedFlags + 2 * 128 <= kGenerations &&
              kGenerations + 4 * size_t(kMaxGrid) <= kRouterRecords);
// Polled hand-offs of stage 1: the route records of every call token (16-byte
// records, eight per 128-byte line, parity double buffered) and the
// packed-input flags of this rank's group's tokens (one line each,
// kMaxGroupTokens lines per group: sync.cuh input_flag).
constexpr size_t kLine = 128;
constexpr size_t kRouteLines = kRouterRecords + 8 * size_t(kRouterSplits) * kMaxTokens * E;
constexpr size_t kRouteLineParity = 16 * size_t(kMaxTokens);
constexpr size_t kInputLines = kRouteLines + 2 * kRouteLineParity;
// The shared up/gate publication flags of the kShared shared CTAs, one
// 128-byte line each.
constexpr size_t kGuLines = kInputLines + kLine * kMaxTokens;
constexpr size_t kSharedInput = (kGuLines + kLine * kShared + 0xffff) & ~size_t(0xffff);
constexpr size_t kSharedInputScale = kSharedInput + size_t(kMaxTokens) * H;
constexpr size_t kRoutedInput = kSharedInputScale + size_t(kMaxTokens) * (H / 32);
constexpr size_t kRoutedInputScale = kRoutedInput + size_t(kMaxTokens) * (H / 2);
constexpr size_t kSharedMid = kRoutedInputScale + size_t(kMaxTokens) * (H / 16);
constexpr size_t kSharedMidScale = kSharedMid + size_t(kMaxTokens) * I;
static_assert(kRouteLines % 128 == 0 && kInputLines % 128 == 0 && kSharedInputScale % 16 == 0 &&
              kRoutedInput % 16 == 0 && kRoutedInputScale % 16 == 0 && kSharedMid % 128 == 0 &&
              kSharedMidScale % 16 == 0);
// The shared expert's output: flag-in-data records {six BF16 rows
// 768u + 256p + 2j + r (m = 2p + r = 0..5), generation} indexed
// [token][FC2 unit u][j], the routed FC2 records' layout.
constexpr size_t kSharedRecords =
    (kSharedMidScale + size_t(kMaxTokens) * (I / 32) + (size_t(1) << 20) - 1) &
    ~((size_t(1) << 20) - 1);
static_assert(kSharedMidScale + size_t(kMaxTokens) * (I / 32) <= kSharedRecords);
// FC1 outputs (FC2 inputs) per group: N x 192 NVFP4 value bytes in the FC2 B
// canonical layout (N8 blocks of kFc2Block = 1536 bytes; mid_scales(N) bytes
// in all), then, at kMidPanels (past the N32 values), N columns x 24 UE4M3
// scale bytes. Published per (group, FC1 tile) by generation flags. The scale
// words form the FC2 B operand's three cp-format panels (kFc2PanelBytes):
// panel k, row n (16 bytes) = column n's scale words 2k and 2k + 1 at bytes 0
// and 8 (bytes 4 and 12 zero).
constexpr size_t kMidGroup = 7680;
constexpr int kMidPanels = kMaxWidth * (I / 2);
constexpr size_t kMid =
    (kSharedRecords + size_t(kMaxTokens) * kFc2Units * 128 * 16 + (size_t(1) << 20) - 1) &
    ~((size_t(1) << 20) - 1);
static_assert(kSharedRecords + size_t(kMaxTokens) * kFc2Units * 128 * 16 <= kMid &&
              kSharedRecords % 128 == 0);
__host__ __device__ constexpr int mid_scales(int n) { return n * (I / 2); }
static_assert(kMidPanels + 3 * 512 <= int(kMidGroup) && kMidPanels % 128 == 0 &&
              kMidGroup % 128 == 0 && kMaxWidth <= 32 && I / 64 == 6);
// The six FC1 publication flags of a group share one 128-byte line of their
// own (polled by the CTAs staging the group's FC2 units).
constexpr size_t kMidFlags = kMid + kMidGroup * kMaxGroups, kMidFlagLine = 128;
// Routed FC2 outputs: flag-in-data records {six BF16 alpha-scaled rows
// 768u + 256p + 2j + r (m = 2p + r = 0..5), generation} indexed
// [route][unit u][j].
constexpr size_t kRoutedOut =
    (kMid + kMidGroup * kMaxGroups + kMidFlagLine * size_t(kMaxGroups) + (size_t(1) << 20) - 1) &
    ~((size_t(1) << 20) - 1);
static_assert(kMidFlags % kMidFlagLine == 0 && 16 * kFc1Units <= kMidFlagLine &&
              kMidFlags + kMidFlagLine * size_t(kMaxGroups) <= kRoutedOut);
constexpr size_t kRoutedOutRouteBytes = 16 * size_t(kFc2Units) * 128;
// The parity-1 slab of the packed inputs (kPackedParity below) at kGather.
constexpr size_t kGather = kRoutedOut + kRoutedOutRouteBytes * kMaxRoutes;
// The packed inputs (shared input values and scales, routed input values and
// scales, kSharedInput .. kSharedMid, rows by call token) are parity double
// buffered by the call generation: parity 1 lies kPackedParity bytes above
// parity 0, at kGather (the peer group's tokens arrive packed). A peer writes
// call N's rows into slab N & 1 only after its call N - 1 has exited, which
// needed every partial this rank computed from slab (N - 1) & 1 in call
// N - 1: this rank's call N - 2, the slab's last reader, had exited by then.
constexpr size_t kPackedParity = kGather - kSharedInput;
static_assert(kPackedParity % 1024 == 0);
// Pushed all-reduce records {6 BF16, generation}: [parity][segment][sender][j],
// segment = (token, FC2 unit), j = 0..127.
constexpr size_t kCombineRecords =
    (kGather + (kSharedMid - kSharedInput) + (size_t(1) << 20) - 1) & ~((size_t(1) << 20) - 1);
constexpr size_t kCombineParityBytes = 16 * size_t(kFc2Units * kMaxTokens) * WORLD * 128;
// Reduced rows of owner-mode calls (kOwnerTokens tokens and more) {BF16 x6,
// generation}, pushed by a segment's owner rank to the other ranks of its
// group: [parity][segment][j].
constexpr size_t kResultRecords = kCombineRecords + 2 * kCombineParityBytes;
constexpr size_t kResultParityBytes = 16 * size_t(kFc2Units * kMaxTokens) * 128;
static_assert(kGather % 128 == 0 && kCombineRecords % 128 == 0 && kResultRecords % 128 == 0 &&
              kResultRecords + 2 * kResultParityBytes <= kCounterBase && kCounterBase % 128 == 0);

// Tensor maps encoded once per plan, and the device-sized grid.
enum MapId {
  RoutedFc1Value,
  RoutedFc1Scale,
  RoutedFc2Full,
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
} // namespace mega_moe_b17_64_ld::kernels
