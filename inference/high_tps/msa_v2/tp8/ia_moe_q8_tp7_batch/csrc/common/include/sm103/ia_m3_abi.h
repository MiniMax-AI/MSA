#pragma once
// ABI of the multi-request attention arenas (ranks 1..7: the TP7 attention kernel; rank0: the
// index kernel's view of its own IA arena and of the peers' selection records), the arguments of
// the attention and index kernels and the synchronization protocol between the three layer
// kernels of a rank (attention or index kernel, MoE kernel) and between the ranks.
//
// A call serves N = 8 B tokens of B requests (request_table.h). The arena layout is laid out for
// kNCap = 512 tokens and kMaxB = 64 request counts with the region order and sizes of the
// single-request stack's arena (ia_moe_q8_tp7/csrc/include/sm103/ia_m3_abi.h); the multi-request
// kernels write their own formats into some of the regions (see "Region formats") and leave the
// others unused.
#include "batch_layout.h"
#include "request_table.h"
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace m3ia {

using m3batch::RequestTableTp7;

constexpr int kGrid = m3batch::kGrid;
constexpr int kBlock = 384;
constexpr int kConsumerWarps = 8;
constexpr int kConsumerThreads = kConsumerWarps * 32;
constexpr int kProducerWarps = 4;
constexpr int kProducerThreads = kProducerWarps * 32;
constexpr int kWorld = m3batch::kWorld; // one 8-GPU node
// setmaxnreg register counts of the warp roles: 8 x 32 x 216 + 4 x 32 x 72 = 64,512 <= 65,536.
constexpr int kConsumerRegs = 216;
constexpr int kProducerRegs = 72;

// The arena layout holds kNCap tokens (kMaxB requests, batch_layout.h); a call uses its first N.
constexpr int kTokensPerRequest = m3batch::kTokensPerRequest;
constexpr int kNCap = m3batch::kNCap;
constexpr int kMaxB = m3batch::kMaxB;
constexpr int kH = 7168;
constexpr int kG = kH / 32;
constexpr int kD = 256;
constexpr int kV = 192;
constexpr int kR = 64;
constexpr int kBlockTokens = m3batch::kBlockTokens;
constexpr int kTopK = m3batch::kTopK;

constexpr float kRmsNormEps = 1.0e-6f;

// Index score scale log2(e) / sqrt(kIdxDim), as FP32 bits.
constexpr uint32_t kIdxSmScaleBits = 0x3E0293EEu;

constexpr int kIdxInlineScoreBlocks = 16384;
constexpr int kMaxHeads = 16;       // main query heads of an attention rank (+ kTailMaxHeads tail)
constexpr int kQHeads = 128;        // query heads of the model
constexpr int kIdxHeadsPerRank = 2; // index Q heads of a kQkProj row (a layout parameter)
constexpr int kIdxHeads = 16;
constexpr int kIdxDim = 128;

constexpr int kIdxCentroids = 4;
constexpr int kIdxCentroidTokens = kBlockTokens / kIdxCentroids;
static_assert(kIdxCentroids * kIdxCentroidTokens == kBlockTokens,
              "centroid windows tile the block");
constexpr int kIdxRowsLocal =
    kIdxHeadsPerRank * kIdxDim + kIdxDim; // rows of a kQkProj row: two index Q heads + the K head
constexpr int kExperts = 384;
constexpr int kTopExperts = 4;
constexpr int kLocalF = 320;
constexpr int kLocalFGroups = kLocalF / 32;
constexpr int kOwnerRows = kH / kWorld;
constexpr int kOwnerGroups = kOwnerRows / 32;
constexpr int kOwnerChunks = kOwnerRows / 64; // 64-row OPROJ chunks per owner (14)

constexpr int kTailMaxHeads = m3batch::kTailMaxHeads; // tail query heads of an attention rank

// The first of rank `rank`'s kMaxHeads head slots in a token's query records (kQAg: kQHeads =
// kWorld x kMaxHeads slots); an arena slot index, not the rank's first model head.
__host__ __device__ constexpr int head_base_of_rank(int rank) { return rank * kMaxHeads; }

// The K cache rows of a block come from the paged pool through the block table (batch_layout.h:
// slot = block_slot(table_page(...), b), row k_row(slot, pos)); every attention rank holds every
// block of every request.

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
__host__ __device__ constexpr uint32_t frag_byte(int rr, int kk) {
  return uint32_t(((rr & 7) * 4 + ((kk & 15) >> 2)) * 16 + (((kk >> 4) * 2 + (rr >> 3)) * 4) +
                  (kk & 3));
}

constexpr int kProjPageK = 1024;
constexpr int kProjPages = kH / kProjPageK;
constexpr uint32_t kProjPageBytes = page_bytes(2, kProjPageK / 32);

// QK pages with BF16 weight scales (packer mode 3): page 0 and page 1's fragments fill one ring
// slot (kRingSlotBytes).
constexpr uint32_t kQkPageBytes = page_bytes_bf(1, kProjPageK / 32);
constexpr uint32_t kQkFragBytes = page_scale_off(1, kProjPageK / 32);
__host__ __device__ constexpr int oproj_groups(int heads) { return heads * kV / 32; }
__host__ __device__ constexpr uint32_t oproj_page_bytes(int heads) {
  return page_bytes_bf(1, oproj_groups(heads));
}
constexpr int kGuPageK = 1792;
constexpr int kGuPages = kH / kGuPageK;
constexpr uint32_t kGuPageBytes = page_bytes_bf(1, kGuPageK / 32);
constexpr int kGuTilesPerExpert = kLocalF / 8;
constexpr int kDownRowsPerPage = 64;
constexpr int kDownPagesPerSlice = kOwnerRows / kDownRowsPerPage;
constexpr uint32_t kDownPageBytes = page_bytes(4, kLocalFGroups);
static_assert(kOwnerRows % kDownRowsPerPage == 0, "Down pages partition each output-owner slice");
constexpr int kRouterTileExperts = 16;
constexpr int kRouterPageK = 896;
constexpr int kRouterSplits = 4;
constexpr int kRouterTiles = kExperts / kRouterTileExperts;
constexpr int kRouterCtas = kRouterTiles * kRouterSplits;
constexpr uint32_t kRouterPageBytes = kRouterTileExperts * kRouterPageK * 2;

constexpr int kRingSlots = 4;
constexpr uint32_t kRingSlotBytes = 0x8400;
static_assert(kQkPageBytes + kQkFragBytes == kRingSlotBytes,
              "QK page 0 + page 1's fragments fill one ring slot");
constexpr uint32_t kRingBytes = kRingSlots * kRingSlotBytes;
constexpr uint32_t kOpScratchBytes = 92 * 1024;
constexpr uint32_t kDynamicSmemBytes = kOpScratchBytes + kRingBytes;
static_assert(kProjPageBytes <= kRingSlotBytes && kGuPageBytes <= kRingSlotBytes &&
                  kDownPageBytes <= kRingSlotBytes && kRouterPageBytes <= kRingSlotBytes &&
                  oproj_page_bytes(9) <= kRingSlotBytes,
              "every page fits one ring slot");
static_assert(kDynamicSmemBytes <= 232448, "dynamic smem fits sm_100/103");

constexpr int kRecBytes = 16;
constexpr int kAttnRsRecElems = 6;
constexpr int kAttnRsRecPerTok = (64 + kAttnRsRecElems - 1) / kAttnRsRecElems;
static_assert(kAttnRsRecElems == 6 && 48 % kAttnRsRecElems == 0,
              "main/helper boundary is record aligned");

constexpr int kAgRecPerGroup = 6;
constexpr int kAgRecPerTok = kOwnerGroups * kAgRecPerGroup;
constexpr int kAgGroupStreamBytes = kAgRecPerGroup * 12;
static_assert(kAgGroupStreamBytes >= 64, "six 12 B records carry one 64 B bf16 group");

constexpr int kAgGatherBatchBf16 = ((kWorld - 1) * kAgRecPerTok + kBlock - 1) / kBlock;
static_assert(kAgGatherBatchBf16 == 4, "bf16 all-gather batch");

// ---- counter lines ------------------------------------------------------------------------------
// Counter lines of the IA arena: one set of kCntCount lines of 128 B per request count B
// (arena::counter_set_off(B)). A line is one u32 counter in word 0, or a word array of 32 u32 per
// line (word w of an array at line base + w / 32, word w % 32). Every counter is monotonic across
// calls: a call adds a per-call arrival count that depends on the call's shape alone (the
// functions below), and a waiter compares the counter with that count times the set's use count
// (arena::epoch_b_off(B), "Epochs and use counts") in u32 arithmetic with a signed
// difference, so no call resets a counter.
//
// Lines of a set (ranks 1..7: the main and the tail IA arena; rank0's IA arena uses only 64..67):
//   39        kCntItemTicket   attention item tickets past the static first round
//                              (item_ticket_arrivals per call)
//   54..57    kCntProjUnit     [pass 4] lines x word [head]: PROJ unit partials of (128-token pass,
//                              head) stored (proj_unit_arrivals per pass the call runs)
//   58        kCntOImage       word [token group]: tokens of the group whose O image is written
//                              (o_image_arrivals per call)
//   59        kCntOprojPair    word [token group]: K-half-1 OPROJ slices of the group stored
//                              (oproj_pair_arrivals per call)
//   60..63    kCntReserved     reserved for policy or arrival words of the attention kernel
//   64..67    kCntXqAttnReady  X-ready: the call's rows X and the attention image are complete;
//                              four replica lines, each x_ready_arrivals(N) = 2 N per call
//   68..83    kCntPvIn         word [token] (kNCap words): split segments of the token merged-ready
//                              (pv_in_arrivals per call)
// Every other line (0..38, 40..53, 84..95) is reserved: no kernel arrives on it.
enum CounterId : int {
  kCntItemTicket = 39,
  kCntProjUnit = 54,
  kCntOImage = 58,
  kCntOprojPair = 59,
  kCntReserved = 60,
  kCntXqAttnReady = 64,
  kCntPvIn = 68,
  kCntCount = 96,
};
constexpr int kCntProjUnitLines = kNCap / 128; // one line per 128-token pass
constexpr int kCntReservedLines = 4;
constexpr int kCntReps = 4;               // replica lines of kCntXqAttnReady
constexpr int kCntPvInLines = kNCap / 32; // 32 token words per line
constexpr int kCounterLineWords = 32;
static_assert(kCntItemTicket < kCntProjUnit && kCntProjUnit + kCntProjUnitLines == kCntOImage &&
                  kCntOImage + 1 == kCntOprojPair && kCntOprojPair + 1 == kCntReserved &&
                  kCntReserved + kCntReservedLines == kCntXqAttnReady &&
                  kCntXqAttnReady + kCntReps == kCntPvIn && kCntPvIn + kCntPvInLines <= kCntCount &&
                  kCntPvIn + kCntPvInLines == 84,
              "the counter lines of a set: 39, 54..57, 58, 59, 60..63, 64..67, 68..83 below 96");
// Token groups of lines 58 / 59: at most kCounterLineWords per call (groups of 16 tokens or more).
constexpr int kMinGroupTokens = kNCap / kCounterLineWords;
static_assert(kMaxHeads + 1 <= kCounterLineWords && kTailMaxHeads <= kCounterLineWords &&
                  kMinGroupTokens == 16,
              "the head words of a PROJ unit line and the group words of lines 58 / 59 fit a line");
__host__ __device__ constexpr int x_ready_line(int r) { return kCntXqAttnReady + r; }
// Line and word of token tok's kCntPvIn counter.
__host__ __device__ constexpr int pv_in_line(int tok) { return kCntPvIn + tok / kCounterLineWords; }
__host__ __device__ constexpr int pv_in_word(int tok) { return tok % kCounterLineWords; }

// Per-call arrival counts (shape functions; the target of a wait is count x use count).
// X-ready: every call adds 2 N on each replica line, whatever the slicing of the work that
// stores the rows: ranks 1..7 two per token (the NORM tasks), rank0 two per token (the residual
// half rows, each a warp's red.release on the four lines after its stores, __syncwarp and a fence).
constexpr int kXReadyArrivalsPerToken = 2;
__host__ __device__ constexpr uint32_t x_ready_arrivals(int n) {
  return uint32_t(n) * uint32_t(kXReadyArrivalsPerToken);
}
// Item tickets: the first kGrid items are placed statically, every later claim adds 1 and every
// CTA adds one failed claim, so the call adds max(N G, kGrid) (G = split segments per token).
__host__ __device__ constexpr uint32_t item_ticket_arrivals(int n, int segments) {
  return uint32_t(n * segments > kGrid ? n * segments : kGrid);
}
// PROJ units: per pass, each head word gets one arrival per (tile, K split) unit of the head: the
// main heads 2 tiles x kQkUnitKSplits, the tail heads 2 tiles x the tail K splits.
constexpr int kQkUnitKSplits = 4;
constexpr int kQkTailKSplitsMax = 14;
__host__ __device__ constexpr uint32_t proj_unit_arrivals(int k_splits) {
  return 2u * uint32_t(k_splits);
}
// O image: one arrival per token of the group; OPROJ pair: one per K-half-1 unit of the group.
__host__ __device__ constexpr uint32_t o_image_arrivals(int group_tokens) {
  return uint32_t(group_tokens);
}
constexpr int kOprojPairUnits = kH / 128; // 56 output tiles of 128 rows
__host__ __device__ constexpr uint32_t oproj_pair_arrivals() { return uint32_t(kOprojPairUnits); }
// Split segments: one arrival per segment (an empty segment arrives too).
__host__ __device__ constexpr uint32_t pv_in_arrivals(int segments) { return uint32_t(segments); }
// The target of a wait on a counter of set B: the per-call count times the set's use count after
// the call's entry advance (u32, wraps with the counter).
__host__ __device__ constexpr uint32_t counter_target(uint32_t per_call, uint32_t use_count) {
  return per_call * use_count;
}
__host__ __device__ constexpr bool counter_reached(uint32_t value, uint32_t target) {
  return static_cast<int32_t>(value - target) >= 0;
}
__host__ __device__ constexpr bool x_ready_holds(int n) {
  return x_ready_arrivals(n) == uint32_t(2 * n) &&
         counter_reached(counter_target(x_ready_arrivals(n), 3u), 3u * uint32_t(2 * n)) &&
         !counter_reached(counter_target(x_ready_arrivals(n), 2u), 3u * uint32_t(2 * n));
}
static_assert(m3batch::for_each_n(x_ready_holds),
              "X-ready: 2 N arrivals per call on each replica line, the target 2 N x use count");
static_assert(counter_reached(5u, 0xfffffffeu) && !counter_reached(0xfffffffeu, 5u) &&
                  item_ticket_arrivals(16, 8) == 148u && item_ticket_arrivals(512, 1) == 512u &&
                  proj_unit_arrivals(kQkUnitKSplits) == 8u &&
                  proj_unit_arrivals(kQkTailKSplitsMax) == 28u && oproj_pair_arrivals() == 56u,
              "counter arithmetic wraps; the per-call arrival counts");

// ---- the IA arena -------------------------------------------------------------------------------
// One arena serves one layer call; a slab holds a pool of slots (slot_layout.h: layer l uses slot
// l mod pool). The layout is a function of kNCap alone, in two parts:
//   - the header: persistent words that outlive a call: the counter sets (one set of kCntCount
//     lines per request count B, set B at counter_set_off(B)), the per-CTA epoch words
//     (kEpochAttn), the per-CTA use counts of every B (epoch_b_off(B)), the KV padding rows and
//     the zero panel;
//   - the record regions: every region holds kNCap tokens and is token-major ([token][...]), so a
//     call of N tokens touches the first N / kNCap of each region.
// Every offset is a compile-time constant; kArenaBytes is the arena size.
//
// Epochs and use counts. The main IA arena, the tail IA arena (ranks 1..7) and the MoE arena of
// a slot carry per-CTA words that the receive call of the slot's layer advances at entry (ranks
// 1..7: the attention kernel; rank0: the index kernel's calls that collect the attention result):
//   epoch      kEpochAttn[cta] / MoE kEpochMoe[cta]: the calls on the slot so far; the tag of
//              every record of the call and the bank (epoch & 1) of every two-bank inbox;
//   use count  epoch_b_off(B)[cta] / MoE epoch_b_off(B)[cta]: the calls on the slot with B
//              requests so far; the multiplier of every counter target of set B.
// Every CTA advances its own words, one thread of it, before any use of them:
//   e = ld(main kEpochAttn[cta]) + 1;       u = ld(main epoch_b_off(B)[cta]) + 1;
//   main kEpochAttn[cta] = e;               main epoch_b_off(B)[cta] = u;
//   MoE kEpochMoe[cta] = e;                 MoE epoch_b_off(B)[cta] = u;
//   tail kEpochAttn[cta] and tail epoch_b_off(B)[cta]: each its own value + 1 (ranks 1..7).
// The use count is not the epoch: a slot that served five calls of B = 2 has epoch 6 at its
// first call of B = 3, but set 3 has then seen one call's arrivals, so a target of 6 x the
// per-call count would never be reached. The MoE arena's use count equals the main arena's
// because the receive call is the only writer of both; the MoE kernel takes its X-ready target
// (IA set B, lines 64..67) from the MoE arena's words.
//
// Launch order. The layer kernels of a rank run in stream order with programmatic dependent
// launch, and a kernel may read the words its direct predecessor advanced before its own grid
// wait. The kernels keep three invariants:
//   (a) every CTA's epoch and use-count stores precede that CTA's griddepcontrol.launch_dependents
//       in program order, with a CTA barrier between them when another thread triggers (the
//       index kernel's early trigger comes after its entry stores and that barrier);
//   (b) every kernel executes griddepcontrol.wait before it exits;
//   (c) every MoE instance triggers only behind a grid wait: each body's entry trigger behind its
//       thread's grid wait (in the b2_4 .. b17_32 segments also behind a gpu-scope release fence),
//       consumer thread 0's later trigger behind that thread's own grid wait without the release
//       fence (a CTA's first trigger may be either one).
// The receive calls that read before their grid wait (the index kernel; the b2_4 .. b17_32
// segments' attention without kIaEntryWait) trigger before it. So a receive call launching means
// every CTA of its predecessor MoE has passed its grid wait, hence the receive call before that MoE
// has completed, and the words of that call the new call reads before its grid wait (the MoE
// arena's epoch word, moe_input::epoch: the expected tag of the predecessor's packets and stamps)
// were written by a completed call. Of its other early reads, its slot's own epoch and use-count
// words were written by the slot's previous call (pool >= kPoolMin, below), the request and block
// tables by the host, and the predecessor's packets and stamped rows are validated by their tags or
// acquired ("IA launch flags"). This holds in every segment and in the whole-range instances and
// does not rest on the release fence of (c): an unfenced trigger may come first. A MoE launching
// means at least the receive call before its predecessor's predecessor has completed. Every
// kernel's CTA holds a whole SM (the shared memory and TMEM of one CTA), so all 148 CTAs of a
// kernel having started means every CTA of the kernel two launches back has exited. With pool >=
// kPoolMin (slot_layout.h) the previous call on a slot has completed on this rank before the next
// call on it starts, so the counter sets, the two-bank inboxes and the record regions are reused
// without clearing; what other ranks write into the slot is ordered by the record tags and the ACK.
//
// Selection records, ACK and publication (rank0 -> ranks 1..7 -> rank0; per slot, independent
// of B):
//   - rank0 publishes each token's selection into every attention rank p's main IA arena at
//     selrec_off(tok, rec) (format below); word 3 of every record is the tag pub, there is no
//     separate ready word.
//   - pub: every CTA of a compute call (index work) of the slot's layer adds 1 to the ticket on
//     rank0's control page of the slot (slot_layout.h kPubTicket) and takes pub =
//     publication_of_ticket(old). The host runs exactly one compute call and one receive call of
//     each layer per step, so pub equals the slot epoch of the attention ranks' call of that layer.
//   - An attention CTA reads a token's records once their tag equals its slot epoch e. After its
//     last selection read of the call it arrives once on its rank's panel barrier (kPanelBarrier,
//     kGrid arrivals per call); the arrival that finds kGrid e - 1 (panel_barrier_last) writes
//     ACK = e with a system-scope release to rank0's word kAck + 4 p of the slot.
//   - Before it overwrites peer p's records of the slot, the publisher waits for that peer's
//     ACK == pub - 1 (publish_allowed): the slot's previous use has been read.
__host__ __device__ constexpr uint32_t publication_of_ticket(uint32_t old) {
  return old / uint32_t(kGrid) + 1u;
}
__host__ __device__ constexpr bool panel_barrier_last(uint32_t old, uint32_t epoch) {
  return old == uint32_t(kGrid) * epoch - 1u;
}
__host__ __device__ constexpr bool publish_allowed(uint32_t ack, uint32_t pub) {
  return ack == pub - 1u;
}
static_assert(publication_of_ticket(0) == 1u && publication_of_ticket(kGrid - 1) == 1u &&
                  publication_of_ticket(kGrid) == 2u && panel_barrier_last(kGrid - 1, 1u) &&
                  !panel_barrier_last(kGrid - 2, 1u) && panel_barrier_last(2 * kGrid - 1, 2u) &&
                  publish_allowed(0u, 1u) && !publish_allowed(0u, 2u),
              "the first compute call publishes 1 = the first slot epoch; ACK 0 = never read");

namespace arena {
constexpr size_t kAlign = 4096;
__host__ __device__ constexpr size_t align_up(size_t x) {
  return (x + kAlign - 1) / kAlign * kAlign;
}

// header
constexpr size_t kCounters = 0x000000;
constexpr size_t kCounterLine = 128;
constexpr size_t kCounterSetBytes = size_t(kCntCount) * kCounterLine; // 12 KB
__host__ __device__ constexpr size_t counter_set_off(int b) {
  return kCounters + size_t(b - 1) * kCounterSetBytes;
}
constexpr size_t kEpochAttn = kCounters + size_t(kMaxB) * kCounterSetBytes; // [kGrid] u32
constexpr size_t kEpochWordsBytes = 1024;
static_assert(size_t(kGrid) * 4 <= kEpochWordsBytes, "per-CTA epoch words fit their 1 KB");
constexpr size_t kEpochB = kEpochAttn + kEpochWordsBytes; // [kMaxB][kGrid] u32 (1 KB per B)
__host__ __device__ constexpr size_t epoch_b_off(int b) {
  return kEpochB + size_t(b - 1) * kEpochWordsBytes;
}
constexpr size_t kKvPad =
    kEpochB + size_t(kMaxB) * kEpochWordsBytes; // 15 zero K rows (the pad of a partial block)
constexpr size_t kZeroPanel =
    align_up(kKvPad + size_t(kBlockTokens - 1) * kD); // 16 zero K rows, never written
constexpr size_t kHeaderBytes = align_up(kZeroPanel + size_t(kBlockTokens) * kD);

// record regions (per-token bytes, then the region offsets in layout order)
constexpr size_t kQkProjTok = size_t(kIdxRowsLocal) * 2; // bf16 [384]: index projection row
// kQ8: a reserved region of the layout, 2 x 128 x 6 x 16 B per request slot; no kernel reads or
// writes it.
constexpr size_t kQ8ReqBytes = 2 * size_t(kIdxHeads * kTokensPerRequest) * 6 * 16;
// kQkPart per token: (17 x 3 x 256) x 8 B; the PROJ partial formats of the multi-request kernels
// lie inside it (region formats below).
constexpr size_t kQkPartTok = size_t(kMaxHeads + 1) * 3 * kD * 8;
constexpr size_t kXqAttnTok = size_t(kH);      // MXFP8 attention image row
constexpr size_t kXqScalesTok = size_t(kG);    // its 224 group scales
constexpr uint32_t kXqPkRow = kProjPageK + 32; // packed xq row pitch (1056)
constexpr size_t kXqPkPageTok =
    size_t(kXqPkRow) + 2 * (kProjPageK / 32); // one packed page: row + bf16 scales
constexpr size_t kInbox1Tok =
    2 * size_t(kWorld) * kOwnerChunks * kAttnRsRecPerTok * 16; // RS records [bank][src][chunk][11]
constexpr size_t kInbox2Tok =
    2 * size_t(kWorld) * kAgRecPerTok * 16; // AG records [bank][owner][168]
constexpr size_t kORecTok = size_t(oproj_groups(kMaxHeads)) * 4 * 16; // O records [96 groups][4]
constexpr int kTopkHalves = 2; // TOPK: the token's local slots in two halves
constexpr size_t kIdxCoarseHistTok =
    size_t(kTopkHalves) * 256 * 4; // SCORE coarse histogram [half][256]
constexpr size_t kIdxFineHistTok =
    size_t(kTopkHalves) * 2048 * 4; // TOPK compact fine histogram [half][2048]
constexpr size_t kIdxScoresTok = size_t(kIdxInlineScoreBlocks) * 4; // local key row
constexpr size_t kQAgTok = size_t(kQHeads) * 32 * 16;               // Q8 records of all 128 heads
constexpr int kMaxGlobalSplits = 24; // pinned PV capacity; slots 8 through 23 are reserved
constexpr int kAttnRecPerHead = 48;
constexpr size_t kPvInTok = size_t(kMaxGlobalSplits) * kMaxHeads * kAttnRecPerHead *
                            16; // PV records [slot 24][head 16][48]
constexpr int kSelRecPerTok = m3batch::kSelRecPerTok;
constexpr int kSelRecSlots = 6;
static_assert((kSelRecPerTok - 1) * kSelRecSlots >= kTopK, "22 slot records carry 128 local slots");
constexpr size_t kSelRecTok = size_t(kSelRecPerTok) * 16;
// kCand: a reserved region of the layout, 8 x 128 x 16 B per token; no kernel reads or writes it.
constexpr size_t kCandTok = size_t(kWorld) * kTopK * 16;
// kTopkHalf: a reserved region of the layout, 128 x 16 B per token; no kernel reads or writes it.
constexpr size_t kTopkHalfTok = size_t(kTopK) * 16;
constexpr size_t kK8RecTok = 32 * 16;                    // the step's K row as records

constexpr size_t kQkProj = kHeaderBytes;
constexpr size_t kQ8 = kQkProj + align_up(kQkProjTok * kNCap);
constexpr size_t kQkPart = kQ8 + align_up(kQ8ReqBytes * kMaxB);
constexpr size_t kXqAttn = kQkPart + align_up(kQkPartTok * kNCap);
constexpr size_t kXqAttnScales = kXqAttn + align_up(kXqAttnTok * kNCap);
constexpr size_t kXqAttnPk = kXqAttnScales + align_up(kXqScalesTok * kNCap);
constexpr size_t kInbox1 = kXqAttnPk + align_up(size_t(kProjPages) * kXqPkPageTok * kNCap);
constexpr size_t kInbox2 = kInbox1 + align_up(kInbox1Tok * kNCap);
constexpr size_t kORec = kInbox2 + align_up(kInbox2Tok * kNCap);
constexpr size_t kIdxCoarseHist = kORec + align_up(kORecTok * kNCap);
constexpr size_t kIdxFineHist = kIdxCoarseHist + align_up(kIdxCoarseHistTok * kNCap);
constexpr size_t kIdxScores = kIdxFineHist + align_up(kIdxFineHistTok * kNCap);
constexpr size_t kQAg = kIdxScores + align_up(kIdxScoresTok * kNCap);
constexpr size_t kPvIn = kQAg + align_up(kQAgTok * kNCap);
constexpr size_t kSelRec = kPvIn + align_up(kPvInTok * kNCap);
constexpr size_t kCand = kSelRec + align_up(kSelRecTok * kNCap);
constexpr size_t kTopkHalf = kCand + align_up(kCandTok * kNCap);
constexpr size_t kK8Rec = kTopkHalf + align_up(kTopkHalfTok * kNCap);
constexpr size_t kXqIdx = kK8Rec + align_up(kK8RecTok * kNCap);
// The index input image mirrors the attention image pair: the NORM store routine writes it through
// the rebased region.
constexpr size_t kXqIdxScales = kXqIdx + (kXqAttnScales - kXqAttn);
constexpr size_t kArenaBytes = align_up(kXqIdxScales + align_up(kXqScalesTok * kNCap));
static_assert(kXqIdxScales - kXqIdx == kXqAttnScales - kXqAttn && kArenaBytes % kAlign == 0,
              "arena layout");
// The offsets and the size of the kNCap = 512 layout (the six extensions and the host share them).
static_assert(kArenaBytes == 350670848 && kHeaderBytes == 864256 && kSelRec == 336998400 &&
                  kInbox2 == 84291584 && kORec == 106311680 && kCounterSetBytes == 12288,
              "the IA arena layout of kNCap = 512");

// Record offsets. Every per-token region is token-major; the inbox banks alternate inside the
// token's block.
__host__ __device__ constexpr size_t k8_rec_off(int tok, int lane) {
  return kK8Rec + (size_t(tok) * 32 + lane) * 16;
}
__host__ __device__ constexpr size_t qag_off(int tok, int head, int lane) {
  return kQAg + ((size_t(tok) * kQHeads + head) * 32 + lane) * 16;
}
__host__ __device__ constexpr size_t pvin_off(int tok, int slot, int h) {
  return kPvIn + ((size_t(tok) * kMaxGlobalSplits + slot) * kMaxHeads + h) * (kAttnRecPerHead * 16);
}
__host__ __device__ constexpr size_t selrec_off(int tok, int rec) {
  return kSelRec + (size_t(tok) * kSelRecPerTok + rec) * 16;
}
__host__ __device__ constexpr size_t inbox1_off(uint32_t epoch, int src, int cprime, int tok,
                                                int rec) {
  return kInbox1 + (((((size_t(tok) * 2 + (epoch & 1u)) * kWorld + src) * kOwnerChunks + cprime) *
                     kAttnRsRecPerTok) +
                    rec) *
                       16;
}
__host__ __device__ constexpr size_t inbox2_off(uint32_t epoch, int owner, int tok, int rec) {
  return kInbox2 +
         ((((size_t(tok) * 2 + (epoch & 1u)) * kWorld + owner) * kAgRecPerTok) + rec) * 16;
}
static_assert(inbox1_off(1u, 0, 0, 0, 0) - inbox1_off(0u, 0, 0, 0, 0) == kInbox1Tok / 2 &&
                  inbox2_off(1u, 0, 0, 0) - inbox2_off(0u, 0, 0, 0) == kInbox2Tok / 2 &&
                  inbox1_off(0u, 0, 0, 1, 0) - inbox1_off(0u, 0, 0, 0, 0) == kInbox1Tok &&
                  inbox2_off(0u, 0, 1, 0) - inbox2_off(0u, 0, 0, 0) == kInbox2Tok &&
                  inbox1_off(1u, kWorld - 1, kOwnerChunks - 1, kNCap - 1, kAttnRsRecPerTok - 1) +
                          16 <=
                      kInbox2 &&
                  inbox2_off(1u, kWorld - 1, kNCap - 1, kAgRecPerTok - 1) + 16 <= kORec &&
                  pvin_off(kNCap - 1, kMaxGlobalSplits - 1, kMaxHeads - 1) + kAttnRecPerHead * 16 <=
                      kSelRec,
              "the record offsets of the last token lie inside their regions");
// Every token count of the layout fits every token-major region (the regions hold kNCap tokens; a
// call uses its first N), and every request count has its counter set and use-count words.
__host__ __device__ constexpr bool regions_hold(int n) {
  return size_t(n) * kQkProjTok <= kQ8 - kQkProj &&
         size_t(n) * kXqAttnTok <= kXqAttnScales - kXqAttn &&
         size_t(n) * kXqScalesTok <= kXqAttnPk - kXqAttnScales &&
         size_t(kProjPages) * kXqPkPageTok * size_t(n) <= kInbox1 - kXqAttnPk &&
         size_t(n) * kIdxCoarseHistTok <= kIdxFineHist - kIdxCoarseHist &&
         size_t(n) * kIdxFineHistTok <= kIdxScores - kIdxFineHist &&
         size_t(n) * kIdxScoresTok <= kQAg - kIdxScores && size_t(n) * kQAgTok <= kPvIn - kQAg &&
         size_t(n) * kSelRecTok <= kCand - kSelRec && size_t(n) * kK8RecTok <= kXqIdx - kK8Rec &&
         size_t(n) * kXqAttnTok <= kXqIdxScales - kXqIdx &&
         size_t(n) * kXqScalesTok <= kArenaBytes - kXqIdxScales;
}
__host__ __device__ constexpr bool header_holds(int b) {
  return counter_set_off(b) + kCounterSetBytes <= kEpochAttn &&
         epoch_b_off(b) + size_t(kGrid) * 4 <= kKvPad;
}
static_assert(m3batch::for_each_n(regions_hold),
              "every token count of the layout fits the token-major regions");
static_assert(m3batch::for_each_b(header_holds),
              "every request count of the layout has its counter set and use-count words");

// ---- region formats of the multi-request kernels ------------------------------------------------
// The multi-request kernels write these formats into regions of the layout above (each format lies
// inside its region, which keeps its offset and size):
//   kXqAttnPk region (main arena)  kXqTc: the MXFP8 attention image of the call's rows, the B
//                                  operand of the PROJ units (written by NORM);
//   kORec region (main arena)      kOImg: the E4M3 O image of the call's rows, the B operand of the
//                                  OPROJ units: K = 192 h + v over the 16 main heads (h < 16) and
//                                  the tail heads (h = 16 .. 16 + kTailMaxHeads - 1); the writer of
//                                  a token's image writes the tail heads the rank does not have as
//                                  zero codes with scale byte 127 every call;
//   kQkPart region                 the PROJ units' FP32 partials, no tags (kCntProjUnit counts
//                                  them): main arena [head 17][K split 4][half 2][128 rows], tail
//                                  arena [head kTailMaxHeads][K split <= 14][half 2][128 rows];
//   kPvIn region                   the split segments of a token in the first kSegSlots slots
//                                  pvin_off(tok, s, h) of each head (main heads in the main arena,
//                                  tail heads in the tail arena), each attention instance in its
//                                  own format: BF16 O and FP32 lse (attn/, attn_b2_4), tagged 16-B
//                                  records (attn_b9_16: BF16 values, lse and a check word per
//                                  16-dim chunk in slots 0..3, tag nonfinite_tag; attn_b5_8: BF16
//                                  value records in slots 0..1 and lse records in slots 4..5, tag
//                                  rec_tag), or an lse of -inf at + 384 of slot 0 for an item
//                                  without tiles (attn_b17_32, attn_b33_64); every reader polls
//                                  only records of its own format and the call's epoch;
//   kSelRec region (main arena)    the selection records (format below).
// A B-operand image is [K block][kNCap tokens][128 B] E4M3 codes, the 16-B chunks of a token's
// row stored pre-swizzled by the token (chunk c at unit_chunk(c, tok)), then the UE8M0 scales as
// [page][kNCap tokens][8 B] (byte k: the scale of K32 block k of the 256-wide page), so that a
// page of a token range is three contiguous bulk copies (two K blocks, the scales).
constexpr int kUnitKBlock = 128;                      // K elements (E4M3 bytes) of one K block
constexpr int kUnitPageK = 256;                       // K elements of one page
constexpr int kUnitSfK = 32;                          // K elements per UE8M0 scale
constexpr int kUnitSfPerPage = kUnitPageK / kUnitSfK; // scale bytes of a token per page
constexpr int kUnitKBlocksPerPage = kUnitPageK / kUnitKBlock;
constexpr int kUnitTileRows = 128; // rows of a weight tile (the MMA M)
__host__ __device__ constexpr int unit_chunk(int c, int tok) { return c ^ (tok & 7); }

constexpr int kXqTcKBlocks = kH / kUnitKBlock; // 56
constexpr int kXqTcPages = kH / kUnitPageK;    // 28
constexpr size_t kXqTc = kXqAttnPk;
constexpr size_t kXqTcSf = kXqTc + size_t(kXqTcKBlocks) * kNCap * kUnitKBlock;
constexpr size_t kXqTcEnd = kXqTcSf + size_t(kXqTcPages) * kNCap * kUnitSfPerPage;
__host__ __device__ constexpr size_t xq_tc_code_off(int kblk, int tok) {
  return kXqTc + (size_t(kblk) * kNCap + tok) * kUnitKBlock;
}
__host__ __device__ constexpr size_t xq_tc_sf_off(int page, int tok) {
  return kXqTcSf + (size_t(page) * kNCap + tok) * kUnitSfPerPage;
}

constexpr int kOImgHeads = kMaxHeads + kTailMaxHeads;       // 20
constexpr int kOImgKBlocks = kOImgHeads * kV / kUnitKBlock; // 30: main 0..23, tail 24..29
constexpr int kOImgPages = kOImgHeads * kV / kUnitPageK;    // 15
constexpr size_t kOImg = kORec;
constexpr size_t kOImgSf = kOImg + size_t(kOImgKBlocks) * kNCap * kUnitKBlock;
constexpr size_t kOImgEnd = kOImgSf + size_t(kOImgPages) * kNCap * kUnitSfPerPage;
__host__ __device__ constexpr size_t o_img_code_off(int kblk, int tok) {
  return kOImg + (size_t(kblk) * kNCap + tok) * kUnitKBlock;
}
__host__ __device__ constexpr size_t o_img_sf_off(int page, int tok) {
  return kOImgSf + (size_t(page) * kNCap + tok) * kUnitSfPerPage;
}
static_assert(kXqTcKBlocks == kXqTcPages * kUnitKBlocksPerPage &&
                  kOImgKBlocks == kOImgPages * kUnitKBlocksPerPage && kOImgKBlocks == 30 &&
                  kXqTcEnd <= kInbox1 && kOImgEnd <= kIdxCoarseHist &&
                  kXqTcEnd - kXqTc == 3784704 && kOImgEnd - kOImg == 2027520,
              "the B-operand images fit the packed xq page region and the O record region");

constexpr size_t kQkPartUnitTok =
    size_t(kMaxHeads + 1) * kQkUnitKSplits * 2 * kUnitTileRows * 4; // 69,632 B
constexpr size_t kQkPartTailTok =
    size_t(kTailMaxHeads) * kQkTailKSplitsMax * 2 * kUnitTileRows * 4; // 57,344 B
__host__ __device__ constexpr size_t qk_part_unit_off(int tok, int head, int ks, int half) {
  return kQkPart + size_t(tok) * kQkPartTok +
         ((size_t(head) * kQkUnitKSplits + ks) * 2 + half) * (size_t(kUnitTileRows) * 4);
}
__host__ __device__ constexpr size_t qk_part_tail_off(int tok, int head, int ks, int half) {
  return kQkPart + size_t(tok) * kQkPartTok +
         ((size_t(head) * kQkTailKSplitsMax + ks) * 2 + half) * (size_t(kUnitTileRows) * 4);
}
static_assert(kQkPartUnitTok <= kQkPartTok && kQkPartTailTok <= kQkPartTok &&
                  qk_part_unit_off(kNCap - 1, kMaxHeads, kQkUnitKSplits - 1, 1) +
                          size_t(kUnitTileRows) * 4 <=
                      kXqAttn &&
                  qk_part_tail_off(kNCap - 1, kTailMaxHeads - 1, kQkTailKSplitsMax - 1, 1) +
                          size_t(kUnitTileRows) * 4 <=
                      kXqAttn,
              "the unit partials fit each token's PROJ partial block");

constexpr int kSegSlots = 8; // split segments of a token at most (G <= 8)
static_assert(
    2 * kSegSlots <= kMaxGlobalSplits && kTailMaxHeads <= kMaxHeads,
    "pinned PV capacity covers the first eight live slots and at least eight reserved slots");

// Selection records (16 B each, kSelRecPerTok per token; word 3 of each = the tag pub):
//   rec 0      word 0 = owner counts 0..3, word 1 = owner counts 4..7 (one byte each), word 2 =
//              count | blocks << 8 (count = selection_count of the row, blocks = row_blocks);
//   rec 1..22  six u16 entries each, entries 6 (r - 1) .. 6 (r - 1) + 5 of the row (word w the
//              entries 2 w and 2 w + 1, the lower half first): the selected blocks in ascending
//              (owner, slot) order, owner = id % 8 and slot = id / 8 of the request's logical
//              block id; the owner counts of rec 0 delimit the owners' runs.
// An attention rank maps a logical block id through the request's block table.
static_assert(kSelRecPerTok == 23 && kSelRecSlots == 6,
              "selection records: one head record and 22 records of six entries");
__host__ __device__ constexpr int sel_owner(int id) { return id % kWorld; }
__host__ __device__ constexpr int sel_slot(int id) { return id / kWorld; }
__host__ __device__ constexpr int sel_block(int owner, int slot) { return slot * kWorld + owner; }
__host__ __device__ constexpr uint32_t sel_head_word2(int count, int blocks) {
  return uint32_t(count) | (uint32_t(blocks) << 8);
}
__host__ __device__ constexpr int sel_count(uint32_t word2) { return int(word2 & 0xffu); }
__host__ __device__ constexpr int sel_blocks(uint32_t word2) { return int(word2 >> 8); }
__host__ __device__ constexpr int sel_owner_count(uint32_t word0, uint32_t word1, int owner) {
  return int(((owner < 4 ? word0 : word1) >> (8 * (owner & 3))) & 0xffu);
}
// A 2^20-token context: its block count fits 24 bits and its slots (id / 8) fit 16 bits.
static_assert(m3batch::blocks_of(1 << 20) < (1 << 24) &&
                  sel_slot(m3batch::blocks_of(1 << 20) - 1) < (1 << 16) &&
                  sel_count(sel_head_word2(128, 65537)) == 128 &&
                  sel_blocks(sel_head_word2(128, 65537)) == 65537 &&
                  sel_block(sel_owner(12345), sel_slot(12345)) == 12345 &&
                  sel_owner_count(0x04030201u, 0x08070605u, 5) == 6,
              "selection record fields");
} // namespace arena

// ---- attention owner geometry -------------------------------------------------------------------
// The owners of a layer's attention output: kCount ranks kFirst .. kWorld - 1, owner o holding rows
// row0(o) .. row0(o) + kRows - 1 of every token (kTiles Wo tiles of 128 rows, two 64-row chunks
// each). An owner sums the attention ranks' reduce-scatter (RS) records of its chunks (inbox1 of
// its main IA arena) and publishes its rows as all-gather (AG) records into every rank's inbox2.
// The geometry is a policy of the kernel instances (attn_owner_count): every rank (rank0's slice is
// the index kernel's owner role; the inbox offsets above) or the attention ranks 1..7 alone (rank0
// only receives the AG). Both geometries place every record of a (token, bank) inside the same
// block of the inbox regions (inbox1: kSrcSlots source slots x kChunks chunks x 11 records = 1232
// records, source s at slot s - kSrcBase; inbox2: kCount owners x kAgRecPerTok = 1344 records), so
// the arena layout is shared, and a reader never accepts a record that a call of the other geometry
// left in those bytes (its tag is an earlier slot epoch). The three kernels of a call are the
// instances of one segment and use one geometry.
template <int kCount_> struct AttnOwners {
  static constexpr int kCount = kCount_;
  static constexpr int kFirst = kWorld - kCount;
  static constexpr int kRows = kH / kCount;
  static constexpr int kChunks = kRows / 64;
  static constexpr int kGroups = kRows / 32;
  static constexpr int kTiles = kRows / 128;
  static constexpr int kAgRecPerTok = kGroups * kAgRecPerGroup;
  static constexpr int kInbox1BankRecs = int(arena::kInbox1Tok / 2 / 16);
  static constexpr int kSrcSlots = kInbox1BankRecs / (kChunks * kAttnRsRecPerTok);
  static constexpr int kSrcBase = kWorld - kSrcSlots;
  static_assert(
      kRows * kCount == kH && kTiles * 128 == kRows && kChunks == 2 * kTiles &&
          kSrcSlots * kChunks * kAttnRsRecPerTok == kInbox1BankRecs && kSrcSlots >= kWorld - 1 &&
          size_t(kCount) * kAgRecPerTok * 16 * 2 == arena::kInbox2Tok,
      "the owners' rows tile the attention row; the RS and AG records of a (token, bank) fill "
      "the blocks of the inbox regions");
  __host__ __device__ static constexpr int owner_of_tile(int tile) {
    return kFirst + tile / kTiles;
  }
  __host__ __device__ static constexpr int chunk0_of_tile(int tile) { return 2 * (tile % kTiles); }
  __host__ __device__ static constexpr int row0(int owner) { return (owner - kFirst) * kRows; }
  // RS record rec of (source src, chunk cprime of the owner's rows, token tok) in the owner's arena
  __host__ __device__ static constexpr size_t inbox1_off(uint32_t epoch, int src, int cprime,
                                                         int tok, int rec) {
    return arena::kInbox1 +
           ((((size_t(tok) * 2 + (epoch & 1u)) * kSrcSlots + (src - kSrcBase)) * kChunks + cprime) *
                kAttnRsRecPerTok +
            rec) *
               16;
  }
  // AG record rec (< kAgRecPerTok) of owner `owner` and token tok in every rank's arena
  __host__ __device__ static constexpr size_t inbox2_off(uint32_t epoch, int owner, int tok,
                                                         int rec) {
    return arena::kInbox2 +
           (((size_t(tok) * 2 + (epoch & 1u)) * kCount + (owner - kFirst)) * kAgRecPerTok + rec) *
               16;
  }
};
// The owner count of a segment's instances (segments.h; -1: the whole-range instances): segments 0
// .. 2 (B = 2 .. 16) the attention ranks 1..7, every other one all ranks.
__host__ __device__ constexpr int attn_owner_count(int segment) {
  return segment >= 0 && segment <= 2 ? kWorld - 1 : kWorld;
}
using AttnOwnersAll = AttnOwners<kWorld>;
using AttnOwnersTp7 = AttnOwners<kWorld - 1>;
static_assert(AttnOwnersAll::kRows == kOwnerRows && AttnOwnersAll::kChunks == kOwnerChunks &&
                  AttnOwnersAll::kAgRecPerTok == kAgRecPerTok && AttnOwnersAll::kSrcBase == 0 &&
                  AttnOwnersAll::inbox1_off(1u, 7, 13, 5, 10) ==
                      arena::inbox1_off(1u, 7, 13, 5, 10) &&
                  AttnOwnersAll::inbox1_off(0u, 1, 0, 0, 0) == arena::inbox1_off(0u, 1, 0, 0, 0) &&
                  AttnOwnersAll::inbox2_off(1u, 7, 5, 167) == arena::inbox2_off(1u, 7, 5, 167) &&
                  AttnOwnersAll::inbox2_off(0u, 0, 3, 0) == arena::inbox2_off(0u, 0, 3, 0),
              "the all-rank geometry is the inbox layout above");
static_assert(AttnOwnersTp7::kFirst == 1 && AttnOwnersTp7::kRows == 1024 &&
                  AttnOwnersTp7::kChunks == 16 && AttnOwnersTp7::kTiles == 8 &&
                  AttnOwnersTp7::kAgRecPerTok == 192 && AttnOwnersTp7::kSrcBase == 1 &&
                  AttnOwnersTp7::inbox1_off(1u, 7, 15, 4, 10) + 16 ==
                      arena::inbox1_off(1u, 0, 0, 4, 0) + arena::kInbox1Tok / 2 &&
                  AttnOwnersTp7::inbox1_off(0u, 1, 0, 4, 0) == arena::inbox1_off(0u, 0, 0, 4, 0) &&
                  AttnOwnersTp7::inbox2_off(1u, 7, 4, 191) + 16 ==
                      arena::inbox2_off(1u, 0, 4, 0) + arena::kInbox2Tok / 2 &&
                  AttnOwnersTp7::inbox2_off(0u, 1, 4, 0) == arena::inbox2_off(0u, 0, 4, 0),
              "the attention-rank geometry: 7 x 1024 rows in the blocks of the all-rank layout");

// A CUtensorMap (128 B, 64-byte aligned), opaque to this header: the host encodes it with the
// driver's cuTensorMapEncodeTiled; a kernel passes its address (a __grid_constant__ parameter)
// to the TMA instructions.
struct alignas(64) TensorMapBytes {
  uint8_t bytes[128];
};
static_assert(sizeof(TensorMapBytes) == 128 && alignof(TensorMapBytes) == 64, "CUtensorMap");

// TMA tensor maps of the layer's K pool (ranks 1..7), viewed as a 2-D uint8 tensor
// [rows = pool_pages x 512][kKTmapRowBytes] (row slot(b) x 16 + r of block b, batch_layout.h):
// map i loads a box of kKTmapBoxBytes[i] bytes x kKTmapBoxRows rows (one block) with swizzle
//   0: 64 B   (64-byte swizzled regions: four loads per block)
//   1: 128 B  (128-byte swizzled regions: two loads per block)
//   2: none   (the raw 256-byte rows: one load per block)
//   3: reserved (not encoded).
// Rows from k_pool_rows on read as zeros. Bit i of k_tmap_valid: map i was encoded for this
// call's pool (a kernel never uses a map whose bit is clear).
constexpr int kKTmapCount = 4;
constexpr int kKTmapBoxBytes[kKTmapCount] = {64, 128, 256, 0};
constexpr int kKTmapBoxRows = kBlockTokens;
constexpr int kKTmapRowBytes = m3batch::kKRowBytes;
constexpr uint32_t kKTmapEncoded = 0x7u; // the maps the host encodes (0 .. 2)
static_assert(kKTmapBoxRows == 16 && kKTmapRowBytes == 256 && kKTmapBoxBytes[2] == kKTmapRowBytes,
              "a K pool row is one 256-byte E4M3 row; a box is one block");

// Arguments of the attention kernel (ranks 1..7) and of the index kernel's attention-side words
// (rank0). The activation tensors hold 8 x batch_capacity rows; a call reads and writes their
// first N rows only.
struct MegaArgs {
  int rank;
  int table_pitch; // block-table entries per request (table_pitch_of(max_context))

  // The step's request table (one parity of the host's words[2][132]) and the block tables
  // [max_requests][table_pitch] of physical page ids (batch_layout.h).
  const RequestTableTp7 *requests;
  const int32_t *block_tables;

  uint8_t *peers[kWorld];
  // The layer's MoE arena on this rank: the receive call of the layer advances its epoch and
  // use-count words together with those of peers[rank] ("Epochs and use counts"; nullptr: none).
  uint8_t *moe_arena;

  float softmax_scale;
  float idx_score_scale, idx_q_eps, idx_k_eps;
  int idx_force_begin, idx_force_end;

  const __nv_bfloat16 *x;
  const __nv_bfloat16 *residual;
  const __nv_bfloat16 *input_gamma;
  const __nv_bfloat16 *q_gamma;
  const __nv_bfloat16 *k_gamma;
  const int64_t *positions; // [8 x batch_capacity]: row 8 b + j is position past[b] + j
  const float *rope;        // at least max_context + 8 rows
  uint8_t *cache;           // ranks 1..7: the layer's K pool [512 S][1][256]

  // rank0: the layer's index-key pools (codes [32 S][4][64], scales [32 S][4][8]) and raw
  // index-key rings [max_requests][32][128] (row tail_slot(pos) of request req_id).
  uint8_t *pool_ki;
  uint8_t *pool_ki_scales;
  __nv_bfloat16 *idx_tail;

  const __nv_bfloat16 *idx_compress_query;
  const __nv_bfloat16 *x_idx;
  int idx_lookahead;

  // The attention weights as unit pages: the PROJ table (the 17 main heads' tiles; the tail
  // arena's arguments: the tail heads' tiles) and the OPROJ table (56 tiles x 15 pages over the
  // kOImg K order).
  const uint8_t *qk_unit_pages;
  const uint8_t *wo_unit_pages;

  __nv_bfloat16 *attn_out;

  __nv_bfloat16 *attn_residual_out;

  // The index q / k norms of the layer (rank0's index kernel; the attention norms are q_gamma /
  // k_gamma).
  const __nv_bfloat16 *idx_q_gamma;
  const __nv_bfloat16 *idx_k_gamma;

  // The predecessor MoE's arena (the slot of the previous layer) whose all-gather packets and
  // NORM stamps the NORM reads (moe_packet_input.cuh; nullptr: the rows come from x).
  const uint8_t *moe_ag;

  uint8_t *result_peers[kWorld];
  // The slot's panel region (kNCap x kH x 4 B) holds the OPROJ K-half pair partials of ranks
  // 1..7, each attention instance in its own layout: FP32 [token][kH] partials (attn/, attn_b2_4,
  // attn_b17_32, the last with its tagged records in token row kNCap - 1), attn_b9_16's FP32
  // (group, tile) slices with its flag records at (1, tile), and attn_b5_8's self-validating 16-B
  // pair records in bytes [0, 56 x 64 KiB); each reader accepts only its own format's records of
  // the call, and no instance discards panel lines.
  float *panel_partial;
  uint32_t *panel_barrier;          // this rank's control-page word kPanelBarrier of the slot
  const uint8_t *selection_records; // peers[rank] + arena::kSelRec
  uint32_t *selection_ack;          // rank0's control-page word kAck + 4 rank of the slot
  // Phase stamps [kGrid][kTraceSlots] of %globaltimer, a diagnostic output (nullptr: none; the
  // host API always passes nullptr).
  uint64_t *trace;
  int panel;
  int active_heads;
  // ---- the TMA tensor maps of the K pool (ranks 1..7; rank0: none) ----
  uint32_t k_tmap_valid;   // bit i: k_tmap[i] encoded for this call's pool
  int64_t k_pool_rows;     // rows of the pool tensor (pool_pages x 512); rows from here load zeros
  uint32_t k_tmap_pad[24]; // zero: k_tmap starts at byte 512
  TensorMapBytes k_tmap[kKTmapCount];
};
constexpr int kTraceSlots = 32;
// The field offsets: the host and the six extensions exchange MegaArgs as raw bytes.
static_assert(
    offsetof(MegaArgs, rank) == 0 && offsetof(MegaArgs, table_pitch) == 4 &&
        offsetof(MegaArgs, requests) == 8 && offsetof(MegaArgs, block_tables) == 16 &&
        offsetof(MegaArgs, peers) == 24 && offsetof(MegaArgs, moe_arena) == 88 &&
        offsetof(MegaArgs, softmax_scale) == 96 && offsetof(MegaArgs, idx_score_scale) == 100 &&
        offsetof(MegaArgs, idx_q_eps) == 104 && offsetof(MegaArgs, idx_k_eps) == 108 &&
        offsetof(MegaArgs, idx_force_begin) == 112 && offsetof(MegaArgs, idx_force_end) == 116 &&
        offsetof(MegaArgs, x) == 120 && offsetof(MegaArgs, residual) == 128 &&
        offsetof(MegaArgs, input_gamma) == 136 && offsetof(MegaArgs, q_gamma) == 144 &&
        offsetof(MegaArgs, k_gamma) == 152 && offsetof(MegaArgs, positions) == 160 &&
        offsetof(MegaArgs, rope) == 168 && offsetof(MegaArgs, cache) == 176 &&
        offsetof(MegaArgs, pool_ki) == 184 && offsetof(MegaArgs, pool_ki_scales) == 192 &&
        offsetof(MegaArgs, idx_tail) == 200 && offsetof(MegaArgs, idx_compress_query) == 208 &&
        offsetof(MegaArgs, x_idx) == 216 && offsetof(MegaArgs, idx_lookahead) == 224 &&
        offsetof(MegaArgs, qk_unit_pages) == 232 && offsetof(MegaArgs, wo_unit_pages) == 240 &&
        offsetof(MegaArgs, attn_out) == 248 && offsetof(MegaArgs, attn_residual_out) == 256 &&
        offsetof(MegaArgs, idx_q_gamma) == 264 && offsetof(MegaArgs, idx_k_gamma) == 272 &&
        offsetof(MegaArgs, moe_ag) == 280 && offsetof(MegaArgs, result_peers) == 288 &&
        offsetof(MegaArgs, panel_partial) == 352 && offsetof(MegaArgs, panel_barrier) == 360 &&
        offsetof(MegaArgs, selection_records) == 368 && offsetof(MegaArgs, selection_ack) == 376 &&
        offsetof(MegaArgs, trace) == 384 && offsetof(MegaArgs, panel) == 392 &&
        offsetof(MegaArgs, active_heads) == 396,
    "MegaArgs field offsets");
static_assert(offsetof(MegaArgs, k_tmap_valid) == 400 && offsetof(MegaArgs, k_pool_rows) == 408 &&
                  offsetof(MegaArgs, k_tmap) == 512 && sizeof(MegaArgs) == 1024 &&
                  alignof(MegaArgs) == 64,
              "MegaArgs: the K pool tensor maps from byte 512, 1 KB in all");
// Two MegaArgs (the attention kernel's main and tail panels) as kernel parameters stay inside
// the 4 KB parameter space.
static_assert(2 * sizeof(MegaArgs) <= 4096, "kernel parameter space");

// The index kernel's request-table and paged-pool words (rank0; IndexerBatchLaunch::batch of
// indexer_batch_launch.h carries one copy).
//
// The PROJ partial-sum scratch. One allocation of the plan serves every layer: the
// FP32 planes [split][token][row] of the index projection, split s at s x kNCap x kProjPartialRows
// floats, at most kProjPartialSplitsMax splits. Requirement: the index kernel's calls run serially
// on one stream (no two calls use the scratch at once); a call reads only the partial sums it wrote
// itself (a (tile, pass) reduction reads its splits after their tickets, tokens < N only), so the
// scratch holds no state between calls and is never cleared.
constexpr int kProjPartialSplitsMax = 8;
constexpr int kProjPartialRows = kIdxHeads * kIdxDim + kIdxDim; // 16 index Q heads + the K head
constexpr uint64_t kProjPartialScratchBytes =
    uint64_t(kProjPartialSplitsMax) * kNCap * kProjPartialRows * sizeof(float);
static_assert(kProjPartialRows == 2176 && kProjPartialScratchBytes == 35651584,
              "PROJ partial-sum scratch: 8 splits x 512 tokens x 2176 rows of FP32");
struct IndexerBatchArgs {
  const RequestTableTp7 *requests;
  const int32_t *block_tables; // [max_requests][table_pitch]
  uint8_t *pool_ki;            // the layer's index-key codes [32 S][4][64]
  uint8_t *pool_ki_scales;     // the layer's index-key scales [32 S][4][8]
  // u32 entries of the private arena's key region (m3batch::index_key_words summed over the
  // slots of a call may not exceed it).
  int64_t index_key_capacity;
  int32_t table_pitch;
  int32_t max_requests; // rows of the block tables and of the raw index-key rings
  int32_t max_context;  // the largest past of a request (its context after a step: + 8)
  int32_t sum_stride;   // m3batch::group_stride(max_context): the group-row pitch of long rows
  float *proj_partial_scratch; // the plan's PROJ partial-sum planes (shared by every layer)
  uint64_t proj_partial_bytes; // its size (>= kProjPartialScratchBytes)
};
static_assert(offsetof(IndexerBatchArgs, requests) == 0 &&
                  offsetof(IndexerBatchArgs, block_tables) == 8 &&
                  offsetof(IndexerBatchArgs, pool_ki) == 16 &&
                  offsetof(IndexerBatchArgs, pool_ki_scales) == 24 &&
                  offsetof(IndexerBatchArgs, index_key_capacity) == 32 &&
                  offsetof(IndexerBatchArgs, table_pitch) == 40 &&
                  offsetof(IndexerBatchArgs, max_requests) == 44 &&
                  offsetof(IndexerBatchArgs, max_context) == 48 &&
                  offsetof(IndexerBatchArgs, sum_stride) == 52,
              "IndexerBatchArgs field offsets");
static_assert(offsetof(IndexerBatchArgs, proj_partial_scratch) == 56 &&
                  offsetof(IndexerBatchArgs, proj_partial_bytes) == 64 &&
                  sizeof(IndexerBatchArgs) == 72,
              "IndexerBatchArgs: the PROJ scratch words, 72 bytes in all");

// IA launch flags (launch_ia). kIaHasRest: the launch runs its layer's attention (every launch of
// the multi-request attention kernel; the kernel advances the layer's slot words at entry, "Epochs
// and use counts"); bit 0 is unused (the index work runs in rank0's index kernel). kIaChained:
// the x rows of the attention NORM come from the predecessor MoE's all-gather packets
// (MegaArgs::moe_ag) and that MoE's NORM stamps gate the residual rows. kIaEntryWait: every thread
// executes the grid wait at entry. Without it, a kIaChained launch of the b2_4 .. b17_32
// segments' instances executes the wait at the ITEM -> OPROJ boundary, so its entry, NORM, PROJ,
// QKFIN and ITEM run while the predecessor MoE drains (they read only epoch-tagged records, stamped
// rows and words of earlier calls, and write only the layer's slot, its KV pages and
// attn_residual_out); the other instances wait at entry either way.
constexpr int kIaHasRest = 2, kIaChained = 64, kIaEntryWait = 256;

} // namespace m3ia
