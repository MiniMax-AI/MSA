// M4 dense attention half-layer on 16x GB300, Q = 1 form (the Q = 8 module dense_attention_q8
// with one live row padded inside the kernel; kQ = 1 live
// row, kQCap = 8 padded geometry): shared host/device ABI of the persistent dense-attention
// mega-kernel. Every rank runs the SAME kernel: 8 Q heads (head_base = 8 * rank), the replicated
// single K/V head, full K8 + V8 cache replicas, FP32 split partials. The page formats, the ring and
// the record protocol are those of the indexer-attention kernels; kV = 256 (separate V cache),
// kHeadsPerRank = 8, PROJ 160 tiles (Q 128 + K 16 + V 16), 64-group o_proj.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace m3 {

// ---------------------------------------------------------------------------
// Launch geometry (one persistent 152 x 384 launch per rank, no PDL / clusters)
// ---------------------------------------------------------------------------
constexpr int kGrid = 152;  // persistent grid (GB300 exposes 152 SMs; one CTA per SM)
constexpr int kBlock = 384; // 8 consumer warps + 4 producer warps
constexpr int kConsumerWarps = 8;
constexpr int kConsumerThreads = kConsumerWarps * 32; // 256
constexpr int kProducerWarps = 4;
constexpr int kProducerThreads = kProducerWarps * 32; // 128
constexpr int kWorld = 16;
constexpr int kConsumerRegs = 216; // setmaxnreg budgets (216 * 256 + 72 * 128 = 64512 <= 65536)
constexpr int kProducerRegs = 72;

// ---------------------------------------------------------------------------
// Model geometry (Q = 1)
// ---------------------------------------------------------------------------
constexpr int kQ =
    1; // LIVE query rows per call (Q = 1: the plain, non-speculative decode row)
constexpr int kQCap =
    8; // padded token geometry = the 8 token slots of the Q = 8 form: every token-indexed
       // CTA set, counter target, record pitch, staging row, loop and arena stride keeps 8 slots;
       // slots >= kQ compute duplicates of row 0 and are NEVER published (cache rows, attn_out /
       // residual_out / xq rows and positions are read / written for tok < kQ only)
constexpr int kMmaTok =
    8; // n8 column extent of the activation B operand of mma.sync.m16n8k32 (== kQCap)
static_assert(kQ >= 1 && kQ <= kQCap && kQCap == kMmaTok,
              "the live row(s) are padded to the 8-column MMA geometry of the Q = 8 form");
constexpr int kH = 7168;    // hidden
constexpr int kG = kH / 32; // 224 MXFP8 groups per hidden row
constexpr int kD = 256;     // q / k head dim
constexpr int kV = 256;     // value dim (dense layers: value_head_dim == head_dim, no kv-share)
constexpr int kR = 64;      // rotary dims (neox pairing j <-> j + 32)
constexpr int kHeadsPerRank = 8;            // 128 heads / 16 ranks, uniform; head_base = 8 * rank
constexpr int kNH = kHeadsPerRank * kWorld; // 128 (documentation)
constexpr int kProjHeads =
    kHeadsPerRank + 2;                    // 10 projection head-slots: Q heads 0..7, K = 8, V = 9
constexpr int kKHead = kHeadsPerRank;     // 8
constexpr int kVHead = kHeadsPerRank + 1; // 9
constexpr int kAttnRows =
    kQCap * kHeadsPerRank; // 64 (tok, head) rows of the attention tile; row = tok * 8 + head
constexpr float kRmsNormEps = 1.0e-6f; // one rms_norm_eps for every norm of the layer
constexpr uint32_t kAttnLog2ScaleBits =
    0x3DB8AA3Bu; // c = RN(0.0625 * log2 e): the softmax constant (q/k/v scales = 1.0)
constexpr int kOwnerRows = kH / kWorld;       // 448 output columns owned per rank (14 MXFP8 groups)
constexpr int kOwnerGroups = kOwnerRows / 32; // 14

// ---------------------------------------------------------------------------
// Weight page format (MXFP8 -> mma.sync.m16n8k32 e4m3 A fragments, shared with the
// indexer-attention kernels)
//   page = T 16-row tiles x Gp 32-wide K groups:
//     payload [t][g][lane 32][16 B]  at (t*Gp+g)*512 + lane*16
//     scales  [t][g][pair p 0..7][4 B] = exact BF16 powers of two {s[row p], s[row p+8]}
//             at T*Gp*512 + (t*Gp+g)*32 + p*4; widening either halfword to FP32 is exact
//   element (r,k) in the page: rr=r%16, kk=k%32, lane=(rr%8)*4+(kk%16)/4, reg=(kk>=16)*2+(rr>=8),
//   byte=reg*4+kk%4
// ---------------------------------------------------------------------------
constexpr int kFragBytes = 512; // one 16x32 e4m3 tile in fragment order
constexpr int kTileScaleBytes = 32;
__host__ __device__ constexpr uint32_t page_bytes(int tiles, int groups) {
  return uint32_t(tiles) * uint32_t(groups) * (kFragBytes + kTileScaleBytes);
}
__host__ __device__ constexpr uint32_t page_scale_off(int tiles, int groups) {
  return uint32_t(tiles) * uint32_t(groups) * kFragBytes;
}
__host__ __device__ constexpr uint32_t frag_byte(int rr, int kk) { // rr in [0,16), kk in [0,32)
  return uint32_t(((rr & 7) * 4 + ((kk & 15) >> 2)) * 16 + (((kk >> 4) * 2 + (rr >> 3)) * 4) +
                  (kk & 3));
}

// Page geometries in use.
constexpr int kProjPageK = 1024;
constexpr int kProjPages = kH / kProjPageK; // 7 K-pages per 16-row tile
constexpr int kQkRowsPerPage = 16;
constexpr uint32_t kQkPageBytes =
    page_bytes(1, kProjPageK / 32); // 17408: one 16-row tile x 32 K-groups
constexpr int kProjRows =
    kHeadsPerRank * kD + kD + kV; // 2560 = wq 2048 rows + wk 256 + wv 256 (packed in this order)
constexpr int kProjTiles =
    kProjRows /
    kQkRowsPerPage; // 160 = Q 128 + K 16 + V 16 tiles; head-slot h owns tiles 16h..16h+15
constexpr int kProjCtas =
    64 + 14 * (kProjHeads - 4); // 148: head-slots 0..3 use 16 CTAs each, 4..9 use 14 each
static_assert(kProjCtas <= kGrid, "PROJ CTAs fit the grid");
constexpr int kOprojRowsPerCta = 64;              // o_proj: 16-row pages over the full local K
constexpr int kOprojCtas = kH / kOprojRowsPerCta; // 112 main CTAs (one 64-row chunk each)
constexpr int kOprojTilesPerCta = kOprojRowsPerCta / 16; // 4 pages per chunk
constexpr int kOprojK = kHeadsPerRank * kV;              // 2048 = K_r
constexpr int kOprojGroups = kOprojK / 32;               // 64
constexpr uint32_t kOprojPageBytes =
    page_bytes(1, kOprojGroups); // 34816 = one 16-row tile x 64 groups

// ---------------------------------------------------------------------------
// Shared-memory page ring: four short-path slots or five long-path slots,
// behind the PAD-DIET 44 KiB live-row scratch reservation.
// ---------------------------------------------------------------------------
constexpr int kRingSlots = 5;
constexpr uint32_t kRingSlotBytes = 0x8800; // 34816 >= every page / KV item below; multiple of 128
static_assert(2 * kQkPageBytes == kRingSlotBytes,
              "two PROJ pages (equal K slice, adjacent tiles) fill one ring slot");
static_assert(kOprojPageBytes <= kRingSlotBytes, "one o_proj page fits one ring slot (exactly)");
constexpr uint32_t kRingBytes = kRingSlots * kRingSlotBytes; // 174080
constexpr uint32_t kOpScratchBytes = 44 * 1024; // live phase scratch plus disjoint early OWNER
constexpr uint32_t kDynamicSmemBytes = kOpScratchBytes + kRingBytes; // 219136 <= 232448
constexpr uint32_t kShortDynamicSmemBytes = kOpScratchBytes + 4 * kRingSlotBytes;
static_assert(kRingSlots >= 3, "terminal OPROJ pages occupy distinct slots");
static_assert(kDynamicSmemBytes <= 232448, "dynamic smem fits sm_100/103");

// ---------------------------------------------------------------------------
// Dense ATTN geometry: kSplits CTAs, each one contiguous key range of the full history [0,
// past + kQ) for all 64 (tok, head) rows (the 56 pad rows duplicate the live row); the range is
// streamed in chunks of 64 keys = 8 panels of 8 consecutive cache rows for K8 and the same 8 panels
// for V8 in ONE ring item (16 bulk copies of 2 KiB). Panel p holds 8-key block (blk0 + p); panels
// start 16 B apart (stride 2064) so the QK B loads and the PV ldmatrix phases are bank-conflict
// free with the slot map slot(nt, n) -> panel (n + 4 (nt & 1)) & 7, row nt (attn_ops.cuh). Every
// ATTN CTA arrives on its 32-CTA split cohort each epoch (an empty range publishes dead
// statistics); each cohort's arrival target is independent of P.
// ---------------------------------------------------------------------------
constexpr int kSplits =
    148; // physical ATTN CTAs; live prefix is a past-derived whole-chunk schedule
constexpr int kAttnCtas = kSplits;
constexpr int kKvBlock = 8;  // keys per panel (one 2 KiB bulk copy of 8 consecutive cache rows)
constexpr int kKvPanels = 8; // panels per chunk per cache
constexpr int kChunkKeys = kKvBlock * kKvPanels;            // 64 keys per ring item
constexpr uint32_t kKvPanelBytes = uint32_t(kKvBlock) * kD; // 2048
constexpr uint32_t kKvPanelStride = kKvPanelBytes + 16; // 2064: consecutive panels 4 banks apart
constexpr uint32_t kKvVOff =
    uint32_t(kKvPanels) * kKvPanelStride; // 16512: the V panels follow the K panels
constexpr uint32_t kKvItemTxBytes =
    2u * kKvPanels * kKvPanelBytes; // 32768: every panel always receives 2 KiB
static_assert(kKvVOff + uint32_t(kKvPanels) * kKvPanelStride <= kRingSlotBytes,
              "K + V panels of one chunk fit one ring slot");
static_assert(kD == kV, "the K and V panels share one row pitch (256 B)");

// ---------------------------------------------------------------------------
// Records: 16 B {w0,w1,w2,epoch}, st/ld.relaxed.sys.b128 (unchanged protocol)
// ---------------------------------------------------------------------------
constexpr int kRecBytes = 16;
constexpr int kAttnRsRecElems = 6; // six BF16 values + u32 epoch per 16-byte record
constexpr int kAttnRsRecPerTok =
    (64 + kAttnRsRecElems - 1) / kAttnRsRecElems; // 11 records per (owner, c', tok)
constexpr int kAttnRsRecPitch =
    (kAttnRsRecPerTok + 3) & ~3; // 12 slots: each live-row chunk begins on a 64 B boundary
static_assert(kAttnRsRecElems == 6 && 48 % kAttnRsRecElems == 0,
              "main/helper boundary is record aligned");
// BF16 attn_out layer boundary: every (tok, 32-column group) of an owner's
// 448-column slice is published as 32 bf16 = 64 B in kAgRecPerGroup = 6 self-contained 12 B records
// (record 5 = 4 payload bytes + 8 zero pad).
constexpr int kAgRecPerGroup = 6;
constexpr int kAgRecPerTok = kOwnerGroups * kAgRecPerGroup; // 84
constexpr int kAgGroupStreamBytes = kAgRecPerGroup * 12; // 72 = 64 B bf16 group image + 8 zero pad
static_assert(kAgGroupStreamBytes >= 64, "six 12 B records carry one 64 B bf16 group");
constexpr int kAgGatherBatchBf16 = ((kWorld - 1) * kAgRecPerTok + kBlock - 1) / kBlock;
static_assert(kAgGatherBatchBf16 == 4, "bf16 all-gather batch");

// ---------------------------------------------------------------------------
// Per-rank arena (one VMM fabric allocation, mapped by every peer). Byte offsets. Regions shared
// with the indexer-attention kernels keep their offsets; the dense FP32 partial image takes the
// upper arena.
// ---------------------------------------------------------------------------
namespace arena {
constexpr size_t kCounters = 0x000000; // 64 x 128 B monotonic counters
constexpr size_t kCounterLine = 128;
constexpr size_t kEpochAttn = 0x002000; // u32[kGrid] per-CTA launch counters
constexpr size_t kSplitCohortCounters =
    0x004000; // rank-local monotonic completion cohorts, one per merge warp
constexpr size_t kOReadyHeadCounters = 0x005000; // eight rank-local monotonic Oq head counters
constexpr size_t kQ8 =
    0x020000; // e4m3 B fragments [8 K groups][8 heads][4 uint2] = 2048 B
              // QKFIN writes only live head operands; ATTN loads one uint2 per lane
constexpr size_t kQkPart =
    0x040000; // f32 [160 tile][3 slot][1 live tok][16 row] = 30720 B
              // (written by PROJ, folded by QKFIN; free inside the PROJ/QKFIN group)
constexpr size_t kAttnStats =
    0xC20000; // f32 [8 live heads][kSplits][2], head-major merge statistics
constexpr size_t kOPayload =
    0x1D0000; // [64 group][4 records][16 B]: two E4M3 words, exact FP32 scale, epoch
constexpr size_t kOScales =
    0x1D4000; // reserved; scales travel in the Oq records
constexpr size_t kXqAttn =
    0x1E0000; // [224 group][4 records][16 B]: two E4M3 words, exact scale, epoch
constexpr size_t kXqAttnScales = 0x1EE000; // reserved; direct Xq records carry scales
constexpr size_t kInbox1 =
    0x200000; // [2 parity][16 src][7 c'][1 live tok][12 slots] x 16 B = 43008; 11 live records
constexpr size_t kInbox2 = 0x250000; // [2 parity][16 owner][1 live tok][84 rec] x 16 B = 43008
constexpr size_t kDensePart =
    0x2D0000; // f32 [kSplits][64 row][256] FP32 split partials O_s, ends 0xC10000
constexpr size_t kArenaBytes = 0x1000000; // 16 MiB (VMM rounds to granularity)

static_assert(kEpochAttn + size_t(kGrid) * sizeof(uint32_t) <= kSplitCohortCounters,
              "split counters follow CTA epochs");
static_assert(kSplitCohortCounters + size_t(kConsumerWarps) * kCounterLine <= kOReadyHeadCounters,
              "split counters precede Oq counters");
static_assert(kOReadyHeadCounters + size_t(kHeadsPerRank) * kCounterLine <= kQ8,
              "Oq counters fit unused arena bytes");
static_assert(kQ8 + size_t(kHeadsPerRank) * kD <= kQkPart, "compact Q8 image fits");
static_assert(kQkPart + size_t(kProjTiles) * 3 * kQ * 16 * 4 <= kOPayload,
              "live PROJ tile partials fit");
static_assert(kOPayload + size_t(kOprojGroups) * kQ * 32 <= kOScales, "live O payload fits");
static_assert(kOPayload + size_t(kOprojGroups) * 4 * kRecBytes <= kOScales,
              "tagged Oq records fit their reserved arena range");
static_assert(kOScales + size_t(kOprojGroups) * kQ <= kXqAttn, "reserved O scales fit");
static_assert(kXqAttn + size_t(kQCap) * kH <= kXqAttnScales &&
                  kXqAttnScales + size_t(kG) * kMmaTok <= kInbox1,
              "xq fits");
static_assert(kXqAttn + size_t(kG) * 4 * kRecBytes <= kXqAttnScales,
              "tagged Xq records fit reserved arena range");
static_assert(kInbox1 + size_t(2) * 16 * 7 * kQ * kAttnRsRecPitch * 16 <= kInbox2,
              "live inbox1 fits");
static_assert(kInbox2 + size_t(2) * 16 * kQ * kAgRecPerTok * 16 <= kDensePart, "live inbox2 fits");
static_assert(kDensePart + size_t(kSplits) * kAttnRows * kV * 4 <= kAttnStats,
              "FP32 split partial image fits before stats");
static_assert(kAttnStats + size_t(kSplits) * kAttnRows * 2 * 4 <= kArenaBytes,
              "split statistics fit the arena");

// Record addressing packs only live rows. Every publisher and reader uses
// these helpers; the independent epoch parity planes remain disjoint.
__host__ __device__ constexpr size_t inbox1_off(uint32_t epoch, int src, int cprime, int tok,
                                                int rec) {
  return kInbox1 +
         ((((size_t(epoch & 1u) * 16 + src) * 7 + cprime) * kQ + tok) * kAttnRsRecPitch + rec) * 16;
}
__host__ __device__ constexpr size_t inbox2_off(uint32_t epoch, int owner, int tok, int rec) {
  return kInbox2 + (((size_t(epoch & 1u) * 16 + owner) * kQ + tok) * kAgRecPerTok + rec) * 16;
}
// FP32 split partials and statistics: pack the eight live head rows per split.
// The reserved arena regions and every public layout stay unchanged.
constexpr int kDenseLiveRows = kQ * kHeadsPerRank;
__host__ __device__ constexpr size_t part_off(int split, int row) { // 256 floats per (split, row)
  return kDensePart + (size_t(split) * kDenseLiveRows + row) * kV * 4;
}
// Live register-MMA partials: [head][32-dim group][split][8 lanes][float4].
// A vector holds dimensions g, g+8, g+16, g+24 of its group. This is a
// permutation of the same FP32 image; four adjacent splits form a 512-B span.
__host__ __device__ constexpr size_t part_group_off(int split, int row, int group) {
  return kDensePart + ((size_t(row) * (kV / 32) + group) * kSplits + split) * 32 * 4;
}
__host__ __device__ constexpr size_t stats_off(int split, int row) { // (m_s, l_s)
  // Adjacent COMBINE lanes read adjacent splits of the same live head.
  return kAttnStats + (size_t(row) * kSplits + split) * 8;
}
} // namespace arena

// Counter ids (u32 index of the 128 B line inside arena::kCounters). Every epoch adds exactly the
// listed arrivals.
enum CounterId : int {
  kCntHead = 0, // [10] per head-slot PROJ completion: slots 0..3: 16 arrivals, 4..9: 14 arrivals
  kCntQkReady = 17, // 10 arrivals (8 Q heads + K + V): Q8 image and cache rows [P, P+8) published
  kCntSplit =
      18, // reserved; split-cohort counters publish attention completion
  kCntOReady = 26,  // reserved; per-head counters publish the eight live Oq groups
  kCntXqReady = 28, // 64 arrivals: the sliced NORM CTAs published xq (sliced NORM topology)
  kCntCount = 64,
};

// ---------------------------------------------------------------------------
// Kernel arguments (host arity 26 = 21 inputs + state + 4 outputs; dense_main.cpp)
// ---------------------------------------------------------------------------
struct DenseArgs {
  int rank;
  int past; // P (public axis): the value form (graph-captured scalar) or, in the device form, the
            // upper bound past_max (host range check only; the body is selected on the device)
  const int32_t
      *past_dev; // device form: nullptr = use `past`; else P = *past_dev, read at kernel entry
  uint8_t *peers[kWorld]; // arena bases (peers[rank] == local)
  // dynamic tensors
  const __nv_bfloat16 *x;           // [kQ][7168] (kQ = 1)
  const __nv_bfloat16 *residual;    // [kQ][7168]
  const __nv_bfloat16 *input_gamma; // [7168]
  const __nv_bfloat16 *q_gamma;     // [256]
  const __nv_bfloat16 *k_gamma;     // [256]
  const int64_t *positions;         // [kQ]
  const float *rope;                // [rows][64] = [cos(32) | sin(32)]
  uint8_t *k_cache; // e4m3 [CAP][256]: rows [P, P+kQ) written by the K head of QKFIN (pad rows: no
                    // store)
  uint8_t *v_cache; // e4m3 [CAP][256]: rows [P, P+kQ) written by the V head of QKFIN (pad rows: no
                    // store)
  // prepared (setup-owned) weight pages
  const uint8_t
      *qk_pages; // [160 tiles][7 pages][17408 B]: tiles 0..127 wq, 128..143 wk, 144..159 wv
  const uint8_t *wo_pages; // [448 tiles][34816 B]: tile 4 c + i = output rows 64 c + 16 i .. + 16,
                           // full K_r = 2048
  // public outputs
  __nv_bfloat16 *attn_out; // [kQ][7168] = B(sum_{r=0..15} FP32(Tb_r)), byte-identical on every rank
  __nv_bfloat16 *residual_out; // [kQ][7168] = B(RN(FP32(x) + FP32(residual))), bit-exact
  uint8_t *xq_out;        // [kQ][7168] E4M3 payload of xq = Qmx(Norm(z)) (public copy of row 0 of
                          // arena::kXqAttn)
  uint8_t *xq_scales_out; // [kQ][224] UE8M0 scale bytes of xq, token-major
};

// Attention body selection, one rule for the host launch helper (value form) and the device-select
// image (device form): a history whose 64-key chunks exceed the short body's ring capacity (kSplits
// * kRingSlots = 592 chunks, i.e. past >= 37888 at kQ = 1) runs the two-item (128-key tile) form of
// the attention body, a shorter one the one-item form.
__host__ __device__ constexpr bool dense_uses_tc_body(int64_t past) {
  return (past + kQ + kChunkKeys - 1) / kChunkKeys > int64_t(kSplits) * 4;
}

#ifdef __CUDACC__
// Device-readable `past`: the device form reads P from the int32 word a preceding kernel wrote
// (stream-ordered before this launch) so one captured graph serves every history length; the value
// form keeps the by-value argument. Every `past` reader uses this accessor.
__device__ __forceinline__ int past_of(const DenseArgs &a) {
  return a.past_dev != nullptr ? *a.past_dev : a.past;
}
#endif

} // namespace m3
