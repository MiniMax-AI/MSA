// M4 sparse-attention decode layer on 16x GB300: shared host/device ABI of the rank-0 indexer
// and the rank-1..15 attention persistent kernels (launch geometry, model geometry, weight page
// format, the per-rank arena layout shared with the MoE kernel, counters and kernel arguments).
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace m3 {

// ---------------------------------------------------------------------------
// Launch geometry (identical for all three kernels)
// ---------------------------------------------------------------------------
constexpr int kGrid = 152;  // persistent grid == ABI (GB300 exposes 152 SMs; one CTA per SM)
constexpr int kBlock = 384; // 8 consumer warps + 4 producer warps
constexpr int kConsumerWarps = 8;
constexpr int kConsumerThreads = kConsumerWarps * 32; // 256
constexpr int kProducerWarps = 4;
constexpr int kProducerThreads = kProducerWarps * 32; // 128
constexpr int kWorld = 16;
constexpr int kConsumerRegs = 216; // setmaxnreg budgets (216/72)
constexpr int kProducerRegs = 72;

// ---------------------------------------------------------------------------
// Model geometry
// ---------------------------------------------------------------------------
constexpr int kQ = 8;       // tokens per step
constexpr int kH = 7168;    // hidden
constexpr int kG = kH / 32; // 224 MXFP8 groups per hidden row
constexpr int kD = 256;     // attention q/k dim
constexpr int kV = 192;     // value dim = D - RoPE
constexpr int kR = 64;      // rotary dims
constexpr int kBlockTokens = 16;
constexpr int kTopK = 128; // selected blocks per query
// Fixed numerics shared by host and kernels.
constexpr float kRmsNormEps =
    1.0e-6f; // one rms_norm_eps for every norm of the layer (model config value 1e-6); the
             // host passes it in MegaArgs::idx_q_eps / idx_k_eps
// RN(F32(128^-0.5) * F32(log2(e))) for the FP16 index scores.
constexpr uint32_t kIdxScoreScaleBits = 0x3E0293EEu;
constexpr uint32_t kAttnLog2ScaleBits =
    0x3DB8AA3Bu; // c = RN(0.0625 * log2 e) = __fmul_rn(1/16, 1.4426950408889634f)
                 // (exact power-of-two scaling of the FP32 log2 e): the ATTN softmax
                 // constant; q_scale/k_scale are fixed at 1.0 and do not enter
// Inline SCORE/TOPK storage covers the latency-critical context range.  Setup allocates a
// workload-sized private score image beyond the fixed arena when the public cache capacity needs
// more rows.
constexpr int kIdxInlineScoreBlocks = 16384;
constexpr int kMaxHeads = 9; // rank 1..8: 9 heads, rank 9..15: 8 heads
constexpr int kIdxHeads = 16;
constexpr int kIdxDim = 128;
// Compact index cache: every 16-token block is stored as kIdxCentroids softmax_pool centroid rows
// (one per window of kIdxCentroidTokens consecutive tokens); the raw rotated index-K rows of the
// most recent 32 positions live in a ring.
constexpr int kIdxCentroids = 4;
constexpr int kIdxCentroidTokens = kBlockTokens / kIdxCentroids; // 4
constexpr int kIdxRingSlots32 = 32;
static_assert(kIdxCentroids * kIdxCentroidTokens == kBlockTokens,
              "centroid windows tile the block");
__host__ __device__ constexpr int
idx_compact_blocks(int64_t cache_capacity) { // NBC = ceil(CAP / 16)
  return int((cache_capacity + kBlockTokens - 1) / kBlockTokens);
}
constexpr int kIdxRows = kIdxHeads * kIdxDim + kIdxDim; // 2176 = idx_wq 2048 + idx_wk 128
constexpr int kExperts = 384;
constexpr int kExpertSlots = 385; // + shared at index 384
constexpr int kTopExperts = 4;
constexpr int kLocalF = 320;                  // 5120 / 16
constexpr int kLocalFGroups = kLocalF / 32;   // 10
constexpr int kGateUpRows = 2 * kLocalF;      // 640
constexpr int kOwnerRows = kH / kWorld;       // 448 output rows owned per rank (14 MXFP8 groups)
constexpr int kOwnerGroups = kOwnerRows / 32; // 14

// MoE activation: BF16 [5 selection slots][8 tokens][320], followed by exact Qmx.
// Each compact Qmx row carries 320 payload bytes, ten UE8M0 scales and six pad bytes.
// Each token's Down CTAs stage these five rows independently of their weight stream.
constexpr int kMoeActQRowStride = kLocalF + 16;           // 336, copy-aligned
constexpr int kMoeActQScaleOff = kLocalF;                 // row-local scale bytes
constexpr int kMoeActQSlotBytes = kQ * kMoeActQRowStride; // 2688 per selection slot
constexpr int kMoeQStampBase =
    kGrid; // kGrid: base of the token-local NORM stamps (norm_token_stamp)
constexpr int kMoeQAllStamp =
    kMoeQStampBase + (kTopExperts + 1) * kQ * kLocalFGroups; // reserved; no global wait
constexpr int kMoeStampCount = 576; // GU + 400 Qmx-group stamps, reset-aligned
static_assert(kMoeQAllStamp <= kMoeStampCount,
              "MoE stamp indices fit (kGrid + 400 <= kMoeStampCount)");

__host__ __device__ constexpr int heads_of_rank(int rank) {
  return (rank >= 1 && rank <= 8) ? 9 : 8;
}
__host__ __device__ constexpr int head_base_of_rank(int rank) {
  return rank <= 8 ? (rank - 1) * 9 : 72 + (rank - 9) * 8;
}

// ---------------------------------------------------------------------------
// Weight page format (MXFP8 -> mma.sync.m16n8k32 e4m3 A fragments)
//   page = T 16-row tiles x Gp 32-wide K groups:
//     payload [t][g][lane 32][16 B]  at (t*Gp+g)*512 + lane*16
//     scales  [t][g][pair p 0..7][2 B] = {s[row p], s[row p+8]} at T*Gp*512 + (t*Gp+g)*16 + p*2
//   element (r,k) in the page: rr=r%16, kk=k%32, lane=(rr%8)*4+(kk%16)/4, reg=(kk>=16)*2+(rr>=8),
//   byte=reg*4+kk%4
// ---------------------------------------------------------------------------
constexpr int kFragBytes = 512; // one 16x32 e4m3 tile in fragment order
constexpr int kTileScaleBytes = 16;
constexpr int kTileScaleBytesBf = 32; // GU and Wo exact power-of-two encoding
__host__ __device__ constexpr uint32_t page_bytes(int tiles, int groups) {
  return uint32_t(tiles) * uint32_t(groups) * (kFragBytes + kTileScaleBytes);
}
__host__ __device__ constexpr uint32_t page_bytes_bf(int tiles, int groups) {
  return uint32_t(tiles) * uint32_t(groups) * (kFragBytes + kTileScaleBytesBf);
}
__host__ __device__ constexpr uint32_t page_scale_off(int tiles, int groups) {
  return uint32_t(tiles) * uint32_t(groups) * kFragBytes;
}
__host__ __device__ constexpr uint32_t frag_byte(int rr, int kk) { // rr in [0,16), kk in [0,32)
  return uint32_t(((rr & 7) * 4 + ((kk & 15) >> 2)) * 16 + (((kk >> 4) * 2 + (rr >> 3)) * 4) +
                  (kk & 3));
}

// Page geometries in use.
constexpr int kProjRowsPerCta = 32; // shared GEMV page geometry
constexpr int kProjPageK = 1024;
constexpr int kProjPages = kH / kProjPageK;                         // 7
constexpr uint32_t kProjPageBytes = page_bytes(2, kProjPageK / 32); // 33792 = 0x8400
// Indexer PROJ: seven 16-row x 1024-K pages per CTA, one page per private eight-slot ring item.
constexpr int kIdxProjRowsPerCta = 16;
constexpr uint32_t kIdxProjPageBytes = page_bytes(1, kProjPageK / 32); // 16896
constexpr int kIdxProjCtas = kIdxRows / kIdxProjRowsPerCta;            // 136
// Attention QK projection pages: one 16-row tile x 32 K-groups per page,
// page p = tile * kProjPages + kslice.
constexpr int kQkRowsPerPage = 16;
constexpr uint32_t kQkPageBytes = page_bytes(1, kProjPageK / 32); // 16896
constexpr int kOprojRowsPerCta = 64;                     // 16-row pages over the full local K
constexpr int kOprojCtas = kH / kOprojRowsPerCta;        // 112
constexpr int kOprojTilesPerCta = kOprojRowsPerCta / 16; // 4 pages
__host__ __device__ constexpr int oproj_k(int heads) { return heads * kV; }           // 1728 / 1536
__host__ __device__ constexpr int oproj_groups(int heads) { return heads * kV / 32; } // 54 / 48
__host__ __device__ constexpr uint32_t oproj_page_bytes(int heads) {
  return page_bytes_bf(1, oproj_groups(heads));
}
constexpr int kGuPageK = 1792;          // 16 rows (8 gate + 8 up) x 1792 K
constexpr int kGuPages = kH / kGuPageK; // 4
constexpr uint32_t kGuPageBytes =
    page_bytes_bf(1, kGuPageK / 32);           // 30464; packer mode 2, exact BF16 scale bits
constexpr int kGuTilesPerExpert = kLocalF / 8; // 40 (8 channels per tile)
constexpr int kDownRowsPerPage = 64;           // DOWN weight page: 64 rows x 320 K
constexpr int kDownWeightPages =
    kH / kDownRowsPerPage; // 112 pages/expert; independent of CTA placement
constexpr int kDownPagesPerSlice =
    kOwnerRows / kDownRowsPerPage; // seven pages per 448-column output slice
constexpr uint32_t kDownPageBytes = page_bytes(4, kLocalFGroups); // 21120
static_assert(kOwnerRows % kDownRowsPerPage == 0, "Down pages partition each output-owner slice");
constexpr int kRouterTileExperts = 16; // BF16 HMMA, 16 experts x 896 K per page
constexpr int kRouterPageK = 896;
constexpr int kRouterSplits = 4;                            // K split 1792 each = 2 pages
constexpr int kRouterTiles = kExperts / kRouterTileExperts; // 24
constexpr int kRouterCtas = kRouterTiles * kRouterSplits;   // 96
constexpr uint32_t kRouterPageBytes = kRouterTileExperts * kRouterPageK * 2; // 28672

// ---------------------------------------------------------------------------
// Shared-memory page ring
// ---------------------------------------------------------------------------
constexpr int kRingSlots = 4;
constexpr uint32_t kRingSlotBytes = 0x8400; // 33792 >= every page above; multiple of 128
static_assert(2 * kQkPageBytes == kRingSlotBytes, "two attention QK pages fill one ring slot");
constexpr uint32_t kRingBytes = kRingSlots * kRingSlotBytes; // 135168
constexpr uint32_t kOpScratchBytes =
    92 * 1024; // per-kernel op scratch + SCORE coarse-hist carve-out
constexpr uint32_t kDynamicSmemBytes = kOpScratchBytes + kRingBytes; // 229376 <= 232448
static_assert(kProjPageBytes <= kRingSlotBytes && kGuPageBytes <= kRingSlotBytes &&
                  kDownPageBytes <= kRingSlotBytes && kRouterPageBytes <= kRingSlotBytes &&
                  oproj_page_bytes(9) <= kRingSlotBytes,
              "every page fits one ring slot");
static_assert(kDynamicSmemBytes <= 232448, "dynamic smem fits sm_100/103");

// ---------------------------------------------------------------------------
// Records: 16 B {w0,w1,w2,epoch}, st/ld.relaxed.sys.b128
// ---------------------------------------------------------------------------
constexpr int kRecBytes = 16;
constexpr int kRsRecPerTok = 22;   // MoE FP32 reduce-scatter records per (64-row page, tok, slot)
constexpr int kAttnRsRecElems = 6; // six BF16 values + u32 epoch per 16-byte record
constexpr int kAttnRsRecPerTok = (64 + kAttnRsRecElems - 1) / kAttnRsRecElems; // 11 records
static_assert(kAttnRsRecElems == 6 && 48 % kAttnRsRecElems == 0,
              "main/helper boundary is record aligned");
// ---- attention/boundary ----
// BF16 attn_out layer boundary. Every (tok, 32-column group) of an owner's
// 448-column slice is published as 32 bf16 = 64 B in kAgRecPerGroup = 6 self-contained 12 B
// records: record p carries bytes [12p, 12p+12) of the 72 B group stream (64 B bf16 payload,
// little-endian element order, ++ 8 zero pad bytes; record 5 = 4 payload bytes + 8 pad). 14 groups
// -> kAgRecPerTok = 84 records per (owner, tok); kInbox2 (at 0x250000) is sized for it
// (static_assert below). The attention and indexer kernels publish only this BF16 stream: no MXFP8
// attn_payload / attn_scales records exist in the arena, every rank's GATHER completes the public
// attn_out tensor, and the MoE kernel of the same layer reads attn_out / residual_out from the
// public tensors after the attention kernel has completed.
constexpr int kAgRecPerGroup = 6;
constexpr int kAgRecPerTok = kOwnerGroups * kAgRecPerGroup; // 84
constexpr int kAgGroupStreamBytes = kAgRecPerGroup * 12; // 72 = 64 B bf16 group image + 8 zero pad
static_assert(kAgGroupStreamBytes >= 64, "six 12 B records carry one 64 B bf16 group");
constexpr int kAgRecPerGroupBf16 = kAgRecPerGroup; // aliases of the record counts above
constexpr int kAgRecPerTokBf16 = kAgRecPerTok;
// gather_token polling batch: kBlock participants, 1260/384 -> 4 (m3_collective.cuh static_asserts
// kBatch <= 5).
constexpr int kAgGatherBatchBf16 = ((kWorld - 1) * kAgRecPerTok + kBlock - 1) / kBlock;
static_assert(kAgGatherBatchBf16 == 4, "bf16 all-gather batch");
// Arena semantics of the attention partials (offsets in arena:: below): arena::kAttnPart holds the
// BF16 [8 tok][16 split][16 heads][192] normalized slice outputs out_s = B(O_s / l_s) (0.75 MiB of
// the 1.5 MiB region; the kQkPart / kActQ aliases are unaffected); arena::kAttnStats holds f32
// [8][16][16][2] = (lse_s = m_s + log2 l_s in the log2 domain, l_s); a dead slice has (lse_s, l_s)
// = (-inf, 0) and out_s = 0.
// ---- end attention/boundary ----
constexpr int kMoeAgRecPerTok = 75;     // MoE hidden all-gather: 448 bf16 = 896 B -> 75 x 12 B
// Short-row wire. C < kLLSplitMinBlocks == 4096, so every selected block id fits
// losslessly in u16; one atomic B128 record carries four ids in w0/w1 and publishes them with the
// epoch in w3.
constexpr int kLL4RecPerTok = kTopK / 4; // 32 records {{id0,id1},{id2,id3},0,epoch}
// Long rows (C >= kLLSplitMinBlocks) use 128 single-id records so the four TopK quarters can
// publish their disjoint stable-compaction slot ranges independently; short rows use the
// packed-four overlay above.
constexpr int kLLSplitMinBlocks = 4096;

// ---------------------------------------------------------------------------
// Per-rank arena (one VMM fabric allocation, mapped by every peer). Byte offsets.
// ---------------------------------------------------------------------------
namespace arena {
constexpr size_t kCounters = 0x000000; // 64 x 128 B monotonic counters
constexpr size_t kCounterLine = 128;
constexpr size_t kEpochAttn =
    0x002000; // u32[kGrid] per-CTA launch counters, attention/indexer kernel
constexpr size_t kEpochMoe = 0x002400; // u32[kGrid], MoE kernel
constexpr size_t kStamps = 0x002800;   // u32[kMoeStampCount]: GU CTAs, per-selection Qmx groups
static_assert(kEpochAttn + size_t(kGrid) * 4 <= kEpochMoe &&
                  kEpochMoe + size_t(kGrid) * 4 <= kStamps,
              "per-CTA epoch counters fit");
constexpr size_t kQkProj = 0x010000;  // bf16 [8][2560] (indexer: [8][2176])
constexpr size_t kQkSumsq = 0x01A000; // f32 [80 cta][8 tok] (indexer: [68][8])
constexpr size_t kQ8 =
    0x020000; // attention: e4m3 A-fragment order [8 tok][16 heads pad][256]; indexer: the NVFP4
              // scorer A image of the 128 (token, head) index-Q rows (idx_ops.cuh kQImgBytes)
constexpr size_t kLLInbox =
    0x030000; // [8 tok][64 rec] x 16 B = 8 KiB (attention ranks; rank0 pushes here)
              // short rows overlay [8 tok][32 packed4 rec] in the first 4 KiB
constexpr size_t kAttnPart = 0x040000; // f32 [8 tok][16 split][16 heads][192] = 1.5 MiB
// PROJ FP32 tile partials, alias of the head of kAttnPart: f32 [160 tile][3 slot][8 tok][16 row]
// = 240 KiB. Written by PROJ (proj_ctas(H) CTAs), read by QKFIN, dead before ATTN starts writing
// its own partials here (ATTN waits kCntQkReady, which QKFIN arrives only after every partial
// read). Free inside the PROJ/QKFIN group (not an interface).
constexpr size_t kQkPart = kAttnPart;
constexpr size_t kActQ = kAttnPart;     // MoE-only Qmx activation; Attention is finished
constexpr size_t kAttnStats = 0x1C0000; // f32 [8][16][16][2] (max, sum)
constexpr size_t kOPayload = 0x1D0000;  // e4m3 [8][1728]
constexpr size_t kOScales = 0x1D4000;   // exact BF16 bits [54][8]
constexpr size_t kXqAttn =
    0x1E0000; // e4m3 [8][7168] normalized+quantized input (64 CTAs; indexer NORM: 8 CTAs)
constexpr size_t kXqAttnScales =
    0x1EE000; // u8 [224 group][8 tok] (transposed for the B-operand scale loads)
constexpr size_t kInbox1 =
    0x200000; // [2 parity][16 src][7 c'][8 tok][11 rec] x 16 B = 315392 -> ends 0x24D000
constexpr size_t kInbox2 =
    0x250000; // [2 parity][16 owner][8 tok][kAgRecPerTok rec] x 16 B: bf16 attn_out records
              // (84 per (owner, tok)) = 0x54000 B, ends 0x2A4000 <= kRouterPart.
              // All users address it through inbox2_off.
constexpr size_t kRouterPart = 0x2D0000; // f32 [4 split][8 tok][384]
constexpr size_t kNormBf = 0x2E0000;     // bf16 [8][7168]  (MoE normalized activation)
constexpr size_t kXq = 0x300000;         // e4m3 [8][7168]
constexpr size_t kXqScales = 0x30E000;   // u8 [8][224]
constexpr size_t kAct = 0x310000;        // bf16 [5 selection slots][8 tok][320]
constexpr size_t kMoeInbox1 = 0x340000; // [2][16 src][7 c'][8 tok][5 slot][22 rec] x 16 B = 3153920
constexpr size_t kMoeInbox2 = 0x650000; // [2][16 owner][8 tok][75 rec] x 16 B = 307200
constexpr size_t kIdxTopkWs =
    0x6E0000; // 8 x 64 KiB radix workspace (+ SCORE coarse hist / TopK quarter records)
constexpr size_t kIdxIds = 0x760000;     // i32 [8][128]
constexpr size_t kIdxLengths = 0x761000; // i32 [8]
constexpr size_t kLLInbox2 =
    0x770000; // [8 tok][128 rec] x 16 B single-id long-row records (0x4000 B; below
              // the score-order keys that occupy the top of the arena)
constexpr size_t kIdxFineHist =
    0x780000; // u32 [8 tok][65536 key bins]: SCORE-built exact-key candidate counts
constexpr size_t kIdxScores = 0x980000;  // u32 [8][kIdxInlineScoreBlocks]: lossless order keys of
                                         // the FP16 block scores (512 KiB, ends exactly at
                                         // kArenaBytes) (0x6A0000..0x6E0000 is free).
constexpr size_t kArenaBytes = 0xA00000; // 10 MiB (VMM rounds to granularity)

static_assert(kInbox1 + size_t(2) * 16 * 7 * 8 * kAttnRsRecPerTok * 16 <= kInbox2, "inbox1 fits");
static_assert(kInbox2 + size_t(2) * 16 * 8 * kAgRecPerTok * 16 <= kRouterPart,
              "inbox2 (bf16 84-record format) fits");
static_assert(kMoeInbox1 + size_t(2) * 16 * 7 * 8 * 5 * kRsRecPerTok * 16 <= kMoeInbox2,
              "moe inbox1 fits");
static_assert(kMoeInbox2 + size_t(2) * 16 * 8 * kMoeAgRecPerTok * 16 <= kIdxTopkWs,
              "moe inbox2 fits");
static_assert(kAttnPart + size_t(8) * 16 * 16 * 192 * 4 <= kAttnStats, "partials fit");
static_assert(kStamps + size_t(kMoeStampCount) * 4 <= kQkProj, "MoE stamps fit");
static_assert(kActQ + size_t(kTopExperts + 1) * kMoeActQSlotBytes <= kAttnStats,
              "Qmx act fits dead attention partials");
static_assert(kIdxTopkWs + size_t(8) * 65536 <= kIdxIds && kIdxIds + 8 * 128 * 4 <= kIdxLengths &&
                  kIdxLengths + 64 <= kLLInbox2 &&
                  kLLInbox2 + size_t(kQ) * kTopK * 16 <= kIdxFineHist &&
                  kIdxFineHist + size_t(8) * 65536 * 4 <= kIdxScores &&
                  kIdxScores + size_t(kQ) * kIdxInlineScoreBlocks * sizeof(uint32_t) <= kArenaBytes,
              "arena fits (score keys)");

// record addressing
__host__ __device__ constexpr size_t inbox1_off(uint32_t epoch, int src, int cprime, int tok,
                                                int rec) {
  return kInbox1 +
         ((((size_t(epoch & 1u) * 16 + src) * 7 + cprime) * 8 + tok) * kAttnRsRecPerTok + rec) * 16;
}
__host__ __device__ constexpr size_t inbox2_off(uint32_t epoch, int owner, int tok, int rec) {
  return kInbox2 + (((size_t(epoch & 1u) * 16 + owner) * 8 + tok) * kAgRecPerTok + rec) * 16;
}
__host__ __device__ constexpr size_t moe_inbox1_off(uint32_t epoch, int src, int cprime, int tok,
                                                    int slot, int rec) {
  return kMoeInbox1 +
         (((((size_t(epoch & 1u) * 16 + src) * 7 + cprime) * 8 + tok) * 5 + slot) * kRsRecPerTok +
          rec) *
             16;
}
__host__ __device__ constexpr size_t moe_inbox2_off(uint32_t epoch, int owner, int tok, int rec) {
  return kMoeInbox2 + (((size_t(epoch & 1u) * 16 + owner) * 8 + tok) * kMoeAgRecPerTok + rec) * 16;
}
__host__ __device__ constexpr size_t ll4_off(int tok, int rec) {
  return kLLInbox + (size_t(tok) * kLL4RecPerTok + rec) * 16;
}
__host__ __device__ constexpr size_t ll2_off(int tok, int rec) {
  return kLLInbox2 + (size_t(tok) * kTopK + rec) * 16;
}
} // namespace arena

// Counter ids (u32 index of the 128 B line inside arena::kCounters)
enum CounterId : int {
  // attention / indexer kernel
  kCntHead =
      0, // [17] per-head projection completion (attention: heads 0..3: 16, others: 14; indexer: 8)
  kCntQkReady = 17,   // attention: heads+1 arrivals; indexer: 17 arrivals
  kCntSplit = 18,     // [8] per-token attention split completion (16 arrivals)
  kCntOReady = 26,    // combine done: 8*heads arrivals
  kCntScoreDone = 27, // indexer: kGrid arrivals (every CTA once after its tiles)
  kCntXqReady =
      28, // attention/indexer: 64 sliced NORM CTAs published xq (one topology on both kernels)
  kCntTopkQ =
      34, // [8] indexer: per-token TopK quarter arrivals (kTopkSplit per epoch; long rows only)
  kCntKReady = 42, // indexer: the K head (h == 16) stored the 8 raw ring rows and, when the call
                   // completes a 16-token block, that block's compact centroid rows (1 arrival;
                   // SCORE tiles that read the completed block wait on it)
  kCntHistReady =
      43, // indexer: 128 producer CTAs finished the current epoch's coarse/exact histogram clear
  kCntTopkRefine = 44, // [8] indexer: monotonic four-quarter arrivals for radix refinement passes
  // MoE kernel
  kCntNorm = 32,   // 8 arrivals (norm CTAs)
  kCntRouter = 33, // 96 arrivals
  kCntCount = 64,
};

// ---------------------------------------------------------------------------
// Kernel arguments
// ---------------------------------------------------------------------------
struct MegaArgs { // rank-0 indexer and rank-1..15 attention (superset)
  int rank;
  int heads; // 9 or 8 (attention ranks), 16 on rank 0 (index heads)
  int past; // P (public axis): value form = graph-captured scalar; device form = the upper
            // bound past_max for the image selection (host-checked)
  const int32_t *past_dev; // device form: nullptr = use `past`; else P = *past_dev at kernel entry
  uint8_t *peers[kWorld];  // arena bases (peers[rank] == local)
  // per-call scalars. The layer fixes q_scale / k_scale / idx_q_scale / idx_k_scale to 1.0, so
  // the kernels take no scale arguments (the attention E4M3 encoders apply no scale, the NVFP4
  // index rows carry their group-16 scales with global scale 1, the softmax constant is
  // softmax_scale * log2 e = kAttnLog2ScaleBits). idx_score_scale must be bit-equal to
  // kIdxScoreScaleBits and idx_q_eps == idx_k_eps == kRmsNormEps (host-checked).
  float softmax_scale; // 1/16 (D^-0.5, D = 256), host constant
  float idx_score_scale, idx_q_eps, idx_k_eps;
  int idx_force_begin, idx_force_end;
  uint64_t idx_scores_off; // score image (arena::kIdxScores, or a private image past kArenaBytes
                           // selected from setup CAP metadata); lossless u32 order keys of the FP32
                           // block scores
  int idx_score_stride; // blocks per token row; a multiple of eight for rounded bulk copies
  // dynamic tensors
  const __nv_bfloat16 *x;           // [8][7168]
  const __nv_bfloat16 *residual;    // [8][7168]
  const __nv_bfloat16 *input_gamma; // [7168]
  const __nv_bfloat16 *q_gamma;     // [256]   (rank0: idx_q_gamma [128])
  const __nv_bfloat16 *k_gamma;     // [256]   (rank0: idx_k_gamma [128])
  const int64_t *positions;         // [8]
  const float *rope;                // [32][64]
  uint8_t *cache;                   // attention: e4m3 [CAP][256]; rank0: unused
  // rank0 compact index cache: block b (16 tokens) holds kIdxCentroids centroid rows at flat rows
  // [4b, 4b+4); a row is the KV4 image (64 packed E2M1 bytes + 8 UE4M3 group16 scale bytes) of one
  // softmax_pool centroid over 4 consecutive tokens. The call that completes block b* = past / 16
  // (past mod 16 >= 8 at kQ = 8) writes rows (b*, 0..3); every other byte is untouched.
  uint8_t *idx_cache;        // rank0: u8 [NBC][4][64] packed E2M1 centroid rows
  uint8_t *idx_cache_scales; // rank0: u8 [NBC][4][8] UE4M3 group16 scale bytes in [0x00, 0x7E]
  __nv_bfloat16 *idx_tail;   // rank0: bf16 [32][128] raw rotated index-K ring; slots (past + t) mod
                             // 32, t < 8, are written
  const __nv_bfloat16
      *idx_compress_query; // rank0: bf16 [128] softmax_pool query u (plan-time static)
  const __nv_bfloat16
      *x_idx; // [8][7168] indexer input carrier; read as data only when idx_lookahead != 0 (rank0)
  int idx_lookahead; // plan-time constant: 1 = the index projections consume Qmx(Norm(FP32(x_idx),
                     // input_gamma)), 0 = they consume the shared image Qmx(Norm(x + residual)) of
                     // the attention path
  // prepared (setup-owned) weight pages
  const uint8_t *qk_pages; // attention: [80|72 cta][7 pages][0x8400]; rank0: [68 cta][7][0x8400]
  const uint8_t *wo_pages; // attention: [448 tiles][oproj_page_bytes]
  // public outputs (attn_out, residual_out and the optional xq,
  // xq_scales, written in place by the kernels; the host passes nullptr for xq / xq_scales when
  // they are not requested)
  __nv_bfloat16 *attn_out; // [8][7168] BF16 layer boundary = B(sum_{r=0..15} FP32(Tb_r)),
                           // byte-identical on every rank (OWNER writes its 448-column slice,
                           // GATHER copies the 15 remote slices); the only cross-rank attention
                           // output (no MXFP8 attn_payload / attn_scales pair)
  __nv_bfloat16
      *attn_residual_out; // [8][7168] residual_out = B(RN(FP32(x) + FP32(residual))), bit-exact
  uint8_t *xq_out; // [8][7168] E4M3 payload of xq = Qmx(Norm(z)), the projection operand every rank
                   // forms in NORM (same math on all 16 ranks); public copy of arena::kXqAttn
                   // written by the NORM CTAs alongside the arena publish (the public xq lets a
                   // checker re-derive the K8 / KV4 inputs of every rank). nullptr = not exposed.
  uint8_t *xq_scales_out; // [8][224] UE8M0 scale bytes of xq, token-major (arena::kXqAttnScales is
                          // [group][tok])
  uint8_t *xq_idx_out; // [8][7168] E4M3 payload of the operand the index projections consume: rank0
                       // writes Qmx(Norm(FP32(x_idx), input_gamma)) when idx_lookahead != 0, else
                       // the same bytes as xq; ranks 1..15 write zero bytes. nullptr = not exposed.
  uint8_t *xq_idx_scales_out; // [8][224] UE8M0 scale bytes of xq_idx (zero bytes on ranks 1..15)
};

struct MoeArgs {
  int rank;
  int past;
  uint8_t *peers[kWorld];
  const __nv_bfloat16 *residual_in; // attn_residual_out of this call [8][7168]
  const __nv_bfloat16 *norm_weight; // [7168]
  const float *bias;                // [384]
  const uint8_t *router_pages;      // [24 tiles][8 pages][28672]
  const uint8_t *gu_pages;          // [385][40 tiles][4 pages][30464], mode-2 scale encoding
  const uint8_t *down_pages;        // [385][112 output-row pages][21120]
  uint8_t *attn_payload;            // public (written for the 15 non-owned slices here)
  uint8_t *attn_scales;
  __nv_bfloat16 *hidden_states; // [8][7168]
  __nv_bfloat16 *residual_out;  // [8][7168]
  __nv_bfloat16 *output;        // [8][7168]
};


#ifdef __CUDACC__
// Device-readable `past` (one graph per step): the graph-replayable form reads P from
// the int32 word that the step-control kernel wrote (stream-ordered before this launch); the eager
// form keeps the by-value argument. Every device `past` reader uses this accessor.
__device__ __forceinline__ int past_of(const MegaArgs &a) {
  return a.past_dev != nullptr ? *a.past_dev : a.past;
}
#endif

} // namespace m3
