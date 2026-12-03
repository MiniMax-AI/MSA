// M4 MoE half-layer (MXFP8 checkpoint) on 16x GB300 (Q = 8): shared host/device ABI of the one
// persistent kernel per rank (launch geometry, model geometry, weight page formats, exchange
// records, arena, counters, kernel arguments). The numerics rules are stated at the OP
// bodies (moe_mxfp8_ops.cuh). Every F-dependent constant below is derived from the model geometry
// (Q 8 / H 7168 / E 384 / top-4 / F 5120 / W 16 / F_r 320 / GUR 640 / G 224 / FRG 10).
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace m3 {

// ---------------------------------------------------------------------------
// Launch geometry (one persistent launch of exactly kGrid CTAs x 384 threads per rank, no PDL /
// clusters / device launches)
// ---------------------------------------------------------------------------
// GB300 exposes 152 SMs; one CTA per SM; CTAs 148..151 idle (epoch increment and entry L2 prefetch
// only).
constexpr int kGrid = 152;
constexpr int kBlock = 384; // 8 consumer warps + 4 producer warps
constexpr int kConsumerWarps = 8;
constexpr int kConsumerThreads = kConsumerWarps * 32; // 256
constexpr int kProducerWarps = 4;
constexpr int kProducerThreads = kProducerWarps * 32; // 128
constexpr int kWorld = 16;
constexpr int kConsumerRegs =
    232; // setmaxnreg budgets: 8 x 32 x 232 + 4 x 32 x 40 = 64512 = 128 x 504
constexpr int kProducerRegs = 40;
static_assert(kConsumerThreads * kConsumerRegs + kProducerThreads * kProducerRegs <= 65536,
              "register pool");

// ---------------------------------------------------------------------------
// Model geometry
// ---------------------------------------------------------------------------
constexpr int kQ = 8; // live token rows per call: the ONLY plan parameter of the Q form
constexpr int kQCap =
    8; // fixed capacity of every [8 tok] layout (arena rows, record strides, smem tables)
static_assert(1 <= kQ && kQ <= kQCap, "the Q form lives inside the fixed 8-token capacity");
constexpr int kH = 7168;               // hidden
constexpr int kG = kH / 32;            // 224 MXFP8 groups per hidden row
constexpr float kRmsNormEps = 1.0e-6f; // rms_norm_eps of post_attention_layernorm
constexpr int kExperts = 384;          // routed experts (axis E)
constexpr int kExpertSlots =
    kExperts + 1; // 385 page slots: slot 384 = the shared expert (same page geometry)
constexpr int kSharedSlot = kExperts; // 384
constexpr int kTopExperts = 4;        // axis TOPK
constexpr int kMoeF = 5120;           // axis F: routed intermediate = shared intermediate
constexpr int kRoutedF =
    kMoeF /
    kWorld; // 320 = axis FR: this rank's contiguous F slice [320 rank, +320) of every expert
constexpr int kRoutedFGroups =
    kRoutedF / 32; // 10 = axis FRG (the slice is group aligned: global group = local group)
constexpr int kRoutedGateUpRows = 2 * kRoutedF; // 640 = axis GUR: gate_up rows [gate(320); up(320)]
constexpr int kSharedF =
    kRoutedF; // uniform 320-wide shared slice (the shared expert is sliced like the routed ones)
constexpr int kSharedFGroups = kRoutedFGroups;       // 10
constexpr int kSharedGateUpRows = kRoutedGateUpRows; // 640
static_assert(kMoeF % (kWorld * 32) == 0 && kRoutedF % 32 == 0,
              "uniform group-aligned TP16 slices");
constexpr int kOwnerRows =
    kH / kWorld; // 448 output columns owned per rank (reduce-scatter destination)
constexpr int kOwnerGroups = kOwnerRows / 32; // 14
// Staged Qmx / Qmx32 activation rows (Down B operand): 320 payload bytes, then the scale bytes,
// 16-B multiple stride.
constexpr int kMoeActQRowStride = kRoutedF + 16; // 336
constexpr int kMoeActQScaleOff = kRoutedF;       // 320
static_assert(kMoeActQScaleOff + kRoutedFGroups <= kMoeActQRowStride && kMoeActQRowStride % 16 == 0,
              "Qmx row layout");

// ---------------------------------------------------------------------------
// Weight page format (MXFP8 -> mma.sync.m16n8k32 e4m3 A fragments; m3_pack.cu)
//   page = T 16-row tiles x Gp 32-wide K groups:
//     payload [t][g][lane 32][16 B] at (t*Gp+g)*512 + lane*16 (every mode)
//     scales  [t][g][pair p 0..7][2 B] = {s[row p], s[row p+8]} at T*Gp*512 + (t*Gp+g)*16 + p*2
//             (shared pages, modes 0 / 1)
//     routed pages (modes 3 / 7 and 4 / 5) keep the payload and lay the same 2-byte scale pairs
//     out as per-warp panels behind T*Gp*512 (routed_gu_scale_offset / routed_down_scale_offset
//     below); the page byte count is the same in every mode.
//   element (r,k) in the page: rr=r%16, kk=k%32, lane=(rr%8)*4+(kk%16)/4, reg=(kk>=16)*2+(rr>=8),
//   byte=reg*4+kk%4
constexpr int kFragBytes = 512; // one 16x32 e4m3 tile in fragment order
constexpr int kTileScaleBytes = 16;
constexpr int kTileScaleBytesBf =
    32; // packer mode 2 (BF16-encoded scales): a mode of the generic packer unused by this kernel
__host__ __device__ constexpr uint32_t page_bytes(int tiles, int groups) {
  return uint32_t(tiles) * uint32_t(groups) * (kFragBytes + kTileScaleBytes);
}
__host__ __device__ constexpr uint32_t page_bytes_bf(int tiles, int groups) {
  return uint32_t(tiles) * uint32_t(groups) * (kFragBytes + kTileScaleBytesBf);
}
__host__ __device__ constexpr uint32_t page_scale_off(int tiles, int groups) {
  return uint32_t(tiles) * uint32_t(groups) * kFragBytes;
}
// Lossless routed raw-scale panels: each lane-row pair reads four, then two, then one GU group.
__host__ __device__ constexpr uint32_t routed_gu_scale_offset(int group, int pair) {
  const int i = group % 7;
  return uint32_t(group / 7) * 112u + (i < 4   ? uint32_t(pair * 8 + i * 2)
                                       : i < 6 ? 64u + uint32_t(pair * 4 + (i - 4) * 2)
                                               : 96u + uint32_t(pair * 2));
}
// Down: four groups plus one, within each warp's five-group half-contraction.
__host__ __device__ constexpr uint32_t routed_down_scale_offset(int tile, int group, int pair) {
  const int i = group % 5;
  return uint32_t(2 * tile + group / 5) * 80u +
         (i < 4 ? uint32_t(pair * 8 + i * 2) : 64u + uint32_t(pair * 2));
}
__host__ __device__ constexpr uint32_t frag_byte(int rr, int kk) { // rr in [0,16), kk in [0,32)
  return uint32_t(((rr & 7) * 4 + ((kk & 15) >> 2)) * 16 + (((kk >> 4) * 2 + (rr >> 3)) * 4) +
                  (kk & 3));
}

// GU pages (raw UE8M0 scales): one 16-row tile = 8 gate + 8 up channels of the same 8 activation
// channels (page row rr < 8 -> gate channel 8 tile + rr, rr >= 8 -> up channel 8 tile + rr - 8) x
// 1792 K; 4 K-pages per tile; 160 pages per expert slot. Shared slot 384 (packer mode 1): page
// index tile * kGuPages + kpage, group-major scales. Routed slots 0..383 (packer mode 7): single
// pages of the four 10-tile slabs interleave (the producer addresses 4 p + slab for logical page p
// of its slab), and the 56 scale pairs of every page sit in eight 112-B per-warp panels (warp w:
// groups 7 w .. 7 w + 6 as 4 + 2 + 1 pairs per lane-row pair) behind the payload. Both orders are
// lossless permutations of the same bytes.
constexpr int kGuPageK = 1792;
constexpr int kGuPages = kH / kGuPageK;      // 4 K-pages per tile
constexpr int kGuPageGroups = kGuPageK / 32; // 56 groups per page = 7 per consumer warp
constexpr uint32_t kGuPageBytes = page_bytes(1, kGuPageGroups); // 29568
constexpr int kGuTilesPerExpert = kRoutedF / 8;                 // 40 tiles per expert slot per rank
constexpr int kGuPagesPerExpert = kGuTilesPerExpert * kGuPages; // 160
constexpr size_t kGuExpertBytes = size_t(kGuPagesPerExpert) * kGuPageBytes; // 4 730 880
static_assert(kGuPageGroups == 7 * kConsumerWarps, "seven GU groups per consumer warp per page");
static_assert(kGuExpertBytes == size_t(kRoutedGateUpRows) * kH + size_t(kRoutedGateUpRows) * kG,
              "mode-1 pages = the raw bytes");
// Down pages: 64 output rows (4 tiles) x the complete local K = F_r = 320 (10 groups); 112 pages
// per expert slot; logical page p = 7 Y + cp holds output rows [64 p, 64 p + 64) of owner slice Y,
// record page cp. Shared slot 384 (packer mode 0): sequential pages, group-major scales. Routed
// slots 0..383 (packer mode 5): sequential pages as well (the four sibling CTAs of a selection
// stream them in the order of moe::down_spread_page), and the 40 scale pairs of every page sit in
// eight 80-B panels (one per (tile, K-half): 5 groups as 4 + 1 pairs per lane-row pair) behind the
// payload.
constexpr int kDownRowsPerPage = 64;
constexpr int kDownPageTiles = kDownRowsPerPage / 16;                           // 4
constexpr uint32_t kDownPageBytes = page_bytes(kDownPageTiles, kRoutedFGroups); // 21120
constexpr int kDownPagesPerExpert = kH / kDownRowsPerPage;                      // 112
constexpr int kDownPagesPerSlice =
    kOwnerRows / kDownRowsPerPage; // 7 pages per 448-column owner slice
constexpr size_t kDownExpertBytes = size_t(kDownPagesPerExpert) * kDownPageBytes; // 2 365 440
static_assert(kOwnerRows % kDownRowsPerPage == 0, "Down pages partition each owner slice");
static_assert(kDownExpertBytes == size_t(kH) * kRoutedF + size_t(kH) * kRoutedFGroups,
              "mode-0 pages = the raw bytes");
constexpr size_t kExpertBytesPerRank =
    kGuExpertBytes + kDownExpertBytes; // 7 096 320 B per selected expert per rank
// Packer modes of the expert page tensors (m3_pack.cu) and the format tag plan() records next to
// the packed pages. Routed slots use in-page scale panels with the slab-interleaved GU page order
// (mode 7) and the sequential Down page order (mode 5); the shared slot uses the sequential orders
// with group-major scales (modes 1 / 0). The kernel's producer addressing and its panel readers
// assume exactly this format: pages packed under another tag are NOT interchangeable (format 1 =
// the sequential routed order of the first module version, untagged; format 2 = the paired orders
// with group-major scales; format 3 = the paired orders with in-page scale panels, GU mode 3 and
// Down mode 4; such pages stream under this kernel without a fault but with permuted pages or
// scales), so run() rejects a plan receipt whose tag differs from kPageFormat.
// kPackerFormatReceipt names the layout in words.
constexpr int kRoutedGuPackMode = 7; // mode-3 page format, single pages of the 4 slabs interleaved
constexpr int kSharedGuPackMode = 1;
constexpr int kRoutedDownPackMode = 5; // mode-4 page format in identity (sequential) page order
constexpr int kSharedDownPackMode = 0;
constexpr int kPageFormat = 4;
constexpr const char *kPackerFormatReceipt = "gu_mode7_panels421_slab1x_down_mode5_panels41_seq_v1";
// Panel geometry the readers hard-code (moe_mxfp8_ops.cuh gu_page / down_page): seven GU groups per
// 112-B panel, five Down groups per 80-B panel, eight panels per page, the writer helpers above as
// the single source of the offsets.
static_assert(kGuPageGroups == 7 * kConsumerWarps &&
                  kConsumerWarps * 112 == kGuPageGroups * kTileScaleBytes,
              "eight 112-B GU scale panels (7 groups each) tile the page's scale bytes");
static_assert(kRoutedFGroups == 10 &&
                  kDownPageTiles * 2 * 80 == kDownPageTiles * kRoutedFGroups * kTileScaleBytes,
              "eight 80-B Down scale panels (5 groups each) tile the page's scale bytes");
static_assert(routed_gu_scale_offset(0, 0) == 0 && routed_gu_scale_offset(4, 0) == 64 &&
                  routed_gu_scale_offset(6, 0) == 96 && routed_gu_scale_offset(7, 0) == 112 &&
                  routed_gu_scale_offset(kGuPageGroups - 1, 7) + 2 ==
                      kGuPageGroups * kTileScaleBytes,
              "GU panel layout: 4 pairs at +0, 2 at +64, 1 at +96, 112 B per warp");
static_assert(routed_down_scale_offset(0, 0, 0) == 0 && routed_down_scale_offset(0, 4, 0) == 64 &&
                  routed_down_scale_offset(0, 5, 0) == 80 &&
                  routed_down_scale_offset(1, 0, 0) == 160 &&
                  routed_down_scale_offset(kDownPageTiles - 1, kRoutedFGroups - 1, 7) + 2 ==
                      kDownPageTiles * kRoutedFGroups * kTileScaleBytes,
              "Down panel layout: 4 pairs at +0, 1 at +64, 80 B per (tile, K-half)");
// Router pages: BF16 HMMA m16n8k16 A fragments, 16 experts x 896 K per page, 8 pages per 16-expert
// tile (m3_pack_bf16_pages).
constexpr int kRouterTileExperts = 16;
constexpr int kRouterPageK = 896;
constexpr int kRouterSplits = 4;                            // K split 1792 each = 2 pages
constexpr int kRouterK = kRouterPageK * 2;                  // 1792 K per split
constexpr int kRouterPagesPerTile = kH / kRouterPageK;      // 8
constexpr int kRouterTiles = kExperts / kRouterTileExperts; // 24
constexpr int kRouterCtas = kRouterTiles * kRouterSplits;   // 96 jobs
constexpr uint32_t kRouterPageBytes = kRouterTileExperts * kRouterPageK * 2; // 28672
constexpr size_t kRouterPagesBytes =
    size_t(kRouterTiles) * kRouterPagesPerTile * kRouterPageBytes; // 5 505 024
static_assert(kRouterSplits * kRouterK == kH, "router splits cover K");

// ---------------------------------------------------------------------------
// Shared-memory page ring: 5 slots of the largest page (GU 29568 >= router 28672 >= Down 21120);
// item i -> slot i % kRingSlots, FULL / EMPTY phase parity (i / kRingSlots) & 1 (the slot count is
// not a power of two, so every slot / phase computation divides instead of masking)
// ---------------------------------------------------------------------------
constexpr int kRingSlots = 5;
constexpr uint32_t kRingSlotBytes = kGuPageBytes; // 29568 = 231 x 128
static_assert(kDownPageBytes <= kRingSlotBytes && kRouterPageBytes <= kRingSlotBytes,
              "every page fits one ring slot");
static_assert((kRingSlotBytes & 127u) == 0u, "ring slots are 128-B aligned");
constexpr uint32_t kRingBytes = kRingSlots * kRingSlotBytes; // 147840

// ---------------------------------------------------------------------------
// Records: 16 B {w0,w1,w2,epoch}, st/ld.relaxed.sys.b128 (single-copy atomic: payload and epoch
// observed together)
//   reduce-scatter (inbox1): FP32 slice partials, 3 values per record; record k of a 64-row page cp
//   carries rows 64 cp + 3k .. 3k+2
//     (66 slots: rows 64, 65 pad 0); 22 records per (cp, slot, tok); 5 slots = 4 selections
//     (selection order) + the shared expert
//   all-gather (inbox2): eight BF16 values per data quad; bit127 holds generation, with the
//   displaced sign in a ninth full-epoch header
// ---------------------------------------------------------------------------
constexpr int kRecBytes = 16;
constexpr int kRsRecPerTok = 22;
constexpr int kTokSlots = kTopExperts + 1; // 5
constexpr int kMoeAgRecPerPage =
    kDownRowsPerPage / 8; // 8 data quads, each containing eight BF16 values
constexpr int kMoeAgPacketRecPerPage =
    kMoeAgRecPerPage + 1; // displaced-sign bitmap plus full epoch
constexpr int kMoeAgRecPerTok = kDownPagesPerSlice * kMoeAgPacketRecPerPage; // 63
static_assert(3 * kRsRecPerTok >= kDownRowsPerPage && 8 * kMoeAgRecPerPage == kDownRowsPerPage,
              "records cover a 64-row page");

// Stamps (u32 words in arena::kStamps): per-token NORM completion, one 128-B line apart.
constexpr int kMoeStampCount = 576;
constexpr int kMoeQStampBase = kGrid; // 152
constexpr int kNormTokenStampStride = 32;
__host__ __device__ constexpr int norm_token_stamp(int t) {
  return kMoeQStampBase + t * kNormTokenStampStride;
}
static_assert(norm_token_stamp(kQCap - 1) < kMoeStampCount, "token-local NORM stamps fit");

// ---------------------------------------------------------------------------
// Per-rank arena (one VMM fabric allocation, mapped by every peer). Byte offsets inside the 10 MiB
// arena.
// ---------------------------------------------------------------------------
namespace arena {
constexpr size_t kCounters = 0x000000; // 64 x 128 B monotonic counters
constexpr size_t kCounterLine = 128;
constexpr size_t kEpochMoe = 0x002400; // u32[kGrid] per-CTA launch counters
constexpr size_t kStamps = 0x002800;   // u32[kMoeStampCount]
constexpr int kActRoutedRecords =
    (kRoutedF / 16) * 6; // six {FP32x3,epoch} records per 16 channels; last record pads two values
constexpr size_t kActRoutedStride = size_t(kActRoutedRecords) * 16;
constexpr size_t kActRouted =
    0x040000; // b128 [4 sel][kQCap tok][120]: exact routed FP32 a plus per-record epoch
constexpr size_t kRouterPart =
    0x2C0000; // u64 [4 split][kQCap tok][384]: exact FP32 payload + current epoch tag
constexpr size_t kNormRs = 0x2D8000;  // one tagged {FP32 normalization factor, epoch} per token
constexpr size_t kNormRsStride = 128; // one producer per cache line, no cross-token false sharing
constexpr size_t kXq =
    0x300000; // e4m3 [kQCap][kH] = Qmx(n) payload (the expert operand, routed and shared)
constexpr size_t kXqScales = 0x30E000; // u8 [kQCap][kG] token-major UE8M0 bytes
constexpr size_t kAct = 0x310000;      // bf16 [kQCap][320]: the shared activation a_s (ONE BF16)
constexpr size_t kMoeInbox1 =
    0x340000; // [2 parity][16 src][7 cp][kQCap tok][5 slot][22 rec] x 16 B = 3 153 920
constexpr size_t kMoeInbox2 = 0x650000;  // [2 parity][16 owner][kQCap tok][63 rec] x 16 B = 258 048
constexpr size_t kArenaBytes = 0xA00000; // 10 MiB (VMM rounds to its granularity)
static_assert(kEpochMoe + size_t(kGrid) * 4 <= kStamps &&
                  kStamps + size_t(kMoeStampCount) * 4 <= kActRouted,
              "epochs / stamps fit");
static_assert(kActRouted + size_t(kTopExperts) * kQCap * kActRoutedStride <= kRouterPart,
              "tagged routed activation image fits");
static_assert(kRouterPart + size_t(kRouterSplits) * kQCap * kExperts * 8 <= kNormRs &&
                  kNormRs + size_t(kQCap) * kNormRsStride <= kXq,
              "tagged normalization factors have disjoint arena bytes");
static_assert(kXq + size_t(kQCap) * kH <= kXqScales, "xq image fits");
static_assert(kXqScales + size_t(kQCap) * kG <= kAct &&
                  kAct + size_t(kQCap) * kSharedF * 2 <= kMoeInbox1,
              "scales / a_s fit");
static_assert(kMoeInbox1 + size_t(2) * kWorld * kDownPagesPerSlice * kQCap * kTokSlots *
                               kRsRecPerTok * kRecBytes <=
                  kMoeInbox2,
              "inbox1 fits");
static_assert(kMoeInbox2 + size_t(2) * kWorld * kQCap * kMoeAgRecPerTok * kRecBytes <= kArenaBytes,
              "inbox2 fits");
// record addressing (8-token strides = kQCap, identical on the writer and the reader side)
__host__ __device__ constexpr size_t moe_inbox1_off(uint32_t epoch, int src, int cprime, int tok,
                                                    int slot, int rec) {
  return kMoeInbox1 +
         (((((size_t(epoch & 1u) * kWorld + src) * kDownPagesPerSlice + cprime) * kQCap + tok) *
               kTokSlots +
           slot) *
              kRsRecPerTok +
          rec) *
             kRecBytes;
}
__host__ __device__ constexpr size_t moe_inbox2_off(uint32_t epoch, int owner, int tok, int rec) {
  return kMoeInbox2 +
         (((size_t(epoch & 1u) * kWorld + owner) * kQCap + tok) * kMoeAgRecPerTok + rec) *
             kRecBytes;
}
} // namespace arena

// Counter ids (u32 index of the 128 B line inside arena::kCounters). Monotonic; wait target =
// arrivals x epoch. Two live lines (the others are unused).
enum CounterId : int {
  kCntNorm = 32, // kQ arrivals: NORM CTA t published xq row t + scales + residual_out row t (shared
                 // GU, OWNER, TAIL wait)
  kCntGuShared = 48, // kSharedGuCtas (20) arrivals: a_s complete
  kCntCount = 64,
};
static_assert(kCntNorm < kCntGuShared && kCntGuShared < kCntCount, "counter lines fit");

// ---------------------------------------------------------------------------
// Kernel arguments (the 13 public inputs in order; the four outputs are caller-allocated)
// ---------------------------------------------------------------------------
struct MoeArgsMx {
  int rank;
  uint8_t *peers[kWorld];  // arena bases (peers[rank] == local)
  const __nv_bfloat16
      *attn_out; // [kQ][kH] BF16 attention output of this call (complete on every rank, read only)
  const __nv_bfloat16 *residual_in; // [kQ][kH] attn_residual_out of this call
  const __nv_bfloat16 *norm_weight; // [kH] raw Gemma weight of post_attention_layernorm
  const float *bias;                // [kExperts] routing bias (read on the device every call)
  const uint8_t
      *router_pages;       // [24 tiles][8 pages][28672] BF16 HMMA fragment pages (setup, lossless)
  const uint8_t *gu_pages; // [385 slots][160 pages][29568] MXFP8 pages (routed slots mode 7 with
                           // scale panels, slot 384 = sh_gate_up mode 1; lossless)
  const uint8_t *down_pages; // [385 slots][112 pages][21120] MXFP8 pages (routed slots mode 5 with
                             // scale panels, slot 384 = sh_down mode 0; lossless)
  __nv_bfloat16 *hidden_states; // [kQ][kH] = B(r + v_s), identical bytes on every rank
  __nv_bfloat16 *residual_out;  // [kQ][kH] = B(RN(FP32(attn_out) + FP32(residual))), bit-exact
  __nv_bfloat16 *output;        // [kQ][kH] = B(RN(FP32(hidden_states) + FP32(residual_out)))
  int *route_ids;  // [kQ][4] int32: this call's top-4 in selection order (written every call;
                   // nullable)
};
static_assert(sizeof(MoeArgsMx) == 224, "MoeArgsMx ABI");

} // namespace m3
