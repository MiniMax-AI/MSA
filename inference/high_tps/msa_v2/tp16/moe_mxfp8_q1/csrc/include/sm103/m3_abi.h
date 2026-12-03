// M4 MoE-MXFP8 half-layer on 16x GB300, draft form Q = 1: shared host/device ABI of the one
// persistent mega-kernel per rank. Every F-dependent constant below is derived from the model
// axes (Q 1 / H 7168 / E 384 / TOPK 4 / F 5120 / W 16 / FR 320 / GUR 640 / G 224 / FRG
// 10).
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace m3 {

// ---------------------------------------------------------------------------
// Launch geometry: one persistent launch of exactly kGrid CTAs x 384 threads per rank, no PDL /
// clusters
// ---------------------------------------------------------------------------
constexpr int kGrid =
    152; // GB300 exposes 152 SMs; one CTA per SM (idle CTAs advance their epoch only)
constexpr int kBlock = 384; // 8 consumer warps + 4 producer warps
constexpr int kConsumerWarps = 8;
constexpr int kConsumerThreads = kConsumerWarps * 32; // 256
constexpr int kProducerWarps = 4;
constexpr int kProducerThreads = kProducerWarps * 32; // 128
constexpr int kWorld = 16;
constexpr int kConsumerRegs = 232; // setmaxnreg budgets: 8*32*232 + 4*32*40 = 64512 <= 65536
constexpr int kProducerRegs = 40;
static_assert(kConsumerThreads * kConsumerRegs + kProducerThreads * kProducerRegs <= 65536,
              "register pool");

// ---------------------------------------------------------------------------
// Model geometry (model axes)
// ---------------------------------------------------------------------------
constexpr int kQ = 1; // LIVE token rows per call (draft form)
constexpr int kQCap =
    8; // token CAPACITY of every [8 tok] layout = the m16n8 MMA N width and the arena
       // record strides; only rows / columns < kQ are ever written or read back
static_assert(1 <= kQ && kQ <= kQCap, "live token count fits the 8-token layouts");
constexpr int kH = 7168;                   // hidden
constexpr int kG = kH / 32;                // 224 MXFP8 groups per hidden row
constexpr float kRmsNormEps = 1.0e-6f;     // rms_norm_eps of post_attention_layernorm
constexpr int kExperts = 384;              // routed experts (axis E)
constexpr int kTopExperts = 4;             // axis TOPK
constexpr int kSharedSlot = kExperts;      // page slot 384 = the shared expert
constexpr int kExpertSlots = kExperts + 1; // 385 page slots
constexpr int kMoeF = 5120;                // axis F (routed = shared intermediate size)
constexpr int kRoutedF =
    kMoeF /
    kWorld; // 320 = axis FR: this rank's contiguous F slice of every expert (routed AND shared)
constexpr int kRoutedFGroups = kRoutedF / 32;   // 10 = axis FRG
constexpr int kRoutedGateUpRows = 2 * kRoutedF; // 640 = axis GUR: rows [gate(320); up(320)]
constexpr int kSharedF = kRoutedF; // uniform slicing: the shared expert uses the same page geometry
constexpr int kSharedFGroups = kRoutedFGroups;
constexpr int kSharedGateUpRows = kRoutedGateUpRows;
static_assert(kMoeF % (kWorld * 32) == 0,
              "F must be a multiple of world x 32 (group-aligned slices)");
constexpr int kOwnerRows =
    kH / kWorld; // 448 output columns owned per rank (reduce-scatter destination)
constexpr int kOwnerGroups = kOwnerRows / 32; // 14

// ---------------------------------------------------------------------------
// Weight page format (MXFP8 -> mma.sync.m16n8k32 e4m3 A fragments; the m3_pack.cu
// conventions)
//   page = T 16-row tiles x Gp 32-wide K groups:
//     payload [t][g][lane 32][16 B]  at (t*Gp+g)*512 + lane*16
//     scales  [t][g][pair p 0..7][2 B] = {s[row p], s[row p+8]} at T*Gp*512 + (t*Gp+g)*16 + p*2
//   element (r,k) in the page: rr=r%16, kk=k%32, lane=(rr%8)*4+(kk%16)/4, reg=(kk>=16)*2+(rr>=8),
//   byte=reg*4+kk%4
// ---------------------------------------------------------------------------
constexpr int kFragBytes = 512; // one 16x32 e4m3 tile in fragment order
constexpr int kTileScaleBytes = 16;
constexpr int kTileScaleBytesBf =
    32; // packer mode 2 (BF16-encoded scales): unused by this kernel, keeps m3_pack.cu verbatim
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

// GU pages (packer mode 1, one format for the routed AND the shared expert): one 16-row tile = 8
// gate + 8 up channels of the same 8 activation channels (page row rr < 8 -> gate channel 8 tile +
// rr, rr >= 8 -> up channel 8 tile + rr - 8) x 1792 K; 4 K-pages per tile; page index inside a slot
// = tile * kGuPages + kpage (m3_pack_mxfp8_pages sequential order).
constexpr int kGuPageK = 1792;
constexpr int kGuPages = kH / kGuPageK;      // 4 K-pages per tile
constexpr int kGuPageGroups = kGuPageK / 32; // 56 groups per page = 7 per consumer warp
constexpr uint32_t kGuPageBytes = page_bytes(1, kGuPageGroups); // 29568
constexpr int kGuTilesPerExpert = kRoutedF / 8;                 // 40 tiles per expert slot
constexpr int kGuPagesPerExpert = kGuTilesPerExpert * kGuPages; // 160
constexpr size_t kGuExpertBytes =
    size_t(kGuPagesPerExpert) * kGuPageBytes; // 4,730,880 = 640 x 7168 + 640 x 224 exactly
static_assert(kGuPageGroups == 7 * kConsumerWarps, "seven GU groups per consumer warp per page");
static_assert(kGuExpertBytes == size_t(kRoutedGateUpRows) * kH + size_t(kRoutedGateUpRows) * kG,
              "GU pages = raw bytes");
// Down pages (packer mode 0): 64 output rows (4 tiles) x the complete local K = F_r (10 groups);
// page p of a slot = output rows [64 p, 64 p + 64), p = 7 Y + cp for owner Y and record group cp.
constexpr int kDownRowsPerPage = 64;
constexpr int kDownPageTiles = kDownRowsPerPage / 16;                           // 4
constexpr uint32_t kDownPageBytes = page_bytes(kDownPageTiles, kRoutedFGroups); // 21120
constexpr int kDownPagesPerExpert = kH / kDownRowsPerPage;                      // 112
constexpr int kDownPagesPerSlice = kOwnerRows / kDownRowsPerPage;               // 7
constexpr size_t kDownExpertBytes =
    size_t(kDownPagesPerExpert) * kDownPageBytes; // 2,365,440 = 7168 x 320 + 7168 x 10
static_assert(kOwnerRows % kDownRowsPerPage == 0, "Down pages partition each output-owner slice");
static_assert(kDownExpertBytes == size_t(kH) * kRoutedF + size_t(kH) * kRoutedFGroups,
              "Down pages = raw bytes");
static_assert(kGuExpertBytes + kDownExpertBytes == 7096320, "per-expert byte budget per rank");
// Raw BF16 router geometry (384 experts x 7168 K): kRouterTiles x kRouterSplits fixes the number of
// router CTAs (96); kRouterPageBytes / kRouterPagesBytes are raw byte counts. The format streamed
// through the ring is the padded K-half image defined below.
constexpr int kRouterTileExperts = 16;
constexpr int kRouterPageK = 896;
constexpr int kRouterSplits = 4;                            // K split 1792 each = 2 pages
constexpr int kRouterTiles = kExperts / kRouterTileExperts; // 24
constexpr int kRouterCtas = kRouterTiles * kRouterSplits;   // 96 jobs
constexpr int kRouterPagesPerTile = kH / kRouterPageK;      // 8
constexpr uint32_t kRouterPageBytes = kRouterTileExperts * kRouterPageK * 2; // 28672
constexpr size_t kRouterPagesBytes =
    size_t(kRouterTiles) * kRouterPagesPerTile * kRouterPageBytes; // 5,505,024
// Router row jobs: job j (one per router CTA) owns experts [4 j, 4 j + 4) over the complete
// K = 7168 and streams its four rows as two ring pages. Each job publishes four complete FP32
// logits as epoch-tagged records.
constexpr int kRouterJobExperts = 4;
constexpr uint32_t kRouterRowBytes = uint32_t(kH) * 2; // 14336: one BF16 router row
// Page p of a job holds K [3584 p, 3584 p + 3584) of all four rows, so every warp contracts
// K half 0 while K half 1 is still in flight. Row r of a page lands at byte 7200 r of its slot
// (7200 = 56 x 128 + 32, so row r starts at 32 r mod 128) and the four rows read by one LDS.64
// phase hit four disjoint 8-bank groups.
constexpr int kRouterHalfK = kH / 2;                              // 3584 K per router page
constexpr uint32_t kRouterHalfBytes = uint32_t(kRouterHalfK) * 2; // 7168: one BF16 half row
constexpr uint32_t kRouterHalfOff =
    kRouterHalfBytes + 32; // 7200: slot stride of the four half rows
static_assert(kRouterCtas * kRouterJobExperts == kExperts,
              "96 row jobs cover the 384 experts exactly once");
static_assert(2 * kRouterRowBytes == kRouterPageBytes &&
                  size_t(kExperts) * kRouterRowBytes == kRouterPagesBytes,
              "row pages = raw router bytes");
// The setup image is K-half-page-major: page (job j, half h) holds the four half rows of experts
// 4 j .. 4 j + 3 at K [3584 h, +3584), each followed by 32 zero pad bytes (a lossless padded
// permutation of the BF16 router). Every router page is one contiguous 28800-B bulk copy and a
// job's two pages are 57600 contiguous bytes.
constexpr uint32_t kRouterPageStride = 4u * kRouterHalfOff; // 28800: one padded K-half page
constexpr size_t kRouterImageBytes = size_t(kRouterCtas) * 2 * kRouterPageStride; // 5,529,600
static_assert(2 * kRouterHalfBytes == kRouterRowBytes && kRouterHalfOff % 128u == 32u &&
                  (kRouterHalfOff & 15u) == 0u &&
                  3u * kRouterHalfOff + kRouterHalfBytes <= kRouterPageBytes + 128u,
              "four half rows per page, 16-B aligned, bank spread");

// ---------------------------------------------------------------------------
// Shared-memory page ring: 5 slots of one page each (the largest page is the 29568-B GU page)
// ---------------------------------------------------------------------------
constexpr int kRingSlots = 5;                     // slot of ring item i = i % kRingSlots
constexpr uint32_t kRingSlotBytes = kGuPageBytes; // 29568 = 231 x 128
static_assert(kDownPageBytes <= kRingSlotBytes && kRouterPageBytes <= kRingSlotBytes,
              "every page fits one ring slot");
static_assert((kRingSlotBytes & 127u) == 0u, "ring slots are 128-B aligned");
constexpr uint32_t kRingBytes = kRingSlots * kRingSlotBytes; // 147840

// ---------------------------------------------------------------------------
// Records: 16 B {w0,w1,w2,epoch}, st/ld.relaxed.sys.b128 (single-copy atomic: payload and epoch
// observed together)
//   inbox1 (FP32 reduce-scatter, per (src rank, cp, tok, slot)): 22 records per 64-row page, 11 per
//     32-row half: record k = FP32 rows 448 Y + 64 cp + 32 (k / 11) + 3 (k % 11) + q (q < 3, live
//     iff 3 (k % 11) + q < 32, else zero pad) of the source rank's F-slice partial; slots 0..3 =
//     selection order, 4 = shared
//   inbox2 (BF16 all-gather, per (owner, tok)): record 16 cp + k (k < 11) = BF16 hidden columns
//     448 owner + 64 cp + 6k .. 6k+5 (k = 10: 4 values + 2 zero pad); one 256-B block (2 whole
//     lines) per part, slots 11..15 unused; 112 slots per (owner, tok)
// ---------------------------------------------------------------------------
constexpr int kRecBytes = 16;
constexpr int kRsRecPerTok = 22; // FP32 records per (cp, slot): 64 rows / 3 -> 22 (66 slots)
constexpr int kTokSlots = kTopExperts + 1; // 5 per-token component slots in inbox1
constexpr int kRecElems = 6;               // BF16 values per all-gather record
constexpr int kAgRecPerPage = (kDownRowsPerPage + kRecElems - 1) / kRecElems; // 11
// Each OWNER part's 11 records start a 256-B block of their own (2 whole 128-B lines, record slots
// 11..15 unused), so every inbox2 line is written by exactly one OWNER CTA.
constexpr int kAgRecStride = 16; // record slots per part block
constexpr int kAgTokCap = 4;     // inbox2 token stride (kQ = 1 live)
constexpr int kMoeAgRecPerTok = kDownPagesPerSlice * kAgRecStride; // 112
static_assert(kAgRecPerPage <= kAgRecStride && kAgRecStride * kRecBytes == 256 && kQ <= kAgTokCap,
              "AG part blocks are 2 whole lines");
// Compact Qmx activation rows staged in shared memory: 320 payload bytes + 10 scale bytes + pad,
// 16-B aligned.
constexpr int kMoeActQRowStride = kRoutedF + 16; // 336
constexpr int kMoeActQScaleOff = kRoutedF;       // 320

// ---------------------------------------------------------------------------
// Per-rank arena (one VMM fabric allocation, mapped by every peer). Byte offsets.
// ---------------------------------------------------------------------------
namespace arena {
constexpr size_t kCounters = 0x000000; // 64 x 128 B monotonic counters
constexpr size_t kCounterLine = 128;
constexpr size_t kEpochMoe = 0x002000; // u32[kGrid] per-CTA launch counters
constexpr size_t kStamps =
    0x002400; // u32[kStampWords]: NORM / xq token stamps at 32 t / 32 t + 1 (one line per token)
constexpr int kStampWords = 256;
constexpr size_t kRouterPart = 0x003000; // u64 [copy][384] {FP32 logit bits, epoch} records
constexpr size_t kNormBf = 0x010000;     // bf16 [kQCap][kH]: not written (router n is private)
constexpr size_t kXq =
    0x02C000; // e4m3 [kQCap][kH] = Qmx(n) payload (GU operand, routed and shared)
constexpr size_t kXqScales = 0x03A000; // u8 [kQCap][kG] token-major UE8M0 bytes of Qmx(n)
constexpr size_t kAct = 0x03B000;      // bf16 [kQCap][kSharedF] shared activation a_s (ONE BF16)
constexpr size_t kActRouted =
    0x03D000; // u64 [kTopExperts sel][kRoutedF] routed activation records {FP32 a bits, epoch}
constexpr size_t kMoeInbox1 =
    0x050000; // [2 parity][16 src][7 cp][kQCap tok][5 slot][22 rec] x 16 B = 3153920
constexpr size_t kMoeInbox2 =
    0x360000; // [2 parity][16 owner][kAgTokCap tok][7 part][16 rec] x 16 B = 229376
constexpr size_t kArenaBytes = 0x400000; // 4 MiB (VMM rounds to its granularity)
static_assert(kEpochMoe + size_t(kGrid) * 4 <= kStamps &&
                  kStamps + size_t(kStampWords) * 4 <= kRouterPart,
              "epochs / stamps fit");
static_assert(kRouterPart + size_t(4) * kQCap * kExperts * 4 <= kNormBf,
              "the logit record region fits below the norm rows");
// The 384 logit records (st/ld.relaxed.gpu.b64) are written in kRouterRecCopies identical copies
// (copy c at byte 3072 c of the logit region); ROUTE CTA x polls copy x mod kRouterRecCopies, so
// each 128-B record line is polled by 1 / kRouterRecCopies of the ROUTE CTAs (the polling load
// is spread over the copies).
constexpr int kRouterRecCopies = 2;
constexpr size_t kRouterRecCopyBytes = size_t(kExperts) * 8; // 3072
static_assert(size_t(kRouterRecCopies) * kRouterRecCopyBytes <= size_t(4) * kQCap * kExperts * 4,
              "replicated logit records fit the logit region");
static_assert(kNormBf + size_t(kQCap) * kH * 2 <= kXq, "norm bf16 rows fit");
static_assert(kXq + size_t(kQCap) * kH <= kXqScales && kXqScales + size_t(kQCap) * kG <= kAct,
              "xq image fits");
static_assert(kAct + size_t(kQCap) * kSharedF * 2 <= kActRouted, "shared activation fits");
static_assert(kActRouted + size_t(kTopExperts) * kRoutedF * 8 <= kMoeInbox1,
              "routed activation records fit");
static_assert(kMoeInbox1 + size_t(2) * kWorld * kDownPagesPerSlice * kQCap * kTokSlots *
                               kRsRecPerTok * kRecBytes <=
                  kMoeInbox2,
              "inbox1 fits");
static_assert(kMoeInbox2 + size_t(2) * kWorld * kAgTokCap * kMoeAgRecPerTok * kRecBytes <=
                      kArenaBytes &&
                  (kMoeInbox2 & 255) == 0,
              "inbox2 fits, 256-B aligned");
// record addressing (kQCap token stride: identical offsets for every form)
__host__ __device__ constexpr size_t moe_inbox1_off(uint32_t epoch, int src, int cp, int tok,
                                                    int slot, int rec) {
  return kMoeInbox1 +
         (((((size_t(epoch & 1u) * kWorld + src) * kDownPagesPerSlice + cp) * kQCap + tok) *
               kTokSlots +
           slot) *
              kRsRecPerTok +
          rec) *
             kRecBytes;
}
__host__ __device__ constexpr size_t moe_inbox2_off(uint32_t epoch, int owner, int tok, int rec) {
  return kMoeInbox2 +
         (((size_t(epoch & 1u) * kWorld + owner) * kAgTokCap + tok) * kMoeAgRecPerTok + rec) *
             kRecBytes;
}
} // namespace arena

// Counter ids (u32 index of the 128 B line inside arena::kCounters). Monotonic; wait target =
// arrivals x epoch.
enum CounterId : int {
  kCntNorm = 0,     // kQ arrivals: NORM CTA t published xq row t, its scales and residual_out row t
  kCntNormBf = 1,   // unused: no BF16 n row is published (the router CTAs form n privately)
  kCntRouter = 2,   // unused: the logit records carry their own epoch tag
  kCntGuShared = 3, // kSharedGuCtas (40) arrivals: shared activation a_s complete
  kCntRouterLanded = 4, // kRouterCtas arrivals: this router CTA's K-half-0 router page landed in
                        // smem (HBM scheduling only, publishes no data)
  kCntGuTok0 = 8, // + selection s: 20 relaxed arrivals per call, one per routed GU producer of s
                  // after it issued its last GU page; a scheduling edge for the Down-only producers
                  // of s that publishes no data (the activation records carry their own epoch tag)
  kCntCount = 64,
};
// NORM token stamps (epoch value, st.release / ld.relaxed) at kStamps + 4 * norm_token_stamp(t).
__host__ __device__ constexpr int norm_token_stamp(int t) { return 32 * t; }
static_assert(norm_token_stamp(kQCap - 1) < arena::kStampWords, "token stamps fit");
// xq token stamp at kStamps + 4 * xq_token_stamp(t) (same 128-B line as the NORM stamp, next word):
// covers only the Qmx(n) row and scale bytes of token t. NORM publishes it right after the consumer
// barrier that follows every xq / scale store and before the residual_out bulk store; the GU
// stagers read only xq.
__host__ __device__ constexpr int xq_token_stamp(int t) { return 32 * t + 1; }
static_assert(xq_token_stamp(kQCap - 1) < arena::kStampWords &&
                  xq_token_stamp(0) != norm_token_stamp(0),
              "xq stamps fit, disjoint words");

// ---------------------------------------------------------------------------
// Kernel arguments (argument order of the 13 public inputs; host arity 18 = 13 inputs + state + 4
// DPS outputs)
// ---------------------------------------------------------------------------
struct MoeArgsMx {
  int rank;
  uint8_t *peers[kWorld];  // arena bases (peers[rank] == local)
  const __nv_bfloat16 *attn_out; // [kQ][kH] attention output of this call (complete on every rank)
  const __nv_bfloat16 *residual_in; // [kQ][kH] residual of this call
  const __nv_bfloat16 *norm_weight; // [kH] raw Gemma weight of post_attention_layernorm
  const float *bias;                // [kExperts] routing bias (per call)
  const uint8_t *router_pages; // [96 job][2 half][4 row][3600] padded BF16 router (setup, lossless)
  const uint8_t *gu_pages;   // [385 slots][160 pages][29568] MXFP8 mode-1 pages (setup, lossless);
                             // slot 384 = shared
  const uint8_t *down_pages; // [385 slots][112 pages][21120] MXFP8 mode-0 pages (setup, lossless);
                             // slot 384 = shared
  __nv_bfloat16 *hidden_states; // [kQ][kH] = B(RN(r + v_s)), identical bytes on every rank
  __nv_bfloat16 *residual_out;  // [kQ][kH] = B(RN(FP32(attn_out) + FP32(residual))), bit-exact
  __nv_bfloat16 *output;        // [kQ][kH] = B(RN(FP32(hidden_states) + FP32(residual_out)))
  int *route_ids; // [kQ][kTopExperts] live top-4 in selection order (identical on every rank)
};
static_assert(sizeof(MoeArgsMx) == 224, "MoeArgsMx ABI");

} // namespace m3
