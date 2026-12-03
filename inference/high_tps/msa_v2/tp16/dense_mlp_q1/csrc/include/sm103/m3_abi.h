// M4 dense MLP half-layer on 16x GB300, Q = 1 form (the Q = 8 module dense_mlp_q8 with one live
// row padded inside the kernel; kQ = 1 live row, kQCap = 8 padded
// geometry): shared host/device ABI of the one persistent mega-kernel per rank (counters, epochs,
// exchange records, MXFP8 fragment pages). The numerics rules are stated at the OP bodies
// (dense_mlp_ops.cuh).
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace m3 {

// ---------------------------------------------------------------------------
// Launch geometry: only the 112 live compute/service CTAs, one kernel per rank.
// ---------------------------------------------------------------------------
constexpr int kGrid = 126;  // 112 math/send CTAs plus14 independent receiver CTAs
constexpr int kBlock = 288; // eight math warps and one sequential page producer/sender
constexpr int kConsumerWarps = 8;
constexpr int kConsumerThreads = kConsumerWarps * 32; // 256
constexpr int kProducerWarps = 1;
constexpr int kProducerThreads = kProducerWarps * 32; // 32
constexpr int kWorld = 16;
constexpr int kConsumerRegs =
    232; // consumer register ceiling; this geometry uses static register allocation
constexpr int kProducerRegs = 40;
static_assert(kConsumerThreads * kConsumerRegs + kProducerThreads * kProducerRegs <= 65536,
              "register pool");

// ---------------------------------------------------------------------------
// Model geometry
// ---------------------------------------------------------------------------
constexpr int kQ =
    1; // LIVE token rows per call (Q = 1: the plain, non-speculative decode row)
constexpr int kQCap =
    8; // padded token geometry = the 8 token slots of the Q = 8 form (CTA role maps, the
       // xq / act / fold / record pitches, counter targets); slots >= kQ compute duplicates of row
       // 0 and are never published (residual_out row, OWNER / TAIL roles exist for tok < kQ only)
static_assert(kQ >= 1 && kQ <= kQCap,
              "the live row(s) fit the padded token geometry of the Q = 8 form");
constexpr int kH = 7168;               // hidden
constexpr int kG = kH / 32;            // 224 MXFP8 groups per hidden row
constexpr float kRmsNormEps = 1.0e-6f; // rms_norm_eps of post_attention_layernorm
// dense_intermediate_size 14336 (= 2 x hidden) is a compile-time parameter: change kDenseF,
// rebuild, and every page geometry, role map and host shape check below follows (domain: F % 512 ==
// 0; this kernel additionally needs F_r % 128 == 0 so the Down K groups split evenly over the four
// K-quarter warps, and F_r <= 1024 for the CTA map).
constexpr int kDenseF = 14336; // dense intermediate size F
constexpr int kDenseFr =
    kDenseF / kWorld; // 896: this rank's contiguous F slice [rank F_r, (rank+1) F_r)
constexpr int kDenseFrGroups =
    kDenseFr / 32; // 28 MXFP8 groups of the local slice (= GLOBAL groups: slice is group aligned)
constexpr int kDenseGuRows = 2 * kDenseFr; // 1792 gate_up rows [gate(F_r); up(F_r)]
static_assert(kDenseF % 512 == 0,
              "F_dense must be a multiple of 512 (uniform group-aligned TP16 slices)");
static_assert(kDenseFr % 128 == 0,
              "F_r must be a multiple of 128 (four K-quarter warps per Down tile)");
static_assert(kDenseFr <= 1024,
              "F_r <= 1024 so the GU tiles fit the CTA map (8 + tiles + 16 <= 152)");
constexpr int kOwnerRows =
    kH / kWorld; // 448 output columns owned per rank (reduce-scatter destination)
constexpr int kOwnerGroups = kOwnerRows / 32; // 14

// ---------------------------------------------------------------------------
// Weight page format (MXFP8 -> mma.sync.m16n8k32 e4m3 A fragments; m3_pack.cu)
//   page = T 16-row tiles x Gp 32-wide K groups:
//     payload [t][g][lane 32][16 B]  at (t*Gp+g)*512 + lane*16
//     scales  [t][g][pair p 0..7][4 B] = exact BF16 powers for rows p,p+8 at T*Gp*512 + (t*Gp+g)*32
//     + p*4
//   element (r,k) in the page: rr=r%16, kk=k%32, lane=(rr%8)*4+(kk%16)/4, reg=(kk>=16)*2+(rr>=8),
//   byte=reg*4+kk%4
// ---------------------------------------------------------------------------
constexpr int kFragBytes = 512;     // one 16x32 e4m3 tile in fragment order
constexpr int kTileScaleBytes = 32; // lossless setup decode: sixteen UE8M0 powers as BF16 bits
constexpr int kTileScaleBytesBf =
    32; // packer mode 2 (BF16-encoded scales) of the shared packer; unused by this kernel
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

// GU pages (packer mode 1): one 16-row tile = 8 gate + 8 up channels of the same 8
// activation channels (page row rr < 8 -> gate channel 8 tile + rr, rr >= 8 -> up channel 8 tile +
// rr - 8) x 1792 K; 4 K-pages per tile; page index = tile * kGuPages + kpage (m3_pack_mxfp8_pages
// sequential order).
constexpr int kGuPageK = 1792;
constexpr int kGuPages = kH / kGuPageK;      // 4 K-pages per tile
constexpr int kGuPageGroups = kGuPageK / 32; // 56 groups per page = 7 per consumer warp
constexpr uint32_t kGuPageBytes = page_bytes(1, kGuPageGroups); // 30464
constexpr int kGuTiles = kDenseGuRows / 16;                     // 112 tiles = kDenseFr / 8
constexpr int kGuTotalPages = kGuTiles * kGuPages;              // 448
static_assert(kGuPageGroups == 7 * kConsumerWarps, "seven GU groups per consumer warp per page");
// Down pages (packer mode 0): 32 output rows (2 tiles) x the complete local K = F_r (28 groups),
// page p = rows [32p, 32p+32); page_bytes(2, 28) = 30464 (the 64-row form, 60928 B, does not fit a
// ring slot).
constexpr int kDownRowsPerPage = 32;
constexpr int kDownPageTiles = kDownRowsPerPage / 16;                           // 2
constexpr uint32_t kDownPageBytes = page_bytes(kDownPageTiles, kDenseFrGroups); // 30464
constexpr int kDownPages = kH / kDownRowsPerPage;                               // 224
constexpr int kDownPagesPerCta = 2; // one CTA = 64 output rows = one reduce-scatter record group c'
constexpr int kDownRowsPerCta = kDownPagesPerCta * kDownRowsPerPage; // 64
constexpr int kDownCtas = kH / kDownRowsPerCta;                      // 112
constexpr int kCprimePerOwner = kOwnerRows / kDownRowsPerCta; // 7 record groups per owner slice
static_assert(kDownPages == kDownCtas * kDownPagesPerCta && kOwnerRows % kDownRowsPerCta == 0,
              "Down page map");
constexpr int kDownGroupsPerWarp =
    kDenseFrGroups / 4; // 7: the four warps of a tile split K into quarters

// ---------------------------------------------------------------------------
// Shared-memory page ring: 4 slots of one page each (both page kinds are 30464 B)
// ---------------------------------------------------------------------------
constexpr int kRingSlots = 4;
constexpr uint32_t kRingSlotBytes = kGuPageBytes; // 30464 = 238 x 128
static_assert(kDownPageBytes <= kRingSlotBytes && kGuPageBytes <= kRingSlotBytes,
              "every page fits one ring slot");
static_assert((kRingSlotBytes & 127u) == 0u, "ring slots are 128-B aligned");
constexpr uint32_t kRingBytes = kRingSlots * kRingSlotBytes; // 121856

// ---------------------------------------------------------------------------
// Exchange records: 16 B, st/ld.relaxed.sys.b128 (single-copy atomic: payload and tag observed
// together).
//   reduce-scatter (inbox1): per (source, 64-row group, token) eight octets of 8 BF16 (the last
//   sign bit replaced by a 1-bit phase tag) and one b64 sign / epoch word in a separate metadata
//   plane; all-gather (inbox2): per (owner, token) a 2048-B home with two 56-octet planes (hidden,
//   output) and seven b64 sign / epoch words. Layout and helpers in dense_mlp_ag.cuh.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Per-rank arena (one VMM fabric allocation, mapped by every peer). Byte offsets.
// ---------------------------------------------------------------------------
namespace arena {
constexpr size_t kCounters = 0x000000; // 64 x 128 B monotonic counters
constexpr size_t kCounterLine = 128;
constexpr size_t kEpoch = 0x002000;  // u32[kGrid] per-CTA launch counters
constexpr size_t kStamps = 0x002400; // u32[64] reserved (unused by this kernel)
constexpr size_t kXq =
    0x004000; // four compact page-major Qmx(n) images, one live row and adjacent scales
constexpr size_t kXqPageStride = size_t(kQ) * (kGuPageK + 16) + size_t(kGuPageGroups) * kQ * 2;
constexpr size_t kXqScales =
    kXq + size_t(kQ) * (kGuPageK + 16); // page 0 u16 [56][1]; other pages use kXqPageStride
constexpr size_t kAct = 0x013000; // bf16 [kQCap][kDenseFr] activation a (GU -> Down), one BF16
constexpr size_t kInbox1 =
    0x020000; // live RS pairs [2 parity][16 src][7 cp][1 tok][32 x8B] (dense_mlp_ag.cuh)
constexpr size_t kInbox2 = 0x070000;     // live AG pairs [2 parity][16 owner][1 tok][224 x8B]
constexpr size_t kArenaBytes = 0x200000; // 2 MiB (VMM rounds to its granularity)
static_assert(kEpoch + size_t(kGrid) * 4 <= kStamps && kStamps + 64 * 4 <= kXq,
              "epoch counters and stamps fit");
static_assert(kXq + size_t(kGuPages) * kXqPageStride <= kAct,
              "all padded xq pages and decoded scales fit");
static_assert(kAct + size_t(kQCap) * kDenseFr * 2 <= kInbox1, "activation image fits");
} // namespace arena

// Counter ids (u32 index of the 128 B line inside arena::kCounters). Monotonic; wait target =
// arrivals x epoch.
enum CounterId : int {
  kCntNorm = 0, // reserved; no public NORM role executes
  kCntGu = 1,   // kGuTiles arrivals per epoch: GU tile published its8 live BF16 activation channels
  kCntCount = 64,
};

// ---------------------------------------------------------------------------
// Kernel arguments
// ---------------------------------------------------------------------------
struct DenseMlpArgs {
  int rank;
  uint8_t *peers[kWorld];  // arena bases (peers[rank] == local)
  const __nv_bfloat16 *attn_out; // [kQ][kH] attention output of this call (complete on every rank)
  const __nv_bfloat16 *residual_in; // [kQ][kH] attn_residual_out of this call
  const __nv_bfloat16 *norm_weight; // [kH] raw Gemma weight of post_attention_layernorm
  const uint8_t *gu_pages;   // [kGuTotalPages][kGuPageBytes] MXFP8 mode-1 pages (setup, lossless)
  const uint8_t *down_pages; // [kDownPages][kDownPageBytes] MXFP8 mode-0 pages (setup, lossless)
  __nv_bfloat16 *hidden_states; // [kQ][kH] = B(sum_r FP32(Tb_r)), identical bytes on every rank
  __nv_bfloat16 *residual_out;  // [kQ][kH] = B(RN(FP32(attn_out) + FP32(residual))), bit-exact
  __nv_bfloat16 *output;        // [kQ][kH] = B(RN(FP32(hidden_states) + FP32(residual_out)))
};
static_assert(sizeof(DenseMlpArgs) == 200, "DenseMlpArgs ABI");

} // namespace m3
