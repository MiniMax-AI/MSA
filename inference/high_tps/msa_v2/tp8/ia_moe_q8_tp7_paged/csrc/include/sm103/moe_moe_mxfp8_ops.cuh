#pragma once
#include "fused.cuh"
#include "moe_m3_mma.cuh"
#include "moe_m3_quant.cuh"
#include "moe_m3_ring.cuh"

namespace m3moe {
namespace moe {

constexpr uint32_t kBigOff = 0;
constexpr uint32_t kActStride = kH + 16;
constexpr uint32_t kActScaleOff = kQCap * kActStride;
constexpr uint32_t kBigBytes = kActScaleOff + kG * kQCap * 2;
constexpr uint32_t kFoldOff = kBigOff + kBigBytes;
constexpr int kFoldRowsCap = 72; // shared GU: 4 tiles x 16 rows + 4 pad rows per (warp, token)
constexpr uint32_t kFoldBytes = kConsumerWarps * kQCap * kFoldRowsCap * 4;
constexpr uint32_t kRouteOff = kFoldOff + kFoldBytes;
constexpr uint32_t kRouteBytes = 2048;
constexpr uint32_t kRedOff = kRouteOff + kRouteBytes;
constexpr uint32_t kXsRawOff = kRedOff + 256;
constexpr uint32_t kScratchBytes = kXsRawOff + kQCap * kG;
constexpr uint32_t kRingOff = kScratchBytes;
// NVFP4 routed ring: kNvSlots slots of one NVFP4 item (GU page or Down item, 23040 B) from the
// ring's start (the MXFP8 ring keeps kRingSlots slots of kRingSlotBytes), with their own full
// barriers (the routed CTA's NVFP4 ring view), scale / MMA barriers and TMEM SFA banks.
constexpr int kNvSlots = 6;
constexpr uint32_t kNvSlotBytes = kGuPage4Bytes;
constexpr uint32_t kNvRingBytes = uint32_t(kNvSlots) * kNvSlotBytes;
constexpr uint32_t kDynamicSmemBytes =
    kRingOff + (kNvRingBytes > kRingBytes ? kNvRingBytes : kRingBytes);
static_assert((kRingOff & 127u) == 0u && kDynamicSmemBytes <= 232448,
              "dynamic smem fits sm_100/103");
static_assert((kXsRawOff & 15) == 0 && (kQCap * kG) % 16 == 0 && (kActStride & 15) == 0,
              "bulk-copy destinations are 16-B aligned");

constexpr int kRouterActStride = kRouterK * 2 + 16;
constexpr uint32_t kRouterActBytes = uint32_t(kQCap) * kRouterActStride;
constexpr uint32_t kRouteKeyOff = uint32_t(kQCap) * kExperts * 4;
constexpr int kWarpRouteCandidates = kConsumerWarps * kTopExperts;
constexpr uint32_t kWarpRouteIdOff = kRouteKeyOff + kWarpRouteCandidates * 4;
static_assert(kWarpRouteCandidates == 32 &&
                  kWarpRouteIdOff + kWarpRouteCandidates * 4 <= kRouterActBytes,
              "one candidate per merge lane; local route scratch fits");

constexpr uint32_t kRouterRawRowBytes = uint32_t(kRouterK) * 2;
constexpr uint32_t kRouterRawPairStride = 2 * kRouterRawRowBytes + 16;
constexpr uint32_t kRouterRawXOff = kBigOff;
constexpr uint32_t kRouterRawResOff = kRouterRawXOff + kRouterRawRowBytes;
constexpr uint32_t kRouterRawGammaOff = kRouterRawXOff + kQCap * kRouterRawPairStride;
static_assert(kRouterRawGammaOff + kRouterRawRowBytes <= kBigBytes &&
                  (kRouterRawRowBytes % 16) == 0 && (kRouterRawPairStride % 16) == 0 &&
                  ((kRouterRawPairStride / 4) % 32) == 4,
              "router raw rows fit the big region, 16-B bulk granules, bank-spread token pairs");
constexpr uint32_t kNormXOff = 0;
constexpr uint32_t kNormResOff = uint32_t(kH) * 2;
constexpr uint32_t kNormGammaOff = uint32_t(kH) * 4;
constexpr uint32_t kNormEnd = uint32_t(kH) * 6;
constexpr uint32_t kRoutedGuFoldBytes = kConsumerWarps * (kGuTilesPerExpert / 4) * 16 * 4;
constexpr uint32_t kRoutedXOff = kFoldOff + kRoutedGuFoldBytes;
constexpr uint32_t kRouterUniOff = kFoldOff + uint32_t(kConsumerWarps) * 128u * 4u;
static_assert(kRouterUniOff + uint32_t(kQ) * kRouterTileExperts * 4u <= kRoutedXOff,
              "router uniform-flag exchange sits between the router fold and the routed xq slot");
static_assert(kRouterActBytes <= kBigBytes &&
                  kRouteKeyOff + kWarpRouteCandidates * 4 == kWarpRouteIdOff,
              "router staging / route work fit");
static_assert(kNormEnd <= kBigBytes, "NORM rows fit the big region");
static_assert(kRoutedXOff + arena::kXq4Stride <= kRouteOff,
              "the NVFP4 token row fits the routed xq slot");
static_assert(kRoutedXOff >= kNormEnd && kRoutedXOff + kH <= kRouteOff && (kRoutedXOff & 15) == 0,
              "routed xq is disjoint from the NORM rows, ROUTE and the routed folds");
static_assert(kRoutedGuFoldBytes >= kConsumerWarps * kQCap * kRouterTileExperts * 4,
              "router fold ends before routed xq");
static_assert(kG == kGuPages * kConsumerWarps * 7 &&
                  kActScaleOff + kGuPages * kConsumerWarps * 16 <= kFoldOff,
              "seven-scale padded panels fit the reserved scale region");
constexpr uint32_t kDownActStride = kMoeActQRowStride;
constexpr uint32_t kDownAScl16Off = kTopExperts * kDownActStride;
constexpr uint32_t kDownRawOff = 6144; // FP32 staging past the eight Qmx rows and their scales
static_assert(kDownRawOff >= kDownAScl16Off + kTopExperts * kRoutedFGroups * 2 &&
                  kDownRawOff + kRoutedF * 4 <= kBigBytes,
              "routed FP32 staging is disjoint from Qmx32 destinations");
constexpr uint32_t kSharedAScl16Off = uint32_t(kQCap) * kDownActStride;
static_assert(kSharedAScl16Off + kRoutedFGroups * kQCap * 2 <= kBigBytes &&
                  kDownAScl16Off + kTopExperts * kRoutedFGroups * 2 <= kBigBytes,
              "Down staging fits");
constexpr int kDownFoldFloats = kConsumerWarps * 16;
constexpr int kDownBatch = 4;
constexpr uint32_t kDownFoldBankBytes = kDownBatch * kDownFoldFloats * 4;
static_assert(2 * kDownFoldBankBytes <= kFoldBytes, "two routed Down fold banks fit");

constexpr int kSharedDownFoldStride = kDownRowsPerPage + 4;
constexpr uint32_t kSharedDownHalfFloats = kQCap * kSharedDownFoldStride;
constexpr uint32_t kSharedDownFoldFloats = 2 * kSharedDownHalfFloats;
static_assert(2 * kSharedDownFoldFloats * 4 <= kFoldBytes, "two shared Down fold banks fit");
static_assert(kTokSlots * kOwnerRows * 4 <= kBigBytes, "OWNER component planes fit");

// Role map of the 148 CTAs: the routed cohort of token t is CTAs 16 t .. 16 t + 15 (selection
// (cta % 16) / 4, slab group cta % 4), independent of the world size; CTAs 128..147 run the shared
// expert's GU (its 80 tiles claimed one at a time from the call's counter, so a CTA that lands late
// takes fewer) and then its Down: the 112 64-row pages of the eight owner slices (page P = 14 Y + p
// is page p of owner slice Y), also claimed one at a time from the call's counter
// (kCntSharedDownClaim) by whichever shared CTA is free; the Down starts on the 80 per-tile epoch
// words of the shared GU (kSharedTileEpochOff), not on the arrival of every shared CTA, so the
// shared roles that land last (after the IA kernel's index queue CTAs exit) neither hold the Down
// back nor take pages once the early CTAs have claimed them all.
constexpr int kCtasPerToken = 16;
constexpr int kTokenDownCtas = kQ * kCtasPerToken;
constexpr int kRoutedGuCtas = kTokenDownCtas;
constexpr int kSharedCtaBase = kTokenDownCtas;
constexpr int kSharedGuCtas = 20;
constexpr int kSharedDownCtas = kSharedGuCtas;
constexpr int kSharedDownPagesAll =
    kWorld * kDownPagesPerSlice; // 112 pages of 64 rows, two K320 halves each
// Protocol state of the shared expert in the arena's free bytes, both internal to this kernel:
// - kCntSharedDownClaim: counter-set-1 line 59 (free), the shared Down page claims of the call:
//   zero between calls like kCntGuSharedClaim (one add per claim; the last claimer to arrive on
//   kCntSharedClaimers (shared_claimers(nv) of them) after its final claims returns both claim
//   words to zero).
// - kSharedTileEpochOff: 80 u32 words in the header gap after the NORM stamps (from the first 128-B
//   boundary after the stamps; the padding before kActRouted): word k = the epoch of the last call
//   whose shared GU tile k has its activations stored (release store after the batch's kAct stores
//   and the consumer barrier); epoch-tagged, so calls of other request counts in between cannot
//   satisfy a wait.
constexpr int kCntSharedDownClaim = 59;
// - kCntSharedClaimers: counter-set-1 line 61 (free): the claimers of the call that finished their
//   claims (one add each, acq_rel); the one that completes the instance's claimer count returns
//   both claim words and this count to zero, so all three are zero between calls whichever instance
//   ran the slot before.
constexpr int kCntSharedClaimers = 61;
constexpr size_t kSharedTileEpochOff =
    (arena::kStamps + size_t(kMoeStampCount) * 4u + 127u) & ~size_t(127u);
static_assert(
    kCntSharedDownClaim > kCntGuSharedClaim && kCntSharedClaimers > kCntSharedDownClaim &&
        kCntSharedClaimers < kCntCount,
    "the shared Down claim word and the claimer count sit on free lines of the counter set");
static_assert(kSharedTileEpochOff >= arena::kStamps + size_t(kMoeStampCount) * 4u &&
                  (kSharedTileEpochOff & 127u) == 0 &&
                  kSharedTileEpochOff + size_t(kGuTilesPerExpert) * 4u <= arena::kHeaderBytes &&
                  arena::kHeaderBytes == arena::kActRouted,
              "the shared GU tile epoch words fit the header gap after the stamps");
constexpr int kIdleCtaBase = kSharedCtaBase + kSharedGuCtas;
constexpr int kFinalizeParts = kDownPagesPerSlice;
// OWNER: the 14 pages of a token's owner slice on 7 CTAs (two pages each); TAIL: the same 14 parts
// on 7 further CTAs of the cohort.
constexpr int kOwnerCtasPerToken = 7;
constexpr int kPartsPerCta = kFinalizeParts / kOwnerCtasPerToken;
constexpr int kOwnerCtaInToken = kCtasPerToken - kOwnerCtasPerToken;
constexpr int kTailCtaInToken = kOwnerCtaInToken - kOwnerCtasPerToken;
constexpr int kGuSlabTiles = kGuTilesPerExpert / 4;
constexpr int kGuSlabChannels = kGuSlabTiles * 8;
constexpr int kSharedGuBatchTiles = 4;                    // shared GU tiles folded and activated
                                                          // together (the fold's capacity)
constexpr int kRoutedDownPages = kDownPagesPerExpert / 4; // 64-row pages of one sibling group
constexpr int kSharedDownPages = kDownPagesPerSlice * kDownKPages;

__host__ __device__ constexpr bool down_spread_valid() {
  for (int g = 0; g < 4; ++g)
    for (int r = 0; r < kWorld; ++r) {
      uint32_t seen = 0u;
      bool local = false;
      for (int k = 0; k < kRoutedDownPages; ++k) {
        const int p = down_spread_page(g, r, k);
        if (p < 0 || p >= kDownPagesPerExpert || (p & 3) != g || ((seen >> (p >> 2)) & 1u) != 0u)
          return false;
        seen |= 1u << (p >> 2);
        if (local && p / kDownPagesPerSlice != r)
          return false;
        local = local || p / kDownPagesPerSlice == r;
      }
      if (!local || seen != (1u << kRoutedDownPages) - 1u)
        return false;
    }
  return true;
}
static_assert(kRoutedDownPages == 28 && kDownPagesPerSlice == 14 && kDownPagesPerExpert == 112,
              "28 spread pages per sibling over 8 x 14 owner pages");
static_assert(down_spread_valid() && down_spread_page(0, 0, 0) == 16 &&
                  down_spread_page(0, 0, 23) == 108 && down_spread_page(0, 0, 24) == 0 &&
                  down_spread_page(0, 0, 27) == 12 && down_spread_page(3, 7, 0) == 3 &&
                  down_spread_page(3, 7, 27) == 111 && down_spread_page(1, 3, 0) == 57 &&
                  down_spread_page(1, 3, 27) == 53 && down_spread_page(2, 7, 0) == 2 &&
                  down_spread_page(2, 7, 27) == 110,
              "spread order: a permutation of the sibling's pages, owners rank + 1 .. rank - 1, "
              "local block last");
static_assert(kIdleCtaBase == kGrid && kSharedDownCtas <= kSharedGuCtas && kTailCtaInToken >= 0 &&
                  kPartsPerCta * kOwnerCtasPerToken == kFinalizeParts && kPartsPerCta == 2,
              "role map fills the grid: 128 routed + 20 shared CTAs, two owner pages per CTA");
static_assert(kRouterCtas + kQ <= kTokenDownCtas,
              "router jobs land on token-cohort CTAs only (never on shared CTAs)");
static_assert(kQ * kTopExperts * 4 == kRoutedGuCtas && kGuSlabTiles * 4 == kGuTilesPerExpert,
              "GU slabs cover the cohort");
static_assert(
    kSharedGuBatchTiles * 16 + 4 <= kFoldRowsCap &&
        kQ * kSharedGuBatchTiles * 8 <= kConsumerThreads,
    "a shared GU batch's fold rows fit and one epilogue thread serves each (token, channel)");
static_assert(kRoutedDownPages % kDownBatch == 0 && kDownBatch == kTopExperts &&
                  kRingSlots >= kDownBatch,
              "four-page routed Down batches (the first batch fits one ring cycle)");
static_assert(kFinalizeParts * kMoeAgPacketRecPerPage == kMoeAgRecPerTok,
              "page-aligned finalize packets cover the record stream");

__host__ __device__ constexpr int router_job(int cta) {
  return (cta >= kQ && cta < kRouterCtas)                 ? cta
         : (cta >= kRouterCtas && cta < kRouterCtas + kQ) ? cta - kRouterCtas
                                                          : -1;
}
// NORM of token t on the routed role t (token 0's cohort, locals 0..7: no router job, no OWNER
// role): the NORM runs before the role's route; under NVFP4 the role takes its route right after
// releasing the token's NVFP4 row and runs the MXFP8 image / NORM stamp after it
// (norm_token_image), so its GU starts with its cohort's.
__host__ __device__ constexpr int norm_job(int cta) { return cta < kQ ? cta : -1; }
static_assert(kQ <= kOwnerCtaInToken && kQ <= kRouterCtas && norm_job(kQ) == -1 &&
                  norm_job(kQ - 1) == kQ - 1,
              "the NORM roles are routed roles of token 0 without a router job or an OWNER part");
// Role of hardware block b: the identity. The lowest block ids are scheduled first onto the SMs the
// predecessor kernel releases first (blocks 0..7: the NORM roles), the highest last: in the stack
// at long histories the predecessor's last ~20 CTAs hold their SMs ~7-25 us past its all-gather
// publish, so blocks 128..147 carry the 20 shared-expert roles, whose GU tiles and Down pages are
// claimed dynamically by whichever shared CTA is resident, and every routed role (all on the
// critical path of their token) lands on blocks 0..127.
__host__ __device__ constexpr int role_of_block(int b) { return b; }
static_assert(role_of_block(3) == 3 && role_of_block(kSharedCtaBase + 5) == kSharedCtaBase + 5 &&
                  norm_job(role_of_block(0)) == 0 && role_of_block(kGrid - 1) == kGrid - 1,
              "the block-to-role map is a permutation; blocks 0..7 run the NORMs");
__host__ __device__ constexpr int gu_selection(int cta) { return (cta % kCtasPerToken) / 4; }
__host__ __device__ constexpr int gu_slab(int cta) { return cta % 4; }
__host__ __device__ constexpr int finalize_rec0(int part) { return part * kMoeAgPacketRecPerPage; }

struct Route {
  int ids[kQCap][kTopExperts];
  float w[kQCap][kTopExperts];
  int uniform; // every token's router logits are bitwise equal (token-batched routed path)
};
static_assert(sizeof(Route) <= kRouteBytes, "route fits");
constexpr uint32_t kDownSgOff = kRouteOff + 1024;
static_assert(sizeof(Route) <= 1024 && kDownSgOff + 4 <= kRouteOff + kRouteBytes,
              "FC2 multiplier slot");

// Shared-expert start offset (globaltimer hold of the shared roles' consumers after entry): their
// weight stream does not compete with the routed roles' NORM / router / route chain and first GU
// pages; the shared expert keeps several microseconds of slack behind the routed experts. Timing
// only: the shared work, its operands and its results are unchanged.
constexpr uint32_t kSharedStartHoldNs = 0u;
__device__ __forceinline__ void shared_start_hold() {
  uint64_t t0, t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  do {
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  } while (t - t0 < kSharedStartHoldNs);
}
// Per-token NVFP4-row ready words (sparse layers): line kCntXq4Ready + t of the call's counter set
// (the unused lines 0..31 of set 1 are free arena bytes) holds the epoch of the call whose NORM of
// token t has stored its kXq4 row and its Y row; written by st.release.gpu after a consumer barrier
// and fence.proxy.async.global (norm_token), read by the routed CTAs' xq issue (relaxed poll for
// this call's epoch + fence.acquire.gpu). Epoch-tagged: an older call's value is never this call's
// epoch.
constexpr int kCntXq4Ready = 0;
static_assert(kCntXq4Ready + kQCap <= 32 && kCntXq4Ready + kQCap <= int(kCntNorm),
              "the xq4-ready words sit on the free counter lines 0..31, one 128-B line per token");
__device__ __forceinline__ uint32_t *xq4_ready_word(uint8_t *arena, int t) {
  return Counter::at(arena, kCntXq4Ready + t).word;
}

__device__ __forceinline__ void counter_spin8(uint8_t *arena, int id, uint32_t target) {
  const Counter c = Counter::at(arena, id);
  while (!c.reached(target))
    __nanosleep(8);
  fence_acquire_gpu();
}
__device__ __forceinline__ uint32_t atom_add_acq_rel_gpu(uint32_t *a, uint32_t v) {
  uint32_t old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(old)
               : "l"(a), "r"(v)
               : "memory");
  return old;
}
__device__ __forceinline__ void wait_norm_token(uint8_t *arena, int t, uint32_t epoch) {
  const Stamp ready = Stamp::at(arena, norm_token_stamp(t));
  while (!ready.ready(epoch))
    __nanosleep(8);
  fence_acquire_gpu();
}

__device__ __forceinline__ void fence_proxy_async_global() {
  asm volatile("fence.proxy.async.global;" ::: "memory");
}

__device__ __forceinline__ uint32_t ue8m0_pair_to_bf16x2(uint32_t v) {
  uint32_t out;
  const uint16_t packed = uint16_t(v);
  asm volatile("cvt.rn.bf16x2.ue8m0x2 %0, %1;" : "=r"(out) : "h"(packed));
  return out;
}
__device__ __forceinline__ uint32_t ue8m0_byte_to_bf16_bits(uint32_t e) {
  return e ? (e << 7) : 0x0040u;
}

__device__ __forceinline__ int mx_exponent_f32_value(float amax) {
  const uint32_t b = __float_as_uint(amax);
  const int be = int((b >> 23) & 0xffu);
  const uint32_t m = b & 0x7fffffu;
  if (be < 8 || (be == 8 && m <= 0x600000u))
    return -127;
  const int e = (be - 127) - 8 + int(m > 0x600000u);
  return e > 127 ? 127 : e;
}

constexpr int kNormRsReps = arena::kNormRsReps;
__device__ __forceinline__ size_t norm_rs_off(int t, int rep) { return arena::norm_rs_off(t, rep); }
__device__ __forceinline__ void publish_norm_factor(uint8_t *arena, int t, float rs,
                                                    uint32_t epoch) {
  const uint64_t bits = uint64_t(__float_as_uint(rs)) | (uint64_t(epoch) << 32);
#pragma unroll
  for (int r = 0; r < kNormRsReps; ++r) {
    auto *dst = reinterpret_cast<uint64_t *>(arena + norm_rs_off(t, r));
    asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" ::"l"(dst), "l"(bits) : "memory");
  }
}

__device__ __forceinline__ float load_norm_factor_router(const uint8_t *arena, int t,
                                                         uint32_t epoch, int rep) {
  const auto *src = reinterpret_cast<const uint64_t *>(arena + norm_rs_off(t, rep));
  uint64_t bits;
  do {
    asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(bits) : "l"(src) : "memory");
  } while (uint32_t(bits >> 32) != epoch);
  return __uint_as_float(uint32_t(bits));
}
__device__ __forceinline__ float load_norm_factor(const uint8_t *arena, int t, uint32_t epoch,
                                                  int rep) {
  const auto *src = reinterpret_cast<const uint64_t *>(arena + norm_rs_off(t, rep));
  uint64_t bits;
  do {
    asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(bits) : "l"(src) : "memory");
    if (uint32_t(bits >> 32) != epoch)
      __nanosleep(8);
  } while (uint32_t(bits >> 32) != epoch);
  return __uint_as_float(uint32_t(bits));
}

// z = x + r of bf16 words j, j + 1 (lo halves, hi halves as f32x2) and their squares; accumulators
// s0 (word j), s1 (word j + 1) each still take (s + lo^2) + hi^2 in order (scalar __fadd_rn /
// __fmul_rn values, no FTZ).
__device__ __forceinline__ void norm_sum_sq_quad(uint32_t xa, uint32_t xb, uint32_t ra, uint32_t rb,
                                                 float &z0, float &z1, float &z2, float &z3,
                                                 float &s0, float &s1) {
  asm("{ .reg .b64 vxl, vxh, vrl, vrh, vzl, vzh, vql, vqh, vs;\n"
      "  mov.b64 vxl, {%6, %7};\n"
      "  mov.b64 vxh, {%8, %9};\n"
      "  mov.b64 vrl, {%10, %11};\n"
      "  mov.b64 vrh, {%12, %13};\n"
      "  add.rn.f32x2 vzl, vxl, vrl;\n"
      "  add.rn.f32x2 vzh, vxh, vrh;\n"
      "  mul.rn.f32x2 vql, vzl, vzl;\n"
      "  mul.rn.f32x2 vqh, vzh, vzh;\n"
      "  mov.b64 vs, {%4, %5};\n"
      "  add.rn.f32x2 vs, vs, vql;\n"
      "  add.rn.f32x2 vs, vs, vqh;\n"
      "  mov.b64 {%4, %5}, vs;\n"
      "  mov.b64 {%0, %2}, vzl;\n"
      "  mov.b64 {%1, %3}, vzh;\n"
      "}"
      : "=f"(z0), "=f"(z1), "=f"(z2), "=f"(z3), "+f"(s0), "+f"(s1)
      : "f"(bf16_lo(xa)), "f"(bf16_lo(xb)), "f"(bf16_hi(xa)), "f"(bf16_hi(xb)), "f"(bf16_lo(ra)),
        "f"(bf16_lo(rb)), "f"(bf16_hi(ra)), "f"(bf16_hi(rb)));
}

// NVFP4 activation quantization (contract: per-row FP32 scale s = amax / 2688; block scale
// SF = E4M3_RNE_satfinite(blk_amax / 6 / s) per 16; code = E2M1_RNE_satfinite(v / (SF s))),
// evaluated with these exact FP32 operations (the README states them under "NVFP4 routed
// experts"): inv_s = min(RN(1 / s), FLT_MAX) (0 when s = 0),
// SF = E4M3(RN(RN(blk_amax * RN(1/6)) * inv_s)) (0 when blk_amax = 0),
// out = min(RN(1 / RN(SF * s)), FLT_MAX) (0 when SF = 0), code = E2M1(RN(v * out)).
constexpr float kInvNvfp4Range = 1.0f / 2688.0f;
constexpr float kInvE2m1Max = 1.0f / 6.0f;
__device__ __forceinline__ float nvfp4_row_scale(float amax) {
  return __fmul_rn(amax, kInvNvfp4Range);
}
__device__ __forceinline__ float nvfp4_inv_row_scale(float s) {
  return s > 0.f ? fminf(__frcp_rn(s), 3.4028234663852886e38f) : 0.f;
}
__device__ __forceinline__ uint32_t nvfp4_block_scale(float bmax, float inv_s) {
  return bmax > 0.f ? e4m3_from_f32(__fmul_rn(__fmul_rn(bmax, kInvE2m1Max), inv_s)) : 0u;
}
__device__ __forceinline__ float nvfp4_code_mul(uint32_t sf, float s) {
  const float v = __fmul_rn(e4m3_to_f32(sf), s);
  return v > 0.f ? fminf(__frcp_rn(v), 3.4028234663852886e38f) : 0.f;
}
__device__ __forceinline__ float nvfp4_rcp(float x) {
  float inv;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(x));
  return inv;
}

__device__ __forceinline__ uint32_t nvfp4_static_sf(float bmax, float gs, float &mul) {
  const uint32_t sf = e4m3_from_f32(__fmul_rn(gs, __fmul_rn(bmax, nvfp4_rcp(6.f))));
  mul = sf ? nvfp4_rcp(__fmul_rn(e4m3_to_f32(sf), nvfp4_rcp(gs))) : 0.f;
  return sf;
}

// Eight consecutive values (one half of a 16-block) -> four code bytes as one word.
__device__ __forceinline__ uint32_t nvfp4_codes8(const float *v, float mul) {
  uint32_t w = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j)
    w |= e2m1x2_from_f32_rne(__fmul_rn(v[2 * j], mul), __fmul_rn(v[2 * j + 1], mul)) << (8 * j);
  return w;
}

// NORM's NVFP4 image of n (sparse layers, routed experts): the 224 active threads hold n in 4
// chunks of 8 values (chunk i of thread tid = elements 8 tid + 1792 i .. + 7; thread pairs tid,
// tid ^ 1 share a 16-block), n_amax[i] = max |n| of the chunk. live = false: the NORM's warm pass
// (the same instructions, no global store).
__device__ __forceinline__ void norm_token_nvfp4(uint8_t *arena, int t, const float (&z)[32],
                                                 const float (&n_amax)[4], float *red, int tid,
                                                 int lane, int warp, bool active, bool live) {
  if (active) {
    float m = fmaxf(fmaxf(n_amax[0], n_amax[1]), fmaxf(n_amax[2], n_amax[3]));
    m = warp_max(m);
    if (lane == 0)
      red[8 + warp] = m;
    named_sync(3, kG);
    float amax = red[8];
#pragma unroll
    for (int w = 1; w < kG / 32; ++w)
      amax = fmaxf(amax, red[8 + w]);
    const float s = nvfp4_row_scale(amax), inv_s = nvfp4_inv_row_scale(s);
    uint8_t *row = arena + arena::kXq4 + size_t(t) * arena::kXq4Stride;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float bmax = fmaxf(n_amax[i], __shfl_xor_sync(0xffffffffu, n_amax[i], 1));
      const uint32_t sf = nvfp4_block_scale(bmax, inv_s);
      const int elem0 = 8 * tid + 1792 * i;
      const uint32_t codes = nvfp4_codes8(z + 8 * i, nvfp4_code_mul(sf, s));
      if (live) {
        *reinterpret_cast<uint32_t *>(row + elem0 / 2) = codes;
        if ((tid & 1) == 0)
          row[arena::kXq4ScaleOff + elem0 / 16] = uint8_t(sf);
      }
    }
    if (live && tid == 0)
      *reinterpret_cast<float *>(row + arena::kXq4TokScaleOff) = s;
  }
}

__device__ __forceinline__ void norm_image_publish(uint8_t *arena, uint32_t epoch, int t,
                                                   const float (&z)[32], const float (&n_amax)[4],
                                                   int tid, bool live, bool relay);

// NVFP4 NORM release relay: the two releases of the NORM role (the token's xq4-ready word after the
// NVFP4 row, the NORM stamp + kCntNorm after the MXFP8 image) are executed by producer warp 11 of
// the role (idle until its RS emitter waits for the route), so the consumers run on into the image
// and the route without waiting for the release fences. Hand-over per release: every consumer
// thread executes bar.arrive on the named barrier after its stores (Y row and kXq4 row before
// kNormRelayXq4Bar; the MXFP8 image before kNormRelayStampBar), warp 11 executes bar.sync on it (an
// arrive synchronizes with the sync of the same barrier phase), then lane 0 issues the proxy fence
// and the release.
// Each barrier completes once per call (288 = the 256 consumer threads + warp 11); the live pass
// alone arrives on them.
constexpr int kNormRelayXq4Bar = 13;
constexpr int kNormRelayStampBar = 14;
constexpr int kNormRelayThreads = kConsumerThreads + 32;
__device__ __forceinline__ void named_arrive(int id, int threads) {
  asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(threads) : "memory");
}
__device__ __forceinline__ void norm_release_relay(uint8_t *arena, const uint32_t *epoch_word,
                                                   int t, int lane);
// nv: the NVFP4 kernel instance (kNvfp4 of moe_body, a constant in every caller of these ops);
// NORM then writes the NVFP4 image of n next to the MXFP8 one.
// live = false is the NORM's warm pass (moe_body runs it while the token's all-gather records have
// not arrived): the same instructions with every global store / publish / arrival and both row
// waits skipped, the residual and gamma reads redirected to the x staging region (idle before
// norm_row, no concurrent writer), so the real pass runs from a warm instruction cache. Every
// barrier is executed in both passes by the same threads.
__device__ __forceinline__ void norm_token(const MoeArgsMx &a, uint8_t *arena,
                                           const uint32_t *epoch_word, int t, uint8_t *smem,
                                           int tid, int lane, int warp, uint32_t nin_bar_s, bool nv,
                                           bool live) {
  float *red = reinterpret_cast<float *>(smem + kRedOff);
  const bool active = tid < kG;
  const uint32_t res_off = live ? kNormResOff : kNormXOff,
                 gamma_off = live ? kNormGammaOff : kNormXOff;
  float gamma_one[32];

  float z[32];
  float zsq[4] = {0.f, 0.f, 0.f, 0.f};
  if (live)
    mbar_wait(nin_bar_s + 8, 0);
  if (active) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int elem0 = 8 * tid + 1792 * i;
      const uint4 x = *reinterpret_cast<const uint4 *>(smem + kNormXOff + elem0 * 2);
      const uint4 r = *reinterpret_cast<const uint4 *>(smem + res_off + elem0 * 2);
      const uint32_t xw[4] = {x.x, x.y, x.z, x.w}, rw[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
      for (int j = 0; j < 4; j += 2)
        norm_sum_sq_quad(xw[j], xw[j + 1], rw[j], rw[j + 1], z[8 * i + 2 * j], z[8 * i + 2 * j + 1],
                         z[8 * i + 2 * j + 2], z[8 * i + 2 * j + 3], zsq[j], zsq[j + 1]);
    }
  }
  if (active) {
    float ss = __fadd_rn(__fadd_rn(zsq[0], zsq[1]), __fadd_rn(zsq[2], zsq[3]));
    ss = warp_sum(ss);
    if (lane == 0)
      red[warp] = ss;
    named_sync(3, kG);
    if (tid == 0) {

      static_assert(kG / 32 == 7, "seven active NORM warps");
      const float r0 = red[0], r1 = red[1], r2 = red[2], r3 = red[3], r4 = red[4], r5 = red[5],
                  r6 = red[6];
      const float sum = __fadd_rn(__fadd_rn(__fadd_rn(r0, r4), __fadd_rn(r2, r6)),
                                  __fadd_rn(__fadd_rn(r1, r5), r3));
      constexpr float kInvH = 1.0f / float(kH);
      const float mean = __fmul_rn(sum, kInvH);
      {
        const float factor = gemma_rs_mean(mean, kRmsNormEps);
        red[32] = factor;
        if (live)
          publish_norm_factor(arena, t, factor, epoch_get(epoch_word));
      }
    }

    // The residual row Y = bf16(z) goes to global memory directly from the registers. The stamp
    // release publishes these stores to the next layers' readers (whose acquire is followed by a
    // proxy fence before their bulk reads): consumer tid 0 after the consumer barrier (MXFP8), or
    // producer warp 11 after every consumer thread's arrive (NVFP4, norm_release_relay).
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int elem0 = 8 * tid + 1792 * i;
      const uint4 y = make_uint4(
          pack_bf16x2(z[8 * i], z[8 * i + 1]), pack_bf16x2(z[8 * i + 2], z[8 * i + 3]),
          pack_bf16x2(z[8 * i + 4], z[8 * i + 5]), pack_bf16x2(z[8 * i + 6], z[8 * i + 7]));
      if (live)
        *reinterpret_cast<uint4 *>(a.residual_out + size_t(t) * kH + elem0) = y;
    }
    named_sync(3, kG); // red[32] (the factor) is visible to the active threads
  }

  if (live)
    mbar_wait(nin_bar_s + 16, 0);
  if (active) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int elem0 = 8 * tid + 1792 * i;
      const uint4 gv = *reinterpret_cast<const uint4 *>(smem + gamma_off + elem0 * 2);
      const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        gamma_one[8 * i + 2 * j] = __fadd_rn(1.f, bf16_lo(gw[j]));
        gamma_one[8 * i + 2 * j + 1] = __fadd_rn(1.f, bf16_hi(gw[j]));
      }
    }
  }
  const float rs = red[32];
  float n_amax[4] = {0.f, 0.f, 0.f, 0.f};
  if (active) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint32_t nw[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float n0 = __fmul_rn(__fmul_rn(z[8 * i + 2 * j], rs), gamma_one[8 * i + 2 * j]);
        const float n1 =
            __fmul_rn(__fmul_rn(z[8 * i + 2 * j + 1], rs), gamma_one[8 * i + 2 * j + 1]);
        nw[j] = pack_bf16x2(n0, n1);
        z[8 * i + 2 * j] = bf16_lo(nw[j]);
        z[8 * i + 2 * j + 1] = bf16_hi(nw[j]);
        n_amax[i] = fmaxf(n_amax[i], fmaxf(fabsf(z[8 * i + 2 * j]), fabsf(z[8 * i + 2 * j + 1])));
      }
      // NVFP4: the BF16 row n, chunk i of this thread, into the stash that norm_token_image reloads
      // (res_off: the residual row's own elements of this thread, read above and dead now; in the
      // warm pass the x staging region, which has no concurrent writer).
      if (nv)
        *reinterpret_cast<uint4 *>(smem + res_off + (8 * tid + 1792 * i) * 2) =
            make_uint4(nw[0], nw[1], nw[2], nw[3]);
    }
  }

  const uint32_t epoch = epoch_get(epoch_word);
  // Sparse layers: the NVFP4 row (the routed experts' B operand) first, released on its own
  // per-token word so the routed CTAs load it without waiting for the MXFP8 image and the stamp;
  // producer warp 11 releases it once every consumer thread has arrived after its kXq4 stores and
  // (earlier, before the factor barrier) its Y-row stores. The MXFP8 image and the stamp follow in
  // norm_token_image, which the NORM role runs right after, before its route.
  if (nv) {
    norm_token_nvfp4(arena, t, z, n_amax, red, tid, lane, warp, active, live);
    // Live pass: the release of the xq4-ready word goes to producer warp 11 (norm_release_relay)
    // behind this arrive; the consumers do not wait for it. The warm pass keeps the consumer
    // barrier (no release).
    if (live)
      named_arrive(kNormRelayXq4Bar, kNormRelayThreads);
    else
      consumer_sync();
    return;
  }
  norm_image_publish(arena, epoch, t, z, n_amax, tid, live, false);
}

// The MXFP8 image of n (the shared expert's and the MXFP8 routed experts' operand) and the NORM
// stamp / kCntNorm publication of token t, all consumer threads (the image by the kG active ones).
// relay (NVFP4 NORM roles): the live pass hands the stamp / kCntNorm release to producer warp 11
// (norm_release_relay) through kNormRelayStampBar; otherwise tid 0 releases after the consumer
// barrier.
__device__ __forceinline__ void norm_image_publish(uint8_t *arena, uint32_t epoch, int t,
                                                   const float (&z)[32], const float (&n_amax)[4],
                                                   int tid, bool live, bool relay) {
  const bool active = tid < kG;
  if (active) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float amax = fmaxf(n_amax[i], __shfl_xor_sync(0xffffffffu, n_amax[i], 2));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
      const int e = mx_exponent_bf16_value(amax);
      const float mul = mx_scale_mul(e);
      const uint32_t mask = qmx_payload_mask(e);
      uint32_t words[2];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int z0 = 8 * i + 4 * j;
        const uint32_t p01 = e4m3x2_from_f32(__fmul_rn(z[z0], mul), __fmul_rn(z[z0 + 1], mul));
        const uint32_t p23 = e4m3x2_from_f32(__fmul_rn(z[z0 + 2], mul), __fmul_rn(z[z0 + 3], mul));
        words[j] = (p01 | (p23 << 16)) & mask;
      }
      const int group = 56 * i + (tid >> 2), quarter = tid & 3;

      uint32_t *dst =
          reinterpret_cast<uint32_t *>(arena + arena::kXq + size_t(t) * kH + group * 32);
      const int word = 4 * (quarter & 1) + (quarter >> 1);
      if (live) {
        dst[word] = words[0];
        dst[word + 2] = words[1];
        if (quarter == 0)
          arena[arena::kXqScales + size_t(t) * kG + group] = uint8_t(mx_scale_byte(e));
      }
    }
  }

  if (relay && live) {
    named_arrive(kNormRelayStampBar, kNormRelayThreads); // warp 11 releases after every
                                                         // thread's image stores
    return;
  }
  consumer_sync();
  if (live && tid == 0) {
    fence_proxy_async_global(); // the release follows the Y
                                // store across the barrier
    // One release fence for both publications (the token's NORM stamp and its kCntNorm arrival):
    // each relaxed write below forms a release pattern with it, ordering every store the consumer
    // barrier above made visible to this thread (Y row, NVFP4 row, image). A st.release followed by
    // a red.release fenced twice, and the second fence waited for the stamp store to be
    // acknowledged before the counter arrival could leave.
    fence_acq_rel_gpu();
    st_relaxed_gpu(Stamp::at(arena, norm_token_stamp(t)).word, epoch);
    red_relaxed_gpu_add(Counter::at(arena, kCntNorm).word, 1u);
  }
}

// NVFP4 NORM, second half (all consumer threads of the NORM role, right after norm_token and before
// its route): the BF16 row n of token t back from the stash norm_token wrote (each thread its own
// elements, so program order covers the reload), max |n| per chunk recomputed from it, then the
// MXFP8 image and the NORM stamp / kCntNorm publication (handed to producer warp 11). live =
// false: the warm pass (stash in the x staging region).
__device__ __forceinline__ void norm_token_image(uint8_t *arena, const uint32_t *epoch_word, int t,
                                                 uint8_t *smem, int tid, bool live) {
  const uint32_t stash = live ? kNormResOff : kNormXOff;
  float z[32];
  float n_amax[4] = {0.f, 0.f, 0.f, 0.f};
  if (tid < kG) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint4 v = *reinterpret_cast<const uint4 *>(smem + stash + (8 * tid + 1792 * i) * 2);
      const uint32_t nw[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        z[8 * i + 2 * j] = bf16_lo(nw[j]);
        z[8 * i + 2 * j + 1] = bf16_hi(nw[j]);
        n_amax[i] = fmaxf(n_amax[i], fmaxf(fabsf(z[8 * i + 2 * j]), fabsf(z[8 * i + 2 * j + 1])));
      }
    }
  } else {
#pragma unroll
    for (int k = 0; k < 32; ++k)
      z[k] = 0.f;
  }
  norm_image_publish(arena, epoch_get(epoch_word), t, z, n_amax, tid, live, true);
}

// Producer warp 11 of an NVFP4 NORM role (all 32 lanes, before its RS emitter): the two releases
// the consumers hand over (see kNormRelayXq4Bar). Each bar.sync completes after every consumer
// thread's arrive, i.e. after the stores those threads issued before arriving (Y row + kXq4 row;
// then the MXFP8 image); lane 0 then makes them visible to the async proxy of the readers' bulk
// copies and releases at gpu scope: st.release of the token's xq4-ready word; one fence.acq_rel
// for the NORM stamp and the kCntNorm arrival (relaxed writes).
__device__ __forceinline__ void norm_release_relay(uint8_t *arena, const uint32_t *epoch_word,
                                                   int t, int lane) {
  const uint32_t epoch = epoch_get(epoch_word);
  named_sync(kNormRelayXq4Bar, kNormRelayThreads);
  if (lane == 0) {
    fence_proxy_async_global(); // the readers bulk-copy the row (async proxy) after their acquire
    st_release_gpu(xq4_ready_word(arena, t), epoch);
  }
  named_sync(kNormRelayStampBar, kNormRelayThreads);
  if (lane == 0) {
    fence_proxy_async_global();
    fence_acq_rel_gpu();
    st_relaxed_gpu(Stamp::at(arena, norm_token_stamp(t)).word, epoch);
    red_relaxed_gpu_add(Counter::at(arena, kCntNorm).word, 1u);
  }
  __syncwarp();
}

// Warm-pass probe of the NORM of token t (all consumer threads; uniform result through the consumer
// barrier): true while this rank's own all-gather record 0 of the token does not carry the call's
// epoch yet (its IA OWNER publishes the own slot first, the peers' records follow over NVLink),
// i.e. the decode would only poll now. The record is epoch-tagged (16-B single-copy-atomic load,
// tag checked): a pre-wait read the early trigger allows.
__device__ __forceinline__ bool norm_warm_probe(const MoeArgsMx &a, const uint32_t *epoch_word,
                                                int t, int tid) {
  bool idle = true;
  if (tid == 0) {
    const uint32_t e = epoch_get(epoch_word);
    uint64_t lo, hi;
    ld_rec(a.ia_arena + ia::inbox2_off(e, a.rank, t, 0), lo, hi);
    idle = uint32_t(hi >> 32) != e;
  }
  return consumer_sync_and(1, idle);
}

__device__ __forceinline__ void router_record_store(uint64_t *dst, float value, uint32_t epoch) {
  const uint64_t bits = uint64_t(__float_as_uint(value)) | (uint64_t(epoch) << 32);
  asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" ::"l"(dst), "l"(bits) : "memory");
}

constexpr unsigned kCohortPollHoldNs = 0;
__device__ __forceinline__ void router_record_load_pair(const uint64_t *src, uint64_t &r0,
                                                        uint64_t &r1) {
  asm volatile("{ .reg .b128 r; ld.relaxed.gpu.global.b128 r, [%2]; mov.b128 {%0, %1}, r; }"
               : "=l"(r0), "=l"(r1)
               : "l"(src)
               : "memory");
}
constexpr uint32_t kRouterUniTag =
    0x80000000u; // tag = epoch ^ (uniform ? bit 31 : 0); flag = (tag ^ epoch) & bit 31
// src: the token's split-0 records of experts e0, e0 + 1 (arena::router_part_off: the token's four
// split planes follow each other, kPlane records apart).
__device__ __forceinline__ void router_record_sums_pair(const uint64_t *src, uint32_t epoch,
                                                        float (&logits)[2], bool &uni, bool nv) {
  constexpr int kPlane = kExperts;
  uint64_t records[2][4];
#pragma unroll
  for (int split = 0; split < 4; ++split)
    router_record_load_pair(src + split * kPlane, records[0][split], records[1][split]);
  bool missing;
  do {
    missing = false;
#pragma unroll
    for (int split = 0; split < 4; ++split) {
      if (((uint32_t(records[0][split] >> 32) ^ epoch) & ~kRouterUniTag) != 0u ||
          ((uint32_t(records[1][split] >> 32) ^ epoch) & ~kRouterUniTag) != 0u) {
        router_record_load_pair(src + split * kPlane, records[0][split], records[1][split]);
        missing = true;
      }
    }

  } while (missing);
  // The NVFP4 kernel has no token-uniform path: its records carry the bare epoch tag and uni is
  // left as the caller set it.
  if (!nv) {
#pragma unroll
    for (int split = 0; split < 4; ++split)
      uni = uni && ((uint32_t(records[0][split] >> 32) ^ epoch) &
                    (uint32_t(records[1][split] >> 32) ^ epoch) & kRouterUniTag) != 0u;
  }
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    logits[it] = __fadd_rn(__fadd_rn(__fadd_rn(__uint_as_float(uint32_t(records[it][0])),
                                               __uint_as_float(uint32_t(records[it][1]))),
                                     __uint_as_float(uint32_t(records[it][2]))),
                           __uint_as_float(uint32_t(records[it][3])));
  }
}

// z = x + r of a bf16 pair and (1 + gamma) of a bf16 pair, each one add.rn.f32x2 kept as its 64-bit
// register pair (low word = lo half), so the post-factor step below takes them without unpack /
// repack copies.
__device__ __forceinline__ uint64_t router_sum_pair_f32(uint32_t x, uint32_t r) {
  uint64_t z;
  asm volatile("{ .reg .b64 vx, vr;\n"
               "  mov.b64 vx, {%1, %2};\n"
               "  mov.b64 vr, {%3, %4};\n"
               "  add.rn.f32x2 vx, vx, vr;\n"
               "  mov.b64 %0, vx;\n"
               "}"
               : "=l"(z)
               : "f"(bf16_lo(x)), "f"(bf16_hi(x)), "f"(bf16_lo(r)), "f"(bf16_hi(r)));
  return z;
}
__device__ __forceinline__ uint64_t router_gamma_pair_f32(uint32_t g) {
  uint64_t gp;
  asm volatile("{ .reg .b64 vg, vone;\n"
               "  mov.b64 vg, {%1, %2};\n"
               "  mov.b64 vone, 0x3f8000003f800000;\n"
               "  add.rn.f32x2 vg, vg, vone;\n"
               "  mov.b64 %0, vg;\n"
               "}"
               : "=l"(gp)
               : "f"(bf16_lo(g)), "f"(bf16_hi(g)));
  return gp;
}
// bf16x2 bits of (z * rs) * gamma: two mul.rn.f32x2 and one cvt.rn.bf16x2.f32 (hi, lo) in one
// statement on the 64-bit pairs; rs2 = {rs, rs} is formed once per thread.
__device__ __forceinline__ uint32_t router_apply_pack(uint64_t z, uint64_t gp, uint64_t rs2) {
  uint32_t b;
  asm("{ .reg .b64 vn, vg, vs;\n"
      "  .reg .f32 nlo, nhi;\n"
      "  mov.b64 vn, %1;\n"
      "  mov.b64 vg, %2;\n"
      "  mov.b64 vs, %3;\n"
      "  mul.rn.f32x2 vn, vn, vs;\n"
      "  mul.rn.f32x2 vn, vn, vg;\n"
      "  mov.b64 {nlo, nhi}, vn;\n"
      "  cvt.rn.bf16x2.f32 %0, nhi, nlo;\n"
      "}"
      : "=r"(b)
      : "l"(z), "l"(gp), "l"(rs2));
  return b;
}

__device__ __forceinline__ void router_b_frags(uint8_t *smem, const uint8_t *arena, uint32_t epoch,
                                               int rep, int warp, int lane, uint32_t ract_bar_s,
                                               uint32_t (&b0)[2][7], uint32_t (&b1)[2][7]) {
  static_assert(kQ == 8 && kRouterTileExperts == 16, "one MMA column per live token");
  // NORM-factor record load issued before the residual-row wait: a late-landing router CTA's row
  // copies and this round trip overlap instead of following each other (tag-checked below, polled
  // if not this call's).
  uint64_t rs_early = 0;
  if (lane == 0)
    asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];"
                 : "=l"(rs_early)
                 : "l"(reinterpret_cast<const uint64_t *>(arena + norm_rs_off(warp, rep)))
                 : "memory");
  mbar_wait(ract_bar_s, 0);
  const uint32_t raw_s = smem_u32(smem);
  const int tk = lane >> 2;
  const uint32_t xrow = raw_s + kRouterRawXOff + uint32_t(tk) * kRouterRawPairStride;
  uint64_t za[2][7], zb[2][7], ga[2][7], gb[2][7];
#pragma unroll
  for (int p = 0; p < 2; ++p) {
#pragma unroll
    for (int i = 0; i < 7; ++i) {
      const uint32_t kk = uint32_t(p * kRouterPageK + (warp * 7 + i) * 16 + 2 * (lane & 3));
      const uint32_t xo = xrow + kk * 2u;
      const uint32_t go = raw_s + kRouterRawGammaOff + kk * 2u;
      za[p][i] = router_sum_pair_f32(lds_u32(xo), lds_u32(xo + kRouterRawRowBytes));
      zb[p][i] = router_sum_pair_f32(lds_u32(xo + 16u), lds_u32(xo + kRouterRawRowBytes + 16u));
      ga[p][i] = router_gamma_pair_f32(lds_u32(go));
      gb[p][i] = router_gamma_pair_f32(lds_u32(go + 16u));
    }
  }
  float *rs_sm = reinterpret_cast<float *>(smem + kRedOff);
  if (lane == 0)
    rs_sm[warp] = uint32_t(rs_early >> 32) == epoch
                      ? __uint_as_float(uint32_t(rs_early))
                      : load_norm_factor_router(arena, warp, epoch, rep);
  consumer_sync();

  uint64_t rs2;
  asm("mov.b64 %0, {%1, %1};" : "=l"(rs2) : "f"(rs_sm[tk]));
#pragma unroll
  for (int p = 0; p < 2; ++p) {
#pragma unroll
    for (int i = 0; i < 7; ++i) {
      b0[p][i] = router_apply_pack(za[p][i], ga[p][i], rs2);
      b1[p][i] = router_apply_pack(zb[p][i], gb[p][i], rs2);
    }
  }
}

__device__ __forceinline__ void router_store_partial(float *buf, int warp, int lane,
                                                     const float (&acc)[4]) {
  static_assert(kQ == 8 && kRouterTileExperts == 16, "router fold shape");
  const int c = lane & 3, g = lane >> 2;
  const int o = (32 * c + g) ^ (8 * c);
  float *dst = buf + warp * 128;
  dst[o] = acc[0];
  dst[o ^ 16] = acc[1];
  dst[o ^ 8] = acc[2];
  dst[o ^ 24] = acc[3];
}
__device__ __forceinline__ float router_fold_partial(const float *buf, int token, int expert) {
  const int o = (16 * token + expert) ^ (8 * (token >> 1));
  static_assert(kConsumerWarps == 8, "eight warp partials");
  float p[kConsumerWarps];
#pragma unroll
  for (int w = 0; w < kConsumerWarps; ++w)
    p[w] = buf[w * 128 + o];
  return __fadd_rn(__fadd_rn(__fadd_rn(p[0], p[1]), __fadd_rn(p[2], p[3])),
                   __fadd_rn(__fadd_rn(p[4], p[5]), __fadd_rn(p[6], p[7])));
}

__device__ __forceinline__ void router_split(const MoeArgsMx &a, Consumer &cons, uint8_t *arena,
                                             const uint32_t *epoch_word, int cta, int job,
                                             uint8_t *smem, int tid, int lane, int warp,
                                             uint32_t rweight_bar_s, uint32_t ract_bar_s, bool nv) {
  const int tile = job >> 2, split = job & 3;
  static_assert(kRingSlots >= 2, "single-use router prefix occupies two slots");

  uint32_t b0[2][7], b1[2][7];
  router_b_frags(smem, arena, epoch_get(epoch_word), cta, warp, lane, ract_bar_s, b0, b1);

  float accp[2][4] = {};

  float accq[7][4] = {};
  {

    mbar_wait(rweight_bar_s, 0);
    {
      const uint32_t page_s = cons.ring.ring_s;
      uint4 af[7];
#pragma unroll
      for (int i = 0; i < 7; ++i)
        af[i] = router_a_frag(page_s, warp * 7 + i, lane);
#pragma unroll
      for (int i = 0; i < 7; ++i)
        hmma_bf16(accp[i & 1], af[i], b0[0][i], b1[0][i]);
    }
    mbar_wait(rweight_bar_s + 8u, 0);
    {
      const uint32_t page_s = cons.ring.ring_s + kRingSlotBytes;
      uint4 af[7];
#pragma unroll
      for (int i = 0; i < 7; ++i)
        af[i] = router_a_frag(page_s, warp * 7 + i, lane);
#pragma unroll
      for (int i = 0; i < 7; ++i)
        hmma_bf16(accq[i], af[i], b0[1][i], b1[1][i]);
    }
  }
  float acc[4];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const float page1 =
        __fadd_rn(__fadd_rn(__fadd_rn(accq[0][r], accq[1][r]), __fadd_rn(accq[2][r], accq[3][r])),
                  __fadd_rn(__fadd_rn(accq[4][r], accq[5][r]), accq[6][r]));
    acc[r] = __fadd_rn(__fadd_rn(accp[0][r], accp[1][r]), page1);
  }
  float *fold = reinterpret_cast<float *>(smem + kFoldOff);
  router_store_partial(fold, warp, lane, acc);
  // Token-uniform flag from the warp partials, reduced by the fold barrier itself (bar.red.and on
  // barrier 1): lane (g, c) holds tokens 2c, 2c + 1 of experts g, g + 8, so every warp's partials
  // being equal across the eight token columns makes every folded logit of the tile token-uniform
  // (same fold of the same operands). Sufficient, not necessary: a tile flagged 0 only keeps the
  // per-token path. The NVFP4 kernel has no token-uniform path: its fold barrier is the plain
  // bar.sync on barrier 1 (same id and thread count) and its records carry the bare epoch tag.
  bool uni = false;
  if (nv) {
    consumer_sync();
  } else {
    const uint32_t ub0 = __float_as_uint(acc[0]), ub2 = __float_as_uint(acc[2]);
    const uint32_t ur0 = __shfl_sync(0xffffffffu, ub0, lane & ~3),
                   ur2 = __shfl_sync(0xffffffffu, ub2, lane & ~3);
    uni = consumer_sync_and(1, ub0 == ur0 && __float_as_uint(acc[1]) == ur0 && ub2 == ur2 &&
                                   __float_as_uint(acc[3]) == ur2);
  }
  const uint32_t epoch = epoch_get(epoch_word);
  if (tid < kQ * kRouterTileExperts) {
    const int t = tid >> 4, e = tid & 15;
    const float v = router_fold_partial(fold, t, e);
    router_record_store(reinterpret_cast<uint64_t *>(arena + arena::router_part_off(split, t)) +
                            tile * kRouterTileExperts + e,
                        v, epoch ^ (uni ? kRouterUniTag : 0u));
  }
}

__device__ __forceinline__ uint32_t mono_key(float v) {
  uint32_t b = __float_as_uint(v);
  if ((b << 1) == 0u)
    b = 0u;
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ void route_token(const MoeArgsMx &a, uint8_t *arena,
                                            const uint32_t *epoch_word, int t, int cta,
                                            uint8_t *smem, int tid, int lane, int warp,
                                            uint32_t sel_bar_s, bool nv) {

  static_assert(kExperts % 2 == 0 && kExperts / 2 <= kConsumerThreads && (kExperts / 2) % 32 == 0,
                "paired route lanes fill whole warps");
  const int e0 = 2 * tid;
  const bool live = tid < kExperts / 2;
  float bv[2] = {0.f, 0.f};
  if (live) {
    bv[0] = a.bias[e0];
    bv[1] = a.bias[e0 + 1];
  }
  const uint32_t epoch = epoch_get(epoch_word);

  if (router_job(cta) < 0) {
    if (warp == 0 && lane < kQ)
      (void)load_norm_factor(arena, lane, epoch, cta);
    if (warp == 0)
      __nanosleep(kCohortPollHoldNs);
    // Also the NORM role's smem hand-over: the NVFP4 NORM has no closing consumer barrier, so this
    // one keeps the route below from writing the big region while a warp still reads the NORM rows,
    // the stash or the reduction words (kNormXOff, kNormResOff, red). It must not be removed.
    consumer_sync();
  }
  float *p_sm = reinterpret_cast<float *>(smem + kBigOff);
  uint32_t *key_sm = reinterpret_cast<uint32_t *>(smem + kBigOff + kRouteKeyOff);
  uint32_t *candidate_sm = reinterpret_cast<uint32_t *>(smem + kBigOff + kWarpRouteIdOff);
  const uint64_t *part = reinterpret_cast<const uint64_t *>(arena + arena::router_part_off(0, t));
  float logits[2] = {0.f, 0.f};
  bool uni = true;
  if (live)
    router_record_sums_pair(part + e0, epoch, logits, uni, nv);
  uint32_t local_key[2] = {0u, 0u};
  if (live) {
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int e = e0 + it;
      const float lg = logits[it];
      const float p = sigmoid_f32(lg);
      p_sm[e] = p;
      local_key[it] = mono_key(__fadd_rn(p, bv[it]));
    }
  }

  const bool second0 = local_key[1] > local_key[0];
  uint32_t hi_key = second0 ? local_key[1] : local_key[0],
           lo_key = second0 ? local_key[0] : local_key[1];
  uint32_t hi_id = uint32_t(e0 + (second0 ? 1 : 0));
  uint32_t lo_id = uint32_t(e0 + (second0 ? 0 : 1));
#pragma unroll
  for (int k = 0; k < kTopExperts; ++k) {
    const uint32_t wmax = __reduce_max_sync(0xffffffffu, hi_key);
    const uint32_t winner = __reduce_min_sync(0xffffffffu, hi_key == wmax ? hi_id : 0xffffffffu);
    if (lane == k) {
      key_sm[warp * kTopExperts + k] = wmax;
      candidate_sm[warp * kTopExperts + k] = winner;
    }
    if (winner == hi_id) {
      hi_key = lo_key;
      hi_id = lo_id;
      lo_key = 0u;
    }
  }
  // The per-warp top-4 exchange through smem needs the barrier either way; only the MXFP8 kernel
  // folds the uniform flag into it (bar.red.and on barrier 6, same id and thread count).
  bool all_uni = false;
  if (nv)
    named_sync(6, kConsumerThreads);
  else
    all_uni = consumer_sync_and(6, uni);
  Route &R = *reinterpret_cast<Route *>(smem + kRouteOff);
  if (warp == 0) {
    if (lane == 0)
      R.uniform = all_uni ? 1 : 0; // NVFP4 pages have no token-uniform path (all_uni stays false)
    uint32_t key = key_sm[lane];
    const uint32_t candidate_expert = candidate_sm[lane];
    float mine = 0.f;
#pragma unroll
    for (int k = 0; k < kTopExperts; ++k) {
      const uint32_t wmax = __reduce_max_sync(0xffffffffu, key);
      const uint32_t cand = key == wmax ? candidate_expert : 0xffffffffu;
      const int idx = int(__reduce_min_sync(0xffffffffu, cand));
      if (candidate_expert == uint32_t(idx))
        key = 0u;
      if (lane == 0) {
        R.ids[t][k] = idx;
        if (k == gu_selection(cta))
          mbar_arrive(sel_bar_s);
      }
      if (lane == k)
        mine = p_sm[idx];
    }
    const float s0 = __shfl_sync(0xffffffffu, mine, 0), s1 = __shfl_sync(0xffffffffu, mine, 1);
    const float s2 = __shfl_sync(0xffffffffu, mine, 2), s3 = __shfl_sync(0xffffffffu, mine, 3);
    const float ssum = __fadd_rn(__fadd_rn(__fadd_rn(s0, s1), s2), s3);
    const float norm = ssum > 0.f ? ssum : 1.f;
    if (lane < kTopExperts)
      R.w[t][lane] = __fmul_rn(__fdiv_rn(mine, norm), 2.0f);
  }
  consumer_sync();
}

// epoch_b: the use count of the call's request count (the NORM counter's target multiplier).
// parity: the xq barrier phase of this staging (0, or 1 for a token-uniform cohort CTA whose phase
// 0 was its own row).
template <bool Shared>
__device__ __forceinline__ void stage_xq(uint8_t *arena, uint8_t *smem, uint32_t xq_bar_s, int tid,
                                         uint32_t epoch_b, uint32_t parity = 0u) {
  constexpr int kTokens = Shared ? kQ : 1;
  if constexpr (Shared) {
    if (tid == 0) {
      counter_spin8(arena, kCntNorm, uint32_t(kQ) * epoch_b);
      fence_proxy_async_global();
      mbar_arrive_expect_tx(xq_bar_s, uint32_t(kQ) * (kH + kG));
#pragma unroll
      for (int t = 0; t < kQ; ++t)
        bulk_g2s(smem_u32(smem + kBigOff + t * kActStride), arena + arena::kXq + size_t(t) * kH, kH,
                 xq_bar_s);
      bulk_g2s(smem_u32(smem + kXsRawOff), arena + arena::kXqScales, uint32_t(kQ) * kG, xq_bar_s);
    }
  } else {
    (void)arena;
    (void)epoch_b;
  }
  mbar_wait(xq_bar_s, parity);
  const uint8_t *raw = smem + kXsRawOff;
  uint16_t *scales = reinterpret_cast<uint16_t *>(smem + kActScaleOff);
  for (int i = tid; i < kTokens * kG; i += kConsumerThreads) {
    const int g = i / kTokens, t = i % kTokens;
    const uint16_t value = uint16_t(ue8m0_byte_to_bf16_bits(raw[t * kG + g]));
    if constexpr (Shared) {
      scales[i] = value;
    } else {

      const int panel = g / 7, in_panel = g % 7;
      scales[panel * 8 + in_panel] = value;
      if (in_panel == 6)
        scales[panel * 8 + 7] = 0;
    }
  }
  consumer_sync();
}

template <bool Shared>
__device__ __forceinline__ void gu_cache(uint32_t act_s, uint32_t scl_s, int warp, int lane,
                                         uint32_t (&b0)[kGuPages][7], uint32_t (&b1)[kGuPages][7],
                                         uint32_t (&sb)[kGuPages][7]) {
#pragma unroll
  for (int p = 0; p < kGuPages; ++p) {
    uint4 packed_scales;
    if constexpr (!Shared)
      packed_scales = lds_128(scl_s + uint32_t(p * kConsumerWarps + warp) * 16u);
#pragma unroll
    for (int i = 0; i < 7; ++i) {
      const int ag = p * kGuPageGroups + warp * 7 + i;
      if constexpr (Shared) {
        const uint2 pair = lds_64(act_s + uint32_t(lane >> 2) * kActStride + uint32_t(ag) * 32u +
                                  uint32_t(lane & 3) * 8u);
        b0[p][i] = pair.x;
        b1[p][i] = pair.y;
        sb[p][i] = lds_u32(scl_s + uint32_t(ag) * 16u + uint32_t(lane & 3) * 4u);
      } else {

        const uint2 pair = lds_64(act_s + uint32_t(ag) * 32u + uint32_t(lane & 3) * 8u);
        b0[p][i] = pair.x;
        b1[p][i] = pair.y;
        const uint32_t words[4] = {packed_scales.x, packed_scales.y, packed_scales.z,
                                   packed_scales.w};
        sb[p][i] = ((words[i / 2] >> (16 * (i & 1))) & 0xffffu) << 16;
      }
    }
  }
}

__device__ __forceinline__ void scaled_accumulate_pair(float &r0, float &r1, float d0, float d1,
                                                       float sa0, float sa1, float sx) {
  asm volatile("{\n"
               " .reg .b64 vr, vd, vs, vx;\n"
               " mov.b64 vr, {%0, %1};\n"
               " mov.b64 vd, {%2, %3};\n"
               " mov.b64 vs, {%4, %5};\n"
               " mov.b64 vx, {%6, %6};\n"
               " mul.rn.f32x2 vs, vs, vx;\n"
               " fma.rn.f32x2 vr, vd, vs, vr;\n"
               " mov.b64 {%0, %1}, vr;\n"
               "}"
               : "+f"(r0), "+f"(r1)
               : "f"(d0), "f"(d1), "f"(sa0), "f"(sa1), "f"(sx));
}

static_assert(kGuPageGroups == 7 * kConsumerWarps && routed_gu_scale_offset(7, 0) == 112 &&
                  routed_gu_scale_offset(4, 0) == 64 && routed_gu_scale_offset(6, 0) == 96,
              "GU panel reader offsets match the packer");

template <bool Shared>
__device__ __forceinline__ void gu_page(Consumer &cons, uint32_t page_s, const uint32_t (&b0)[7],
                                        const uint32_t (&b1)[7], const uint32_t (&sb)[7], int warp,
                                        int lane, float (&run)[4]) {
  constexpr uint32_t kScaleOff = page_scale_off(1, kGuPageGroups);
  uint4 a[7];
  uint32_t sw[Shared ? 7 : 4];
#pragma unroll
  for (int i = 0; i < 7; ++i) {
    const int g = warp * 7 + i;
    a[i] = lds_128(page_s + uint32_t(g) * kFragBytes + uint32_t(lane) * 16u);
    if constexpr (Shared)
      sw[i] = lds_u16(page_s + kScaleOff + uint32_t(g) * 16u + uint32_t(lane >> 2) * 2u);
  }
  if constexpr (!Shared) {
    const uint32_t ss = page_s + kScaleOff + uint32_t(warp) * 112u;
    const uint32_t pair = uint32_t(lane >> 2);
    const uint2 four = lds_64(ss + pair * 8u);
    sw[0] = four.x;
    sw[1] = four.y;
    sw[2] = lds_u32(ss + 64u + pair * 4u);
    sw[3] = lds_u16(ss + 96u + pair * 2u);
  }
  cons.release(lane);
#pragma unroll
  for (int i = 0; i < 7; ++i) {
    float d[4];
    qmma_zero(d, a[i], b0[i], b1[i]);
    uint32_t raw;
    if constexpr (Shared)
      raw = sw[i];
    else
      raw = sw[i / 2] >> (16 * (i & 1));
    const uint32_t scale = ue8m0_pair_to_bf16x2(raw);
    const float sa_lo = __uint_as_float(scale << 16), sa_hi = __uint_as_float(scale & 0xffff0000u);
    if constexpr (Shared) {
      const float sb_lo = __uint_as_float(sb[i] << 16),
                  sb_hi = __uint_as_float(sb[i] & 0xffff0000u);
      scaled_accumulate_pair(run[0], run[2], d[0], d[2], sa_lo, sa_hi, sb_lo);
      scaled_accumulate_pair(run[1], run[3], d[1], d[3], sa_lo, sa_hi, sb_hi);
    } else {
      const float sx = __uint_as_float(sb[i]);
      scaled_accumulate_pair(run[0], run[2], d[0], d[2], sa_lo, sa_hi, sx);
    }
  }
}

__device__ __forceinline__ void routed_act_store(void *dst, float x, float y, float z,
                                                 uint32_t epoch) {
  const uint64_t lo = uint64_t(__float_as_uint(x)) | (uint64_t(__float_as_uint(y)) << 32);
  const uint64_t hi = uint64_t(__float_as_uint(z)) | (uint64_t(epoch) << 32);
  asm volatile(
      "{ .reg .b128 r; mov.b128 r, {%1, %2}; st.relaxed.gpu.global.b128 [%0], r; }" ::"l"(dst),
      "l"(lo), "l"(hi)
      : "memory");
}

// The gated activation of the GU epilogue: act = gate x sigmoid(1.702 gate) x (up + 1), gate / up
// rounded to BF16 and clamped first.
__device__ __forceinline__ float gu_activation(float gate, float up) {
  gate = round_bf16(gate);
  up = round_bf16(up);
  const float g = fminf(gate, 7.0f), u = fminf(fmaxf(up, -7.0f), 7.0f);
  const float t_u = __fadd_rn(u, 1.0f);
  return __fmul_rn(__fmul_rn(g, sigmoid_f32(__fmul_rn(1.702f, g))), t_u);
}

// Routed MXFP8 GU of one (token, selection, slab group) CTA: its kGuSlabTiles tiles over the ring.
__device__ __forceinline__ void gate_up_slab(Consumer &cons, const MoeArgsMx &a, uint8_t *arena,
                                             uint32_t epoch, int cta, uint8_t *smem, int tid,
                                             int lane, int warp) {
  constexpr int kTiles = kGuSlabTiles;
  constexpr int kRows = kTiles * 16;
  constexpr int kChannels = kTiles * 8;
  static_assert(kConsumerWarps * kRows * 4 <= kFoldBytes, "GU fold fits");
  static_assert(kChannels <= kConsumerThreads, "one epilogue thread per channel");
  const int token = cta / kCtasPerToken;
  const int sel = gu_selection(cta);
  const int first_ch = gu_slab(cta) * kChannels;
  const uint32_t act_s = smem_u32(smem + kRoutedXOff);
  const uint32_t scl_s = smem_u32(smem + kActScaleOff);
  float *fold = reinterpret_cast<float *>(smem + kFoldOff);
  uint32_t b0[kGuPages][7], b1[kGuPages][7], bs[kGuPages][7];
  gu_cache<false>(act_s, scl_s, warp, lane, b0, b1, bs);
#pragma unroll 1
  for (int tile = 0; tile < kTiles; ++tile) {
    float run[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int p = 0; p < kGuPages; ++p) {
      const uint32_t page_s = cons.acquire();
      gu_page<false>(cons, page_s, b0[p], b1[p], bs[p], warp, lane, run);
    }
    if ((lane & 3) == 0) {
      fold[warp * kRows + tile * 8 + (lane >> 2)] = run[0];
      fold[warp * kRows + kChannels + tile * 8 + (lane >> 2)] = run[2];
    }
  }
  consumer_sync();
  if (tid < kChannels) {
    const int ch = tid;
    float gate = 0.f, up = 0.f;
#pragma unroll
    for (int w = 0; w < kConsumerWarps; ++w) {
      const int off = w * kRows + ch;
      gate = __fadd_rn(gate, fold[off]);
      up = __fadd_rn(up, fold[off + kChannels]);
    }
    const float act = gu_activation(gate, up);
    static_assert(kChannels % 32 == 0, "whole warps own the routed GU slab's channels");
    const float next1 = __shfl_down_sync(0xffffffffu, act, 1, 16);
    const float next2 = __shfl_down_sync(0xffffffffu, act, 2, 16);
    const int in_half = ch & 15;
    if (in_half % 3 == 0) {
      const int rec = ((first_ch + ch) / 16) * 6 + in_half / 3;
      void *dst = arena + arena::kActRouted +
                  (size_t(token) * kTopExperts + sel) * arena::kActRoutedStride + rec * 16;
      routed_act_store(dst, act, in_half < 15 ? next1 : 0.f, in_half < 15 ? next2 : 0.f, epoch);
    }
  }
  consumer_sync();
}

// Shared expert's GU on CTAs kSharedCtaBase .. + kSharedGuCtas - 1: the tiles the CTA's producer
// claims (tile_q[slot] names the tile of the ring item that starts it, -1 the terminal item), eight
// tokens each, folded and activated in batches of kSharedGuBatchTiles; the activations go to
// arena::kAct[token][tile x 8 + channel]. A channel's value is the same whichever CTA computes its
// tile (the same pages in the same order, the warps' partials folded in warp order), so the claim
// order does not change the result. The eight-token input image is staged at once when the NORM is
// still running (the CTA landed early) and otherwise with the first tile, so a CTA that lands after
// the tiles are gone only passes the terminal item. Each batch publishes its tiles' epoch words
// (kSharedTileEpochOff: release stores after the consumer barrier that follows the batch's kAct
// stores); the shared Down waits for those.
__device__ __forceinline__ void gate_up_shared(Consumer &cons, uint8_t *arena, uint8_t *smem,
                                               const int *tile_q, uint32_t xq_bar_s, uint32_t epoch,
                                               uint32_t epoch_b, int tid, int lane, int warp,
                                               uint32_t xq_parity = 0u) {
  constexpr int kFoldRows = kSharedGuBatchTiles * 16 + 4;
  static_assert(kConsumerWarps * kQ * kFoldRows * 4 <= kFoldBytes, "shared GU fold fits");
  static_assert(kSharedGuBatchTiles == 4, "the tile word publish selects one of four batch tiles");
  const uint32_t act_s = smem_u32(smem + kBigOff);
  const uint32_t scl_s = smem_u32(smem + kActScaleOff);
  float *fold = reinterpret_cast<float *>(smem + kFoldOff);
  uint32_t *tile_epoch = reinterpret_cast<uint32_t *>(arena + kSharedTileEpochOff);
  uint32_t b0[kGuPages][7], b1[kGuPages][7], bs[kGuPages][7];
  bool staged = false;
  // one uniform decision for the consumers (each thread's view of the counter may differ)
  if (consumer_sync_and(1, !Counter::at(arena, kCntNorm).reached(uint32_t(kQ) * epoch_b))) {
    stage_xq<true>(arena, smem, xq_bar_s, tid, epoch_b, xq_parity);
    gu_cache<true>(act_s, scl_s, warp, lane, b0, b1, bs);
    staged = true;
  }
  // The batch's tile indices live in four scalars (a dynamically indexed array would sit in the
  // stack frame: a local-memory store per tile and a load in every batch epilogue, each an L2 round
  // trip on the shared chain).
  int tile0 = 0, tile1 = 0, tile2 = 0, tile3 = 0;
  int nb = 0;
  const auto epilogue = [&]() {
    consumer_sync();
    const int channels = nb * 8;
    if (tid < kQ * channels) {
      const int tok = tid / channels, ch = tid % channels, row = (ch / 8) * 16 + ch % 8;
      float gate = 0.f, up = 0.f;
#pragma unroll
      for (int w = 0; w < kConsumerWarps; ++w) {
        const int off = (w * kQ + tok) * kFoldRows + row;
        gate = __fadd_rn(gate, fold[off]);
        up = __fadd_rn(up, fold[off + 8]);
      }
      const int bt = ch / 8, tile_ch = bt == 0 ? tile0 : bt == 1 ? tile1 : bt == 2 ? tile2 : tile3;
      reinterpret_cast<uint16_t *>(arena + arena::kAct)[tok * kSharedF + tile_ch * 8 + ch % 8] =
          f32_to_bf16_bits(gu_activation(gate, up));
    }
    consumer_sync(); // the fold rows are free for the next batch; every kAct store of the batch
                     // precedes it
    // Thread i < nb releases tile i of the batch (the barrier above orders the other threads' kAct
    // stores before this release; the Down's pollers acquire it).
    if (tid < nb)
      st_release_gpu(tile_epoch + (tid == 0   ? tile0
                                   : tid == 1 ? tile1
                                   : tid == 2 ? tile2
                                              : tile3),
                     epoch);
    nb = 0;
  };
#pragma unroll 1
  for (;;) {
    const uint32_t page0_s = cons.acquire();
    const int tile = tile_q[cons.item % uint32_t(kRingSlots)];
    if (tile < 0) {
      cons.release(lane); // the terminal item's slot returns to the producer
                          // (the shared Down pages follow)
      break;
    }
    if (!staged) {
      stage_xq<true>(arena, smem, xq_bar_s, tid, epoch_b, xq_parity);
      gu_cache<true>(act_s, scl_s, warp, lane, b0, b1, bs);
      staged = true;
    }
    float run[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int p = 0; p < kGuPages; ++p) {
      const uint32_t page_s = p == 0 ? page0_s : cons.acquire();
      gu_page<true>(cons, page_s, b0[p], b1[p], bs[p], warp, lane, run);
    }
    store_partial(fold, kFoldRows, warp, nb, lane, run);
    if (nb == 0)
      tile0 = tile;
    else if (nb == 1)
      tile1 = tile;
    else if (nb == 2)
      tile2 = tile;
    else
      tile3 = tile;
    ++nb;
    if (nb == kSharedGuBatchTiles)
      epilogue();
  }
  if (nb > 0)
    epilogue();
}

// ---- NVFP4 routed GU (sparse layers) -----------------------------------------------------------
// tcgen05.mma.kind::mxf4nvf4 (E2M1 x E2M1, block16 UE4M3 scales, FP32 accumulation in TMEM) over
// the 28 K256 pages of each of the two 80-channel slabs of one (token, selection, slab group):
// ring item q = (K page q / 2, slab q % 2), so the two slabs' pages alternate. A = the page's
// codes; B = the token's NVFP4 row staged at kRoutedXOff (codes, block scales at kXq4ScaleOff, s_t
// at kXq4TokScaleOff) as N = 8 columns: column 0 reads the exact K64 slice, column n reads the row
// shifted by 16 n bytes (at most up to byte 3696 of the 4096-B row, read-only) and its accumulator
// column is never consumed.
// Page (kGuPage4Bytes = 23040): tile 0 = slab rows 0..127 K-major as [kc 8][row 128][16 B] (K32
// column stride kGuT0Lbo, 8-row core matrices 128 B apart); the remainder tile at kGuRemOff holds
// rows 128..159 of the four K64 groups as one 128-row K64 tile [half 2][g 4][row 32][16 B], so
// tile row 32 g + r is page row 128 + r of group g; the four 640-B scale groups follow at
// kGuPage4PayloadBytes, each a 512-B panel (word c of lane l = the scale word of row 32 c + l) plus
// the 32 words of rows 128..159. Slab row i < 80 is gate channel i, row 80 + i is up channel i.
// TMEM (all 512 columns, allocated by gu_tc_alloc, freed at the end of down_token_slice4): slab s
// at [16 s, 16 s + 8) the tile-0 accumulator (column 0 consumed), [16 s + 8, 16 s + 16) the
// remainder accumulator (lane quarter g = rows 128..159 of group g, column 2 g consumed), [32, 160)
// four SFA banks of 32 columns, one per ring slot (group g at bank + 4 g, the remainder rows at
// bank + 16; column c of a 4-column set holds rows 32 c..32 c + 31, the same words in all four lane
// quarters), [160, 384) the token's 112 SFB words at two-column spacing with zero odd columns,
// [384, 496) the 56 remainder SFB column pairs, one per ring item (lane n < 8 = N column n holds
// the word of group n / 2, lanes 8..31 zero).
static_assert(kRingOff + kNvRingBytes <= kDynamicSmemBytes && kNvSlotBytes == kDownItem4Bytes &&
                  kNvSlotBytes % 128u == 0u && kNvSlots >= kRingSlots,
              "the NVFP4 ring's slots fit the dynamic smem");
constexpr uint32_t kTcAccCol = 0;             // slab s: + 16 s tile-0, + 16 s + 8 remainder
constexpr uint32_t kTcAccSlabCols = 16;       // accumulator columns per slab
constexpr uint32_t kTcSfaCol = 32;            // first SFA bank
constexpr uint32_t kTcSfaBank = 20u;          // SFA columns per NVFP4 ring slot (all 20 used)
constexpr uint32_t kTcSfbCol = 160u;          // token SFB, above the kNvSlots SFA banks
constexpr uint32_t kTcCols = 512;             // the whole TMEM
constexpr uint32_t kGuT0Lbo = 128u * 16u;     // 2048: tile-0 K32 column stride
constexpr uint32_t kGuRemOff = 8u * kGuT0Lbo; // 16384: remainder tile of the page
constexpr uint32_t kTcRemSfbCol = 384;        // remainder SFB column pairs
constexpr int kTcRemSfbChunks = (kGuTcItems + 15) / 16; // 16-pair tcgen05.st chunks (4)
static_assert(kGuRemOff + 2u * 4u * 32u * 16u == kGuPage4PayloadBytes &&
                  kTcRemSfbCol >= kTcSfbCol + 2u * (kH / 64) &&
                  kTcRemSfbCol + 32u * kTcRemSfbChunks <= kTcCols &&
                  kTcAccSlabCols * kGuTcSlabsPerCta <= kTcSfaCol,
              "GU page codes: rows 0..127 K-major (LBO 2048), then rows 128..159 of the four K64 "
              "groups as one 128-row K64 remainder tile; remainder SFB (one column pair per ring "
              "item) after the tile-0 SFB; two slabs' accumulators before the SFA banks");
static_assert(kTcSfaBank >= 20u && kTcSfaCol + uint32_t(kNvSlots) * kTcSfaBank <= kTcSfbCol &&
                  kTcSfbCol == 160 && kTcSfbCol + 2u * (kH / 64) <= kTcCols,
              "TMEM columns: accumulators, four SFA banks, 112 SFB columns at two-column spacing");
// Instruction descriptor: A, B = E2M1 (bits 7, 10), K-major, N = 8 (bit 17: N / 8), M = 128 (bit
// 27: M / 16); scale format UE4M3 and scale-factor ids 0 (bits 4..5, 23, 29..30 clear).
constexpr uint32_t kTcIdescNvf4 = (1u << 7) | (1u << 10) | (1u << 17) | (1u << 27);
// No-swizzle K-major smem matrix descriptor: start address, LBO (adjacent core matrices along K)
// and SBO (adjacent 8-row core-matrix groups along M / N) in 16-B units; bit 46 = version 1.
__device__ __forceinline__ uint64_t tc_desc(uint32_t addr, uint32_t lbo, uint32_t sbo) {
  return uint64_t((addr & 0x3FFFFu) >> 4) | (uint64_t((lbo & 0x3FFFFu) >> 4) << 16) |
         (uint64_t((sbo & 0x3FFFFu) >> 4) << 32) | (uint64_t(1) << 46);
}
// The pair that orders tcgen05 accesses across a bar.sync or mbarrier hand-off between threads.
__device__ __forceinline__ void tc_fence_before() {
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}
__device__ __forceinline__ void tc_fence_after() {
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}
// One K64 step: D[128 x 8] (+)= A[128 x 64] x B[8 x 64]^T with the block16 scales read from TMEM
// at sfa / sfb; accumulate = 0 overwrites D.
__device__ __forceinline__ void tc_mma_nvf4(uint32_t d, uint64_t a, uint64_t b, uint32_t sfa,
                                            uint32_t sfb, uint32_t accumulate) {
  asm volatile("{ .reg .pred acc; setp.ne.b32 acc, %6, 0; "
               "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 "
               "[%0], %1, %2, %3, [%4], [%5], acc; }" ::"r"(d),
               "l"(a), "l"(b), "r"(kTcIdescNvf4), "r"(sfa), "r"(sfb), "r"(accumulate)
               : "memory");
}
// The mbarrier (count 1) completes its phase when every tcgen05 async op issued so far by this
// thread has completed.
__device__ __forceinline__ void tc_commit(uint32_t bar) {
  asm volatile(
      "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(bar)
      : "memory");
}
// One 512-B SFA block (32 rows of 16 B, 16 B apart: word c of row l = the scale word of tile row
// 32 c + l) -> columns taddr .. taddr + 3 of every TMEM lane quarter (lane l of each quarter takes
// row l), on the tensor pipe of the issuing thread: its later tcgen05.mma read the columns in issue
// order, and its later tcgen05.commit also tracks the copy's completion (the smem rows are read).
__device__ __forceinline__ void tc_cp_sfa(uint32_t taddr, uint64_t sdesc) {
  asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(taddr), "l"(sdesc)
               : "memory");
}
// One elected lane of the converged warp (elect.sync): the MMA issuer warps run their loops
// converged, so every MMA operand is warp-uniform, and only the elected lane issues the MMAs and
// their commit.
__device__ __forceinline__ bool tc_elect_one() {
  uint32_t pred = 0u;
  asm volatile("{\n\t.reg .b32 rx;\n\t.reg .pred px;\n\telect.sync rx|px, 0xffffffff;\n\t"
               "@px mov.u32 %0, 1;\n\t}"
               : "+r"(pred));
  return pred != 0u;
}
// 16 scale words of this warp's lane quarter at the even columns taddr, taddr + 2, .., taddr + 30;
// the odd columns are written zero. Every SFB address the MMAs take is an even column of this
// layout (kTcSfbCol + 2 j, kTcRemSfbCol + 2 q, kDtSfbCol + 2 g).
__device__ __forceinline__ void tc_st_sfb16(uint32_t taddr, const uint32_t *sf) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], "
               "{%1,%17,%2,%17,%3,%17,%4,%17,%5,%17,%6,%17,%7,%17,%8,%17,"
               "%9,%17,%10,%17,%11,%17,%12,%17,%13,%17,%14,%17,%15,%17,%16,%17};" ::"r"(taddr),
               "r"(sf[0]), "r"(sf[1]), "r"(sf[2]), "r"(sf[3]), "r"(sf[4]), "r"(sf[5]), "r"(sf[6]),
               "r"(sf[7]), "r"(sf[8]), "r"(sf[9]), "r"(sf[10]), "r"(sf[11]), "r"(sf[12]),
               "r"(sf[13]), "r"(sf[14]), "r"(sf[15]), "r"(0u)
               : "memory");
}
// Warp 0 of a routed CTA, before ROUTE: one tcgen05.alloc of all 512 columns, the base address to
// *tmem_slot (smem), the allocation permit relinquished. fence::before_thread_sync here, the
// bar.sync of ROUTE and fence::after_thread_sync in the readers order their volatile read of the
// slot after the allocation; the columns are freed at the end of down_token_slice4.
__device__ __forceinline__ void gu_tc_alloc(uint32_t *tmem_slot) {
  __syncwarp();
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(
                   smem_u32(tmem_slot)),
               "r"(kTcCols)
               : "memory");
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
  tc_fence_before();
}
// A slot's SFA bank: the 20 words of this warp's lane quarter at columns bank .. bank + 19 (the
// column map is stated at the callers), retired by wait::st.
__device__ __forceinline__ void tc_st_sfa20(uint32_t bank, const uint32_t (&v)[20]) {
  // five four-column stores, each aligned to its width (the banks lie at kTcSfaBank /
  // kDtSfaBank = 20 column spacing)
#pragma unroll
  for (int c = 0; c < 5; ++c)
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x4.b32 [%0], {%1,%2,%3,%4};" ::"r"(bank + 4u * uint32_t(c)),
        "r"(v[4 * c]), "r"(v[4 * c + 1]), "r"(v[4 * c + 2]), "r"(v[4 * c + 3])
        : "memory");
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
}
// A slot's SFA bank at an eight-column aligned base: the 20 words in three stores, each aligned to
// its width (x8, x8, x4), retired by wait::st.
__device__ __forceinline__ void tc_st_sfa20_a8(uint32_t bank, const uint32_t (&v)[20]) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};" ::"r"(bank),
               "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]), "r"(v[6]),
               "r"(v[7])
               : "memory");
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};" ::"r"(bank + 8u),
      "r"(v[8]), "r"(v[9]), "r"(v[10]), "r"(v[11]), "r"(v[12]), "r"(v[13]), "r"(v[14]), "r"(v[15])
      : "memory");
  asm volatile("tcgen05.st.sync.aligned.32x32b.x4.b32 [%0], {%1,%2,%3,%4};" ::"r"(bank + 16u),
               "r"(v[16]), "r"(v[17]), "r"(v[18]), "r"(v[19])
               : "memory");
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
}
// n (even) SFB words at the even columns taddr .. taddr + 2 n - 2, zeros at the odd columns, in
// four-column stores (taddr a multiple of four).
__device__ __forceinline__ void tc_st_sfb_n(uint32_t taddr, const uint32_t *sf, int n) {
#pragma unroll
  for (int c = 0; c < 8; ++c)
    if (2 * c < n)
      asm volatile("tcgen05.st.sync.aligned.32x32b.x4.b32 [%0], {%1,%3,%2,%3};" ::"r"(
                       taddr + 4u * uint32_t(c)),
                   "r"(sf[2 * c]), "r"(sf[2 * c + 1]), "r"(0u)
                   : "memory");
}
__device__ __forceinline__ float tc_ld1(uint32_t taddr) {
  float v;
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];"
               : "=f"(v)
               : "r"(taddr)
               : "memory");
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
  return v;
}

// Routed GU of one (token, selection, slab group = two 80-channel slabs) on NVFP4 pages: gate / up
// stay FP32 (the tensor core accumulates all 112 K64 steps of slab rows 0..127; rows 128..159
// keep one FP32 partial per K64 group, added in group order in the epilogue), times s_t g1 (the
// token scale and the expert's dequantization factor; g1v = MoeArgsMx::g1[expert], loaded by
// moe_body), SwiGLU-OAI in FP32, h rounded to BF16 and published as FP32 values in the routed
// activation records.
// Roles: tid 0 issues the MMAs; warps 4..7 (TMEM lane quarter warp & 3) feed the scale factors,
// the token's SFB once and then per ring item the slot's SFA bank; warps 0..3 read the
// accumulators (lane = slab row 32 warp + lane) into fold[288 s + 0..127] and
// fold[288 s + 160 + 32 warp + lane] of slab s; threads < 160 run the epilogue (slab tid / 80,
// channel tid % 80). Ring items item0 .. item0 + 55 are the pages (slot = item % 4), item q =
// (K page q / 2, slab q % 2).
// Barriers (one phase per slot use, phase q / 4; GU and Down run once per launch per CTA, so
// every parity is relative to this pass):
//   gsfull[slot] (count 1 + tx): the page's 2560 scale bytes landed (producer TMA) -> warps 4..7.
//   full[slot] (count 1 + tx): the page's 20480 code bytes landed -> tid 0.
//   sfa[slot] (count 4): the four SFA warps' tcgen05.st into the slot's bank retired (wait::st,
//     fence::before_thread_sync, lane 0 arrives; the first wait::st also covers the SFB stores) ->
//     tid 0 (fence::after_thread_sync, then the MMAs) and the producer, which refills the slot's
//     scales (item q + 4) only after this phase (the warps' smem reads of the scales precede
//     their arrive).
//   mma[slot] (count 1): tcgen05.commit after the page's five MMAs -> the producer before it
//     refills the slot's codes (item q + 4), warps 4..7 before they overwrite the slot's SFA bank
//     (item q + 4), and tid 0 after the loop (the last item's completion, index 13 of slot 3:
//     every MMA has retired before the accumulators are read).
//   The ring's empty barriers are neither arrived nor waited on this path: slot reuse is ordered
//     by sfa / mma above (routed_gu_cycles4) and by the Down's dsfa / dmma (routed_down_items4).
// After the loop, fence::before_thread_sync (tid 0) -> bar.sync -> fence::after_thread_sync orders
// the tcgen05.ld of warps 0..3 after the retired MMAs; a second bar.sync publishes the fold rows
// to the epilogue threads. fold[0..575] (2304 B) lives in the GU fold region.
constexpr int kGuFoldSlabFloats = 288; // per slab: 128 tile-0 rows, 32 pad, 4 x 32 remainder rows
__device__ __forceinline__ void gate_up_slab4(Consumer &cons, uint8_t *arena, uint32_t epoch,
                                              int cta, uint8_t *smem, int tid, int lane, int warp,
                                              uint32_t xq_bar_s, uint32_t mma_bar_s,
                                              uint32_t sfa_bar_s, uint32_t *tmem_slot,
                                              uint32_t gsfull_bar_s, float g1v) {
  constexpr int kChannels = kGuTcSlabChannels;
  const int token = cta / kCtasPerToken, sel = gu_selection(cta);
  const int first_ch = gu_slab(cta) * kGuTcCtaChannels;
  const uint8_t *row = smem + kRoutedXOff;
  float *fold = reinterpret_cast<float *>(smem + kFoldOff);
  static_assert(kGuTcCtaChannels == 2 * kChannels && kGuTcCtaChannels % 32 == 0 &&
                    kGuTcSlabsPerCta * kGuFoldSlabFloats * 4 <= int(kRoutedGuFoldBytes),
                "the two slabs' 2 x 288 FP32 results fit the GU fold region; whole epilogue warps");
  mbar_wait(xq_bar_s, 0);
  tc_fence_after();
  const uint32_t tmem = *reinterpret_cast<volatile uint32_t *>(tmem_slot);
  const uint32_t item0 = cons.item;
  if (warp < 2) {
    // MMA issuer warps: warp 0 the items of slab 0 (q even), warp 1 those of slab 1 (q odd). Each
    // runs its loop converged (warp-uniform operands; the TMEM base through redux.sync) and one
    // elected lane issues the MMAs and their commit. Each slab's accumulator receives its items in
    // ascending item order, and every ring slot (q % 4) belongs to one issuer warp.
    const int par = warp;
    const uint32_t tm = __reduce_or_sync(0xffffffffu, tmem);
    // the operand bases warp-uniform as well (identical in every lane), so the per-item
    // descriptors stay in uniform registers
    const uint32_t row_s = __reduce_or_sync(0xffffffffu, smem_u32(row));
    const uint32_t ring_s = __reduce_or_sync(0xffffffffu, cons.ring.ring_s);
#pragma unroll 1
    for (int q = par; q < kGuTcItems; q += 2) {
      const int kp = q >> 1;
      const uint32_t item = item0 + uint32_t(q);
      const uint32_t slot = item % uint32_t(kNvSlots), ph = (item / uint32_t(kNvSlots)) & 1u;
      const uint32_t page = ring_s + slot * kNvSlotBytes;
      const uint32_t sfa = tm + kTcSfaCol + slot * kTcSfaBank;
      const uint32_t acc = tm + kTcAccCol + kTcAccSlabCols * uint32_t(q & 1);
      // Group g: A = K32 columns 2 g, 2 g + 1 of tile 0, B = the row's K64 slice 4 kp + g; the
      // remainder MMA: A = the remainder tile, B = the row at 128 kp so that N column 2 g sees
      // group g (its SFB column pair carries group n / 2 for lane n).
      uint64_t ad[kGuTcGroups + 1], bd[kGuTcGroups + 1];
#pragma unroll
      for (int g = 0; g < kGuTcGroups; ++g) {
        ad[g] = tc_desc(page + 2u * uint32_t(g) * kGuT0Lbo, kGuT0Lbo, 128u);
        bd[g] = tc_desc(row_s + 32u * uint32_t(kp * kGuTcGroups + g), 16u, 128u);
      }
      ad[kGuTcGroups] = tc_desc(page + kGuRemOff, kGuT0Lbo, 128u);
      bd[kGuTcGroups] = tc_desc(row_s + 128u * uint32_t(kp), 16u, 128u);
      mbar_wait(sfa_bar_s + slot * 8u, uint32_t(q / kNvSlots) & 1u);
      mbar_wait(cons.ring.full_s + slot * 8u, ph);
      tc_fence_after();
      if (tc_elect_one()) {
#pragma unroll
        for (int g = 0; g < kGuTcGroups; ++g)
          tc_mma_nvf4(acc, ad[g], bd[g], sfa + 4u * uint32_t(g),
                      tm + kTcSfbCol + 2u * uint32_t(kp * kGuTcGroups + g),
                      uint32_t((kp | g) != 0));
        tc_mma_nvf4(acc + 8u, ad[kGuTcGroups], bd[kGuTcGroups], sfa + 16u,
                    tm + kTcRemSfbCol + 2u * uint32_t(q), uint32_t(kp != 0));
        tc_commit(mma_bar_s + slot * 8u);
      }
      __syncwarp();
    }
    {
      // this issuer's last item (the elected lane's commits cover its earlier MMAs; the tensor
      // core retires a CTA's MMAs in issue order)
      const int qlast = kGuTcItems - 2 + par;
      const uint32_t last = item0 + uint32_t(qlast);
      mbar_wait(mma_bar_s + (last % uint32_t(kNvSlots)) * 8u, uint32_t(qlast / kNvSlots) & 1u);
    }
    tc_fence_before();
  } else if (warp >= 4) {
    const uint32_t quarter = uint32_t((warp & 3) * 32) << 16;
    {
      const uint32_t *sf = reinterpret_cast<const uint32_t *>(row + arena::kXq4ScaleOff);
      const uint32_t base = tmem + quarter + kTcSfbCol;
#pragma unroll 1
      for (int j = 0; j < kH / 64 / 16; ++j)
        tc_st_sfb16(base + 32u * uint32_t(j), sf + 16 * j);
      // Remainder SFB of ring item q = 16 j + m: the token's scale word of K64 group
      // 4 (q / 2) + n / 2 for lane n < 8 (both slabs read K page q / 2).
#pragma unroll 1
      for (int j = 0; j < kTcRemSfbChunks; ++j) {
        uint32_t r[16];
#pragma unroll
        for (int m = 0; m < 16; ++m) {
          const int q = 16 * j + m;
          r[m] = (lane < 8 && q < kGuTcItems) ? sf[4 * (q >> 1) + (lane >> 1)] : 0u;
        }
        tc_st_sfb16(tmem + quarter + kTcRemSfbCol + 32u * uint32_t(j), r);
      }
    }
#pragma unroll 1
    for (int q = 0; q < kGuTcItems; ++q) {
      const uint32_t item = item0 + uint32_t(q);
      const uint32_t slot = item % uint32_t(kNvSlots);
      mbar_wait(gsfull_bar_s + slot * 8u, uint32_t(q / kNvSlots) & 1u);
      if (q >= kNvSlots)
        mbar_wait(mma_bar_s + slot * 8u, uint32_t(q / kNvSlots - 1) & 1u);
      tc_fence_after();
      // Lane l: the 16-B panel chunk (rows l, l + 32, l + 64, l + 96) of each of the four groups
      // -> columns 4 g .. 4 g + 3, and the word of row 128 + l -> column 16 + g.
      const uint32_t src = cons.ring.ring_s + slot * kNvSlotBytes + kGuPage4PayloadBytes;
      uint32_t v[20];
#pragma unroll
      for (int g = 0; g < kGuTcGroups; ++g) {
        const uint32_t grp = src + kGuTcGroupScaleBytes * uint32_t(g);
        const uint4 x = lds_128(grp + uint32_t(lane) * 16u);
        v[4 * g] = x.x;
        v[4 * g + 1] = x.y;
        v[4 * g + 2] = x.z;
        v[4 * g + 3] = x.w;
        v[16 + g] = lds_u32(grp + kTcSfBlockBytes + uint32_t(lane) * 4u);
      }
      tc_st_sfa20(tmem + quarter + kTcSfaCol + slot * kTcSfaBank, v);
      tc_fence_before();
      __syncwarp();
      if (lane == 0)
        mbar_arrive(sfa_bar_s + slot * 8u);
    }
  }
  cons.item += uint32_t(kGuTcItems);
  consumer_sync();
  tc_fence_after();
  if (warp < 4) {
    const uint32_t lanes = uint32_t(warp * 32) << 16;
#pragma unroll
    for (int s = 0; s < kGuTcSlabsPerCta; ++s) {
      const uint32_t acc = tmem + lanes + kTcAccCol + kTcAccSlabCols * uint32_t(s);
      float acc0, acc1;
      asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];"
                   : "=f"(acc0)
                   : "r"(acc)
                   : "memory");
      asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];"
                   : "=f"(acc1)
                   : "r"(acc + 8u + 2u * uint32_t(warp))
                   : "memory");
      asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
      fold[kGuFoldSlabFloats * s + warp * 32 + lane] = acc0;
      fold[kGuFoldSlabFloats * s + 160 + warp * 32 + lane] = acc1;
    }
  }
  tc_fence_before();
  consumer_sync();
  if (tid < kGuTcCtaChannels) {
    const float sg = __fmul_rn(*reinterpret_cast<const float *>(row + arena::kXq4TokScaleOff), g1v);
    const int s = tid / kChannels, ch = tid - s * kChannels;
    const float *f = fold + kGuFoldSlabFloats * s;
    // gate = row ch; up = row 80 + ch, which for ch >= 48 is remainder row ch - 48: the four
    // group partials f[160 + ur], f[192 + ur], f[224 + ur], f[256 + ur] in that order.
    float gate = __fmul_rn(f[ch], sg);
    const int ur = kChannels + ch - 128;
    const float uraw =
        ur < 0
            ? f[kChannels + ch]
            : __fadd_rn(__fadd_rn(__fadd_rn(f[160 + ur], f[192 + ur]), f[224 + ur]), f[256 + ur]);
    float up = __fmul_rn(uraw, sg);
    const float g = fminf(gate, 7.0f), u = fminf(fmaxf(up, -7.0f), 7.0f);
    const float t_u = __fadd_rn(u, 1.0f);
    const float act = round_bf16(__fmul_rn(__fmul_rn(g, sigmoid_f32(__fmul_rn(1.702f, g))), t_u));
    const float next1 = __shfl_down_sync(0xffffffffu, act, 1, 16);
    const float next2 = __shfl_down_sync(0xffffffffu, act, 2, 16);
    const int in_half = tid & 15;
    if (in_half % 3 == 0) {
      const int rec = ((first_ch + tid) / 16) * 6 + in_half / 3;
      void *dst = arena + arena::kActRouted +
                  (size_t(token) * kTopExperts + sel) * arena::kActRoutedStride + rec * 16;
      routed_act_store(dst, act, in_half < 15 ? next1 : 0.f, in_half < 15 ? next2 : 0.f, epoch);
    }
  }
  consumer_sync();
}

__device__ __forceinline__ void qmx_group32_bf16_pair(const uint4 (&v)[2], uint8_t *payload,
                                                      uint16_t *scale_bf16, int lane,
                                                      uint32_t shfl_mask) {
  float f[16];
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const uint32_t xw[4] = {v[i].x, v[i].y, v[i].z, v[i].w};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      f[8 * i + 2 * q] = bf16_lo(xw[q]);
      f[8 * i + 2 * q + 1] = bf16_hi(xw[q]);
      amax = fmaxf(amax, fmaxf(fabsf(f[8 * i + 2 * q]), fabsf(f[8 * i + 2 * q + 1])));
    }
  }
  amax = fmaxf(amax, __shfl_xor_sync(shfl_mask, amax, 1));
  const int e = mx_exponent_bf16_value(amax);
  const float mul = mx_scale_mul(e);
  const uint32_t mask = qmx_payload_mask(e);
  uint32_t words[4];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const uint32_t p01 = e4m3x2_from_f32(__fmul_rn(f[4 * q], mul), __fmul_rn(f[4 * q + 1], mul));
    const uint32_t p23 =
        e4m3x2_from_f32(__fmul_rn(f[4 * q + 2], mul), __fmul_rn(f[4 * q + 3], mul));
    words[q] = (p01 | (p23 << 16)) & mask;
  }
  *reinterpret_cast<uint4 *>(payload + (lane & 1) * 16) =
      make_uint4(words[0], words[1], words[2], words[3]);
  if ((lane & 1) == 0)
    *scale_bf16 = uint16_t(ue8m0_byte_to_bf16_bits(mx_scale_byte(e)));
}

__device__ __forceinline__ void qmx32_group32_f32_quad(const float4 (&v)[2], uint8_t *payload,
                                                       uint16_t *scale_bf16, int lane,
                                                       uint32_t shfl_mask) {
  const float f[8] = {v[0].x, v[0].y, v[0].z, v[0].w, v[1].x, v[1].y, v[1].z, v[1].w};
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i)
    amax = fmaxf(amax, fabsf(f[i]));
  amax = fmaxf(amax, __shfl_xor_sync(shfl_mask, amax, 2));
  amax = fmaxf(amax, __shfl_xor_sync(shfl_mask, amax, 1));
  const int e = mx_exponent_f32_value(amax);
  const float mul = mx_scale_mul(e);
  const uint32_t mask = qmx_payload_mask(e);
  uint32_t words[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const uint32_t p01 = e4m3x2_from_f32(__fmul_rn(f[4 * i], mul), __fmul_rn(f[4 * i + 1], mul));
    const uint32_t p23 =
        e4m3x2_from_f32(__fmul_rn(f[4 * i + 2], mul), __fmul_rn(f[4 * i + 3], mul));
    words[i] = (p01 | (p23 << 16)) & mask;
  }
  *reinterpret_cast<uint2 *>(payload + (lane & 3) * 8) = make_uint2(words[0], words[1]);
  if ((lane & 3) == 0)
    *scale_bf16 = uint16_t(ue8m0_byte_to_bf16_bits(mx_scale_byte(e)));
}

__device__ __forceinline__ const void *routed_act_src(uint8_t *arena, int t, int s, int tid) {
  return arena + arena::act_routed_off(s, t) + tid * 16;
}

__device__ __forceinline__ void routed_act_issue(const void *src, uint64_t &lo, uint64_t &hi) {
  asm volatile("{ .reg .b128 r; ld.relaxed.gpu.global.b128 r, [%2]; mov.b128 {%0, %1}, r; }"
               : "=l"(lo), "=l"(hi)
               : "l"(src)
               : "memory");
}
template <int kStageThreads>
__device__ __forceinline__ void down_stage_records(uint8_t *arena, uint32_t epoch, int t, int s,
                                                   uint8_t *smem, int tid, uint64_t first_lo,
                                                   uint64_t first_hi) {
  static_assert(2 * kStageThreads >= arena::kActRoutedRecords,
                "two records per staging thread cover the stream");
  float *raw = reinterpret_cast<float *>(smem + kDownRawOff);

  const int r1 = tid + kStageThreads;
  const bool v0 = tid < arena::kActRoutedRecords, v1 = r1 < arena::kActRoutedRecords;
  uint64_t lo[2] = {first_lo, 0}, hi[2] = {first_hi, 0};
  if (v1)
    routed_act_issue(routed_act_src(arena, t, s, r1), lo[1], hi[1]);
  // Both records are re-polled together until both carry this call's tag: a record that was stale
  // when first issued costs no extra round trip after the other one's (the loads of one pass are in
  // flight together).
  for (;;) {
    const bool m0 = v0 && uint32_t(hi[0] >> 32) != epoch, m1 = v1 && uint32_t(hi[1] >> 32) != epoch;
    if (!m0 && !m1)
      break;
    if (m0)
      routed_act_issue(routed_act_src(arena, t, s, tid), lo[0], hi[0]);
    if (m1)
      routed_act_issue(routed_act_src(arena, t, s, r1), lo[1], hi[1]);
  }
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int r = j == 0 ? tid : r1;
    if (j == 0 ? v0 : v1) {
      const float x = __uint_as_float(uint32_t(lo[j])), y = __uint_as_float(uint32_t(lo[j] >> 32)),
                  z = __uint_as_float(uint32_t(hi[j]));
      const int chunk = r / 6, part = r % 6, ch = chunk * 16 + part * 3;
      raw[ch] = x;

      if (part < 5) {
        raw[ch + 1] = y;
        raw[ch + 2] = z;
      }
    }
  }
}
__device__ __forceinline__ void down_stage_routed(uint8_t *arena, uint32_t epoch, int t, int s,
                                                  uint8_t *smem, int tid, uint64_t first_lo,
                                                  uint64_t first_hi) {
  constexpr int kThreads = 4 * kRoutedFGroups;
  constexpr uint32_t kTailMask =
      (kThreads % 32 == 0) ? 0xffffffffu : ((1u << (kThreads % 32)) - 1u);
  static_assert(kThreads <= kConsumerThreads && kThreads > 32,
                "selection-affine routed quantizer wave");
  (void)down_stage_records<kConsumerThreads>(arena, epoch, t, s, smem, tid, first_lo, first_hi);
  consumer_sync();
  if (tid < kThreads) {
    const int q = tid >> 2, quarter = tid & 3;
    const int g = q;
    const float *raw = reinterpret_cast<const float *>(smem + kDownRawOff);
    const float4 *src = reinterpret_cast<const float4 *>(raw + g * 32);
    const float4 v[2] = {src[2 * quarter], src[2 * quarter + 1]};
    qmx32_group32_f32_quad(v, smem + kBigOff + g * 32,
                           reinterpret_cast<uint16_t *>(smem + kBigOff + kDownAScl16Off) + g, tid,
                           tid < (kThreads / 32) * 32 ? 0xffffffffu : kTailMask);
  }
  consumer_sync();
}

__device__ __forceinline__ void down_cache_routed(uint8_t *smem, int g0, int lane,
                                                  uint32_t (&b0)[5], uint32_t (&b1)[5],
                                                  uint32_t (&sx)[5]) {
  const uint32_t act_s = smem_u32(smem + kBigOff);
  const uint32_t ascl_s = smem_u32(smem + kBigOff + kDownAScl16Off);
#pragma unroll
  for (int i = 0; i < 5; ++i) {
    const int g = g0 + i;

    b0[i] = lds_u32(act_s + uint32_t(g) * 32u + uint32_t(lane & 3) * 4u);
    b1[i] = lds_u32(act_s + uint32_t(g) * 32u + uint32_t(lane & 3) * 4u + 16u);
    sx[i] = lds_u16(ascl_s + uint32_t(g) * 2u) << 16;
  }
}

__device__ __forceinline__ void down_cache_shared(uint32_t act_s, uint32_t scl_s, int g0, int lane,
                                                  uint32_t (&b0)[5], uint32_t (&b1)[5],
                                                  uint32_t (&sb)[5]) {
#pragma unroll
  for (int i = 0; i < 5; ++i) {
    const int g = g0 + i;
    act_frag(act_s, kDownActStride, uint32_t(g) * 32u, lane, b0[i], b1[i]);
    sb[i] = lds_u32(scl_s + uint32_t(g) * 16u + uint32_t(lane & 3) * 4u);
  }
}

static_assert(kDownPageGroups == 10 && routed_down_scale_offset(0, 5, 0) == 80 &&
                  routed_down_scale_offset(0, 4, 0) == 64 &&
                  routed_down_scale_offset(1, 0, 0) == 160,
              "Down panel reader offsets match the packer");

// One MXFP8 Down page (64 rows x K320 = K half h of the slice): warp (tile = warp / 2, groups g0
// = 5 (warp & 1) .. + 4 of the page) accumulates its five K64 groups into run; b0 / b1 / sb are the
// activation fragments of slice groups 10 h + g0 .. + 4.
template <bool Shared>
__device__ __forceinline__ void down_page(Consumer &cons, bool reuse_slot, uint32_t page,
                                          const uint32_t (&b0)[5], const uint32_t (&b1)[5],
                                          const uint32_t (&sb)[5], int tile, int g0, int lane,
                                          float (&run)[4]) {
  constexpr uint32_t kScaleOff = page_scale_off(kDownPageTiles, kDownPageGroups);
  uint4 a[5];
  uint32_t sw[Shared ? 5 : 3];
#pragma unroll
  for (int i = 0; i < 5; ++i) {
    const int tg = tile * kDownPageGroups + g0 + i;
    a[i] = lds_128(page + uint32_t(tg) * kFragBytes + uint32_t(lane) * 16u);
    if constexpr (Shared)
      sw[i] = lds_u16(page + kScaleOff + uint32_t(tg) * 16u + uint32_t(lane >> 2) * 2u);
  }
  if constexpr (!Shared) {
    const uint32_t ss = page + kScaleOff + uint32_t(2 * tile + g0 / 5) * 80u;
    const uint32_t pair = uint32_t(lane >> 2);
    const uint2 four = lds_64(ss + pair * 8u);
    sw[0] = four.x;
    sw[1] = four.y;
    sw[2] = lds_u16(ss + 64u + pair * 2u);
  }
  if (reuse_slot)
    cons.release(lane);
  else
    cons.skip_release();
#pragma unroll
  for (int i = 0; i < 5; ++i) {
    float d[4];
    qmma_zero(d, a[i], b0[i], b1[i]);
    uint32_t raw;
    if constexpr (Shared)
      raw = sw[i];
    else
      raw = sw[i / 2] >> (16 * (i & 1));
    const uint32_t scale = ue8m0_pair_to_bf16x2(raw);
    const float sa_lo = __uint_as_float(scale << 16), sa_hi = __uint_as_float(scale & 0xffff0000u);
    if constexpr (Shared) {
      const float sb_lo = __uint_as_float(sb[i] << 16),
                  sb_hi = __uint_as_float(sb[i] & 0xffff0000u);
      scaled_accumulate_pair(run[0], run[2], d[0], d[2], sa_lo, sa_hi, sb_lo);
      scaled_accumulate_pair(run[1], run[3], d[1], d[3], sa_lo, sa_hi, sb_hi);
    } else {
      const float sx = __uint_as_float(sb[i]);
      scaled_accumulate_pair(run[0], run[2], d[0], d[2], sa_lo, sa_hi, sx);
    }
  }
}

__device__ __forceinline__ void down_page_fetch_routed(Consumer &cons, uint32_t page, int tile,
                                                       int g0, int lane, uint4 (&a)[5],
                                                       uint32_t (&sw)[3]) {
  constexpr uint32_t kScaleOff = page_scale_off(kDownPageTiles, kDownPageGroups);
#pragma unroll
  for (int i = 0; i < 5; ++i) {
    const int tg = tile * kDownPageGroups + g0 + i;
    a[i] = lds_128(page + uint32_t(tg) * kFragBytes + uint32_t(lane) * 16u);
  }
  const uint32_t ss = page + kScaleOff + uint32_t(2 * tile + g0 / 5) * 80u;
  const uint32_t pair = uint32_t(lane >> 2);
  const uint2 four = lds_64(ss + pair * 8u);
  sw[0] = four.x;
  sw[1] = four.y;
  sw[2] = lds_u16(ss + 64u + pair * 2u);
  cons.release(lane);
}
__device__ __forceinline__ void
down_page_compute_routed(const uint4 (&a)[5], const uint32_t (&sw)[3], const uint32_t (&b0)[5],
                         const uint32_t (&b1)[5], const uint32_t (&sb)[5], float (&run)[4]) {
#pragma unroll
  for (int i = 0; i < 5; ++i) {
    float d[4];
    qmma_zero(d, a[i], b0[i], b1[i]);
    const uint32_t raw = sw[i / 2] >> (16 * (i & 1));
    const uint32_t scale = ue8m0_pair_to_bf16x2(raw);
    const float sa_lo = __uint_as_float(scale << 16), sa_hi = __uint_as_float(scale & 0xffff0000u);
    const float sx = __uint_as_float(sb[i]);
    scaled_accumulate_pair(run[0], run[2], d[0], d[2], sa_lo, sa_hi, sx);
  }
}
__device__ __forceinline__ void down_store_partial(float *fold, int buf, int warp, int lane,
                                                   const float (&run)[4]) {
  if ((lane & 3) == 0) {
    float *w = fold + buf * kDownFoldFloats + (warp & 1) * kDownRowsPerPage + (warp >> 1) * 16;
    w[lane >> 2] = run[0];
    w[(lane >> 2) + 8] = run[2];
  }
}

constexpr int kRsLastItem0 = kRoutedDownPages - kDownBatch;
static_assert(kRoutedDownPages % kDownBatch == 0 && kRsLastItem0 > 0 &&
                  ((kRsLastItem0 / kDownBatch) & 1) == 0,
              "the last batch is a full batch after batch 0, in fold bank 0");
// The MXFP8 fold rows hold two K-half-chain partials p0 / p1 of a page row (warps 2 tile and
// 2 tile + 1, each over its five groups of both K320 pages); the NVFP4 fold rows hold the whole
// K = 640 reduction (the tensor core sums all ten K64 groups), so p1 is 0 and the same add chain
// stands.
__device__ __forceinline__ void rs_emit_record(const MoeArgsMx &a, const float *fold, int local,
                                               int t, int s, int j, int b, int rec, uint32_t epoch,
                                               float sgv, bool nv) {
  const int spread = down_spread_page(local & 3, a.rank, j + b);
  const int Ydst = spread / kDownPagesPerSlice, cp = spread % kDownPagesPerSlice;
  uint32_t w[3];
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    const int r = 3 * rec + i;
    float val = 0.f;
    if (r < kDownRowsPerPage) {
      const float p0 = fold[b * kDownFoldFloats + r];
      const float p1 = nv ? 0.f : fold[b * kDownFoldFloats + kDownRowsPerPage + r];
      val = __fadd_rn(__fadd_rn(0.f, p0), p1);
      if (nv)
        val = __fmul_rn(val, sgv); // Per-expert FC2 multiplier.
    }
    w[i] = __float_as_uint(val);
  }
  st_rec(a.peers[Ydst] + arena::moe_inbox1_off(epoch, a.rank, cp, t, s, rec), w[0], w[1], w[2],
         epoch);
}

__host__ __device__ constexpr bool rs_bank_protocol_valid() {
  for (int j = 2 * kDownBatch; j < kRoutedDownPages; j += kDownBatch) {
    const int jp = j - 2 * kDownBatch;
    if (((jp / kDownBatch) & 1) != ((j / kDownBatch) & 1) ||
        !(jp + 2 * kDownBatch < kRoutedDownPages) ||
        ((jp / kDownBatch) >> 1) != ((j / kDownBatch) >> 1) - 1)
      return false;
  }
  return true;
}
static_assert(rs_bank_protocol_valid() && kRoutedDownPages / kDownBatch == 7,
              "seven Down batches alternate two fold banks; every bank reuse is preceded by one "
              "free arrival");

constexpr int kRsEmitters = 2;
static_assert(kDownBatch % kRsEmitters == 0, "each emitter owns whole page slots of every batch");
__device__ __forceinline__ void down_rs_emitter(const MoeArgsMx &a, const uint32_t *epoch_word,
                                                int cta, uint8_t *smem, int lane,
                                                uint32_t sel_bar_s, uint32_t rs_item_bar_s,
                                                uint32_t rs_emit_bar_s, uint32_t rs_free_bar_s,
                                                int half, uint32_t sg_bar_s, bool nv) {

  mbar_wait(sel_bar_s, 0);
  if (!nv && reinterpret_cast<const Route *>(smem + kRouteOff)->uniform) {
    __syncwarp();
    if (lane == 0)
      mbar_arrive(rs_emit_bar_s);
    return;
  }
  const int t = cta / kCtasPerToken, local = cta % kCtasPerToken, s = local / 4;
  const uint32_t epoch = epoch_get(epoch_word);
  float sgv = 0.f;
  if (nv) {
    mbar_wait(sg_bar_s, 0);
    sgv = *reinterpret_cast<const float *>(smem + kDownSgOff);
  }
#pragma unroll 1
  for (int j = 0; j < kRoutedDownPages; j += kDownBatch) {
    const int bank = (j / kDownBatch) & 1;
    const uint32_t use = uint32_t(j / kDownBatch) >> 1;
    const float *fold =
        reinterpret_cast<const float *>(smem + kFoldOff + bank * kDownFoldBankBytes);
#pragma unroll 1
    for (int b = half; b < kDownBatch; b += kRsEmitters) {
      mbar_wait(rs_item_bar_s + 8u * uint32_t(bank * kDownBatch + b), use & 1u);
      if (lane < kRsRecPerTok)
        rs_emit_record(a, fold, local, t, s, j, b, lane, epoch, sgv, nv);
    }
    __syncwarp();
    if (lane == 0 && j + 2 * kDownBatch < kRoutedDownPages)
      mbar_arrive(rs_free_bar_s + 8u * uint32_t(bank));
  }
  __syncwarp();
  if (lane == 0)
    mbar_arrive(rs_emit_bar_s);
}

// Routed Down of one (token, selection, sibling slab) on MXFP8 pages: the sibling's 28 64-row
// pages in spread order, each as two K320 half pages (ring items 2 k, 2 k + 1) accumulated in
// registers before the page's fold store; batches of four pages alternate the two fold banks.
__device__ __forceinline__ void down_token_slice(Consumer &cons, const MoeArgsMx &a, uint8_t *arena,
                                                 uint32_t epoch, int cta, uint8_t *smem, int tid,
                                                 int lane, int warp, uint32_t rs_item_bar_s,
                                                 uint32_t rs_free_bar_s) {
  const int t = cta / kCtasPerToken;
  const int local = cta % kCtasPerToken, s = local / 4;
  const int tile = warp >> 1, g0 = (warp & 1) * 5;
  constexpr int kItems = kRoutedDownPages * kDownKPages;

  uint64_t rec_lo = 0, rec_hi = 0;
  if (tid < arena::kActRoutedRecords)
    routed_act_issue(routed_act_src(arena, t, s, tid), rec_lo, rec_hi);
  down_stage_routed(arena, epoch, t, s, smem, tid, rec_lo, rec_hi);
  uint32_t b0[kDownKPages][5], b1[kDownKPages][5], sx[kDownKPages][5];
#pragma unroll
  for (int h = 0; h < kDownKPages; ++h)
    down_cache_routed(smem, kDownPageGroups * h + g0, lane, b0[h], b1[h], sx[h]);
#pragma unroll 1
  for (int j = 0; j < kRoutedDownPages; j += kDownBatch) {
    const int bank = (j / kDownBatch) & 1;
    const uint32_t use = uint32_t(j / kDownBatch) >> 1;
    float *fold = reinterpret_cast<float *>(smem + kFoldOff + bank * kDownFoldBankBytes);
    if (use > 0u)
      mbar_wait(rs_free_bar_s + 8u * uint32_t(bank), (use - 1u) & 1u);
#pragma unroll 1
    for (int b = 0; b < kDownBatch; ++b) {
      const int page_idx = j + b;
      float run[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int h = 0; h < kDownKPages; ++h) {
        const int item = page_idx * kDownKPages + h;
        const uint32_t page = cons.acquire();
        down_page<false>(cons, item + kRingSlots < kItems, page, b0[h], b1[h], sx[h], tile, g0,
                         lane, run);
      }
      down_store_partial(fold, b, warp, lane, run);
      mbar_arrive(rs_item_bar_s + 8u * uint32_t(bank * kDownBatch + b));
    }
  }
  consumer_sync();
}

// ---- NVFP4 routed Down (sparse layers) ---------------------------------------------------------
// tcgen05.mma.kind::mxf4nvf4 over the 28 ring items of the sibling's slab: item 2 i + h = the two
// pages of pair i in spread order as one M128 tile (rows 0..63 page 2 i, rows 64..127 page
// 2 i + 1) x K half h of the slice (five K64 groups), both halves accumulating into pair
// accumulator i. A = the item's codes [rb 16][kc 10][row 8][16 B] (8-row core matrices kDownTcSbo
// = 1280 B apart, K32 columns 128 B apart: group g starts at 256 g with LBO 128); its five 512-B
// SFA blocks follow at kDownItem4ScaleOff (block g: word c of lane l = the scale of tile row
// 32 c + l). B = the selection's h quantized here to NVFP4: codes K-major at kBigOff [320 B], the
// zero tail [320, 448) that the shifted N columns 1..7 of the B descriptor read (up to byte 432),
// the 40 block scales at kBigOff + kDtHScaleOff, the FP32 staging at kDownRawOff; N column 0 is
// the consumed one. TMEM (the GU's allocation): [0, 112) one 8-column accumulator per pair
// (kDtAccCol + 8 i), [128, 256) four SFA banks of 32 columns, one per ring slot (group g at bank +
// 4 g, 20 columns used, column c of a set = tile rows 32 c..32 c + 31 in every lane quarter),
// [256, 288) the h SFB words (K64 group k of the slice at column pair k) at two-column spacing
// with zero odd columns.
constexpr uint32_t kDtAccCol = 0;      // pair accumulators: columns 8 i .. 8 i + 7
constexpr uint32_t kDtSfaCol = 128;    // first SFA bank (kDtSfaBank columns per slot)
constexpr uint32_t kDtSfaBank = 24u;   // SFA columns per NVFP4 ring slot (20 used; 8-aligned)
constexpr uint32_t kDtSfbCol = 272;    // h block scales, one column pair per K64 group
constexpr uint32_t kDtHScaleOff = 512; // kBigOff + 512: the 40 h block scale bytes
constexpr int kDown4Pairs = kRoutedDownPages / 2;      // 14 page pairs = accumulators
constexpr int kDown4Items = kDown4Pairs * kDownKPages; // 28 ring items
constexpr int kDtHGroups = kRoutedF / 64;              // 10 K64 groups of the h slice
constexpr int kDtBarId = 12;                           // named barrier of warps 0..3 (128 threads)
static_assert(kRoutedDownPages % 2 == 0 && kDownBatch % 2 == 0 && kDown4Items > kRingSlots &&
                  kDtHGroups == kDownKPages * kDownTcGroups && 8u * kDown4Pairs <= kDtSfaCol &&
                  kDtSfaCol + kDtSfaBank * kNvSlots <= kDtSfbCol && kDtSfbCol + 32u <= kTcCols &&
                  2u * kDtHGroups <= 32u && kDtHScaleOff >= uint32_t(kRoutedF / 2) + 128u &&
                  kDtHScaleOff + kRoutedFBlocks <= kDownRawOff &&
                  kDownFoldFloats == 2 * kDownRowsPerPage,
              "NVFP4 Down on tcgen05: two pages per ring item (one M128 tile) over one K half, 14 "
              "pair accumulators, four SFA banks, one SFB block of 10 column pairs; the h codes / "
              "scales sit below the FP32 staging");
__device__ __forceinline__ void down_stage_tc(uint8_t *arena, uint32_t epoch, int t, int s,
                                              uint8_t *smem, int tid, uint64_t first_lo,
                                              uint64_t first_hi, float gs, float alpha2) {
  float *raw = reinterpret_cast<float *>(smem + kDownRawOff);
  down_stage_records<128>(arena, epoch, t, s, smem, tid, first_lo, first_hi);
  named_sync(kDtBarId, 128);
  constexpr int kHalves = kRoutedF / 8;
  constexpr int kQuantThreads = (kHalves + 31) / 32 * 32;
  static_assert(kHalves == 80 && kQuantThreads <= 128 && kRoutedF / 2 + 128 <= int(kDtHScaleOff),
                "warps 0..3 stage the slice, three warps quantize it");
  if (tid < kQuantThreads) {
    float v[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float hmax = 0.f;
    if (tid < kHalves) {
      const float4 *src = reinterpret_cast<const float4 *>(raw + 8 * tid);
      const float4 v0 = src[0], v1 = src[1];
      v[0] = v0.x, v[1] = v0.y, v[2] = v0.z, v[3] = v0.w, v[4] = v1.x, v[5] = v1.y, v[6] = v1.z,
      v[7] = v1.w;
#pragma unroll
      for (int i = 0; i < 8; ++i)
        hmax = fmaxf(hmax, fabsf(v[i]));
    }
    const float bmax = fmaxf(hmax, __shfl_xor_sync(0xffffffffu, hmax, 1));
    if (tid < kHalves) {
      float mul;
      const uint32_t sf = nvfp4_static_sf(bmax, gs, mul);
      *reinterpret_cast<uint32_t *>(smem + kBigOff + 4 * tid) = nvfp4_codes8(v, mul);
      if ((tid & 1) == 0)
        smem[kBigOff + kDtHScaleOff + tid / 2] = uint8_t(sf);
    }
    if (tid < 32)
      *reinterpret_cast<uint32_t *>(smem + kBigOff + kRoutedF / 2 + 4 * tid) = 0u;
    if (tid == 0)
      *reinterpret_cast<float *>(smem + kDownSgOff) = alpha2;
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  named_sync(kDtBarId, 128);
}
// Accumulator of pair e -> fold rows, by warps 4..7: quarter q = warp & 3 holds tile rows 32 q ..
// 32 q + 31 = rows 32 (q & 1) + lane of page 2 e + q / 2 (a spread position); the page's batch
// n = page / 4 selects fold bank n & 1 and page slot b = page % 4; use n / 2 of the bank first
// waits rs_free[bank] (the emitters released the bank's previous batch); lane 0 arrives
// rs_item[bank * 4 + b] (count 2 = the two quarter warps of the page; moe_body initialises the
// barrier with that count under nv). Rows 64..127 of the page's fold stay unwritten: the K
// reduction is complete in the accumulator (rs_emit_record adds p1 = 0).
__device__ __forceinline__ void down_tc_epilogue(uint8_t *smem, uint32_t tmem, int e, int warp,
                                                 int lane, uint32_t rs_item_bar_s,
                                                 uint32_t rs_free_bar_s) {
  const int q = warp & 3, pg = 2 * e + (q >> 1);
  const int n = pg / kDownBatch, bank = n & 1, b = pg % kDownBatch;
  const uint32_t use = uint32_t(n) >> 1;
  const float v = tc_ld1(tmem + (uint32_t(q * 32) << 16) + kDtAccCol + 8u * uint32_t(e));
  if (use > 0u)
    mbar_wait(rs_free_bar_s + 8u * uint32_t(bank), (use - 1u) & 1u);
  float *fold =
      reinterpret_cast<float *>(smem + kFoldOff + bank * kDownFoldBankBytes) + b * kDownFoldFloats;
  const int row = 32 * (q & 1) + lane;
  fold[row] = v;
  __syncwarp();
  if (lane == 0)
    mbar_arrive(rs_item_bar_s + 8u * uint32_t(bank * kDownBatch + b));
}
__device__ __forceinline__ void
down_token_slice4(Consumer &cons, uint8_t *arena, uint32_t epoch, int cta, uint8_t *smem, int tid,
                  int lane, int warp, uint32_t rs_item_bar_s, uint32_t rs_free_bar_s,
                  uint32_t mma_bar_s, uint32_t pair_bar_s, uint32_t sg_bar_s,
                  const uint32_t *tmem_slot, uint32_t sfull_bar_s, float gs, float alpha2) {
  const int t = cta / kCtasPerToken;
  const int local = cta % kCtasPerToken, s = local / 4;
  const uint32_t tmem = *reinterpret_cast<const volatile uint32_t *>(tmem_slot);
  const uint32_t item0 = cons.item;
  if (warp < 4) {
    uint64_t rec_lo = 0, rec_hi = 0;
    routed_act_issue(routed_act_src(arena, t, s, tid), rec_lo, rec_hi);
    down_stage_tc(arena, epoch, t, s, smem, tid, rec_lo, rec_hi, gs, alpha2);
    if (tid == 0)
      mbar_arrive(sg_bar_s);
    tc_fence_after();
    {
      const uint32_t hs = smem_u32(smem + kBigOff + kDtHScaleOff);
      uint32_t sf[16];
#pragma unroll
      for (int j = 0; j < 16; ++j)
        sf[j] = j < kDtHGroups ? lds_u32(hs + 4u * uint32_t(j)) : 0u;
      tc_st_sfb_n(tmem + (uint32_t(warp * 32) << 16) + kDtSfbCol, sf, 16);
      asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
    }
    tc_fence_before();
    named_sync(kDtBarId, 128);
    if (warp < 2) {
      // MMA issuer warps: warp 0 the even pairs, warp 1 the odd pairs (items 2 pair, 2 pair + 1),
      // converged with one elected lane issuing (as in gate_up_slab4); each pair's accumulator
      // receives its two K halves in order, and every ring slot belongs to one issuer warp
      const int par = warp;
      const uint32_t tm = __reduce_or_sync(0xffffffffu, tmem);
      tc_fence_after();
      const uint32_t h_s = __reduce_or_sync(0xffffffffu, smem_u32(smem + kBigOff));
      const uint32_t ring_s = __reduce_or_sync(0xffffffffu, cons.ring.ring_s);
#pragma unroll 1
      for (int i = kDownKPages * par; i < kDown4Items;
           i += (i % kDownKPages == kDownKPages - 1) ? 1 + kDownKPages : 1) {
        const int pair = i / kDownKPages, h = i % kDownKPages;
        // B = K64 groups 5 h .. 5 h + 4 of the h codes (32 B each) at the item's K half.
        const uint32_t hb_s = h_s + 32u * uint32_t(kDownTcGroups * h);
        const uint32_t item = item0 + uint32_t(i);
        const uint32_t slot = item % uint32_t(kNvSlots), ph = (item / uint32_t(kNvSlots)) & 1u;
        const uint32_t page = ring_s + slot * kNvSlotBytes;
        const uint32_t sfa = tm + kDtSfaCol + kDtSfaBank * slot;
        uint64_t ad[kDownTcGroups], sd[kDownTcGroups];
#pragma unroll
        for (int g = 0; g < kDownTcGroups; ++g) {
          ad[g] = tc_desc(page + 256u * uint32_t(g), 128u, kDownTcSbo);
          sd[g] = tc_desc(page + kDownItem4ScaleOff + kTcSfBlockBytes * uint32_t(g), 128u, 128u);
        }
        // The slot's previous Down item i - kNvSlots may belong to the other issuer warp (pairs
        // alternate warps; slots do not), so its retirement (dmma, which the producer also waits
        // before refilling the slot) is observed first: a parity wait on the slot's full / sfull
        // barriers is only exact once the previous phase has completed. Then the item's scales
        // (sfull, Down pass i / kNvSlots of the slot) and codes (the ring's full barrier) landed,
        // and the slot's SFA bank is free (its last reader was item i - kNvSlots).
        if (i >= kNvSlots)
          mbar_wait(mma_bar_s + slot * 8u, uint32_t(i / kNvSlots - 1) & 1u);
        (void)sfull_bar_s;
        mbar_wait(cons.ring.full_s + slot * 8u, ph); // codes and scales: one bulk copy
        tc_fence_after();
        if (tc_elect_one()) {
#pragma unroll
          for (int g = 0; g < kDownTcGroups; ++g)
            tc_cp_sfa(sfa + 4u * uint32_t(g), sd[g]);
#pragma unroll
          for (int g = 0; g < kDownTcGroups; ++g) {
            const int k = kDownTcGroups * h + g; // K64 group of the slice
            tc_mma_nvf4(tm + kDtAccCol + 8u * uint32_t(pair), ad[g],
                        tc_desc(hb_s + 32u * uint32_t(g), 16u, 128u), sfa + 4u * uint32_t(g),
                        tm + kDtSfbCol + 2u * uint32_t(k), uint32_t(k != 0));
          }
          // dmma: the slot's release for item i + kNvSlots (producer refill, the next issuer's
          // guard); the last use of each slot has no successor, so it is not committed and every
          // commit of this launch is awaited (the pair barriers by warps 4..7).
          if (i < kDown4Items - kNvSlots)
            tc_commit(mma_bar_s + slot * 8u);
          if (h == kDownKPages - 1)
            tc_commit(pair_bar_s + 8u * uint32_t(pair));
        }
        __syncwarp();
      }
    }
  } else {
    // warps 4..7: drain the pair accumulators as their second item's MMAs retire (pair barrier,
    // one use per launch), in pair order
    tc_fence_after();
#pragma unroll 1
    for (int e = 0; e < kDown4Pairs; ++e) {
      mbar_wait(pair_bar_s + 8u * uint32_t(e), 0u);
      tc_fence_after();
      down_tc_epilogue(smem, tmem, e, warp, lane, rs_item_bar_s, rs_free_bar_s);
    }
  }
  cons.item += uint32_t(kDown4Items);
  tc_fence_before();
  consumer_sync();
  if (warp == 0) {
    tc_fence_after();
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tmem), "r"(kTcCols)
                 : "memory");
  }
}

// Token-uniform MXFP8 route (every token's logits equal, the dense-FFN layers): one copy of the
// expert's pages serves the eight tokens. The slab group's 20 GU tiles are spread over the five
// CTAs t < kUniGuCtas of the cohort (four tiles each); every cohort CTA t takes the sibling's Down
// pages t, t + 8, .. of the spread order. The cohort CTAs t >= kUniGuCtas (no routed GU: they only
// wait for the selection's h records) first help with the shared expert: they claim shared GU tiles
// and shared Down pages exactly like the shared roles (gate_up_shared / down_shared_claimed on the
// same claim words), then run their routed Down.
constexpr int kUniGuCtas = 5;
constexpr int kUniTilesPerCta = kGuSlabTiles / kUniGuCtas;
static_assert(
    kUniGuCtas * kUniTilesPerCta == kGuSlabTiles && kUniGuCtas <= kQ && kUniTilesPerCta == 4 &&
        kQ * kUniTilesPerCta * 8 == kConsumerThreads,
    "five GU CTAs of four tiles per slab group; one epilogue thread per (token, channel)");
__device__ __forceinline__ void uni_gu_page(Consumer &cons, uint32_t page_s,
                                            const uint32_t (&b0)[7], const uint32_t (&b1)[7],
                                            const uint32_t (&sb)[7], int warp, int lane,
                                            float (&run)[4]) {
  constexpr uint32_t kScaleOff = page_scale_off(1, kGuPageGroups);
  uint4 a[7];
#pragma unroll
  for (int i = 0; i < 7; ++i)
    a[i] = lds_128(page_s + uint32_t(warp * 7 + i) * kFragBytes + uint32_t(lane) * 16u);
  const uint32_t ss = page_s + kScaleOff + uint32_t(warp) * 112u, pair = uint32_t(lane >> 2);
  const uint2 four = lds_64(ss + pair * 8u);
  const uint32_t sw[4] = {four.x, four.y, lds_u32(ss + 64u + pair * 4u),
                          lds_u16(ss + 96u + pair * 2u)};
  cons.release(lane);
#pragma unroll
  for (int i = 0; i < 7; ++i) {
    float d[4];
    qmma_zero(d, a[i], b0[i], b1[i]);
    const uint32_t scale = ue8m0_pair_to_bf16x2(sw[i / 2] >> (16 * (i & 1)));
    const float sa_lo = __uint_as_float(scale << 16), sa_hi = __uint_as_float(scale & 0xffff0000u);
    scaled_accumulate_pair(run[0], run[2], d[0], d[2], sa_lo, sa_hi, __uint_as_float(sb[i] << 16));
    scaled_accumulate_pair(run[1], run[3], d[1], d[3], sa_lo, sa_hi,
                           __uint_as_float(sb[i] & 0xffff0000u));
  }
}
__device__ __forceinline__ void down_shared_claimed(Consumer &cons, const MoeArgsMx &a,
                                                    uint8_t *arena, uint32_t epoch, uint8_t *smem,
                                                    const int *tile_q, int tid, int lane, int warp);
__device__ __forceinline__ void uni_token_slice(Consumer &cons, const MoeArgsMx &a, uint8_t *arena,
                                                uint32_t epoch, uint32_t epoch_b, int cta,
                                                uint8_t *smem, int tid, int lane, int warp,
                                                uint32_t xq_bar_s, const int *tile_q) {
  const int t = cta / kCtasPerToken, local = cta % kCtasPerToken, s = local / 4, g = local & 3;
  float *fold = reinterpret_cast<float *>(smem + kFoldOff);
  mbar_wait(xq_bar_s, 0);
  if (t >= kUniGuCtas) {
    // Shared-expert helper: the generic smem writes of ROUTE (and of the router job) precede the
    // bulk copies of the shared GU staging into the same region (proxy fence here, the consumer
    // barrier at the top of gate_up_shared); the xq barrier's phase 0 was this CTA's own token row
    // (waited above), the staging takes phase 1.
    fence_proxy_async();
    gate_up_shared(cons, arena, smem, tile_q, xq_bar_s, epoch, epoch_b, tid, lane, warp, 1u);
    down_shared_claimed(cons, a, arena, epoch, smem, tile_q, tid, lane, warp);
  }
  if (t < kUniGuCtas) {
    if (tid == 0) {
      counter_spin8(arena, kCntNorm, uint32_t(kQ) * epoch_b);
      fence_proxy_async_global();
      mbar_arrive_expect_tx(xq_bar_s, uint32_t(kQ) * (kH + kG));
#pragma unroll 1
      for (int k = 0; k < kQ; ++k)
        bulk_g2s(smem_u32(smem + kBigOff + k * kActStride), arena + arena::kXq + size_t(k) * kH, kH,
                 xq_bar_s);
      bulk_g2s(smem_u32(smem + kXsRawOff), arena + arena::kXqScales, uint32_t(kQ) * kG, xq_bar_s);
    }
    mbar_wait(xq_bar_s, 1);
    const uint8_t *raw = smem + kXsRawOff;
    uint16_t *scales = reinterpret_cast<uint16_t *>(smem + kActScaleOff);
    for (int i = tid; i < kQ * kG; i += kConsumerThreads)
      scales[i] = uint16_t(ue8m0_byte_to_bf16_bits(raw[(i % kQ) * kG + i / kQ]));
    consumer_sync();
    uint32_t b0[kGuPages][7], b1[kGuPages][7], bs[kGuPages][7];
    gu_cache<true>(smem_u32(smem + kBigOff), smem_u32(smem + kActScaleOff), warp, lane, b0, b1, bs);
#pragma unroll 1
    for (int tile = 0; tile < kUniTilesPerCta; ++tile) {
      float run[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int p = 0; p < kGuPages; ++p)
        uni_gu_page(cons, cons.acquire(), b0[p], b1[p], bs[p], warp, lane, run);
      float *f = fold + (warp * kUniTilesPerCta + tile) * kQ * 16;
      const int c = lane & 3, r = lane >> 2;
      f[(2 * c) * 16 + r] = run[0];
      f[(2 * c + 1) * 16 + r] = run[1];
      f[(2 * c) * 16 + 8 + r] = run[2];
      f[(2 * c + 1) * 16 + 8 + r] = run[3];
    }
    consumer_sync();
    {
      // Thread = (token tk, channel c of the CTA's 32): tile c / 8, tile row c % 8; the CTA's
      // channels are 16-channel chunks 2 (kUniGuCtas-cohort position) .. of slab group g, so the
      // record index follows the chunk (first_ch / 16) and the position inside it.
      constexpr int kCh = kUniTilesPerCta * 8;
      const int tk = tid / kCh, c = tid % kCh, tile = c >> 3, r = c & 7;
      float gate = 0.f, up = 0.f;
#pragma unroll
      for (int w = 0; w < kConsumerWarps; ++w) {
        const float *f = fold + (w * kUniTilesPerCta + tile) * kQ * 16 + tk * 16;
        gate = __fadd_rn(gate, f[r]);
        up = __fadd_rn(up, f[8 + r]);
      }
      gate = round_bf16(gate);
      up = round_bf16(up);
      const float gg = fminf(gate, 7.0f), u = fminf(fmaxf(up, -7.0f), 7.0f);
      const float t_u = __fadd_rn(u, 1.0f);
      const float act = __fmul_rn(__fmul_rn(gg, sigmoid_f32(__fmul_rn(1.702f, gg))), t_u);
      const float next1 = __shfl_down_sync(0xffffffffu, act, 1, 16);
      const float next2 = __shfl_down_sync(0xffffffffu, act, 2, 16);
      const int in_half = c & 15;
      const int chunk = (g * kGuSlabChannels + t * kCh + c) / 16;
      if (in_half % 3 == 0)
        routed_act_store(arena + arena::act_routed_off(s, tk) +
                             size_t(chunk * 6 + in_half / 3) * 16,
                         act, in_half < 15 ? next1 : 0.f, in_half < 15 ? next2 : 0.f, epoch);
    }
    consumer_sync();
  }
  constexpr int kRecs = kQ * arena::kActRoutedRecords;
  constexpr int kPer = (kRecs + kConsumerThreads - 1) / kConsumerThreads;
  float *rawf = reinterpret_cast<float *>(smem + kDownRawOff);
  uint64_t lo[kPer], hi[kPer];
  uint32_t pending = 0u;
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    const int i = tid + j * kConsumerThreads;
    if (i < kRecs) {
      routed_act_issue(
          routed_act_src(arena, i / arena::kActRoutedRecords, s, i % arena::kActRoutedRecords),
          lo[j], hi[j]);
      pending |= 1u << j;
    }
  }
  // Every record still missing this call's tag is re-polled in the same pass (the loads of a pass
  // are in flight together), so stale records cost one round trip per pass instead of one each.
  for (;;) {
    uint32_t miss = 0u;
#pragma unroll
    for (int j = 0; j < kPer; ++j)
      if (((pending >> j) & 1u) && uint32_t(hi[j] >> 32) != epoch)
        miss |= 1u << j;
    if (!miss)
      break;
#pragma unroll
    for (int j = 0; j < kPer; ++j)
      if ((miss >> j) & 1u) {
        const int i = tid + j * kConsumerThreads;
        routed_act_issue(
            routed_act_src(arena, i / arena::kActRoutedRecords, s, i % arena::kActRoutedRecords),
            lo[j], hi[j]);
      }
    pending = miss;
  }
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    const int i = tid + j * kConsumerThreads;
    if (i < kRecs) {
      const int tk = i / arena::kActRoutedRecords, r = i % arena::kActRoutedRecords;
      const int ch = (r / 6) * 16 + (r % 6) * 3;
      float *dst = rawf + tk * kRoutedF + ch;
      dst[0] = __uint_as_float(uint32_t(lo[j]));
      if (r % 6 < 5) {
        dst[1] = __uint_as_float(uint32_t(lo[j] >> 32));
        dst[2] = __uint_as_float(uint32_t(hi[j]));
      }
    }
  }
  consumer_sync();
  static_assert((kQ * kRoutedFGroups * 4) % 32 == 0, "whole warps of four-lane quantizer quads");
  for (int i = tid; i < kQ * kRoutedFGroups * 4; i += kConsumerThreads) {
    const int q = i >> 2, tk = q / kRoutedFGroups, gq = q % kRoutedFGroups;
    const float4 *src = reinterpret_cast<const float4 *>(rawf + tk * kRoutedF + gq * 32);
    const float4 v[2] = {src[2 * (i & 3)], src[2 * (i & 3) + 1]};
    qmx32_group32_f32_quad(v, smem + kBigOff + tk * kDownActStride + gq * 32,
                           reinterpret_cast<uint16_t *>(smem + kBigOff + kSharedAScl16Off) +
                               gq * kQCap + tk,
                           i, 0xffffffffu);
  }
  consumer_sync();
  const int tile = warp >> 1, g0 = (warp & 1) * 5;
  uint32_t b0[kDownKPages][5], b1[kDownKPages][5], sb[kDownKPages][5];
#pragma unroll
  for (int h = 0; h < kDownKPages; ++h)
    down_cache_shared(smem_u32(smem + kBigOff), smem_u32(smem + kBigOff + kSharedAScl16Off),
                      kDownPageGroups * h + g0, lane, b0[h], b1[h], sb[h]);
#pragma unroll 1
  for (int k = t; k < kRoutedDownPages; k += kQ) {
    float run[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int h = 0; h < kDownKPages; ++h) {
      uint4 pa[5];
      uint32_t psw[3];
      down_page_fetch_routed(cons, cons.acquire(), tile, g0, lane, pa, psw);
#pragma unroll
      for (int i = 0; i < 5; ++i) {
        float d[4];
        qmma_zero(d, pa[i], b0[h][i], b1[h][i]);
        const uint32_t scale = ue8m0_pair_to_bf16x2(psw[i / 2] >> (16 * (i & 1)));
        const float sa_lo = __uint_as_float(scale << 16),
                    sa_hi = __uint_as_float(scale & 0xffff0000u);
        scaled_accumulate_pair(run[0], run[2], d[0], d[2], sa_lo, sa_hi,
                               __uint_as_float(sb[h][i] << 16));
        scaled_accumulate_pair(run[1], run[3], d[1], d[3], sa_lo, sa_hi,
                               __uint_as_float(sb[h][i] & 0xffff0000u));
      }
    }
    float *f = fold + (warp & 1) * (kQ * kDownRowsPerPage);
    const int c = lane & 3, r = tile * 16 + (lane >> 2);
    f[(2 * c) * kDownRowsPerPage + r] = run[0];
    f[(2 * c + 1) * kDownRowsPerPage + r] = run[1];
    f[(2 * c) * kDownRowsPerPage + r + 8] = run[2];
    f[(2 * c + 1) * kDownRowsPerPage + r + 8] = run[3];
    consumer_sync();
    if (tid < kQ * kRsRecPerTok) {
      const int tk = tid / kRsRecPerTok, rec = tid % kRsRecPerTok;
      const int spread = down_spread_page(g, a.rank, k);
      uint32_t w[3];
#pragma unroll
      for (int i = 0; i < 3; ++i) {
        const int r3 = 3 * rec + i;
        float val = 0.f;
        if (r3 < kDownRowsPerPage)
          val = __fadd_rn(__fadd_rn(0.f, fold[tk * kDownRowsPerPage + r3]),
                          fold[kQ * kDownRowsPerPage + tk * kDownRowsPerPage + r3]);
        w[i] = __float_as_uint(val);
      }
      st_rec(a.peers[spread / kDownPagesPerSlice] +
                 arena::moe_inbox1_off(epoch, a.rank, spread % kDownPagesPerSlice, tk, s, rec),
             w[0], w[1], w[2], epoch);
    }
    consumer_sync();
  }
}
static_assert(kConsumerWarps * kUniTilesPerCta * kQ * 16 * 4 <= kFoldBytes &&
                  2 * kQ * kDownRowsPerPage * 4 <= kFoldBytes &&
                  kDownRawOff >= kSharedAScl16Off + kRoutedFGroups * kQCap * 2 &&
                  kDownRawOff + uint32_t(kQ) * kRoutedF * 4 <= kBigBytes,
              "token-uniform GU / Down folds and the eight-token FP32 staging fit");

// Shared expert's Down of the 64-row pages this CTA's producer claims (tile_q[slot] of a page's
// first ring item = its index P = 14 Y + p: page p of owner slice Y, -1 = the terminal item; a CTA
// whose first Down item is the terminal one stages nothing): each page as two K320 half pages (two
// consecutive ring items) accumulated in registers before the page's fold store and its RS records
// to owner Y (a page's arithmetic and records do not depend on which CTA computes it). The
// activation image waits for the 80 shared GU tiles' epoch words (each released after its batch's
// kAct stores; acquired here by the polling threads, then the consumer barrier), not for the shared
// CTAs' arrivals. Every Down item is released (the producer may still wait for the terminal item's
// slot).
__device__ __forceinline__ void down_shared_claimed(Consumer &cons, const MoeArgsMx &a,
                                                    uint8_t *arena, uint32_t epoch, uint8_t *smem,
                                                    const int *tile_q, int tid, int lane,
                                                    int warp) {
  constexpr int kLanes = 2 * kQ * kRoutedFGroups;
  static_assert(kLanes % 32 == 0, "pair partners stay inside whole quantizer warps");
  static_assert(kGuTilesPerExpert <= kConsumerThreads, "one polling thread per shared GU tile");
  uint32_t page_s = cons.acquire();
  int P = tile_q[cons.item % uint32_t(kRingSlots)];
  if (P < 0) {
    cons.release(lane);
    return;
  }
  if (tid < kGuTilesPerExpert) {
    const uint32_t *w = reinterpret_cast<const uint32_t *>(arena + kSharedTileEpochOff) + tid;
    while (ld_relaxed_gpu(w) != epoch)
      __nanosleep(32);
    fence_acquire_gpu();
  }
  consumer_sync();
  for (int i = tid; i < kLanes; i += kConsumerThreads) {
    const int q = i >> 1, half = i & 1;
    const int t = q / kRoutedFGroups, g = q % kRoutedFGroups;
    const uint4 *src =
        reinterpret_cast<const uint4 *>(arena + arena::kAct + (size_t(t) * kSharedF + g * 32) * 2);
    const uint4 v[2] = {src[2 * half], src[2 * half + 1]};
    qmx_group32_bf16_pair(v, smem + kBigOff + t * kDownActStride + g * 32,
                          reinterpret_cast<uint16_t *>(smem + kBigOff + kSharedAScl16Off) +
                              g * kQCap + t,
                          i, 0xffffffffu);
  }
  consumer_sync();
  const uint32_t act_s = smem_u32(smem + kBigOff),
                 scl_s = smem_u32(smem + kBigOff + kSharedAScl16Off);
  const int tile = warp >> 1, g0 = (warp & 1) * 5;
  uint32_t b0[kDownKPages][5], b1[kDownKPages][5], sb[kDownKPages][5];
#pragma unroll
  for (int h = 0; h < kDownKPages; ++h)
    down_cache_shared(act_s, scl_s, kDownPageGroups * h + g0, lane, b0[h], b1[h], sb[h]);
#pragma unroll 1
  for (int k = 0;; ++k) {
    const int Y = P / kDownPagesPerSlice, p = P - Y * kDownPagesPerSlice;
    float *fold =
        reinterpret_cast<float *>(smem + kFoldOff + (k & 1) * (kSharedDownFoldFloats * 4));
    float run[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int h = 0; h < kDownKPages; ++h) {
      if (h > 0)
        page_s = cons.acquire();
      down_page<true>(cons, true, page_s, b0[h], b1[h], sb[h], tile, g0, lane, run);
    }
    const int tok0 = 2 * (lane & 3), row0 = tile * 16 + (lane >> 2);
    float *dst = fold + (warp & 1) * kSharedDownHalfFloats + tok0 * kSharedDownFoldStride + row0;
    dst[0] = run[0];
    dst[kSharedDownFoldStride] = run[1];
    dst[8] = run[2];
    dst[kSharedDownFoldStride + 8] = run[3];
    consumer_sync();
    for (int i = tid; i < kQ * kRsRecPerTok; i += kConsumerThreads) {
      const int t = i / kRsRecPerTok, rec = i % kRsRecPerTok;
      uint32_t w3[3];
#pragma unroll
      for (int q = 0; q < 3; ++q) {
        const int r = 3 * rec + q;
        float val = 0.f;
        if (r < kDownRowsPerPage) {
          const float p0 = fold[t * kSharedDownFoldStride + r];
          const float p1 = fold[kSharedDownHalfFloats + t * kSharedDownFoldStride + r];
          val = __fadd_rn(__fadd_rn(0.f, p0), p1);
        }
        w3[q] = __float_as_uint(val);
      }
      st_rec(a.peers[Y] + arena::moe_inbox1_off(epoch, a.rank, p, t, kTopExperts, rec), w3[0],
             w3[1], w3[2], epoch);
    }
    page_s = cons.acquire();
    P = tile_q[cons.item % uint32_t(kRingSlots)];
    if (P < 0) {
      cons.release(lane);
      break;
    }
  }
  consumer_sync();
}

// The eight ranks' FP32 RS partials of three rows of one slot, summed in FP32 (kept FP32: the merge
// rounds the hidden row once).
__device__ __forceinline__ void owner_poll_sum(const uint8_t *base, size_t stride, uint32_t epoch,
                                               float &a0, float &a1, float &a2) {
  uint64_t lo[kWorld], hi[kWorld];
#pragma unroll
  for (int src = 0; src < kWorld; ++src)
    ld_rec(base + src * stride, lo[src], hi[src]);
  for (;;) {
    bool ok = true;
#pragma unroll
    for (int src = 0; src < kWorld; ++src)
      ok &= (uint32_t(hi[src] >> 32) == epoch);
    if (ok)
      break;
#pragma unroll
    for (int src = 0; src < kWorld; ++src)
      if (uint32_t(hi[src] >> 32) != epoch)
        ld_rec(base + src * stride, lo[src], hi[src]);
  }
  // Words 0 / 1 of every record (the lo 64 bits) are summed as f32x2 pairs: each lane is the same
  // RN add of the same two operands in the same tree as the scalar t0 / t1 chains (word 2 stays
  // scalar).
  const auto add2 = [](uint64_t x, uint64_t y) {
    uint64_t d;
    asm("{ .reg .b64 a, b;\n mov.b64 a, %1;\n mov.b64 b, %2;\n add.rn.f32x2 a, a, b;\n mov.b64 %0, "
        "a; }"
        : "=l"(d)
        : "l"(x), "l"(y));
    return d;
  };
  uint64_t t01[kWorld / 2];
  float t2[kWorld / 2];
#pragma unroll
  for (int src = 0; src < kWorld / 2; ++src) {
    t01[src] = add2(lo[src], lo[src + kWorld / 2]);
    t2[src] = __fadd_rn(__uint_as_float(uint32_t(hi[src])),
                        __uint_as_float(uint32_t(hi[src + kWorld / 2])));
  }
#pragma unroll
  for (int w = kWorld >> 2; w > 0; w >>= 1)
#pragma unroll
    for (int i = 0; i < w; ++i) {
      t01[i] = add2(t01[i], t01[i + w]);
      t2[i] = __fadd_rn(t2[i], t2[i + w]);
    }
  a0 = __uint_as_float(uint32_t(t01[0]));
  a1 = __uint_as_float(uint32_t(t01[0] >> 32));
  a2 = t2[0];
}

__device__ __forceinline__ uint32_t ag_generation(uint32_t epoch) {
  return ((epoch + 1u) >> 1) & 1u;
}
// Lanes rec 0..7 store the page's data records, lane rec 8 the page header (sign bits + epoch): one
// sys-scope store instruction per warp for a peer pair's 9 records. signs: bit i = bit 31 of
// hidden_page[4 i + 3] (formed at the merge).
__device__ __forceinline__ void ag_page_publish(uint8_t *packet, int rec,
                                                const uint32_t *hidden_page, uint32_t signs,
                                                uint32_t epoch) {
  const bool hdr = rec == kMoeAgRecPerPage;
  const int r = hdr ? 0 : rec;
  const uint32_t w0 = hidden_page[4 * r], w1 = hidden_page[4 * r + 1], w2 = hidden_page[4 * r + 2],
                 w3 = hidden_page[4 * r + 3];
  st_rec(packet + size_t(rec) * kRecBytes, hdr ? signs : w0, hdr ? 0u : w1, hdr ? 0u : w2,
         hdr ? epoch : ((w3 & 0x7fffffffu) | (ag_generation(epoch) << 31)));
}

// OWNER of token t, parts cp0 = 2 part0 and cp0 + 1 (two 64-row pages of this rank's owner slice):
// sums the eight ranks' RS partials of the five slots, merges the routed experts and the shared
// expert into the 128 hidden rows (sum_k w_k y_k + shared in FP32, one BF16 rounding), publishes
// the two all-gather packets (9 records each) into every rank's inbox2 slot of this rank (own slot
// included) and stores the own-slice rows of hidden_states / output / aux_out.
__device__ __forceinline__ void owner_token(const MoeArgsMx &a, uint8_t *arena, uint32_t epoch,
                                            int t, int part0, uint8_t *smem, int tid,
                                            uint32_t rs_emit_bar_s) {

  float *comp = reinterpret_cast<float *>(smem + kBigOff);
  const Route &R = *reinterpret_cast<const Route *>(smem + kRouteOff);
  constexpr int kRows = kPartsPerCta * kDownRowsPerPage;
  constexpr int kPollThreads = kPartsPerCta * kTokSlots * kRsRecPerTok;
  static_assert(kRows == 128 && kPollThreads <= kConsumerThreads && kRows <= kConsumerThreads,
                "two pages per OWNER CTA: 128 merge rows, 220 polling threads");
  const int cp0 = part0 * kPartsPerCta;
  const int row0 = cp0 * kDownRowsPerPage;
  const int col0 = a.rank * kOwnerRows;
  uint16_t rw16 = 0;
  if (tid < kRows)
    rw16 = reinterpret_cast<const uint16_t *>(a.residual_out)[size_t(t) * kH + col0 + row0 + tid];
  if (tid < kPollThreads) {
    const int page = tid / (kTokSlots * kRsRecPerTok), within = tid % (kTokSlots * kRsRecPerTok);
    const int component = within / kRsRecPerTok, rec = within - component * kRsRecPerTok;
    const int cp = cp0 + page;
    constexpr size_t kSrcStride =
        arena::moe_inbox1_off(0, 1, 0, 0, 0, 0) - arena::moe_inbox1_off(0, 0, 0, 0, 0, 0);
    float v0, v1, v2;
    owner_poll_sum(arena + arena::moe_inbox1_off(epoch, 0, cp, t, component, rec), kSrcStride,
                   epoch, v0, v1, v2);
    const int local = 3 * rec, r = cp * kDownRowsPerPage + local;
    const int nvalid = min(3, kDownRowsPerPage - local);
    const int page_end = (cp + 1) * kDownRowsPerPage;
    if (r < page_end)
      comp[component * kOwnerRows + r] = v0;
    if (nvalid > 1 && r + 1 < page_end)
      comp[component * kOwnerRows + r + 1] = v1;
    if (nvalid > 2 && r + 2 < page_end)
      comp[component * kOwnerRows + r + 2] = v2;
  }
  consumer_sync();
  const float w0 = R.w[t][0], w1 = R.w[t][1], w2 = R.w[t][2], w3 = R.w[t][3];
  const auto merge_row = [&](int r) -> float {
    float routed = __fmul_rn(comp[r], w0);
    routed = __fadd_rn(routed, __fmul_rn(comp[kOwnerRows + r], w1));
    routed = __fadd_rn(routed, __fmul_rn(comp[2 * kOwnerRows + r], w2));
    routed = __fadd_rn(routed, __fmul_rn(comp[3 * kOwnerRows + r], w3));
    return __fadd_rn(routed, comp[kTopExperts * kOwnerRows + r]);
  };
  uint16_t *hidden_page = reinterpret_cast<uint16_t *>(smem + kFoldOff);
  uint32_t *signs = reinterpret_cast<uint32_t *>(smem + kFoldOff + kRows * 2);
  if (tid < kRows)
    mbar_wait(rs_emit_bar_s, 0);
  uint16_t hbits = 0;
  if (tid < kRows) {
    hbits = f32_to_bf16_bits(merge_row(row0 + tid));
    hidden_page[tid] = hbits;
    // header sign bits of a page: bit i = sign of row 8 i + 7 (lanes 7, 15, 23, 31 of the page's
    // two merge warps -> bits 0..3 / 4..7)
    static_assert(kDownRowsPerPage == 64 && kMoeAgRecPerPage == 8,
                  "two merge warps per page, eight header bits");
    const uint32_t m = __ballot_sync(0xffffffffu, (hbits >> 15) & 1u);
    if ((tid & 31) == 0)
      signs[tid >> 5] = ((m >> 7) & 1u) | ((m >> 14) & 2u) | ((m >> 21) & 4u) | ((m >> 28) & 8u);
  }
  consumer_sync();
  static_assert((kWorld & (kWorld - 1)) == 0, "cyclic peer order requires a power-of-two world");
  // Publisher lanes: 32 per peer (remote kWorld - 1 is this rank itself: the next IA NORM decodes
  // its own slice from that slot too), lane rec_local < 18 = record rec_local % 9 of page
  // rec_local / 9.
  constexpr int kLanesPerPeer = kConsumerThreads / kWorld;
  static_assert(kLanesPerPeer >= kPartsPerCta * kMoeAgPacketRecPerPage,
                "a peer's two packets of 9 records fit its lane group");
  const int remote = tid / kLanesPerPeer, rec_local = tid % kLanesPerPeer;
  if (rec_local < kPartsPerCta * kMoeAgPacketRecPerPage) {
    const int page = rec_local / kMoeAgPacketRecPerPage, rec = rec_local % kMoeAgPacketRecPerPage;
    ag_page_publish(a.peers[(a.rank + 1 + remote) & (kWorld - 1)] +
                        arena::moe_inbox2_off(epoch, a.rank, t, finalize_rec0(cp0 + page)),
                    rec,
                    reinterpret_cast<const uint32_t *>(hidden_page) + page * (kDownRowsPerPage / 2),
                    signs[2 * page] | (signs[2 * page + 1] << 4), epoch);
  }
  // Own-slice hidden / output / capture stores after the records: no reader inside this grid (the
  // next kernels read them after their grid wait), so they do not delay the barrier that releases
  // the all-gather publish.
  if (tid < kRows) {
    const float h = __uint_as_float(uint32_t(hbits) << 16);
    const float res = __uint_as_float(uint32_t(rw16) << 16);
    const size_t o = size_t(t) * kH + col0 + row0 + tid;
    reinterpret_cast<uint16_t *>(a.hidden_states)[o] = hbits;
    const uint16_t obits = f32_to_bf16_bits(__fadd_rn(h, res));
    reinterpret_cast<uint16_t *>(a.output)[o] = obits;
    if (a.aux_out != nullptr)
      reinterpret_cast<uint16_t *>(a.aux_out)[o] = obits;
  }
}

// TAIL of token t, parts 2 part0 and 2 part0 + 1: the hidden rows of the seven other owners'
// slices (their all-gather packets of these parts) and the output rows into this rank's
// hidden_states / output / aux_out. Lane groups of 16 per peer: lane rec_lane = record
// rec_lane % 8 of page rec_lane / 8.
__device__ __forceinline__ void tail_token(const MoeArgsMx &a, uint8_t *arena, uint32_t epoch,
                                           int t, int part0, int tid) {

  const int cp0 = part0 * kPartsPerCta;
  const uint8_t *ro = reinterpret_cast<const uint8_t *>(a.residual_out) + size_t(t) * kH * 2;
  constexpr int kLanesPerPeer = 16;
  static_assert(kPartsPerCta * kMoeAgRecPerPage <= kLanesPerPeer &&
                    (kWorld - 1) * kLanesPerPeer <= kConsumerThreads,
                "two pages' data records per peer fit 16 lanes");
  const int peer_group = tid / kLanesPerPeer, rec_lane = tid % kLanesPerPeer;
  const bool ok = peer_group < kWorld - 1 && rec_lane < kPartsPerCta * kMoeAgRecPerPage;
  const int remote = ok ? peer_group : 0;
  const int o = (a.rank - 1 - remote) & (kWorld - 1);
  const int page = ok ? rec_lane / kMoeAgRecPerPage : 0,
            rec_in = ok ? rec_lane % kMoeAgRecPerPage : 0;
  const int part = cp0 + page;
  const int rec0 = finalize_rec0(part), rec = rec0 + rec_in;
  const int c0 = part * kDownRowsPerPage + 8 * rec_in;
  const size_t off = size_t(o) * (kOwnerRows * 2) + size_t(c0) * 2;
  if (ok) {
    const uint4 residual = *reinterpret_cast<const uint4 *>(ro + off);
    const uint32_t rw[4] = {residual.x, residual.y, residual.z, residual.w};
    uint64_t lo, hi, header_lo, header_hi;
    const uint8_t *src = arena + arena::moe_inbox2_off(epoch, o, t, rec);
    const uint8_t *header = arena + arena::moe_inbox2_off(epoch, o, t, rec0 + kMoeAgRecPerPage);
    const uint32_t generation = ag_generation(epoch);
    ld_rec(src, lo, hi);
    ld_rec(header, header_lo, header_hi);
    while (uint32_t(hi >> 63) != generation || uint32_t(header_hi >> 32) != epoch) {
      if (uint32_t(hi >> 63) != generation)
        ld_rec(src, lo, hi);
      if (uint32_t(header_hi >> 32) != epoch)
        ld_rec(header, header_lo, header_hi);
    }
    uint8_t *hs = reinterpret_cast<uint8_t *>(a.hidden_states) + size_t(t) * kH * 2;
    uint8_t *out = reinterpret_cast<uint8_t *>(a.output) + size_t(t) * kH * 2;
    const uint32_t last =
        (uint32_t(hi >> 32) & 0x7fffffffu) | (((uint32_t(header_lo) >> rec_in) & 1u) << 31);
    const uint32_t w[4] = {uint32_t(lo), uint32_t(lo >> 32), uint32_t(hi), last};
    uint32_t ow[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      ow[q] = pack_bf16x2(__fadd_rn(bf16_lo(w[q]), bf16_lo(rw[q])),
                          __fadd_rn(bf16_hi(w[q]), bf16_hi(rw[q])));
    }
    *reinterpret_cast<uint4 *>(hs + off) = make_uint4(w[0], w[1], w[2], w[3]);
    *reinterpret_cast<uint4 *>(out + off) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    if (a.aux_out != nullptr)
      *reinterpret_cast<uint4 *>(reinterpret_cast<uint8_t *>(a.aux_out) + size_t(t) * kH * 2 +
                                 off) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
  }
}

// The entry prefetch shares run on the routed roles kPrefetchCtaBase .. kSharedCtaBase - 1 (no
// router job); the shared roles skip it (a shared role that lands last returns its SM right after
// its claims).
constexpr int kPrefetchCtaBase = kRouterCtas + kQ;
constexpr int kPrefetchCtas = kSharedCtaBase - kPrefetchCtaBase;
static_assert(kPrefetchCtaBase >= kQ && kPrefetchCtas == 24,
              "prefetch CTAs carry no NORM / ROUTER role");
// The MoE CTAs that start while the predecessor attention kernel still runs: that kernel's OWNER
// phase keeps kQ x kDownPagesPerSlice = 112 of the 148 CTAs busy to its end, so the dependent
// grid's first 36 CTAs land on the SMs it frees early.
constexpr int kEarlyMoeCtas = kGrid - kQ * kDownPagesPerSlice;
constexpr int kEarlyWarmCtas = kEarlyMoeCtas - kQ;                // router CTAs that warm pages
constexpr int kLateRouterCtas = kRouterCtas + kQ - kEarlyMoeCtas; // router CTAs warmed for
constexpr int kWarmJobsPerCta = (kLateRouterCtas + kEarlyWarmCtas - 1) / kEarlyWarmCtas;
static_assert(kEarlyMoeCtas == 36 && kEarlyWarmCtas > 0 && kLateRouterCtas > 0 &&
                  kWarmJobsPerCta * kEarlyWarmCtas >= kLateRouterCtas,
              "the early router CTAs warm the pages of the late router CTAs");
// L2 warm-up by the first kQ blocks of every rank (the first dispatched, onto the SMs the IA kernel
// releases first): the arena's epoch / stamp and router-partial lines (blocks 0, 1) and the router
// pages of the router CTAs dispatched from block 2 kQ on, dealt round-robin over the kQ blocks, so
// that warm-up starts with the first landings instead of following the dispatch of kEarlyMoeCtas
// blocks. The shared expert's pages are not warmed here (shared_land_warm): these blocks land while
// the predecessor attention kernel still streams its OPROJ weight pages (OPROJ -> OWNER -> the
// router's X rows), and the shared expert has slack. A hint only: no data changes.
__device__ __forceinline__ void early_warm(const MoeArgsMx &a, int cta) {
  if (cta < 2) {
    const uint8_t *arena = a.peers[a.rank];
    if (cta == 0) {
      prefetch_l2_bulk(arena + arena::kEpochMoe, uint32_t(kGrid) * 4u);
      prefetch_l2_bulk(arena + arena::epoch_b_off(kQ / m3batch::kTokensPerRequest),
                       uint32_t(kGrid) * 4u);
      prefetch_l2_bulk(arena + arena::kStamps, uint32_t(norm_token_stamp(kQ)) * 4u);
    } else {
      prefetch_l2_bulk(arena + arena::kRouterPart, uint32_t(arena::kRouterPartTok) * kQ);
      prefetch_l2_bulk(arena + arena::kNormRs, uint32_t(arena::kNormRsTok) * kQ);
    }
  }
  {
    // the router CTAs from block 2 kQ on (they land after the warming blocks), dealt round-robin
    // over the kQ warming blocks: the two pages of the job's rweight_bar[0] (hi page 0 and lo page
    // 0). Every router CTA bulk-copies all four pages of its job at its own entry (page-0 pair
    // first), and rweight_bar[k] completes only once hi page k AND lo page k have landed: with the
    // page-0 pair in L2 a late router CTA starts its page-0 MMAs at L2 latency while its page-1
    // pair streams from HBM behind them.
#pragma unroll 1
    for (int k = cta; k < kRouterCtas + kQ - 2 * kQ; k += kQ) {
      const int job = router_job(2 * kQ + k), tile = job >> 2, split = job & 3;
      const uint8_t *rbase =
          a.router_pages + (size_t(tile) * kRouterPagesPerTile + 2 * split) * kRouterPageBytes;
      prefetch_l2_bulk(rbase, kRouterPageBytes);
    }
  }
}
// L2 warm-up of the shared expert's GU / Down pages by the shared roles kSharedCtaBase .. kGrid - 1
// at their landing, page p on role kSharedCtaBase + p % kSharedGuCtas (GU pages first, then the
// Down pages, each role in ascending page order). These blocks are dispatched last, onto the SMs of
// the predecessor attention kernel's OWNER CTAs, which leave once the all-gather (this grid's X
// rows) is published: the shared bytes stream while the NORM / router / route chain runs and before
// the routed GU stream, instead of beside the predecessor's OPROJ weight pages. The shared GU then
// claims its tiles behind this warm-up (its first claims overlap it). A hint only: no data changes.
__device__ __forceinline__ void shared_land_warm(const MoeArgsMx &a, int part) {
  constexpr int kSharedGuPagesAll = kGuPagesPerExpert;
  constexpr int kSharedDownItemsAll = kSharedDownPagesAll * kDownKPages;
  static_assert(kSharedGuPagesAll == kGuTilesPerExpert * kGuPages &&
                    kSharedDownItemsAll == kDownPagesPerExpert * kDownKPages &&
                    kSharedDownItemsAll == kWorld * kSharedDownPages,
                "the shared CTAs' pages are the shared expert's contiguous GU / Down page ranges");
  const uint8_t *gbase = a.sh_gu_pages;
  const uint8_t *dbase = a.sh_down_pages;
#pragma unroll 1
  for (int p = part; p < kSharedGuPagesAll + kSharedDownItemsAll; p += kSharedGuCtas) {
    if (p < kSharedGuPagesAll)
      prefetch_l2_bulk(gbase + size_t(p) * kGuPageBytes, kGuPageBytes);
    else
      prefetch_l2_bulk(dbase + size_t(p - kSharedGuPagesAll) * kDownPageBytes, kDownPageBytes);
  }
}
__device__ __forceinline__ void prefetch_l2_share(const uint8_t *base, uint32_t bytes, int part) {
  const uint32_t chunk =
      ((bytes + uint32_t(kPrefetchCtas) - 1u) / uint32_t(kPrefetchCtas) + 15u) & ~15u;
  const uint32_t lo = uint32_t(part) * chunk;
  if (lo < bytes)
    prefetch_l2_bulk(base + lo, min(chunk, bytes - lo));
}
// epoch_bw: the shared use-count word of the call's request count (the NORM counter's target
// multiplier).
constexpr int kEntryPrefetch = 0;
__device__ __forceinline__ void entry_prefetch(const MoeArgsMx &a, uint8_t *arena, int cta,
                                               const uint32_t *epoch_word,
                                               const uint32_t *epoch_bw) {
  // the call's rows of the token-major regions: the first kQ tokens of each
  constexpr uint32_t kRouterBytes = uint32_t(arena::kRouterPartTok) * kQ;
  constexpr uint32_t kNormRsBytes = uint32_t(arena::kNormRsTok) * kQ;
  constexpr uint32_t kActRoutedBytes = uint32_t(arena::kActRoutedTok) * kQ;
  constexpr uint32_t kXqBytes = uint32_t(arena::kXqTok) * kQ;
  constexpr uint32_t kXqScalesBytes = uint32_t(arena::kXqScalesTok) * kQ;
  constexpr uint32_t kActBytes = uint32_t(arena::kActTok) * kQ;
  constexpr uint32_t kInbox2TokBank = uint32_t(arena::kMoeInbox2Tok / 2);
  // This rank's own source block of a token's inbox1 bank: the local Down block's RS records, the
  // last ones every OWNER awaits.
  constexpr uint32_t kInbox1TokSrc =
      uint32_t(arena::moe_inbox1_off(0u, 1, 0, 0, 0, 0) - arena::moe_inbox1_off(0u, 0, 0, 0, 0, 0));
  static_assert(kRouterBytes % 16 == 0 && kNormRsBytes % 16 == 0 && kActRoutedBytes % 16 == 0 &&
                    kXqBytes % 16 == 0 && kXqScalesBytes % 16 == 0 && kActBytes % 16 == 0 &&
                    kInbox2TokBank % 16 == 0 && kInbox1TokSrc % 16 == 0 &&
                    kInbox1TokSrc * kWorld == arena::kMoeInbox1Tok / 2,
                "bulk prefetch ranges are 16-B multiples");
  // Disabled: the per-call arena prefetch of roles 104..127 (and their kCntNorm poll) costs the
  // critical NORM / router / route chain more than its L2 hits save. A hint only.
  if (kEntryPrefetch == 0 || cta < kPrefetchCtaBase || cta >= kSharedCtaBase)
    return;
  const int part = cta - kPrefetchCtaBase;
  prefetch_l2_share(arena + arena::kRouterPart, kRouterBytes, part);
  prefetch_l2_share(arena + arena::kNormRs, kNormRsBytes, part);
  if (cta == kSharedCtaBase - 1) {
    prefetch_l2_bulk(a.bias, uint32_t(kExperts * sizeof(float)));
    prefetch_l2_bulk(arena + arena::kEpochMoe, uint32_t(kGrid) * 4u);
    prefetch_l2_bulk(arena + arena::kStamps, uint32_t(norm_token_stamp(kQ)) * 4u);
    prefetch_l2_bulk(arena + arena::kCounters + size_t(kCntNorm) * arena::kCounterLine,
                     uint32_t(arena::kCounterLine));
    prefetch_l2_bulk(arena + arena::kCounters + size_t(kCntSharedDownClaim) * arena::kCounterLine,
                     uint32_t(arena::kCounterLine));
    prefetch_l2_bulk(arena + kSharedTileEpochOff, uint32_t(kGuTilesPerExpert) * 4u);
  }
  const uint32_t epoch = epoch_get(epoch_word);

  // (The shared GU / Down pages are warmed by the shared roles at landing, shared_land_warm.)
  const Counter norm = Counter::at(arena, kCntNorm);
  while (!norm.reached(uint32_t(kQ) * epoch_get(epoch_bw)))
    __nanosleep(64);
  prefetch_l2_share(arena + arena::kActRouted, kActRoutedBytes, part);
  prefetch_l2_share(arena + arena::kXq, kXqBytes, part);
  prefetch_l2_share(arena + arena::kXqScales, kXqScalesBytes, part);
  prefetch_l2_share(arena + arena::kAct, kActBytes, part);
#pragma unroll 1
  for (int t = 0; t < kQ; ++t) {
    prefetch_l2_share(arena + arena::moe_inbox2_off(epoch, 0, t, 0), kInbox2TokBank, part);
    prefetch_l2_share(arena + arena::moe_inbox1_off(epoch, a.rank, 0, t, 0, 0), kInbox1TokSrc,
                      part);
  }
}

// Producer, MXFP8 routed Down: the sibling's 28 pages in spread order, each as its two K320 half
// pages (packed page 2 p + h of the expert image).
__device__ __forceinline__ void routed_down_spread(Producer &prod, const uint8_t *base, int g,
                                                   int rank, volatile uint32_t *issued,
                                                   uint8_t *arena) {
  static_assert(kRoutedDownPackMode == 5, "identity Down page order");
  constexpr int kItems = kRoutedDownPages * kDownKPages;
#pragma unroll 1
  for (int k = 0; k < kItems; ++k) {
    const uint32_t item = prod.item + uint32_t(k);
    const uint32_t slot = item % uint32_t(kRingSlots);
    mbar_wait(prod.ring.empty_s + slot * 8u, ((item / uint32_t(kRingSlots)) & 1u) ^ 1u);
    const uint32_t full = prod.ring.full_s + slot * 8u;
    mbar_arrive_expect_tx(full, kDownPageBytes);
    const int page = down_spread_page(g, rank, k / kDownKPages) * kDownKPages + k % kDownKPages;
    bulk_g2s_hint(prod.ring.ring_s + slot * kRingSlotBytes, base + size_t(page) * kDownPageBytes,
                  kDownPageBytes, full, prod.policy);
    *issued = item + 1u;
  }
  prod.item += uint32_t(kItems);
  red_relaxed_gpu_add(Counter::at(arena, kCntRoutedIssued).word, 1u);
}

// Producer, NVFP4 Down: the 28 items of the sibling's rank-packed slab (base + g x 28 x
// kDownItem4Bytes; item 2 i + h = spread positions 2 i, 2 i + 1 over K half h), two bulk copies per
// item into the ring slot: the 2560 SFA bytes at + kDownItem4ScaleOff on sfull[slot], the 20480
// code bytes on the ring's full[slot]. Slot reuse: item i < 4 takes the slot of GU item 52 + i and
// waits the 14th completion (index 13) of that slot's sfa / mma barriers before the scales / codes
// copy (every reader of the GU page's scales / codes is done); item i >= 4 waits dsfa / dmma
// completion i / 4 - 1 of item i - 4 the same way. *issued = item + 1 after each item; one
// kCntRoutedIssued arrive at the end.
__device__ __forceinline__ void routed_down_items4(Producer &prod, const uint8_t *base, int g,
                                                   volatile uint32_t *issued, uint8_t *arena,
                                                   uint32_t mma_bar_s, uint32_t dmma_bar_s,
                                                   uint32_t sfull_bar_s, uint32_t sfa_bar_s,
                                                   uint32_t dsfa_bar_s) {
  static_assert(kDownItems4PerSlab == kDown4Items, "one ring item per packed Down item");
  static_assert(kDown4Items > kNvSlots,
                "Down item i < kNvSlots reuses the slot of GU item kGuTcItems - kNvSlots + i (its "
                "last GU use); item i >= kNvSlots the slot of Down item i - kNvSlots");
  constexpr uint32_t kCodes = kDownItem4ScaleOff, kScales = kDownItem4Bytes - kDownItem4ScaleOff;
  // the parity of the slot's last GU use (GU item kGuTcItems - kNvSlots + i) for i < kNvSlots
  constexpr uint32_t kGuLastMask = [] {
    uint32_t m = 0u;
    for (int i = 0; i < kNvSlots; ++i)
      m |= uint32_t(((kGuTcItems - kNvSlots + i) / kNvSlots) & 1) << i;
    return m;
  }();
  (void)issued;
  const uint8_t *cursor = base + size_t(g) * kDownItems4PerSlab * kDownItem4Bytes;
  // running state (no per-item divide): soff = slot * 8 (barrier offset), doff = slot *
  // kNvSlotBytes (slot offset), dpar = Down use parity of the slot's previous Down item
  uint32_t slot = prod.item % uint32_t(kNvSlots);
  uint32_t soff = slot * 8u, doff = slot * kNvSlotBytes, imod = 0u, dpar = 1u;
  const uint32_t ring_s = prod.ring.ring_s, full_s = prod.ring.full_s;
  const uint64_t policy = prod.policy;
#pragma unroll 1
  for (int i = 0; i < kDown4Items; ++i) {
    const bool first = i < kNvSlots;
    const uint32_t par = first ? (kGuLastMask >> i) & 1u : dpar;
    // One bulk copy of the item (codes, then its SFA blocks at + kDownItem4ScaleOff) on the ring's
    // full barrier once the slot's previous user retired: item i < kNvSlots takes the slot of GU
    // item kGuTcItems - kNvSlots + i, whose MMAs (mma) follow its SFA warps' scale reads; item
    // i >= kNvSlots that of Down item i - kNvSlots, whose commit (dmma) also covers its issuer's
    // tcgen05.cp of the scales.
    mbar_wait((first ? mma_bar_s : dmma_bar_s) + soff, par);
    mbar_arrive_expect_tx(full_s + soff, kCodes + kScales);
    bulk_g2s_hint(ring_s + doff, cursor, kCodes + kScales, full_s + soff, policy);
    cursor += kDownItem4Bytes;
    if (++slot == uint32_t(kNvSlots)) {
      slot = 0u;
      soff = 0u;
      doff = 0u;
    } else {
      soff += 8u;
      doff += kNvSlotBytes;
    }
    if (++imod == uint32_t(kNvSlots)) {
      imod = 0u;
      dpar ^= 1u;
    }
  }
  prod.item += uint32_t(kDown4Items);
  red_relaxed_gpu_add(Counter::at(arena, kCntRoutedIssued).word, 1u);
}

// Producer, NVFP4 GU: the two slabs 2 group, 2 group + 1 of the expert, K page by K page (ring item
// q = K page q / 2 of slab q % 2 = expert page kGuTcSlabs (q / 2) + 2 group + q % 2), two bulk
// copies per page into the ring slot: the 2560 scale bytes at + kGuPage4PayloadBytes on
// gsfull[slot], the 20480 code bytes on full[slot]. Slot reuse: item q >= 4 waits sfa[slot]
// completion q / 4 - 1 before the scales copy (the SFA warps have read item q - 4's scales) and
// mma[slot] completion q / 4 - 1 before the codes copy (item q - 4's MMAs have retired); items
// q < 4 wait nothing (their slots carry no earlier ring item; the ring's empty barriers are
// neither arrived nor waited on this path).
__device__ __forceinline__ void routed_gu_cycles4(Producer &prod, const uint8_t *base, int group,
                                                  volatile uint32_t *issued, uint32_t mma_bar_s,
                                                  uint32_t gsfull_bar_s, uint32_t sfa_bar_s) {
  constexpr uint32_t kCodes = kGuPage4PayloadBytes, kScales = kGuPage4Bytes - kGuPage4PayloadBytes;
  static_assert(kGuTcItems % 2 == 0, "GU items come in slab pairs");
  (void)issued;
  // ring item q = page kGuTcSlabs (q / 2) + kGuTcSlabsPerCta group + q % 2: the cursor advances one
  // page after an even q and kGuTcSlabs - 1 pages after an odd q. Running state (no per-item
  // divide): soff = slot * 8, doff = slot * kNvSlotBytes, wpar = parity of the slot's previous use
  // (use q / kNvSlots - 1 for q >= kNvSlots).
  const uint8_t *cursor = base + size_t(kGuTcSlabsPerCta * group) * kGuPage4Bytes;
  uint32_t slot = prod.item % uint32_t(kNvSlots);
  uint32_t soff = slot * 8u, doff = slot * kNvSlotBytes, qmod = 0u, wpar = 1u;
  const uint32_t ring_s = prod.ring.ring_s, full_s = prod.ring.full_s;
  const uint64_t policy = prod.policy;
#pragma unroll 1
  for (int q = 0; q < kGuTcItems; ++q) {
    const bool reuse = q >= kNvSlots;
    if (reuse)
      mbar_wait(sfa_bar_s + soff, wpar);
    mbar_arrive_expect_tx(gsfull_bar_s + soff, kScales);
    bulk_g2s_hint(ring_s + doff + kGuPage4PayloadBytes, cursor + kGuPage4PayloadBytes, kScales,
                  gsfull_bar_s + soff, policy);
    if (reuse)
      mbar_wait(mma_bar_s + soff, wpar);
    mbar_arrive_expect_tx(full_s + soff, kCodes);
    bulk_g2s_hint(ring_s + doff, cursor, kCodes, full_s + soff, policy);
    cursor += (q & 1) ? size_t(kGuTcSlabs - 1) * kGuPage4Bytes : size_t(kGuPage4Bytes);
    if (++slot == uint32_t(kNvSlots)) {
      slot = 0u;
      soff = 0u;
      doff = 0u;
    } else {
      soff += 8u;
      doff += kNvSlotBytes;
    }
    if (++qmod == uint32_t(kNvSlots)) {
      qmod = 0u;
      wpar ^= 1u;
    }
  }
  prod.item += kGuTcItems;
}

__device__ __forceinline__ void routed_xq_issue(uint8_t *arena, const uint32_t *epoch_word, int t,
                                                uint8_t *smem, uint32_t xq_bar_s, bool nvfp4) {
  if (nvfp4) {
    // NVFP4 token row (codes, block scales, s_t) of the sparse layers' routed experts, after the
    // acquire of the token's xq4-ready word (it orders the NORM's kXq4 and Y-row stores; the
    // consumers' later reads of residual_out hang off this acquire through the bulk copy's xq_bar).
    {
      const uint32_t *w = xq4_ready_word(arena, t);
      const uint32_t epoch = epoch_get(epoch_word);
      while (ld_relaxed_gpu(w) != epoch)
        __nanosleep(8);
      fence_acquire_gpu();
    }
    fence_proxy_async_global();
    mbar_arrive_expect_tx(xq_bar_s, uint32_t(arena::kXq4Stride));
    bulk_g2s(smem_u32(smem + kRoutedXOff), arena + arena::kXq4 + size_t(t) * arena::kXq4Stride,
             uint32_t(arena::kXq4Stride), xq_bar_s);
    return;
  }
  wait_norm_token(arena, t, epoch_get(epoch_word));
  fence_proxy_async_global();
  mbar_arrive_expect_tx(xq_bar_s, kH + kG);
  bulk_g2s(smem_u32(smem + kRoutedXOff), arena + arena::kXq + size_t(t) * kH, kH, xq_bar_s);
  bulk_g2s(smem_u32(smem + kXsRawOff), arena + arena::kXqScales + size_t(t) * kG, kG, xq_bar_s);
}

template <int Pages, uint32_t PageBytes>
__device__ __forceinline__ void routed_page_cycles(Producer &prod, const uint8_t *base, int group,
                                                   volatile uint32_t *issued) {
  static_assert(kRoutedGuPackMode == 7,
                "the 4 q + group addressing below inverts packer mode 7 (routed GU)");

  const uint8_t *cursor = base + size_t(group) * PageBytes;
#pragma unroll 1
  for (int q = 0; q < Pages; ++q) {
    const uint32_t item = prod.item + uint32_t(q);
    const uint32_t slot = item % uint32_t(kRingSlots);
    mbar_wait(prod.ring.empty_s + slot * 8u, ((item / uint32_t(kRingSlots)) & 1u) ^ 1u);
    const uint32_t full = prod.ring.full_s + slot * 8u;
    mbar_arrive_expect_tx(full, PageBytes);
    bulk_g2s_hint(prod.ring.ring_s + slot * kRingSlotBytes, cursor, PageBytes, full, prod.policy);
    *issued = item + 1u;

    cursor += size_t(4) * PageBytes;
  }
  prod.item += Pages;
}

// Producer side of the shared expert's claimed work (the shared roles 128..147 and, in
// token-uniform MXFP8 calls, the cohort CTAs t >= kUniGuCtas): shared GU tiles claimed from the
// call's counter until none is left (the next claim is issued before the current tile's pages so
// its round trip overlaps), the tile index of each item in tile_q[slot] ahead of the item's
// arrival, then a terminal item (tile_q = -1, no bytes); then the shared Down's 64-row pages the
// same way (page P = 14 Y + p: its two K320 half pages 2 P, 2 P + 1 of the shared Down image, P in
// tile_q of both ring items) and a second terminal item. max_tiles / max_pages bound a claimer's
// share (the helpers keep their routed Down close to its h records); a claim is issued only while
// the claimer may still take its result, so every successful claim is streamed.
__device__ __forceinline__ void shared_claims(Producer &prod, const MoeArgsMx &a, uint8_t *arena,
                                              int *tile_q, int max_tiles, int max_pages) {
  uint32_t *claim = Counter::at(arena, kCntGuSharedClaim).word;
  uint32_t *dclaim = Counter::at(arena, kCntSharedDownClaim).word;
  // The first GU and the first Down claim are in flight together (one round trip for both: a
  // claimer that finds the tiles and pages gone passes its two terminal items at once); a page
  // claimed that early is streamed after the claimer's GU tiles like any other (the Down waits for
  // all 80 tile words anyway). A claimer with max_pages == 0 (the helpers) never claims a Down
  // page, so it never waits for the tile words.
  int tile = int(atomicAdd(claim, 1u)), taken = 0;
  int P = max_pages > 0 ? int(atomicAdd(dclaim, 1u)) : kSharedDownPagesAll;
#pragma unroll 1
  while (tile < kGuTilesPerExpert) {
    const int next = ++taken < max_tiles ? int(atomicAdd(claim, 1u)) : kGuTilesPerExpert;
    const uint8_t *gbase = a.sh_gu_pages + size_t(tile) * kGuPages * size_t(kGuPageBytes);
#pragma unroll 1
    for (int p = 0; p < kGuPages; ++p) {
      prod.wait_empty();
      tile_q[prod.item % uint32_t(kRingSlots)] = tile;
      prod.page(gbase + size_t(p) * kGuPageBytes, kGuPageBytes);
    }
    tile = next;
  }
  prod.wait_empty();
  {
    const uint32_t slot = prod.item % uint32_t(kRingSlots);
    tile_q[slot] = -1;
    mbar_arrive(prod.ring.full_s + slot * 8u);
    ++prod.item;
  }
  taken = 0;
#pragma unroll 1
  while (P < kSharedDownPagesAll) {
    const int next = ++taken < max_pages ? int(atomicAdd(dclaim, 1u)) : kSharedDownPagesAll;
#pragma unroll 1
    for (int h = 0; h < kDownKPages; ++h) {
      prod.wait_empty();
      tile_q[prod.item % uint32_t(kRingSlots)] = P;
      prod.page(a.sh_down_pages + size_t(kDownKPages * P + h) * kDownPageBytes, kDownPageBytes);
    }
    P = next;
  }
  prod.wait_empty();
  {
    const uint32_t slot = prod.item % uint32_t(kRingSlots);
    tile_q[slot] = -1;
    mbar_arrive(prod.ring.full_s + slot * 8u);
    ++prod.item;
  }
}
// Claimers per call of an instance: every shared role, plus under !nv every cohort CTA t >=
// kUniGuCtas (each arrives once per call whether or not the call is token-uniform, so the count
// does not depend on the routing).
constexpr int kUniHelperCtas = (kQ - kUniGuCtas) * kCtasPerToken;
constexpr int kUniHelperMaxTiles = 2; // shared GU tiles per helper
                                      // (~3 us each, before its routed h is ready)
constexpr int kUniHelperMaxPages = 0; // shared Down pages per helper (none: a helper's routed Down
                                      // never waits for the shared GU tile words)
__host__ __device__ constexpr uint32_t shared_claimers(bool nv) {
  return uint32_t(kSharedGuCtas + (nv ? 0 : kUniHelperCtas));
}
static_assert(shared_claimers(true) == 20 && shared_claimers(false) == 68 &&
                  kUniHelperMaxPages == 0,
              "claimer counts of the two instances; helpers take shared GU tiles only");
// After a claimer's final claims: one arrival on kCntSharedClaimers (acq_rel). The arrival that
// completes the call's count (every other claimer's final claims precede its release, this RMW
// reads the end of that chain) returns both claim words and the count to zero; no CTA claims after
// its own arrival.
__device__ __forceinline__ void shared_claimer_arrive(uint8_t *arena, bool nv) {
  uint32_t *cnt = Counter::at(arena, kCntSharedClaimers).word;
  const uint32_t old = atom_add_acq_rel_gpu(cnt, 1u);
  if (old + 1u == shared_claimers(nv)) {
    st_relaxed_gpu(Counter::at(arena, kCntGuSharedClaim).word, 0u);
    st_relaxed_gpu(Counter::at(arena, kCntSharedDownClaim).word, 0u);
    st_relaxed_gpu(cnt, 0u);
  }
}

__device__ __forceinline__ void producer_main(Producer &prod, const MoeArgsMx &a, int cta,
                                              uint8_t *smem, uint32_t sel_bar_s, uint8_t *arena,
                                              const uint32_t *epoch_word, volatile uint32_t *issued,
                                              uint32_t mma_bar_s, uint32_t dmma_bar_s,
                                              uint32_t sfull_bar_s, uint32_t gsfull_bar_s,
                                              uint32_t sfa_bar_s, uint32_t dsfa_bar_s, bool nv,
                                              int *tile_q, const uint32_t *epoch_b_word) {
  if (cta < kTokenDownCtas) {
    const int t = cta / kCtasPerToken, Y = cta % kCtasPerToken;
    fence_proxy_async();

    const Route &R = *reinterpret_cast<const Route *>(smem + kRouteOff);
    mbar_wait(sel_bar_s, 0);
    if (!nv && t >= kUniGuCtas) {
      // token-uniform call: claim shared GU tiles / Down pages ahead of the CTA's routed Down pages
      // (its consumer runs gate_up_shared and down_shared_claimed first); every call: one claimer
      // arrival
      if (R.uniform)
        shared_claims(prod, a, arena, tile_q, kUniHelperMaxTiles, kUniHelperMaxPages);
      shared_claimer_arrive(arena, nv);
    }

    const int expert = R.ids[t][gu_selection(cta)];
    const uint8_t *gbase = a.gu_pages + size_t(expert) * kGuExpertBytes;
    const int slab = gu_slab(cta);

    static_assert((kGuSlabTiles * kGuPages) % kRingSlots == 0,
                  "GU starts at item zero and ends at slot zero");
    const int sibling = Y & 3;
    const uint8_t *dbase = a.down_pages + size_t(expert) * kDownExpertBytes;
    if (!nv && R.uniform) {
      const auto issue = [&](const uint8_t *src, uint32_t bytes) {
        const uint32_t item = prod.item, slot = item % uint32_t(kRingSlots);
        mbar_wait(prod.ring.empty_s + slot * 8u, ((item / uint32_t(kRingSlots)) & 1u) ^ 1u);
        const uint32_t full = prod.ring.full_s + slot * 8u;
        mbar_arrive_expect_tx(full, bytes);
        bulk_g2s_hint(prod.ring.ring_s + slot * kRingSlotBytes, src, bytes, full, prod.policy);
        *issued = ++prod.item;
      };
      if (t < kUniGuCtas) {
#pragma unroll 1
        for (int q = kUniTilesPerCta * kGuPages * t; q < kUniTilesPerCta * kGuPages * (t + 1); ++q)
          issue(gbase + size_t(slab + 4 * q) * kGuPageBytes, kGuPageBytes);
      }
#pragma unroll 1
      for (int k = t; k < kRoutedDownPages; k += kQ) {
        const int page = down_spread_page(sibling, a.rank, k) * kDownKPages;
#pragma unroll 1
        for (int h = 0; h < kDownKPages; ++h)
          issue(dbase + size_t(page + h) * kDownPageBytes, kDownPageBytes);
      }
      red_relaxed_gpu_add(Counter::at(arena, kCntRoutedIssued).word, 1u);
      return;
    }
    if (nv) {
      routed_gu_cycles4(prod, a.gu_pages + size_t(expert) * kGuExpert4Bytes, slab, issued,
                        mma_bar_s, gsfull_bar_s, sfa_bar_s);
      routed_down_items4(prod, a.down_pages + size_t(expert) * kDownExpert4Bytes, sibling, issued,
                         arena, mma_bar_s, dmma_bar_s, sfull_bar_s, sfa_bar_s, dsfa_bar_s);
      return;
    }
    routed_page_cycles<kGuSlabTiles * kGuPages, kGuPageBytes>(prod, gbase, slab, issued);
    routed_down_spread(prod, dbase, sibling, a.rank, issued, arena);
  } else if (cta < kSharedCtaBase + kSharedGuCtas) {
    // no NORM-factor hold before the claims: a shared role claims as it lands (the NORM roles'
    // first tile pages then stream while their NORM runs; a role that lands last returns its SM
    // sooner)
    shared_claims(prod, a, arena, tile_q, kGuTilesPerExpert, kSharedDownPagesAll);
    shared_claimer_arrive(arena, nv);
  }
}

} // namespace moe
} // namespace m3moe
