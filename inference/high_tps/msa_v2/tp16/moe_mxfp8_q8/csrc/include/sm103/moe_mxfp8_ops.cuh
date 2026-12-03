// MoE-MXFP8 persistent mega-kernel OP bodies (Q = 8). The rounding rules (one BF16 at every
// stated boundary, FP32 everywhere else) are stated inline at the OP that implements them. 16
// ranks, TP16 over the intermediate axis F: rank r owns the 320-wide slice [320 r, 320 r + 320) of
// gate / up / down of every routed expert and of the shared expert; redundant deterministic routing
// on every token-cohort CTA; MXFP8 W8A8 QMMA pages; FP32 record reduce-scatter -> OWNER (per-expert
// BF16, FP32 weighted combine, shared add, residual add) -> BF16 record all-gather.
//
// CTA roles (152 CTAs x 384 threads; warps 0..7 consumers (bar 1), warps 8..11 producers; warp 8
// lane 0 = the one page issuer, warp 9 lane 0 = the epoch service thread, warp 10 lane 0 = the
// entry L2 prefetcher, warp 11 = the RS emitter of the routed CTAs):
//   NORM    CTAs 0..7 (token t = cta): z = RN(attn_out + residual), residual_out = B(z),
//           rs -> tagged factor, n -> local Qmx, xq = Qmx(n) -> kXq / kXqScales (the ONE expert
//           operand, routed and shared)
//   ROUTER  96 jobs: jobs 8..95 on CTAs 8..95, jobs 0..7 on CTAs 96..103; tile = job / 4
//           (16 experts), split = job % 4 (K 1792): BF16 HMMA, FP32 accumulation, aligned u64
//           {FP32 partial, epoch} kRouterPart[split][tok][e]
//   ROUTE   every token-cohort CTA 16 t + l (l = 0..15), redundantly and identically:
//           logits = ((s0 + s1) + s2) + s3, p = sigmoid, key = mono(RN(p + bias)), top-4 as a set
//           (exact ties -> lowest id), w = RN(RN(p / norm) x 2); CTA 16 t writes route_ids
//   GU      routed CTA 16 t + 4 sel + slab: 80 channels (10 tiles x 4 K-pages) of expert
//           ids[t][sel], N = 1 -> FP32 a -> kActRouted
//           shared CTAs 128..147: 16 channels (2 tiles) x all 8 tokens, N = 8 -> BF16 a_s -> kAct
//   DOWN    routed local 4 s + g: 28 of the 112 pages of selection s, spread over all owners
//           (down_spread_page) -> FP32 records to slot s
//           shared CTAs 128 + Y: the shared expert's rows [448 Y, +448) for all 8 tokens
//           (7 pages) -> FP32 records (slot 4)
//   OWNER   CTA 16 t + 9 + part (7 parts = the 7 cp pages): poll 16 sources x 5 slots x
//           22 records, v = B(FP32 sum) per component, r = B(sum_k w_k v_k), hidden = B(r + v_s),
//           output = B(hidden + residual_out); 9 lossless records per peer/page
//   TAIL    CTA 16 t + 2 + part: the 15 remote owners' 9-record packets -> hidden_states / output
//           columns
//   idle    CTAs 148..151 (epoch increment and entry L2 prefetch only)
// Producer page sequence per CTA: router CTAs stage their two router pages into ring slots 0 / 1
// under rweight_bar[0 / 1] at kernel entry (a one-shot prefix that advances no ring item; GU items
// 0 / 1 overwrite the slots only after the route barrier and sel_bar), together with the raw
// attn_out / residual / norm_weight K-slices of the job (ract_bar); then [40 routed GU pages |
// 8 shared GU pages] -> [28 routed Down pages | 7 shared Down pages] through ONE kRingSlots-slot
// ring (full: 1 arrival + tx bytes; empty: 256 counted arrivals = one per consumer lane, each after
// that lane's last shared-memory read of the slot incl. its scale panel).
//
// Record layouts (16 B {w0, w1, w2, epoch}, st/ld.relaxed.sys.b128):
//   inbox1 (arena::moe_inbox1_off(epoch, src, cp, tok, slot, rec)): rec k = FP32 rows 448 Y + 64 cp
//   + 3k .. 3k+2 (rows 64, 65 pad 0);
//     slots 0..3 = selection order, slot 4 = shared
//   inbox2: each page has eight generation-tagged BF16 quads (8 values each) and one
//   sign-map/full-epoch header; 9 records/page
// Two-deep parity banks (epoch & 1): a rank reaches epoch e+2 only after completing e+1, which
// needs every other rank's epoch-(e+1) records, which those ranks publish only after finishing
// epoch e -> the parity-(e & 1) slots are never overwritten before their epoch-e readers are done
// (token-count free).
#pragma once
#include "m3_mma.cuh"
#include "m3_quant.cuh"
#include "m3_ring.cuh"

namespace m3 {
namespace moe {

// ---- op scratch layout (bytes from the dynamic smem base; the ring follows at kRingOff)
// ---------------------------------------
constexpr uint32_t kBigOff = 0;          // multi-use region (phase-sequential on one CTA)
constexpr uint32_t kActStride = kH + 16; // 7184: shared xq rows [kQCap][7184] (GU B operand, N = 8)
constexpr uint32_t kActScaleOff =
    kQCap * kActStride; // 57472: shared [kG][kQCap]; routed [32 panels][8] u16
constexpr uint32_t kBigBytes = kActScaleOff + kG * kQCap * 2; // 61056
constexpr uint32_t kFoldOff = kBigOff + kBigBytes;            // 61056: f32 split-K fold banks
constexpr uint32_t kFoldBytes = kConsumerWarps * kQCap * kDownRowsPerPage * 4; // 16384
constexpr uint32_t kRouteOff =
    kFoldOff + kFoldBytes; // 77440: Route (persists ROUTE .. OWNER on the CTA)
constexpr uint32_t kRouteBytes = 2048;
constexpr uint32_t kRedOff = kRouteOff + kRouteBytes; // 79488: f32 [64] NORM reduction scratch
constexpr uint32_t kXsRawOff = kRedOff + 256; // 79744: u8 raw UE8M0 xq scale bytes (bulk-staged)
constexpr uint32_t kScratchBytes = kXsRawOff + kQCap * kG; // 81536
constexpr uint32_t kRingOff = kScratchBytes;
constexpr uint32_t kDynamicSmemBytes = kRingOff + kRingBytes; // 229376
static_assert((kRingOff & 127u) == 0u && kDynamicSmemBytes <= 232448,
              "dynamic smem fits sm_100/103");
static_assert((kXsRawOff & 15) == 0 && (kQCap * kG) % 16 == 0 && (kActStride & 15) == 0,
              "bulk-copy destinations are 16-B aligned");

// Sub-layouts of the big region. Every pair of SIMULTANEOUSLY live users is disjoint:
//   ROUTER raw rows     the raw attn_out / residual_in K-slices [kQCap][7184] at 0 and the gamma
//                       slice at kRouterRawGammaOff (ROUTER CTAs; bulk-staged at kernel entry,
//                       dead after router_split's fold barrier)
//   ROUTE work          p f32 [384] at 0, key u32 [32] at kRouteKeyOff, the 32 warp winners' ids
//                       u32 [32] at kWarpRouteIdOff (all dead after the final ROUTE consumer
//                       barrier)
//   NORM rows           x bf16 [kH] at kNormXOff, residual at kNormResOff (rewritten in place as
//                       residual_out), gamma at kNormGammaOff (CTAs 0..7; written by the
//                       producer's TMA at kernel entry, dead after NORM)
//   routed xq row       7168 B at kRoutedXOff: written by the producer's TMA while NORM / ROUTER /
//                       ROUTE may still run on the same CTA -> disjoint from all three (no
//                       write-after-read edge; no own-stamp wait needed)
//   Down Qmx rows       routed payload [0,320), u16 scales [1344,1364); shared [8][336] + u16
//                       [10][8] (after GU)
//   OWNER planes        f32 [5][448] at 0 (after Down)
constexpr int kRouterActStride = kRouterK * 2 + 16; // 3600 (bank-spread BF16 row stride)
constexpr uint32_t kRouterActBytes = uint32_t(kQCap) * kRouterActStride; // 28800
constexpr uint32_t kRouteKeyOff = uint32_t(kQCap) * kExperts * 4;        // 12288
constexpr int kWarpRouteCandidates = kConsumerWarps * kTopExperts;       // 32 exact local winners
constexpr uint32_t kWarpRouteIdOff = kRouteKeyOff + kWarpRouteCandidates * 4;
static_assert(kWarpRouteCandidates == 32 &&
                  kWarpRouteIdOff + kWarpRouteCandidates * 4 <= kRouterActBytes,
              "one candidate per merge lane; local route scratch fits");
// ROUTER raw K-slice rows, bulk-staged at kernel entry under ract_bar (one 3584-B copy per token
// row of attn_out and of residual_in, one for the gamma slice), token-paired: attn_out row t at
// [7184 t, +3584), residual_in row t at [7184 t + 3584, +3584), gamma at [57472, 61056) of the big
// region. The 7184-B pair stride is 1796 words == 4 (mod 32), so the eight token rows of one HMMA
// B-fragment load (lane l reads token l >> 2) fall on distinct banks. Only router_b_frags reads
// these bytes (LDS into registers), before router_split's fold consumer_sync, which retires every
// raw reader before any later writer of the region (ROUTE scratch, stage_xq's routed scale panels
// at [57472, 57920)).
constexpr uint32_t kRouterRawRowBytes = uint32_t(kRouterK) * 2;            // 3584
constexpr uint32_t kRouterRawPairStride = 2 * kRouterRawRowBytes + 16;     // 7184
constexpr uint32_t kRouterRawXOff = kBigOff;                               // 0 (+ 7184 t)
constexpr uint32_t kRouterRawResOff = kRouterRawXOff + kRouterRawRowBytes; // 3584 (+ 7184 t)
constexpr uint32_t kRouterRawGammaOff = kRouterRawXOff + kQCap * kRouterRawPairStride; // 57472
constexpr uint32_t kRouterRawBytes = uint32_t(2 * kQ + 1) * kRouterRawRowBytes;        // tx bytes
static_assert(kRouterRawGammaOff + kRouterRawRowBytes <= kBigBytes &&
                  (kRouterRawRowBytes % 16) == 0 && (kRouterRawPairStride % 16) == 0 &&
                  ((kRouterRawPairStride / 4) % 32) == 4,
              "router raw rows fit the big region, 16-B bulk granules, bank-spread token pairs");
constexpr uint32_t kNormXOff = 0;                    // bf16 [kH]
constexpr uint32_t kNormResOff = uint32_t(kH) * 2;   // 14336
constexpr uint32_t kNormGammaOff = uint32_t(kH) * 4; // 28672
constexpr uint32_t kNormEnd = uint32_t(kH) * 6;      // 43008
constexpr uint32_t kRoutedGuFoldBytes = kConsumerWarps * (kGuTilesPerExpert / 4) * 16 * 4;
constexpr uint32_t kRoutedXOff =
    kFoldOff + kRoutedGuFoldBytes; // [66176,73344), after routed GU fold
static_assert(kRouterActBytes <= kBigBytes &&
                  kRouteKeyOff + kWarpRouteCandidates * 4 == kWarpRouteIdOff,
              "router staging / route work fit");
static_assert(kNormEnd <= kBigBytes, "NORM rows fit the big region");
static_assert(kRoutedXOff >= kNormEnd && kRoutedXOff + kH <= kRouteOff && (kRoutedXOff & 15) == 0,
              "routed xq is disjoint from the NORM rows, ROUTE and the routed folds");
static_assert(kRoutedGuFoldBytes >= kConsumerWarps * kQCap * kRouterTileExperts * 4,
              "router fold ends before routed xq");
static_assert(kG == kGuPages * kConsumerWarps * 7 &&
                  kActScaleOff + kGuPages * kConsumerWarps * 16 <= kFoldOff,
              "seven-scale padded panels fit the reserved scale region");
constexpr uint32_t kDownActStride = kMoeActQRowStride;            // 336
constexpr uint32_t kDownAScl16Off = kTopExperts * kDownActStride; // 1344: routed u16 [4 slot][10]
constexpr uint32_t kDownRawOff =
    4096; // [4096,5376): exact FP32 a, staged from inline records before Qmx32
static_assert(kDownRawOff >= kDownAScl16Off + kTopExperts * kRoutedFGroups * 2 &&
                  kDownRawOff + kRoutedF * 4 <= kBigBytes,
              "routed FP32 staging is disjoint from Qmx32 destinations");
constexpr uint32_t kSharedAScl16Off =
    uint32_t(kQCap) * kDownActStride; // 2688: shared u16 [10 group][kQCap tok]
static_assert(kSharedAScl16Off + kRoutedFGroups * kQCap * 2 <= kBigBytes &&
                  kDownAScl16Off + kTopExperts * kRoutedFGroups * 2 <= kBigBytes,
              "Down staging fits");
constexpr int kDownFoldFloats = kConsumerWarps * 16; // 128: N = 1, two K-half warps per 16-row tile
constexpr int kDownBatch = 4; // 28 same-expert routed pages -> seven four-page batches
constexpr uint32_t kDownFoldBankBytes = kDownBatch * kDownFoldFloats * 4; // 2048
static_assert(2 * kDownFoldBankBytes <= kFoldBytes, "two routed Down fold banks fit");
// Half-major FP32 planes: pad each token row by four words so each
// m16n8 scalar fragment store touches all 32 banks once.
constexpr int kSharedDownFoldStride = kDownRowsPerPage + 4; // 68 words
constexpr uint32_t kSharedDownHalfFloats = kQCap * kSharedDownFoldStride;
constexpr uint32_t kSharedDownFoldFloats = 2 * kSharedDownHalfFloats;
static_assert(2 * kSharedDownFoldFloats * 4 <= kFoldBytes, "two shared Down fold banks fit");
static_assert(kTokSlots * kOwnerRows * 4 <= kBigBytes, "OWNER component planes fit");

// ---- CTA role map
// ------------------------------------------------------------------------------------------------------------
constexpr int kCtasPerToken = kWorld; // 16: one 448-column output slice per destination owner
constexpr int kTokenDownCtas = kQ * kCtasPerToken; // 128 token-cohort CTAs
constexpr int kRoutedGuCtas = kTokenDownCtas;      // 128 = kQ x 4 selections x 4 slabs
constexpr int kSharedCtaBase = kTokenDownCtas;     // 128
constexpr int kSharedGuCtas = kSharedF / 16; // 20: CTAs 128..147, two tiles (16 channels) each
constexpr int kSharedDownCtas = kWorld;      // 16: CTAs 128..143, one output slice each
constexpr int kIdleCtaBase = kSharedCtaBase + kSharedGuCtas; // 148
constexpr int kFinalizeParts = kDownPagesPerSlice; // 7 OWNER / TAIL parts = the 7 cp pages
constexpr int kOwnerCtaInToken = kCtasPerToken - kFinalizeParts;   // 9..15
constexpr int kTailCtaInToken = kOwnerCtaInToken - kFinalizeParts; // 2..8
constexpr int kGuSlabTiles = kGuTilesPerExpert / 4; // 10 tiles = 80 channels per routed GU CTA
constexpr int kGuSlabChannels = kGuSlabTiles * 8;   // 80
constexpr int kSharedGuTilesPerCta = 2;
constexpr int kRoutedDownPages = kDownPagesPerSlice * kTopExperts; // 28
constexpr int kSharedDownPages = kDownPagesPerSlice;               // 7
// Routed Down page spread (packer mode 5: identity page order, page p = output rows [64 p, +64) of
// owner p / 7, record page cp = p % 7). The four sibling CTAs g = local & 3 of a selection take the
// pages p = g + 4 i (i = 0 .. 27), so every owner rank's pages are spread over the four siblings,
// in ascending order except that the pages of this rank's own owner slice (p / 7 == rank: one or
// two per sibling) move to the end of the stream: the remote reduce-scatter records leave first and
// only local records (no NVLink hop) are written last. Each (owner, cp) page of the selection is
// computed by exactly one sibling (g = p % 4), once per call.
__host__ __device__ constexpr int down_spread_page(int g, int rank, int k) {
  const int i0 = (7 * rank - g + 3) / 4; // first i with g + 4 i >= 7 rank (7 rank - g + 3 >= 0)
  const int i1 =
      (7 * rank + 7 - g + 3) / 4 < 28 ? (7 * rank + 7 - g + 3) / 4 : 28; // first i past the slice
  const int nloc = i1 - i0;                                              // 1 or 2 own-owner pages
  const int i =
      k < kRoutedDownPages - nloc ? (k < i0 ? k : k + nloc) : i0 + (k - (kRoutedDownPages - nloc));
  return g + 4 * i;
}
static_assert(kRoutedDownPages == 28 && kDownPagesPerSlice == 7 && kDownPagesPerExpert == 112,
              "28 spread pages per sibling over 16 x 7 owner pages");
static_assert(down_spread_page(0, 0, 26) == 0 && down_spread_page(0, 0, 27) == 4 &&
                  down_spread_page(0, 0, 0) == 8 && down_spread_page(3, 15, 26) == 107 &&
                  down_spread_page(3, 15, 27) == 111 && down_spread_page(3, 0, 27) == 3 &&
                  down_spread_page(3, 0, 0) == 7 && down_spread_page(0, 15, 27) == 108 &&
                  down_spread_page(0, 15, 26) == 104,
              "spread order spot checks");
static_assert(kIdleCtaBase <= kGrid && kSharedDownCtas <= kSharedGuCtas && kTailCtaInToken >= 0,
              "role map fits the grid");
static_assert(kRouterCtas + kQ <= kTokenDownCtas,
              "router jobs land on token-cohort CTAs only (never on shared / idle CTAs)");
static_assert(kQ * kTopExperts * 4 == kRoutedGuCtas && kGuSlabTiles * 4 == kGuTilesPerExpert,
              "GU slabs cover the cohort");
static_assert(kSharedGuCtas * kSharedGuTilesPerCta == kGuTilesPerExpert,
              "shared GU tiles cover the slice");
static_assert(kRoutedDownPages % kDownBatch == 0 && kDownBatch == kTopExperts &&
                  kRingSlots >= kDownBatch,
              "four-item routed Down batches (the first batch fits one ring cycle)");
static_assert(kFinalizeParts * kMoeAgPacketRecPerPage == kMoeAgRecPerTok,
              "seven page-aligned finalize packets cover the record stream");
// Router jobs 0..7 sit on CTAs 96..103 so the NORM CTAs 0..7 carry no router work.
__host__ __device__ constexpr int router_job(int cta) {
  return (cta >= kQ && cta < kRouterCtas)                 ? cta
         : (cta >= kRouterCtas && cta < kRouterCtas + kQ) ? cta - kRouterCtas
                                                          : -1;
}
__host__ __device__ constexpr int gu_selection(int cta) {
  return (cta % kCtasPerToken) / 4;
} // selection slot of a routed GU CTA
__host__ __device__ constexpr int gu_slab(int cta) {
  return cta % 4;
} // 80-channel slab of that CTA
__host__ __device__ constexpr int finalize_rec0(int part) { return part * kMoeAgPacketRecPerPage; }
__host__ __device__ constexpr int finalize_nrec(int part) { return (void)part, kMoeAgRecPerPage; }

// ---- Route: the token's live top-4 (selection order) and FP32 weights; built redundantly by every
// cohort CTA ----------------
struct Route {
  int ids[kQCap][kTopExperts]; // selection order (descending biased key, exact ties -> lower id)
  float w[kQCap][kTopExperts]; // RN(RN(p / norm) x 2), norm = S > 0 ? S : 1, S = sum of the four
                               // selected p
};
static_assert(sizeof(Route) <= kRouteBytes, "route fits");

// ---- small helpers
// -------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ void
counter_spin8(uint8_t *arena, int id, uint32_t target) { // relaxed poll, 8 ns retry, acquire
  const Counter c = Counter::at(arena, id);
  while (!c.reached(target))
    __nanosleep(8);
  fence_acquire_gpu();
}
__device__ __forceinline__ void wait_norm_token(uint8_t *arena, int t,
                                                uint32_t epoch) { // token-local NORM readiness
  const Stamp ready = Stamp::at(arena, norm_token_stamp(t));
  while (!ready.ready(epoch))
    __nanosleep(8);
  fence_acquire_gpu();
}
// Cross-proxy fence for global memory: the generic-proxy visibility acquired by a counter / stamp
// spin is handed to this thread's subsequent async-proxy (cp.async.bulk) reads of the same global
// bytes.
__device__ __forceinline__ void fence_proxy_async_global() {
  asm volatile("fence.proxy.async.global;" ::: "memory");
}
// Two raw UE8M0 bytes -> packed BF16 bits of the exact powers of two 2^(e-127) (byte 0 -> 2^-127 =
// 0x0040, a BF16 subnormal; FTZ is off in this build so the FP32 multiply by it is exact).
// Blackwell PTX conversion.
__device__ __forceinline__ uint32_t ue8m0_pair_to_bf16x2(uint32_t v) {
  uint32_t out;
  const uint16_t packed = uint16_t(v);
  asm volatile("cvt.rn.bf16x2.ue8m0x2 %0, %1;" : "=r"(out) : "h"(packed));
  return out;
}
__device__ __forceinline__ uint32_t ue8m0_byte_to_bf16_bits(uint32_t e) {
  return e ? (e << 7) : 0x0040u;
}
// Exact Qmx32 exponent decision for a non-negative FP32 amax: amax = (1 + m / 2^23) 2^(Eb -
// 127); flush iff amax <= 448 x 2^-127 (Eb < 8, or Eb == 8 and m <= 0x600000) -> e = -127 (byte 0,
// payload masked to 0); else e = (Eb - 127) - 8 + (m > 0x600000) = ceil(log2(amax / 448)), clamped
// to 127. Bit-exact against the frexp form of the reference on every finite FP32 (the FP64 quotient
// amax / 448 decides "power of two" exactly: the nearest non-exact case is 2^-24 away).
__device__ __forceinline__ int mx_exponent_f32_value(float amax) {
  const uint32_t b = __float_as_uint(amax);
  const int be = int((b >> 23) & 0xffu);
  const uint32_t m = b & 0x7fffffu;
  if (be < 8 || (be == 8 && m <= 0x600000u))
    return -127;
  const int e = (be - 127) - 8 + int(m > 0x600000u);
  return e > 127 ? 127 : e;
}

// Scalar payload and epoch form one atomic GPU-scope publication, exactly as for router partials.
// This record covers only rs itself; no other data becomes visible by observing it.
__device__ __forceinline__ void publish_norm_factor(uint8_t *arena, int t, float rs,
                                                    uint32_t epoch) {
  auto *dst =
      reinterpret_cast<uint64_t *>(arena + arena::kNormRs + size_t(t) * arena::kNormRsStride);
  const uint64_t bits = uint64_t(__float_as_uint(rs)) | (uint64_t(epoch) << 32);
  asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" ::"l"(dst), "l"(bits) : "memory");
}
// ROUTER-lane variant of load_norm_factor without back-off: each iteration blocks on its load, so
// the poll period is one L2 round trip. The timing-only gates (route_token, entry_prefetch,
// producer_main) use load_norm_factor with its 8 ns back-off.
__device__ __forceinline__ float load_norm_factor_router(const uint8_t *arena, int t,
                                                         uint32_t epoch) {
  const auto *src =
      reinterpret_cast<const uint64_t *>(arena + arena::kNormRs + size_t(t) * arena::kNormRsStride);
  uint64_t bits;
  do {
    asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(bits) : "l"(src) : "memory");
  } while (uint32_t(bits >> 32) != epoch);
  return __uint_as_float(uint32_t(bits));
}
__device__ __forceinline__ float load_norm_factor(const uint8_t *arena, int t, uint32_t epoch) {
  const auto *src =
      reinterpret_cast<const uint64_t *>(arena + arena::kNormRs + size_t(t) * arena::kNormRsStride);
  uint64_t bits;
  do {
    asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(bits) : "l"(src) : "memory");
    if (uint32_t(bits >> 32) != epoch)
      __nanosleep(8);
  } while (uint32_t(bits >> 32) != epoch);
  return __uint_as_float(uint32_t(bits));
}

// ---- NORM: CTA t = cta < kQ, consumer warps (224 active threads = one 32-group each)
// ------------------------------------------- z = RN(FP32(attn_out) + FP32(residual)); residual_out
// = B(z) (exact); mean = sum z^2 / H in FP32 (fixed association: per-thread 4 accumulators -> warp
// xor tree -> 7 warp partials -> 32-lane shfl_down tree, * RN(1/H)); rs = rsqrtf(mean + eps) (the
// permitted x^-1/2 approximation point); n = B(RN(RN(z * rs) * RN(1 + g))) ONE BF16 retained in
// registers; xq = Qmx(n) (exact exponent rule on the BF16 amax, E4M3 RN-sat payload, inclusive
// zero-group flush) -> arena kXq / kXqScales. The producer thread issued all three rows at kernel
// entry after its griddepcontrol.wait: attn_out / residual_in (nin_bar_s + 0 / 8) first, then
// gamma (nin_bar_s + 16). Publication order: tagged rs (only this scalar), then residual_out
// (async bulk store, waited), then the token stamp (routed xq row ready) and kCntNorm (xq + scales
// + residual_out of this token visible: shared GU, OWNER, TAIL).
__device__ __forceinline__ void norm_token(const MoeArgsMx &a, uint8_t *arena,
                                           const uint32_t *epoch_word, int t, uint8_t *smem,
                                           int tid, int lane, int warp, uint32_t nin_bar_s) {
  float *red = reinterpret_cast<float *>(smem + kRedOff);
  const bool active = tid < kG;
  float gamma_one[32];
  // The first read of attn_out / residual_in on this CTA's consumers: wait for the programmatic
  // predecessor (the producer issued the two rows after its own wait).
  asm volatile("griddepcontrol.wait;" ::: "memory");
  float z[32];
  float zsq[4] = {0.f, 0.f, 0.f, 0.f};
  mbar_wait(nin_bar_s, 0);     // BF16 attn_out row
  mbar_wait(nin_bar_s + 8, 0); // residual row
  if (active) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int elem0 = 8 * tid + 1792 * i;
      const uint4 x = *reinterpret_cast<const uint4 *>(smem + kNormXOff + elem0 * 2);
      const uint4 r = *reinterpret_cast<const uint4 *>(smem + kNormResOff + elem0 * 2);
      const uint32_t xw[4] = {x.x, x.y, x.z, x.w}, rw[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        z[8 * i + 2 * j] = __fadd_rn(bf16_lo(xw[j]), bf16_lo(rw[j]));
        z[8 * i + 2 * j + 1] = __fadd_rn(bf16_hi(xw[j]), bf16_hi(rw[j]));
        zsq[j] = __fadd_rn(zsq[j], __fmul_rn(z[8 * i + 2 * j], z[8 * i + 2 * j]));
        zsq[j] = __fadd_rn(zsq[j], __fmul_rn(z[8 * i + 2 * j + 1], z[8 * i + 2 * j + 1]));
      }
    }
  }
  if (active) {
    float ss = __fadd_rn(__fadd_rn(zsq[0], zsq[1]), __fadd_rn(zsq[2], zsq[3]));
    ss = warp_sum(ss);
    if (lane == 0)
      red[warp] = ss;
    named_sync(3, kG); // the seven active warps
    if (tid == 0) {
      // One thread folds the seven warp partials in the association of a 32-lane shfl_down tree
      // whose lanes 7..31 hold +0 (an exact identity): ((r0 + r4) + (r2 + r6)) + ((r1 + r5) + r3),
      // then x RN(1 / H).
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
        publish_norm_factor(arena, t, factor, epoch_get(epoch_word));
      }
    }
    // The tagged factor covers only rs. Residual packing is independent of the
    // statistics, so keep its conversions/stores off the router's dependency path.
    // Each thread still owns the same four disjoint 16-byte chunks, and the
    // following consumer barrier joins every write before the bulk-store issuer.
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int elem0 = 8 * tid + 1792 * i;
      *reinterpret_cast<uint4 *>(smem + kNormResOff + elem0 * 2) = make_uint4(
          pack_bf16x2(z[8 * i], z[8 * i + 1]), pack_bf16x2(z[8 * i + 2], z[8 * i + 3]),
          pack_bf16x2(z[8 * i + 4], z[8 * i + 5]), pack_bf16x2(z[8 * i + 6], z[8 * i + 7]));
    }
    // Each residual-row writer fences its own generic shared stores before the publishing barrier
    // and tid kG's later async bulk store (the issuer-side fence below is kept as well).
    fence_proxy_async();
  }
  consumer_sync();
  // Gamma only scales n (never the statistics), so its row wait and the FP32 (1 + g) preparation
  // follow the tagged rs publication, off the rs -> router dependency chain; the products below do
  // not depend on where (1 + g) is formed.
  mbar_wait(nin_bar_s + 16, 0);
  if (active) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int elem0 = 8 * tid + 1792 * i;
      const uint4 gv = *reinterpret_cast<const uint4 *>(smem + kNormGammaOff + elem0 * 2);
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
        nw[j] = pack_bf16x2(n0, n1); // ONE BF16 at n
        z[8 * i + 2 * j] = bf16_lo(nw[j]);
        z[8 * i + 2 * j + 1] = bf16_hi(nw[j]);
        n_amax[i] = fmaxf(n_amax[i], fmaxf(fabsf(z[8 * i + 2 * j]), fabsf(z[8 * i + 2 * j + 1])));
      }
      // BF16 n stays in z for Qmx(n); router consumers reconstruct that same boundary locally.
    }
  }
  // The post-statistics consumer barrier already retired all residual staging writers. The router
  // CTAs rebuild the BF16 n rows from the raw inputs and the published rs factor, so n is neither
  // stored to the arena nor counted.
  const uint32_t epoch = epoch_get(epoch_word);
  if (tid == kG) {       // first inactive consumer thread overlaps residual writeback with Qmx
    fence_proxy_async(); // generic smem residual stores -> async-proxy bulk read
    bulk_s2g(a.residual_out + size_t(t) * kH, smem_u32(smem + kNormResOff), kH * 2);
    bulk_s2g_wait(); // this issuer retires the public row before the final barrier
  }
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
      // Publish the private expert operand directly in paired-B-word order.
      // Four lanes own disjoint word pairs {0,2}, {4,6}, {1,3}, {5,7}.
      uint32_t *dst =
          reinterpret_cast<uint32_t *>(arena + arena::kXq + size_t(t) * kH + group * 32);
      const int word = 4 * (quarter & 1) + (quarter >> 1);
      dst[word] = words[0];
      dst[word + 2] = words[1];
      if (quarter == 0)
        arena[arena::kXqScales + size_t(t) * kG + group] = uint8_t(mx_scale_byte(e));
    }
  }
  // Order every xq generic store and the staged residual_out row before thread 0's publications
  // below.
  consumer_sync();
  if (tid == 0) {
    Stamp::at(arena, norm_token_stamp(t))
        .publish(epoch); // st.release.gpu: routed xq row t + scales ready (producers' TMA)
    Counter::at(arena, kCntNorm)
        .arrive(0, true); // red.release.gpu: xq row t, scales, residual_out row t visible
  }
}

// ---- ROUTER: job j: tile = j / 4 (16 experts), split = j % 4 (K [1792 split, +1792) = router
// pages 2 split, 2 split + 1) ------ BF16 x BF16 exact products, FP32 accumulation (HMMA m16n8k16):
// warp w consumes k16 steps [7w, 7w+7) of each page, FP32 fold of the 8 warp partials in fixed
// order; partial logits [8 tok][16 experts] -> arena kRouterPart[split][tok][tile*16 + e] as an
// aligned scalar {FP32 bits, epoch} record (the value is never rounded). Per-record readiness
// removes the token-wide router rendezvous: every route lane consumes an expert as soon as all four
// of that expert's split records carry this call's epoch. The B operand is rebuilt per lane
// (router_b_frags) from the raw input / gamma K-slices bulk-staged at kernel entry and the tagged
// factor.
__device__ __forceinline__ void router_record_store(uint64_t *dst, float value, uint32_t epoch) {
  const uint64_t bits = uint64_t(__float_as_uint(value)) | (uint64_t(epoch) << 32);
  asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" ::"l"(dst), "l"(bits) : "memory");
}
__device__ __forceinline__ uint64_t router_record_load(const uint64_t *src) {
  uint64_t bits;
  asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(bits) : "l"(src) : "memory");
  return bits;
}
// Timing-only hold of the cohort CTAs in route_token after their factor gate (scheduling constant,
// see there).
constexpr unsigned kCohortPollHoldNs = 600;
// Start every independent tagged read before polling either expert. A warp owns
// one or two experts per lane; batching keeps both sets of cache misses in flight.
template <int Count>
__device__ __forceinline__ void router_record_sums(const uint64_t *src, uint32_t epoch,
                                                   float *logits) {
  constexpr int kPlane = kQCap * kExperts;
  uint64_t records[Count][4];
#pragma unroll
  for (int it = 0; it < Count; ++it) {
#pragma unroll
    for (int split = 0; split < 4; ++split)
      records[it][split] = router_record_load(src + it * kConsumerThreads + split * kPlane);
  }
  bool missing;
  do {
    missing = false;
#pragma unroll
    for (int it = 0; it < Count; ++it) {
#pragma unroll
      for (int split = 0; split < 4; ++split) {
        if (uint32_t(records[it][split] >> 32) != epoch) {
          records[it][split] = router_record_load(src + it * kConsumerThreads + split * kPlane);
          missing = true;
        }
      }
    }
    // No back-off: the next pass blocks on each re-issued read, so the poll period is one L2 round
    // trip.
  } while (missing);
#pragma unroll
  for (int it = 0; it < Count; ++it) {
    logits[it] = __fadd_rn(__fadd_rn(__fadd_rn(__uint_as_float(uint32_t(records[it][0])),
                                               __uint_as_float(uint32_t(records[it][1]))),
                                     __uint_as_float(uint32_t(records[it][2]))),
                           __uint_as_float(uint32_t(records[it][3])));
  }
}

// Factor-independent FP32 pair operations are performed while the NORM CTA computes rs.
__device__ __forceinline__ float2 router_sum_pair_f32(uint32_t x, uint32_t r) {
  float2 z;
  asm volatile("{ .reg .b64 vx, vr, vz;\n"
               "  mov.b64 vx, {%2, %3};\n"
               "  mov.b64 vr, {%4, %5};\n"
               "  add.rn.f32x2 vz, vx, vr;\n"
               "  mov.b64 {%0, %1}, vz;\n"
               "}"
               : "=f"(z.x), "=f"(z.y)
               : "f"(bf16_lo(x)), "f"(bf16_hi(x)), "f"(bf16_lo(r)), "f"(bf16_hi(r)));
  return z;
}
__device__ __forceinline__ float2 router_gamma_pair_f32(uint32_t g) {
  float2 gp;
  asm volatile("{ .reg .b64 vg, vone;\n"
               "  mov.b64 vg, {%2, %3};\n"
               "  mov.b64 vone, 0x3f8000003f800000;\n"
               "  add.rn.f32x2 vg, vg, vone;\n"
               "  mov.b64 {%0, %1}, vg;\n"
               "}"
               : "=f"(gp.x), "=f"(gp.y)
               : "f"(bf16_lo(g)), "f"(bf16_hi(g)));
  return gp;
}
__device__ __forceinline__ float2 router_apply_pair_f32(float2 z, float2 gp, float rs) {
  float2 n;
  asm volatile("{ .reg .b64 vz, vg, vs;\n"
               "  mov.b64 vz, {%2, %3};\n"
               "  mov.b64 vg, {%4, %5};\n"
               "  mov.b64 vs, {%6, %6};\n"
               "  mul.rn.f32x2 vz, vz, vs;\n"
               "  mul.rn.f32x2 vz, vz, vg;\n"
               "  mov.b64 {%0, %1}, vz;\n"
               "}"
               : "=f"(n.x), "=f"(n.y)
               : "f"(z.x), "f"(z.y), "f"(gp.x), "f"(gp.y), "f"(rs));
  return n;
}

// Router B operand, formed per lane in registers (no BF16 n row is staged in shared memory): lane
// l of warp w owns token tk = l >> 2 at the K offsets k0 + 2 (l & 3) + {0, 1} (b0) and + {8, 9}
// (b1) of each of its fourteen k16-steps (pages p = 0 / 1, steps 7 w .. 7 w + 6, k0 = 896 p + 16
// step), i.e. exactly the m16n8k16 col-major B fragment of the BF16 n rows. From the raw attn_out /
// residual_in / gamma K-slices bulk-staged at kernel entry (ract_bar), z = RN(x + r) and
// (1 + g) = RN(g + 1) are formed in FP32 before the tagged factor is needed; then
// n = B(RN(RN(z rs) (1 + g))) with the NORM CTA's exact rs: ONE BF16 at n, bit-identical to the
// NORM CTA's n (same add.rn / mul.rn order, same pack). Warp w's lane 0 obtains token w's tagged
// factor (one poller per token per CTA) and stores it to rs_sm[w]; one consumer_sync publishes the
// eight words, and every lane then reads rs_sm[tk].
__device__ __forceinline__ void router_b_frags(uint8_t *smem, const uint8_t *arena, uint32_t epoch,
                                               int warp, int lane, uint32_t ract_bar_s,
                                               uint32_t (&b0)[2][7], uint32_t (&b1)[2][7]) {
  static_assert(kQ == 8 && kRouterTileExperts == 16, "one MMA column per live token");
  mbar_wait(ract_bar_s, 0);
  // Warp w lane 0 issues its first relaxed load of token w's tagged factor as soon as the raw
  // slices have landed, so the L2 round trip overlaps the factor-independent work below. The value
  // is accepted only if its tag equals this epoch; otherwise load_norm_factor_router polls.
  uint64_t rs_early = 0;
  if (lane == 0)
    asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];"
                 : "=l"(rs_early)
                 : "l"(reinterpret_cast<const uint64_t *>(arena + arena::kNormRs +
                                                          size_t(warp) * arena::kNormRsStride))
                 : "memory");
  const uint32_t raw_s = smem_u32(smem);
  const int tk = lane >> 2;
  const uint32_t xrow = raw_s + kRouterRawXOff + uint32_t(tk) * kRouterRawPairStride;
  float2 za[2][7], zb[2][7], ga[2][7], gb[2][7];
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
  float *rs_sm = reinterpret_cast<float *>(
      smem + kRedOff); // [kQ] FP32 factors (NORM scratch, unused on ROUTER CTAs)
  // Token w's exact tagged rs: the early load if it already carries this epoch, else the poll.
  if (lane == 0)
    rs_sm[warp] = uint32_t(rs_early >> 32) == epoch ? __uint_as_float(uint32_t(rs_early))
                                                    : load_norm_factor_router(arena, warp, epoch);
  consumer_sync(); // publishes the eight rs_sm words (warp w lane 0 each) to every lane
  const float rs = rs_sm[tk];
#pragma unroll
  for (int p = 0; p < 2; ++p) {
#pragma unroll
    for (int i = 0; i < 7; ++i) {
      const float2 na = router_apply_pair_f32(za[p][i], ga[p][i], rs);
      const float2 nb = router_apply_pair_f32(zb[p][i], gb[p][i], rs);
      b0[p][i] = pack_bf16x2(na.x, na.y); // ONE BF16 at n, never a logits rounding
      b1[p][i] = pack_bf16x2(nb.x, nb.y);
    }
  }
}

// Router-only FP32 fold permutation. For token t and expert e, the physical
// word is (16*t+e) XOR (8*(t>>1)). This permutes each adjacent-token pair's
// 32 words, making every scalar HMMA fragment store conflict-free.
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
                   __fadd_rn(__fadd_rn(p[4], p[5]), __fadd_rn(p[6], p[7]))); // FP32 depth-3 fold
}

__device__ __forceinline__ void router_split(const MoeArgsMx &a, Consumer &cons, uint8_t *arena,
                                             const uint32_t *epoch_word, int cta, int job,
                                             uint8_t *smem, int tid, int lane, int warp,
                                             uint32_t rweight_bar_s, uint32_t ract_bar_s) {
  const int tile = job >> 2, split = job & 3;
  // BF16 n B fragments of this warp's fourteen k16-steps, formed in registers from the raw slices.
  uint32_t b0[2][7], b1[2][7];
  router_b_frags(smem, arena, epoch_get(epoch_word), warp, lane, ract_bar_s, b0, b1);
  // exact BF16 x BF16 products (HMMA with FP32 C/D), FP32 accumulation in a fixed association
  // (identical on every rank); logits are never rounded. Page p's readers wait rweight_bar[p]
  // (rweight_bar_s + 8 p) only, so page 0's seven HMMAs run while page 1 may still be landing.
  // Page 0's k-steps alternate between two FP32 accumulator chains (accp[k-step parity]); page 1,
  // the last router input to land, gives each of its seven k-steps its own zero-initialized FP32
  // accumulator (accq[i]), so no dependent HMMA chain remains once that page is in shared memory.
  // The partials are combined below as acc = RN(RN(accp[0] + accp[1]) + page1), with page1 the
  // fixed FP32 tree over accq[0 .. 6].
  float accp[2][4] = {}; // page 0: [k-step parity][fragment], two independent FP32 HMMA chains
  float accq[7][4] = {}; // page 1: [k-step][fragment]
  {
    // Single-use prefix: rweight_bar[p] covers page p; the B fragments are this lane's registers.
    // GU starts its independent full/empty ring sequence at item zero.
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
  for (int r = 0; r < 4; ++r) { // FP32 sums of the partials (no rounding below FP32)
    const float page1 =
        __fadd_rn(__fadd_rn(__fadd_rn(accq[0][r], accq[1][r]), __fadd_rn(accq[2][r], accq[3][r])),
                  __fadd_rn(__fadd_rn(accq[4][r], accq[5][r]), accq[6][r]));
    acc[r] = __fadd_rn(__fadd_rn(accp[0][r], accp[1][r]), page1);
  }
  float *fold = reinterpret_cast<float *>(smem + kFoldOff);
  router_store_partial(fold, warp, lane, acc);
  consumer_sync();
  const uint32_t epoch =
      epoch_get(epoch_word); // hidden behind the router MMA/fold; needed only at publication
  if (tid < kQ * kRouterTileExperts) {
    const int t = tid >> 4, e = tid & 15;
    router_record_store(reinterpret_cast<uint64_t *>(arena + arena::kRouterPart) +
                            (size_t(split) * kQCap + t) * kExperts + tile * kRouterTileExperts + e,
                        router_fold_partial(fold, t, e), epoch);
  }
  // No CTA barrier is needed after the publication: the next writer of the fold bank
  // [kFoldOff, +4096) is gate_up_slab's GU fold, behind route_token's two consumer_syncs and
  // stage_xq's; every raw K-slice read retired at the fold barrier above; and route_token writes
  // only [0, 12544) and Route, disjoint from the fold bank.
}

// ---- ROUTE: every token-cohort CTA, deterministic and identical on all ranks
// ---------------------------------------------- logits = ((part0 + part1) + part2) + part3 (fixed
// order, FP32); p = sigmoid FP32 (sigmoid_f32 = 1 / (1 + expf(-x)), IEEE division); key = mono(RN(p
// + bias)) (bias only in the key); top-4 by 4 rounds of warp max-key / min-id (exact ties -> lowest
// id); S = ((p0 + p1) + p2) + p3 of the selected p; norm = S > 0 ? S : 1; w = RN(RN(p / norm) x 2)
// FP32. Fills Route.ids[t] / Route.w[t] in smem (persist until OWNER). Warp 0 lane 0 arrives on
// sel_bar (count 1) once R.ids[t] is written; every read of the ring prefix retired before, at
// router_split's fold barrier, so GU may then reuse the prefix slots.
__device__ __forceinline__ uint32_t
mono_key(float v) { // order-preserving u32 key of a finite float, -0 == +0
  uint32_t b = __float_as_uint(v);
  if ((b << 1) == 0u)
    b = 0u;
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ void
route_token(const MoeArgsMx &a, uint8_t *arena, const uint32_t *epoch_word, int t, int cta,
            uint8_t *smem, int tid, int lane, int warp, uint32_t sel_bar_s) {
  float bv[2];
#pragma unroll
  for (int it = 0; it < 2; ++it) { // hoist the bias loads above the tagged-record waits
    const int e = tid + it * kConsumerThreads;
    if (e < kExperts)
      bv[it] = a.bias[e];
  }
  const uint32_t epoch = epoch_get(epoch_word);
  // Timing-only gate of the 24 cohort CTAs without NORM / ROUTER work (kRouterCtas + kQ ..
  // kTokenDownCtas - 1), which reach this point right after kernel entry. No router partial of
  // this epoch can exist before all kQ tagged NORM factors are published (every ROUTER job
  // consumes all of them), so warp 0 lanes 0 .. kQ - 1 first wait for the kQ factor words (values
  // discarded); warp 0 then holds for kCohortPollHoldNs, since a partial also needs the router
  // pages to land and be multiplied. Only then does the CTA start polling the 1536-record partial
  // plane, which skips record passes that are always stale and leaves that L2 bandwidth to the
  // NORM / ROUTER CTAs. No value is consumed; the record acceptance below is unaffected.
  if (cta >= kQ && router_job(cta) < 0) {
    if (warp == 0 && lane < kQ)
      (void)load_norm_factor(arena, lane, epoch);
    if (warp == 0)
      __nanosleep(kCohortPollHoldNs);
    consumer_sync();
  }
  float *p_sm = reinterpret_cast<float *>(smem + kBigOff);                                 // [384]
  uint32_t *key_sm = reinterpret_cast<uint32_t *>(smem + kBigOff + kRouteKeyOff);          // [32]
  uint32_t *candidate_sm = reinterpret_cast<uint32_t *>(smem + kBigOff + kWarpRouteIdOff); // [32]
  const uint64_t *part =
      reinterpret_cast<const uint64_t *>(arena + arena::kRouterPart) + size_t(t) * kExperts;
  float logits[2];
  if (tid < kExperts - kConsumerThreads)
    router_record_sums<2>(part + tid, epoch, logits);
  else
    router_record_sums<1>(part + tid, epoch, logits);
  uint32_t local_key[2] = {0u, 0u};
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int e = tid + it * kConsumerThreads;
    if (e < kExperts) {
      const float lg = logits[it]; // identical FP32 association; every split tag matched this epoch
      const float p = sigmoid_f32(lg); // FP32 sigmoid of the FP32 logit (never BF16)
      p_sm[e] = p;
      local_key[it] =
          mono_key(__fadd_rn(p, bv[it])); // biased = RN(p + bias): the selection key only
    }
  }
  // Every warp owns 32 or 64 distinct experts. Its exact top four contain every
  // possible global winner from that set. Register keys replace the full key image.
  // The lane's two (key, id) pairs are ordered once (equal keys: the lower expert id, tid, first),
  // so every round offers the lane's current best directly; when it wins, the other pair moves up
  // and a zero key (below every finite key) fills in. This yields the same exact max-key / min-id
  // sequence as re-comparing both keys every round.
  const bool second0 = local_key[1] > local_key[0];
  uint32_t hi_key = second0 ? local_key[1] : local_key[0],
           lo_key = second0 ? local_key[0] : local_key[1];
  uint32_t hi_id = uint32_t(tid + (second0 ? kConsumerThreads : 0));
  uint32_t lo_id = uint32_t(tid + (second0 ? 0 : kConsumerThreads));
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
  consumer_sync();
  Route &R = *reinterpret_cast<Route *>(smem + kRouteOff);
  if (warp == 0) {
    uint32_t key = key_sm[lane];
    const uint32_t candidate_expert = candidate_sm[lane];
    float mine = 0.f;
#pragma unroll
    for (int k = 0; k < kTopExperts; ++k) {
      const uint32_t wmax = __reduce_max_sync(0xffffffffu, key);
      const uint32_t cand = key == wmax ? candidate_expert : 0xffffffffu;
      const int idx =
          int(__reduce_min_sync(0xffffffffu, cand)); // lowest expert id among the exact ties
      if (candidate_expert == uint32_t(idx))
        key = 0u;
      if (lane == 0) {
        R.ids[t][k] = idx;
      }
      if (lane == k)
        mine = p_sm[idx];
    }
    // sel_bar (count 1): lane 0, the sole writer of R.ids[t][0..3], releases the producer and the
    // RS emitter as soon as the selection is written (mbarrier.arrive releases at CTA scope; the
    // waiters' try_wait acquires; the producer reads only R.ids). Every ROUTER read of the ring
    // prefix retired at router_split's last consumer_sync (the fold barrier), which this warp
    // passed before route_token; the ROUTE scratch is not a TMA target.
    if (lane == 0)
      mbar_arrive(sel_bar_s);
    const float s0 = __shfl_sync(0xffffffffu, mine, 0), s1 = __shfl_sync(0xffffffffu, mine, 1);
    const float s2 = __shfl_sync(0xffffffffu, mine, 2), s3 = __shfl_sync(0xffffffffu, mine, 3);
    const float ssum = __fadd_rn(__fadd_rn(__fadd_rn(s0, s1), s2),
                                 s3);           // S = sum of the four selected p (not p + bias)
    const float norm = ssum > 0.f ? ssum : 1.f; // the reference router's S > 0 ? S : 1 guard
    if (lane < kTopExperts)
      R.w[t][lane] = __fmul_rn(__fdiv_rn(mine, norm), 2.0f); // w = RN(RN(p / norm) x 2), x2 exact
  }
  consumer_sync(); // R.ids / R.w visible to every consumer warp (route_ids writer, OWNER combine)
}

// ---- GU B operand staging
// ---------------------------------------------------------------------------------------------------------
// Shared CTAs: consumer thread 0 spins kCntNorm (all kQ tokens), crosses the proxy boundary and
// bulk-copies the kQ xq rows + raw scales itself. Routed CTAs: the producer issued this token's xq
// row + raw scales (xq_bar_s) right after the token stamp; the consumers wait before reading it.
// NORM already publishes paired B words for both expert paths. Both expand raw UE8M0 into exact
// BF16-bit scales; routed scales use seven-live/one-padding panels for vector scale loads.
template <bool Shared>
__device__ __forceinline__ void stage_xq(uint8_t *arena, uint8_t *smem, uint32_t xq_bar_s, int tid,
                                         uint32_t epoch) {
  constexpr int kTokens = Shared ? kQ : 1;
  if constexpr (Shared) {
    if (tid == 0) {
      counter_spin8(arena, kCntNorm, uint32_t(kQ) * epoch);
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
    (void)epoch;
  }
  mbar_wait(xq_bar_s, 0);
  const uint8_t *raw = smem + kXsRawOff; // [kTokens tok][kG group]
  uint16_t *scales = reinterpret_cast<uint16_t *>(smem + kActScaleOff);
  for (int i = tid; i < kTokens * kG; i += kConsumerThreads) {
    const int g = i / kTokens, t = i % kTokens;
    const uint16_t value = uint16_t(ue8m0_byte_to_bf16_bits(raw[t * kG + g]));
    if constexpr (Shared) {
      scales[i] = value;
    } else {
      // The NORM publication already pairs B words; the TMA image is read-only.
      const int panel = g / 7, in_panel = g % 7;
      scales[panel * 8 + in_panel] = value;
      if (in_panel == 6)
        scales[panel * 8 + 7] = 0;
    }
  }
  consumer_sync();
}

// Per-warp register caches of the activation B fragments and scales for all 4 K-pages (they depend
// only on the input rows and the K page, not on the weight tile streamed through the ring). Routed
// (N = 1): the token is replicated into every MMA column; each lane loads the adjacent packed pair
// for original offsets 4*(lane&3) and 4*(lane&3)+16. Only column zero is consumed. Scale panels
// hold seven live BF16-encoded powers of two and one initialized padding halfword. Shared (N = 8):
// each token row uses the same paired-word permutation, with the original [group][tok] scale pairs.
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
        // Replicate the live token into all eight MMA columns. Only column zero is consumed.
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

// Pair two independent FP32 scale products and FMAs. Explicit RN and no FTZ:
// each component is identical to fmaf(d, RN(sa * sx), run).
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

// Routed scale panels (packer mode kRoutedGuPackMode): warp w's seven groups sit in panel w (112 B)
// as 4 + 2 + 1 pairs per lane-row pair; the reader offsets below (+0 / +64 / +96, 112 B per warp)
// are the writer's routed_gu_scale_offset (m3_abi.h), asserted here.
static_assert(kGuPageGroups == 7 * kConsumerWarps && routed_gu_scale_offset(7, 0) == 112 &&
                  routed_gu_scale_offset(4, 0) == 64 && routed_gu_scale_offset(6, 0) == 96,
              "GU panel reader offsets match the packer");
// One GU page (16 rows x 1792 K; shared slot: mode-1 group-major scales, routed slots: mode-3 scale
// panels): warp w's groups 7w .. 7w+6; per group a zero-C m16n8k32 e4m3 QMMA (FP32 D), then run +=
// D x (sa x sb) with the two exact power-of-two scales (fmaf; sa * sb exact): the FP32-or-wider
// contraction of the routed / shared GATE_UP.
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
  cons.release(lane); // the slot is free once its fragments sit in registers
#pragma unroll
  for (int i = 0; i < 7; ++i) {
    float d[4];
    qmma_zero(d, a[i], b0[i], b1[i]);
    uint32_t raw;
    if constexpr (Shared)
      raw = sw[i];
    else
      raw = sw[i / 2] >> (16 * (i & 1));
    const uint32_t scale =
        ue8m0_pair_to_bf16x2(raw); // decode register-held bytes after EMPTY; no shared-memory read
    const float sa_lo = __uint_as_float(scale << 16), sa_hi = __uint_as_float(scale & 0xffff0000u);
    if constexpr (Shared) {
      const float sb_lo = __uint_as_float(sb[i] << 16),
                  sb_hi = __uint_as_float(sb[i] & 0xffff0000u);
      scaled_accumulate_pair(run[0], run[2], d[0], d[2], sa_lo, sa_hi, sb_lo);
      scaled_accumulate_pair(run[1], run[3], d[1], d[3], sa_lo, sa_hi, sb_hi);
    } else { // Uniform update; only column zero is stored by the GU fold.
      const float sx = __uint_as_float(sb[i]);
      scaled_accumulate_pair(run[0], run[2], d[0], d[2], sa_lo, sa_hi, sx);
    }
  }
}

// Local GU publications cover only these three FP32 values, never separate arena data.
// Scalar, aligned b128 GPU-scope accesses keep payload and epoch single-copy atomic.
__device__ __forceinline__ void routed_act_store(void *dst, float x, float y, float z,
                                                 uint32_t epoch) {
  const uint64_t lo = uint64_t(__float_as_uint(x)) | (uint64_t(__float_as_uint(y)) << 32);
  const uint64_t hi = uint64_t(__float_as_uint(z)) | (uint64_t(epoch) << 32);
  asm volatile(
      "{ .reg .b128 r; mov.b128 r, {%1, %2}; st.relaxed.gpu.global.b128 [%0], r; }" ::"l"(dst),
      "l"(lo), "l"(hi)
      : "memory");
}
__device__ __forceinline__ void routed_act_load(const void *src, uint32_t epoch, float &x, float &y,
                                                float &z) {
  uint64_t lo, hi;
  do {
    asm volatile("{ .reg .b128 r; ld.relaxed.gpu.global.b128 r, [%2]; mov.b128 {%0, %1}, r; }"
                 : "=l"(lo), "=l"(hi)
                 : "l"(src)
                 : "memory");
    // No back-off: the next iteration's tag check blocks on the re-issued read (period = one round
    // trip).
  } while (uint32_t(hi >> 32) != epoch);
  x = __uint_as_float(uint32_t(lo));
  y = __uint_as_float(uint32_t(lo >> 32));
  z = __uint_as_float(uint32_t(hi));
}

// ---- Routed / shared GATE_UP
// ------------------------------------------------------------------------------------------ Routed
// CTA 16 t + 4 sel + slab: tiles [10 slab, +10) of expert ids[t][sel] (80 gate + 80 up channels), N
// = 1. Shared CTA 128 + w: tiles 2w, 2w + 1 of the shared slot for all kQ tokens, N = 8. Per tile:
// 4 K-pages, fold of the 8 warp partials in fixed order (0 + p0 + ... + p7); gate = round_bf16(.),
// up = round_bf16(.) (exactly ONE BF16 each); g = min(gate, 7), u = clamp(up, -7, 7); t_u = RN(u +
// 1) in FP32 (no BF16); a = RN(RN(g sigma(RN(1.702 g))) t_u) FP32.
//   Shared:  a_s = round to BF16 ONCE -> arena kAct (bf16 [kQCap][320]).
//   Routed: a stays FP32 (NO BF16, NO route weight) -> inline FP32x3/epoch records; Qmx32
//   happens in DOWN.
// The epilogue is one template: the two paths differ in the single `if constexpr (Shared)` rounding
// below and nowhere else.
template <bool Shared>
__device__ __forceinline__ void gate_up_slab(Consumer &cons, const MoeArgsMx &a, uint8_t *arena,
                                             uint32_t epoch, int cta, uint8_t *smem, int tid,
                                             int lane, int warp) {
  constexpr int kTiles = Shared ? kSharedGuTilesPerCta : kGuSlabTiles; // 2 | 10
  constexpr int kRows = kTiles * 16;                                   // 32 | 160
  constexpr int kChannels = kTiles * 8;                                // 16 | 80
  constexpr int kTokens = Shared ? kQ : 1;
  constexpr int kFoldRows = kRows + (Shared ? 4 : 0);
  static_assert(kConsumerWarps * kTokens * kFoldRows * 4 <= kFoldBytes, "GU fold fits");
  static_assert(kTokens * kChannels <= kConsumerThreads,
                "one epilogue thread per (token, channel)");
  const int token = Shared ? 0 : cta / kCtasPerToken;
  const int sel = Shared ? 0 : gu_selection(cta);
  const int first_ch = Shared ? (cta - kSharedCtaBase) * kChannels : gu_slab(cta) * kChannels;
  const uint32_t act_s = smem_u32(smem + (Shared ? kBigOff : kRoutedXOff));
  const uint32_t scl_s = smem_u32(smem + kActScaleOff);
  float *fold = reinterpret_cast<float *>(smem + kFoldOff);
  uint32_t b0[kGuPages][7], b1[kGuPages][7], bs[kGuPages][7];
  gu_cache<Shared>(act_s, scl_s, warp, lane, b0, b1, bs);
#pragma unroll 1
  for (int tile = 0; tile < kTiles; ++tile) {
    float run[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int p = 0; p < kGuPages; ++p) {
      const uint32_t page_s = cons.acquire();
      gu_page<Shared>(cons, page_s, b0[p], b1[p], bs[p], warp, lane, run);
    }
    if constexpr (Shared) {
      store_partial(fold, kFoldRows, warp, tile, lane,
                    run);         // padded token stride; same FP32 partials
    } else if ((lane & 3) == 0) { // f32 [warp][gate/up][channel]
      // Separate the two 80-channel planes so the epilogue's consecutive channel lanes address
      // consecutive banks in both fold loads.
      fold[warp * kRows + tile * 8 + (lane >> 2)] = run[0];
      fold[warp * kRows + kChannels + tile * 8 + (lane >> 2)] = run[2];
    }
  }
  consumer_sync();
  if (tid < kTokens * kChannels) {
    const int tok = tid / kChannels, ch = tid % kChannels, row = (ch / 8) * 16 + ch % 8;
    float gate = 0.f, up = 0.f;
#pragma unroll
    for (int w = 0; w < kConsumerWarps; ++w) { // ordered fold 0 + p0 + ... + p7
      const int off = Shared ? (w * kTokens + tok) * kFoldRows + row : w * kRows + ch;
      gate = __fadd_rn(gate, fold[off]);
      up = __fadd_rn(up, fold[off + (Shared ? 8 : kChannels)]);
    }
    gate = round_bf16(gate); // exactly ONE BF16 at gate
    up = round_bf16(up);     //          and ONE at up
    const float g = fminf(gate, 7.0f), u = fminf(fmaxf(up, -7.0f), 7.0f);
    const float t_u =
        __fadd_rn(u, 1.0f); // (u + 1) in FP32, no BF16 (exact for BF16-valued |u| <= 7)
    const float act = __fmul_rn(__fmul_rn(g, sigmoid_f32(__fmul_rn(1.702f, g))), t_u);
    if constexpr (Shared) {
      reinterpret_cast<uint16_t *>(arena + arena::kAct)[tok * kSharedF + first_ch + ch] =
          f32_to_bf16_bits(act); // ONE BF16 at a_s
    } else {
      static_assert(kChannels == 80 && kChannels % 16 == 0,
                    "five complete half-warps own the GU slab");
      const uint32_t mask = tid < 64 ? 0xffffffffu : 0x0000ffffu;
      const float next1 = __shfl_down_sync(mask, act, 1, 16);
      const float next2 = __shfl_down_sync(mask, act, 2, 16);
      const int in_half = ch & 15;
      if (in_half % 3 == 0) {
        const int rec = ((first_ch + ch) / 16) * 6 + in_half / 3;
        void *dst = arena + arena::kActRouted +
                    size_t(sel * kQCap + token) * arena::kActRoutedStride + rec * 16;
        routed_act_store(dst, act, in_half < 15 ? next1 : 0.f, in_half < 15 ? next2 : 0.f, epoch);
      }
    }
  }
  // Keep the all-reader GU fold retirement. Only shared GU needs a separate data-covering counter:
  // routed Down accepts each inline record independently, with no counter/acquire dependency.
  if constexpr (Shared)
    Counter::at(arena, kCntGuShared).arrive(tid, false);
  else
    consumer_sync();
}

// ---- Down-input quantizers
// --------------------------------------------------------------------------------------------------------
// Both quantizers take the caller's STATIC lane mask (`shfl_mask`) for their amax shuffles: the
// quantizer threads leave their counter spin loops at different iterations, so the warp is not
// guaranteed reconverged and the implicit active-lane mask could miss a partner lane;
// `__shfl_xor_sync` with the explicit mask reconverges exactly the named lanes. Qmx of one 32-group
// of BF16 values (a_s) split over two adjacent lanes (16 values each): exact BF16 amax via one
// pair shuffle, exact exponent rule, E4M3 RN-sat payload of RN(v 2^-e), inclusive zero-group flush
// (byte 0 AND payload 0). The scale is staged as the BF16 bits of 2^(byte - 127) for the QMMA
// B-scale loads.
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

// Qmx32 of one 32-group of FP32 values (the routed a) split over four adjacent lanes (8 values
// each): the FP32 amax is shared by two quad shuffles, the exponent is the exact FP32 rule
// mx_exponent_f32_value (NOT the BF16 rule: it would mis-round an amax with fraction in (0.75, 0.75
// + 2^-7)), payload E4M3 RN-sat of RN(v 2^-e) (exact power-of-two scaling), inclusive zero flush.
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

// Activation record tid of (token t, selection s) in this rank's routed activation image.
__device__ __forceinline__ const void *routed_act_src(uint8_t *arena, int t, int s, int tid) {
  return arena + arena::kActRouted + size_t(s * kQCap + t) * arena::kActRoutedStride + tid * 16;
}
// First relaxed b128 load of a lane's activation record, issued by down_token_slice before its
// early Down page fetch so that the L2 round trip overlaps the fetch; down_stage_routed accepts the
// result only if its tag equals this epoch and polls otherwise.
__device__ __forceinline__ void routed_act_issue(const void *src, uint64_t &lo, uint64_t &hi) {
  asm volatile("{ .reg .b128 r; ld.relaxed.gpu.global.b128 r, [%2]; mov.b128 {%0, %1}, r; }"
               : "=l"(lo), "=l"(hi)
               : "l"(src)
               : "memory");
}
// Selection-affine routed Down staging: CTA local 4 s + g consumes only selection s. 120 record
// readers gather the exact FP32 row; their barrier covers all 320 elements. Four lanes then
// quantize each group, preserving Qmx32 on the complete, globally aligned group of 32 values.
__device__ __forceinline__ void down_stage_routed(uint8_t *arena, uint32_t epoch, int t, int s,
                                                  uint8_t *smem, int tid, uint64_t first_lo,
                                                  uint64_t first_hi) {
  constexpr int kThreads = 4 * kRoutedFGroups; // 40 = one full warp plus 8 lanes
  constexpr uint32_t kTailMask = (1u << (kThreads - 32)) - 1u;
  static_assert(kThreads <= kConsumerThreads && kThreads > 32,
                "selection-affine routed quantizer wave");
  static_assert(arena::kActRoutedRecords <= kConsumerThreads,
                "one lane per inline activation record");
  float *raw = reinterpret_cast<float *>(smem + kDownRawOff);
  if (tid < arena::kActRoutedRecords) {
    const void *src = routed_act_src(arena, t, s, tid);
    float x, y, z;
    if (uint32_t(first_hi >> 32) == epoch) { // same single-copy-atomic {payload, epoch} acceptance
      x = __uint_as_float(uint32_t(first_lo));
      y = __uint_as_float(uint32_t(first_lo >> 32));
      z = __uint_as_float(uint32_t(first_hi));
    } else {
      routed_act_load(src, epoch, x, y, z);
    }
    const int chunk = tid / 6, part = tid % 6, ch = chunk * 16 + part * 3;
    raw[ch] = x;
    if (part < 5) {
      raw[ch + 1] = y;
      raw[ch + 2] = z;
    }
  }
  consumer_sync(); // every inline payload is ready before the quantizer reads raw
  if (tid < kThreads) {
    const int q = tid >> 2, quarter = tid & 3;
    const int g = q;
    const float4 *src = reinterpret_cast<const float4 *>(raw + g * 32);
    const float4 v[2] = {src[2 * quarter], src[2 * quarter + 1]};
    qmx32_group32_f32_quad(v, smem + kBigOff + g * 32,
                           reinterpret_cast<uint16_t *>(smem + kBigOff + kDownAScl16Off) + g, tid,
                           tid < 32 ? 0xffffffffu : kTailMask);
  }
  consumer_sync();
}

// This CTA's immutable N=1 B fragments/scales over the warp's five groups, cached across the
// expert's 28 pages.
__device__ __forceinline__ void down_cache_routed(uint8_t *smem, int g0, int lane,
                                                  uint32_t (&b0)[5], uint32_t (&b1)[5],
                                                  uint32_t (&sx)[5]) {
  const uint32_t act_s = smem_u32(smem + kBigOff);
  const uint32_t ascl_s = smem_u32(smem + kBigOff + kDownAScl16Off);
#pragma unroll
  for (int i = 0; i < 5; ++i) {
    const int g = g0 + i;
    // Same shared addresses are broadcast across the eight independent MMA columns.
    b0[i] = lds_u32(act_s + uint32_t(g) * 32u + uint32_t(lane & 3) * 4u);
    b1[i] = lds_u32(act_s + uint32_t(g) * 32u + uint32_t(lane & 3) * 4u + 16u);
    sx[i] = lds_u16(ascl_s + uint32_t(g) * 2u) << 16;
  }
}
// The shared expert's N = 8 B fragments (kQ staged rows) and [group][tok] scale pairs over the
// warp's 5 groups.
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

// Routed scale panels (packer mode kRoutedDownPackMode): the five groups of (tile, K-half) sit in
// panel 2 tile + half (80 B) as 4 + 1 pairs per lane-row pair; the reader offsets below (+0 / +64,
// 80 B per panel) are the writer's routed_down_scale_offset.
static_assert(kRoutedFGroups == 10 && routed_down_scale_offset(0, 5, 0) == 80 &&
                  routed_down_scale_offset(0, 4, 0) == 64 &&
                  routed_down_scale_offset(1, 0, 0) == 160,
              "Down panel reader offsets match the packer");
// One Down page (64 rows x 320 K; shared slot: mode-0 group-major scales, routed slots: mode-4
// scale panels): warp = 2 tile + half; half 0 groups 0..4, half 1 groups 5..9; zero-C QMMA + fmaf
// with the two exact power-of-two scales (DOWN FP32 contraction). Routed N = 1: column 0 in d[0]
// / d[2] on (lane & 3) == 0.
template <bool Shared>
__device__ __forceinline__ void down_page(Consumer &cons, bool reuse_slot, uint32_t page,
                                          const uint32_t (&b0)[5], const uint32_t (&b1)[5],
                                          const uint32_t (&sb)[5], int tile, int g0, int lane,
                                          float (&run)[4]) {
  constexpr uint32_t kScaleOff = page_scale_off(kDownPageTiles, kRoutedFGroups);
  uint4 a[5];
  uint32_t sw[Shared ? 5 : 3];
#pragma unroll
  for (int i = 0; i < 5; ++i) {
    const int tg = tile * kRoutedFGroups + g0 + i;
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
    cons.skip_release(); // terminal pages: the slot is never refilled before kernel exit
#pragma unroll
  for (int i = 0; i < 5; ++i) {
    float d[4];
    qmma_zero(d, a[i], b0[i], b1[i]);
    uint32_t raw;
    if constexpr (Shared)
      raw = sw[i];
    else
      raw = sw[i / 2] >> (16 * (i & 1));
    const uint32_t scale =
        ue8m0_pair_to_bf16x2(raw); // decode register-held bytes after EMPTY; no shared-memory read
    const float sa_lo = __uint_as_float(scale << 16), sa_hi = __uint_as_float(scale & 0xffff0000u);
    if constexpr (Shared) {
      const float sb_lo = __uint_as_float(sb[i] << 16),
                  sb_hi = __uint_as_float(sb[i] & 0xffff0000u);
      scaled_accumulate_pair(run[0], run[2], d[0], d[2], sa_lo, sa_hi, sb_lo);
      scaled_accumulate_pair(run[1], run[3], d[1], d[3], sa_lo, sa_hi, sb_hi);
    } else { // Uniform update; down_store_partial retains only column zero.
      const float sx = __uint_as_float(sb[i]);
      scaled_accumulate_pair(run[0], run[2], d[0], d[2], sa_lo, sa_hi, sx);
    }
  }
}
// Routed Down page in two halves, with the bytes, instructions and FP32 operation order of
// down_page<false>: the fetch loads this warp's five A fragments and its routed scale-panel words
// into registers and releases EMPTY; the compute runs the five zero-C QMMAs and the scaled FP32
// accumulation from those registers.
__device__ __forceinline__ void down_page_fetch_routed(Consumer &cons, uint32_t page, int tile,
                                                       int g0, int lane, uint4 (&a)[5],
                                                       uint32_t (&sw)[3]) {
  constexpr uint32_t kScaleOff = page_scale_off(kDownPageTiles, kRoutedFGroups);
#pragma unroll
  for (int i = 0; i < 5; ++i) {
    const int tg = tile * kRoutedFGroups + g0 + i;
    a[i] = lds_128(page + uint32_t(tg) * kFragBytes + uint32_t(lane) * 16u);
  }
  const uint32_t ss = page + kScaleOff + uint32_t(2 * tile + g0 / 5) * 80u;
  const uint32_t pair = uint32_t(lane >> 2);
  const uint2 four = lds_64(ss + pair * 8u);
  sw[0] = four.x;
  sw[1] = four.y;
  sw[2] = lds_u16(ss + 64u + pair * 2u);
  cons.release(lane); // the slot is free once the fragments and scale words are in registers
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

// RS record rec of ring item j + b (fold bank slot b): rows 3 rec .. 3 rec + 2 of the item's page,
// K-half fold RN(RN(0 + p0) + p1) -> one 16-B {FP32 x3, epoch} record to that page's owner. One
// lane per (item, rec) record: batches 0..5 are written by consumer warp b lanes 0..21 after the
// batch consumer_sync, the last batch by RS emitter warp 11 lanes 0..21 after rs_item_bar[b].
constexpr int kRsLastItem0 = kRoutedDownPages - kDownBatch; // 24: the last four-page batch
static_assert(
    kRoutedDownPages % kDownBatch == 0 && kRsLastItem0 > 0 &&
        ((kRsLastItem0 / kDownBatch) & 1) == 0,
    "the last batch is a full batch after the register-prefetched batch 0, in fold bank 0");
__device__ __forceinline__ void rs_emit_record(const MoeArgsMx &a, const float *fold, int local,
                                               int t, int s, int j, int b, int rec,
                                               uint32_t epoch) {
  const int spread = down_spread_page(local & 3, a.rank, j + b); // this item's page: owner / cp
  const int owner_dst = spread / kDownPagesPerSlice, cp = spread % kDownPagesPerSlice;
  uint32_t w[3];
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    const int r = 3 * rec + i;
    float val = 0.f;
    if (r < kDownRowsPerPage) {
      const float p0 = fold[b * kDownFoldFloats + r];
      const float p1 = fold[b * kDownFoldFloats + kDownRowsPerPage + r];
      val = __fadd_rn(__fadd_rn(0.f, p0), p1); // FP32 slice partial (no rounding)
    }
    w[i] = __float_as_uint(val);
  }
  st_rec(a.peers[owner_dst] + arena::moe_inbox1_off(epoch, a.rank, cp, t, s, rec), w[0], w[1], w[2],
         epoch);
}
// RS emitter (producer warp 11 of every routed CTA, otherwise idle): for b = 0..3 waits
// rs_item_bar[b] phase 0 (all 256 consumer threads stored item kRsLastItem0 + b's fold partials
// into fold bank 0, slot b), then lanes 0..21 write that item's 22 records; finally lane 0 arrives
// on rs_emit_bar after __syncwarp, which orders the whole warp's fold-bank reads before any later
// writer of those bytes (OWNER's hidden page waits on it).
__device__ __forceinline__ void down_rs_emitter(const MoeArgsMx &a, const uint32_t *epoch_word,
                                                int cta, uint8_t *smem, int lane,
                                                uint32_t sel_bar_s, uint32_t rs_item_bar_s,
                                                uint32_t rs_emit_bar_s) {
  // Park on this CTA's sel_bar first (a timing-only wait: nothing it guards is read here), so the
  // emitter issues no instructions while NORM / ROUTER / ROUTE run.
  mbar_wait(sel_bar_s, 0);
  const int t = cta / kCtasPerToken, local = cta % kCtasPerToken, s = local / 4;
  const uint32_t epoch = epoch_get(epoch_word);
  const float *fold =
      reinterpret_cast<const float *>(smem + kFoldOff); // bank (kRsLastItem0 / 4) & 1 == 0
#pragma unroll 1
  for (int b = 0; b < kDownBatch; ++b) {
    mbar_wait(rs_item_bar_s + 8u * uint32_t(b), 0);
    if (lane < kRsRecPerTok)
      rs_emit_record(a, fold, local, t, s, kRsLastItem0, b, lane, epoch);
  }
  __syncwarp();
  if (lane == 0)
    mbar_arrive(rs_emit_bar_s);
}

// ---- Activation Qmx + selection-affine routed DOWN ---------------------------------------------
// CTA local 4 s + g owns selection s and streams 28 of its selected expert's 112 Down pages:
// page_idx 0..27 -> page down_spread_page(g, rank, page_idx) = 7 Y + cp (owner Y, record page cp).
// Every page is 64 rows x local K = 320; the two K-half warps fold as RN(RN(0 + p0) + p1), and 22
// FP32 records go to that (Y, cp, s) inbox1 range. NO BF16 here: the per-expert BF16 boundary
// follows the complete-F sum at the OWNER.
__device__ __forceinline__ void down_token_slice(Consumer &cons, const MoeArgsMx &a, uint8_t *arena,
                                                 uint32_t epoch, int cta, uint8_t *smem, int tid,
                                                 int lane, int warp, uint32_t rs_item_bar_s) {
  const int t = cta / kCtasPerToken;
  const int local = cta % kCtasPerToken,
            s = local / 4; // sibling local & 3 streams the spread pages
  const int tile = warp >> 1, g0 = (warp & 1) * 5;
  // Down pages 0..3 (ring items 40..43, slots 0..3) move into registers BEFORE the activation
  // record exchange: each warp waits FULL, loads its fragments / scale words and releases EMPTY, so
  // the producer can refill the released slots while this CTA waits for the activation records of
  // its selection. The first load of this lane's record (routed_act_issue) precedes the fetch.
  static_assert(kDownBatch <= kRingSlots && kRoutedDownPages > kDownBatch + kRingSlots,
                "the first batch (items 40..43) lies inside the first Down ring cycle");
  uint64_t rec_lo = 0, rec_hi = 0;
  if (tid < arena::kActRoutedRecords)
    routed_act_issue(routed_act_src(arena, t, s, tid), rec_lo, rec_hi);
  uint4 pa[kDownBatch][5];
  uint32_t psw[kDownBatch][3];
#pragma unroll
  for (int b = 0; b < kDownBatch; ++b) {
    const uint32_t page = cons.acquire();
    down_page_fetch_routed(cons, page, tile, g0, lane, pa[b], psw[b]);
  }
  down_stage_routed(arena, epoch, t, s, smem, tid, rec_lo, rec_hi);
  uint32_t b0[5], b1[5], sx[5];
  down_cache_routed(smem, g0, lane, b0, b1, sx);
  {
    float *fold = reinterpret_cast<float *>(smem + kFoldOff); // bank 0 = batch 0
#pragma unroll
    for (int b = 0; b < kDownBatch; ++b) {
      float run[4] = {0.f, 0.f, 0.f, 0.f};
      down_page_compute_routed(pa[b], psw[b], b0, b1, sx, run);
      down_store_partial(fold, b, warp, lane, run);
    }
  }
#pragma unroll 1
  for (int j = 0; j < kRoutedDownPages; j += kDownBatch) {
    float *fold =
        reinterpret_cast<float *>(smem + kFoldOff + ((j / kDownBatch) & 1) * kDownFoldBankBytes);
    // The last batch (items kRsLastItem0 .. +3) hands each item to the RS emitter warp (producer
    // warp 11, down_rs_emitter) through rs_item_bar[b] (256 arrivals: every consumer thread after
    // its own fold stores of item b), so its remote records leave as soon as that item is folded
    // and the consumer warps do not stall on emission.
    const bool last = j == kRsLastItem0;
    // One instruction body for the four-page batch; down_page's five-group MMA / scale loops stay
    // fully unrolled. Batch 0 was computed from the pre-fetched registers above.
#pragma unroll 1
    for (int b = 0; b < kDownBatch && j > 0; ++b) {
      const int page_idx = j + b;
      const uint32_t page = cons.acquire();
      float run[4] = {0.f, 0.f, 0.f, 0.f};
      down_page<false>(cons, page_idx + kRingSlots < kRoutedDownPages, page, b0, b1, sx, tile, g0,
                       lane, run);
      down_store_partial(fold, b, warp, lane, run);
      if (last)
        mbar_arrive(rs_item_bar_s +
                    8u * uint32_t(b)); // release: this thread's fold stores of item b
    }
    if (!last) {
      consumer_sync(); // batch fold complete; the other bank's readers are also done
      if (warp < kDownBatch && lane < kRsRecPerTok)
        rs_emit_record(a, fold, local, t, s, j, warp, lane, epoch);
    }
  }
  consumer_sync(); // every consumer's last fold store / earlier-batch read is done (the emitter
                   // retires via rs_emit_bar)
}

// ---- Shared DOWN: CTA 128 + Y owns the shared expert's columns [448 Y, +448) for ALL kQ tokens
// (N = 8) --------------------------- Qmx(a_s) of the kQ BF16 rows (2 lanes per group, kQ x 10 x 2
// = 160 threads; 20 at kQ = 1) after the 20 shared GU CTAs arrived; 7 pages; token t occupies QMMA
// column t; the same K-half fold; FP32 records to slot 4 of every token on owner Y.
__device__ __forceinline__ void down_shared_slice(Consumer &cons, const MoeArgsMx &a,
                                                  uint8_t *arena, uint32_t epoch, int cta,
                                                  uint8_t *smem, int tid, int lane, int warp) {
  const int Y = cta - kSharedCtaBase;
  constexpr int kLanes =
      2 * kQ * kRoutedFGroups; // quantizer wave: whole warps + at most one partial warp
  static_assert(kLanes % 2 == 0 && kLanes <= kConsumerThreads,
                "pair partners stay inside the wave");
  constexpr uint32_t kTailMask = (kLanes % 32 == 0) ? 0xffffffffu : ((1u << (kLanes % 32)) - 1u);
  if (tid < kLanes) {
    counter_spin8(arena, kCntGuShared, uint32_t(kSharedGuCtas) * epoch);
    const int q = tid >> 1, half = tid & 1;
    const int t = q / kRoutedFGroups, g = q % kRoutedFGroups;
    const uint4 *src =
        reinterpret_cast<const uint4 *>(arena + arena::kAct + (size_t(t) * kSharedF + g * 32) * 2);
    const uint4 v[2] = {src[2 * half], src[2 * half + 1]};
    qmx_group32_bf16_pair(v, smem + kBigOff + t * kDownActStride + g * 32,
                          reinterpret_cast<uint16_t *>(smem + kBigOff + kSharedAScl16Off) +
                              g * kQCap + t,
                          tid, tid < (kLanes / 32) * 32 ? 0xffffffffu : kTailMask);
  }
  consumer_sync();
  const uint32_t act_s = smem_u32(smem + kBigOff),
                 scl_s = smem_u32(smem + kBigOff + kSharedAScl16Off);
  const int tile = warp >> 1, g0 = (warp & 1) * 5;
  uint32_t b0[5], b1[5], sb[5];
  down_cache_shared(act_s, scl_s, g0, lane, b0, b1, sb);
#pragma unroll 1
  for (int p = 0; p < kSharedDownPages; ++p) {
    float *fold =
        reinterpret_cast<float *>(smem + kFoldOff + (p & 1) * (kSharedDownFoldFloats * 4));
    const uint32_t page = cons.acquire();
    float run[4] = {0.f, 0.f, 0.f, 0.f};
    down_page<true>(cons, p + kRingSlots < kSharedDownPages, page, b0, b1, sb, tile, g0, lane, run);
    const int tok0 = 2 * (lane & 3), row0 = tile * 16 + (lane >> 2);
    float *dst = fold + (warp & 1) * kSharedDownHalfFloats + tok0 * kSharedDownFoldStride + row0;
    dst[0] = run[0];
    dst[kSharedDownFoldStride] = run[1];
    dst[8] = run[2];
    dst[kSharedDownFoldStride + 8] = run[3];
    consumer_sync(); // fold complete; the other bank's readers are also done
    for (int i = tid; i < kQ * kRsRecPerTok; i += kConsumerThreads) {
      const int t = i / kRsRecPerTok, rec = i % kRsRecPerTok;
      uint32_t w[3];
#pragma unroll
      for (int q = 0; q < 3; ++q) {
        const int r = 3 * rec + q;
        float val = 0.f;
        if (r < kDownRowsPerPage) {
          const float p0 = fold[t * kSharedDownFoldStride + r];
          const float p1 = fold[kSharedDownHalfFloats + t * kSharedDownFoldStride + r];
          val = __fadd_rn(__fadd_rn(0.f, p0), p1);
        }
        w[q] = __float_as_uint(val);
      }
      st_rec(a.peers[Y] + arena::moe_inbox1_off(epoch, a.rank, p, t, kTopExperts, rec), w[0], w[1],
             w[2], epoch);
    }
  }
  consumer_sync();
}

// ---- DOWN tails + combine OWNER: CTA 16 t + 9 + part owns token t, page part (rows [64 part,
// +64) of its 448 columns) -------- One record's sixteen sources are polled together (one round
// trip per pass), summed through a fixed FP32 tree ((i, i + 8), 4, 2, 1) over the ranks and rounded
// ONCE to BF16 per component (v_e for the four selected experts, v_s for the shared expert): the
// complete-F sum precedes the single BF16 boundary of every expert.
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
    // No back-off: the next pass's tag checks block on the re-issued reads (period = one round
    // trip).
  }
  float t0[kWorld / 2], t1[kWorld / 2], t2[kWorld / 2];
#pragma unroll
  for (int src = 0; src < kWorld / 2; ++src) {
    t0[src] = __fadd_rn(__uint_as_float(uint32_t(lo[src])),
                        __uint_as_float(uint32_t(lo[src + kWorld / 2])));
    t1[src] = __fadd_rn(__uint_as_float(uint32_t(lo[src] >> 32)),
                        __uint_as_float(uint32_t(lo[src + kWorld / 2] >> 32)));
    t2[src] = __fadd_rn(__uint_as_float(uint32_t(hi[src])),
                        __uint_as_float(uint32_t(hi[src + kWorld / 2])));
  }
#pragma unroll
  for (int w = kWorld >> 2; w > 0; w >>= 1)
#pragma unroll
    for (int i = 0; i < w; ++i) {
      t0[i] = __fadd_rn(t0[i], t0[i + w]);
      t1[i] = __fadd_rn(t1[i], t1[i + w]);
      t2[i] = __fadd_rn(t2[i], t2[i + w]);
    }
  a0 = round_bf16(t0[0]); // ONE BF16 per component after the complete FP32 F sum
  a1 = round_bf16(t1[0]);
  a2 = round_bf16(t2[0]);
}

// Per row: r = B(sum_k RN(w_k x v_k)) in selection order from zero (the route weights are
// applied HERE and nowhere else, one BF16, FP32 products / sums, the x2 is inside w); hidden =
// B(RN(r + v_s)) (shared DOWN tail: added once, unweighted); output = B(RN(hidden + residual_out)).
// Own slice stores + eight BF16 quads and one sign-map/full-epoch header per peer.
__device__ __forceinline__ uint32_t ag_generation(uint32_t epoch) {
  return ((epoch + 1u) >> 1) & 1u;
}
__device__ __forceinline__ void ag_quad_publish(uint8_t *packet, int rec, const uint32_t (&w)[4],
                                                const uint32_t *hidden_page, uint32_t epoch) {
  st_rec(packet + size_t(rec) * kRecBytes, w[0], w[1], w[2],
         (w[3] & 0x7fffffffu) | (ag_generation(epoch) << 31));
  if (rec == 0) {
    uint32_t signs = 0u;
#pragma unroll
    for (int i = 0; i < kMoeAgRecPerPage; ++i)
      signs |= (hidden_page[4 * i + 3] >> 31) << i;
    st_rec(packet + size_t(kMoeAgRecPerPage) * kRecBytes, signs, 0u, 0u, epoch);
  }
}

__device__ __forceinline__ void owner_token(const MoeArgsMx &a, uint8_t *arena, uint32_t epoch,
                                            int t, int part, uint8_t *smem, int tid,
                                            uint32_t rs_emit_bar_s) {
  // stage_xq acquired this token's stamp through the producer and xq_bar. The stamp follows
  // residual_out bulk completion.
  float *comp =
      reinterpret_cast<float *>(smem + kBigOff); // f32 [5 component][448 row], BF16-valued
  const Route &R = *reinterpret_cast<const Route *>(smem + kRouteOff);
  const int cp = part;
  const int row0 = cp * kDownRowsPerPage, row1 = row0 + kDownRowsPerPage;
  const int col0 = a.rank * kOwnerRows;
  uint16_t rw16 = 0; // this thread's residual_out value (row t complete, see above)
  if (tid < kDownRowsPerPage)
    rw16 = reinterpret_cast<const uint16_t *>(a.residual_out)[size_t(t) * kH + col0 + row0 + tid];
  if (tid < kTokSlots * kRsRecPerTok) { // 110 one-round tasks: (component, record) of page cp
    const int component = tid / kRsRecPerTok, rec = tid - component * kRsRecPerTok;
    constexpr size_t kSrcStride =
        arena::moe_inbox1_off(0, 1, 0, 0, 0, 0) - arena::moe_inbox1_off(0, 0, 0, 0, 0, 0);
    float v0, v1, v2;
    owner_poll_sum(arena + arena::moe_inbox1_off(epoch, 0, cp, t, component, rec), kSrcStride,
                   epoch, v0, v1, v2);
    const int local = 3 * rec, r = cp * kDownRowsPerPage + local;
    const int nvalid = min(3, kDownRowsPerPage - local);
    if (r >= row0 && r < row1)
      comp[component * kOwnerRows + r] = v0;
    if (nvalid > 1 && r + 1 >= row0 && r + 1 < row1)
      comp[component * kOwnerRows + r + 1] = v1;
    if (nvalid > 2 && r + 2 >= row0 && r + 2 < row1)
      comp[component * kOwnerRows + r + 2] = v2;
  }
  consumer_sync();
  const float w0 = R.w[t][0], w1 = R.w[t][1], w2 = R.w[t][2], w3 = R.w[t][3];
  const auto merge_row =
      [&](int r) -> float { // deterministic FP32 on rank-identical BF16 component values
    float routed = __fmul_rn(comp[r], w0);
    routed = __fadd_rn(routed, __fmul_rn(comp[kOwnerRows + r], w1));
    routed = __fadd_rn(routed, __fmul_rn(comp[2 * kOwnerRows + r], w2));
    routed = __fadd_rn(routed, __fmul_rn(comp[3 * kOwnerRows + r], w3));
    routed = round_bf16(routed); // ONE BF16 at r
    return __fadd_rn(
        routed, comp[kTopExperts * kOwnerRows + r]); // + v_s (rounded once by the pack = hidden)
  };
  uint16_t *hidden_page =
      reinterpret_cast<uint16_t *>(smem + kFoldOff); // 64 BF16 values = 128 B (32 packed pairs)
  // The hidden page aliases fold bank 0: RS emitter warp 11's last reads of it retire first.
  if (tid < kDownRowsPerPage)
    mbar_wait(rs_emit_bar_s, 0);
  // One row per thread: thread tid owns the BF16 byte range [2 tid, 2 tid + 2) of the page.
  if (tid < kDownRowsPerPage) {
    const int row = row0 + tid;
    const uint16_t hbits = f32_to_bf16_bits(merge_row(row)); // hidden = B(RN(r + v_s)): ONE BF16
    hidden_page[tid] = hbits;
    const float h = __uint_as_float(uint32_t(hbits) << 16);
    const float res = __uint_as_float(uint32_t(rw16) << 16);
    const size_t o = size_t(t) * kH + col0 + row;
    reinterpret_cast<uint16_t *>(a.hidden_states)[o] = hbits;
    reinterpret_cast<uint16_t *>(a.output)[o] =
        f32_to_bf16_bits(__fadd_rn(h, res)); // output = B(RN(hidden + residual_out))
  }
  consumer_sync(); // publish the compute-once hidden page to record assemblers
  const int ag0 = finalize_rec0(part), nrecs = finalize_nrec(part);
  static_assert((kWorld & (kWorld - 1)) == 0, "cyclic peer order requires a power-of-two world");
  const int remote = tid >> 4,
            rec_local = tid & 15; // one half-warp per peer, lanes 0..7 own disjoint data quads
  if (remote < kWorld - 1 && rec_local < nrecs) {
    const int peer = (a.rank + 1 + remote) & (kWorld - 1);
    uint32_t w[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int pair = 4 * rec_local + q;
      w[q] = lds_u32(smem_u32(smem + kFoldOff + pair * 4));
    }
    ag_quad_publish(a.peers[peer] + arena::moe_inbox2_off(epoch, a.rank, t, ag0), rec_local, w,
                    reinterpret_cast<const uint32_t *>(hidden_page), epoch);
  }
}

// ---- TAIL: every remote owner provides eight data quads plus an inline sign-map/full-epoch header
// --------------------------- Each live (owner, record) thread validates both pieces and restores
// all eight BF16 values exactly; the owners publish in cyclic order (o + 1 + wave) & 15, so the
// inverse order here tracks one publication wave per half-warp.
__device__ __forceinline__ void tail_token(const MoeArgsMx &a, uint8_t *arena, uint32_t epoch,
                                           int t, int part, int tid) {
  // residual_out row t is complete here: this CTA's stage_xq waited on token t's NORM stamp
  // (xq_bar) before TAIL began.
  const int rec0 = finalize_rec0(part), nrec = finalize_nrec(part);
  const uint8_t *ro = reinterpret_cast<const uint8_t *>(a.residual_out) + size_t(t) * kH * 2;
  const int peer_group = tid >> 4, rec_lane = tid & 15;
  const bool ok = peer_group < kWorld - 1 && rec_lane < nrec;
  const int remote = ok ? peer_group : 0;
  const int o = (a.rank - 1 - remote) & (kWorld - 1);
  const int rec = rec0 + (ok ? rec_lane : 0);
  const int local_row = 8 * (ok ? rec_lane : 0);
  const int c0 = part * kDownRowsPerPage + local_row; // owner-slice columns [c0, c0 + 8)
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
      // No back-off: the loop condition blocks on the re-issued reads (period = one round trip).
    }
    uint8_t *hs = reinterpret_cast<uint8_t *>(a.hidden_states) + size_t(t) * kH * 2;
    uint8_t *out = reinterpret_cast<uint8_t *>(a.output) + size_t(t) * kH * 2;
    const uint32_t last =
        (uint32_t(hi >> 32) & 0x7fffffffu) | (((uint32_t(header_lo) >> rec_lane) & 1u) << 31);
    const uint32_t w[4] = {uint32_t(lo), uint32_t(lo >> 32), uint32_t(hi), last};
    uint32_t ow[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      ow[q] = pack_bf16x2(__fadd_rn(bf16_lo(w[q]), bf16_lo(rw[q])),
                          __fadd_rn(bf16_hi(w[q]), bf16_hi(rw[q])));
    }
    *reinterpret_cast<uint4 *>(hs + off) = make_uint4(w[0], w[1], w[2], w[3]);
    *reinterpret_cast<uint4 *>(out + off) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
  }
}

// ---- ENTRY PREFETCH: pure L2 prefetch (no data is produced, consumed or ordered) ----------------
// Producer warp 10 lane 0 of the CTAs that carry no NORM / ROUTER work (cohort CTAs
// kRouterCtas + kQ .. kTokenDownCtas - 1, the shared and the idle CTAs: kPrefetchCtas = 48) issues
// cp.async.bulk.prefetch.L2 for this state's own bytes, so no NORM / ROUTER CTA's entry copies
// queue behind a prefetch on the same SM:
//   (1) at entry: a 1 / kPrefetchCtas byte share per CTA of the tagged router partial plane and the
//       NORM factors; on CTA kGrid - 1 also the routing bias row, the epoch / stamp words and the
//       two live counter lines; on the shared CTAs, after NORM CTA kQ - 1's tagged factor of this
//       epoch, their shared-expert GU pages beyond the first kRingSlots and their shared Down
//       pages;
//   (2) once kCntNorm shows all kQ NORM rows of this epoch (the NORM inputs have then been read):
//       a share of the routed activation records, of the xq rows + scales + a_s range and of the
//       inbox2 (all-gather) bank of this call's parity.
// Every consumer still reads only through its tagged / acquired / mbarrier path; a prefetch moves
// no data into shared memory, orders nothing and publishes nothing (the kCntNorm poll below is a
// read-only wait of a thread that only prefetches).
constexpr int kPrefetchCtaBase = kRouterCtas + kQ;      // 104: first CTA without NORM / ROUTER work
constexpr int kPrefetchCtas = kGrid - kPrefetchCtaBase; // 48
static_assert(kPrefetchCtaBase >= kQ && kPrefetchCtas > 0,
              "prefetch CTAs carry no NORM / ROUTER role");
__device__ __forceinline__ void prefetch_l2_share(const uint8_t *base, uint32_t bytes, int part) {
  const uint32_t chunk =
      ((bytes + uint32_t(kPrefetchCtas) - 1u) / uint32_t(kPrefetchCtas) + 15u) & ~15u;
  const uint32_t lo = uint32_t(part) * chunk;
  if (lo < bytes)
    prefetch_l2_bulk(base + lo, min(chunk, bytes - lo));
}
__device__ __forceinline__ void entry_prefetch(const MoeArgsMx &a, uint8_t *arena, int cta,
                                               const uint32_t *epoch_word) {
  static_assert(arena::kNormRs == arena::kRouterPart + size_t(kRouterSplits) * kQCap * kExperts * 8,
                "router partial plane and NORM factors are one contiguous prefetch range");
  constexpr uint32_t kHeadBytes =
      uint32_t(arena::kNormRs + size_t(kQCap) * arena::kNormRsStride - arena::kRouterPart);
  constexpr uint32_t kActRoutedBytes =
      uint32_t(size_t(kTopExperts) * kQCap * arena::kActRoutedStride);
  constexpr uint32_t kXqActBytes =
      uint32_t(arena::kAct + size_t(kQCap) * kSharedF * 2 - arena::kXq);
  constexpr uint32_t kInbox1Bank =
      uint32_t(arena::moe_inbox1_off(1u, 0, 0, 0, 0, 0) - arena::kMoeInbox1);
  constexpr uint32_t kInbox2Bank = uint32_t(arena::moe_inbox2_off(1u, 0, 0, 0) - arena::kMoeInbox2);
  static_assert(kHeadBytes % 16 == 0 && kActRoutedBytes % 16 == 0 && kXqActBytes % 16 == 0 &&
                    kInbox1Bank % 16 == 0 && kInbox2Bank % 16 == 0,
                "bulk prefetch ranges are 16-B multiples");
  if (cta < kPrefetchCtaBase)
    return;
  const int part = cta - kPrefetchCtaBase;
  prefetch_l2_share(arena + arena::kRouterPart, kHeadBytes, part);
  if (cta == kGrid - 1) {
    prefetch_l2_bulk(
        a.bias, uint32_t(kExperts * sizeof(float))); // ROUTE's bias row (an input of this call)
    prefetch_l2_bulk(arena + arena::kEpochMoe,
                     uint32_t(arena::kStamps + size_t(kMoeStampCount) * 4 - arena::kEpochMoe));
    prefetch_l2_bulk(arena + arena::kCounters + size_t(kCntNorm) * arena::kCounterLine,
                     uint32_t(arena::kCounterLine));
    prefetch_l2_bulk(arena + arena::kCounters + size_t(kCntGuShared) * arena::kCounterLine,
                     uint32_t(arena::kCounterLine));
  }
  const uint32_t epoch = epoch_get(epoch_word);
  // The shared-expert page prefetches wait for NORM CTA kQ - 1's tagged factor of this epoch
  // (timing only, value discarded), so the NORM rows and the router operands reach HBM first.
  if (cta >= kSharedCtaBase && cta < kSharedCtaBase + kSharedGuCtas) {
    (void)load_norm_factor(arena, kQ - 1, epoch);
    const int w = cta - kSharedCtaBase;
    const uint8_t *gbase =
        a.gu_pages + (size_t(kSharedSlot) * kGuTilesPerExpert + w * kSharedGuTilesPerCta) *
                         kGuPages * size_t(kGuPageBytes);
#pragma unroll 1
    for (int p = kRingSlots; p < kSharedGuTilesPerCta * kGuPages; ++p)
      prefetch_l2_bulk(gbase + size_t(p) * kGuPageBytes, kGuPageBytes);
    if (cta < kSharedCtaBase + kSharedDownCtas) {
      const uint8_t *dbase =
          a.down_pages +
          (size_t(kSharedSlot) * kDownPagesPerExpert + w * kDownPagesPerSlice) * kDownPageBytes;
#pragma unroll 1
      for (int p = 0; p < kSharedDownPages; ++p)
        prefetch_l2_bulk(dbase + size_t(p) * kDownPageBytes, kDownPageBytes);
    }
  }
  // Read-only progress poll with a 64 ns back-off (scheduling constant); no acquire is needed
  // because no data guarded by the counter is read.
  const Counter norm = Counter::at(arena, kCntNorm);
  while (!norm.reached(uint32_t(kQ) * epoch))
    __nanosleep(64);
  prefetch_l2_share(arena + arena::kActRouted, kActRoutedBytes, part);
  prefetch_l2_share(arena + arena::kXq, kXqActBytes, part);
  // The inbox1 (reduce-scatter) bank (1 576 960 B per parity) is not prefetched: its lines are
  // first touched by the peers' remote record stores during Down, and the prefetch would compete
  // with the HBM-bound GU stream. The inbox2 (all-gather) bank is 129 024 B per parity.
  prefetch_l2_share(arena + arena::moe_inbox2_off(epoch, 0, 0, 0), kInbox2Bank, part);
}

// Routed Down stream of sibling g (packer mode 5): ring item prod.item + k carries page
// down_spread_page(g, rank, k); the slot, the phase parity and the EMPTY / FULL edges follow the
// item index exactly as in routed_page_cycles (one page per item).
__device__ __forceinline__ void routed_down_spread(Producer &prod, const uint8_t *base, int g,
                                                   int rank) {
  static_assert(kRoutedDownPackMode == 5, "identity Down page order");
#pragma unroll 1
  for (int k = 0; k < kRoutedDownPages; ++k) {
    const uint32_t item = prod.item + uint32_t(k);
    const uint32_t slot = item % uint32_t(kRingSlots);
    mbar_wait(prod.ring.empty_s + slot * 8u, ((item / uint32_t(kRingSlots)) & 1u) ^ 1u);
    const uint32_t full = prod.ring.full_s + slot * 8u;
    mbar_arrive_expect_tx(full, kDownPageBytes);
    bulk_g2s_hint(prod.ring.ring_s + slot * kRingSlotBytes,
                  base + size_t(down_spread_page(g, rank, k)) * kDownPageBytes, kDownPageBytes,
                  full, prod.policy);
  }
  prod.item += uint32_t(kRoutedDownPages);
}

// ---- producer: the page sequence of CTA c (ONE issuing thread: warp 8 lane 0) -------------------
// ROUTER CTAs: the raw ROUTER input K-slices and the two single-use router-prefix pages were issued
// at kernel entry (moe_persistent). Routed CTAs: after the token's NORM stamp and sel_bar, 40 GU
// pages of the selected expert (packer mode 7, routed_page_cycles; the token's xq row and raw
// scales follow the first page) and 28 Down pages (packer mode 5 in down_spread_page order,
// routed_down_spread). Shared CTAs 128..147: 8 GU pages, then (CTAs 128..143) the 7 shared Down
// pages (no routing dependency). GU starts at item 0 and Down at item 40, so both stages begin on
// slot 0. Every ring page copy carries the ring's L2::evict_first policy.
//
// routed_page_cycles streams one routed GU slab. xq_*: the token's xq row and raw scale bytes,
// bulk-copied under xq_bar right after the first page of the stream, so these L2 reads are issued
// after the route rather than during it and still land ahead of the first GU page from HBM. The
// issuing thread acquired the NORM stamp and executed the fence.proxy.async.global /
// fence.proxy.async pair before its sel_bar wait. Soft start (scheduling constants): the first
// kSoftStartItems items are issued at once and the rest of the first ring cycle only after a fixed
// kSoftStartPauseNs pause, which spreads the first-cycle burst of all routed CTAs.
constexpr int kSoftStartItems = 3;          // routed GU items issued at sel_bar before the pause
constexpr unsigned kSoftStartPauseNs = 400; // fixed pause before the rest of the first ring cycle
static_assert(kSoftStartItems < kRingSlots, "the pause splits the first ring cycle");
template <int Pages, uint32_t PageBytes>
__device__ __forceinline__ void routed_page_cycles(Producer &prod, const uint8_t *base, int group,
                                                   uint32_t xq_bar_s, uint32_t xq_dst_s,
                                                   const uint8_t *xq_src, uint32_t xs_dst_s,
                                                   const uint8_t *xs_src) {
  static_assert(kRoutedGuPackMode == 7,
                "the 4 q + group addressing below inverts packer mode 7 (routed GU)");
  // Logical page q of this group sits at physical page 4 q + group (single pages of the four slabs
  // interleave, so the four sibling CTAs of a selection stream one dense window); ring item i =
  // prod.item + q -> slot i % kRingSlots, EMPTY / FULL parity (i / kRingSlots) & 1.
  const uint8_t *cursor = base + size_t(group) * PageBytes;
#pragma unroll 1
  for (int q = 0; q < Pages; ++q) {
    const uint32_t item = prod.item + uint32_t(q);
    const uint32_t slot = item % uint32_t(kRingSlots);
    mbar_wait(prod.ring.empty_s + slot * 8u, ((item / uint32_t(kRingSlots)) & 1u) ^ 1u);
    const uint32_t full = prod.ring.full_s + slot * 8u;
    mbar_arrive_expect_tx(full, PageBytes);
    bulk_g2s_hint(prod.ring.ring_s + slot * kRingSlotBytes, cursor, PageBytes, full, prod.policy);
    if (q == 0) {
      mbar_arrive_expect_tx(xq_bar_s, kH + kG);
      bulk_g2s(xq_dst_s, xq_src, kH, xq_bar_s);
      bulk_g2s(xs_dst_s, xs_src, kG, xq_bar_s);
    }
    // Soft start (timing only): see kSoftStartItems / kSoftStartPauseNs.
    if (q == kSoftStartItems - 1)
      __nanosleep(kSoftStartPauseNs);
    cursor += size_t(4) * PageBytes;
  }
  prod.item += Pages;
}

// The page sequence of CTA cta (see the section comment above).
__device__ __forceinline__ void producer_main(Producer &prod, const MoeArgsMx &a, int cta,
                                              uint8_t *smem, uint32_t sel_bar_s, uint32_t xq_bar_s,
                                              uint32_t rweight_bar_s, uint8_t *arena,
                                              const uint32_t *epoch_word) {
  const int rjob = router_job(cta);
  if (rjob >= 0) {
    static_assert(kRingSlots >= 2, "single-use router prefix occupies two slots");
    // The two router pages (ring slots 0 / 1, rweight_bar) and the raw attn_out / residual_in /
    // gamma K-slices (ract_bar) were bulk-staged by this thread at kernel entry, before the entry
    // __syncthreads (moe_persistent); only the grid-dependency wait remains before the first arena
    // readiness poll.
    (void)rweight_bar_s;
    asm volatile("griddepcontrol.wait;" ::: "memory");
  }
  if (cta < kTokenDownCtas) {
    const int t = cta / kCtasPerToken, Y = cta % kCtasPerToken;
    const uint32_t epoch = epoch_get(epoch_word);
    wait_norm_token(arena, t, epoch); // xq row t + scales published (st.release) by NORM CTA t
    fence_proxy_async_global();
    fence_proxy_async(); // issuing side: relocated xq destination is disjoint from all live folds
    // The xq row / scale copies are issued inside routed_page_cycles, right after GU page 0.
    const Route &R = *reinterpret_cast<const Route *>(smem + kRouteOff);
    mbar_wait(sel_bar_s, 0); // this CTA's selection is known
    // Tagged-route publication and the score barrier precede sel_bar, so every prefix reader is
    // retired before GU overwrites slots.
    const int expert = R.ids[t][gu_selection(cta)];
    const uint8_t *gbase = a.gu_pages + size_t(expert) * kGuExpertBytes;
    const int slab = gu_slab(cta);
    // Packer mode kRoutedGuPackMode (7) interleaves single pages of the four slabs;
    // routed_page_cycles inverts it, so each GU CTA consumes its slab's tiles / K-pages in logical
    // order. The Down pages follow routed_down_spread (packer mode 5).
    static_assert(kGuSlabTiles * kGuPages == 40, "GU starts at item zero and ends at slot zero");
    routed_page_cycles<kGuSlabTiles * kGuPages, kGuPageBytes>(
        prod, gbase, slab, xq_bar_s, smem_u32(smem + kRoutedXOff),
        arena + arena::kXq + size_t(t) * kH, smem_u32(smem + kXsRawOff),
        arena + arena::kXqScales + size_t(t) * kG);
    const int sibling = Y & 3;
    const uint8_t *dbase = a.down_pages + size_t(expert) * kDownExpertBytes;
    routed_down_spread(prod, dbase, sibling, a.rank);
  } else if (cta < kSharedCtaBase + kSharedGuCtas) {
    // Shared-expert pages are route-independent, but none can be consumed before the predecessor
    // grid and the token NORM complete. Park the sole issuer on the grid dependency so its
    // 2,365,440-byte primer does not contend with the predecessor's tail.
    asm volatile("griddepcontrol.wait;" ::: "memory");
    // Timing-only gate (no data consumed): the route-independent shared primer first waits for this
    // CTA's epoch publication (published unconditionally by the service thread) and then until NORM
    // CTA kQ - 1 published this epoch's tagged factor record (unconditional every call,
    // epoch-scoped, the same target on every rank), so the NORM rows and the router operands are
    // not queued behind the primer in HBM; the shared pages are consumed only after kCntNorm. The
    // factor value is discarded.
    (void)load_norm_factor(arena, kQ - 1, epoch_get(epoch_word));
    const int w = cta - kSharedCtaBase;
    const uint8_t *gbase =
        a.gu_pages + (size_t(kSharedSlot) * kGuTilesPerExpert + w * kSharedGuTilesPerCta) *
                         kGuPages * size_t(kGuPageBytes);
#pragma unroll 1
    for (int p = 0; p < kSharedGuTilesPerCta * kGuPages; ++p)
      prod.page(gbase + size_t(p) * kGuPageBytes, kGuPageBytes);
    if (cta < kSharedCtaBase + kSharedDownCtas) {
      const uint8_t *dbase =
          a.down_pages +
          (size_t(kSharedSlot) * kDownPagesPerExpert + w * kDownPagesPerSlice) * kDownPageBytes;
#pragma unroll 1
      for (int p = 0; p < kSharedDownPages; ++p)
        prod.page(dbase + size_t(p) * kDownPageBytes, kDownPageBytes);
    }
  }
}

} // namespace moe
} // namespace m3
