// MoE-MXFP8 persistent mega-kernel OP bodies (Qmx quantizer rule; 16
// ranks, TP16 over F = contiguous 320-wide slices of every routed expert and of the shared expert;
// MXFP8 W8A8 QMMA pages; FP32 record reduce-scatter -> owner combine -> BF16 record all-gather).
// Draft form Q = 1: one token per call.
//
// CTA roles (kGrid = 152 CTAs x 384 threads; warps 0..7 consumers, 8..11 producers; the issuing
// producer thread is tid 256):
//   NORM    CTA t < kQ (CTA 0)         z = RN(attn_out + residual), residual_out = B(z), n =
//   B(Norm(z)) -> arena kNormBf (router
//                                      operand) and xq = Qmx(n) -> arena kXq / kXqScales (the ONE
//                                      expert operand, routed and shared)
//   ROUTER  CTAs 36..131 (96 jobs)     job = 4 experts x the complete K: BF16 HMMA, FP32 logit -> p
//   records kRouterPart[e] {sigmoid(logit), epoch} ROUTE   token CTAs 0..15 and all router
//   CTAs 36..131 form their own FP32 route; CTA 0 alone writes route_ids GU      workers local < 20
//   routed: twenty workers per selection, two tiles / 16 channels; FP32 fold,
//                                      ONE BF16 at gate / up, FP32 a -> disjoint kActRouted ranges
//                                      (NO BF16, no route weight)
//           CTAs 16..35 (shared)       2 tiles = 16 channels of the shared expert for all kQ
//           tokens; ONE BF16 at a_s -> kAct
//   DOWN    expert worker (selection,d) Qmx32(a) of one FP32 row; 4 consecutive global pages; FP32
//   partial over the 10 local
//                                      groups -> 22 FP32 records per (cp, slot) to owner Y
//           CTAs 16..31 (shared)       Qmx(a_s); 7 pages of slice Y = cta - 16 for all kQ tokens ->
//           slot-4 records to owner Y
//   OWNER   CTA 16 t + 9 + part        part = cp (7 parts x 64 rows): 16-source FP32 tree per
//   component, ONE BF16 per component,
//                                      r = B(sum_k w_k v_k), hidden = B(r + v_s), output = B(hidden
//                                      + residual_out); 11 records to each of the 15 peers' inbox2
//   TAIL    CTA 16 t + 2 + part        the 15 remote owners' 11 records of page cp = part ->
//   hidden_states / output columns idle    CTAs 132..151              exit after the per-CTA epoch
//   increment
//
// Producer page sequence (one issuing thread, CTA-local 4-slot ring; weights are static, routed
// pages wait on the Route):
//   router CTA: 2 router pages (K halves of its four rows; private BF16 n); all token/router
//   workers select one expert, local<20 stream 8 GU pages, then every worker streams four Down
//   pages; token CTAs use the same sequence without the two router pages; shared CTA: 8 GU pages
//   (tiles 2 w, 2 w + 1 of slot 384), then (Y < 16) 7 Down pages of slot 384.
//
// Counters (arena, monotonic, target = arrivals x epoch): kCntNorm / kCntNormBf (kQ),
// kCntRouterLanded (96, scheduling only), kCntGuTok0 + selection (20 GU-issued arrivals, scheduling
// only), kCntGuShared (20). Records are 16 B epoch-tagged st/ld.relaxed.sys.b128 (m3_abi.h).
// Two-deep parity banks (epoch & 1): a rank reaches epoch e+2 only after completing e+1, which
// needs every other rank's epoch-(e+1) records, which those ranks publish only after finishing
// epoch e (stream order) -> the parity-(e & 1) slots are never overwritten before their epoch-e
// readers are done (two-deep parity reuse; the argument is token-count free).
#pragma once

#include "m3_mma.cuh"
#include "m3_quant.cuh"

#include "m3_sync.cuh"
namespace m3 {
namespace moe {

// ---- CTA role map
// -----------------------------------------------------------------------------------------------
constexpr int kCtasPerToken = kWorld; // 16: one 448-column output slice per destination owner
constexpr int kTokenCtas = kQ * kCtasPerToken; // 16: ROUTE + routed Down + OWNER / TAIL
constexpr int kRoutedGuCtasPerExpert = 20;     // 80 streams: two GU tiles / 16 channels per worker
constexpr int kRoutedGuCtasPerToken = kTopExperts * kRoutedGuCtasPerExpert; // 80 streaming workers
constexpr int kExpertWorkersPerSelection = kDownPagesPerExpert / 4; // 28 workers x 4 pages = 112
constexpr int kExpertWorkerCtas =
    kTopExperts * kExpertWorkersPerSelection; // 112 routed Down workers
constexpr int kMaxRoutedGuTiles = kGuTilesPerExpert / kRoutedGuCtasPerExpert; // 2
constexpr int kSharedGuTiles = 1;          // one shared GU tile / 8 channels per worker
constexpr int kSharedCtaBase = kTokenCtas; // primary workers 16..35
constexpr int kSharedPrimaryCtas = 20;
constexpr int kSharedExtraCtas = 20; // finalizer/idle CTAs 132..151
constexpr int kSharedGuCtas = kSharedPrimaryCtas + kSharedExtraCtas;
constexpr int kSharedDownCtas = kWorld;                             // 16 (one output slice each)
constexpr int kRouterCtaBase = kSharedCtaBase + kSharedPrimaryCtas; // 36
constexpr int kRouterCtaEnd = kRouterCtaBase + kRouterCtas;         // 132
constexpr int kOwnerCtaBase = kRouterCtaEnd;                        // 132..138
constexpr int kTailCtaBase = kOwnerCtaBase + kDownPagesPerSlice;    // 139..145
constexpr int kExtraSharedCtaBase = kOwnerCtaBase; // 132..151 also stream shared GU
constexpr int kExitCtaBase = kGrid;                // all 152 CTAs do useful work
static_assert(kExtraSharedCtaBase + kSharedExtraCtas == kGrid,
              "extra shared workers fill the grid");
static_assert(kTokenCtas + kRouterCtas == kExpertWorkerCtas,
              "token plus router CTAs form 112 expert workers");
static_assert(kSharedDownCtas <= kSharedGuCtas,
              "shared Down CTAs are a prefix of the shared GU CTAs");
constexpr int kFinalizeParts =
    kDownPagesPerSlice; // 7 OWNER / TAIL parts per token (one 64-row page each)
__host__ __device__ constexpr bool is_norm_cta(int cta) { return cta < kQ; }
__host__ __device__ constexpr bool is_token_cta(int cta) { return cta < kTokenCtas; }
__host__ __device__ constexpr bool is_shared_gu_cta(int cta) {
  return (cta >= kSharedCtaBase && cta < kSharedCtaBase + kSharedPrimaryCtas) ||
         (cta >= kExtraSharedCtaBase && cta < kExtraSharedCtaBase + kSharedExtraCtas);
}
__host__ __device__ constexpr int shared_gu_role(int cta) {
  return cta < kExtraSharedCtaBase ? cta - kSharedCtaBase
                                   : kSharedPrimaryCtas + cta - kExtraSharedCtaBase;
}
__host__ __device__ constexpr bool is_shared_down_cta(int cta) {
  return cta >= kSharedCtaBase && cta < kSharedCtaBase + kSharedDownCtas;
}
__host__ __device__ constexpr bool is_expert_worker_cta(int cta) {
  return is_token_cta(cta) || (cta >= kRouterCtaBase && cta < kRouterCtaEnd);
}
__host__ __device__ constexpr int router_job(int cta) {
  return (cta >= kRouterCtaBase && cta < kRouterCtaEnd) ? cta - kRouterCtaBase : -1;
}
// the 16 token CTAs take the Down-only tasks (locals 20..27) of
// selections 0 and 1; the 96 router CTAs take every other task (the 80 routed GU tasks + the
// Down-only tasks of selections 2 and 3). Every routed GU worker is therefore a router CTA that
// holds the complete private BF16 n row and forms its own Qmx(n) operand (stage_xq_private); the
// public NORM CTA 0 is a Down-only worker (no routed GU stream waits behind the NORM). A bijection
// of the 112 tasks (each selection keeps exactly 20 GU publishers and 28 Down workers; only WHICH
// CTA runs a task changes).
constexpr int kDownOnlyPerSelection = kExpertWorkersPerSelection - kRoutedGuCtasPerExpert; // 8
__host__ __device__ constexpr int route_task(int cta) {
  return is_token_cta(cta) ? (cta / kDownOnlyPerSelection) * kExpertWorkersPerSelection +
                                 kRoutedGuCtasPerExpert + cta % kDownOnlyPerSelection
                           : ((cta - kRouterCtaBase) < 2 * kRoutedGuCtasPerExpert
                                  ? ((cta - kRouterCtaBase) / kRoutedGuCtasPerExpert) *
                                            kExpertWorkersPerSelection +
                                        (cta - kRouterCtaBase) % kRoutedGuCtasPerExpert
                                  : 2 * kExpertWorkersPerSelection + (cta - kRouterCtaBase) -
                                        2 * kRoutedGuCtasPerExpert);
}
__host__ __device__ constexpr int expert_selection(int cta) {
  return route_task(cta) / kExpertWorkersPerSelection;
}
__host__ __device__ constexpr int expert_local(int cta) {
  return route_task(cta) % kExpertWorkersPerSelection;
}
__host__ __device__ constexpr bool is_routed_gu_cta(int cta) {
  return is_expert_worker_cta(cta) && expert_local(cta) < kRoutedGuCtasPerExpert;
}
__host__ __device__ constexpr int gu_token(int) { return 0; }
__host__ __device__ constexpr int gu_selection(int cta) { return expert_selection(cta); }
__host__ __device__ constexpr int gu_first_tile(int cta) {
  return expert_local(cta) * kMaxRoutedGuTiles;
}
__host__ __device__ constexpr int gu_tile_count(int) { return kMaxRoutedGuTiles; }
__host__ __device__ constexpr int down_first_page(int cta) { return expert_local(cta) * 4; }
// the
// setup packer stores logical GU page 8 l + p (worker l's p-th GU page, tiles 2 l, 2 l + 1) at
// position p * 20 + l and logical Down page 4 l + p (worker l's p-th Down page) at position p * 28
// + l, so the concurrent p-th pages of an expert's workers are adjacent in memory (lossless page
// permutation).
constexpr int kGuPagesPerWorker = kMaxRoutedGuTiles * kGuPages; // 8
constexpr int kDownPagesPerWorker = 4;
__host__ __device__ constexpr uint32_t gu_page_pos(int l, int p) {
  return uint32_t(p * kRoutedGuCtasPerExpert + l);
}
__host__ __device__ constexpr uint32_t down_page_pos(int l, int p) {
  return uint32_t(p * kExpertWorkersPerSelection + l);
}
static_assert(
    kGuPagesPerWorker * kRoutedGuCtasPerExpert == kGuPagesPerExpert &&
        kDownPagesPerWorker * kExpertWorkersPerSelection == kDownPagesPerExpert,
    "the routed page permutations are bijections of the 160 GU / 112 Down pages of a slot");
static_assert(kRoutedGuCtasPerExpert * kMaxRoutedGuTiles == kGuTilesPerExpert,
              "GU tiles covered exactly once");
// TOKEN-DOWN checks (compile time, every CTA): route_task is a bijection onto [0, 112); every
// routed GU worker is a router CTA; the public NORM CTA is a Down-only worker.
__host__ __device__ constexpr bool token_down_map_ok() {
  bool seen[kExpertWorkerCtas] = {};
  for (int c = 0; c < kGrid; ++c) {
    if (!is_expert_worker_cta(c))
      continue;
    const int task = route_task(c);
    if (task < 0 || task >= kExpertWorkerCtas || seen[task])
      return false;
    seen[task] = true;
    if (is_routed_gu_cta(c) && router_job(c) < 0)
      return false;
  }
  for (int i = 0; i < kExpertWorkerCtas; ++i)
    if (!seen[i])
      return false;
  return !is_routed_gu_cta(0) && is_norm_cta(0);
}
static_assert(kTokenCtas == 2 * kDownOnlyPerSelection && token_down_map_ok(),
              "TOKEN-DOWN: a permutation of the 112 tasks; every routed GU worker is a router CTA; "
              "the NORM CTA is Down-only");
static_assert(kExpertWorkersPerSelection * 4 == kDownPagesPerExpert,
              "Down pages covered exactly once");
static_assert(kSharedGuCtas * kSharedGuTiles == kGuTilesPerExpert,
              "shared GU tiles covered exactly once");
__host__ __device__ constexpr int owner_part(int cta) {
  return (cta >= kOwnerCtaBase && cta < kOwnerCtaBase + kFinalizeParts) ? cta - kOwnerCtaBase : -1;
}
__host__ __device__ constexpr int tail_part(int cta) {
  return (cta >= kTailCtaBase && cta < kTailCtaBase + kFinalizeParts) ? cta - kTailCtaBase : -1;
}
__host__ __device__ constexpr int finalize_rec0(int part) {
  return part * kAgRecStride;
} // 256-B part blocks

// ---- dynamic shared-memory layout (bytes from the dynamic smem base; ring at the top; NO region
// is aliased by two roles
//      of one CTA except the NORM input rows / router rows inside the xq region, see below)
//      ----------------------------------
constexpr uint32_t kXqOff = 0;          // e4m3 xq rows [kQCap][kXqStride] (shared GU B operand)
constexpr uint32_t kXqStride = kH + 16; // 7184: bank-spread row stride (16-B aligned)
// for kQ = 1 the xq region only has to hold its largest occupant, the three NORM input rows
// (attn_out / residual / gamma = 3 x 14336 B; the shared GU xq row 0 [0, 7184) and the router n row
// [0, 14336) sit inside them), so the scale table starts at 43008 instead of after kQCap padded xq
// rows: 14464 B move from scratch to the fifth ring slot.
constexpr uint32_t kXqScaleOff =
    kXqOff + uint32_t(3 * kH * 2); // 43008: u16 xq scales as exact BF16 bits:
                                   //   shared [kG][kQCap]; routed [kG] (one token)
constexpr uint32_t kFoldOff =
    kXqScaleOff + uint32_t(kG) * kQCap * 2; // 61056: f32 split-K fold banks
constexpr uint32_t kFoldBytes = 16384;
constexpr uint32_t kRouteOff = kFoldOff + kFoldBytes; // 77440: Route (persists ROUTE .. OWNER)
constexpr uint32_t kRouteBytes = 512;
constexpr uint32_t kRedOff =
    kRouteOff + kRouteBytes; // 77952: f32 [96] NORM warp partials, rs at [64]
constexpr uint32_t kXsRawOff =
    kRedOff + 384; // 78336: u8 [kQCap][kG] raw xq scale bytes (bulk-staged)
// the per-call FP32 routing row [384] lands by ONE entry bulk copy (producer thread, own
// entry mbarrier) in the Q = 1-unused tail of the raw-scale region; the only other occupant of
// [kXsRawOff, +kQCap kG) is the kQ kG = 224-byte raw xq scale copy (disjoint).
constexpr uint32_t kBiasOff =
    kXsRawOff + 256; // 78592: f32 [384] (async-proxy written once per call)
static_assert(kQ * kG <= 256 && kBiasOff + kExperts * 4 <= kXsRawOff + uint32_t(kQCap) * kG &&
                  (kBiasOff & 15) == 0 && (kExperts * 4) % 16 == 0,
              "the routing row fits the unused raw-scale tail, 16-B aligned, disjoint from the raw "
              "xq scales");
constexpr uint32_t kRouteWorkOff =
    kXsRawOff + uint32_t(kQCap) * kG; // 80128: f32 p[384] + u32 key[384] (ROUTE scratch)
constexpr uint32_t kRouteKeyOff = kRouteWorkOff + kExperts * 4; // 81664
constexpr uint32_t kDownActOff =
    kRouteKeyOff + kExperts * 4; // 83200: e4m3 Qmx rows [kQCap][336] (Down B operand):
                                 //   routed [4 sel][336] (one token); shared [kQCap tok][336]
constexpr uint32_t kDownAScaleOff =
    kDownActOff +
    uint32_t(kQCap) * kMoeActQRowStride; // 85888: u16 act scales as BF16 bits:
                                         //   routed [4 sel][10]; shared [10 group][kQCap tok]
constexpr uint32_t kOwnerSumOff =
    kDownAScaleOff + 256; // 86144: f32 [5 component][64 rows] OWNER part sums
constexpr uint32_t kRoutedXqOff = kOwnerSumOff + uint32_t(kTokSlots) * kDownRowsPerPage *
                                                     4; // 87424: e4m3 [kH] this token's xq row
constexpr uint32_t kScratchBytes = 80256;               // ring base (128-B aligned)
static_assert(kQ == 1 && uint32_t(kQ) * kXqStride <= kXqScaleOff && (kScratchBytes & 127u) == 0u,
              "the live xq rows fit below the scale table; ring base 128-B aligned");
static_assert(kRoutedXqOff + kH <= kScratchBytes, "op scratch fits below the ring");
static_assert((kXqStride & 15) == 0 && (kXsRawOff & 15) == 0 && (kDownActOff & 15) == 0 &&
                  (kRoutedXqOff & 15) == 0 && (kMoeActQRowStride & 15) == 0 &&
                  (uint32_t(kQCap) * kG) % 16 == 0 && (kH % 16) == 0,
              "bulk-copy destinations and staged rows are 16-B aligned");
// NORM CTAs stage their three BF16 input rows inside the xq region (never staged there: NORM CTAs
// are token CTAs whose own xq row lands at kRoutedXqOff, disjoint from these rows -> no WAR edge
// between the NORM reads and the producer's xq copy).
constexpr uint32_t kNormXOff = kXqOff; // bf16 attn_out row (14336 B)
constexpr uint32_t kNormResOff =
    kNormXOff + uint32_t(kH) * 2; // bf16 residual row, rewritten in place as residual_out
constexpr uint32_t kNormGammaOff = kNormResOff + uint32_t(kH) * 2; // bf16 norm weight
static_assert(kNormGammaOff + uint32_t(kH) * 2 <= kXqScaleOff,
              "NORM rows fit inside the xq region");
// ROUTER CTAs stage their private BF16 n split inside the xq region and are disjoint from both
// shared-GU sets.
constexpr int kRouterK = kRouterPageK * 2;               // 1792 K per job (2 pages)
constexpr uint32_t kRouterActStride = kRouterK * 2 + 16; // 3600 (bank-spread)
static_assert(uint32_t(kQCap) * kRouterActStride <= kXqScaleOff,
              "router staging fits inside the xq region");
static_assert(kRouterCtaBase >= kSharedCtaBase + kSharedPrimaryCtas &&
                  kRouterCtaEnd <= kExtraSharedCtaBase,
              "router CTAs are disjoint from shared workers");
constexpr uint32_t kRingOff = kScratchBytes;
constexpr uint32_t kDynamicSmemBytes = kRingOff + kRingBytes; // 212992
static_assert((kRingOff & 127u) == 0u && kDynamicSmemBytes <= 232448,
              "dynamic smem fits sm_100/103");
// fold banks: GU shared f32 [8 warp][kQCap tok][32 rows] (8192), GU routed f32 [8 warp][160 rows]
// (5120), Down routed 2 banks x f32 [4 batch][8 warp][16 rows] (4096), Down shared f32 [8
// warp][kQCap tok][16 rows] (4096)
constexpr int kDownFoldFloats = kConsumerWarps * 16; // one routed Down page: [8 warp][16 rows]
constexpr int kDownBatch = kTopExperts; // 4 pages per fold barrier = one cp across the selections
constexpr uint32_t kDownFoldBankBytes = kDownBatch * kDownFoldFloats * 4;                // 2048
constexpr uint32_t kSharedDownFoldBankBytes = uint32_t(kConsumerWarps) * kQCap * 16 * 4; // 4096
static_assert(2 * kDownFoldBankBytes <= kFoldBytes, "two routed Down fold banks fit");
static_assert(uint32_t(kConsumerWarps) * kQCap * kSharedGuTiles * 16 * 4 <= kFoldBytes,
              "shared GU fold fits");
static_assert(uint32_t(kConsumerWarps) * kMaxRoutedGuTiles * 16 * 4 <= kFoldBytes,
              "routed GU fold fits");
static_assert(2 * kSharedDownFoldBankBytes <= kFoldBytes, "two shared Down fold banks fit");

// ---- page ring (4 slots; full: one issuing-thread arrival + tx bytes; empty: one counted arrival
// per consumer warp) ----
struct Ring {
  uint32_t ring_s;  // shared address of slot 0
  uint32_t full_s;  // full[0]  (full[s] = full_s + 8 s)
  uint32_t empty_s; // empty[0]
};
__device__ __forceinline__ void
ring_mbar_wait(uint32_t bar, uint32_t parity) { // acquire-qualified parity wait + suspend hint
  asm volatile("{\n\t.reg .pred P1;\n\tRING_WAIT_%=:\n\t"
               "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1, 128;\n\t"
               "@!P1 bra RING_WAIT_%=;\n\t}" ::"r"(bar),
               "r"(parity)
               : "memory");
}
// RING-EARLY variant: lane 0 initialises slots 0 and 1 (the issuer's two pre-entry router pages),
// lanes 2..kRingSlots-1 their own slot, lane 1 none; every initialiser fences its own inits. Same
// barriers, same counts as ring_init_barriers.
__device__ __forceinline__ void ring_init_barriers_early(uint64_t *bars) {
  const int lane = int(threadIdx.x) - kConsumerThreads;
  if (lane == 0 || (lane >= 2 && lane < kRingSlots)) {
    mbar_init(smem_u32(bars + lane), 1);
    mbar_init(smem_u32(bars + kRingSlots + lane), kConsumerWarps);
    if (lane == 0) {
      mbar_init(smem_u32(bars + 1), 1);
      mbar_init(smem_u32(bars + kRingSlots + 1), kConsumerWarps);
    }
    mbar_fence_init();
  }
}
__device__ __forceinline__ Ring make_ring(uint8_t *smem, uint64_t *bars) {
  return Ring{smem_u32(smem + kRingOff), smem_u32(bars), smem_u32(bars + kRingSlots)};
}
struct RingConsumer {
  Ring ring;
  uint32_t item;
  __device__ __forceinline__ uint32_t acquire() const {
    const uint32_t slot = item % kRingSlots;
    ring_mbar_wait(ring.full_s + slot * 8, (item / kRingSlots) & 1u);
    return ring.ring_s + slot * kRingSlotBytes;
  }
  // FULL wait of item + k without advancing (a consumer holding two consecutive pages; released in
  // order afterwards).
  __device__ __forceinline__ uint32_t acquire_at(uint32_t k) const {
    const uint32_t it = item + k, slot = it % kRingSlots;
    ring_mbar_wait(ring.full_s + slot * 8, (it / kRingSlots) & 1u);
    return ring.ring_s + slot * kRingSlotBytes;
  }
  // Each warp orders its lanes' final LDS of the slot, then lane 0 retires the warp with one
  // arrival.
  __device__ __forceinline__ void release(int lane) {
    const uint32_t slot = item % kRingSlots;
    __syncwarp();
    if (lane == 0)
      mbar_arrive(ring.empty_s + slot * 8);
    ++item;
  }
};
struct RingProducer { // executed by ONE thread (producer warp 8 lane 0 = tid kConsumerThreads)
  Ring ring;
  uint32_t item;
  uint64_t policy;
  __device__ __forceinline__ void page(const void *src, uint32_t bytes) {
    const uint32_t slot = item % kRingSlots;
    ring_mbar_wait(ring.empty_s + slot * 8, ((item / kRingSlots) & 1u) ^ 1u); // first round passes
    const uint32_t full = ring.full_s + slot * 8;
    mbar_arrive_expect_tx(full, bytes);
    bulk_g2s_hint(ring.ring_s + slot * kRingSlotBytes, src, bytes, full, policy);
    ++item;
  }
};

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
// two raw UE8M0 bytes -> the two exact FP32 powers of two (lo byte -> lo, hi byte ->
// hi): the identical values
// __uint_as_float(ue8m0_pair_to_bf16x2(v) << 16) / (& 0xffff0000) gave, formed by volatile PTX so
// the conversion stays at its program position (the routed Down A-hoist, before the activation
// poll) instead of after the staging barrier.
__device__ __forceinline__ void ue8m0_pair_to_f32x2(uint32_t v, float &lo, float &hi) {
  uint32_t l, h;
  const uint32_t w = ue8m0_pair_to_bf16x2(v); // the existing exact conversion (volatile)
  asm volatile("shl.b32 %0, %2, 16;\n\tand.b32 %1, %2, 0xffff0000;"
               : "=&r"(l), "=&r"(h)
               : "r"(w)); // early-clobber: %0 is written before %2 is last read
  lo = __uint_as_float(l);
  hi = __uint_as_float(h);
}

// Tight-backoff counter poll (relaxed load, monotonic comparison, acquire fence) for the inter-OP
// boundaries.
__device__ __forceinline__ void counter_spin8(uint8_t *arena, int id, uint32_t target) {
  const Counter c = Counter::at(arena, id);
  while (!c.reached(target)) {
  } // paced by its own load

  fence_acquire_gpu();
}
// token t's Qmx(n) row + scales are published (epoch-equality poll of the xq stamp +
// acquire fence).
__device__ __forceinline__ void wait_xq_token(uint8_t *arena, int t, uint32_t epoch) {
  const Stamp ready = Stamp::at(arena, xq_token_stamp(t));
  while (!ready.ready(epoch))
    __nanosleep(8);
  fence_acquire_gpu();
}
// GU-FIRST scheduling edge (covers NO data; nothing is read because of it): each of the 20 routed
// GU producers of selection s adds one relaxed arrival on line kCntGuTok0 + s right after issuing
// its last GU page; the Down-only producers of s issue their four Down pages only after all 20 did
// (target 20 x epoch), so the 2.7 MB of Down-only pages queue behind the routed GU stream.
__device__ __forceinline__ void gu_issued_arrive(uint8_t *arena, int s) {
  red_relaxed_gpu_add(Counter::at(arena, kCntGuTok0 + s).word, 1u);
}
__device__ __forceinline__ void gu_issued_wait(uint8_t *arena, int s, uint32_t epoch) {
  const Counter issued = Counter::at(arena, kCntGuTok0 + s);
  while (!issued.reached(uint32_t(kRoutedGuCtasPerExpert) * epoch)) {
  } // paced by its own load
}

// The routing result of one call (identical on every CTA of the token cohort and on every rank).
struct Route {
  int ids[kQCap][kTopExperts]; // selection order (descending biased score; exact ties -> lower id)
  float w[kQCap][kTopExperts]; // RN(RN(p / norm) x 2) FP32; read ONLY by OWNER
};
static_assert(sizeof(Route) <= kRouteBytes, "route fits");

// Split-K fold buffer with the kQCap token stride: f32 [8 warps][kQCap tok][rows_per_cta]. The
// m16n8 D tile always carries 8 token columns (t2, t2 + 1 for t2 = 0, 2, 4, 6); readers consume tok
// < kQ only.
__device__ __forceinline__ void store_partial8(float *buf, int rows_per_cta, int warp, int tile,
                                               int lane, const float (&run)[4]) {
  const int g8 = lane >> 2, t2 = (lane & 3) * 2;
  float *w = buf + size_t(warp) * kQCap * rows_per_cta;
  w[(t2)*rows_per_cta + tile * 16 + g8] = run[0];
  w[(t2 + 1) * rows_per_cta + tile * 16 + g8] = run[1];
  w[(t2)*rows_per_cta + tile * 16 + g8 + 8] = run[2];
  w[(t2 + 1) * rows_per_cta + tile * 16 + g8 + 8] = run[3];
}

// One MXFP8 QMMA step of this lane: run += D(A) . D(B) over one 32-group with the two exact
// power-of-two scales (zero-C m16n8k32 e4m3 MMA, then fmaf(d, sa * sb, run); sa * sb is exact). N =
// 8 form: all four D elements are live.
__device__ __forceinline__ void mx_accumulate(const uint4 &a, uint32_t sw_bf16x2, uint32_t b0,
                                              uint32_t b1, uint32_t sb_bf16x2, float (&run)[4]) {
  float d[4];
  qmma_zero(d, a, b0, b1);
  const float sa_lo = __uint_as_float(sw_bf16x2 << 16),
              sa_hi = __uint_as_float(sw_bf16x2 & 0xffff0000u);
  const float sb_lo = __uint_as_float(sb_bf16x2 << 16),
              sb_hi = __uint_as_float(sb_bf16x2 & 0xffff0000u);
  run[0] = fmaf(d[0], sa_lo * sb_lo, run[0]);
  run[1] = fmaf(d[1], sa_lo * sb_hi, run[1]);
  run[2] = fmaf(d[2], sa_hi * sb_lo, run[2]);
  run[3] = fmaf(d[3], sa_hi * sb_hi, run[3]);
}
// the N = 1 form of N consecutive groups with NO control flow between the MMAs. All N
// zero-C QMMAs issue back to back (independent: fresh D each), then the exact-scale FMA chain runs
// in ascending group order -- for the live lanes ((lane & 3) == 0, column 0 of D) the identical
// FP32 sequence run[0] = fmaf(d0_i, sa_lo_i * sx_i, run[0]), run[2] = fmaf(d2_i, sa_hi_i * sx_i,
// run[2]) of the per-group mx_accumulate_n1. Every other lane executes the same FMAs on D columns 2
// (lane & 3) >= 2 of the zero B columns with sx = 0 (its staged scale word is 0): its run words are
// never read (the fold / stage writers are the (lane & 3) == 0 lanes only).
template <int N>
__device__ __forceinline__ void
mx_accumulate_n1_batch(const uint4 (&a)[N], const uint32_t (&sw)[N], const uint32_t (&b0)[N],
                       const uint32_t (&b1)[N], const uint32_t (&sx)[N], float (&run)[4]) {
  float d0[N], d2[N];
#pragma unroll
  for (int i = 0; i < N; ++i) {
    float d[4];
    qmma_zero(d, a[i], b0[i], b1[i]);
    d0[i] = d[0];
    d2[i] = d[2];
  }
#pragma unroll
  for (int i = 0; i < N; ++i) {
    const float sa_lo = __uint_as_float(sw[i] << 16), sa_hi = __uint_as_float(sw[i] & 0xffff0000u);
    const float s = __uint_as_float(sx[i]);
    run[0] = fmaf(d0[i], sa_lo * s, run[0]);
    run[2] = fmaf(d2[i], sa_hi * s, run[2]);
  }
}

// the 22 FP32 inbox1 records of one 64-row page are aligned to its two 32-row halves:
// record rec carries rows 32 (rec / 11) + 3 (rec % 11) + q (q < 3) of the page, and only the rows
// with 3 (rec % 11) + q < 32 are live (records 10 and 21 carry two rows + one zero pad word). Every
// writer (routed Down warps, shared Down) and the OWNER reader use these two helpers.
constexpr int kRsRecPerHalf = kRsRecPerTok / 2; // 11 records per 32-row half
static_assert(2 * kRsRecPerHalf == kRsRecPerTok && 3 * kRsRecPerHalf >= 32 &&
                  3 * (kRsRecPerHalf - 1) < 32 && 2 * 32 == kDownRowsPerPage,
              "two 32-row halves of 11 three-row records cover the 64-row page exactly once");
__host__ __device__ constexpr int rs_rec_row(int rec, int q) {
  return 32 * (rec / kRsRecPerHalf) + 3 * (rec % kRsRecPerHalf) + q;
}
__host__ __device__ constexpr bool rs_rec_live(int rec, int q) {
  return 3 * (rec % kRsRecPerHalf) + q < 32;
}

// ---- quantizers
// ---------------------------------------------------------------------------------------------------
// Qmx32 exponent decision on an FP32 amax (Qmx rule on FP32 values): amax = (1 + m / 2^23) 2^(Eb
// - 127); e = (Eb - 127) - 8 + (m > 0x600000) = ceil(log2(amax / 448)) exactly (448 = 1.75 x 2^8);
// flush iff amax <= 448 x 2^-127 inclusive (Eb < 8, or Eb == 8 and m <= 0x600000; zero and
// subnormal amax included) -> e = -127 -> scale byte 0 AND payload 0 (qmx_payload_mask). Exact for
// every finite FP32 amax (mx_exponent_bf16_value reads only the top 7 mantissa bits and is exact
// for BF16 values only).
__device__ __forceinline__ int mx_exponent_f32_value(float amax) {
  const uint32_t b = __float_as_uint(amax);
  const int eb = int((b >> 23) & 0xffu);
  const uint32_t m = b & 0x7fffffu;
  if (eb < 8 || (eb == 8 && m <= 0x600000u))
    return -127;
  const int e = (eb - 127) - 8 + int(m > 0x600000u);
  return e > 127 ? 127 : e;
}

// Qmx of one 32-group of BF16 values by two adjacent lanes (lane & 1 = half: 16 values each) -- the
// shared Down operand Qmx(a_s) (Qmx rule on BF16 values): exact exponent from the BF16 amax,
// E4M3 RN-sat payload, inclusive zero-group flush.
__device__ __forceinline__ void qmx_group32_bf16_pair(const uint4 (&v)[2], uint8_t *payload,
                                                      uint16_t *scale_bf16, int lane) {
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
  amax = fmaxf(amax, __shfl_xor_sync(__activemask(), amax, 1));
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

// ---- NORM: all 256 consumers load coalesced BF16 pairs, 14 pairs / 28 FP32 z values per thread
// -----------------------
constexpr int kNormPairsPerThread = (kH / 2) / kConsumerThreads;
constexpr int kNormGroupsPerIteration = kConsumerThreads / 16;
static_assert(kH % 2 == 0 && (kH / 2) % 256 == 0 && kConsumerThreads == 256 && kConsumerWarps == 8,
              "coalesced NORM assigns every BF16 pair to one of eight complete consumer warps");
static_assert(kNormGroupsPerIteration * kNormPairsPerThread == kG,
              "sixteen-lane Qmx groups cover the complete hidden row");
static_assert(kNormXOff + uint32_t(kH) * 2 <= kNormResOff &&
                  kNormResOff + uint32_t(kH) * 2 <= kNormGammaOff &&
                  kNormGammaOff + uint32_t(kH) * 2 <= kXqScaleOff,
              "coalesced input rows are disjoint and fit below the scale region");
static_assert(kQ == 1 && kXqOff == kNormXOff && kXqOff + uint32_t(kH) * 2 <= kNormResOff,
              "the complete private BF16 n row aliases only the retired X bytes, never residual or "
              "gamma staging");
static_assert(3u * kRouterHalfOff + kRouterHalfBytes <= kRingSlotBytes &&
                  (kRouterHalfOff & 15u) == 0u && (kRouterHalfBytes & 127u) == 0u &&
                  kRouterHalfOff % 128u == 32u && kRouterHalfBytes <= kRouterHalfOff,
              "four router half rows fit one slot, 16-B aligned; rows 0..3 of a job sit at 0 / 32 "
              "/ 64 / 96 (mod 128)");

// two independent IEEE round-to-nearest FP32 operations in ONE packed
// instruction (PTX add / mul .rn.f32x2, sm_100+, no .ftz): element i of d = RN(a_i op b_i) --
// exactly the scalar __fadd_rn / __fmul_rn of each element (the NORM loops are issue-bound with two
// warps per SMSP; the packed forms halve their FP32 instruction count without touching any result
// bit).
__device__ __forceinline__ void add2_rn(float a0, float a1, float b0, float b1, float &d0,
                                        float &d1) {
  uint32_t u0, u1;
  asm("{\n\t.reg .b64 pa, pb, pd;\n\tmov.b64 pa, {%2, %3};\n\tmov.b64 pb, {%4, "
      "%5};\n\tadd.rn.f32x2 pd, pa, pb;\n\tmov.b64 {%0, %1}, pd;\n\t}"
      : "=r"(u0), "=r"(u1)
      : "r"(__float_as_uint(a0)), "r"(__float_as_uint(a1)), "r"(__float_as_uint(b0)),
        "r"(__float_as_uint(b1)));
  d0 = __uint_as_float(u0);
  d1 = __uint_as_float(u1);
}
__device__ __forceinline__ void mul2_rn(float a0, float a1, float b0, float b1, float &d0,
                                        float &d1) {
  uint32_t u0, u1;
  asm("{\n\t.reg .b64 pa, pb, pd;\n\tmov.b64 pa, {%2, %3};\n\tmov.b64 pb, {%4, "
      "%5};\n\tmul.rn.f32x2 pd, pa, pb;\n\tmov.b64 {%0, %1}, pd;\n\t}"
      : "=r"(u0), "=r"(u1)
      : "r"(__float_as_uint(a0)), "r"(__float_as_uint(a1)), "r"(__float_as_uint(b0)),
        "r"(__float_as_uint(b1)));
  d0 = __uint_as_float(u0);
  d1 = __uint_as_float(u1);
}
// Both public and private NORM use this exact FP32 association: four independent j-mod-4 square
// sums, pairwise combine, warp XOR tree, eight warp partials, then the existing mean/rsqrt helpers.
// Only residual stores differ. COLD-ICACHE: the statistic loop is ROLLED by blocks
// of four pairs (pair j accumulates into zsq[j & 3] in ascending j) and z is not carried in
// registers -- every conversion loop recomputes the identical z =
// RN(FP32(x) + FP32(r)) of its own pairs from the staged rows (each staged word is read by its own
// thread before that thread overwrites it in place, see norm_token / norm_router_split). Same
// reads, same FP32 operations, a fraction of the code bytes.
__device__ __forceinline__ float norm_coalesced_statistics(uint8_t *smem, int tid, int lane,
                                                           int warp, uint32_t nin_bar_s) {
  mbar_wait(nin_bar_s, 0);
  mbar_wait(nin_bar_s + 8, 0);
  const uint32_t x_s = smem_u32(smem + kNormXOff), res_s = smem_u32(smem + kNormResOff);
  // TWO rolled blocks of seven pairs (14 independent LDS issued per
  // block) instead of three blocks of four
  // + a two-pair tail, with the IDENTICAL association: pair j still accumulates into zsq[j & 3] in
  // ascending j. Inside a block pair jj adds into the register acc[jj & 3]; block b maps acc[i] =
  // zsq[(i + 3 b) & 3] (7 = 3 mod 4), so after each block the four registers rotate by one (new
  // acc[i] = old acc[(i + 3) & 3]); after the second block acc[i] = zsq[(i + 2) & 3]. Every zsq
  // receives the same RN products in the same order -> bit-identical rs.
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  static_assert(kNormPairsPerThread == 14, "two rolled blocks of seven pairs");
#pragma unroll 1
  for (int jb = 0; jb < kNormPairsPerThread; jb += 7) {
#pragma unroll
    for (int jj = 0; jj < 7; ++jj) { // pair j = jb + jj -> acc[jj & 3] = zsq[j & 3]
      const int pair = tid + kConsumerThreads * (jb + jj);
      const uint32_t x = lds_u32(x_s + uint32_t(pair) * 4u),
                     r = lds_u32(res_s + uint32_t(pair) * 4u);
      float z0, z1, q0, q1;
      add2_rn(bf16_lo(x), bf16_hi(x), bf16_lo(r), bf16_hi(r), z0,
              z1);                              // z = RN(x + r) per element (F32X2)
      mul2_rn(z0, z1, z0, z1, q0, q1);          // RN(z^2) per element
      acc[jj & 3] = __fadd_rn(acc[jj & 3], q0); // same accumulator, same order: z0^2 then z1^2
      acc[jj & 3] = __fadd_rn(acc[jj & 3], q1);
    }
    const float rot = acc[3]; // next block: acc[i] = zsq[(i + 3 (b + 1)) & 3]
    acc[3] = acc[2];
    acc[2] = acc[1];
    acc[1] = acc[0];
    acc[0] = rot;
  }
  // acc[i] = zsq[(i + 2) & 3]: zsq0 = acc[2], zsq1 = acc[3], zsq2 = acc[0], zsq3 = acc[1] (the
  // Q = 8 association ((zsq0 + zsq1) + (zsq2 + zsq3))).
  float *red = reinterpret_cast<float *>(smem + kRedOff);
  const float ss = warp_sum(__fadd_rn(__fadd_rn(acc[2], acc[3]), __fadd_rn(acc[0], acc[1])));
  if (lane == 0)
    red[warp] = ss;
  consumer_sync(); // eight warp partials visible
  // every thread folds the eight
  // warp partials itself in exactly torch_tree_mean's association over lanes 0..7 (its shfl_down
  // tree adds +0 from lanes >= 8 at offsets 16 / 8, an exact identity on these non-negative sums):
  // ((p0 + p4) + (p2 + p6)) + ((p1 + p5) + (p3 + p7)), then RN(sum x RN(1 / H)) and the same
  // gemma_rs_mean -> the identical rs bits in every thread (and in the public and every private
  // NORM) without warp 0's shuffle tree and the second consumer barrier. red[0..7] is written once
  // per call (lane 0 of each warp, before the barrier above) and only read after it.
  static_assert(kConsumerWarps == 8 && (kRedOff & 15u) == 0u,
                "eight warp partials as two float4 at the 16-B-aligned red base");
  const float4 p03 = *reinterpret_cast<const float4 *>(red),
               p47 = *reinterpret_cast<const float4 *>(red + 4);
  const float sum = __fadd_rn(__fadd_rn(__fadd_rn(p03.x, p47.x), __fadd_rn(p03.z, p47.z)),
                              __fadd_rn(__fadd_rn(p03.y, p47.y), __fadd_rn(p03.w, p47.w)));
  constexpr float kInvH = 1.0f / float(kH);
  return gemma_rs_mean(__fmul_rn(sum, kInvH), kRmsNormEps);
}

__device__ __forceinline__ void sts_64(uint32_t a, uint2 v) {
  asm volatile("st.shared.v2.u32 [%0], {%1,%2};" ::"r"(a), "r"(v.x), "r"(v.y) : "memory");
}

// WARP-NORM conversion step shared by both NORM paths: the four elements 4 v .. 4 v + 3 of the
// staged rows at byte offset off = 8 v (one LDS.64 of attn_out, residual and gamma each): z =
// RN(FP32(x) + FP32(r)) (the identical per-element FP32 ops of the statistic), n =
// B(RN(RN(z rs) RN(1 + g))) per element (the single BF16 n boundary). z0..z3 are
// returned for residual_out.
struct NormQuad {
  float z0, z1, z2, z3;
  uint32_t n01, n23;
};
__device__ __forceinline__ NormQuad norm_quad(uint32_t x_s, uint32_t res_s, uint32_t gamma_s,
                                              uint32_t off, float rs) {
  const uint2 x = lds_64(x_s + off), r = lds_64(res_s + off), g = lds_64(gamma_s + off);
  NormQuad q;
  add2_rn(bf16_lo(x.x), bf16_hi(x.x), bf16_lo(r.x), bf16_hi(r.x), q.z0,
          q.z1); // z = RN(FP32(x) + FP32(r))
  add2_rn(bf16_lo(x.y), bf16_hi(x.y), bf16_lo(r.y), bf16_hi(r.y), q.z2, q.z3);
  // n = B(RN(RN(z rs) RN(1 + g))) per element, two elements at a time.
  float s0, s1, s2, s3, h0, h1, h2, h3, n0, n1, n2, n3;
  mul2_rn(q.z0, q.z1, rs, rs, s0, s1);
  mul2_rn(q.z2, q.z3, rs, rs, s2, s3);
  add2_rn(1.f, 1.f, bf16_lo(g.x), bf16_hi(g.x), h0, h1);
  add2_rn(1.f, 1.f, bf16_lo(g.y), bf16_hi(g.y), h2, h3);
  mul2_rn(s0, s1, h0, h1, n0, n1);
  mul2_rn(s2, s3, h2, h3, n2, n3);
  q.n01 = pack_bf16x2(n0, n1); // exactly one BF16 per n element (the single BF16 n boundary)
  q.n23 = pack_bf16x2(n2, n3);
  return q;
}

// Public NORM also stores residual_out and Qmx(n); all three current input copies retain their own
// completion waits. WARP-NORM: ONE rolled conversion loop of 7 steps per thread, each over four
// consecutive elements 4 v .. 4 v + 3, v = tid + 256 q (one LDS.64 per staged row, one STS.64 of
// residual_out, one 4-byte xq store): z recomputed from the staged rows (bit-identical),
// residual_out = B(z) written in place over the residual uint2 this thread just read (own words: no
// other thread reads them), n, Qmx(n). A 32-group = eight consecutive v = eight aligned lanes: amax
// by a 3-step xor tree of width 8 (max is associative), the identical Qmx rule per group; lane (tid
// & 7) == 0 writes the group's scale byte.
__device__ __forceinline__ void norm_token(const MoeArgsMx &a, uint8_t *arena, uint32_t epoch,
                                           int t, uint8_t *smem, int tid, int lane, int warp,
                                           uint32_t nin_bar_s) {
  const float rs = norm_coalesced_statistics(smem, tid, lane, warp, nin_bar_s);
  mbar_wait(nin_bar_s + 16, 0); // gamma completes before any coalesced gamma LDS
  const uint32_t x_s = smem_u32(smem + kNormXOff), res_s = smem_u32(smem + kNormResOff);
  const uint32_t gamma_s = smem_u32(smem + kNormGammaOff);
  uint32_t *xq = reinterpret_cast<uint32_t *>(arena + arena::kXq + size_t(t) * kH);
  constexpr int kQuadsPerThread = kH / 4 / kConsumerThreads; // 7
  static_assert(kQuadsPerThread * 4 * kConsumerThreads == kH && kConsumerThreads % 8 == 0,
                "seven quads per thread, 8-lane groups");
#pragma unroll 1
  for (int q = 0; q < kQuadsPerThread; ++q) {
    const int v = tid + kConsumerThreads * q; // elements 4 v .. 4 v + 3; group v >> 3
    const uint32_t off = uint32_t(v) * 8u;
    const NormQuad nq = norm_quad(x_s, res_s, gamma_s, off, rs);
    sts_64(res_s + off, make_uint2(pack_bf16x2(nq.z0, nq.z1),
                                   pack_bf16x2(nq.z2, nq.z3))); // residual_out = B(z), in place
    // (the router CTAs form their own identical n privately; no arena BF16 n row is written)
    const float n0 = bf16_lo(nq.n01), n1 = bf16_hi(nq.n01), n2 = bf16_lo(nq.n23),
                n3 = bf16_hi(nq.n23);
    float amax = fmaxf(fmaxf(fabsf(n0), fabsf(n1)), fmaxf(fabsf(n2), fabsf(n3)));
#pragma unroll
    for (int o = 4; o > 0; o >>= 1)
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o, 8));
    const int e = mx_exponent_bf16_value(amax);
    const float mul = mx_scale_mul(e);
    const uint32_t mask = qmx_payload_mask(e);
    const uint32_t p01 = e4m3x2_from_f32(__fmul_rn(n0, mul), __fmul_rn(n1, mul));
    const uint32_t p23 = e4m3x2_from_f32(__fmul_rn(n2, mul), __fmul_rn(n3, mul));
    xq[v] = (p01 | (p23 << 16)) & mask; // payload bytes 4 v .. 4 v + 3 (byte k = element k)
    if ((tid & 7) == 0)
      arena[arena::kXqScales + size_t(t) * kG + (v >> 3)] = uint8_t(mx_scale_byte(e));
  }
  fence_proxy_async(); // every residual writer fences its own generic stores (A)
  // This consumer rendezvous covers every xq / scale store before tid 0's stamp release; tid 0 then
  // issues the residual_out bulk store without a further release.
  consumer_sync();
  if (tid == 0) {
    // the barrier above follows every xq payload / scale-byte store of this CTA; tid 0's
    // release publishes exactly those (cumulative) to the GU stagers, which never read
    // residual_out. The NORM stamp + kCntNorm below keep covering residual_out.
    Stamp::at(arena, xq_token_stamp(t)).publish(epoch);
    fence_proxy_async(); // retain the issuing-side fence in addition to every writer's fence
    bulk_s2g(a.residual_out + size_t(t) * kH, smem_u32(smem + kNormResOff), kH * 2);
    bulk_s2g_wait(); // residual_out completes before token/global NORM publication
    Stamp::at(arena, norm_token_stamp(t)).publish(epoch);
    Counter::at(arena, kCntNorm).arrive(0, true);
  }
}

// Router-private NORM uses the identical statistic and BF16 conversion (norm_quad) as public NORM.
// Row jobs need the COMPLETE BF16 n row in [kXqOff, kXqOff + 14336), which is exactly the attn_out
// staging; residual [14336, 28672) and gamma [28672, 43008) stay disjoint and are only read.
// WARP-NORM: warp w converts EXACTLY the K range its own router B fragments read (router_split: K
// [3584 p + 448 w, +448) for p = 0, 1 = 896 elements = 224 quads): lane l handles quad v = 32 q + l
// (q = 0..6), v < 112 -> K = 448 w + 4 v, else K = 3584 + 448 (w - 1) + 4 v (page 1's range). Every
// n quad overwrites the attn_out quad of the SAME K that this same lane read just before (in place,
// own words); after the statistic barrier no other warp reads any attn_out word (the statistic loop
// was its last cross-warp reader, retired by that barrier), and the router reads only its own
// warp's range -- so a __syncwarp (lane order inside the warp) is sufficient; no trailing
// 256-thread consumer barrier is needed. Identical FP32 operations per element (bit-identical n).
constexpr int kRouterWarpK = kRouterHalfK / kConsumerWarps; // 448 K per warp per router page
__device__ __forceinline__ void norm_router_row(uint8_t *smem, int tid, int lane, int warp,
                                                uint32_t nin_bar_s) {

  const float rs = norm_coalesced_statistics(smem, tid, lane, warp, nin_bar_s);
  mbar_wait(nin_bar_s + 16, 0); // gamma completes before any coalesced gamma LDS
  const uint32_t x_s = smem_u32(smem + kNormXOff), res_s = smem_u32(smem + kNormResOff);
  const uint32_t gamma_s = smem_u32(smem + kNormGammaOff), n_s = smem_u32(smem + kXqOff);
  static_assert(kXqOff == kNormXOff,
                "the private n quad overwrites the attn_out quad it was formed from");
  static_assert(2 * kRouterWarpK == 4 * 7 * 32 && kRouterWarpK % 4 == 0 &&
                    kRouterWarpK * kConsumerWarps == kRouterHalfK,
                "seven quads per lane cover the warp's two 448-K router ranges");
#pragma unroll 1
  for (int q = 0; q < 7; ++q) {
    const int v = 32 * q + lane; // quad of this warp's range (v < 112: page 0, else page 1)
    const int k =
        kRouterWarpK * warp + 4 * v + (v >= kRouterWarpK / 4 ? kRouterHalfK - kRouterWarpK : 0);
    const uint32_t off = uint32_t(k) * 2u;
    const NormQuad nq = norm_quad(x_s, res_s, gamma_s, off, rs);
    sts_64(n_s + off, make_uint2(nq.n01, nq.n23));
  }
  __syncwarp(); // this warp's n quads precede its own router B-fragment loads
}

// ---- ROUTER: row job = experts [4 job, 4 job + 4) over the COMPLETE K = 7168
// ----------------------------------------------- BF16 HMMA m16n8k16 with FP32 accumulation,
// all 16 A rows live: A row r = (expert e = r & 3, K chunk q = r >> 2) of the BF16
// router rows, B column c < 4 = K chunk c of the private BF16 n row (columns 4..7 zero); one step
// covers 64 K (4 chunks x 16) and D[r][q(r)] accumulates the partial dot product of expert e over
// chunk q in FP32. Inside a chunk the K order is one free permutation applied identically to A and
// B (lane t owns k = 4 t .. 4 t + 3 of the chunk: a0 / a2 and b0 / b1 are two adjacent BF16 pairs).
// warp w covers K [3584 p + 448 w, +448) of each K-half page p in 7 steps, 14 steps
// s = 7 p + i on four independent accumulators (ROLL-MORE: step i of page p into chain i mod 4);
// per expert: (((chain0 + chain1) + (chain2 + chain3)) per chunk, then (q0 + q2) + (q1 + q3)), then
// 0 + w0 + ... + w7 in fixed warp order (an FP32 re-association of this sum, identical on every
// CTA and rank). Every product is an exact BF16 x BF16 product, every sum FP32; the four complete
// FP32 logits are published as epoch-tagged b64 records {logit, epoch} (the record IS the
// publication). Operands: the BF16 n row (never Qmx(n)); logits never rounded below FP32.
__device__ __forceinline__ void router_logits(const MoeArgsMx &a, RingConsumer &cons,
                                              uint8_t *arena, uint32_t epoch, int job, int cta,
                                              uint8_t *smem, int tid, int lane, int warp) {

  const uint32_t n_s = smem_u32(smem + kXqOff); // complete private BF16 n row (norm_router_split)
  const int g8 = lane >> 2, t4 = lane & 3;
  const int e = g8 & 3, q_lo = g8 >> 2; // A rows g8 = (e, q_lo) and g8 + 8 = (e, q_lo + 2)
  // page p = K half p of the four rows; warp w contracts K [3584 p + 448 w, +448) of
  // page p in 7 steps of 64 K. The BF16 n B fragments of K half p are read into registers right
  // BEFORE page p is awaited (the private n row is complete after norm_router_split's consumer
  // barrier), so a landed page costs only its A-row LDS; K half 0 is contracted while K half 1 is
  // still in flight (each page's four copies complete one FULL phase).
  constexpr int kWarpK = kRouterHalfK / kConsumerWarps; // 448
  constexpr int kHalfSteps = kWarpK / 64;               // 7
  static_assert(kWarpK % 64 == 0 && 2 * kHalfSteps * kConsumerWarps * 64 == kH,
                "two K halves x 8 warps x 7 steps x 64 K = K");
  float acc[4][4]; // FP32 accumulators: four independent HMMA chains (step i -> i mod 4)
#pragma unroll
  for (int c = 0; c < 4; ++c)
    acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f;
    // the two K-half pages run as ONE rolled page body (#pragma unroll
    // 1). Per page p: this warp's seven BF16 n B fragments of K half p are read from the complete
    // private n row right before the page's FULL wait (page 0: before the first wait, as before;
    // page 1: behind page 0's HMMAs while K half 1 is still in flight), then the seven A-row pairs,
    // then the seven HMMAs back to back. Step i of EITHER page accumulates into chain acc[i & 3] (a
    // static register index inside the rolled body): an FP32 re-association of the complete-K
    // sum (any association is free; the same chain map on every CTA, copy and rank), every product
    // an exact BF16 x BF16 product, every accumulator FP32 -- the BF16 operands / FP32 accumulators
    // of the router census are unchanged.
#pragma unroll 1
  for (int p = 0; p < 2; ++p) {
    uint2 bn[kHalfSteps];
#pragma unroll
    for (int i = 0; i < kHalfSteps; ++i) {
      const uint32_t kg =
          uint32_t(p * kRouterHalfK) + uint32_t(warp * kWarpK + 64 * i); // global K of this step
      const uint2 v = lds_64(n_s + (kg + 16u * uint32_t(g8 & 3) + 4u * uint32_t(t4)) * 2u);
      bn[i] =
          lane < 16
              ? v
              : make_uint2(
                    0u, 0u); // B column g8 = chunk g8 for lanes < 16, zero columns 4..7 otherwise
    }
    const uint32_t page_s = cons.acquire(); // K half p of the job's four rows (items 0, 1)
    // this job's K-half-0 page has landed (FULL phase 0 of item 0; half 1 was
    // issued right behind it): one relaxed arrival lets the shared-expert producers queue their
    // page stream behind the router's second halves (HBM ordering only; it covers no data and no
    // consumer reads anything because of it).
    if (p == 0 && tid == 0)
      red_relaxed_gpu_add(Counter::at(arena, kCntRouterLanded).word, 1u);
    const uint32_t row_s = page_s + kRouterHalfOff * uint32_t(e);
    uint2 alo[kHalfSteps], ahi[kHalfSteps];
#pragma unroll
    for (int i = 0; i < kHalfSteps; ++i) {
      const uint32_t kl = uint32_t(warp * kWarpK + 64 * i); // page-local K of this step
      alo[i] =
          lds_64(row_s + (kl + 16u * uint32_t(q_lo) + 4u * uint32_t(t4)) * 2u); // A row g8: a0 | a2
      ahi[i] = lds_64(row_s + (kl + 16u * uint32_t(q_lo + 2) + 4u * uint32_t(t4)) *
                                  2u); // A row g8 + 8: a1 | a3
    }
#pragma unroll
    for (int i = 0; i < kHalfSteps; ++i)
      hmma_bf16(acc[i & 3], make_uint4(alo[i].x, ahi[i].x, alo[i].y, ahi[i].y), bn[i].x, bn[i].y);
    cons.release(lane); // page p retires after this warp's last LDS of it (consumed above)
  }
  // Useful D entries: (row g8, col q_lo) at t4 == 0 (d0 / d1) and (row g8 + 8, col q_lo + 2) at t4
  // == 1 (d2 / d3).
  float u = 0.f;
  if (t4 == 0)
    u = __fadd_rn(__fadd_rn(q_lo == 0 ? acc[0][0] : acc[0][1], q_lo == 0 ? acc[1][0] : acc[1][1]),
                  __fadd_rn(q_lo == 0 ? acc[2][0] : acc[2][1], q_lo == 0 ? acc[3][0] : acc[3][1]));
  if (t4 == 1)
    u = __fadd_rn(__fadd_rn(q_lo == 0 ? acc[0][2] : acc[0][3], q_lo == 0 ? acc[1][2] : acc[1][3]),
                  __fadd_rn(q_lo == 0 ? acc[2][2] : acc[2][3], q_lo == 0 ? acc[3][2] : acc[3][3]));
  u = __fadd_rn(u, __shfl_xor_sync(0xffffffffu, u, 1)); // chunk q_lo + chunk q_lo + 2 of expert e
  u = __fadd_rn(u, __shfl_xor_sync(0xffffffffu, u,
                                   16)); // + the other q_lo: lanes 4 e hold expert e's warp partial
  float *fold = reinterpret_cast<float *>(smem + kFoldOff); // f32 [8 warp][4 expert]
  if (lane < 16 && t4 == 0)
    fold[warp * kRouterJobExperts + g8] = u;
  consumer_sync();
  // warp 0 lane (copy, e) forms the identical fixed-order 8-term FP32 sum of expert
  // e and stores its {logit, epoch} record into copy `copy` (kRouterRecCopies identical copies;
  // each ROUTE CTA polls one copy, so each record line sees ~1/4 of the pollers). Writer ownership:
  // lane (copy, e) uniquely owns record e of this job in copy `copy` (disjoint 8-B words).
  static_assert(kRouterJobExperts * arena::kRouterRecCopies <= 32, "one warp writes every copy");
  if (tid < kRouterJobExperts * arena::kRouterRecCopies) {
    const int e = tid % kRouterJobExperts, copy = tid / kRouterJobExperts;
    // the eight warp partials in a fixed depth-3 tree ((w0 + w1) + (w2 + w3)) + ((w4 +
    // w5) + (w6 + w7)) (an FP32 re-association, identical on every CTA, copy and rank) --
    // three dependent adds instead of eight on the head path.
    float pw[kConsumerWarps];
#pragma unroll
    for (int w = 0; w < kConsumerWarps; ++w)
      pw[w] = fold[w * kRouterJobExperts + e];
    static_assert(kConsumerWarps == 8, "depth-3 logit fold tree");
    const float logit = __fadd_rn(
        __fadd_rn(__fadd_rn(pw[0], pw[1]), __fadd_rn(pw[2], pw[3])),
        __fadd_rn(__fadd_rn(pw[4], pw[5]), __fadd_rn(pw[6], pw[7]))); // same bits in every copy
    // the record carries p = sigmoid_f32(logit) (the identical FP32
    // function and input the ROUTE CTAs evaluated before: the same p bits) instead of the logit, so
    // 8 lanes of each of the 96 router jobs evaluate the 384 sigmoids once, in parallel, and no
    // ROUTE CTA evaluates any. The logit itself stays FP32 (never rounded) and feeds only this
    // sigmoid.
    const float p = sigmoid_f32(logit);
    const uint64_t rec = uint64_t(__float_as_uint(p)) | (uint64_t(epoch) << 32);
    st_relaxed_gpu_b64(arena + arena::kRouterPart + size_t(copy) * arena::kRouterRecCopyBytes +
                           size_t(job * kRouterJobExperts + e) * 8u,
                       rec);
  }
  consumer_sync(); // fold readers retire before any later fold reuse
}

// ---- ROUTE: every token-cohort CTA, redundantly and identically (and identically on every
// rank) ----------------------- p = sigmoid FP32 of the complete FP32 logit of its row job
// (P-RECORDS: the polled epoch-tagged record payload); key = mono(RN(p + bias)) (bias only in the
// key); top-4 as a set by 4 rounds of warp max / min-id (exact ties -> lower id); S = ((p0 + p1) +
// p2) + p3 of the SELECTED p; norm = S > 0 ? S : 1; w = RN(RN(p / norm) x 2) FP32. Fills
// Route.ids[t] / Route.w[t]; ends with a consumer barrier.
constexpr unsigned kRouteSettleNs =
    64; // ROUTE-SETTLE suspend before a router CTA's first logit poll
__device__ __forceinline__ uint32_t umax32(uint32_t a, uint32_t b) {
  return a > b ? a : b;
} // IMNMX.U32
// the ROUTE lane fills EVERY first-use ring slot of the worker with its first GU
// pages: items first_item .. kRingSlots - 1, i.e. 5 pages on token CTAs (first_item 0) and 3 pages
// on router CTAs (first_item 2; slots 0 / 1 held the router pages and their second use stays with
// the producer thread, after its own SHGU-LOCAL-H1 wait on slot 1's FULL phase 0 -- program order
// keeps that wait first).
__host__ __device__ constexpr int route_issue_pages(uint32_t first_item) {
  return kRingSlots - int(first_item);
}
static_assert(route_issue_pages(0u) <= kGuPagesPerWorker && route_issue_pages(2u) >= 1,
              "the ROUTE-issued round is a prefix of the GU pages");
__device__ __forceinline__ uint32_t
mono_key(float v) { // order-preserving u32 key of a finite float, -0 == +0
  uint32_t b = __float_as_uint(v);
  if ((b << 1) == 0u)
    b = 0u;
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
// `last_round` = the last argmax round
// this CTA needs (an expert worker needs only rounds 0 .. sel_k to know its own selection; CTA 0
// needs all four ids for route_ids; OWNER CTAs need all four for the weights); `want_w` = form S /
// norm / w (OWNER CTAs only: owner_token is the only reader of Route.w). Rounds 0 .. last_round are
// the identical rounds of the full argmax-4.
__device__ __forceinline__ void
route_token(const MoeArgsMx &a, uint8_t *arena, uint32_t epoch, int t, int cta, uint8_t *smem,
            int tid, int lane, int warp, uint32_t sel_bar_s, int sel_k, uint32_t bias_bar_s,
            int last_round, bool want_w, const Ring *issue_ring = nullptr,
            uint32_t first_item = 0u) {
  // the FP32 row was bulk-copied into smem at kernel entry (phase 0 of its entry
  // mbarrier); no consumer issues a cold global load here (the identical FP32 words; key =
  // mono(RN(p + bias)) unchanged).

  mbar_wait(bias_bar_s, 0);
  const float *bias = reinterpret_cast<const float *>(smem + kBiasOff);
  float bv[2];
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int e = tid + it * kConsumerThreads;
    bv[it] = e < kExperts ? bias[e] : 0.f;
  }
  // Each thread polls the epoch-tagged p records (P-RECORDS) of its own experts (tid, tid + 256)
  // until both carry this call's epoch (relaxed gpu-scope b64: payload and tag single-copy atomic;
  // stale records carry an older epoch; the rank's next call starts only after this kernel
  // completed, so no newer tag can appear). LOGIT-REPLICAS: this CTA polls replica cta mod
  // kRouterRecCopies (every copy carries the identical record bits).
  (void)t;
  const uint64_t *rec = reinterpret_cast<const uint64_t *>(arena + arena::kRouterPart +
                                                           size_t(cta % arena::kRouterRecCopies) *
                                                               arena::kRouterRecCopyBytes);
  const bool two = tid + kConsumerThreads < kExperts;
  // a router CTA reaches this poll right behind its OWN logit stores, while the other
  // 95 router CTAs' records are still in flight to L2; a first poll issued immediately misses some
  // of them and pays a second full round trip. A short suspend lets the concurrent writers' records
  // land first (a scheduling delay only: no data, wait target or record changes).
  if (router_job(cta) >= 0)
    __nanosleep(kRouteSettleNs);
  uint64_t r0 = ld_relaxed_gpu_b64(rec + tid);
  uint64_t r1 = two ? ld_relaxed_gpu_b64(rec + tid + kConsumerThreads) : (uint64_t(epoch) << 32);
  while (uint32_t(r0 >> 32) != epoch || uint32_t(r1 >> 32) != epoch) {
    if (uint32_t(r0 >> 32) != epoch)
      r0 = ld_relaxed_gpu_b64(rec + tid); // paced by its own loads
    if (uint32_t(r1 >> 32) != epoch)
      r1 = ld_relaxed_gpu_b64(rec + tid + kConsumerThreads);
  }
  float *p_sm = reinterpret_cast<float *>(smem + kRouteWorkOff);        // [384]
  uint32_t *key_sm = reinterpret_cast<uint32_t *>(smem + kRouteKeyOff); // [384]
  // the record payload IS p = sigmoid_f32(logit) of the expert,
  // evaluated once by its router job (router_split) with the identical FP32 function on the
  // identical complete FP32 logit -- so no sigmoid sits on any ROUTE CTA's post-poll path any more.
  // key = mono(RN(p + bias)) unchanged (bias only in the key); p_sm keeps the identical p for the
  // weights.
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int e = tid + it * kConsumerThreads;
    if (e < kExperts) {
      const float p =
          __uint_as_float(uint32_t(it == 0 ? r0 : r1)); // p = sigmoid(logit), FP32 (router job)
      p_sm[e] = p;
      key_sm[e] = mono_key(__fadd_rn(p, bv[it]));
    }
  }
  consumer_sync();
  Route &R = *reinterpret_cast<Route *>(smem + kRouteOff);
  if (warp == 0) {
    // LANE-BLOCK ARGMAX: lane L holds the keys of experts 12 L .. 12 L + 11 (j = 0..11), so a lower
    // lane always holds lower expert ids and, inside a lane, a lower j is a lower id. Round k: the
    // lane head m = the max of its untaken keys (a pure 32-bit max tree), wmax = the warp max of
    // the heads, the winning lane = the LOWEST lane whose head equals wmax (ballot + ffs), and
    // inside it the lowest j whose key equals m (lowest set bit of the equality mask) -- i.e. the
    // largest key, exact ties -> the lowest expert id: the (key desc, id asc) order, with ONE
    // cross-lane reduction per round. The
    // winner clears that key (taken keys are 0, below every live key: mono keys of finite floats
    // are >= 0x00800000).
    static_assert(kExperts == 12 * 32, "twelve contiguous keys per lane");
    uint32_t key[12];
    {
      const uint4 *kq = reinterpret_cast<const uint4 *>(
          key_sm + 12 * lane); // 48 lane-contiguous bytes, 16-B aligned
#pragma unroll
      for (int q = 0; q < 3; ++q) {
        const uint4 v = kq[q];
        key[4 * q] = v.x;
        key[4 * q + 1] = v.y;
        key[4 * q + 2] = v.z;
        key[4 * q + 3] = v.w;
      }
    }
    // the four rounds are ROLLED (one round body in the instruction stream instead of four unrolled
    // copies). Round k is the identical LANE-BLOCK step; the winner's id idx = the shuffle of 12
    // lane + (lowest set bit of eq) from the winning lane, formed in its own round, is kept in the
    // warp-uniform register e_k (selection order).
    static_assert(kTopExperts == 4, "four selection registers e0..e3");
    int e0 = 0, e1 = 0, e2 = 0, e3 = 0;
#pragma unroll 1
    for (int k = 0; k <= last_round; ++k) { // rounds 0 .. last_round (warp-uniform bound)
      const uint32_t m01 = umax32(key[0], key[1]), m23 = umax32(key[2], key[3]),
                     m45 = umax32(key[4], key[5]);
      const uint32_t m67 = umax32(key[6], key[7]), m89 = umax32(key[8], key[9]),
                     mab = umax32(key[10], key[11]);
      const uint32_t m = umax32(umax32(umax32(m01, m23), umax32(m45, m67)), umax32(m89, mab));
      uint32_t eq = 0u;
#pragma unroll
      for (int j = 0; j < 12; ++j)
        eq |= (key[j] == m) ? (1u << j) : 0u;
      const uint32_t wmax = __reduce_max_sync(0xffffffffu, m);
      const uint32_t heads = __ballot_sync(0xffffffffu, m == wmax);
      const int wl = __ffs(heads) - 1; // exact ties -> the lowest lane = the lowest expert id
      const uint32_t clr = lane == wl ? (eq & (0u - eq))
                                      : 0u; // the winner's lowest-j key equal to wmax becomes taken
#pragma unroll
      for (int j = 0; j < 12; ++j)
        key[j] = (clr & (1u << j)) ? 0u : key[j];
      const int idx =
          __shfl_sync(0xffffffffu, 12 * lane + (__ffs(eq) - 1), wl); // round k's id (warp-uniform)
      e0 = k == 0 ? idx : e0;
      e1 = k == 1 ? idx : e1;
      e2 = k == 2 ? idx : e2;
      e3 = k == 3 ? idx : e3;
      if (k == sel_k) { // warp-uniform branch
        if (lane == 0) {
          R.ids[t][k] = idx;
          // the lane that just formed this CTA's selection issues
          // the worker's FIRST GU page itself into its first-use ring slot (FULL phase 0, item =
          // the producer's first item; no EMPTY wait: the slot was never written), right here
          // instead of after the producer thread's sel-barrier wake-up and Route reload; the
          // producer resumes at page 1. ROUTE-ISSUE5: the lane issues the worker's GU pages 0 ..
          // route_issue_pages(first_item) - 1 into the ring items first_item .. kRingSlots - 1 =
          // the first-use slots (FULL phase 0; their EMPTY phase-(-1) waits pass at once, kept as
          // the ring guard); the producer resumes at page route_issue_pages(first_item) with
          // the second use of slot 0.
          if (issue_ring != nullptr) {
            const Ring &ring = *issue_ring;
            const uint8_t *gslot = a.gu_pages + size_t(idx) * kGuExpertBytes;
            const int wloc = expert_local(cta);
            const uint64_t pol = l2_evict_first();
#pragma unroll 1
            for (int pg = 0; pg < route_issue_pages(first_item); ++pg) {
              const uint32_t it = first_item + uint32_t(pg), slot = it % uint32_t(kRingSlots);
              ring_mbar_wait(ring.empty_s + slot * 8u, ((it / uint32_t(kRingSlots)) & 1u) ^ 1u);
              const uint32_t full = ring.full_s + slot * 8u;
              mbar_arrive_expect_tx(full, kGuPageBytes);
              bulk_g2s_hint(ring.ring_s + slot * kRingSlotBytes,
                            gslot + size_t(gu_page_pos(wloc, pg)) * kGuPageBytes, kGuPageBytes,
                            full, pol);
            }
          }
          mbar_arrive(sel_bar_s); // this CTA's selection is known: the producer may issue its
                                  // remaining pages
        }
      }
    }
    if (last_round == kTopExperts - 1) { // all four ids known (CTA 0 / OWNER CTAs; warp-uniform)
      if (lane == 0) { // R.ids[t][sel_k] was written before the sel-barrier arrival
        if (sel_k != 0)
          R.ids[t][0] = e0;
        if (sel_k != 1)
          R.ids[t][1] = e1;
        if (sel_k != 2)
          R.ids[t][2] = e2;
        if (sel_k != 3)
          R.ids[t][3] = e3;
      }
      if (want_w) { // OWNER CTAs: the combine weights (read only by owner_token)
        const int my_e = lane == 0 ? e0 : (lane == 1 ? e1 : (lane == 2 ? e2 : e3));
        float mine = 0.f;
        if (lane < kTopExperts)
          mine = p_sm[my_e];
        const float s0 = __shfl_sync(0xffffffffu, mine, 0), s1 = __shfl_sync(0xffffffffu, mine, 1);
        const float s2 = __shfl_sync(0xffffffffu, mine, 2), s3 = __shfl_sync(0xffffffffu, mine, 3);
        const float S = __fadd_rn(__fadd_rn(__fadd_rn(s0, s1), s2),
                                  s3);        // sum of the four selected p (not p + bias)
        const float norm = S > 0.f ? S : 1.f; // ROUTE guard
        if (lane < kTopExperts)
          R.w[t][lane] = __fmul_rn(__fdiv_rn(mine, norm), 2.0f); // RN(RN(p / norm) x 2), FP32
      }
    }
  }
  consumer_sync();
}

// ---- GU B operand staging
// ------------------------------------------------------------------------------------------ Shared
// CTAs: consumer tid 0 spins kCntNorm (every NORM CTA published), crosses the proxy boundary and
// bulk-copies the kQ xq rows + raw scales (xq_bar).  Q=1 expands adjacent UE8M0 bytes into a
// compact contiguous u16 table two scales at a time; the generic [kG][kQCap] layout remains
// available only to the compile-time Q>1 path. Routed CTAs use the same compact Q=1 table after
// their producer issued this token's row + 224 raw scale bytes under xq_bar (after the token
// stamp).
template <bool Shared>
__device__ __forceinline__ void stage_xq(uint8_t *arena, uint8_t *smem, uint32_t xq_bar_s, int tid,
                                         uint32_t epoch) {
  if constexpr (Shared) {
    if (tid == 0) {
#pragma unroll
      for (int tt = 0; tt < kQ; ++tt)
        wait_xq_token(arena, tt, epoch); // xq rows + scales only (relaxed poll + acquire)
      fence_proxy_async_global();
      mbar_arrive_expect_tx(xq_bar_s, uint32_t(kQ) * (kH + kG));
#pragma unroll
      for (int t = 0; t < kQ; ++t)
        bulk_g2s(smem_u32(smem + kXqOff + t * kXqStride), arena + arena::kXq + size_t(t) * kH, kH,
                 xq_bar_s);
      bulk_g2s(smem_u32(smem + kXsRawOff), arena + arena::kXqScales, uint32_t(kQ) * kG, xq_bar_s);
    }
  }
  mbar_wait(xq_bar_s, 0);
  const uint8_t *raw = smem + kXsRawOff; // [kQ tok][kG group] (routed: one token)
  uint16_t *scales = reinterpret_cast<uint16_t *>(smem + kXqScaleOff);
  if constexpr (kQ == 1) {
    for (int pair = tid; pair < kG / 2; pair += kConsumerThreads) {
      const uint32_t raw_pair = *reinterpret_cast<const uint16_t *>(raw + 2 * pair);
      reinterpret_cast<uint32_t *>(scales)[pair] = ue8m0_pair_to_bf16x2(raw_pair);
    }
  } else if constexpr (Shared) {
    for (int i = tid; i < kQ * kG;
         i += kConsumerThreads) { // [kG group][kQCap tok] (live tokens only)
      const int g = i / kQ, t = i % kQ;
      scales[g * kQCap + t] = uint16_t(ue8m0_byte_to_bf16_bits(raw[t * kG + g]));
    }
  } else {
    for (int g = tid; g < kG; g += kConsumerThreads)
      scales[g] = uint16_t(ue8m0_byte_to_bf16_bits(raw[g]));
  }
  consumer_sync();
}

// a routed GU worker (always a router CTA under TOKEN-DOWN) forms Qmx(n) from its OWN complete
// private BF16 n row ([kXqOff, +14336), written by norm_router_split = the bit-identical n of the
// public NORM) instead of waiting for the public arena xq row (no xq stamp poll, no bulk copy, no
// cross-CTA hop). Thread g < kG owns group g = the 32 BF16 values [32 g, 32 g + 32) (64 contiguous
// bytes, four LDS.128): amax = the exact maximum of |n| over the group (unsigned per-halfword max
// of the BF16 magnitude bits -- non-negative BF16 values order like their bit patterns -- the same
// value as norm_token's fmaxf tree), e = mx_exponent_bf16_value(amax), payload byte k = E4M3 RN-sat
// of RN(n_k 2^-e) masked by the inclusive zero flush, scale = the exact BF16 bits of 2^(byte -
// 127): the same Qmx rule on the identical BF16 values as norm_token, so the staged operand equals
// the public xq image + the converted scale table byte for byte. Destinations (generic stores only,
// no async-proxy access): payload [kRoutedXqOff + 32 g, +32) and the compact BF16 scale word
// kXqScaleOff + 2 g. The trailing consumer barrier orders every store before the GU B-fragment
// loads; the n row is read-only here (its writers retired at norm_router_split's barrier).
__device__ __forceinline__ void stage_xq_private(uint8_t *smem, int tid) {
  static_assert(
      kQ == 1 && kG <= kConsumerThreads && kXqOff + uint32_t(kH) * 2 <= kXqScaleOff &&
          kXqScaleOff + uint32_t(kG) * 2 <= kFoldOff && (kRoutedXqOff & 15u) == 0u,
      "one group per consumer thread; the n row, the scale table and the payload row are disjoint");
  if (tid < kG) {
    const uint32_t src = smem_u32(smem + kXqOff) + uint32_t(tid) * 64u;
    uint4 v[4];
#pragma unroll
    for (int c = 0; c < 4; ++c)
      v[c] = lds_128(src + 16u * uint32_t(c));
    uint32_t m = 0u;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      m = __vmaxu2(m, v[c].x & 0x7fff7fffu);
      m = __vmaxu2(m, v[c].y & 0x7fff7fffu);
      m = __vmaxu2(m, v[c].z & 0x7fff7fffu);
      m = __vmaxu2(m, v[c].w & 0x7fff7fffu);
    }
    const uint32_t amax_bits =
        umax32(m & 0xffffu, m >> 16); // the larger halfword = the group amax bits
    const int e = mx_exponent_bf16_value(__uint_as_float(amax_bits << 16));
    const float mul = mx_scale_mul(e);
    const uint32_t mask = qmx_payload_mask(e);
    uint32_t out[8];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const uint32_t w[4] = {v[c].x, v[c].y, v[c].z, v[c].w};
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const uint32_t p0 =
            e4m3x2_from_f32(__fmul_rn(bf16_lo(w[2 * h]), mul), __fmul_rn(bf16_hi(w[2 * h]), mul));
        const uint32_t p1 = e4m3x2_from_f32(__fmul_rn(bf16_lo(w[2 * h + 1]), mul),
                                            __fmul_rn(bf16_hi(w[2 * h + 1]), mul));
        out[2 * c + h] = (p0 | (p1 << 16)) & mask;
      }
    }
    const uint32_t dst = smem_u32(smem + kRoutedXqOff) + uint32_t(tid) * 32u;
    sts_128(dst, make_uint4(out[0], out[1], out[2], out[3]));
    sts_128(dst + 16u, make_uint4(out[4], out[5], out[6], out[7]));
    reinterpret_cast<uint16_t *>(smem + kXqScaleOff)[tid] =
        uint16_t(ue8m0_byte_to_bf16_bits(mx_scale_byte(e)));
  }
  consumer_sync();
}

// the B fragments + scale bits of ONE K-page p for this warp's 7
// groups (N = 1: lanes 0..3 hold column 0, every other lane zeros; the scale as FP32 bits on the
// (lane & 3) == 0 lanes), loaded per page inside the ROLLED page loop
// (they depend only on the token row and the K group, never on the streamed weight tile, so a
// reload returns the same bits). The routed (kRoutedXqOff) and the shared (kXqOff, token row 0)
// staged rows use the same compact layout and the same compact scale table.
__device__ __forceinline__ void gu_cache_page(uint32_t act_s, uint32_t scl_s, int p, int warp,
                                              int lane, uint32_t (&b0)[7], uint32_t (&b1)[7],
                                              uint32_t (&sx)[7]) {
#pragma unroll
  for (int i = 0; i < 7; ++i) {
    const int ag = p * kGuPageGroups + warp * 7 + i;
    b0[i] = b1[i] = sx[i] = 0u;
    if (lane < 4) {
      b0[i] = lds_u32(act_s + uint32_t(ag) * 32u + uint32_t(lane) * 4u);
      b1[i] = lds_u32(act_s + uint32_t(ag) * 32u + uint32_t(lane) * 4u + 16u);
    }
    if ((lane & 3) == 0)
      sx[i] = lds_u16(scl_s + uint32_t(ag) * 2u) << 16;
  }
}

// One GU page (16 rows x 1792 K): this warp's 7 groups; A fragments + the raw UE8M0 scale pair
// (rows g8 / g8 + 8 -> gate / up of the same channel) are loaded, the slot is released, then the
// zero-C QMMA + exact-scale FMA chain in ascending group order.
template <bool Shared>
__device__ __forceinline__ void
gu_page(RingConsumer &cons, uint32_t page_s, const uint32_t (&b0)[7], const uint32_t (&b1)[7],
        const uint32_t (&bs)[7], int warp, int lane, float (&run)[4]) {
  constexpr uint32_t kScaleOff = page_scale_off(1, kGuPageGroups);
  uint4 a[7];
  uint32_t sw[7];
#pragma unroll
  for (int i = 0; i < 7; ++i) {
    const int g = warp * 7 + i;
    a[i] = lds_128(page_s + uint32_t(g) * kFragBytes + uint32_t(lane) * 16u);
    sw[i] = ue8m0_pair_to_bf16x2(
        lds_u16(page_s + kScaleOff + uint32_t(g) * 16u + uint32_t(lane >> 2) * 2u));
  }
  cons.release(lane);
  if constexpr (Shared && kQ > 1) {
#pragma unroll
    for (int i = 0; i < 7; ++i)
      mx_accumulate(a[i], sw[i], b0[i], b1[i], bs[i], run);
  } else {
    mx_accumulate_n1_batch<7>(a, sw, b0, b1, bs,
                              run); // 7 back-to-back QMMAs, then the ascending FMA chain
  }
}

// ---- Routed and shared GATE_UP
// ------------------------------------------------------------------------- Routed GU worker: one
// of twelve workers for one selection, three/four tiles = 24/32 channels, N = 1.  The forty-eight
// workers spread the 640 routed GU pages beyond the measured bandwidth plateau without duplicating
// a page. Shared workers own one tile / eight channels of slot 384 and use the live N = 1 column
// for this draft form. Per tile: 4 pages, warp w accumulates groups 7 w .. 7 w + 6 of each page in
// FP32; fold 0 + p0 + ... + p7 in fixed order; gate = B(fold), up = B(fold) (ONE BF16 each);
// g = min(gate, 7), u = clamp(up, -7, 7); t = RN(u + 1) in FP32 (NO BF16); a =
// RN(RN(g sigma(RN(1.702 g))) t) FP32 -- routed: stored as FP32 to kActRouted (no BF16, no route
// weight); shared: ONE BF16 at a_s. The two epilogues differ in exactly that one `if
// constexpr (Shared)` rounding.
template <bool Shared, int RoutedTiles = kMaxRoutedGuTiles>
__device__ __forceinline__ void gate_up_slab(RingConsumer &cons, const MoeArgsMx &a, uint8_t *arena,
                                             uint32_t epoch, int cta, uint8_t *smem, int tid,
                                             int lane, int warp) {
  (void)epoch;
  constexpr int kTiles = Shared ? kSharedGuTiles : RoutedTiles; // shared 2; routed 3 or 4
  constexpr int kRows = kTiles * 16;
  constexpr int kChannels = kTiles * 8;
  constexpr int kTokens = Shared ? kQ : 1;
  const int t0 = Shared ? 0 : gu_token(cta);
  const int sel = Shared ? kTopExperts : gu_selection(cta);
  const int first_ch = Shared ? shared_gu_role(cta) * kChannels : gu_first_tile(cta) * 8;
  const uint32_t act_s = smem_u32(smem + (Shared ? kXqOff : kRoutedXqOff));
  const uint32_t scl_s = smem_u32(smem + kXqScaleOff);
  float *fold = reinterpret_cast<float *>(smem + kFoldOff);
  // the K-page loop is ROLLED (one page body in the instruction stream instead of four
  // unrolled bodies + a 4-page register cache): page p's B fragments are re-loaded from the staged
  // row right before its FULL wait (same words, same order of the FP32 chain: pages ascending,
  // groups ascending inside gu_page -> bit-identical run values).
  static_assert(kQ == 1, "COLD-ICACHE rolled GU page loop: N = 1 B fragments");
#pragma unroll 1
  for (int tile = 0; tile < kTiles; ++tile) {
    float run[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
    for (int p = 0; p < kGuPages; ++p) {
      uint32_t b0[7], b1[7], bs[7];
      gu_cache_page(act_s, scl_s, p, warp, lane, b0, b1, bs);
      const uint32_t page_s = cons.acquire();
      gu_page<Shared>(cons, page_s, b0, b1, bs, warp, lane, run);
    }
    if ((lane & 3) == 0) {
      // Interleave each live-column gate/up pair.  The same lane owns both values, the
      // destination is naturally 8-B aligned, and the epilogue consumes the pair
      // with one vector load while retaining the original warp-fold order.
      float *dst = fold + warp * kRows + tile * 16 + 2 * (lane >> 2);
      *reinterpret_cast<float2 *>(dst) = make_float2(run[0], run[2]);
    }
  }
  consumer_sync();
  if (tid < kTokens * kChannels) {
    const int tok = tid / kChannels, ch = tid % kChannels, row = (ch / 8) * 16 + ch % 8;
    // the eight warp partials of gate and of up in a fixed depth-3 tree ((p0 + p1) + (p2
    // + p3)) + ((p4 + p5) + (p6 + p7)) (FP32, any association of the complete-K sum) --
    // three dependent adds instead of eight before the BF16 at gu.
    float pg[kConsumerWarps], pu[kConsumerWarps];
#pragma unroll
    for (int w = 0; w < kConsumerWarps; ++w) {
      if constexpr (Shared && kQ > 1) {
        const int off = (w * kQCap + tok) * kRows + row;
        pg[w] = fold[off];
        pu[w] = fold[off + 8];
      } else {
        const int off = w * kRows + (ch >> 3) * 16 + 2 * (ch & 7);
        const float2 gu = *reinterpret_cast<const float2 *>(fold + off);
        pg[w] = gu.x;
        pu[w] = gu.y;
      }
    }
    static_assert(kConsumerWarps == 8, "depth-3 gate / up fold tree");
    float gate = __fadd_rn(__fadd_rn(__fadd_rn(pg[0], pg[1]), __fadd_rn(pg[2], pg[3])),
                           __fadd_rn(__fadd_rn(pg[4], pg[5]), __fadd_rn(pg[6], pg[7])));
    float up = __fadd_rn(__fadd_rn(__fadd_rn(pu[0], pu[1]), __fadd_rn(pu[2], pu[3])),
                         __fadd_rn(__fadd_rn(pu[4], pu[5]), __fadd_rn(pu[6], pu[7])));
    gate = round_bf16(gate); // exactly ONE BF16 at gate
    up = round_bf16(up);     // exactly ONE BF16 at up
    const float g = fminf(gate, 7.0f), u = fminf(fmaxf(up, -7.0f), 7.0f);
    const float tu = __fadd_rn(u, 1.0f); // FP32 (u + 1): no round_bf16
    const float act =
        __fmul_rn(__fmul_rn(g, sigmoid_f32(__fmul_rn(1.702f, g))), tu); // SwiGLU-OAI, FP32 chain
    if constexpr (Shared) {
      reinterpret_cast<uint16_t *>(arena + arena::kAct)[(t0 + tok) * kSharedF + first_ch + ch] =
          f32_to_bf16_bits(act); // ONE BF16 at a_s
    } else {
      // Routed FP32 a published as a self-tagged b64 record {a bits, epoch} (single-copy atomic:
      // the record IS the publication; no BF16, no route weight). Thread ch uniquely
      // owns record [sel][first_ch + ch].
      static_assert(kQ == 1,
                    "routed activation records are [selection][channel] for the single token");
      uint64_t *dst = reinterpret_cast<uint64_t *>(arena + arena::kActRouted) +
                      size_t(sel) * kRoutedF + first_ch + ch;
      st_relaxed_gpu_b64(dst, uint64_t(__float_as_uint(act)) | (uint64_t(epoch) << 32));
    }
  }
  if constexpr (Shared) {
    consumer_sync(); // fold readers retire; every a_s store precedes the release
    if (tid == 0)
      Counter::at(arena, kCntGuShared).arrive(0, true);
  }
  // no trailing rendezvous. The routed activation records publish themselves
  // (epoch-tagged b64); the only fold readers are lanes 0..15 of warp 0, and the next fold-region
  // writer of this CTA (the Down warp stages in down_expert_slice) writes only after the
  // post-staging consumer barrier there, which warp 0 reaches after these reads in program order
  // (WAR edge).
}

// ---- Activation quantizer + routed DOWN: expert worker (selection s, owner slice Y)
// ------------------------------------------ After twenty GU publishers complete selection s,
// consumer warps 0 / 1 Qmx32 its FP32 row (one K half each, in-warp) into one staged [336] row +
// ten scales. The worker consumes seven 64-row pages for Y; warp = 2*tile + K-half, fold (0+p0)+p1
// is the FP32 local-F partial, and 22 FP32 records per cp go to owner Y.  The per-expert BF16
// remains after the complete-F cross-rank sum in owner_poll_sum. One expert worker stages only its
// selected expert row. Selection s has twenty disjoint GU publishers, so its twenty-eight Down
// workers can start independently after counter line kCntGuTok0+s reaches 20*epoch. The staged row
// always occupies row zero; `s` remains only the arena source and inbox component id. K-HALF
// consumer warp h (h = 0, 1), after its own A-HOIST page loads, polls the 160 epoch-tagged FP32
// activation records of K half h of selection s (groups 5 h .. 5 h + 4; lane L owns channel 32 g +
// L of every group, i.e. one coalesced 256-B load = two whole record lines per group, ten lines per
// poll round per warp, 20 lines per CTA round), then forms Qmx32 of each of its five 32-groups
// in-warp: amax = the warp max of |a| (redux.sync on the FP32 bit pattern of the non-negative |a|,
// which orders like the value), e = mx_exponent_f32_value(amax), payload byte = E4M3 RN-sat of RN(a
// 2^-e) masked by the inclusive zero flush, scale = the exact BF16 bits of 2^(byte - 127) -- the
// identical Qmx rule on the identical FP32 values (no BF16 anywhere, no route weight). The staged
// operand lives in row 0 of kDownActOff ( payload byte 32 g + L written by lane L of warp h;
// kDownAScaleOff + 2 g written by lane 0 of warp h): warps 0 and 1 write disjoint groups, and the
// consumer barrier in down_expert_slice orders these stores before every B-fragment load. The GU ->
// Down hop needs no FP32 staging row and one consumer barrier. STAGE-8W (this the routed Qmx32
// staging is spread over ALL eight consumer warps instead of stager warps 0 / 1 x five groups: warp
// w owns group w, and warps 0 / 1 also own groups 8 / 9 (ten groups = 32 channels each on the
// GLOBAL F axis of this rank's slice). Lane L of warp w polls record [s][32 g + L] (one coalesced
// 256-B line pair per group, the same per-CTA poll set as before) and the warp forms Qmx32 of its
// group in-warp: amax = the warp max of |a| (redux.sync on the FP32 bit pattern of the non-negative
// |a|), e = mx_exponent_f32_value(amax), payload byte = E4M3 RN-sat of RN(a 2^-e) masked by the
// inclusive zero flush, scale = the exact BF16 bits of 2^(byte - 127) -- the identical Qmx rule on
// the identical FP32 values, written to the same staged bytes (payload 32 g + L by lane L, scale
// word g by lane 0; warps own disjoint groups). Each warp quantizes at most two groups after its
// last record lands instead of five, so the post-poll staging chain before the consumer barrier is
// 1-2 group steps long.
__device__ __forceinline__ const uint64_t *down_act_src(uint8_t *arena, int s, int lane) {
  return reinterpret_cast<const uint64_t *>(arena + arena::kActRouted) + size_t(s) * kRoutedF +
         lane;
}
constexpr int kStageGroupsMax = (kRoutedFGroups + kConsumerWarps - 1) / kConsumerWarps; // 2
static_assert(kRoutedFGroups <= 2 * kConsumerWarps && kRoutedFGroups > kConsumerWarps,
              "groups w and w + 8: one or two per warp");
// the first poll round (this warp's one or two record loads) is issued by the caller
// BEFORE its own Down page FULL wait (the loads complete during that wait); this routine checks
// their tags, re-polls only stale records and quantizes. A record observed with this call's epoch
// carries this call's FP32 a (single-copy atomic b64); stale ones are re-read. A warp without a
// second group holds a ready dummy word (tag = epoch) that is never quantized.
__device__ __forceinline__ void down_act_issue(const uint64_t *src, int warp, uint32_t epoch,
                                               uint64_t &r0, uint64_t &r1) {
  r0 = ld_relaxed_gpu_b64(src + 32 * warp);
  r1 = warp + kConsumerWarps < kRoutedFGroups
           ? ld_relaxed_gpu_b64(src + 32 * (warp + kConsumerWarps))
           : (uint64_t(epoch) << 32);
}
__device__ __forceinline__ void down_stage_routed_8w(const uint64_t *src, uint64_t r0, uint64_t r1,
                                                     uint32_t epoch, uint8_t *smem, int lane,
                                                     int warp) {
  const bool two = warp + kConsumerWarps < kRoutedFGroups; // warp-uniform
  for (;;) {
    const bool ready = uint32_t(r0 >> 32) == epoch && uint32_t(r1 >> 32) == epoch;
    if (__all_sync(0xffffffffu, ready))
      break; // paced by its own loads
    if (uint32_t(r0 >> 32) != epoch)
      r0 = ld_relaxed_gpu_b64(src + 32 * warp);
    if (two && uint32_t(r1 >> 32) != epoch)
      r1 = ld_relaxed_gpu_b64(src + 32 * (warp + kConsumerWarps));
  }
  uint8_t *payload = smem + kDownActOff; // staged row 0: [10 group][32] E4M3 payload bytes
  // group g's 32 payload bytes are staged in m16n8k32 B-fragment order
  // (channel k = lane L of the group
  // -> byte 8 ((k & 15) >> 2) + 4 (k >> 4) + (k & 3): lane q's {b0, b1} words are the adjacent 8
  // bytes at 8 q), and the group scale is staged as the FP32 bits of 2^(byte - 127) (the BF16
  // scale word << 16), so the post-barrier operand cache is ten LDS.64 +
  // three broadcast loads with no select / shift.
  uint32_t *scale_f32 =
      reinterpret_cast<uint32_t *>(smem + kDownAScaleOff); // [10] FP32 bits of 2^(byte - 127)
  const int frag_pos = 8 * ((lane & 15) >> 2) + 4 * (lane >> 4) + (lane & 3);
  // both group maxima are issued back to back before the (rolled, 1-2 step) group body;
  // the second word / maximum ride a one-step register shift (w0 <- w1, m0 <- m1). A one-group
  // warp's dummy word is reduced but never quantized (loop bound).
  uint64_t w0 = r0;
  const uint64_t w1 = r1;
  const auto gmax = [](uint64_t w) -> uint32_t {
    return __reduce_max_sync(0xffffffffu, __float_as_uint(fabsf(__uint_as_float(uint32_t(w)))));
  };
  uint32_t m0 = gmax(w0);
  const uint32_t m1 = gmax(w1);
#pragma unroll 1
  for (int g = warp; g < kRoutedFGroups; g += kConsumerWarps) {
    const float v = __uint_as_float(uint32_t(w0)); // the FP32 routed a (record payload bits)
    const float amax = __uint_as_float(m0);
    const int e = mx_exponent_f32_value(amax);
    const uint32_t byte = e4m3_from_f32(__fmul_rn(v, mx_scale_mul(e))) & qmx_payload_mask(e);
    payload[g * 32 + frag_pos] = uint8_t(byte); // channel 32 g + lane, B-fragment order (DOWN-DIET)
    if (lane == 0)
      scale_f32[g] = uint32_t(ue8m0_byte_to_bf16_bits(mx_scale_byte(e)))
                     << 16; // exact 2^(byte - 127) as FP32 bits
    w0 = w1;
    m0 = m1;
  }
}


// Routed Down expert worker: CTA maps to selection s and four consecutive global output pages of
// exactly that expert. Every page derives its owner Y and local cp and writes the same FP32 inbox1
// component (selection slot s) as before; the cross-rank BF16 boundary remains in owner_poll_sum.
// consumer warp w owns page j = w >> 1 and its 32-row half h = w & 1
// (tiles 2 h, 2 h + 1) over the COMPLETE local K (ten groups), so a warp's FP32 run is already the
// complete local-F partial of its 32 rows: no cross-warp K-half fold, no fold barrier. Warp w waits
// for ITS page (FULL wait of item + j; stager warps 0 / 1 also wait for pages 1..3 before polling,
// as Q = 8 does; the four Down pages are the last items of this CTA's ring, so no producer ever
// waits on their EMPTY phase and they are not released). Stager warps 0 / 1 (page 0) poll K half w
// and quantize it in-warp (STAGE-8W: down_stage_routed_8w, every warp one or two groups); one
// consumer barrier publishes the staged operand; every warp then contracts its 2 tiles x 10 groups
// (ascending group order, one FP32 chain per row) and emits its 11 HALF-RECORDS from a warp-private
// stage (__syncwarp).
__device__ __forceinline__ void down_expert_slice(RingConsumer &cons, const MoeArgsMx &a,
                                                  uint8_t *arena, uint32_t epoch, int cta,
                                                  uint8_t *smem, int tid, int lane, int warp) {
  constexpr int t = 0;
  const int s = expert_selection(cta), first_page = down_first_page(cta);
  const int j = warp >> 1, h = warp & 1;
  static_assert(kConsumerWarps == 2 * 4 && kDownPageTiles == 4,
                "eight warps = four pages x two 32-row halves");
  constexpr uint32_t kDownScaleOff = page_scale_off(kDownPageTiles, kRoutedFGroups);
  const uint64_t *act_src = down_act_src(arena, s, lane);
  // the inbox1 destination of this lane's record (owner Y = page / 7,
  // cp = page % 7, record h * 11 + lane) depends only on the CTA, the warp and the lane, so the
  // indexed peers[Y] load and the offset are formed here, before any wait.
  uint8_t *rec_dst = nullptr;
  {
    const int page = first_page + j, Y = page / kDownPagesPerSlice, cp = page % kDownPagesPerSlice;
    if (lane < kRsRecPerHalf)
      rec_dst =
          a.peers[Y] + arena::moe_inbox1_off(epoch, a.rank, cp, t, s, h * kRsRecPerHalf + lane);
  }
  // every warp issues its first record poll round (ACT-PREISSUE) right before the FULL
  // wait of ITS OWN page (warp w -> page j = w >> 1, as every non-stager warp did before), then
  // polls / quantizes its one or two groups.
  uint64_t act_r0, act_r1;
  down_act_issue(act_src, warp, epoch, act_r0, act_r1);
  const uint32_t page_s = cons.acquire_at(uint32_t(j)); // FULL wait of this warp's own page
  // the A fragments + UE8M0 scale pairs of BOTH of this warp's tiles
  // (2 h, 2 h + 1) depend only on the landed page (read-only after the FULL wait above), never on
  // the routed activations, so they are read into registers HERE -- while the activation records
  // are still being polled -- instead of after the staging barrier. The post-barrier critical path
  // is then the staged-operand B loads + 20 back-to-back zero-C QMMAs + the four FP32 row chains
  // (one per tile row pair).
  uint4 af[2][kRoutedFGroups];
  float sal[2][kRoutedFGroups],
      sah[2][kRoutedFGroups]; // the exact FP32 2^(s - 127) of rows g8 / g8 + 8
#pragma unroll
  for (int T = 0; T < 2; ++T) {
#pragma unroll
    for (int g = 0; g < kRoutedFGroups; ++g) {
      const int tg = (2 * h + T) * kRoutedFGroups + g;
      af[T][g] = lds_128(page_s + uint32_t(tg) * kFragBytes + uint32_t(lane) * 16u);
      ue8m0_pair_to_f32x2(
          lds_u16(page_s + kDownScaleOff + uint32_t(tg) * 16u + uint32_t(lane >> 2) * 2u),
          sal[T][g], sah[T][g]);
    }
  }
  down_stage_routed_8w(act_src, act_r0, act_r1, epoch, smem, lane,
                       warp); // groups warp (+ 8): poll + in-warp Qmx32 + staging
  consumer_sync();            // the staged payload / scale stores precede every B-fragment load
  // Staged N = 1 operand (B fragments of column 0 on lanes 0..3, zeros elsewhere; the scale as FP32
  // bits on (lane & 3) == 0): every lane issues the same LDS (lanes with equal lane & 3 read the
  // same words -- a broadcast) and keeps the value only where it is live, so the ten-group cache
  // carries no divergent branch (the identical words the predicated loads produced). DOWN-DIET:
  // every lane loads the column-0 words of its lane & 3 (lanes >= 4 thus carry copies of column 0
  // in the dead B columns 1..7, which only feed the never-read D columns 1..7: column 0 of D --
  // d[0] / d[2] of the (lane & 3) == 0 lanes, the only values staged below -- depends on B column 0
  // alone) and every lane holds the ten group scales (only the (lane & 3) == 0 lanes' FMA chains
  // are ever read). Ten LDS.64 + LDS.128 / LDS.128 / LDS.64 instead of 30 loads + 30 selects + 10
  // shifts.
  static_assert(kRoutedFGroups == 10 && (kDownAScaleOff & 15u) == 0u && (kDownActOff & 7u) == 0u,
                "staged operand layout");
  uint32_t b0[kRoutedFGroups], b1[kRoutedFGroups];
  float sg[kRoutedFGroups];
  {
    const uint32_t act_s = smem_u32(smem + kDownActOff), ascl_s = smem_u32(smem + kDownAScaleOff);
#pragma unroll
    for (int g = 0; g < kRoutedFGroups; ++g) {
      const uint2 v = lds_64(act_s + uint32_t(g) * 32u + uint32_t(lane & 3) * 8u);
      b0[g] = v.x;
      b1[g] = v.y;
    }
    const uint4 s03 = lds_128(ascl_s), s47 = lds_128(ascl_s + 16u);
    const uint2 s89 = lds_64(ascl_s + 32u);
    sg[0] = __uint_as_float(s03.x);
    sg[1] = __uint_as_float(s03.y);
    sg[2] = __uint_as_float(s03.z);
    sg[3] = __uint_as_float(s03.w);
    sg[4] = __uint_as_float(s47.x);
    sg[5] = __uint_as_float(s47.y);
    sg[6] = __uint_as_float(s47.z);
    sg[7] = __uint_as_float(s47.w);
    sg[8] = __uint_as_float(s89.x);
    sg[9] = __uint_as_float(s89.y);
  }
  // Both tiles' 20 zero-C QMMAs issue back to back, then each row's FP32 chain runs in ascending
  // group order (one fmaf sequence per row). Warp-private stage [kFoldOff + 128 w, + 128): f32 [32
  // rows] of this warp's half; lanes (lane & 3) == 0 write rows g8, g8 + 8 of tile 2 h (half rows
  // 0..15) and of tile 2 h + 1 (half rows 16..31): eight writer lanes x four disjoint words.
  // __syncwarp orders them before the eleven record lanes read three words each.
  float *stage = reinterpret_cast<float *>(smem + kFoldOff) + warp * 32;
  static_assert(kConsumerWarps * 32 * 4 <= kFoldBytes, "eight warp stages fit the fold region");
  float d0[2][kRoutedFGroups], d2[2][kRoutedFGroups];
#pragma unroll
  for (int T = 0; T < 2; ++T) {
#pragma unroll
    for (int g = 0; g < kRoutedFGroups; ++g) {
      float d[4];
      qmma_zero(d, af[T][g], b0[g], b1[g]);
      d0[T][g] = d[0];
      d2[T][g] = d[2];
    }
  }
#pragma unroll
  for (int T = 0; T < 2; ++T) {
    float run0 = 0.f, run2 = 0.f;
#pragma unroll
    for (int g = 0; g < kRoutedFGroups; ++g) {
      run0 = fmaf(d0[T][g], sal[T][g] * sg[g],
                  run0); // the identical fmaf(d, RN(sa sg), run) sequence (sa sg exact)
      run2 = fmaf(d2[T][g], sah[T][g] * sg[g], run2);
    }
    if ((lane & 3) == 0) {
      const int g8 = lane >> 2;
      stage[16 * T + g8] = run0;
      stage[16 * T + 8 + g8] = run2;
    }
  }
  __syncwarp();
  if (lane < kRsRecPerHalf) {
    const int rec = h * kRsRecPerHalf + lane;
    uint32_t w[3];
#pragma unroll
    for (int q = 0; q < 3; ++q) {
      w[q] = 0u;
      if (rs_rec_live(rec, q))
        w[q] = __float_as_uint(stage[3 * lane + q]); // only this warp's 32 words are read
    }
    st_rec(rec_dst, w[0], w[1], w[2], epoch); // destination formed before the waits
  }
}

// ---- Shared DOWN: CTA 16 + Y owns the shared expert's output slice Y for ALL kQ tokens (N =
// 8 QMMA, tokens < kQ live) ----- Staging: after the 20 shared GU CTAs arrived, 2 kQ x 10 threads
// quantize the BF16 a_s rows with Qmx (exact BF16 rule, payload mask) into rows [kQ][336] + the
// transposed u16 scale table [10 group][kQCap tok]. 7 pages of slot 384; the same warp = (tile, K
// half) split and (0 + p0) + p1 fold; slot-4 FP32 records per token to owner Y.
__device__ __forceinline__ void down_cache_shared(uint32_t act_s, uint32_t scl_s, int g0, int lane,
                                                  uint32_t (&b0)[5], uint32_t (&b1)[5],
                                                  uint32_t (&sb)[5]) {
#pragma unroll
  for (int i = 0; i < 5; ++i) {
    const int g = g0 + i;
    act_frag(act_s, kMoeActQRowStride, uint32_t(g) * 32u, lane, b0[i], b1[i]);
    sb[i] = lds_u32(scl_s + uint32_t(g) * 16u + uint32_t(lane & 3) * 4u);
  }
}
__device__ __forceinline__ void down_page_shared(RingConsumer &cons, uint32_t page_s,
                                                 const uint32_t (&b0)[5], const uint32_t (&b1)[5],
                                                 const uint32_t (&sb)[5], int tile, int g0,
                                                 int lane, float (&run)[4]) {
  constexpr uint32_t kScaleOff = page_scale_off(kDownPageTiles, kRoutedFGroups);
  uint4 a[5];
  uint32_t sw[5];
#pragma unroll
  for (int i = 0; i < 5; ++i) {
    const int tg = tile * kRoutedFGroups + g0 + i;
    a[i] = lds_128(page_s + uint32_t(tg) * kFragBytes + uint32_t(lane) * 16u);
    sw[i] = ue8m0_pair_to_bf16x2(
        lds_u16(page_s + kScaleOff + uint32_t(tg) * 16u + uint32_t(lane >> 2) * 2u));
  }
  cons.release(lane);
#pragma unroll
  for (int i = 0; i < 5; ++i)
    mx_accumulate(a[i], sw[i], b0[i], b1[i], sb[i], run);
}

__device__ __forceinline__ void down_shared_slice(RingConsumer &cons, const MoeArgsMx &a,
                                                  uint8_t *arena, uint32_t epoch, int cta,
                                                  uint8_t *smem, int tid, int lane, int warp) {
  const int Y = cta - kSharedCtaBase;
  if (tid == 0)
    counter_spin8(arena, kCntGuShared, uint32_t(kSharedGuCtas) * epoch);
  consumer_sync();
  if (tid < 2 * kQ * kSharedFGroups) {
    const int q = tid >> 1, half = tid & 1;
    const int t = q / kSharedFGroups, g = q % kSharedFGroups;
    const uint4 *src =
        reinterpret_cast<const uint4 *>(arena + arena::kAct + (size_t(t) * kSharedF + g * 32) * 2);
    const uint4 v[2] = {src[2 * half], src[2 * half + 1]};
    qmx_group32_bf16_pair(v, smem + kDownActOff + t * kMoeActQRowStride + g * 32,
                          reinterpret_cast<uint16_t *>(smem + kDownAScaleOff) + g * kQCap + t, tid);
  }
  consumer_sync();
  const uint32_t act_s = smem_u32(smem + kDownActOff), scl_s = smem_u32(smem + kDownAScaleOff);
  const int tile = warp >> 1, g0 = (warp & 1) * 5;
  uint32_t b0[5], b1[5], sb[5];
  down_cache_shared(act_s, scl_s, g0, lane, b0, b1, sb);
#pragma unroll 1
  for (int p = 0; p < kDownPagesPerSlice; ++p) {
    float *fold = reinterpret_cast<float *>(smem + kFoldOff + (p & 1) * kSharedDownFoldBankBytes);
    const uint32_t page_s = cons.acquire();
    float run[4] = {0.f, 0.f, 0.f, 0.f};
    down_page_shared(cons, page_s, b0, b1, sb, tile, g0, lane, run);
    store_partial8(fold, 16, warp, 0, lane, run);
    consumer_sync(); // fold complete
    for (int i = tid; i < kQ * kRsRecPerTok; i += kConsumerThreads) {
      const int t = i / kRsRecPerTok, rec = i % kRsRecPerTok;
      uint32_t w[3];
#pragma unroll
      for (int q = 0; q < 3; ++q) {
        const int r = rs_rec_row(rec, q), tl = r >> 4,
                  rr = r & 15; // HALF-RECORDS row map (same as the routed writers)
        float val = 0.f;
        if (rs_rec_live(rec, q)) {
          const float p0 = fold[((2 * tl) * kQCap + t) * 16 + rr];
          const float p1 = fold[((2 * tl + 1) * kQCap + t) * 16 + rr];
          val = __fadd_rn(__fadd_rn(0.f, p0), p1);
        }
        w[q] = __float_as_uint(val);
      }
      st_rec(a.peers[Y] + arena::moe_inbox1_off(epoch, a.rank, p, t, kTopExperts, rec), w[0], w[1],
             w[2], epoch);
    }
    // p+1 writes the other bank; its fold-ready barrier retires these readers before p+2 reuses
    // this bank.
  }
}

// ---- DOWN tails + combine (OWNER): CTA 16 t + 9 + part, part = cp = one 64-row page of this
// rank's 448 owned columns ------ 110 threads = 5 components x 22 records poll the 16 source ranks'
// records of (cp, slot, rec) together, fold them through a fixed FP32 tree ((i, i + 8), then 4, 2,
// 1 -- the cross-rank F combination in FP32, any association) and round ONCE per component: v_e
// (slots 0..3) and v_s (slot 4). After one rendezvous every row forms r = B(sum_k RN(w_k v_k))
// (FP32 products and sum in selection order, the ONLY place Route.w is read), hidden = B(RN(r +
// v_s)), output = B(RN(hidden + residual_out)). The 32 packed hidden pairs are formed once, written
// both to the local output and a phase-later shared cache, then one CTA rendezvous publishes that
// cache to the 165 peer-record writers. Thus the 15 peers receive the exact same hidden bytes
// without re-combining for every destination. Eleven BF16 hidden records go to each peer in
// cyclic destination order.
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
        ld_rec(base + src * stride, lo[src], hi[src]); // paced by its own loads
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
  a0 = round_bf16(t0[0]); // ONE BF16 per component after the complete F sum
  a1 = round_bf16(t1[0]);
  a2 = round_bf16(t2[0]);
}

__device__ __forceinline__ void owner_token(const MoeArgsMx &a, uint8_t *arena, uint32_t epoch,
                                            int t, int part, uint8_t *smem, int tid) {
  const Route &R = *reinterpret_cast<const Route *>(smem + kRouteOff);
  float *comp = reinterpret_cast<float *>(
      smem + kOwnerSumOff); // f32 [5 component][64 rows] of this part's page
  const int lane = tid & 31;
  Counter::at(arena, kCntNorm).wait(tid, uint32_t(kQ) * epoch); // residual_out row t of this rank
  const int cp = part;
  const int row0 = part * kDownRowsPerPage; // slice-local rows [row0, row0 + 64)
  const int col0 = a.rank * kOwnerRows;
  constexpr int kPairs = kDownRowsPerPage / 2; // 32 BF16 pairs per part
  static_assert(kPairs == 32, "OWNER-SHFL: lane L of every warp forms hidden pair L");
  uint32_t rw = 0u;
  if (tid < kPairs)
    rw = *reinterpret_cast<const uint32_t *>(a.residual_out + size_t(t) * kH + col0 + row0 +
                                             2 * tid);
  // the all-gather record destination of this thread (peer = (rank + 1
  // + remote) & 15, record finalize_rec0(part) + rec_local) depends only on the rank, the part and
  // tid, so it is formed here, before the inbox1 poll.
  static_assert((kWorld & (kWorld - 1)) == 0, "cyclic peer order requires a power-of-two world");
  const int remote = tid >> 4, rec_local = tid & 15;
  const bool ag_writer = remote < kWorld - 1 && rec_local < kAgRecPerPage;
  uint8_t *ag_dst = nullptr;
  if (ag_writer)
    ag_dst = a.peers[(a.rank + 1 + remote) & (kWorld - 1)] +
             arena::moe_inbox2_off(epoch, a.rank, t, finalize_rec0(part) + rec_local);
  if (tid < kTokSlots * kRsRecPerTok) {
    const int component = tid / kRsRecPerTok, rec = tid - component * kRsRecPerTok;
    constexpr size_t kSrcStride =
        arena::moe_inbox1_off(0, 1, 0, 0, 0, 0) - arena::moe_inbox1_off(0, 0, 0, 0, 0, 0);
    float v0, v1, v2;
    owner_poll_sum(arena + arena::moe_inbox1_off(epoch, 0, cp, t, component, rec), kSrcStride,
                   epoch, v0, v1, v2);
    const int local = rs_rec_row(rec, 0); // HALF-RECORDS row map (rows of record rec of this page)
    comp[component * kDownRowsPerPage + local] = v0;
    if (rs_rec_live(rec, 1))
      comp[component * kDownRowsPerPage + local + 1] = v1;
    if (rs_rec_live(rec, 2))
      comp[component * kDownRowsPerPage + local + 2] = v2;
  }
  consumer_sync();
  const float w0 = R.w[t][0], w1 = R.w[t][1], w2 = R.w[t][2],
              w3 = R.w[t][3]; // route weights: read here and nowhere else
  const auto merge_row =
      [&](int lr) -> float { // FP32 (r + v_s), rounded to BF16 by the caller's pack
    float routed = __fmul_rn(comp[lr], w0);
    routed = __fadd_rn(routed, __fmul_rn(comp[kDownRowsPerPage + lr], w1));
    routed = __fadd_rn(routed, __fmul_rn(comp[2 * kDownRowsPerPage + lr], w2));
    routed = __fadd_rn(routed, __fmul_rn(comp[3 * kDownRowsPerPage + lr], w3));
    routed = round_bf16(routed); // r = B(sum_k w_k v_k): ONE BF16
    return __fadd_rn(
        routed, comp[kTopExperts * kDownRowsPerPage + lr]); // + v_s, one BF16 at the pack = hidden
  };
  // EVERY consumer warp forms the part's 32 hidden pairs (lane L: rows 2 L, 2 L + 1,
  // the identical merge_row ops and order), so each all-gather writer gathers its record's three
  // pairs from its own warp by __shfl_sync -- no hidden_s smem stage and no second consumer
  // barrier. Warp 0 writes the local hidden / output columns.
  const int lr = 2 * lane;
  const uint32_t hpair = pack_bf16x2(merge_row(lr), merge_row(lr + 1)); // hidden = B(RN(r + v_s))
  if (tid < kPairs) {
    const size_t o = size_t(t) * kH + col0 + row0 + lr;
    *reinterpret_cast<uint32_t *>(a.hidden_states + o) = hpair;
    *reinterpret_cast<uint32_t *>(a.output + o) = // output = B(RN(hidden + residual_out))
        pack_bf16x2(__fadd_rn(bf16_lo(hpair), bf16_lo(rw)), __fadd_rn(bf16_hi(hpair), bf16_hi(rw)));
  }
  uint32_t w[3];
#pragma unroll
  for (int q = 0; q < 3; ++q) {
    const int pair = 3 * rec_local + q; // pair < 32 for live records; 0 (zero pad) otherwise
    const uint32_t v = __shfl_sync(0xffffffffu, hpair, pair & 31);
    w[q] = pair < kPairs ? v : 0u;
  }
  if (ag_writer)
    st_rec(ag_dst, w[0], w[1], w[2], epoch);
}

// ---- TAIL: CTA 16 t + 2 + part: the 15 remote owners' 11 records of page cp = part ->
// hidden_states / output columns -------- One padded half-warp per remote owner (lanes 11..15
// idle); owner o publishes peers in cyclic order (o + 1 + wave) & 15, so the inverse order is
// polled. output = B(RN(hidden + residual_out)) on the identical BF16 bytes every rank holds.
__device__ __forceinline__ void tail_token(const MoeArgsMx &a, uint8_t *arena, uint32_t epoch,
                                           int t, int part, int tid) {
  Counter::at(arena, kCntNorm).wait(tid, uint32_t(kQ) * epoch); // residual_out row t of this rank
  const int peer_group = tid >> 4, rec_lane = tid & 15;
  const bool ok = peer_group < kWorld - 1 && rec_lane < kAgRecPerPage;
  if (ok) {
    const int o = (a.rank - 1 - peer_group) & (kWorld - 1);
    const int rec = finalize_rec0(part) + rec_lane;
    const int c0 =
        part * kDownRowsPerPage + kRecElems * rec_lane; // owner-slice columns [c0, c0 + 6)
    const size_t col = size_t(o) * kOwnerRows + c0;
    const uint32_t *rp = reinterpret_cast<const uint32_t *>(a.residual_out + size_t(t) * kH + col);
    uint32_t *hp = reinterpret_cast<uint32_t *>(a.hidden_states + size_t(t) * kH + col);
    uint32_t *op = reinterpret_cast<uint32_t *>(a.output + size_t(t) * kH + col);
    uint32_t rw[3] = {0u, 0u, 0u};
#pragma unroll
    for (int q = 0; q < 3; ++q)
      if (c0 - part * kDownRowsPerPage + 2 * q < kDownRowsPerPage)
        rw[q] = rp[q];
    uint32_t w[3];
    wait_rec(arena + arena::moe_inbox2_off(epoch, o, t, rec), epoch, w[0], w[1], w[2]);
#pragma unroll
    for (int q = 0; q < 3; ++q) {
      if (kRecElems * rec_lane + 2 * q < kDownRowsPerPage) {
        hp[q] = w[q];
        op[q] = pack_bf16x2(__fadd_rn(bf16_lo(w[q]), bf16_lo(rw[q])),
                            __fadd_rn(bf16_hi(w[q]), bf16_hi(rw[q])));
      }
    }
  }
}

// Every weight byte of the call enters L2 only through the evict_first ring copies of the CTA that
// consumes it (no untagged bulk prefetch of the shared expert), so a call leaves no
// default-priority weight lines behind in L2 for the rest of the decode step. The token producers
// pass a timing gate (kCntRouterLanded = 96 x epoch, relaxed poll covering no data) before their
// xq-stamp poll.
__device__ __forceinline__ void router_landed_gate(uint8_t *arena, uint32_t epoch) {
  const Counter landed = Counter::at(arena, kCntRouterLanded);
  while (!landed.reached(uint32_t(kRouterCtas) * epoch)) {
  } // paced by its own load
}

// the routed activation records (kActRouted: [4 sel][320] b64 = 10,240 B, 80 lines) are
// the only mid-call hand-off lines that nothing touches before their writers (the routed GU
// epilogues, ~8 us): every other polled line (logit records, inbox1 / inbox2, stamps, counters) is
// first polled early in the call. Under the cold rotation they are HBM-cold, so a Down stager whose
// first poll reaches a line before its GU epilogue wrote it pays an HBM fill instead of an L2 hit.
// One bulk L2 prefetch of the region, issued after the entry barrier by the producer of TAIL CTA
// kTailCtaBase (idle until its shared GU stream), makes those lines L2-resident early. Pure
// prefetch of this state's own arena bytes (no data is read because of it, no cache-policy operand,
// nothing carried across calls).
constexpr uint32_t kActRoutedBytes = uint32_t(kTopExperts) * kRoutedF * 8u; // 10240
static_assert((arena::kActRouted & 15) == 0 && kActRoutedBytes % 16u == 0u,
              "bulk prefetch: 16-B aligned region and size");
__device__ __forceinline__ void act_records_l2_warm(uint8_t *arena) {
  prefetch_l2_bulk(arena + arena::kActRouted, kActRoutedBytes);
}

// ---- producer: the page sequence of CTA c (ONE thread: warp 8 lane 0)
// ------------------------------------------------------ Router job: the two router pages are
// already issued before entry; this producer resumes at item 2. Private coalesced NORM supplies n
// through generic shared stores and its consumer barrier; no arena-n copy remains. All token and
// router CTAs are expert workers: every producer waits on its local selected id, local<20 stages xq
// and streams eight GU pages, and every worker streams four consecutive Down pages for the same
// expert. Shared CTA: 8 GU pages (tiles 2 w, 2 w + 1 of slot 384); shared Down CTA: + 7 Down pages
// (slot 384, slice Y). Static: no waits.
__device__ __forceinline__ void producer_main(RingProducer &prod, const MoeArgsMx &a, int cta,
                                              uint8_t *smem, uint8_t *arena, uint32_t epoch,
                                              uint32_t sel_bar_s, uint32_t sel_all_bar_s,
                                              uint32_t xq_bar_s) {
  (void)sel_all_bar_s;
  const int rjob = router_job(cta);
  if (rjob >= 0) {
    // The two router pages were issued before entry synchronization. Producer
    // starts at item 2; its consumer starts at 0 and retires both router pages.
    {
      // behind the SAME gate as the shared producers
      // (kCntRouterLanded = 96 x epoch, relaxed poll, a pure scheduling edge covering no data),
      // this router CTA's otherwise idle TMA engine pulls 1/96 of the shared expert's GU region
      // (slot 384, 49,280 B; certain from entry, token-independent, copied through the 40 shared
      // CTAs' rings in this call) into L2, so the shared GU bytes reach HBM from 136 SMs. Pure
      // prefetch of this state's own page bytes: nothing is read because of it, no cache-policy
      // operand. SHGU-LOCAL-H1: a router CTA's producer issues its share when its OWN K-half-1
      // router page landed (FULL phase 0 of ring item 1, the page this same thread issued before
      // the entry barrier; a pure local timing trigger -- no byte of the page is read here, and
      // item 6, the next occupant of slot 1, is issued by this thread only later in program order).
      // Token producers keep the global gate.
      static_assert(1 < kRingSlots, "router K-half-1 page is ring item 1 in slot 1, phase 0");
      mbar_wait(prod.ring.full_s + 8u * 1u,
                0u); // a timing gate only, no shared-GU L2 prefetch
    }
    if (!is_expert_worker_cta(cta))
      return;

    const int t = gu_token(cta);
    // a routed GU worker's consumers form Qmx(n) from the CTA's
    // private n row (stage_xq_private); this producer neither polls the xq stamp nor copies the
    // arena xq row / raw scales (xq_bar is unused on router CTAs).
    const Route &R = *reinterpret_cast<const Route *>(smem + kRouteOff);
    mbar_wait(sel_bar_s, 0); // this worker's selected expert id is now in its local Route
    const int s = expert_selection(cta), expert = R.ids[t][s];
    const int l = expert_local(cta);
    if (is_routed_gu_cta(cta)) {
      const uint8_t *gslot =
          a.gu_pages + size_t(expert) * kGuExpertBytes; // worker l's p-th page at gu_page_pos(l, p)
      const int p0 =
          route_issue_pages(prod.item); // items 2..4 = GU pages 0..2 were issued by the ROUTE lane
      prod.item += uint32_t(p0);
#pragma unroll 1
      for (int p = p0; p < gu_tile_count(cta) * kGuPages; ++p) {
        prod.page(gslot + size_t(gu_page_pos(l, p)) * kGuPageBytes, kGuPageBytes);
      }
      gu_issued_arrive(arena, s); // this producer's last GU page is issued
    } else {
      gu_issued_wait(arena, s,
                     epoch); // Down-only pages queue behind selection s's GU stream
    }
    const uint8_t *dslot =
        a.down_pages +
        size_t(expert) * kDownExpertBytes; // worker l's p-th page at down_page_pos(l, p)
#pragma unroll 1
    for (int p = 0; p < kDownPagesPerWorker; ++p) {
      prod.page(dslot + size_t(down_page_pos(l, p)) * kDownPageBytes, kDownPageBytes);
    }
    return;
  }
  if (is_token_cta(cta)) {
    // every token CTA is a Down-only worker of selection 0 or 1
    // (static: no routed GU stream, no xq copy).
    constexpr int t = 0;
    static_assert(!is_routed_gu_cta(0) && !is_routed_gu_cta(kTokenCtas - 1),
                  "token CTAs are Down-only workers");
    router_landed_gate(arena,
                       epoch); // timing gate
    const Route &R = *reinterpret_cast<const Route *>(smem + kRouteOff);
    mbar_wait(sel_bar_s, 0);
    const int s = expert_selection(cta), expert = R.ids[t][s];
    const int l = expert_local(cta);
    gu_issued_wait(arena, s,
                   epoch); // Down-only pages queue behind selection s's GU stream
    const uint8_t *dslot =
        a.down_pages +
        size_t(expert) * kDownExpertBytes; // worker l's p-th page at down_page_pos(l, p)
#pragma unroll 1
    for (int p = 0; p < kDownPagesPerWorker; ++p) {
      prod.page(dslot + size_t(down_page_pos(l, p)) * kDownPageBytes, kDownPageBytes);
    }
    return;
  }
  if (is_shared_gu_cta(cta)) {
    // The shared-expert pages are certain from entry but feed nothing before the routed body;
    // issuing them at entry splits the HBM between them and the 96 router jobs' pages on the head's
    // critical path. The producer first waits until every router job reported its K-half-0 page
    // landed (kCntRouterLanded, relaxed poll: a pure scheduling edge, no data is read because of
    // it), so the shared stream queues right behind the router's second halves and fills the HBM
    // gap up to the routed stream.
    {
      const Counter landed = Counter::at(arena, kCntRouterLanded);
      while (!landed.reached(uint32_t(kRouterCtas) * epoch)) {
      } // paced by its own load
    }
    const int first_tile = shared_gu_role(cta) * kSharedGuTiles;
    const uint8_t *gbase = a.gu_pages + size_t(kSharedSlot) * kGuExpertBytes +
                           size_t(first_tile) * kGuPages * kGuPageBytes;
#pragma unroll 1
    for (int p = 0; p < kSharedGuTiles * kGuPages; ++p)
      prod.page(gbase + size_t(p) * kGuPageBytes, kGuPageBytes);
    if (is_shared_down_cta(cta)) {
      const int Y = cta - kSharedCtaBase;
      const uint8_t *dbase = a.down_pages + size_t(kSharedSlot) * kDownExpertBytes +
                             size_t(Y * kDownPagesPerSlice) * kDownPageBytes;
#pragma unroll 1
      for (int p = 0; p < kDownPagesPerSlice; ++p)
        prod.page(dbase + size_t(p) * kDownPageBytes, kDownPageBytes);
    }
  }
}

} // namespace moe
} // namespace m3
