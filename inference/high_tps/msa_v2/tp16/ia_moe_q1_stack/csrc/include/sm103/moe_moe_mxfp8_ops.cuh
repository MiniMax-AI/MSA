#pragma once

#include "moe_m3_mma.cuh"
#include "moe_m3_quant.cuh"

#include "moe_m3_sync.cuh"
namespace m3moe {
namespace moe {

constexpr int kCtasPerToken = kWorld;
constexpr int kTokenCtas = kQ * kCtasPerToken;
constexpr int kRoutedGuCtasPerExpert = 20;
constexpr int kRoutedGuCtasPerToken = kTopExperts * kRoutedGuCtasPerExpert;
constexpr int kExpertWorkersPerSelection = kDownPagesPerExpert / 4;
constexpr int kExpertWorkerCtas = kTopExperts * kExpertWorkersPerSelection;
constexpr int kMaxRoutedGuTiles = kGuTilesPerExpert / kRoutedGuCtasPerExpert;
constexpr int kSharedGuTiles = 1;
constexpr int kSharedCtaBase = kTokenCtas;
constexpr int kSharedPrimaryCtas = 20;
constexpr int kSharedExtraCtas = 20;
constexpr int kSharedGuCtas = kSharedPrimaryCtas + kSharedExtraCtas;
constexpr int kSharedDownCtas = kWorld;
constexpr int kRouterCtaBase = kSharedCtaBase + kSharedPrimaryCtas;
constexpr int kRouterCtaEnd = kRouterCtaBase + kRouterCtas;
constexpr int kOwnerCtaBase = kRouterCtaEnd;
constexpr int kTailCtaBase = kOwnerCtaBase + kDownPagesPerSlice;
constexpr int kExtraSharedCtaBase = kOwnerCtaBase;
constexpr int kExitCtaBase = kGrid;
static_assert(kExtraSharedCtaBase + kSharedExtraCtas == kGrid, "extra shared workers fill the grid");
static_assert(kTokenCtas + kRouterCtas == kExpertWorkerCtas, "token plus router CTAs form 112 expert workers");
static_assert(kSharedDownCtas <= kSharedGuCtas, "shared Down CTAs are a prefix of the shared GU CTAs");
constexpr int kFinalizeParts = kDownPagesPerSlice;
__host__ __device__ constexpr bool is_norm_cta(int cta) { return cta < kQ; }
__host__ __device__ constexpr bool is_token_cta(int cta) { return cta < kTokenCtas; }
__host__ __device__ constexpr bool is_shared_gu_cta(int cta) {
  return (cta >= kSharedCtaBase && cta < kSharedCtaBase + kSharedPrimaryCtas) ||
         (cta >= kExtraSharedCtaBase && cta < kExtraSharedCtaBase + kSharedExtraCtas);
}
__host__ __device__ constexpr int shared_gu_role(int cta) {
  return cta < kExtraSharedCtaBase ? cta - kSharedCtaBase : kSharedPrimaryCtas + cta - kExtraSharedCtaBase;
}
// Shared Down: the 7 pages of owner slice Y run on two CTAs, pages 0..3 on kSharedCtaBase + Y and pages 4..6 on a
// shared GU CTA without another Down / OWNER role (kSharedDown2Base + Y for Y < 4, kTailCtaBase + Y - 4 else); every
// page is computed and published identically on either CTA.
constexpr int kSharedDownSplit = 4;
constexpr int kSharedDown2Base = kSharedCtaBase + kSharedDownCtas;
__host__ __device__ constexpr int shared_down_owner(int cta) {
  return (cta >= kSharedCtaBase && cta < kSharedDown2Base) ? cta - kSharedCtaBase
         : (cta >= kSharedDown2Base && cta < kSharedDown2Base + 4) ? cta - kSharedDown2Base
         : (cta >= kTailCtaBase && cta < kTailCtaBase + kSharedDownCtas - 4) ? 4 + cta - kTailCtaBase
                                                                              : -1;
}
__host__ __device__ constexpr bool is_shared_down_cta(int cta) { return shared_down_owner(cta) >= 0; }
__host__ __device__ constexpr int shared_down_first_page(int cta) { return cta < kSharedDown2Base ? 0 : kSharedDownSplit; }
__host__ __device__ constexpr int shared_down_end_page(int cta) {
  return cta < kSharedDown2Base ? kSharedDownSplit : kDownPagesPerSlice;
}
__host__ __device__ constexpr bool is_expert_worker_cta(int cta) {
  return is_token_cta(cta) || (cta >= kRouterCtaBase && cta < kRouterCtaEnd);
}
__host__ __device__ constexpr int router_job(int cta) {
  return (cta >= kRouterCtaBase && cta < kRouterCtaEnd) ? cta - kRouterCtaBase : -1;
}
// Block -> role: blocks 0..95 run the 96 router roles, so they are the first CTAs placed when the attention kernel
// releases this grid early (the SMs of its non-receiving CTAs free first); the other blocks keep the role order.
__host__ __device__ constexpr int role_of_block(int b) {
  return b < kRouterCtas ? kRouterCtaBase + b : (b < kRouterCtaEnd ? b - kRouterCtas : b);
}
__host__ __device__ constexpr bool role_map_ok() {
  bool seen[kGrid] = {};
  for (int b = 0; b < kGrid; ++b) {
    const int r = role_of_block(b);
    if (r < 0 || r >= kGrid || seen[r])
      return false;
    seen[r] = true;
  }
  return router_job(role_of_block(0)) == 0 && router_job(role_of_block(kRouterCtas - 1)) == kRouterCtas - 1;
}
static_assert(role_map_ok(), "the block -> role map is a permutation that places the router roles first");

constexpr int kDownOnlyPerSelection = kExpertWorkersPerSelection - kRoutedGuCtasPerExpert;
__host__ __device__ constexpr int route_task(int cta) {
  return is_token_cta(cta)
             ? (cta / kDownOnlyPerSelection) * kExpertWorkersPerSelection + kRoutedGuCtasPerExpert +
                   cta % kDownOnlyPerSelection
             : ((cta - kRouterCtaBase) < 2 * kRoutedGuCtasPerExpert
                    ? ((cta - kRouterCtaBase) / kRoutedGuCtasPerExpert) * kExpertWorkersPerSelection +
                          (cta - kRouterCtaBase) % kRoutedGuCtasPerExpert
                    : 2 * kExpertWorkersPerSelection + (cta - kRouterCtaBase) - 2 * kRoutedGuCtasPerExpert);
}
__host__ __device__ constexpr int expert_selection(int cta) { return route_task(cta) / kExpertWorkersPerSelection; }
__host__ __device__ constexpr int expert_local(int cta) { return route_task(cta) % kExpertWorkersPerSelection; }
__host__ __device__ constexpr bool is_routed_gu_cta(int cta) {
  return is_expert_worker_cta(cta) && expert_local(cta) < kRoutedGuCtasPerExpert;
}
__host__ __device__ constexpr int gu_token(int) { return 0; }
__host__ __device__ constexpr int gu_selection(int cta) { return expert_selection(cta); }
__host__ __device__ constexpr int gu_first_tile(int cta) { return expert_local(cta) * kMaxRoutedGuTiles; }
__host__ __device__ constexpr int gu_tile_count(int) { return kMaxRoutedGuTiles; }
__host__ __device__ constexpr int down_first_page(int cta) { return expert_local(cta) * 4; }

constexpr int kGuPagesPerWorker = kMaxRoutedGuTiles * kGuPages;
constexpr int kDownPagesPerWorker = 4;
static_assert(kGuPagesPerWorker == kRoutedGuPagesPerWorker && kDownPagesPerWorker == kRoutedDownPagesPerWorker,
              "the packers' worker page permutations");
__host__ __device__ constexpr uint32_t gu_page_pos(int l, int p) { return uint32_t(p * kRoutedGuCtasPerExpert + l); }
// NVFP4 GU stream order: item i of a worker's GU stream is (K page i / 2, tile i % 2) = worker page
// (i % 2) * kGuPages + i / 2, so the two tiles of one K page are consecutive items and share that K page's token B
// fragments (scheduling only: same pages, same bytes; gu_page_pos applies to the mapped page).
__host__ __device__ constexpr int gu_stream_page4(int i) { return (i & 1) * kGuPages + (i >> 1); }
static_assert(kMaxRoutedGuTiles == 2 && gu_stream_page4(1) == kGuPages && gu_stream_page4(2 * kGuPages - 1) ==
                                                                               2 * kGuPages - 1,
              "the NVFP4 GU stream order is a permutation of the worker's 2 x kGuPages pages");
__host__ __device__ constexpr uint32_t down_page_pos(int l, int p) {
  return uint32_t(p * kExpertWorkersPerSelection + l);
}
static_assert(kGuPagesPerWorker * kRoutedGuCtasPerExpert == kGuPagesPerExpert &&
                  kDownPagesPerWorker * kExpertWorkersPerSelection == kDownPagesPerExpert,
              "the routed page permutations are bijections of the 160 GU / 112 Down pages of a slot");
static_assert(kRoutedGuCtasPerExpert * kMaxRoutedGuTiles == kGuTilesPerExpert, "GU tiles covered exactly once");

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
static_assert(kExpertWorkersPerSelection * 4 == kDownPagesPerExpert, "Down pages covered exactly once");
static_assert(kSharedGuCtas * kSharedGuTiles == kGuTilesPerExpert, "shared GU tiles covered exactly once");
__host__ __device__ constexpr int owner_part(int cta) {
  return (cta >= kOwnerCtaBase && cta < kOwnerCtaBase + kFinalizeParts) ? cta - kOwnerCtaBase : -1;
}
__host__ __device__ constexpr int tail_part(int cta) {
  return (cta >= kTailCtaBase && cta < kTailCtaBase + kFinalizeParts) ? cta - kTailCtaBase : -1;
}
__host__ __device__ constexpr bool shared_down_map_ok() {
  int halves[kSharedDownCtas] = {};
  for (int c = 0; c < kGrid; ++c) {
    const int Y = shared_down_owner(c);
    if (Y < 0)
      continue;
    if (Y >= kSharedDownCtas || !is_shared_gu_cta(c) || owner_part(c) >= 0)
      return false;
    halves[Y] += c < kSharedDown2Base ? 1 : 16;
  }
  for (int Y = 0; Y < kSharedDownCtas; ++Y)
    if (halves[Y] != 17)
      return false;
  return kSharedDown2Base + 4 <= kSharedCtaBase + kSharedPrimaryCtas &&
         kTailCtaBase + kSharedDownCtas - 4 <= kExtraSharedCtaBase + kSharedExtraCtas && kSharedDownSplit < kDownPagesPerSlice;
}
static_assert(shared_down_map_ok(), "each owner slice's shared Down pages run on one primary and one second CTA, both "
                                    "shared GU CTAs without an OWNER part");

// Packed: part p of an owner slice is records 11p .. 11p + 10 (512 contiguous B per x-record poll instruction).
__host__ __device__ constexpr int finalize_rec0(int part) { return part * kAgRecPerPage; }

constexpr uint32_t kXqOff = 0;

constexpr uint32_t kXqScaleOff = kXqOff + uint32_t(3 * kH * 2);

constexpr uint32_t kFoldOff = kXqScaleOff + uint32_t(kG) * kQCap * 2;
constexpr uint32_t kFoldBytes = 16384;
constexpr uint32_t kRouteOff = kFoldOff + kFoldBytes;
constexpr uint32_t kRouteBytes = 512;
constexpr uint32_t kRedOff = kRouteOff + kRouteBytes;
constexpr uint32_t kBiasOff = kRedOff + 640; // 64128: f32 [384] routing bias (bulk copy) behind the reduction scratch
static_assert((kBiasOff & 15) == 0 && (kExperts * 4) % 16 == 0, "the bias row is a 16-B aligned bulk-copy destination");
constexpr uint32_t kRouteWorkOff = kBiasOff + kExperts * 4;
constexpr uint32_t kRouteKeyOff = kRouteWorkOff + kExperts * 4;
constexpr uint32_t kDownActOff = kRouteKeyOff + kExperts * 4;

constexpr uint32_t kDownAScaleOff = kDownActOff + uint32_t(kQCap) * kMoeActQRowStride;

constexpr uint32_t kOwnerSumOff = kDownAScaleOff + 256;
constexpr uint32_t kRoutedXqOff = kOwnerSumOff + uint32_t(kTokSlots) * kDownRowsPerPage * 4;
constexpr uint32_t kScratchBytes = 80256;
static_assert((kScratchBytes & 127u) == 0u, "ring base 128-B aligned");
static_assert(kRoutedXqOff + kH <= kScratchBytes, "op scratch fits below the ring");
static_assert((kDownActOff & 15) == 0 && (kRoutedXqOff & 15) == 0 && (kMoeActQRowStride & 15) == 0 && (kH % 16) == 0,
              "bulk-copy destinations and staged rows are 16-B aligned");

constexpr uint32_t kNormXOff = kXqOff;
constexpr uint32_t kNormResOff = kNormXOff + uint32_t(kH) * 2;
constexpr uint32_t kNormGammaOff = kNormResOff + uint32_t(kH) * 2;
static_assert(kNormGammaOff + uint32_t(kH) * 2 <= kXqScaleOff, "NORM rows fit inside the xq region");

constexpr int kRouterK = kRouterPageK * 2;
constexpr uint32_t kRouterActStride = kRouterK * 2 + 16;
static_assert(uint32_t(kQCap) * kRouterActStride <= kXqScaleOff, "router staging fits inside the xq region");
static_assert(kRouterCtaBase >= kSharedCtaBase + kSharedPrimaryCtas && kRouterCtaEnd <= kExtraSharedCtaBase,
              "router CTAs are disjoint from shared workers");
constexpr uint32_t kRingOff = kScratchBytes;
constexpr uint32_t kDynamicSmemBytes = kRingOff + kRingBytes;
static_assert((kRingOff & 127u) == 0u && kDynamicSmemBytes <= 232448, "dynamic smem fits sm_100/103");

// NVFP4 routed GU workers (router CTAs) take their expert pages outside the ring once the router pages are consumed:
// the worker's 8 GU pages (kGuPage4Bytes each, stream item i at flat slot i) fill the ring region from its base, and
// its 4 Down pages land in bytes of their own: pages 0..2 in the x / residual / gamma staging rows [kXqOff, +34560)
// (dead once stage_xq_private4 has read the n row), page 3 behind the GU pages. One single-use mbarrier per page
// (count 1, initialised at kernel entry, waited at parity 0): bars 0..7 the GU pages, 8..11 the Down pages, 12 the
// quantizer-done barrier, arrived by consumer tid 0 after stage_xq_private4 and waited by the producer before it
// issues the Down copies, so every consumer's generic access of the staging rows precedes those async-proxy writes.
constexpr int kGu4FlatBars = kRoutedGuPagesPerWorker + kRoutedDownPagesPerWorker + 1; // 13: 8 GU + 4 Down + done
constexpr int kGu4XqDoneBar = kGu4FlatBars - 1;                                       // 12
__host__ __device__ constexpr uint32_t gu4_flat_page_off(int i) { return uint32_t(i) * kGuPage4Bytes; }
__device__ __forceinline__ uint32_t gu4_down_dst(uint32_t smem_s, uint32_t ring_s, int j) {
  return j < kRoutedDownPagesPerWorker - 1 ? smem_s + kXqOff + uint32_t(j) * kDownPage4Bytes
                                           : ring_s + gu4_flat_page_off(kRoutedGuPagesPerWorker);
}
static_assert(gu4_flat_page_off(kRoutedGuPagesPerWorker) + kDownPage4Bytes <= kRingBytes &&
                  kXqOff + uint32_t(kRoutedDownPagesPerWorker - 1) * kDownPage4Bytes <= kXqScaleOff &&
                  (kDownPage4Bytes & 127u) == 0u && (kGuPage4Bytes & 127u) == 0u,
              "flat NVFP4 GU pages + one Down page fit the ring region; three Down pages fit the staging rows");

constexpr int kDownFoldFloats = kConsumerWarps * 16;
constexpr int kDownBatch = kTopExperts;
constexpr uint32_t kDownFoldBankBytes = kDownBatch * kDownFoldFloats * 4;
constexpr uint32_t kSharedDownFoldBankBytes = uint32_t(kConsumerWarps) * kQCap * 16 * 4;
static_assert(2 * kDownFoldBankBytes <= kFoldBytes, "two routed Down fold banks fit");
static_assert(uint32_t(kConsumerWarps) * kQCap * kSharedGuTiles * 16 * 4 <= kFoldBytes, "shared GU fold fits");
static_assert(uint32_t(kConsumerWarps) * kMaxRoutedGuTiles * 16 * 4 <= kFoldBytes, "routed GU fold fits");
static_assert(2 * kSharedDownFoldBankBytes <= kFoldBytes, "two shared Down fold banks fit");

struct Ring {
  uint32_t ring_s;
  uint32_t full_s;
  uint32_t empty_s;
};
__device__ __forceinline__ void ring_mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n\t.reg .pred P1;\n\tRING_WAIT_%=:\n\t"
               "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1, 128;\n\t"
               "@!P1 bra RING_WAIT_%=;\n\t}" ::"r"(bar),
               "r"(parity)
               : "memory");
}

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

  __device__ __forceinline__ uint32_t acquire_at(uint32_t k) const {
    const uint32_t it = item + k, slot = it % kRingSlots;
    ring_mbar_wait(ring.full_s + slot * 8, (it / kRingSlots) & 1u);
    return ring.ring_s + slot * kRingSlotBytes;
  }

  __device__ __forceinline__ void release(int lane) {
    const uint32_t slot = item % kRingSlots;
    __syncwarp();
    if (lane == 0)
      mbar_arrive(ring.empty_s + slot * 8);
    ++item;
  }
};
struct RingProducer {
  Ring ring;
  uint32_t item;
  uint64_t policy;
  __device__ __forceinline__ void page(const void *src, uint32_t bytes) {
    const uint32_t slot = item % kRingSlots;
    ring_mbar_wait(ring.empty_s + slot * 8, ((item / kRingSlots) & 1u) ^ 1u);
    const uint32_t full = ring.full_s + slot * 8;
    mbar_arrive_expect_tx(full, bytes);
    bulk_g2s_hint(ring.ring_s + slot * kRingSlotBytes, src, bytes, full, policy);
    ++item;
  }
};

__device__ __forceinline__ void fence_proxy_async_global() { asm volatile("fence.proxy.async.global;" ::: "memory"); }

__device__ __forceinline__ uint32_t ue8m0_pair_to_bf16x2(uint32_t v) {
  uint32_t out;
  const uint16_t packed = uint16_t(v);
  asm volatile("cvt.rn.bf16x2.ue8m0x2 %0, %1;" : "=r"(out) : "h"(packed));
  return out;
}
__device__ __forceinline__ uint32_t ue8m0_byte_to_bf16_bits(uint32_t e) { return e ? (e << 7) : 0x0040u; }

__device__ __forceinline__ void ue8m0_pair_to_f32x2(uint32_t v, float &lo, float &hi) {
  uint32_t l, h;
  const uint32_t w = ue8m0_pair_to_bf16x2(v);
  asm volatile("shl.b32 %0, %2, 16;\n\tand.b32 %1, %2, 0xffff0000;" : "=&r"(l), "=&r"(h) : "r"(w));
  lo = __uint_as_float(l);
  hi = __uint_as_float(h);
}

__device__ __forceinline__ void gu_issued_arrive(uint8_t *arena, int s) {
  red_relaxed_gpu_add(Counter::at(arena, kCntGuTok0 + s).word, 1u);
}
__device__ __forceinline__ void gu_issued_wait(uint8_t *arena, int s, uint32_t epoch) {
  const Counter issued = Counter::at(arena, kCntGuTok0 + s);
  while (!issued.reached(uint32_t(kRoutedGuCtasPerExpert) * epoch)) {
  }
}


struct Route {
  int ids[kQCap][kTopExperts];
  float w[kQCap][kTopExperts];
};
static_assert(sizeof(Route) <= kRouteBytes, "route fits");

__device__ __forceinline__ void store_partial8(float *buf, int rows_per_cta, int warp, int tile, int lane,
                                               const float (&run)[4]) {
  const int g8 = lane >> 2, t2 = (lane & 3) * 2;
  float *w = buf + size_t(warp) * kQCap * rows_per_cta;
  w[(t2)*rows_per_cta + tile * 16 + g8] = run[0];
  w[(t2 + 1) * rows_per_cta + tile * 16 + g8] = run[1];
  w[(t2)*rows_per_cta + tile * 16 + g8 + 8] = run[2];
  w[(t2 + 1) * rows_per_cta + tile * 16 + g8 + 8] = run[3];
}

__device__ __forceinline__ void mx_accumulate(const uint4 &a, uint32_t sw_bf16x2, uint32_t b0, uint32_t b1,
                                              uint32_t sb_bf16x2, float (&run)[4]) {
  float d[4];
  qmma_zero(d, a, b0, b1);
  const float sa_lo = __uint_as_float(sw_bf16x2 << 16), sa_hi = __uint_as_float(sw_bf16x2 & 0xffff0000u);
  const float sb_lo = __uint_as_float(sb_bf16x2 << 16), sb_hi = __uint_as_float(sb_bf16x2 & 0xffff0000u);
  run[0] = fmaf(d[0], sa_lo * sb_lo, run[0]);
  run[1] = fmaf(d[1], sa_lo * sb_hi, run[1]);
  run[2] = fmaf(d[2], sa_hi * sb_lo, run[2]);
  run[3] = fmaf(d[3], sa_hi * sb_hi, run[3]);
}

template <int N>
__device__ __forceinline__ void mx_accumulate_n1_batch(const uint4 (&a)[N], const uint32_t (&sw)[N],
                                                       const uint32_t (&b0)[N], const uint32_t (&b1)[N],
                                                       const uint32_t (&sx)[N], float (&run)[4]) {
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

constexpr int kRsRecPerHalf = kRsRecPerTok / 2;
static_assert(2 * kRsRecPerHalf == kRsRecPerTok && 3 * kRsRecPerHalf >= 32 && 3 * (kRsRecPerHalf - 1) < 32 &&
                  2 * 32 == kDownRowsPerPage,
              "two 32-row halves of 11 three-row records cover the 64-row page exactly once");
__host__ __device__ constexpr int rs_rec_row(int rec, int q) {
  return 32 * (rec / kRsRecPerHalf) + 3 * (rec % kRsRecPerHalf) + q;
}
__host__ __device__ constexpr bool rs_rec_live(int rec, int q) { return 3 * (rec % kRsRecPerHalf) + q < 32; }

__device__ __forceinline__ int mx_exponent_f32_value(float amax) {
  const uint32_t b = __float_as_uint(amax);
  const int eb = int((b >> 23) & 0xffu);
  const uint32_t m = b & 0x7fffffu;
  if (eb < 8 || (eb == 8 && m <= 0x600000u))
    return -127;
  const int e = (eb - 127) - 8 + int(m > 0x600000u);
  return e > 127 ? 127 : e;
}

// Lanes 0..19 of warp 0 call it (down_shared_slice), so the pair shuffle's mask names exactly those lanes.
static_assert(2 * kQ * kSharedFGroups == 20, "lanes 0..19 call qmx_group32_bf16_pair");
__device__ __forceinline__ void qmx_group32_bf16_pair(const uint4 (&v)[2], uint8_t *payload, uint16_t *scale_bf16,
                                                      int lane) {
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
  amax = fmaxf(amax, __shfl_xor_sync(0xfffffu, amax, 1));
  const int e = mx_exponent_bf16_value(amax);
  const float mul = mx_scale_mul(e);
  const uint32_t mask = qmx_payload_mask(e);
  uint32_t words[4];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const uint32_t p01 = e4m3x2_from_f32(__fmul_rn(f[4 * q], mul), __fmul_rn(f[4 * q + 1], mul));
    const uint32_t p23 = e4m3x2_from_f32(__fmul_rn(f[4 * q + 2], mul), __fmul_rn(f[4 * q + 3], mul));
    words[q] = (p01 | (p23 << 16)) & mask;
  }
  *reinterpret_cast<uint4 *>(payload + (lane & 1) * 16) = make_uint4(words[0], words[1], words[2], words[3]);
  if ((lane & 1) == 0)
    *scale_bf16 = uint16_t(ue8m0_byte_to_bf16_bits(mx_scale_byte(e)));
}

constexpr int kNormPairsPerThread = (kH / 2) / kConsumerThreads;
constexpr int kNormGroupsPerIteration = kConsumerThreads / 16;
static_assert(kH % 2 == 0 && (kH / 2) % 256 == 0 && kConsumerThreads == 256 && kConsumerWarps == 8,
              "coalesced NORM assigns every BF16 pair to one of eight complete consumer warps");
static_assert(kNormGroupsPerIteration * kNormPairsPerThread == kG,
              "sixteen-lane Qmx groups cover the complete hidden row");
static_assert(kNormXOff + uint32_t(kH) * 2 <= kNormResOff && kNormResOff + uint32_t(kH) * 2 <= kNormGammaOff &&
                  kNormGammaOff + uint32_t(kH) * 2 <= kXqScaleOff,
              "coalesced input rows are disjoint and fit below the scale region");
static_assert(kQ == 1 && kXqOff == kNormXOff && kXqOff + uint32_t(kH) * 2 <= kNormResOff,
              "the complete private BF16 n row aliases only the retired X bytes, never residual or "
              "gamma staging");
static_assert(3u * kRouterHalfOff + kRouterHalfBytes <= kRingSlotBytes && (kRouterHalfOff & 15u) == 0u &&
                  (kRouterHalfBytes & 127u) == 0u && kRouterHalfOff % 128u == 32u && kRouterHalfBytes <= kRouterHalfOff,
              "four router half rows fit one slot, 16-B aligned; rows 0..3 of a job sit at 0 / 32 "
              "/ 64 / 96 (mod 128)");

__device__ __forceinline__ void add2_rn(float a0, float a1, float b0, float b1, float &d0, float &d1) {
  uint32_t u0, u1;
  asm("{\n\t.reg .b64 pa, pb, pd;\n\tmov.b64 pa, {%2, %3};\n\tmov.b64 pb, {%4, "
      "%5};\n\tadd.rn.f32x2 pd, pa, pb;\n\tmov.b64 {%0, %1}, pd;\n\t}"
      : "=r"(u0), "=r"(u1)
      : "r"(__float_as_uint(a0)), "r"(__float_as_uint(a1)), "r"(__float_as_uint(b0)), "r"(__float_as_uint(b1)));
  d0 = __uint_as_float(u0);
  d1 = __uint_as_float(u1);
}
__device__ __forceinline__ void mul2_rn(float a0, float a1, float b0, float b1, float &d0, float &d1) {
  uint32_t u0, u1;
  asm("{\n\t.reg .b64 pa, pb, pd;\n\tmov.b64 pa, {%2, %3};\n\tmov.b64 pb, {%4, "
      "%5};\n\tmul.rn.f32x2 pd, pa, pb;\n\tmov.b64 {%0, %1}, pd;\n\t}"
      : "=r"(u0), "=r"(u1)
      : "r"(__float_as_uint(a0)), "r"(__float_as_uint(a1)), "r"(__float_as_uint(b0)), "r"(__float_as_uint(b1)));
  d0 = __uint_as_float(u0);
  d1 = __uint_as_float(u1);
}

__device__ __forceinline__ float norm_coalesced_statistics(uint8_t *smem, int tid, int lane, int warp,
                                                           uint32_t nin_bar_s) {
  mbar_wait(nin_bar_s, 0);
  const uint32_t x_s = smem_u32(smem + kNormXOff), res_s = smem_u32(smem + kNormResOff);

  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  static_assert(kNormPairsPerThread == 14 && 7 * kConsumerThreads * 2 == kH / 2,
                "two blocks of seven pairs: block jb reads row half jb / 7 (barrier nin_bar_s + 8 * (jb / 7))");
#pragma unroll
  for (int jb = 0; jb < kNormPairsPerThread; jb += 7) {
    if (jb == 7)
      mbar_wait(nin_bar_s + 8, 0);
#pragma unroll
    for (int jj = 0; jj < 7; ++jj) {
      const int pair = tid + kConsumerThreads * (jb + jj);
      const uint32_t x = lds_u32(x_s + uint32_t(pair) * 4u), r = lds_u32(res_s + uint32_t(pair) * 4u);
      float z0, z1, q0, q1;
      add2_rn(bf16_lo(x), bf16_hi(x), bf16_lo(r), bf16_hi(r), z0, z1);
      mul2_rn(z0, z1, z0, z1, q0, q1);
      acc[jj & 3] = __fadd_rn(acc[jj & 3], q0);
      acc[jj & 3] = __fadd_rn(acc[jj & 3], q1);
    }
    const float rot = acc[3];
    acc[3] = acc[2];
    acc[2] = acc[1];
    acc[1] = acc[0];
    acc[0] = rot;
  }

  float *red = reinterpret_cast<float *>(smem + kRedOff);
  const float ss = warp_sum(__fadd_rn(__fadd_rn(acc[2], acc[3]), __fadd_rn(acc[0], acc[1])));
  if (lane == 0)
    red[warp] = ss;
  consumer_sync();

  static_assert(kConsumerWarps == 8 && (kRedOff & 15u) == 0u,
                "eight warp partials as two float4 at the 16-B-aligned red base");
  const float4 p03 = *reinterpret_cast<const float4 *>(red), p47 = *reinterpret_cast<const float4 *>(red + 4);
  const float sum = __fadd_rn(__fadd_rn(__fadd_rn(p03.x, p47.x), __fadd_rn(p03.z, p47.z)),
                              __fadd_rn(__fadd_rn(p03.y, p47.y), __fadd_rn(p03.w, p47.w)));
  constexpr float kInvH = 1.0f / float(kH);
  return gemma_rs_mean(__fmul_rn(sum, kInvH), kRmsNormEps);
}

__device__ __forceinline__ void sts_64(uint32_t a, uint2 v) {
  asm volatile("st.shared.v2.u32 [%0], {%1,%2};" ::"r"(a), "r"(v.x), "r"(v.y) : "memory");
}

// n quad of the x, residual and gamma quads: z = RN(x + r) in FP32, n = B(RN(RN(z x rs) x RN(1 + gamma))).
__device__ __forceinline__ uint2 norm_quad(uint2 x, uint2 r, uint2 g, float rs) {
  float z0, z1, z2, z3, s0, s1, s2, s3, h0, h1, h2, h3, n0, n1, n2, n3;
  add2_rn(bf16_lo(x.x), bf16_hi(x.x), bf16_lo(r.x), bf16_hi(r.x), z0, z1);
  add2_rn(bf16_lo(x.y), bf16_hi(x.y), bf16_lo(r.y), bf16_hi(r.y), z2, z3);
  mul2_rn(z0, z1, rs, rs, s0, s1);
  mul2_rn(z2, z3, rs, rs, s2, s3);
  add2_rn(1.f, 1.f, bf16_lo(g.x), bf16_hi(g.x), h0, h1);
  add2_rn(1.f, 1.f, bf16_lo(g.y), bf16_hi(g.y), h2, h3);
  mul2_rn(s0, s1, h0, h1, n0, n1);
  mul2_rn(s2, s3, h2, h3, n2, n3);
  return make_uint2(pack_bf16x2(n0, n1), pack_bf16x2(n2, n3));
}

// NORM CTA: Y = B(RN(x + residual)) of token t, formed in place over the residual staging row once both row halves
// landed (barriers nin_bar_s, nin_bar_s + 8), bulk-copied to residual_out and released through norm_token_stamp /
// kCntNorm. The CTA forms no n row: the router and shared GU CTAs form their own (norm_router_row).
__device__ __forceinline__ void norm_token(const MoeArgsMx &a, uint8_t *arena, uint32_t epoch, int t, uint8_t *smem,
                                           int tid, uint32_t nin_bar_s) {
  mbar_wait(nin_bar_s, 0);
  mbar_wait(nin_bar_s + 8, 0);
  const uint32_t x_s = smem_u32(smem + kNormXOff), res_s = smem_u32(smem + kNormResOff);
  constexpr int kQuadsPerThread = kH / 4 / kConsumerThreads;
  static_assert(kQuadsPerThread * 4 * kConsumerThreads == kH, "seven quads per thread");
#pragma unroll 1
  for (int q = 0; q < kQuadsPerThread; ++q) {
    const uint32_t off = uint32_t(tid + kConsumerThreads * q) * 8u;
    const uint2 x = lds_64(x_s + off), r = lds_64(res_s + off);
    float z0, z1, z2, z3;
    add2_rn(bf16_lo(x.x), bf16_hi(x.x), bf16_lo(r.x), bf16_hi(r.x), z0, z1);
    add2_rn(bf16_lo(x.y), bf16_hi(x.y), bf16_lo(r.y), bf16_hi(r.y), z2, z3);
    sts_64(res_s + off, make_uint2(pack_bf16x2(z0, z1), pack_bf16x2(z2, z3)));
  }
  // Every thread's generic Y stores before the async-proxy bulk read of the row: fence.proxy.async, then the consumer
  // barrier puts all 256 fences ahead of tid 0's issue.
  fence_proxy_async();
  consumer_sync();
  if (tid == 0) {
    bulk_s2g(a.residual_out + size_t(t) * kH, smem_u32(smem + kNormResOff), kH * 2);
    bulk_s2g_wait();
    // Y complete (async proxy) before the release: the next indexer kernel may stage it from the stamp alone.
    fence_proxy_async_global();
    Stamp::at(arena, norm_token_stamp(t)).publish(epoch);
    Counter::at(arena, kCntNorm).arrive(0, true);
  }
}

constexpr int kRouterWarpK = kRouterHalfK / kConsumerWarps;
__device__ __forceinline__ void norm_router_row(uint8_t *smem, int tid, int lane, int warp, uint32_t nin_bar_s) {

  const float rs = norm_coalesced_statistics(smem, tid, lane, warp, nin_bar_s);
  mbar_wait(nin_bar_s + 16, 0);
  const uint32_t x_s = smem_u32(smem + kNormXOff), res_s = smem_u32(smem + kNormResOff);
  const uint32_t gamma_s = smem_u32(smem + kNormGammaOff), n_s = smem_u32(smem + kXqOff);
  static_assert(kXqOff == kNormXOff, "the private n quad overwrites the attn_out quad it was formed from");
  static_assert(2 * kRouterWarpK == 4 * 7 * 32 && kRouterWarpK % 4 == 0 &&
                    kRouterWarpK * kConsumerWarps == kRouterHalfK,
                "seven quads per lane cover the warp's two 448-K router ranges");
  // All 21 operand loads first: the seven quads are independent and each n quad overwrites only its own x quad.
  uint32_t off[7];
  uint2 xv[7], rv[7], gv[7];
#pragma unroll
  for (int q = 0; q < 7; ++q) {
    const int v = 32 * q + lane;
    const int k = kRouterWarpK * warp + 4 * v + (v >= kRouterWarpK / 4 ? kRouterHalfK - kRouterWarpK : 0);
    off[q] = uint32_t(k) * 2u;
    xv[q] = lds_64(x_s + off[q]);
    rv[q] = lds_64(res_s + off[q]);
    gv[q] = lds_64(gamma_s + off[q]);
  }
#pragma unroll
  for (int q = 0; q < 7; ++q)
    sts_64(n_s + off[q], norm_quad(xv[q], rv[q], gv[q], rs));
  __syncwarp();
}

__device__ __forceinline__ void router_logits(const MoeArgsMx &a, RingConsumer &cons, uint8_t *arena, uint32_t epoch,
                                              int job, int cta, uint8_t *smem, int tid, int lane, int warp) {

  const uint32_t n_s = smem_u32(smem + kXqOff);
  const int g8 = lane >> 2, t4 = lane & 3;
  const int e = g8 & 3, q_lo = g8 >> 2;

  constexpr int kWarpK = kRouterHalfK / kConsumerWarps;
  constexpr int kHalfSteps = kWarpK / 64;
  static_assert(kWarpK % 64 == 0 && 2 * kHalfSteps * kConsumerWarps * 64 == kH,
                "two K halves x 8 warps x 7 steps x 64 K = K");
  float acc[4][4];
#pragma unroll
  for (int c = 0; c < 4; ++c)
    acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f;

#pragma unroll 1
  for (int p = 0; p < 2; ++p) {
    uint2 bn[kHalfSteps];
#pragma unroll
    for (int i = 0; i < kHalfSteps; ++i) {
      const uint32_t kg = uint32_t(p * kRouterHalfK) + uint32_t(warp * kWarpK + 64 * i);
      const uint2 v = lds_64(n_s + (kg + 16u * uint32_t(g8 & 3) + 4u * uint32_t(t4)) * 2u);
      bn[i] = lane < 16 ? v : make_uint2(0u, 0u);
    }
    const uint32_t page_s = cons.acquire();
    const uint32_t row_s = page_s + kRouterHalfOff * uint32_t(e);
    uint2 alo[kHalfSteps], ahi[kHalfSteps];
#pragma unroll
    for (int i = 0; i < kHalfSteps; ++i) {
      const uint32_t kl = uint32_t(warp * kWarpK + 64 * i);
      alo[i] = lds_64(row_s + (kl + 16u * uint32_t(q_lo) + 4u * uint32_t(t4)) * 2u);
      ahi[i] = lds_64(row_s + (kl + 16u * uint32_t(q_lo + 2) + 4u * uint32_t(t4)) * 2u);
    }
#pragma unroll
    for (int i = 0; i < kHalfSteps; ++i)
      hmma_bf16(acc[i & 3], make_uint4(alo[i].x, ahi[i].x, alo[i].y, ahi[i].y), bn[i].x, bn[i].y);
    cons.release(lane);
  }
  // Generic loads alone read the router pages, and the ring bytes they occupy take async-proxy writes next (NVFP4: flat
  // GU pages 0..3, issued by the selecting lane in route_token and by the producer after sel_bar; MXFP8: the producer's
  // refill of slots 0 / 1, ring items 5 / 6, issued after its sel_bar acquire): every thread's
  // fence.proxy.async.shared::cta orders its reads before those writes, and the two consumer barriers below put all 256
  // fences ahead of the selecting lane's issue and its sel_bar arrive.
  fence_proxy_async();

  float u = 0.f;
  if (t4 == 0)
    u = __fadd_rn(__fadd_rn(q_lo == 0 ? acc[0][0] : acc[0][1], q_lo == 0 ? acc[1][0] : acc[1][1]),
                  __fadd_rn(q_lo == 0 ? acc[2][0] : acc[2][1], q_lo == 0 ? acc[3][0] : acc[3][1]));
  if (t4 == 1)
    u = __fadd_rn(__fadd_rn(q_lo == 0 ? acc[0][2] : acc[0][3], q_lo == 0 ? acc[1][2] : acc[1][3]),
                  __fadd_rn(q_lo == 0 ? acc[2][2] : acc[2][3], q_lo == 0 ? acc[3][2] : acc[3][3]));
  u = __fadd_rn(u, __shfl_xor_sync(0xffffffffu, u, 1));
  u = __fadd_rn(u, __shfl_xor_sync(0xffffffffu, u, 16));
  float *fold = reinterpret_cast<float *>(smem + kFoldOff);
  if (lane < 16 && t4 == 0)
    fold[warp * kRouterJobExperts + g8] = u;
  consumer_sync();

  static_assert(kRouterJobExperts * arena::kRouterRecCopies <= 32, "one warp writes every copy");
  if (tid < kRouterJobExperts * arena::kRouterRecCopies) {
    const int e = tid % kRouterJobExperts, copy = tid / kRouterJobExperts;

    float pw[kConsumerWarps];
#pragma unroll
    for (int w = 0; w < kConsumerWarps; ++w)
      pw[w] = fold[w * kRouterJobExperts + e];
    static_assert(kConsumerWarps == 8, "depth-3 logit fold tree");
    const float logit = __fadd_rn(__fadd_rn(__fadd_rn(pw[0], pw[1]), __fadd_rn(pw[2], pw[3])),
                                  __fadd_rn(__fadd_rn(pw[4], pw[5]), __fadd_rn(pw[6], pw[7])));

    const float p = sigmoid_f32(logit);
    const uint64_t rec = uint64_t(__float_as_uint(p)) | (uint64_t(epoch) << 32);
    st_relaxed_gpu_b64(arena + arena::kRouterPart + size_t(copy) * arena::kRouterRecCopyBytes +
                           size_t(job * kRouterJobExperts + e) * 8u,
                       rec);
    if (tid == 0)
      red_relaxed_gpu_add(Counter::at(arena, kCntRouterPub).word, 1u);
  }
  consumer_sync();
}

__device__ __forceinline__ uint32_t umax32(uint32_t a, uint32_t b) { return a > b ? a : b; }

__host__ __device__ constexpr int route_issue_pages(uint32_t first_item) { return kRingSlots - int(first_item); }
static_assert(route_issue_pages(0u) <= kGuPagesPerWorker && route_issue_pages(2u) >= 1,
              "the ROUTE-issued round is a prefix of the GU pages");
__device__ __forceinline__ uint32_t mono_key(float v) {
  uint32_t b = __float_as_uint(v);
  if ((b << 1) == 0u)
    b = 0u;
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ void route_token(const MoeArgsMx &a, uint8_t *arena, uint32_t epoch, int t, int cta,
                                            uint8_t *smem, int tid, int lane, int warp, uint32_t sel_bar_s, int sel_k,
                                            uint32_t bias_bar_s, int last_round, bool want_w,
                                            const Ring *issue_ring = nullptr, uint32_t first_item = 0u,
                                            uint32_t gu4_bars_s = 0u) {

  mbar_wait(bias_bar_s, 0);
  const float *bias = reinterpret_cast<const float *>(smem + kBiasOff);
  float bv[2];
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int e = tid + it * kConsumerThreads;
    bv[it] = e < kExperts ? bias[e] : 0.f;
  }

  const uint64_t *rec = reinterpret_cast<const uint64_t *>(
      arena + arena::kRouterPart + size_t(cta % arena::kRouterRecCopies) * arena::kRouterRecCopyBytes);
  const bool two = tid + kConsumerThreads < kExperts;

  uint64_t r0 = ld_relaxed_gpu_b64(rec + tid);
  uint64_t r1 = two ? ld_relaxed_gpu_b64(rec + tid + kConsumerThreads) : (uint64_t(epoch) << 32);
  while (uint32_t(r0 >> 32) != epoch || uint32_t(r1 >> 32) != epoch) {
    if (uint32_t(r0 >> 32) != epoch)
      r0 = ld_relaxed_gpu_b64(rec + tid);
    if (uint32_t(r1 >> 32) != epoch)
      r1 = ld_relaxed_gpu_b64(rec + tid + kConsumerThreads);
  }
  float *p_sm = reinterpret_cast<float *>(smem + kRouteWorkOff);
  uint32_t *key_sm = reinterpret_cast<uint32_t *>(smem + kRouteKeyOff);

#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int e = tid + it * kConsumerThreads;
    if (e < kExperts) {
      const float p = __uint_as_float(uint32_t(it == 0 ? r0 : r1));
      p_sm[e] = p;
      key_sm[e] = mono_key(__fadd_rn(p, bv[it]));
    }
  }
  consumer_sync();
  Route &R = *reinterpret_cast<Route *>(smem + kRouteOff);
  if (warp == 0) {

    static_assert(kExperts == 12 * 32, "twelve contiguous keys per lane");
    uint32_t key[12];
    {
      const uint4 *kq = reinterpret_cast<const uint4 *>(key_sm + 12 * lane);
#pragma unroll
      for (int q = 0; q < 3; ++q) {
        const uint4 v = kq[q];
        key[4 * q] = v.x;
        key[4 * q + 1] = v.y;
        key[4 * q + 2] = v.z;
        key[4 * q + 3] = v.w;
      }
    }

    static_assert(kTopExperts == 4, "four selection registers e0..e3");
    int e0 = 0, e1 = 0, e2 = 0, e3 = 0;
#pragma unroll 1
    for (int k = 0; k <= last_round; ++k) {
      const uint32_t m01 = umax32(key[0], key[1]), m23 = umax32(key[2], key[3]), m45 = umax32(key[4], key[5]);
      const uint32_t m67 = umax32(key[6], key[7]), m89 = umax32(key[8], key[9]), mab = umax32(key[10], key[11]);
      const uint32_t m = umax32(umax32(umax32(m01, m23), umax32(m45, m67)), umax32(m89, mab));
      uint32_t eq = 0u;
#pragma unroll
      for (int j = 0; j < 12; ++j)
        eq |= (key[j] == m) ? (1u << j) : 0u;
      const uint32_t wmax = __reduce_max_sync(0xffffffffu, m);
      const uint32_t heads = __ballot_sync(0xffffffffu, m == wmax);
      const int wl = __ffs(heads) - 1;
      const uint32_t clr = lane == wl ? (eq & (0u - eq)) : 0u;
#pragma unroll
      for (int j = 0; j < 12; ++j)
        key[j] = (clr & (1u << j)) ? 0u : key[j];
      const int idx = __shfl_sync(0xffffffffu, 12 * lane + (__ffs(eq) - 1), wl);
      e0 = k == 0 ? idx : e0;
      e1 = k == 1 ? idx : e1;
      e2 = k == 2 ? idx : e2;
      e3 = k == 3 ? idx : e3;
      if (k == sel_k) {
        if (lane == 0) {
          R.ids[t][k] = idx;

          if (issue_ring != nullptr) {
            const Ring &ring = *issue_ring;
            const uint32_t pbytes = a.nvfp4 ? kGuPage4Bytes : kGuPageBytes;
            const uint8_t *gslot = a.gu_pages + size_t(idx) * (a.nvfp4 ? kGuExpert4Bytes : kGuExpertBytes);
            const int wloc = expert_local(cta);
            const uint64_t pol = l2_evict_first();
            if (a.nvfp4) {
              // Stream items 0 .. route_issue_pages - 1 (three for a router CTA) into the flat slots of the same index,
              // with no empty wait (single-use slots). Their bytes overlap ring slots 0 / 1, the two router pages:
              // every consumer thread's fence.proxy.async in router_logits and the consumer barriers that end it order
              // all generic reads of those pages before this lane's issue (and before its sel_bar arrive).
#pragma unroll 1
              for (int pg = 0; pg < route_issue_pages(first_item); ++pg) {
                const uint32_t full = gu4_bars_s + 8u * uint32_t(pg);
                mbar_arrive_expect_tx(full, pbytes);
                bulk_g2s_hint(ring.ring_s + gu4_flat_page_off(pg),
                              gslot + size_t(gu_page_pos(wloc, gu_stream_page4(pg))) * pbytes, pbytes, full, pol);
              }
            } else {
#pragma unroll 1
              for (int pg = 0; pg < route_issue_pages(first_item); ++pg) {
                const uint32_t it = first_item + uint32_t(pg), slot = it % uint32_t(kRingSlots);
                ring_mbar_wait(ring.empty_s + slot * 8u, ((it / uint32_t(kRingSlots)) & 1u) ^ 1u);
                const uint32_t full = ring.full_s + slot * 8u;
                mbar_arrive_expect_tx(full, pbytes);
                bulk_g2s_hint(ring.ring_s + slot * kRingSlotBytes, gslot + size_t(gu_page_pos(wloc, pg)) * pbytes,
                              pbytes, full, pol);
              }
            }
          }
          mbar_arrive(sel_bar_s);
        }
      }
    }
    if (last_round == kTopExperts - 1) {
      if (lane == 0) {
        if (sel_k != 0)
          R.ids[t][0] = e0;
        if (sel_k != 1)
          R.ids[t][1] = e1;
        if (sel_k != 2)
          R.ids[t][2] = e2;
        if (sel_k != 3)
          R.ids[t][3] = e3;
      }
      if (want_w) {
        const int my_e = lane == 0 ? e0 : (lane == 1 ? e1 : (lane == 2 ? e2 : e3));
        float mine = 0.f;
        if (lane < kTopExperts)
          mine = p_sm[my_e];
        const float s0 = __shfl_sync(0xffffffffu, mine, 0), s1 = __shfl_sync(0xffffffffu, mine, 1);
        const float s2 = __shfl_sync(0xffffffffu, mine, 2), s3 = __shfl_sync(0xffffffffu, mine, 3);
        const float S = __fadd_rn(__fadd_rn(__fadd_rn(s0, s1), s2), s3);
        const float norm = S > 0.f ? S : 1.f;
        if (lane < kTopExperts)
          R.w[t][lane] = __fmul_rn(__fdiv_rn(mine, norm), 2.0f);
      }
    }
  }
  consumer_sync();
}

__device__ __forceinline__ void stage_xq_private(uint8_t *smem, int tid) {
  static_assert(kQ == 1 && kG <= kConsumerThreads && kXqOff + uint32_t(kH) * 2 <= kXqScaleOff &&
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
    const uint32_t amax_bits = umax32(m & 0xffffu, m >> 16);
    const int e = mx_exponent_bf16_value(__uint_as_float(amax_bits << 16));
    const float mul = mx_scale_mul(e);
    const uint32_t mask = qmx_payload_mask(e);
    uint32_t out[8];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const uint32_t w[4] = {v[c].x, v[c].y, v[c].z, v[c].w};
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const uint32_t p0 = e4m3x2_from_f32(__fmul_rn(bf16_lo(w[2 * h]), mul), __fmul_rn(bf16_hi(w[2 * h]), mul));
        const uint32_t p1 =
            e4m3x2_from_f32(__fmul_rn(bf16_lo(w[2 * h + 1]), mul), __fmul_rn(bf16_hi(w[2 * h + 1]), mul));
        out[2 * c + h] = (p0 | (p1 << 16)) & mask;
      }
    }
    const uint32_t dst = smem_u32(smem + kRoutedXqOff) + uint32_t(tid) * 32u;
    sts_128(dst, make_uint4(out[0], out[1], out[2], out[3]));
    sts_128(dst + 16u, make_uint4(out[4], out[5], out[6], out[7]));
    reinterpret_cast<uint16_t *>(smem + kXqScaleOff)[tid] = uint16_t(ue8m0_byte_to_bf16_bits(mx_scale_byte(e)));
  }
  consumer_sync();
}

__device__ __forceinline__ void gu_cache_page(uint32_t act_s, uint32_t scl_s, int p, int warp, int lane,
                                              uint32_t (&b0)[7], uint32_t (&b1)[7], uint32_t (&sx)[7]) {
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

template <bool Shared>
__device__ __forceinline__ void gu_page(RingConsumer &cons, uint32_t page_s, const uint32_t (&b0)[7],
                                        const uint32_t (&b1)[7], const uint32_t (&bs)[7], int warp, int lane,
                                        float (&run)[4]) {
  constexpr uint32_t kScaleOff = page_scale_off(1, kGuPageGroups);
  uint4 a[7];
  uint32_t sw[7];
#pragma unroll
  for (int i = 0; i < 7; ++i) {
    const int g = warp * 7 + i;
    a[i] = lds_128(page_s + uint32_t(g) * kFragBytes + uint32_t(lane) * 16u);
    sw[i] = ue8m0_pair_to_bf16x2(lds_u16(page_s + kScaleOff + uint32_t(g) * 16u + uint32_t(lane >> 2) * 2u));
  }
  cons.release(lane);
  if constexpr (Shared && kQ > 1) {
#pragma unroll
    for (int i = 0; i < 7; ++i)
      mx_accumulate(a[i], sw[i], b0[i], b1[i], bs[i], run);
  } else {
    mx_accumulate_n1_batch<7>(a, sw, b0, b1, bs, run);
  }
}

template <bool Shared, int RoutedTiles = kMaxRoutedGuTiles>
__device__ __forceinline__ void gate_up_slab(RingConsumer &cons, const MoeArgsMx &a, uint8_t *arena,
                                             uint32_t epoch, int cta, uint8_t *smem, int tid,
                                             int lane, int warp) {
  constexpr int kTiles = Shared ? kSharedGuTiles : RoutedTiles;
  constexpr int kRows = kTiles * 16;
  constexpr int kChannels = kTiles * 8;
  constexpr int kTokens = Shared ? kQ : 1;
  const int t0 = Shared ? 0 : gu_token(cta);
  const int sel = Shared ? kTopExperts : gu_selection(cta);
  const int first_ch = Shared ? shared_gu_role(cta) * kChannels : gu_first_tile(cta) * 8;
  // Shared and routed GU CTAs alike read the CTA's private MXFP8 image of its n row (stage_xq_private).
  const uint32_t act_s = smem_u32(smem + kRoutedXqOff);
  const uint32_t scl_s = smem_u32(smem + kXqScaleOff);
  float *fold = reinterpret_cast<float *>(smem + kFoldOff);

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

      float *dst = fold + warp * kRows + tile * 16 + 2 * (lane >> 2);
      *reinterpret_cast<float2 *>(dst) = make_float2(run[0], run[2]);
    }
  }
  consumer_sync();
  if (tid < kTokens * kChannels) {
    const int tok = tid / kChannels, ch = tid % kChannels, row = (ch / 8) * 16 + ch % 8;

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
    gate = round_bf16(gate);
    up = round_bf16(up);
    const float g = fminf(gate, 7.0f), u = fminf(fmaxf(up, -7.0f), 7.0f);
    const float tu = __fadd_rn(u, 1.0f);
    const float act = __fmul_rn(__fmul_rn(g, sigmoid_f32(__fmul_rn(1.702f, g))), tu);
    if constexpr (Shared) {
      // Shared activation records at arena::kAct: record r = channel pair (2r, 2r + 1) as one 8-B word {lo: BF16 h of
      // channel 2r | BF16 h of 2r + 1 << 16, hi: epoch}, stored by the even lane after taking its odd neighbour's bits
      // (shfl down 1 within the 8-lane segment of lanes 0..7; lane 7 keeps its own bits, unused). st.relaxed.gpu.b64
      // keeps value and tag single-copy atomic, so the shared Down CTAs accept a record by its tag alone (no counter,
      // no fence).
      static_assert(kQ == 1 && kChannels == 8, "the 8 shared channels are lanes 0..7 of warp 0");
      const uint32_t bits = uint32_t(f32_to_bf16_bits(act)) & 0xffffu;
      const uint32_t nbits = __shfl_down_sync(0xffu, bits, 1, 8);
      if ((ch & 1) == 0)
        st_relaxed_gpu_b64(reinterpret_cast<uint64_t *>(arena + arena::kAct) + (first_ch + ch) / 2,
                           uint64_t(bits | (nbits << 16)) | (uint64_t(epoch) << 32));
    } else {

      static_assert(kQ == 1, "routed activation records are [selection][channel] for the single token");
      uint64_t *dst = reinterpret_cast<uint64_t *>(arena + arena::kActRouted) + size_t(sel) * kRoutedF + first_ch + ch;
      const uint64_t rec = uint64_t(__float_as_uint(act)) | (uint64_t(epoch) << 32);
#pragma unroll
      for (int c = 0; c < arena::kActRecCopies; ++c)
        st_relaxed_gpu_b64(dst + size_t(c) * kTopExperts * kRoutedF, rec);
    }
  }
}

// Down worker reads copy expert_local(cta) % kActRecCopies of its selection's activation records (7 pollers per line).
__device__ __forceinline__ const uint64_t *down_act_src(uint8_t *arena, int s, int lane, int copy) {
  return reinterpret_cast<const uint64_t *>(arena + arena::kActRouted) +
         (size_t(copy) * kTopExperts + size_t(s)) * kRoutedF + lane;
}
constexpr int kStageGroupsMax = (kRoutedFGroups + kConsumerWarps - 1) / kConsumerWarps;
static_assert(kRoutedFGroups <= 2 * kConsumerWarps && kRoutedFGroups > kConsumerWarps,
              "groups w and w + 8: one or two per warp");

__device__ __forceinline__ void down_act_issue(const uint64_t *src, int warp, uint32_t epoch, uint64_t &r0,
                                               uint64_t &r1) {
  r0 = ld_relaxed_gpu_b64(src + 32 * warp);
  r1 = warp + kConsumerWarps < kRoutedFGroups ? ld_relaxed_gpu_b64(src + 32 * (warp + kConsumerWarps))
                                              : (uint64_t(epoch) << 32);
}
__device__ __forceinline__ void down_stage_routed_8w(const uint64_t *src, uint64_t r0, uint64_t r1, uint32_t epoch,
                                                     uint8_t *smem, int lane, int warp) {
  const bool two = warp + kConsumerWarps < kRoutedFGroups;
  for (;;) {
    const bool ready = uint32_t(r0 >> 32) == epoch && uint32_t(r1 >> 32) == epoch;
    if (__all_sync(0xffffffffu, ready))
      break;
    if (uint32_t(r0 >> 32) != epoch)
      r0 = ld_relaxed_gpu_b64(src + 32 * warp);
    if (two && uint32_t(r1 >> 32) != epoch)
      r1 = ld_relaxed_gpu_b64(src + 32 * (warp + kConsumerWarps));
  }
  uint8_t *payload = smem + kDownActOff;

  uint32_t *scale_f32 = reinterpret_cast<uint32_t *>(smem + kDownAScaleOff);
  const int frag_pos = 8 * ((lane & 15) >> 2) + 4 * (lane >> 4) + (lane & 3);

  uint64_t w0 = r0;
  const uint64_t w1 = r1;
  const auto gmax = [](uint64_t w) -> uint32_t {
    return __reduce_max_sync(0xffffffffu, __float_as_uint(fabsf(__uint_as_float(uint32_t(w)))));
  };
  uint32_t m0 = gmax(w0);
  const uint32_t m1 = gmax(w1);
#pragma unroll 1
  for (int g = warp; g < kRoutedFGroups; g += kConsumerWarps) {
    const float v = __uint_as_float(uint32_t(w0));
    const float amax = __uint_as_float(m0);
    const int e = mx_exponent_f32_value(amax);
    const uint32_t byte = e4m3_from_f32(__fmul_rn(v, mx_scale_mul(e))) & qmx_payload_mask(e);
    payload[g * 32 + frag_pos] = uint8_t(byte);
    if (lane == 0)
      scale_f32[g] = uint32_t(ue8m0_byte_to_bf16_bits(mx_scale_byte(e))) << 16;
    w0 = w1;
    m0 = m1;
  }
}


__device__ __forceinline__ void down_expert_slice(RingConsumer &cons, const MoeArgsMx &a, uint8_t *arena,
                                                  uint32_t epoch, int cta, uint8_t *smem, int tid, int lane, int warp) {
  constexpr int t = 0;
  const int s = expert_selection(cta), first_page = down_first_page(cta);
  const int j = warp >> 1, h = warp & 1;
  static_assert(kConsumerWarps == 2 * 4 && kDownPageTiles == 4, "eight warps = four pages x two 32-row halves");
  constexpr uint32_t kDownScaleOff = page_scale_off(kDownPageTiles, kRoutedFGroups);
  const uint64_t *act_src = down_act_src(arena, s, lane, expert_local(cta) % arena::kActRecCopies);

  uint8_t *rec_dst = nullptr;
  {
    const int page = first_page + j, Y = page / kDownPagesPerSlice, cp = page % kDownPagesPerSlice;
    if (lane < kRsRecPerHalf)
      rec_dst = a.peers[Y] + arena::moe_inbox1_off(epoch, a.rank, cp, t, s, h * kRsRecPerHalf + lane);
  }

  uint64_t act_r0, act_r1;
  down_act_issue(act_src, warp, epoch, act_r0, act_r1);
  const uint32_t page_s = cons.acquire_at(uint32_t(j));

  uint4 af[2][kRoutedFGroups];
  float sal[2][kRoutedFGroups], sah[2][kRoutedFGroups];
#pragma unroll
  for (int T = 0; T < 2; ++T) {
#pragma unroll
    for (int g = 0; g < kRoutedFGroups; ++g) {
      const int tg = (2 * h + T) * kRoutedFGroups + g;
      af[T][g] = lds_128(page_s + uint32_t(tg) * kFragBytes + uint32_t(lane) * 16u);
      ue8m0_pair_to_f32x2(lds_u16(page_s + kDownScaleOff + uint32_t(tg) * 16u + uint32_t(lane >> 2) * 2u), sal[T][g],
                          sah[T][g]);
    }
  }
  down_stage_routed_8w(act_src, act_r0, act_r1, epoch, smem, lane, warp);
  consumer_sync();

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
      run0 = fmaf(d0[T][g], sal[T][g] * sg[g], run0);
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
        w[q] = __float_as_uint(stage[3 * lane + q]);
    }
    st_rec(rec_dst, w[0], w[1], w[2], epoch);
  }
}

// NVFP4 gate/up input quantization (per-row FP32 scale s = amax / 2688; block scale
// SF = E4M3_RNE_satfinite(blk_amax / 6 / s) per 16; code = E2M1_RNE_satfinite(v / (SF s))),
// evaluated with the exact FP32 operations the ia_moe_q8_stack README states under "NVFP4 routed
// experts": inv_s = min(RN(1 / s), FLT_MAX) (0 when s = 0), SF = E4M3(RN(RN(blk_amax * RN(1/6)) *
// inv_s)), out = min(RN(1 / RN(SF * s)), FLT_MAX) (0 when SF = 0), code = E2M1(RN(v * out)).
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
__device__ __forceinline__ float rcp_approx_ftz(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
// The checkpoint's FC2 encode scale is shared by all 16-element blocks of an expert.
__device__ __forceinline__ uint32_t nvfp4_down_block_scale(float vmax, float gs, float &inv) {
  const uint32_t sf = e4m3_from_f32(__fmul_rn(gs, __fmul_rn(vmax, rcp_approx_ftz(6.f))));
  inv = sf ? rcp_approx_ftz(__fmul_rn(e4m3_to_f32(sf), rcp_approx_ftz(gs))) : 0.f;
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

// ---- NVFP4 routed experts (sparse layers) -------------------------------------------------------
// Block dots on mma.sync.m16n8k16 (f16 inputs, FP32 accumulators), column-separated: a group of up to eight K16
// blocks forms one even / odd pair of accumulation chains with block j of the group in MMA column j (its B fragment is
// non-zero only in the lanes with lane / 4 == j), so each of the group's columns holds exactly one block dot (the
// remaining columns stay exact zeros) and the other HMMAs of its chain add exact zeros to it. Lane (g, q) applies only
// the E4M3 weight scales of its column pair (2q, 2q + 1) with FP32 fma, group after group in a fixed order, and the
// four lanes of a quad are folded once per tile (xor 1, then xor 2): the FP32 accumulation order is per lane over its
// column pairs, then the quad tree.
// The worker's private NVFP4 image of its n row (BF16 at kXqOff), held as B operand values: E2M1 code times its E4M3
// block scale (exact in f16) in m16n8k16 B-fragment order at kGuTokFragOff, 32 B per K16 block, quad q at +8 q =
// {v[2q], v[2q + 1]}, {v[2q + 8], v[2q + 9]}; the FP32 token scale at the head of the kRoutedXqOff row
// (kXq4TokScaleOff), which holds no E4M3 payload in an NVFP4 layer. Thread tid < 224 owns elements
// 32 tid .. 32 tid + 31 (two 16-blocks).
constexpr uint32_t kXq4TokScaleOff = 0; // the FP32 token scale's slot in the kRoutedXqOff row
constexpr uint32_t kGuTokFragOff = kFoldOff + 2048u; // 48640: f16 B fragments [448 blocks][32 B] behind the GU partials
static_assert(kRoutedXqOff + kXq4TokScaleOff + 4 <= kScratchBytes && kRedOff + 64 * 4 + 16 * 4 <= kBiasOff,
              "the NVFP4 token scale and the cross-warp maxima fit");
static_assert(uint32_t(kConsumerWarps) * kMaxRoutedGuTiles * 16 * 4 <= 2048u &&
                  kGuTokFragOff + uint32_t(kG16) * 32u <= kFoldOff + kFoldBytes && (kGuTokFragOff & 15u) == 0u &&
                  kGuPageK / 16 == 14 * kConsumerWarps,
              "the token fragments fit the fold region behind the routed GU partials; 14 K16 blocks per warp and page");
__device__ __forceinline__ void stage_xq_private4(uint8_t *smem, int tid, int lane, int warp) {
  float *red = reinterpret_cast<float *>(smem + kRedOff) + 64;
  float v[32];
  float bmax[2] = {0.f, 0.f};
  if (tid < kG) {
    const uint32_t src = smem_u32(smem + kXqOff) + uint32_t(tid) * 64u;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const uint4 w = lds_128(src + 16u * uint32_t(c));
      const uint32_t ws[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v[8 * c + 2 * i] = bf16_lo(ws[i]);
        v[8 * c + 2 * i + 1] = bf16_hi(ws[i]);
      }
    }
#pragma unroll
    for (int i = 0; i < 32; ++i)
      bmax[i / 16] = fmaxf(bmax[i / 16], fabsf(v[i]));
    const float m = warp_max(fmaxf(bmax[0], bmax[1]));
    if (lane == 0)
      red[warp] = m;
  }
  consumer_sync();
  if (tid < kG) {
    float amax = red[0];
#pragma unroll
    for (int w = 1; w < kG / 32; ++w)
      amax = fmaxf(amax, red[w]);
    const float s = nvfp4_row_scale(amax), inv_s = nvfp4_inv_row_scale(s);
    // Block b of the thread (elements 16 b .. 16 b + 15) -> 32 B of B fragments: pr[i] = f16x2 of elements (2i, 2i + 1)
    // times the block scale, pr[4 + i] of (2i + 8, 2i + 9); quad q's 8 B are {pr[q], pr[4 + q]}.
    const uint32_t frag_s = smem_u32(smem + kGuTokFragOff) + uint32_t(tid) * 64u;
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      const uint32_t sf = nvfp4_block_scale(bmax[b], inv_s);
      const float mul = nvfp4_code_mul(sf, s);
      const uint32_t lo = nvfp4_codes8(v + 16 * b, mul), hi = nvfp4_codes8(v + 16 * b + 8, mul);
      const uint32_t sc = e4m3_to_f16x2_dup(sf);
      uint32_t pr[8];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        pr[i] = hmul2_f16(e2m1x2_to_f16x2(lo >> (8 * i)), sc);
        pr[4 + i] = hmul2_f16(e2m1x2_to_f16x2(hi >> (8 * i)), sc);
      }
      sts_128(frag_s + 32u * uint32_t(b), make_uint4(pr[0], pr[4], pr[1], pr[5]));
      sts_128(frag_s + 32u * uint32_t(b) + 16u, make_uint4(pr[2], pr[6], pr[3], pr[7]));
    }
    if (tid == 0)
      *reinterpret_cast<float *>(smem + kRoutedXqOff + kXq4TokScaleOff) = s;
  }
  // The staging rows [kXqOff, +34560) take this worker's Down pages 0..2 by bulk copy once consumer tid 0 arrives on
  // kGu4XqDoneBar (right after this op): fence.proxy.async orders every consumer thread's generic accesses of them
  // (norm_router_row's n-row stores, the reads above) before those async-proxy writes, and the bar.sync puts all 256
  // threads' fences ahead of that arrive.
  fence_proxy_async();
  consumer_sync();
}

// One GU page (16 rows x 1792 K) for this warp's 14 K16 blocks (block 112 p + 14 w + j) as two column-separated groups:
// blocks 0..7 in columns 0..7 (chains ea / oa) and blocks 8..13 in columns 0..5 (chains eb / ob). bA / bB are the
// masked B fragments of the page's K range: this lane's token fragment of block 14 w + lg (bA) and 14 w + 8 + lg (bB)
// in the HMMA of column lg, zero in every other HMMA. The warp's 2048 B of the page are four [lane][16 B] groups:
// groups 0..2 hold the code words of blocks 4 i .. 4 i + 3, group 3 blocks 12, 13 and the lane's two scale words. Scale
// word i of row pair g is {s[g][2i], s[g + 8][2i], s[g][2i + 1], s[g + 8][2i + 1]} (E4M3): word q scales the lane's
// column pair of the first group, word 4 + q that of the second (word 7, q = 3, is the packer's zero pad; columns 6 / 7
// of the second group hold exact zeros). run0 (row g) and run2 (row g + 8) take column 2q of the even chains and
// 2q + 1 of the odd chains times their scales: blocks 2q, 2q + 1, 8 + 2q, 9 + 2q, FP32 fma in that order.
__device__ __forceinline__ void gu_page4(uint32_t page_s, const uint32_t (&bA0)[8], const uint32_t (&bA1)[8],
                                         const uint32_t (&bB0)[6], const uint32_t (&bB1)[6], int warp, int lane,
                                         float &run0, float &run2) {
  uint32_t w[14];
  const uint32_t wb = page_s + uint32_t(warp) * kGuPage4WarpBytes;
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    const uint4 x = lds_128(wb + uint32_t(i * 32 + lane) * 16u);
    w[4 * i] = x.x;
    w[4 * i + 1] = x.y;
    w[4 * i + 2] = x.z;
    w[4 * i + 3] = x.w;
  }
  const uint4 x3 = lds_128(wb + 1536u + uint32_t(lane) * 16u);
  w[12] = x3.x;
  w[13] = x3.y;
  const uint32_t swa = x3.z, swb = x3.w;
  float ea[4], oa[4], eb[4], ob[4];
  hmma_f16_zero(ea, e2m1x8_to_f16x2x4(w[0]), bA0[0], bA1[0]);
  hmma_f16_zero(oa, e2m1x8_to_f16x2x4(w[1]), bA0[1], bA1[1]);
  hmma_f16_zero(eb, e2m1x8_to_f16x2x4(w[8]), bB0[0], bB1[0]);
  hmma_f16_zero(ob, e2m1x8_to_f16x2x4(w[9]), bB0[1], bB1[1]);
  hmma_f16_acc(ea, e2m1x8_to_f16x2x4(w[2]), bA0[2], bA1[2]);
  hmma_f16_acc(oa, e2m1x8_to_f16x2x4(w[3]), bA0[3], bA1[3]);
  hmma_f16_acc(eb, e2m1x8_to_f16x2x4(w[10]), bB0[2], bB1[2]);
  hmma_f16_acc(ob, e2m1x8_to_f16x2x4(w[11]), bB0[3], bB1[3]);
  hmma_f16_acc(ea, e2m1x8_to_f16x2x4(w[4]), bA0[4], bA1[4]);
  hmma_f16_acc(oa, e2m1x8_to_f16x2x4(w[5]), bA0[5], bA1[5]);
  hmma_f16_acc(eb, e2m1x8_to_f16x2x4(w[12]), bB0[4], bB1[4]);
  hmma_f16_acc(ob, e2m1x8_to_f16x2x4(w[13]), bB0[5], bB1[5]);
  hmma_f16_acc(ea, e2m1x8_to_f16x2x4(w[6]), bA0[6], bA1[6]);
  hmma_f16_acc(oa, e2m1x8_to_f16x2x4(w[7]), bA0[7], bA1[7]);
  float sa[4], sb[4];
  e4m3x4_to_f32(swa, sa);
  e4m3x4_to_f32(swb, sb);
  run0 = __fmaf_rn(ea[0], sa[0], run0);
  run2 = __fmaf_rn(ea[2], sa[1], run2);
  run0 = __fmaf_rn(oa[1], sa[2], run0);
  run2 = __fmaf_rn(oa[3], sa[3], run2);
  run0 = __fmaf_rn(eb[0], sb[0], run0);
  run2 = __fmaf_rn(eb[2], sb[1], run2);
  run0 = __fmaf_rn(ob[1], sb[2], run0);
  run2 = __fmaf_rn(ob[3], sb[3], run2);
}

// Routed GU of one selection (two tiles = 16 channels) on NVFP4 pages: gate / up stay FP32, times s_t g1; h = BF16 of
// SwiGLU-OAI (FP32), published as FP32 values in the activation records. The pages arrive K page major
// (gu_stream_page4), so the masked B fragments of a K page are built once and serve both tiles; every page sits in its
// flat slot (gu4_flat_page_off) behind a single-use barrier and is never released.
__device__ __forceinline__ void gate_up_slab4(RingConsumer &cons, const MoeArgsMx &a, uint8_t *arena, uint32_t epoch,
                                              int cta, uint8_t *smem, int tid, int lane, int warp,
                                              uint32_t gu4_bars_s) {
  constexpr int kTiles = kMaxRoutedGuTiles, kRows = kTiles * 16, kChannels = kTiles * 8;
  static_assert(kTiles == 2, "two tiles per K page in the NVFP4 stream order");
  const int sel = gu_selection(cta), first_ch = gu_first_tile(cta) * 8;
  float *fold = reinterpret_cast<float *>(smem + kFoldOff);
  const int lg = lane >> 2;
  const Route &R = *reinterpret_cast<const Route *>(smem + kRouteOff);
  // g1 of the selected expert (R.ids[0][sel] is complete since route_token's final consumer_sync), requested ahead of
  // the page loop so the dependent global load sits off the tail fold -> SwiGLU -> record publish. The ld.relaxed.gpu
  // fixes the issue point and orders nothing.
  const float g1v =
      tid < kChannels ? __uint_as_float(ld_relaxed_gpu(reinterpret_cast<const uint32_t *>(a.g1) + R.ids[0][sel])) : 0.f;
  // This lane's 8 B of the token fragment of block 14 warp + lg in K page 0 (112 blocks x 32 B = 3584 B per K page).
  const uint32_t tok_s = smem_u32(smem + kGuTokFragOff) + (uint32_t(14 * warp + lg) * 4u + uint32_t(lane & 3)) * 8u;
  float run0[kTiles], run2[kTiles];
#pragma unroll
  for (int tile = 0; tile < kTiles; ++tile)
    run0[tile] = run2[tile] = 0.f;
  // Column masks: (1, 1) for c == lg, (0, 0) otherwise, applied as one mul.rn.f32x2 per fragment word pair
  // (mask2_f32x2, exact for these f16 pair views). Lanes lg >= 6 have no column in the second group and re-read tA,
  // which every mask zeroes.
  uint64_t f01[8];
#pragma unroll
  for (int c = 0; c < 8; ++c)
    f01[c] = lg == c ? 0x3f8000003f800000ull : 0ull;
  const uint32_t tB_off = lg < 6 ? 8u * 32u : 0u;
#pragma unroll 1
  for (int p = 0; p < kGuPages; ++p) {
    const uint32_t t_s = tok_s + uint32_t(p) * uint32_t(kGuPageK / 16 * 32);
    const uint2 tA = lds_64(t_s);
    const uint2 tB = lds_64(t_s + tB_off);
    uint32_t bA0[8], bA1[8], bB0[6], bB1[6];
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const uint2 a = mask2_f32x2(tA, f01[c]);
      bA0[c] = a.x;
      bA1[c] = a.y;
      if (c < 6) {
        const uint2 b = mask2_f32x2(tB, f01[c]);
        bB0[c] = b.x;
        bB1[c] = b.y;
      }
    }
#pragma unroll
    for (int tile = 0; tile < kTiles; ++tile) {
      const uint32_t it = uint32_t(2 * p + tile);
      ring_mbar_wait(gu4_bars_s + 8u * it, 0u);
      gu_page4(cons.ring.ring_s + gu4_flat_page_off(int(it)), bA0, bA1, bB0, bB1, warp, lane, run0[tile],
               run2[tile]);
    }
  }
  // Quad fold (xor 1, then xor 2) of the four lanes' block subsets; lane q = 0 holds rows lg (gate) and lg + 8 (up).
#pragma unroll
  for (int tile = 0; tile < kTiles; ++tile) {
    float r0 = run0[tile], r2 = run2[tile];
    r0 = __fadd_rn(r0, __shfl_xor_sync(0xffffffffu, r0, 1));
    r2 = __fadd_rn(r2, __shfl_xor_sync(0xffffffffu, r2, 1));
    r0 = __fadd_rn(r0, __shfl_xor_sync(0xffffffffu, r0, 2));
    r2 = __fadd_rn(r2, __shfl_xor_sync(0xffffffffu, r2, 2));
    if ((lane & 3) == 0) {
      float *dst = fold + warp * kRows + tile * 16 + 2 * lg;
      *reinterpret_cast<float2 *>(dst) = make_float2(r0, r2);
    }
  }
  consumer_sync();
  if (tid < kChannels) {
    const int ch = tid;
    float pg[kConsumerWarps], pu[kConsumerWarps];
#pragma unroll
    for (int w = 0; w < kConsumerWarps; ++w) {
      const float2 gu = *reinterpret_cast<const float2 *>(fold + w * kRows + (ch >> 3) * 16 + 2 * (ch & 7));
      pg[w] = gu.x;
      pu[w] = gu.y;
    }
    float gate = __fadd_rn(__fadd_rn(__fadd_rn(pg[0], pg[1]), __fadd_rn(pg[2], pg[3])),
                           __fadd_rn(__fadd_rn(pg[4], pg[5]), __fadd_rn(pg[6], pg[7])));
    float up = __fadd_rn(__fadd_rn(__fadd_rn(pu[0], pu[1]), __fadd_rn(pu[2], pu[3])),
                         __fadd_rn(__fadd_rn(pu[4], pu[5]), __fadd_rn(pu[6], pu[7])));
    const float sg = __fmul_rn(*reinterpret_cast<const float *>(smem + kRoutedXqOff + kXq4TokScaleOff), g1v);
    gate = __fmul_rn(gate, sg);
    up = __fmul_rn(up, sg);
    const float g = fminf(gate, 7.0f), u = fminf(fmaxf(up, -7.0f), 7.0f);
    const float act = round_bf16(__fmul_rn(__fmul_rn(g, sigmoid_f32(__fmul_rn(1.702f, g))), __fadd_rn(u, 1.0f)));
    uint64_t *dst = reinterpret_cast<uint64_t *>(arena + arena::kActRouted) + size_t(sel) * kRoutedF + first_ch + ch;
    const uint64_t rec = uint64_t(__float_as_uint(act)) | (uint64_t(epoch) << 32);
#pragma unroll
    for (int c = 0; c < arena::kActRecCopies; ++c)
      st_relaxed_gpu_b64(dst + size_t(c) * kTopExperts * kRoutedF, rec);
  }
}

// Down B operand: per K16 block b of the rank-local F320 slice the full m16n8k16 B fragment of its column b % 8
// (32 lanes x 8 B at kDownBFragOff + 256 b): lane (g, q) holds {v[16b + 2q], v[16b + 2q + 1]}, {v[16b + 2q + 8],
// v[16b + 2q + 9]} when g == b % 8 and zero otherwise. The region is the fold tail behind the Down stage rows (it
// aliases the GU token fragments, dead since gate_up_slab4's final consumer_sync). down_bfrag_zero writes the zero
// lanes before the activation wait and down_stage_routed4_8w the value lanes (byte-disjoint, so their order is free);
// the consumer_sync after the quantizer retires both before the fragment reads.
constexpr uint32_t kDownBFragOff = kFoldOff + 2048u; // 48640: [20 blocks][256 B]
static_assert(kDownBFragOff + uint32_t(kRoutedFBlocks) * 256u <= kFoldOff + kFoldBytes && (kDownBFragOff & 15u) == 0u &&
                  uint32_t(kConsumerWarps) * 32u * 4u <= 2048u,
              "the Down B fragments fit the fold tail behind the Down staging rows");
// Element k of the slice -> its byte in the Down B fragments: block k / 16, lane group (k / 16) % 8, quad (k % 8) / 2,
// b0 / b1 half (k / 8) % 2, element k % 2.
__host__ __device__ constexpr uint32_t down_bfrag_byte(int k) {
  return uint32_t((((k >> 4) * 32 + ((k >> 4) & 7) * 4 + ((k & 7) >> 1)) * 8) + ((k >> 3) & 1) * 4 + (k & 1) * 2);
}
// Zero lanes: 20 blocks x 7 non-column lane groups x 2 halves of 16 B = 280 chunks, at most two per consumer thread.
__device__ __forceinline__ void down_bfrag_zero(uint8_t *smem, int tid) {
  constexpr int kChunks = kRoutedFBlocks * 7 * 2;
  static_assert(kChunks <= 2 * kConsumerThreads, "two zero chunks per consumer thread at most");
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int z = tid + r * kConsumerThreads;
    if (z < kChunks) {
      const int b = z / 14, rem = z % 14, gg = rem >> 1;
      const int gq = gg < (b & 7) ? gg : gg + 1;
      sts_128(smem_u32(smem + kDownBFragOff) + uint32_t(b * 256 + gq * 32 + (rem & 1) * 16),
              make_uint4(0u, 0u, 0u, 0u));
    }
  }
}
// Each half-warp quantizes 16 BF16-valued activations using the selected expert's FC2 scale.
// The Down B fragment holds the exactly representable product of each E2M1 code and its E4M3 scale.
__device__ __forceinline__ void down_stage_routed4_8w(const uint64_t *src, uint64_t r0, uint64_t r1,
                                                      uint32_t epoch, uint8_t *smem, int lane,
                                                      int warp, float gs) {
  const bool two = warp + kConsumerWarps < kRoutedFGroups;
  for (;;) {
    const bool ready = uint32_t(r0 >> 32) == epoch && uint32_t(r1 >> 32) == epoch;
    if (__all_sync(0xffffffffu, ready))
      break;
    if (uint32_t(r0 >> 32) != epoch)
      r0 = ld_relaxed_gpu_b64(src + 32 * warp);
    if (two && uint32_t(r1 >> 32) != epoch)
      r1 = ld_relaxed_gpu_b64(src + 32 * (warp + kConsumerWarps));
  }
  const float v0 = __uint_as_float(uint32_t(r0)), v1 = two ? __uint_as_float(uint32_t(r1)) : 0.f;
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int g = warp + k * kConsumerWarps;
    if (g >= kRoutedFGroups)
      break;
    const float v = k ? v1 : v0;
    const float a = fabsf(v);
    const float lo = warp_max(lane < 16 ? a : 0.f), hi = warp_max(lane < 16 ? 0.f : a);
    float inv;
    const uint32_t sf = nvfp4_down_block_scale(lane < 16 ? lo : hi, gs, inv);
    const uint32_t code = e2m1x2_from_f32_rne(__fmul_rn(v, inv), 0.f);
    *reinterpret_cast<uint16_t *>(smem + kDownBFragOff + down_bfrag_byte(g * 32 + lane)) =
        uint16_t(hmul2_f16(e2m1x2_to_f16x2(code), e4m3_to_f16x2_dup(sf)) & 0xffffu);
  }
}

// Routed Down of one selection, 4 pages (64 rows x the rank-local F320 = 20 K16 blocks); warp = (page j, tile half h),
// tiles 2h, 2h + 1. Per tile three column-separated groups, blocks 0..7 and 8..15 (columns 0..7) and 16..19 (columns
// 0..3), chains e / o per tile; lane (g, q) reads panel words q, 4 + q and 8 + q (q < 2, else zero scales: columns
// 4..7 of the last group hold exact zeros) of row pair g, word i = {s[g][2i], s[g + 8][2i], s[g][2i + 1],
// s[g + 8][2i + 1]} as in the GU pages. The E2M1 weight decodes of both tiles precede the activation wait in program
// order (scheduling only). Routed GU workers read their Down pages from the flat layout (gu4_down_dst, single-use
// barrier 8 + j); Down-only workers acquire ring item j.
__device__ __forceinline__ void down_expert_slice4(RingConsumer &cons, const MoeArgsMx &a, uint8_t *arena,
                                                   uint32_t epoch, int cta, uint8_t *smem, int tid, int lane,
                                                   int warp, uint32_t gu4_bars_s) {
  constexpr int t = 0;
  static_assert(kRoutedFBlocks == 20, "three column groups (8, 8, 4) per Down tile");
  const int s = expert_selection(cta), first_page = down_first_page(cta);
  const int j = warp >> 1, h = warp & 1;
  const int g = lane >> 2, q = lane & 3;
  const uint64_t *act_src = down_act_src(arena, s, lane, expert_local(cta) % arena::kActRecCopies);
  uint8_t *rec_dst = nullptr;
  {
    const int page = first_page + j, Y = page / kDownPagesPerSlice, cp = page % kDownPagesPerSlice;
    if (lane < kRsRecPerHalf)
      rec_dst = a.peers[Y] + arena::moe_inbox1_off(epoch, a.rank, cp, t, s, h * kRsRecPerHalf + lane);
  }
  const Route &R = *reinterpret_cast<const Route *>(smem + kRouteOff);
  // route_token's final consumer_sync publishes the expert ID before either scale is read.
  const int expert = R.ids[t][s];
  const float gs = __ldcg(a.down_input_global + expert);
  const float alpha2 = __ldcg(a.alpha2 + expert);
  uint64_t act_r0, act_r1;
  down_act_issue(act_src, warp, epoch, act_r0, act_r1);
  down_bfrag_zero(smem, tid);
  uint32_t page_s;
  if (is_routed_gu_cta(cta)) {
    ring_mbar_wait(gu4_bars_s + 8u * uint32_t(kRoutedGuPagesPerWorker + j), 0u);
    page_s = gu4_down_dst(smem_u32(smem), cons.ring.ring_s, j);
  } else {
    page_s = cons.acquire_at(uint32_t(j));
  }
  uint32_t sw[2][3];
  uint4 ad0[kRoutedFBlocks], ad1[kRoutedFBlocks];
#pragma unroll
  for (int T = 0; T < 2; ++T) {
    const int tile = 2 * h + T;
#pragma unroll
    for (int i = 0; i < kRoutedFBlocks / 2; ++i) {
      const uint2 x = lds_64(page_s + uint32_t((tile * 10 + i) * 32 + lane) * 8u);
      if (T == 0) {
        ad0[2 * i] = e2m1x8_to_f16x2x4_ordered(x.x);
        ad0[2 * i + 1] = e2m1x8_to_f16x2x4_ordered(x.y);
      } else {
        ad1[2 * i] = e2m1x8_to_f16x2x4_ordered(x.x);
        ad1[2 * i + 1] = e2m1x8_to_f16x2x4_ordered(x.y);
      }
    }
    const uint32_t ss =
        page_s + kDownPage4PayloadBytes + uint32_t(tile * 8 + g) * kDownPage4PanelBytes + uint32_t(q) * 4u;
    sw[T][0] = lds_u32(ss);
    sw[T][1] = lds_u32(ss + 16u);
    sw[T][2] = q < 2 ? lds_u32(ss + 32u) : 0u;
  }
  down_stage_routed4_8w(act_src, act_r0, act_r1, epoch, smem, lane, warp, gs);
  consumer_sync();
  // Group G: B fragments of blocks 8 G + c (this lane's 8 B of each 256-B fragment), block 8 G + c in column c; lane
  // (g, q) takes column 2q of the even chain and 2q + 1 of the odd chain times panel word 4 G + q of its row pair
  // (sw[T][G]). bf[4..7] of the last group are never read (c < nb).
  const uint32_t bf_s = smem_u32(smem + kDownBFragOff) + uint32_t(lane) * 8u;
  float run0[2] = {0.f, 0.f}, run2[2] = {0.f, 0.f};
#pragma unroll
  for (int G = 0; G < 3; ++G) {
    const int nb = G < 2 ? 8 : kRoutedFBlocks - 16, b0 = 8 * G;
    uint2 bf[8];
#pragma unroll
    for (int c = 0; c < 8; ++c)
      if (c < nb)
        bf[c] = lds_64(bf_s + uint32_t(b0 + c) * 256u);
    float e0[4], o0[4], e1[4], o1[4];
    hmma_f16_zero(e0, ad0[b0], bf[0].x, bf[0].y);
    hmma_f16_zero(o0, ad0[b0 + 1], bf[1].x, bf[1].y);
    hmma_f16_zero(e1, ad1[b0], bf[0].x, bf[0].y);
    hmma_f16_zero(o1, ad1[b0 + 1], bf[1].x, bf[1].y);
#pragma unroll
    for (int c = 2; c < 8; c += 2) {
      if (c < nb) {
        hmma_f16_acc(e0, ad0[b0 + c], bf[c].x, bf[c].y);
        hmma_f16_acc(o0, ad0[b0 + c + 1], bf[c + 1].x, bf[c + 1].y);
        hmma_f16_acc(e1, ad1[b0 + c], bf[c].x, bf[c].y);
        hmma_f16_acc(o1, ad1[b0 + c + 1], bf[c + 1].x, bf[c + 1].y);
      }
    }
    float s0[4], s1[4];
    e4m3x4_to_f32(sw[0][G], s0);
    e4m3x4_to_f32(sw[1][G], s1);
    run0[0] = __fmaf_rn(e0[0], s0[0], run0[0]);
    run2[0] = __fmaf_rn(e0[2], s0[1], run2[0]);
    run0[0] = __fmaf_rn(o0[1], s0[2], run0[0]);
    run2[0] = __fmaf_rn(o0[3], s0[3], run2[0]);
    run0[1] = __fmaf_rn(e1[0], s1[0], run0[1]);
    run2[1] = __fmaf_rn(e1[2], s1[1], run2[1]);
    run0[1] = __fmaf_rn(o1[1], s1[2], run0[1]);
    run2[1] = __fmaf_rn(o1[3], s1[3], run2[1]);
  }
  // Lane q = 0 scales the complete FP32 slice sum after both quad folds.
  float *stage = reinterpret_cast<float *>(smem + kFoldOff) + warp * 32;
#pragma unroll
  for (int T = 0; T < 2; ++T) {
    float r0 = run0[T], r2 = run2[T];
    r0 = __fadd_rn(r0, __shfl_xor_sync(0xffffffffu, r0, 1));
    r2 = __fadd_rn(r2, __shfl_xor_sync(0xffffffffu, r2, 1));
    r0 = __fadd_rn(r0, __shfl_xor_sync(0xffffffffu, r0, 2));
    r2 = __fadd_rn(r2, __shfl_xor_sync(0xffffffffu, r2, 2));
    if (q == 0) {
      stage[16 * T + g] = __fmul_rn(r0, alpha2);
      stage[16 * T + 8 + g] = __fmul_rn(r2, alpha2);
    }
  }
  __syncwarp();
  if (lane < kRsRecPerHalf) {
    const int rec = h * kRsRecPerHalf + lane;
    uint32_t w[3];
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      w[i] = 0u;
      if (rs_rec_live(rec, i))
        w[i] = __float_as_uint(stage[3 * lane + i]);
    }
    st_rec(rec_dst, w[0], w[1], w[2], epoch);
  }
}

__device__ __forceinline__ void down_cache_shared(uint32_t act_s, uint32_t scl_s, int g0, int lane, uint32_t (&b0)[5],
                                                  uint32_t (&b1)[5], uint32_t (&sb)[5]) {
#pragma unroll
  for (int i = 0; i < 5; ++i) {
    const int g = g0 + i;
    act_frag(act_s, kMoeActQRowStride, uint32_t(g) * 32u, lane, b0[i], b1[i]);
    sb[i] = lds_u32(scl_s + uint32_t(g) * 16u + uint32_t(lane & 3) * 4u);
  }
}
__device__ __forceinline__ void down_page_shared(RingConsumer &cons, uint32_t page_s, const uint32_t (&b0)[5],
                                                 const uint32_t (&b1)[5], const uint32_t (&sb)[5], int tile, int g0,
                                                 int lane, float (&run)[4]) {
  constexpr uint32_t kScaleOff = page_scale_off(kDownPageTiles, kRoutedFGroups);
  uint4 a[5];
  uint32_t sw[5];
#pragma unroll
  for (int i = 0; i < 5; ++i) {
    const int tg = tile * kRoutedFGroups + g0 + i;
    a[i] = lds_128(page_s + uint32_t(tg) * kFragBytes + uint32_t(lane) * 16u);
    sw[i] = ue8m0_pair_to_bf16x2(lds_u16(page_s + kScaleOff + uint32_t(tg) * 16u + uint32_t(lane >> 2) * 2u));
  }
  cons.release(lane);
#pragma unroll
  for (int i = 0; i < 5; ++i)
    mx_accumulate(a[i], sw[i], b0[i], b1[i], sb[i], run);
}

__device__ __forceinline__ void down_shared_slice(RingConsumer &cons, const MoeArgsMx &a, uint8_t *arena,
                                                  uint32_t epoch, int cta, uint8_t *smem, int tid, int lane, int warp) {
  const int Y = shared_down_owner(cta);
  static_assert(kQ == 1 && size_t(kSharedF / 2) * 8 <= arena::kActRouted - arena::kAct, "shared act records fit");
  // 20 staging threads (lanes 0..19 of warp 0): thread (g, half) takes channels 32 g + 16 half .. + 15 as 8
  // epoch-tagged pair records of arena::kAct (ld.relaxed.gpu.b64: value and tag in one single-copy-atomic access) and
  // polls until the tags of all 20 lanes equal this epoch; the exit is uniform over the 20 lanes (__all_sync) because
  // qmx_group32_bf16_pair shuffles the amax across the lane pair. The low words re-form the BF16 row words.
  if (tid < 2 * kQ * kSharedFGroups) {
    const int q = tid >> 1, half = tid & 1;
    const int t = q / kSharedFGroups, g = q % kSharedFGroups;
    const uint64_t *src = reinterpret_cast<const uint64_t *>(arena + arena::kAct) + (g * 32 + half * 16) / 2;
    uint64_t r[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
      r[i] = ld_relaxed_gpu_b64(src + i);
    static_assert(2 * kQ * kSharedFGroups == 20, "lanes 0..19 of warp 0 stage the shared activation");
    for (;;) {
      bool ok = true;
#pragma unroll
      for (int i = 0; i < 8; ++i)
        ok &= uint32_t(r[i] >> 32) == epoch;
      if (__all_sync(0xfffffu, ok))
        break;
#pragma unroll
      for (int i = 0; i < 8; ++i)
        if (uint32_t(r[i] >> 32) != epoch)
          r[i] = ld_relaxed_gpu_b64(src + i);
    }
    const uint4 v[2] = {make_uint4(uint32_t(r[0]), uint32_t(r[1]), uint32_t(r[2]), uint32_t(r[3])),
                        make_uint4(uint32_t(r[4]), uint32_t(r[5]), uint32_t(r[6]), uint32_t(r[7]))};
    qmx_group32_bf16_pair(v, smem + kDownActOff + t * kMoeActQRowStride + g * 32,
                          reinterpret_cast<uint16_t *>(smem + kDownAScaleOff) + g * kQCap + t, tid);
  }
  consumer_sync();
  const uint32_t act_s = smem_u32(smem + kDownActOff), scl_s = smem_u32(smem + kDownAScaleOff);
  const int tile = warp >> 1, g0 = (warp & 1) * 5;
  uint32_t b0[5], b1[5], sb[5];
  down_cache_shared(act_s, scl_s, g0, lane, b0, b1, sb);
#pragma unroll 1
  for (int p = shared_down_first_page(cta); p < shared_down_end_page(cta); ++p) {
    float *fold = reinterpret_cast<float *>(smem + kFoldOff + (p & 1) * kSharedDownFoldBankBytes);
    const uint32_t page_s = cons.acquire();
    float run[4] = {0.f, 0.f, 0.f, 0.f};
    down_page_shared(cons, page_s, b0, b1, sb, tile, g0, lane, run);
    store_partial8(fold, 16, warp, 0, lane, run);
    consumer_sync();
    for (int i = tid; i < kQ * kRsRecPerTok; i += kConsumerThreads) {
      const int t = i / kRsRecPerTok, rec = i % kRsRecPerTok;
      uint32_t w[3];
#pragma unroll
      for (int q = 0; q < 3; ++q) {
        const int r = rs_rec_row(rec, q), tl = r >> 4, rr = r & 15;
        float val = 0.f;
        if (rs_rec_live(rec, q)) {
          const float p0 = fold[((2 * tl) * kQCap + t) * 16 + rr];
          const float p1 = fold[((2 * tl + 1) * kQCap + t) * 16 + rr];
          val = __fadd_rn(__fadd_rn(0.f, p0), p1);
        }
        w[q] = __float_as_uint(val);
      }
      st_rec(a.peers[Y] + arena::moe_inbox1_off(epoch, a.rank, p, t, kTopExperts, rec), w[0], w[1], w[2], epoch);
    }
  }
}

__device__ __forceinline__ void owner_poll_sum(const uint8_t *base, size_t stride, uint32_t epoch, float &a0, float &a1,
                                               float &a2) {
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
  float t0[kWorld / 2], t1[kWorld / 2], t2[kWorld / 2];
#pragma unroll
  for (int src = 0; src < kWorld / 2; ++src) {
    t0[src] = __fadd_rn(__uint_as_float(uint32_t(lo[src])), __uint_as_float(uint32_t(lo[src + kWorld / 2])));
    t1[src] =
        __fadd_rn(__uint_as_float(uint32_t(lo[src] >> 32)), __uint_as_float(uint32_t(lo[src + kWorld / 2] >> 32)));
    t2[src] = __fadd_rn(__uint_as_float(uint32_t(hi[src])), __uint_as_float(uint32_t(hi[src + kWorld / 2])));
  }
#pragma unroll
  for (int w = kWorld >> 2; w > 0; w >>= 1)
#pragma unroll
    for (int i = 0; i < w; ++i) {
      t0[i] = __fadd_rn(t0[i], t0[i + w]);
      t1[i] = __fadd_rn(t1[i], t1[i + w]);
      t2[i] = __fadd_rn(t2[i], t2[i + w]);
    }
  a0 = round_bf16(t0[0]);
  a1 = round_bf16(t1[0]);
  a2 = round_bf16(t2[0]);
}

__device__ __forceinline__ void owner_token(const MoeArgsMx &a, uint8_t *arena, uint32_t epoch, int t, int part,
                                            uint8_t *smem, int tid) {
  const Route &R = *reinterpret_cast<const Route *>(smem + kRouteOff);
  float *comp = reinterpret_cast<float *>(smem + kOwnerSumOff);
  const int lane = tid & 31;
  Counter::at(arena, kCntNorm).wait(tid, uint32_t(kQ) * epoch);
  const int cp = part;
  const int row0 = part * kDownRowsPerPage;
  const int col0 = a.rank * kOwnerRows;
  constexpr int kPairs = kDownRowsPerPage / 2;
  static_assert(kPairs == 32, "OWNER-SHFL: lane L of every warp forms hidden pair L");
  uint32_t rw = 0u;
  if (tid < kPairs)
    rw = *reinterpret_cast<const uint32_t *>(a.residual_out + size_t(t) * kH + col0 + row0 + 2 * tid);

  static_assert((kWorld & (kWorld - 1)) == 0, "cyclic peer order requires a power-of-two world");
  const int remote = tid >> 4, rec_local = tid & 15;
  const bool ag_writer = remote < kWorld - 1 && rec_local < kAgRecPerPage;
  uint8_t *ag_dst = nullptr;
  if (ag_writer)
    ag_dst = a.peers[(a.rank + 1 + remote) & (kWorld - 1)] +
             arena::moe_inbox2_off(epoch, a.rank, t, finalize_rec0(part) + rec_local);
  if (tid < kTokSlots * kRsRecPerTok) {
    const int component = tid / kRsRecPerTok, rec = tid - component * kRsRecPerTok;
    constexpr size_t kSrcStride = arena::moe_inbox1_off(0, 1, 0, 0, 0, 0) - arena::moe_inbox1_off(0, 0, 0, 0, 0, 0);
    float v0, v1, v2;
    owner_poll_sum(arena + arena::moe_inbox1_off(epoch, 0, cp, t, component, rec), kSrcStride, epoch, v0, v1, v2);
    const int local = rs_rec_row(rec, 0);
    comp[component * kDownRowsPerPage + local] = v0;
    if (rs_rec_live(rec, 1))
      comp[component * kDownRowsPerPage + local + 1] = v1;
    if (rs_rec_live(rec, 2))
      comp[component * kDownRowsPerPage + local + 2] = v2;
  }
  consumer_sync();
  const float w0 = R.w[t][0], w1 = R.w[t][1], w2 = R.w[t][2], w3 = R.w[t][3];
  const auto merge_row = [&](int lr) -> float {
    float routed = __fmul_rn(comp[lr], w0);
    routed = __fadd_rn(routed, __fmul_rn(comp[kDownRowsPerPage + lr], w1));
    routed = __fadd_rn(routed, __fmul_rn(comp[2 * kDownRowsPerPage + lr], w2));
    routed = __fadd_rn(routed, __fmul_rn(comp[3 * kDownRowsPerPage + lr], w3));
    routed = round_bf16(routed);
    return __fadd_rn(routed, comp[kTopExperts * kDownRowsPerPage + lr]);
  };

  const int lr = 2 * lane;
  const uint32_t hpair = pack_bf16x2(merge_row(lr), merge_row(lr + 1));
  // The all-gather push (critical: the next attention kernel waits for it) before the local row stores.
  uint32_t w[3];
#pragma unroll
  for (int q = 0; q < 3; ++q) {
    const int pair = 3 * rec_local + q;
    const uint32_t v = __shfl_sync(0xffffffffu, hpair, pair & 31);
    w[q] = pair < kPairs ? v : 0u;
  }
  if (ag_writer)
    st_rec(ag_dst, w[0], w[1], w[2], epoch);
  if (tid < kPairs) {
    const size_t o = size_t(t) * kH + col0 + row0 + lr;
    *reinterpret_cast<uint32_t *>(a.hidden_states + o) = hpair;
    *reinterpret_cast<uint32_t *>(a.output + o) =
        pack_bf16x2(__fadd_rn(bf16_lo(hpair), bf16_lo(rw)), __fadd_rn(bf16_hi(hpair), bf16_hi(rw)));
  }
}

__device__ __forceinline__ void tail_token(const MoeArgsMx &a, uint8_t *arena, uint32_t epoch, int t, int part,
                                           int tid) {
  Counter::at(arena, kCntNorm).wait(tid, uint32_t(kQ) * epoch);
  const int peer_group = tid >> 4, rec_lane = tid & 15;
  const bool ok = peer_group < kWorld - 1 && rec_lane < kAgRecPerPage;
  if (ok) {
    const int o = (a.rank - 1 - peer_group) & (kWorld - 1);
    const int rec = finalize_rec0(part) + rec_lane;
    const int c0 = part * kDownRowsPerPage + kRecElems * rec_lane;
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
        op[q] = pack_bf16x2(__fadd_rn(bf16_lo(w[q]), bf16_lo(rw[q])), __fadd_rn(bf16_hi(w[q]), bf16_hi(rw[q])));
      }
    }
  }
}

constexpr uint32_t kActRoutedBytes = uint32_t(arena::kActRecCopies) * kTopExperts * kRoutedF * 8u;
static_assert((arena::kActRouted & 15) == 0 && kActRoutedBytes % 16u == 0u,
              "bulk prefetch: 16-B aligned region and size");
__device__ __forceinline__ void act_records_l2_warm(uint8_t *arena) {
  prefetch_l2_bulk(arena + arena::kActRouted, kActRoutedBytes);
}
// OWNER part cp: this epoch's reduce-scatter records of the 16 sources (all 5 slots, token 0) are L2-warmed at kernel
// entry, so the peers' NVLink stores never land on cold lines however early they arrive. Value-free.
__device__ __forceinline__ void rs_records_l2_warm(uint8_t *arena, uint32_t epoch, int cp) {
  static_assert((arena::kMoeInbox1 & 15) == 0 && (uint32_t(kTokSlots) * kRsRecPerTok * kRecBytes) % 16u == 0u,
                "bulk prefetch: 16-B aligned blocks");
#pragma unroll 1
  for (int src = 0; src < kWorld; ++src)
    prefetch_l2_bulk(arena + arena::moe_inbox1_off(epoch, src, cp, 0, 0, 0),
                     uint32_t(kTokSlots) * kRsRecPerTok * kRecBytes);
}
// This epoch's all-gather records land from the 15 peers' OWNER CTAs at the end of the kernel; with no TAIL nobody polls
// them before the next x reader starts. Warm their lines here (value-free) so the reader's polls hit L2.
__device__ __forceinline__ void ag_records_l2_warm(uint8_t *arena, int rank, uint32_t epoch) {
#pragma unroll 1
  for (int o = 0; o < kWorld; ++o)
    if (o != rank)
      prefetch_l2_bulk(arena + arena::moe_inbox2_off(epoch, o, 0, 0), uint32_t(kMoeAgRecPerTok) * kRecBytes);
}

constexpr int kGuInFlight = 4;
static_assert(kGuInFlight < kRingSlots && route_issue_pages(2u) <= kGuInFlight,
              "the route-issued GU pages fit the in-flight window; the window is narrower than the ring");
// Value-free translation warm of a selected slot: 16 B per 2 MiB of its GU and Down pages.
__device__ __forceinline__ void slot_tlb_warm(const uint8_t *gslot, const uint8_t *dslot, size_t gbytes,
                                              size_t dbytes) {
#pragma unroll 1
  for (size_t off = size_t(2) << 20; off < gbytes; off += size_t(2) << 20)
    prefetch_l2_bulk(gslot + off, 16u);
  prefetch_l2_bulk(gslot + gbytes - 16, 16u);
#pragma unroll 1
  for (size_t off = 0; off < dbytes; off += size_t(2) << 20)
    prefetch_l2_bulk(dslot + off, 16u);
  prefetch_l2_bulk(dslot + dbytes - 16, 16u);
}
__device__ __forceinline__ void producer_main(RingProducer &prod, const MoeArgsMx &a, int cta,
                                              uint8_t *smem, uint8_t *arena, uint32_t epoch,
                                              uint32_t sel_bar_s, uint32_t sel_all_bar_s, uint32_t gu4_bars_s) {
  (void)sel_all_bar_s;
  const int rjob = router_job(cta);
  if (rjob >= 0) {

    {

      static_assert(1 < kRingSlots, "router K-half-1 page is ring item 1 in slot 1, phase 0");
      mbar_wait(prod.ring.full_s + 8u * 1u, 0u);
    }
    if (!is_expert_worker_cta(cta))
      return;

    const int t = gu_token(cta);

    const Route &R = *reinterpret_cast<const Route *>(smem + kRouteOff);
    mbar_wait(sel_bar_s, 0);
    const int s = expert_selection(cta), expert = R.ids[t][s];
    const int l = expert_local(cta);
    const size_t gexp = a.nvfp4 ? kGuExpert4Bytes : kGuExpertBytes;
    const size_t dexp = a.nvfp4 ? kDownExpert4Bytes : kDownExpertBytes;
    const uint32_t gpage = a.nvfp4 ? kGuPage4Bytes : kGuPageBytes, dpage = a.nvfp4 ? kDownPage4Bytes : kDownPageBytes;
    if (is_routed_gu_cta(cta)) {
      const uint8_t *gslot = a.gu_pages + size_t(expert) * gexp;
      if (l == 0)
        slot_tlb_warm(gslot, a.down_pages + size_t(expert) * dexp, gexp, dexp);
      const int p0 = route_issue_pages(prod.item);
      if (a.nvfp4) {
        // Flat GU slots: stream items p0 .. 7 go straight into slots p0 .. 7 at sel_bar; the consumer lane that
        // arrives on sel_bar issues items 0 .. p0 - 1 itself. Both issues overwrite router-page bytes and both run
        // behind the consumers' fence.proxy.async + barriers of router_logits (this one through the sel_bar acquire).
        // No in-flight window, no slot reuse, every barrier used once at parity 0.
#pragma unroll 1
        for (int p = p0; p < kGuPagesPerWorker; ++p) {
          const uint32_t full = gu4_bars_s + 8u * uint32_t(p);
          mbar_arrive_expect_tx(full, gpage);
          bulk_g2s_hint(prod.ring.ring_s + gu4_flat_page_off(p),
                        gslot + size_t(gu_page_pos(l, gu_stream_page4(p))) * gpage, gpage, full, prod.policy);
        }
        // The issued counter (it gates the Down-only workers' Down page requests) is arrived once stream item p0, the
        // first producer-issued item, has landed. Timing only: the counter orders no data.
        ring_mbar_wait(gu4_bars_s + 8u * uint32_t(p0), 0u);
        gu_issued_arrive(arena, s);
        // This worker's Down pages into their own bytes (gu4_down_dst), issued only after consumer tid 0 arrived on
        // kGu4XqDoneBar behind stage_xq_private4's fence.proxy.async + bar.sync: every consumer's generic access of
        // the staging rows precedes these async-proxy writes.
        ring_mbar_wait(gu4_bars_s + 8u * uint32_t(kGu4XqDoneBar), 0u);
        const uint8_t *dslot4 = a.down_pages + size_t(expert) * dexp;
        const uint32_t smem_s = smem_u32(smem);
#pragma unroll 1
        for (int p = 0; p < kDownPagesPerWorker; ++p) {
          const uint32_t full = gu4_bars_s + 8u * uint32_t(kGuPagesPerWorker + p);
          mbar_arrive_expect_tx(full, dpage);
          bulk_g2s_hint(gu4_down_dst(smem_s, prod.ring.ring_s, p), dslot4 + size_t(down_page_pos(l, p)) * dpage,
                        dpage, full, prod.policy);
        }
        return;
      }
      prod.item += uint32_t(p0);
#pragma unroll 1
      for (int p = p0; p < gu_tile_count(cta) * kGuPages; ++p) {
        // At most kGuInFlight GU pages of this worker requested but not consumed (the ring alone allows kRingSlots):
        // page p also waits until page p - kGuInFlight was consumed. Scheduling only (same pages, same ring items).
        if (p >= kGuInFlight) {
          const uint32_t j = prod.item - uint32_t(kGuInFlight);
          ring_mbar_wait(prod.ring.empty_s + (j % uint32_t(kRingSlots)) * 8u, (j / uint32_t(kRingSlots)) & 1u);
        }
        prod.page(gslot + size_t(gu_page_pos(l, p)) * gpage, gpage);
      }
      gu_issued_arrive(arena, s);
    } else {
      gu_issued_wait(arena, s, epoch);
    }
    const uint8_t *dslot = a.down_pages + size_t(expert) * dexp;
#pragma unroll 1
    for (int p = 0; p < kDownPagesPerWorker; ++p) {
      prod.page(dslot + size_t(down_page_pos(l, p)) * dpage, dpage);
    }
    return;
  }
  if (is_token_cta(cta)) {

    constexpr int t = 0;
    static_assert(!is_routed_gu_cta(0) && !is_routed_gu_cta(kTokenCtas - 1), "token CTAs are Down-only workers");
    const Route &R = *reinterpret_cast<const Route *>(smem + kRouteOff);
    mbar_wait(sel_bar_s, 0);
    const int s = expert_selection(cta), expert = R.ids[t][s];
    const int l = expert_local(cta);
    gu_issued_wait(arena, s, epoch);
    const uint32_t dpage = a.nvfp4 ? kDownPage4Bytes : kDownPageBytes;
    const uint8_t *dslot = a.down_pages + size_t(expert) * (a.nvfp4 ? kDownExpert4Bytes : kDownExpertBytes);
#pragma unroll 1
    for (int p = 0; p < kDownPagesPerWorker; ++p) {
      prod.page(dslot + size_t(down_page_pos(l, p)) * dpage, dpage);
    }
    return;
  }
  if (is_shared_gu_cta(cta)) {
    // MXFP8 layers: the shared GU page burst waits until every router CTA published its logits, so it does not share
    // the L2 with the critical logit publish / ROUTE polls (the shared path has slack until the OWNER). NVFP4 layers
    // skip the wait and the burst starts at once. Timing only.
    if (!a.nvfp4) {
      const Counter published = Counter::at(arena, kCntRouterPub);
      while (!published.reached(uint32_t(kRouterCtas) * epoch)) {
      }
    }
    if (owner_part(cta) >= 0)
      rs_records_l2_warm(arena, epoch, owner_part(cta));
    const int first_tile = shared_gu_role(cta) * kSharedGuTiles;
    const uint8_t *gbase = a.sh_gu_pages + size_t(first_tile) * kGuPages * kGuPageBytes;
#pragma unroll 1
    for (int p = 0; p < kSharedGuTiles * kGuPages; ++p)
      prod.page(gbase + size_t(p) * kGuPageBytes, kGuPageBytes);
    if (is_shared_down_cta(cta)) {
      const int Y = shared_down_owner(cta);
      const uint8_t *dbase = a.sh_down_pages + size_t(Y * kDownPagesPerSlice) * kDownPageBytes;
#pragma unroll 1
      for (int p = shared_down_first_page(cta); p < shared_down_end_page(cta); ++p)
        prod.page(dbase + size_t(p) * kDownPageBytes, kDownPageBytes);
    }
  }
}

} // namespace moe
} // namespace m3moe
