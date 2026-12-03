#pragma once
#include "include/sm100/common/layout.hpp"
#include "include/sm100/common/numeric.cuh"
#include <cstdint>
#include <cuda_runtime.h>

namespace moe_b1::kernels {
constexpr int kSlots = 4, kSlotBytes = 32768, kRingOffset = 8192;
constexpr int kBridgeOffset = 1024;
static_assert(T == 8 && K == 4 && I == 384 && H == 6144 && WORLD == 8);
static_assert(I == kShared * 32 && H == kShared * kSharedRows,
              "twelve shared CTAs cover FC1 and FC2");
// Twelve K512 router jobs per four-expert tile of an owner rank's 32 experts,
// one route-kernel CTA each, retaining full FP32 products and fixed-order
// FP32 partials.
constexpr int kRouterSplits = 12, kRouterJobs = 8 * kRouterSplits;
// Routed FC2 CTA and combine CTA `role` own output rows [384c, 384c+384) of
// token role / 16 (FC2: for all four routes), c = role % 16.
constexpr int kChunkRows = H / 16, kChunkTiles = kChunkRows / 128;
static_assert(kChunkRows % 128 == 0 && kChunkTiles * K == 12 && kRouted == T * 16);

__device__ inline uint8_t *arena(Args const &a, int rank) {
  return reinterpret_cast<uint8_t *>(a.ready[rank]);
}
// Programmatic dependent launch. The call is five stream-ordered kernels
// (route, select, FC1, FC2, combine); the last four launch programmatically.
// Every kernel except FC1 lets its successor launch at entry (FC1: see
// pdl_release), and a thread executes pdl_wait() before it reads anything an
// earlier kernel of this call wrote (the wait returns once the predecessor
// grid, and hence every earlier kernel of the call, has completed and its
// memory is visible). The FC2 kernel's route-table read is the one exception
// (see fc2_kernel).
__device__ __forceinline__ void pdl_trigger() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
// Trigger issued after this thread's pdl_wait(): the release fence makes
// everything visible to this thread (all earlier kernels of the call) visible
// to the dependent grid, which starts only after every CTA has triggered.
__device__ __forceinline__ void pdl_release() {
  asm volatile("fence.acq_rel.gpu;" ::: "memory");
  pdl_trigger();
}
// The select kernel's route table: token t's four expert IDs, then their
// normalized FP32 weights, in this rank's arena (identical on every rank).
constexpr size_t kRouteTable = size_t(11) << 20;
__device__ __forceinline__ int *route_table_ids(Args const &a) {
  return reinterpret_cast<int *>(arena(a, a.rank) + kRouteTable);
}
__device__ __forceinline__ float *route_table_weights(Args const &a) {
  return reinterpret_cast<float *>(arena(a, a.rank) + kRouteTable + size_t(T) * K * 4);
}
__device__ inline int token(int role) { return role / 16; }
// Whether this rank belongs to the owner group (the group holding the tokens).
__device__ inline bool is_owner(Args const &a) { return a.rank / GROUP_RANKS == a.owner_group; }
__device__ inline int chunk(int role) { return role % 16; }
__device__ inline uint32_t load_relaxed_gpu(uint32_t const *p) {
  uint32_t value;
  asm volatile("ld.relaxed.gpu.global.u32 %0,[%1];" : "=r"(value) : "l"(p) : "memory");
  return value;
}
__device__ __forceinline__ uint32_t smem_address(void const *p) {
  return uint32_t(__cvta_generic_to_shared(p));
}
__device__ inline void init_bar(uint32_t p, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;" ::"r"(p), "r"(count) : "memory");
}
__device__ inline void wait_bar(uint32_t p, uint32_t phase) {
  asm volatile("{ .reg .pred done; again: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 "
               "done,[%0],%1; @!done bra again; }" ::"r"(p),
               "r"(phase)
               : "memory");
}
// Non-blocking probe of a phase's completion.
__device__ inline bool test_bar(uint32_t p, uint32_t phase) {
  uint32_t done;
  asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.acquire.cta.shared::cta.b64 p,[%1],%2; "
               "selp.u32 %0,1,0,p; }"
               : "=r"(done)
               : "r"(p), "r"(phase)
               : "memory");
  return done != 0;
}
__device__ inline void arrive_bar(uint32_t p, int count = 1) {
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _,[%0],%1;" ::"r"(p), "r"(count)
               : "memory");
}
__device__ inline void consumer_sync() { asm volatile("bar.sync 1,256;" ::: "memory"); }
// Routed CTAs: a one-shot readiness barrier (kRouteBar: the FC1 block
// schedule or the FC2 CTA's token routes), then the token's four expert IDs
// and their normalized FP32 weights (FC2). The route kernel's two router-page
// barriers (kRouterBar) are also fixed.
constexpr int kRouterBar = 784, kRouteBar = 976, kRouteIds = 984, kRouteWeights = 1000;
// One-shot barrier: two idle consumer warps have acquired the shared down
// publications of this CTA's output chunk and staged them.
constexpr int kSharedSeenBar = 1016;
// Shared FC1 CTAs: one-shot barrier, released once producer thread 0's
// griddepcontrol.wait has returned (the input pack is complete).
constexpr int kSharedInputBar = 160;
__device__ __forceinline__ uint8_t *dynamic_smem() {
  extern __shared__ __align__(1024) uint8_t dynamic_smem_base[];
  return dynamic_smem_base;
}
__device__ __forceinline__ void wait_routes() {
  wait_bar(smem_address(dynamic_smem() + kRouteBar), 0);
}
__device__ __forceinline__ int route_expert(int s) {
  return reinterpret_cast<int const *>(dynamic_smem() + kRouteIds)[s];
}
__device__ __forceinline__ float route_weight(int s) {
  return reinterpret_cast<float const *>(dynamic_smem() + kRouteWeights)[s];
}
// Routed FC2 CTAs: producer warp 0 copies its token's routes from the route
// table into shared memory and releases kRouteBar before its wait (the table
// was written two launches back; routed FC1 CTAs release kRouteBar with their
// block schedule, see build_upgate_schedule).
// The table is read at L2 (ld.global.cg), never through a possibly stale L1
// line: the FC2 kernel reads it before its griddepcontrol.wait.
struct RouteLoad {
  int id;
  float weight;
};
__device__ inline RouteLoad fetch_routes(Args const &a, int t, int ptid) {
  RouteLoad r{0, 0.f};
  if (ptid < K) {
    r.id = __ldcg(route_table_ids(a) + t * K + ptid);
    r.weight = __ldcg(route_table_weights(a) + t * K + ptid);
  }
  return r;
}
__device__ inline void store_routes(RouteLoad r, int ptid) {
  if (ptid < K) {
    reinterpret_cast<int *>(dynamic_smem() + kRouteIds)[ptid] = r.id;
    reinterpret_cast<float *>(dynamic_smem() + kRouteWeights)[ptid] = r.weight;
  }
  __syncwarp();
  if (ptid == 0)
    arrive_bar(smem_address(dynamic_smem() + kRouteBar));
}
__device__ inline void producer_sync() { asm volatile("bar.sync 2,128;" ::: "memory"); }

struct Ring {
  uint8_t *payload;
  uint32_t full, empty, done, loaded;
};
__device__ inline Ring make_ring(uint8_t *smem) {
  auto bars = reinterpret_cast<uint64_t *>(smem + 16);
  int const tid = int(threadIdx.x);
  if (tid < kSlots) {
    init_bar(smem_address(bars + tid), 4);
    init_bar(smem_address(bars + kSlots + tid), kConsumers);
    init_bar(smem_address(bars + 2 * kSlots + tid), 1);
    init_bar(smem_address(bars + 3 * kSlots + tid), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  return {smem + kRingOffset, smem_address(bars), smem_address(bars + kSlots),
          smem_address(bars + 2 * kSlots), smem_address(bars + 3 * kSlots)};
}
struct Producer {
  Ring ring;
  uint32_t item = 0;
  int ptid;
  // Routed FC1: at most kUpgateDeepExperts distinct experts (kUpgateInFlight
  // requests in flight, else kUpgateShallow).
  bool deep = false;
  __device__ void publish() {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncwarp();
    if ((ptid & 31) == 0)
      arrive_bar(ring.full + (item & 3) * 8);
    ++item;
  }
};
struct Consumer {
  Ring ring;
  uint32_t item = 0;
};
struct Context {
  int tid;
  uint32_t local_epoch, comm_epoch;
  uint32_t tmem;
  uint8_t *smem;
  float *bridge;
  Producer producer;
  Consumer consumer;
  __device__ bool produces() const { return tid >= kConsumers; }
};
// 16-byte records: one scalar .b128 access is single-copy atomic, so the six
// BF16 payload values and the generation word are observed together
// (SASS STG/LDG.E.128.STRONG.SYS). No separate flag or fence is needed for
// payload/flag ordering; the generation IS the arrival signal.
__device__ inline void combine_st_rec(void *a, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) {
  const uint64_t lo = uint64_t(w0) | (uint64_t(w1) << 32), hi = uint64_t(w2) | (uint64_t(w3) << 32);
  asm volatile("{\n\t.reg .b128 r;\n\tmov.b128 r,{%1,%2};\n\t"
               "st.relaxed.sys.global.b128 [%0],r;\n\t}" ::"l"(a),
               "l"(lo), "l"(hi)
               : "memory");
}
__device__ inline void combine_ld_rec(const void *a, uint64_t &lo, uint64_t &hi) {
  asm volatile("{\n\t.reg .b128 r;\n\tld.relaxed.sys.global.b128 r,[%2];\n\t"
               "mov.b128 {%0,%1},r;\n\t}"
               : "=l"(lo), "=l"(hi)
               : "l"(a)
               : "memory");
}
// Lower bound of the arena regions above the combine records.
constexpr size_t kRoutedRecords = size_t(6) << 20;
__device__ __forceinline__ void routed_record_load(uint4 const *p, uint64_t &lo, uint64_t &hi) {
  asm volatile(
      "{\n\t.reg .b128 r;\n\tld.relaxed.gpu.global.b128 r,[%2];\n\tmov.b128 {%0,%1},r;\n\t}"
      : "=l"(lo), "=l"(hi)
      : "l"(p)
      : "memory");
}
// One 96-channel slab of a route's FC2 input row: 48 NVFP4 code bytes and six
// UE4M3 scale bytes, kMidParts twelve-byte parts. The FC1 kernel writes the
// rows to routed_mid / routed_mid_sf; kRoutedMidRecords bounds an arena region
// of [route][slab][part] 16-byte records below the route table.
constexpr int kMidCodeBytes = kSlabChannels / 2, kMidScaleBytes = kSlabChannels / 16;
constexpr int kMidParts = (kMidCodeBytes + kMidScaleBytes + 11) / 12;
static_assert(kMidCodeBytes % 12 == 0 && kMidParts == kMidCodeBytes / 12 + 1 &&
              kMidScaleBytes <= 8);
constexpr size_t kRoutedMidRecords = size_t(10) << 20;
static_assert(kRoutedMidRecords + size_t(R) * 4 * kMidParts * 16 <= (size_t(11) << 20));
__device__ __forceinline__ void record_store_words(uint4 *p, uint32_t w0, uint32_t w1, uint32_t w2,
                                                   uint32_t epoch) {
  uint64_t const lo = uint64_t(w0) | (uint64_t(w1) << 32);
  uint64_t const hi = uint64_t(w2) | (uint64_t(epoch) << 32);
  asm volatile(
      "{\n\t.reg .b128 r;\n\tmov.b128 r,{%1,%2};\n\tst.relaxed.gpu.global.b128 [%0],r;\n\t}" ::"l"(
          p),
      "l"(lo), "l"(hi)
      : "memory");
}
// Shared down hand-off inside the FC2 kernel: shared CTA s's epilogue thread
// i stores, for every token t, one single-copy-atomic 16-byte record
// {BF16 rows 512s + i + 128m (m = 0..3) of token t, epoch, epoch} at [t][s][i]
// (the kSharedPartials region of the arena). The epoch tag is the
// readiness signal: the routed CTAs poll the records themselves, with no
// separate flag, and use exactly these BF16 values (the partial adds
// BF16(shared)).
constexpr size_t kSharedRecords = kSharedPartials;
static_assert(size_t(T) * kShared * 128 * 16 <= size_t(T) * H * sizeof(float) &&
              kSharedRecords % 16 == 0 && kSharedRows == 4 * 128);
__device__ __forceinline__ uint4 *shared_record(Args const &a, int t, int s, int i) {
  return reinterpret_cast<uint4 *>(arena(a, a.rank) + kSharedRecords) +
         (size_t(t) * kShared + s) * 128 + i;
}
} // namespace moe_b1::kernels
