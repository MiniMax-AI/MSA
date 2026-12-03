#pragma once
#include "include/sm100/common/layout.hpp"
#include "include/sm100/common/numeric.cuh"
#include <cstdint>
#include <cuda_runtime.h>

namespace mega_moe_b1::kernels {
constexpr int kSlots = 4, kSlotBytes = 32768, kRingOffset = 8192;
constexpr int kBridgeOffset = 1024;
static_assert(T == 8 && K == 4 && I == 384 && H == 6144 && WORLD == 8);
static_assert(I == kShared * 32 && H == kShared * kSharedRows,
              "twelve shared CTAs cover FC1 and FC2");
// Twelve K512 router jobs per four-expert tile of an owner rank's 32 experts
// use otherwise route-blocked CTAs while retaining full FP32 products and
// fixed-order FP32 partials.
constexpr int kRouterSplits = 12, kRouterJobs = 8 * kRouterSplits;
// Fused FC2 + combine: routed CTA role owns output rows [384c, 384c+384) of its
// token for all four routes, c = role % 16.
constexpr int kChunkRows = H / 16, kChunkTiles = kChunkRows / 128;
static_assert(kChunkRows % 128 == 0 && kChunkTiles * K == 12 && kRouted == T * 16);

__device__ inline uint8_t *arena(Args const &a, int rank) {
  return reinterpret_cast<uint8_t *>(a.ready[rank]);
}
__device__ inline uint32_t *word(Args const &a, size_t offset, int index) {
  return reinterpret_cast<uint32_t *>(arena(a, a.rank) + offset + size_t(index) * 16);
}
__device__ inline float *shared_partials(Args const &a) {
  return reinterpret_cast<float *>(arena(a, a.rank) + kSharedPartials);
}
__device__ inline int token(int role) { return role / 16; }
// Whether this rank belongs to the owner group (the group holding the tokens).
__device__ inline bool is_owner(Args const &a) { return a.rank / GROUP_RANKS == a.owner_group; }
__device__ inline int selected(int role) { return (role % 16) / 4; }
__device__ inline int slab(int role) { return role % 4; }
__device__ inline int route(int role) { return token(role) * K + selected(role); }
__device__ inline int chunk(int role) { return role % 16; }
__device__ inline uint32_t load_gpu(uint32_t const *p) {
  uint32_t value;
  asm volatile("ld.acquire.gpu.global.u32 %0,[%1];" : "=r"(value) : "l"(p) : "memory");
  return value;
}
__device__ inline uint32_t load_relaxed_gpu(uint32_t const *p) {
  uint32_t value;
  asm volatile("ld.relaxed.gpu.global.u32 %0,[%1];" : "=r"(value) : "l"(p) : "memory");
  return value;
}
__device__ inline void store_gpu(uint32_t *p, uint32_t value) {
  asm volatile("st.release.gpu.global.u32 [%0],%1;" ::"l"(p), "r"(value) : "memory");
}
__device__ inline void wait_gpu(uint32_t const *p, uint32_t epoch) {
  while (int32_t(load_gpu(p) - epoch) < 0)
    __nanosleep(64);
}
__device__ inline void wait_local(Args const &a, size_t off, int index, uint32_t epoch) {
  wait_gpu(word(a, off, index), epoch);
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
__device__ inline void arrive_bar(uint32_t p, int count = 1) {
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _,[%0],%1;" ::"r"(p), "r"(count)
               : "memory");
}
__device__ inline void consumer_sync() { asm volatile("bar.sync 1,256;" ::: "memory"); }
// Route selection leaves this CTA's token routes in shared memory: a one-shot
// readiness barrier, the four expert IDs and their normalized FP32 weights.
// Two early router-page barriers and the selection scratch are also fixed.
constexpr int kRouterBar = 784, kRouteBar = 976, kRouteIds = 984, kRouteWeights = 1000;
// One-shot barrier: two idle consumer warps have acquired the shared down
// publications of this CTA's output chunk and staged them with the residual.
constexpr int kSharedSeenBar = 1016;
constexpr int kRouteScratch = 2560;
// Shared CTAs: one-shot barrier, the eight input-pack publications acquired.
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
  int tid;
};
struct Context {
  int tid;
  uint32_t local_epoch, comm_epoch;
  uint32_t tmem;
  uint8_t *smem;
  float *bridge;
  Producer producer;
  Consumer consumer;
  float *shared_down;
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
// Fused routed FC1 outputs (the FC2 input row) travel as single-copy-atomic
// 16-byte records {12 code bytes, epoch} indexed [route][slab][part]: part p
// holds bytes 12p..12p+11 of the slab's 60-byte block (48 NVFP4 value bytes,
// six UE4M3 scale bytes, six pad bytes). The epoch tag is the readiness signal.
constexpr int kMidCodeBytes = kSlabChannels / 2, kMidScaleBytes = kSlabChannels / 16;
constexpr int kMidParts = (kMidCodeBytes + kMidScaleBytes + 11) / 12;
static_assert(kMidCodeBytes % 12 == 0 && kMidParts == kMidCodeBytes / 12 + 1 &&
              kMidScaleBytes <= 8);
constexpr size_t kRoutedMidRecords = size_t(10) << 20;
static_assert(kRoutedMidRecords + size_t(T) * K * 4 * kMidParts * 16 <= (size_t(11) << 20));
__device__ __forceinline__ uint4 *routed_mid_record(Args const &a, int route, int slab, int part) {
  return reinterpret_cast<uint4 *>(arena(a, a.rank) + kRoutedMidRecords) +
         (size_t(route) * 4 + slab) * kMidParts + part;
}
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
__device__ inline void publish_local(Context const &c, Args const &a, size_t off, int index) {
  // bar.sync orders every participating consumer's prior global writes into
  // the leader's causality chain. The leader's GPU-scope release then
  // publishes that complete chain; a device fence in every lane is redundant.
  consumer_sync();
  if (c.tid == 0)
    store_gpu(word(a, off, index), c.local_epoch);
}
} // namespace mega_moe_b1::kernels
