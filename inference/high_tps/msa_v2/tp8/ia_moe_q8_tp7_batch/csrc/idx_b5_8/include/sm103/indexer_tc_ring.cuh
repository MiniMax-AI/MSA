#pragma once
// The page ring of the index kernel's projection unit engine (namespace m3idxtc): the producer
// warps stream weight pages into kRingSlots shared-memory slots (full / empty mbarriers per slot),
// the consumer warps take them in order; a PROJ CTA's kernel-start page copies (produce_a_early);
// and the register split of the two roles.
#include "indexer_tc_sync.cuh"

namespace m3idxtc {
using namespace m3ia;

// Every ring barrier's parity is (item / kRingSlots) & 1 of a per-call item count (written as
// (item >> 2) & 1 below) and the slot is item & (kRingSlots - 1): four slots, a power of two.
static_assert(kRingSlots == 4, "ring parity (item >> 2) & 1 and slot item & 3 assume four slots");
struct Ring {
  uint32_t ring_s;
  uint32_t full_s;
  uint32_t empty_s;
};

// Arrival counts of the ring barriers (both initializers below use them): a full phase completes
// with one arrival per producer warp (ptid 0's with the expected bytes, lanes 0 of producer warps
// 1..3 plain: Producer::page, Producer::page_rest), an empty phase with kConsumerThreads arrivals:
// every consumer thread's (Consumer::release), or, in the projection unit engine's main loop
// (indexer_tc_unit.cuh promote_mainloop, sf_feed_page): lane 0 of each of the kRingFeedWarps
// scale-feed warps (one each, after its warp's generic loads of the slot's scale bytes) and the
// retire lane (the rest, after the page's MMAs completed: the tcgen05.commit chain releases the
// tensor pipe's reads, the feed's own arrivals release its generic reads).
constexpr uint32_t kRingFullArrivals = uint32_t(kProducerWarps);
constexpr uint32_t kRingEmptyArrivals = uint32_t(kConsumerThreads);
constexpr uint32_t kRingFeedWarps = 4;
static_assert(kRingFeedWarps < kRingEmptyArrivals, "the feed's arrivals and the retire lane's");
static_assert(kProducerWarps == 4 && kRingFullArrivals == 4u,
              "Producer::page / page_rest: ptid 0 and the lanes 0 of producer warps 1..3 arrive");
__device__ __forceinline__ void ring_init_barriers(uint64_t *bars) {
  const int lane = int(threadIdx.x) - (kConsumerThreads + 32);
  if (lane >= 0 && lane < kRingSlots) {
    mbar_init(smem_u32(bars + lane), kRingFullArrivals);
    mbar_init(smem_u32(bars + kRingSlots + lane), kRingEmptyArrivals);
    mbar_fence_init();
  }
}
// One thread (the early weight copies of a PROJ CTA, before the entry): every ring barrier,
// initialized as ring_init_barriers does (which then does not run in that CTA).
__device__ __forceinline__ void ring_init_barriers_one(uint64_t *bars) {
#pragma unroll
  for (int s = 0; s < kRingSlots; ++s) {
    mbar_init(smem_u32(bars + s), kRingFullArrivals);
    mbar_init(smem_u32(bars + kRingSlots + s), kRingEmptyArrivals);
  }
  mbar_fence_init();
}
__device__ __forceinline__ Ring make_ring(uint8_t *ring, uint64_t *bars) {
  return Ring{smem_u32(ring), smem_u32(bars), smem_u32(bars + kRingSlots)};
}

struct Consumer {
  Ring ring;
  uint32_t item;

  __device__ __forceinline__ void release(int) {
    const uint32_t slot = item & (kRingSlots - 1);
    __syncwarp();
    mbar_arrive(ring.empty_s + slot * 8);
    ++item;
  }
};

struct Producer {
  Ring ring;
  uint32_t item;
  int ptid;
  uint64_t policy;
  __device__ __forceinline__ void wait_empty() const {
    const uint32_t slot = item & (kRingSlots - 1);
    mbar_wait(ring.empty_s + slot * 8, ((item >> 2) & 1u) ^ 1u);
  }

  __device__ __forceinline__ void page(const void *src, uint32_t bytes) {
    wait_empty();
    const uint32_t slot = item & (kRingSlots - 1);
    const uint32_t full = ring.full_s + slot * 8;
    if (ptid == 0) {
      mbar_arrive_expect_tx(full, bytes);
      bulk_g2s_hint(ring.ring_s + slot * kRingSlotBytes, src, bytes, full, policy);
    } else if ((ptid & 31) == 0) {
      mbar_arrive(full);
    }
    ++item;
  }

  // All producer threads: items item .. item + n - 1 were issued by ptid 0 (produce_a_early, the
  // ring's first use: no slot to wait for); the other producer warps' lanes 0 arrive.
  __device__ __forceinline__ void page_rest(int n) {
#pragma unroll 1
    for (int j = 0; j < n; ++j) {
      if (ptid != 0 && (ptid & 31) == 0)
        mbar_arrive(ring.full_s + (item & (kRingSlots - 1)) * 8);
      ++item;
    }
  }
};

// ptid 0 alone, the ring's first use in the call (every slot free): items 0 .. n - 1 = pages
// 0 .. n - 1 at src + j bytes, ptid 0's part of Producer::page (its arrival with the expected bytes
// and the bulk copy); the other producer warps' arrivals follow in Producer::page_rest.
__device__ __forceinline__ void produce_a_early(const Ring &ring, const uint8_t *src, int n,
                                                uint32_t bytes) {
  const uint64_t policy = l2_evict_first();
#pragma unroll 1
  for (int j = 0; j < n; ++j) {
    const uint32_t full = ring.full_s + uint32_t(j) * 8u;
    mbar_arrive_expect_tx(full, bytes);
    bulk_g2s_hint(ring.ring_s + uint32_t(j) * kRingSlotBytes, src + size_t(j) * bytes, bytes, full,
                  policy);
  }
}
__device__ __forceinline__ Producer make_producer(const Ring &ring) {
  Producer p;
  p.ring = ring;
  p.item = 0;
  p.ptid = int(threadIdx.x) - kConsumerThreads;
  p.policy = l2_evict_first();
  return p;
}

__device__ __forceinline__ void setmaxnreg_consumer() {
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(kConsumerRegs));
}
__device__ __forceinline__ void setmaxnreg_producer() {
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(kProducerRegs));
}

} // namespace m3idxtc
