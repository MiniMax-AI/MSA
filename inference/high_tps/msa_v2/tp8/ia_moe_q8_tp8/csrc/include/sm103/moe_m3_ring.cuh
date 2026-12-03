#pragma once
#include "moe_m3_sync.cuh"

namespace m3moe {

struct Ring {
  uint32_t ring_s;
  uint32_t full_s;
  uint32_t empty_s;
  __device__ __forceinline__ uint32_t slot_addr(uint32_t item) const {
    return ring_s + (item % uint32_t(kRingSlots)) * kRingSlotBytes;
  }
};

__device__ __forceinline__ Ring make_ring(uint8_t *ring, uint64_t *bars) {
  return Ring{smem_u32(ring), smem_u32(bars), smem_u32(bars + kRingSlots)};
}

struct Consumer {
  Ring ring;
  uint32_t item;
  __device__ __forceinline__ uint32_t acquire() const {
    const uint32_t slot = item % uint32_t(kRingSlots);
    mbar_wait(ring.full_s + slot * 8, (item / uint32_t(kRingSlots)) & 1u);
    return ring.ring_s + slot * kRingSlotBytes;
  }

  __device__ __forceinline__ void release(int) {
    const uint32_t slot = item % uint32_t(kRingSlots);
    mbar_arrive(ring.empty_s + slot * 8);
    ++item;
  }

  __device__ __forceinline__ void skip_release() { ++item; }
};

struct Producer {
  Ring ring;
  uint32_t item;
  int ptid;
  uint64_t policy;
  __device__ __forceinline__ void wait_empty() const {
    const uint32_t slot = item % uint32_t(kRingSlots);
    mbar_wait(ring.empty_s + slot * 8, ((item / uint32_t(kRingSlots)) & 1u) ^ 1u);
  }

  __device__ __forceinline__ void page(const void *src, uint32_t bytes) {
    wait_empty();
    const uint32_t slot = item % uint32_t(kRingSlots);
    const uint32_t full = ring.full_s + slot * 8;
    if (ptid == 0) {
      mbar_arrive_expect_tx(full, bytes);
      bulk_g2s_hint(ring.ring_s + slot * kRingSlotBytes, src, bytes, full, policy);
    } else if ((ptid & 31) == 0) {
      mbar_arrive(full);
    }
    ++item;
  }
};

__device__ __forceinline__ Producer make_producer(const Ring &ring) {
  Producer p;
  p.ring = ring;
  p.item = 0;
  p.ptid = int(threadIdx.x) - kConsumerThreads;
  p.policy = l2_evict_first();
  return p;
}

} // namespace m3moe
