#pragma once
#include "ia_m3_sync.cuh"

namespace m3ia {

struct Ring {
  uint32_t ring_s;
  uint32_t full_s;
  uint32_t empty_s;
};

__device__ __forceinline__ void ring_init_barriers(uint64_t *bars) {
  const int lane = int(threadIdx.x) - (kConsumerThreads + 32);
  if (lane >= 0 && lane < kRingSlots) {
    mbar_init(smem_u32(bars + lane), kProducerWarps);
    mbar_init(smem_u32(bars + kRingSlots + lane), kConsumerThreads);
    mbar_fence_init();
  }
}
__device__ __forceinline__ Ring make_ring(uint8_t *ring, uint64_t *bars) {
  return Ring{smem_u32(ring), smem_u32(bars), smem_u32(bars + kRingSlots)};
}

struct Consumer {
  Ring ring;
  uint32_t item;
  __device__ __forceinline__ uint32_t acquire() const {
    const uint32_t slot = item & (kRingSlots - 1);
    mbar_wait(ring.full_s + slot * 8, (item >> 2) & 1u);
    return ring.ring_s + slot * kRingSlotBytes;
  }

  __device__ __forceinline__ void release(int lane) {
    const uint32_t slot = item & (kRingSlots - 1);
    __syncwarp();
    if (lane == 0)
      mbar_arrive_count(ring.empty_s + slot * 8, 32);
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


  __device__ __forceinline__ void gather_end() { ++item; }
};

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

} // namespace m3ia
