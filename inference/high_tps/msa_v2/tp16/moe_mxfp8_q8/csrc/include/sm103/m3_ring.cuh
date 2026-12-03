// Producer/consumer weight page ring: kRingSlots (5) slots, full[s] (one issuing-thread arrival +
// tx bytes; initialised by the kernel), empty[s] (count kConsumerThreads = 256 credits per item),
// one monotonic item counter per role spanning every OP of the CTA. Item i occupies slot
// i % kRingSlots with FULL / EMPTY phase parity (i / kRingSlots) & 1.
#pragma once
#include "m3_sync.cuh"

namespace m3 {

struct Ring {
  uint32_t ring_s;  // shared address of slot 0
  uint32_t full_s;  // full[0]  (full[s] = full_s + 8 s)
  uint32_t empty_s; // empty[0]
  __device__ __forceinline__ uint32_t slot_addr(uint32_t item) const {
    return ring_s + (item % uint32_t(kRingSlots)) * kRingSlotBytes;
  }
};

__device__ __forceinline__ Ring make_ring(uint8_t *ring, uint64_t *bars) {
  return Ring{smem_u32(ring), smem_u32(bars), smem_u32(bars + kRingSlots)};
}

// ---- consumer side
// --------------------------------------------------------------------------------
struct Consumer {
  Ring ring;
  uint32_t item;
  __device__ __forceinline__ uint32_t acquire() const {
    const uint32_t slot = item % uint32_t(kRingSlots);
    mbar_wait(ring.full_s + slot * 8, (item / uint32_t(kRingSlots)) & 1u);
    return ring.ring_s + slot * kRingSlotBytes;
  }
  // Every consumer retires its own final shared-memory read before the producer can reuse the slot:
  // each lane's mbarrier.arrive (release at CTA scope) orders that lane's prior LDS of the slot,
  // and empty[s] completes only after all 256 lanes have arrived, so no warp-level barrier is
  // needed in front of the arrival.
  __device__ __forceinline__ void release(int) {
    const uint32_t slot = item % uint32_t(kRingSlots);
    mbar_arrive(ring.empty_s + slot * 8);
    ++item;
  }
  // Advance without releasing (terminal pages whose slot is never reused before kernel exit).
  __device__ __forceinline__ void skip_release() { ++item; }
};

// ---- producer side
// ------------------------------------------------------------------------------------ page() is
// called by the one issuing producer thread (ptid 0): expect_tx + bulk copy on the slot's full
// barrier, which the kernel initialises with one arrival. The item counter must enumerate exactly
// the consumer's page sequence.
struct Producer {
  Ring ring;
  uint32_t item;
  int ptid; // 0..127
  uint64_t policy;
  __device__ __forceinline__ void wait_empty() const {
    const uint32_t slot = item % uint32_t(kRingSlots);
    mbar_wait(ring.empty_s + slot * 8,
              ((item / uint32_t(kRingSlots)) & 1u) ^ 1u); // first round passes
  }
  // One whole page from a contiguous global source.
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

} // namespace m3
