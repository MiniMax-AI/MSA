#pragma once
#include "ia_m3_sync.cuh"

namespace m3ia {

// The unit phases' weight ring uses kASlots = 3 of the kRingSlots ring slots (slot = item mod 3,
// phase = (item / 3) & 1); the fourth slot's bytes hold the units' third B stage (ia_attn_unit.cuh
// BGeo).
constexpr uint32_t kASlots = 3;
static_assert(kASlots < uint32_t(kRingSlots), "the fourth ring slot is the third B stage");
__device__ __forceinline__ uint32_t ring_slot(uint32_t item) { return item % kASlots; }
__device__ __forceinline__ uint32_t ring_phase(uint32_t item) { return (item / kASlots) & 1u; }

struct Ring {
  uint32_t ring_s;
  uint32_t full_s;
};

__device__ __forceinline__ void ring_init_barriers(uint64_t *bars) {
  const int lane = int(threadIdx.x) - (kConsumerThreads + 32);
  if (lane >= 0 && lane < kRingSlots) {
    mbar_init(smem_u32(bars + lane), kProducerWarps);
    mbar_fence_init();
  }
}
__device__ __forceinline__ Ring make_ring(uint8_t *ring, uint64_t *bars) {
  return Ring{smem_u32(ring), smem_u32(bars)};
}

struct Consumer {
  Ring ring;
  uint32_t item;
};

struct Producer {
  Ring ring;
  uint32_t item;
  int ptid;
  // the shared address of the unit engine's mma barriers (mma[slot] at + 8 slot), set by the layer
  // kernel at entry (attention_body) before any page: a slot is free once the tcgen05.commit of its
  // previous page's MMAs -- the last readers of the slot -- completed. One commit per page on
  // mma[slot] in every unit phase (and one ring item per page), so its completions count the slot's
  // pages one for one: the MMA commit releases the slot
  uint32_t mma_s;
  __device__ __forceinline__ void wait_empty() const {
    const uint32_t slot = ring_slot(item);
    mbar_wait(mma_s + slot * 8, (ring_phase(item)) ^ 1u);
  }

  // a page copied with the default L2 policy
  __device__ __forceinline__ void page(const void *src, uint32_t bytes) {
    wait_empty();
    const uint32_t slot = ring_slot(item);
    const uint32_t full = ring.full_s + slot * 8;
    if (ptid == 0) {
      mbar_arrive_expect_tx(full, bytes);
      bulk_g2s(ring.ring_s + slot * kRingSlotBytes, src, bytes, full);
    } else if ((ptid & 31) == 0 && ptid != 32) {
      // warp 9's lane 0 (ptid 32, the B lane) makes its arrival with its B stage's expect_tx
      // (issue_b), not here: the B stage completes on the ring's full barrier
      mbar_arrive(full);
    }
    ++item;
  }
  // page() issued by producer warp 8 alone (the split producer of OPROJ: the other producer warps
  // take no part in the ring): ptid 0 makes kProducerWarps - 1 arrivals of the slot's full barrier
  // (its arrive.expect_tx and kProducerWarps - 2 plain ones) before the copy, the B lane the last
  // one with its B stage's expect_tx, so every phase of the barrier completes on kProducerWarps
  // arrivals and the bytes of the copy and the B stage; the other producer threads advance item by
  // the same page count (skip_pages).
  __device__ __forceinline__ void page_solo(const void *src, uint32_t bytes) {
    wait_empty();
    const uint32_t slot = ring_slot(item);
    const uint32_t full = ring.full_s + slot * 8;
    if (ptid == 0) {
      // kProducerWarps - 1 of the slot's arrivals: the last is the B lane's (ptid 32), whose page's
      // B stage completes on this barrier too (issue_b with ring_full_s; the stage is the slot: B
      // item == ring item)
      mbar_arrive_expect_tx(full, bytes);
      mbar_arrive_count(full, uint32_t(kProducerWarps - 2));
      bulk_g2s(ring.ring_s + slot * kRingSlotBytes, src, bytes, full);
    }
    ++item;
  }
  __device__ __forceinline__ void skip_pages(int n) { item += uint32_t(n); }
};

__device__ __forceinline__ Producer make_producer(const Ring &ring) {
  Producer p;
  p.ring = ring;
  p.item = 0;
  p.ptid = int(threadIdx.x) - kConsumerThreads;
  p.mma_s = 0u;
  return p;
}

} // namespace m3ia
