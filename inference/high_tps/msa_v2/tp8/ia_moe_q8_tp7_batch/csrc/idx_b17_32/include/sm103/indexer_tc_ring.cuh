#pragma once
// The page ring of the index kernel's projection unit engine (namespace m3idxtc): the producer
// warps stream weight pages into kUnitRingSlots shared-memory slots (full / empty mbarriers per
// slot), the consumer warps take them in order; and the register split of the two roles.
#include "indexer_tc_sync.cuh"

namespace m3idxtc {
using namespace m3ia;

// The PROJ weight ring runs on kUnitRingSlots of the ABI's kRingSlots slots: slot 3's bytes hold
// the unit engine's third B stage (indexer_tc_unit.cuh), so a page's slot is item % 3 and the
// barrier phase of a slot is (item / 3) & 1 (the ring items of a call start at 0 in every CTA).
constexpr int kUnitRingSlots = 3;
static_assert(kUnitRingSlots >= 2 && kUnitRingSlots < kRingSlots,
              "the weight ring leaves one ABI slot to the third B stage");
__host__ __device__ __forceinline__ uint32_t ring_slot(uint32_t item) {
  return item % uint32_t(kUnitRingSlots);
}
__host__ __device__ __forceinline__ uint32_t ring_phase(uint32_t item) {
  return (item / uint32_t(kUnitRingSlots)) & 1u;
}

struct Ring {
  uint32_t ring_s;
  uint32_t full_s;
  uint32_t empty_s;
};

// One thread: the weight ring's barriers with full[slot] counting one arrival of each of the
// producer_warps warps that stream the PROJ pages (kProducerWarps, or the page lanes' warps
// kProjPageWarps when the others take the owner role at once, indexer_batch_body.cuh
// owner_early_call), empty[slot] the consumers.
__device__ __forceinline__ void ring_init_barriers_n(uint64_t *bars, int producer_warps) {
#pragma unroll 1
  for (int slot = 0; slot < kUnitRingSlots; ++slot) {
    mbar_init(smem_u32(bars + slot), uint32_t(producer_warps));
    mbar_init(smem_u32(bars + kRingSlots + slot), kConsumerThreads);
  }
  mbar_fence_init();
}
// The producer warps whose lanes 0 (ptid 0: the weight pages) and 32 (ptid 32: the B stages)
// stream a PROJ unit: warps 0 and 1.
constexpr int kProjPageWarps = 2;
__device__ __forceinline__ Ring make_ring(uint8_t *ring, uint64_t *bars) {
  return Ring{smem_u32(ring), smem_u32(bars), smem_u32(bars + kRingSlots)};
}

struct Consumer {
  Ring ring;
  uint32_t item;

  __device__ __forceinline__ void release(int) {
    const uint32_t slot = ring_slot(item);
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
    const uint32_t slot = ring_slot(item);
    mbar_wait(ring.empty_s + slot * 8, ring_phase(item) ^ 1u);
  }

  __device__ __forceinline__ void page(const void *src, uint32_t bytes) {
    wait_empty();
    const uint32_t slot = ring_slot(item);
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

// The register split of this kernel: consumers 192, producers 112 (the producer warps run the PROJ
// feed, the SCORE loads, the accountant and the owner tasks in one body);
// 8 x 32 x 192 + 4 x 32 x 112 <= 64 K.
constexpr uint32_t kSplitConsumerRegs = 192, kSplitProducerRegs = 112;
static_assert(kSplitConsumerRegs % 8 == 0 && kSplitProducerRegs % 8 == 0 &&
                  kSplitConsumerRegs <= 256 && kSplitProducerRegs >= 24 &&
                  kConsumerThreads * kSplitConsumerRegs + kProducerThreads * kSplitProducerRegs <=
                      65536,
              "setmaxnreg split within the SM's register file");
__device__ __forceinline__ void setmaxnreg_consumer() {
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(kSplitConsumerRegs));
}
__device__ __forceinline__ void setmaxnreg_producer() {
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(kSplitProducerRegs));
}

} // namespace m3idxtc
