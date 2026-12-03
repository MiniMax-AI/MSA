#pragma once
// The page ring of the index kernel's projection unit engine (namespace m3idxtc): the ring warp
// streams weight pages into kRingSlots shared-memory slots (full and scale barriers per slot), the
// consumer warps take them in order; and the (empty) register split of the two roles.
#include "indexer_tc_sync.cuh"

namespace m3idxtc {
using namespace m3ia;

// The index kernel's page ring: three slots of the layout's four-slot ring region
// (m3ia::kRingSlots; slot 3's bytes host the unit engine's third B stage, indexer_tc_unit.cuh);
// slot = item % kRingSlots, the slot's use (item / kRingSlots) gives the barriers' parity. Shadows
// m3ia::kRingSlots in m3idxtc.
constexpr int kRingSlots = 3;
static_assert(kRingSlots >= 2 && kRingSlots < m3ia::kRingSlots,
              "ring slots inside the ring region");
struct Ring {
  uint32_t ring_s;
  uint32_t full_s;
  uint32_t empty_s;
  // The second barrier array in the index PROJ's plain pass: slot's scale barrier (count 1 + tx,
  // completed by the copy of the page's scale rows, which is issued ahead of the page's codes on
  // full_s; indexer_tc_unit.cuh produce_a_split / AFeed). The pass neither arrives on nor waits for
  // an empty barrier (the retire lane refills a slot itself once its page's MMAs completed), so the
  // array serves as the scale barriers: count 1 (ring_init_barriers).
  __device__ __forceinline__ uint32_t sfull(uint32_t slot) const { return empty_s + slot * 8u; }
};

// Producer warps 8 .. 8 + kRingProducerWarps - 1 feed the ring (one arrival per warp per page);
// the other producer warps take the owner table (in calls with index work behind the CTA's SCORE
// pipe-ready barrier, i.e. once its PROJ unit is consumed; from the entry in owner-only calls).
// With one ring warp its lane 0 issues the A pages and lane 1 fills the B stages (independent
// per-thread loops: no warp collective in the producer path); in the index PROJ's plain pass
// (indexer_tc_unit.cuh AFeed) lane 0 issues only the first kRingSlots pages and the consumers'
// retire lane the rest.
constexpr int kRingProducerWarps = 1;
constexpr int kBFillPtid = kRingProducerWarps >= 2 ? 32 : 1; // the B-stage filler
static_assert(kRingProducerWarps >= 1 && kRingProducerWarps <= kProducerWarps,
              "the ring producers are producer warps");
// The slots' full barriers (count kRingProducerWarps = 1 + tx: the page's codes) and their scale
// barriers (Ring::sfull, count 1 + tx: the page's scale rows).
__device__ __forceinline__ void ring_init_barriers(uint64_t *bars) {
  const int lane = int(threadIdx.x) - (kConsumerThreads + 32);
  if (lane >= 0 && lane < kRingSlots) {
    mbar_init(smem_u32(bars + lane), kRingProducerWarps);
    mbar_init(smem_u32(bars + kRingSlots + lane), 1);
    mbar_fence_init();
  }
}
__device__ __forceinline__ Ring make_ring(uint8_t *ring, uint64_t *bars) {
  return Ring{smem_u32(ring), smem_u32(bars), smem_u32(bars + kRingSlots)};
}

struct Consumer {
  Ring ring;
  uint32_t item;

  __device__ __forceinline__ void release(int) {
    const uint32_t slot = item % uint32_t(kRingSlots);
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

// No register reconfiguration: every warp runs with the launch's register budget (168 per thread),
// so the consumers' setmaxnreg.inc / producers' .dec (and their wait for each other at the entry)
// are not issued.
__device__ __forceinline__ void setmaxnreg_consumer() {}
__device__ __forceinline__ void setmaxnreg_producer() {}

} // namespace m3idxtc
