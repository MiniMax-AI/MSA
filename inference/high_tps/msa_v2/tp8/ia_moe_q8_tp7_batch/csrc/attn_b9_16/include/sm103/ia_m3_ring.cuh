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
};

struct Producer {
  Ring ring;
  uint32_t item;
  int ptid;
  uint64_t policy;
  __device__ __forceinline__ void wait_empty() const {
    const uint32_t slot = item & (kRingSlots - 1);
    mbar_wait_spin(ring.empty_s + slot * 8, ((item >> 2) & 1u) ^ 1u);
  }

  // Every producer thread (all four producer warps, each converged here): warp 1 of the group (ptid
  // 32..63) arms the slot's full barrier with the page's bytes and issues its copy from one elected
  // lane, lane 0 of each other warp arrives (kProducerWarps arrivals). Warp 0 is the unit engine's
  // B lane, which polls the PROJ / OPROJ gates after a unit's first A pages: with the copies issued
  // by warp 1 it reaches its gate after one arrival per page instead of after the copies' issue.
  __device__ __forceinline__ void page(const void *src, uint32_t bytes) {
    wait_empty();
    const uint32_t slot = item & (kRingSlots - 1);
    const uint32_t full = ring.full_s + slot * 8;
    if (ptid >= 32 && ptid < 64) {
      expect_bulk_hint_elect(full, ring.ring_s + slot * kRingSlotBytes, src, bytes, policy);
    } else {
      // every lane of the warp passed wait_empty before its lane 0's arrival (warp 1: its
      // elect.sync), so the slot's next phase cannot complete while a lane still polls this one: no
      // lane can fall two phases behind
      __syncwarp();
      if ((ptid & 31) == 0)
        mbar_arrive(full);
    }
    ++item;
  }

  // A unit page into the ring without the empty-barrier wait (the unit engine's in-pass refills:
  // the caller has observed the slot's previous page's sfa phase (the scale warps' release of their
  // scale-row reads) and its MMA commit, produce_pass). Only the issuer thread issues; it makes the
  // full barrier's kProducerWarps arrivals itself; every producer thread advances its item count.
  // The other producer warps make no wait in such a pass: the in-pass refills are used only by a
  // CTA's last unit of a phase (PROJ: none; OPROJ: one unit per CTA), and the ring's next use
  // follows a CTA or named barrier, so no later wait_empty of theirs can alias a slot phase they
  // skipped.
  // issuer: the producer thread that issues (default ptid 0, producer warp 0's lane 0; ptid 32,
  // producer warp 1's lane 0, for the unit engine's on-commit A refills, which that warp acquired
  // itself; produce_pass).
  __device__ __forceinline__ void page_refill(const void *src, uint32_t bytes, int issuer = 0) {
    const uint32_t slot = item & (kRingSlots - 1);
    const uint32_t full = ring.full_s + slot * 8;
    if (ptid == issuer) {
      mbar_arrive_expect_tx(full, bytes);
      mbar_arrive_count(full, uint32_t(kProducerWarps - 1));
      bulk_g2s_hint(ring.ring_s + slot * kRingSlotBytes, src, bytes, full, policy);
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

} // namespace m3ia
