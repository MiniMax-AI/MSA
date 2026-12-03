#pragma once
#include "ia_m3_sync.cuh"

namespace m3ia {

// A unit page in a ring slot is its codes [0, kRingCodeBytes) and its scale rows [kRingCodeBytes,
// kRingSlotBytes). The page's copy is two bulk copies from the same thread, the scale rows first:
// the scale rows complete sf_full[slot] (count 1, its expected bytes kRingSfBytes), the codes
// complete full[slot] (count 1, the copying lane's arrive.expect_tx alone), so that the scale feed
// of a page (which reads only its scale rows) overlaps the landing of its codes (which only the
// MMAs read).
constexpr uint32_t kRingSfBytes = 1024u;
constexpr uint32_t kRingCodeBytes = kRingSlotBytes - kRingSfBytes;
// The release of a ring slot by every reader of its page: lane 0 of each of the four scale-feed
// warps after its warp's generic loads of the page's scale rows, and one arrival for the page's
// MMAs (the tcgen05.commit of the MMA lane that issued them, straight onto the slot's empty
// barrier, so that the refill waits for no relay through another lane; ia_attn_unit.cuh
// pass_mainloop). Count 4 + 1.
constexpr uint32_t kRingEmptyArrivals = 5u;
struct Ring {
  uint32_t ring_s;
  uint32_t full_s;
  uint32_t empty_s;
  uint32_t sf_s; // sf_full[slot]: the page's scale rows landed
};

__device__ __forceinline__ void ring_init_barriers(uint64_t *bars) {
  const int lane = int(threadIdx.x) - (kConsumerThreads + 32);
  if (lane >= 0 && lane < kRingSlots) {
    mbar_init(smem_u32(bars + lane), 1u); // full: the copying lane's arrive.expect_tx
    mbar_init(smem_u32(bars + kRingSlots + lane), kRingEmptyArrivals);
    mbar_init(smem_u32(bars + 2 * kRingSlots + lane), 1u);
    mbar_fence_init();
  }
}
__device__ __forceinline__ Ring make_ring(uint8_t *ring, uint64_t *bars) {
  return Ring{smem_u32(ring), smem_u32(bars), smem_u32(bars + kRingSlots),
              smem_u32(bars + 2 * kRingSlots)};
}

struct Consumer {
  Ring ring;
  uint32_t item;
  __device__ __forceinline__ uint32_t acquire() const {
    const uint32_t slot = item & (kRingSlots - 1);
    mbar_wait(ring.full_s + slot * 8, (item >> 2) & 1u);
    return ring.ring_s + slot * kRingSlotBytes;
  }
  // (no per-thread release here; a slot is released by its page's readers, kRingEmptyArrivals
  // above)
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

  // The page's copy leaves from lane 0 of producer warp item mod 4 (consecutive pages from
  // different warps, so a ring fill of several pages is issued in parallel). Its arrive.expect_tx
  // is the barrier's only arrival (count 1): the phase completes with the page's bytes. Phase
  // safety: the copying lane arrives after its wait of the slot's empty phase, which completes
  // only after the MMA lane waited this barrier's previous phase (its commit of that page's MMAs is
  // one of the empty arrivals). The copying lane is the slot's only waiter of the empty phase;
  // every other producer thread only counts the item (every producer thread calls page() for every
  // ring item, so the item counts stay in step); the lanes that copy nothing leave the pass
  // without waiting for their warp's copying lane (the producer warps without a gate lane wait
  // X-ready at the end of PROJ, and every producer warp meets the others after its OPROJ units:
  // phase_proj, phase_oproj). The copying lane can never be lapped: the slot's next
  // empty phase needs this item's copy, which it makes after this wait. A lane that copies nothing
  // waits no empty phase: it is no prerequisite of any phase, so if it waited, a lagging one (a
  // refill lane in its bempty wait, a diverged or descheduled lane) could be lapped by two phases
  // of the slot and then wait for a phase that only a later page of the slot completes (past the
  // CTA's last page of that slot: a hang).
  __device__ __forceinline__ void page(const void *src, uint32_t bytes) {
    const uint32_t slot = item & (kRingSlots - 1);
    const uint32_t full = ring.full_s + slot * 8;
    static_assert(kRingSlots * 32 <= kProducerThreads, "one producer warp per ring slot");
    if (ptid == int(slot) * 32) {
      wait_empty();
      const uint32_t sf_full = ring.sf_s + slot * 8;
      if (bytes == kRingSlotBytes) { // a unit page: its scale rows first, then its codes
        mbar_arrive_expect_tx(sf_full, kRingSfBytes);
        bulk_g2s_hint(ring.ring_s + slot * kRingSlotBytes + kRingCodeBytes,
                      static_cast<const uint8_t *>(src) + kRingCodeBytes, kRingSfBytes, sf_full,
                      policy);
        mbar_arrive_expect_tx(full, kRingCodeBytes);
        bulk_g2s_hint(ring.ring_s + slot * kRingSlotBytes, src, kRingCodeBytes, full, policy);
      } else {
        mbar_arrive(sf_full);
        mbar_arrive_expect_tx(full, bytes);
        bulk_g2s_hint(ring.ring_s + slot * kRingSlotBytes, src, bytes, full, policy);
      }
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
