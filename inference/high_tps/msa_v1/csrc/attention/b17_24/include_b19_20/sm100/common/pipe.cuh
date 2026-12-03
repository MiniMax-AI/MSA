/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// Producer/consumer page ring with kRingSlots slots. Item i uses slot i % N with phase (i / N) & 1.
// One producer thread fills each item (full[s] count 1 plus transaction bytes); its consumer
// releases it exactly once (empty[s] count 1): the issue thread through tcgen05.commit when tensor
// cores read the slot, or one elected thread after the consuming warps joined. Items that are never
// released ("terminal") must form a suffix of the per-CTA item sequence, at most kRingSlots long.
#pragma once

#include "sync.cuh"

namespace attention_b17_24::ATTENTION_NS {

struct Ring {
  uint32_t base;   // shared address of slot 0 (1024-byte aligned)
  uint32_t full;   // full[0]; full[s] = full + 8 s
  uint32_t empty;  // empty[0]
  __device__ __forceinline__ uint32_t slot(uint32_t item) const {
    return base + (item % kRingSlots) * kSlotBytes;
  }
  __device__ __forceinline__ uint32_t full_bar(uint32_t item) const {
    return full + (item % kRingSlots) * 8u;
  }
  __device__ __forceinline__ uint32_t empty_bar(uint32_t item) const {
    return empty + (item % kRingSlots) * 8u;
  }
  __device__ __forceinline__ static uint32_t phase(uint32_t item) {
    return (item / kRingSlots) & 1u;
  }
};

// bars: uint64_t[2 * kRingSlots] in static shared memory; initialised by one leader thread.
__device__ __forceinline__ void ring_init(uint64_t *bars, bool leader) {
  if (leader) {
    for (int s = 0; s < kRingSlots; ++s) {
      mbar_init(smem_u32(bars + s), 1);
      mbar_init(smem_u32(bars + kRingSlots + s), 1);
    }
    mbar_fence_init();
  }
}
__device__ __forceinline__ Ring make_ring(uint8_t *ring_mem, uint64_t *bars) {
  return Ring{smem_u32(ring_mem), smem_u32(bars), smem_u32(bars + kRingSlots)};
}

// ---- consumer side ------------------------------------------------------------------
template <bool kDiag>
__device__ __forceinline__ uint32_t ring_acquire(const Params &p, const Deadline<kDiag> &d,
                                                 const Ring &ring, uint32_t item) {
  mbar_wait<kDiag>(p, d, 0x100u | (item & 0xffu), ring.full_bar(item), Ring::phase(item));
  return ring.slot(item);
}
// The caller has joined every thread that read the slot.
__device__ __forceinline__ void ring_release(const Ring &ring, uint32_t item) { mbar_arrive(ring.empty_bar(item)); }

// ---- producer side (one thread) ---------------------------------------------------
template <bool kDiag>
__device__ __forceinline__ uint32_t ring_reserve(const Params &p, const Deadline<kDiag> &d,
                                                 const Ring &ring, uint32_t item) {
  mbar_wait<kDiag>(p, d, 0x200u | (item & 0xffu), ring.empty_bar(item), Ring::phase(item) ^ 1u);
  return ring.slot(item);
}
__device__ __forceinline__ void ring_expect(const Ring &ring, uint32_t item, uint32_t bytes) {
  mbar_arrive_expect_tx(ring.full_bar(item), bytes);
}
// An item with no payload ("hole"): complete the phase without transactions.
__device__ __forceinline__ void ring_fill_empty(const Ring &ring, uint32_t item) {
  mbar_arrive(ring.full_bar(item));
}
// The producer: waits until every item of the ring before `next` has been released (each slot's latest earlier item;
// a slot never used passes at once).
template <bool kDiag>
__device__ __forceinline__ void ring_drain(const Params &p, const Deadline<kDiag> &d, const Ring &ring, uint32_t next) {
  for (uint32_t s = 0; s < uint32_t(kRingSlots); ++s) {
    const uint32_t reuse = next + (s + kRingSlots - next % kRingSlots) % kRingSlots;
    mbar_wait<kDiag>(p, d, 0x230u + s, ring.empty_bar(reuse), Ring::phase(reuse) ^ 1u);
  }
}

// ---- ATTN's page ring -----------------------------------------------------------------
// K / V page pairs (kKvBytes) packed into the ring's region: ATTN item i (the CTA's ATTN items in order from 0: the
// primary row's slots, then the chunks') uses slot i % kAttnSlots with phase (i / kAttnSlots) & 1, full / empty
// barriers of its own (count 1 each). The producer takes the region once the weight ring's earlier items were released
// (ring_drain) and SCORE left it, and hands it back (page_ring_drain) before OPROJ's weights reuse it. Every ATTN item
// is released by its consumer.
struct PageRing {
  uint32_t base;   // shared address of slot 0 (1024-byte aligned)
  uint32_t full;   // full[0]; full[s] = full + 8 s
  uint32_t empty;  // empty[0]
  uint32_t reserved;  // u32: items the producer has reserved (B >= 19, see ring_acquire)
  __device__ __forceinline__ uint32_t slot(uint32_t item) const { return base + (item % kAttnSlots) * kKvBytes; }
  __device__ __forceinline__ uint32_t full_bar(uint32_t item) const { return full + (item % kAttnSlots) * 8u; }
  __device__ __forceinline__ uint32_t empty_bar(uint32_t item) const { return empty + (item % kAttnSlots) * 8u; }
  __device__ __forceinline__ static uint32_t phase(uint32_t item) { return (item / kAttnSlots) & 1u; }
};
// bars: uint64_t[2 * kAttnSlots] in static shared memory; initialised by one leader thread (before mbar_fence_init).
__device__ __forceinline__ void page_ring_init(uint64_t *bars) {
  for (int s = 0; s < 2 * kAttnSlots; ++s) mbar_init(smem_u32(bars + s), 1);
}
__device__ __forceinline__ PageRing make_page_ring(uint8_t *ring_mem, uint64_t *bars, uint32_t *reserved) {
  return PageRing{smem_u32(ring_mem), smem_u32(bars), smem_u32(bars + kAttnSlots), smem_u32(reserved)};
}
__device__ __forceinline__ void st_release_cta_u32(uint32_t addr, uint32_t v) {
  asm volatile("st.release.cta.shared::cta.u32 [%0], %1;" ::"r"(addr), "r"(v) : "memory");
}
__device__ __forceinline__ uint32_t ld_acquire_cta_u32(uint32_t addr) {
  uint32_t v;
  asm volatile("ld.acquire.cta.shared::cta.u32 %0, [%1];" : "=r"(v) : "r"(addr) : "memory");
  return v;
}
// A slot serves several worker groups, so a consumer may reach item i before the slot's previous item i - kAttnSlots
// (another group's) has even landed: it first waits for that item's release (empty phase), after which the full
// barrier's pending phase is item i's. The empty phase is unambiguous once item i - 2 kAttnSlots was released: implied
// when the consumer's own previous item lies at most kAttnSlots below i (the producer reserved it after that release).
// With overflow chunks a group's items may jump further (a group without a slot in chunk 0 but one in chunk 1), so
// there the consumer first waits until the producer has reserved item i - kAttnSlots (which it did only after item
// i - 2 kAttnSlots was released).
template <bool kDiag>
__device__ __forceinline__ uint32_t ring_acquire(const Params &p, const Deadline<kDiag> &d, const PageRing &ring,
                                                 uint32_t item) {
  if constexpr (kOverflowRows > 0) {
    if (item >= uint32_t(2 * kAttnSlots)) {
      uint32_t reserved = ld_acquire_cta_u32(ring.reserved);
      while (reserved <= item - uint32_t(kAttnSlots)) {
        d.check(p, 0x1c0u | (item & 0x3fu), reserved, item);
        reserved = ld_acquire_cta_u32(ring.reserved);
      }
    }
  }
  if (item >= uint32_t(kAttnSlots))
    mbar_wait<kDiag>(p, d, 0x180u | (item & 0x3fu), ring.empty_bar(item), PageRing::phase(item) ^ 1u);
  mbar_wait<kDiag>(p, d, 0x140u | (item & 0x3fu), ring.full_bar(item), PageRing::phase(item));
  return ring.slot(item);
}
__device__ __forceinline__ void ring_release(const PageRing &ring, uint32_t item) { mbar_arrive(ring.empty_bar(item)); }
template <bool kDiag>
__device__ __forceinline__ uint32_t ring_reserve(const Params &p, const Deadline<kDiag> &d, const PageRing &ring,
                                                 uint32_t item) {
  mbar_wait<kDiag>(p, d, 0x240u | (item & 0x3fu), ring.empty_bar(item), PageRing::phase(item) ^ 1u);
  if constexpr (kOverflowRows > 0) st_release_cta_u32(ring.reserved, item + 1u);  // items are reserved in order
  return ring.slot(item);
}
__device__ __forceinline__ void ring_expect(const PageRing &ring, uint32_t item, uint32_t bytes) {
  mbar_arrive_expect_tx(ring.full_bar(item), bytes);
}
// The producer: waits until ATTN items 0 .. count - 1 have all been released (each slot's last item).
template <bool kDiag>
__device__ __forceinline__ void page_ring_drain(const Params &p, const Deadline<kDiag> &d, const PageRing &ring,
                                                uint32_t count) {
  for (uint32_t s = 0; s < uint32_t(kAttnSlots) && s < count; ++s) {
    const uint32_t last = s + (count - 1u - s) / uint32_t(kAttnSlots) * uint32_t(kAttnSlots);
    mbar_wait<kDiag>(p, d, 0x238u + s, ring.empty_bar(last), PageRing::phase(last));
  }
}

}  // namespace attention_b17_24::ATTENTION_NS
