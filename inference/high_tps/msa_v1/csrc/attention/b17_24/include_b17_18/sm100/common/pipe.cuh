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
  mbar_wait_lane<kDiag>(p, d, 0x200u | (item & 0xffu), ring.empty_bar(item), Ring::phase(item) ^ 1u);
  return ring.slot(item);
}
__device__ __forceinline__ void ring_expect(const Ring &ring, uint32_t item, uint32_t bytes) {
  mbar_arrive_expect_tx(ring.full_bar(item), bytes);
}
// An item with no payload ("hole"): complete the phase without transactions.
__device__ __forceinline__ void ring_fill_empty(const Ring &ring, uint32_t item) {
  mbar_arrive(ring.full_bar(item));
}

// ---- ATTN's page ring -----------------------------------------------------------------
// K / V page pairs (kKvBytes) packed into the ring's region of the ATTN stage kernel: item i (the row's slots in order)
// uses slot i % kAttnSlots with phase (i / kAttnSlots) & 1, full / empty barriers of its own (count 1 each: one producer
// arrival + bytes, one release by the consuming group's thread 0 after its group barrier). Worker group g takes items
// g, g + 4, .. : consecutive items of a group lie kGroups <= kAttnSlots apart, so a consumer first waits for the release
// of the slot's previous item (another group's), after which the full barrier's pending phase is its own (the release
// of item i - 2 kAttnSlots is implied: the producer reserved the group's previous item i - kGroups after it).
struct PageRing {
  uint32_t base;   // shared address of slot 0 (1024-byte aligned)
  uint32_t full;   // full[0]; full[s] = full + 8 s
  uint32_t empty;  // empty[0]
  __device__ __forceinline__ uint32_t slot(uint32_t item) const { return base + (item % kAttnSlots) * kKvBytes; }
  __device__ __forceinline__ uint32_t full_bar(uint32_t item) const { return full + (item % kAttnSlots) * 8u; }
  __device__ __forceinline__ uint32_t empty_bar(uint32_t item) const { return empty + (item % kAttnSlots) * 8u; }
  __device__ __forceinline__ static uint32_t phase(uint32_t item) { return (item / kAttnSlots) & 1u; }
};
__device__ __forceinline__ PageRing make_page_ring(uint8_t *ring_mem, uint64_t *bars) {
  return PageRing{smem_u32(ring_mem), smem_u32(bars), smem_u32(bars + kAttnSlots)};
}
template <bool kDiag>
__device__ __forceinline__ uint32_t ring_acquire(const Params &p, const Deadline<kDiag> &d, const PageRing &ring,
                                                 uint32_t item) {
  if (item >= uint32_t(kAttnSlots))
    mbar_wait<kDiag>(p, d, 0x180u | (item & 0x3fu), ring.empty_bar(item), PageRing::phase(item) ^ 1u);
  mbar_wait<kDiag>(p, d, 0x140u | (item & 0x3fu), ring.full_bar(item), PageRing::phase(item));
  return ring.slot(item);
}
__device__ __forceinline__ void ring_release(const PageRing &ring, uint32_t item) { mbar_arrive(ring.empty_bar(item)); }
template <bool kDiag>
__device__ __forceinline__ uint32_t ring_reserve(const Params &p, const Deadline<kDiag> &d, const PageRing &ring,
                                                 uint32_t item) {
  mbar_wait_lane<kDiag>(p, d, 0x240u | (item & 0x3fu), ring.empty_bar(item), PageRing::phase(item) ^ 1u);
  return ring.slot(item);
}
__device__ __forceinline__ void ring_expect(const PageRing &ring, uint32_t item, uint32_t bytes) {
  mbar_arrive_expect_tx(ring.full_bar(item), bytes);
}

}  // namespace attention_b17_24::ATTENTION_NS
