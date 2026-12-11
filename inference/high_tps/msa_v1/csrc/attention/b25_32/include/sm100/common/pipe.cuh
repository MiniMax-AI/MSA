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

namespace attention_b25_32::ATTENTION_NS {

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

// ATTN's page ring over the same region (config.cuh kAttnSlots): item i lands in page slot i % kAttnSlots. Its
// barriers are per item (single use per call, phase 0): a slot's successive items belong to different worker groups,
// so a per-slot parity could alias (a group waiting for item i + kAttnSlots would see item i's completed phase).
// Item i is copied once item i - kAttnSlots was released (attn_reserve); every item is released exactly once, by the
// four warps of the group that decoded it (empty barrier count kGroupWarps).
constexpr int kAttnItems = 2 * kTopK;  // an owner's two rows
struct AttnRing {
  uint32_t base;   // shared address of page slot 0 (the ring's region)
  uint32_t full;   // full[0] (one barrier per item)
  uint32_t empty;  // empty[0]
  __device__ __forceinline__ uint32_t slot(uint32_t item) const {
    return base + (item % kAttnSlots) * kAttnSlotBytes;
  }
  __device__ __forceinline__ uint32_t full_bar(uint32_t item) const { return full + item * 8u; }
  __device__ __forceinline__ uint32_t empty_bar(uint32_t item) const { return empty + item * 8u; }
  __device__ __forceinline__ static uint32_t phase(uint32_t) { return 0u; }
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
template <bool kDiag, class R>
__device__ __forceinline__ uint32_t ring_acquire(const Params &p, const Deadline<kDiag> &d,
                                                 const R &ring, uint32_t item) {
  mbar_wait<kDiag>(p, d, 0x100u | (item & 0xffu), ring.full_bar(item), R::phase(item));
  return ring.slot(item);
}
// The caller has joined every thread that read the slot.
template <class R>
__device__ __forceinline__ void ring_release(const R &ring, uint32_t item) { mbar_arrive(ring.empty_bar(item)); }

// ---- producer side (one thread) ---------------------------------------------------
template <bool kDiag, class R>
__device__ __forceinline__ uint32_t ring_reserve(const Params &p, const Deadline<kDiag> &d,
                                                 const R &ring, uint32_t item) {
  mbar_wait<kDiag>(p, d, 0x200u | (item & 0xffu), ring.empty_bar(item), R::phase(item) ^ 1u);
  return ring.slot(item);
}
template <class R>
__device__ __forceinline__ void ring_expect(const R &ring, uint32_t item, uint32_t bytes) {
  mbar_arrive_expect_tx(ring.full_bar(item), bytes);
}
// The page slot of ATTN item `item` once its previous item (item - kAttnSlots) was released.
template <bool kDiag>
__device__ __forceinline__ uint32_t attn_reserve(const Params &p, const Deadline<kDiag> &d, const AttnRing &ring,
                                                 uint32_t item) {
  if (item >= uint32_t(kAttnSlots))
    mbar_wait<kDiag>(p, d, 0x200u | (item & 0xffu), ring.empty_bar(item - uint32_t(kAttnSlots)), 0u);
  return ring.slot(item);
}
// An item with no payload ("hole"): complete the phase without transactions.
__device__ __forceinline__ void ring_fill_empty(const Ring &ring, uint32_t item) {
  mbar_arrive(ring.full_bar(item));
}

}  // namespace attention_b25_32::ATTENTION_NS
