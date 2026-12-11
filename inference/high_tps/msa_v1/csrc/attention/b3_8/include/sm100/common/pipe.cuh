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

namespace attention_b3_8::ATTENTION_NS {

// A ring of N slots of S bytes each (the page ring: kRingSlots x kSlotBytes; the row clusters' K / V ring: kKvRingSlots
// one-item slots of kKvBytes in the same 128 KB, see tc_attn.cuh).
template <int N, uint32_t S>
struct RingN {
  static constexpr int kSlots = N;
  uint32_t base;   // shared address of slot 0 (1024-byte aligned)
  uint32_t full;   // full[0]; full[s] = full + 8 s
  uint32_t empty;  // empty[0]
  __device__ __forceinline__ uint32_t slot(uint32_t item) const {
    return base + (item % N) * S;
  }
  __device__ __forceinline__ uint32_t full_bar(uint32_t item) const {
    return full + (item % N) * 8u;
  }
  __device__ __forceinline__ uint32_t empty_bar(uint32_t item) const {
    return empty + (item % N) * 8u;
  }
  __device__ __forceinline__ static uint32_t phase(uint32_t item) {
    return (item / N) & 1u;
  }
};
using Ring = RingN<kRingSlots, kSlotBytes>;

// A ring of N one-item slots whose items are consumed by G worker groups in turn (item j by group j % G): items 0 .. N - 1
// use slots 0 .. N - 1, and every later item reuses the slot of the same group's previous item (item j -> the slot of item
// j - G), with the phase of that slot's use count. With item j -> slot j % N a slot can pass from one group to another;
// the second group's first wait on it, try_wait.parity(1), then completes before the first group's copy landed (a
// vacuous pass: early release, re-armed full barrier, hang or stale data).
template <int N, int G, uint32_t S>
struct GroupRingN {
  static_assert(N >= G && G > 0, "every group owns at least one slot");
  static constexpr int kSlots = N;
  uint32_t base;   // shared address of slot 0 (1024-byte aligned)
  uint32_t full;   // full[0]; full[s] = full + 8 s
  uint32_t empty;  // empty[0]
  __device__ __forceinline__ static uint32_t index(uint32_t item) {
    return item < uint32_t(N) ? item : uint32_t(N - G) + (item - uint32_t(N)) % uint32_t(G);
  }
  __device__ __forceinline__ uint32_t slot(uint32_t item) const { return base + index(item) * S; }
  __device__ __forceinline__ uint32_t full_bar(uint32_t item) const { return full + index(item) * 8u; }
  __device__ __forceinline__ uint32_t empty_bar(uint32_t item) const { return empty + index(item) * 8u; }
  __device__ __forceinline__ static uint32_t phase(uint32_t item) {
    return item < uint32_t(N) ? 0u : (1u + (item - uint32_t(N)) / uint32_t(G)) & 1u;
  }
};

// bars: uint64_t[2 * N] in static shared memory; initialised by one leader thread.
template <int N = kRingSlots>
__device__ __forceinline__ void ring_init(uint64_t *bars, bool leader) {
  if (leader) {
    for (int s = 0; s < N; ++s) {
      mbar_init(smem_u32(bars + s), 1);
      mbar_init(smem_u32(bars + N + s), 1);
    }
    mbar_fence_init();
  }
}
template <class R = Ring>
__device__ __forceinline__ R make_ring(uint8_t *ring_mem, uint64_t *bars) {
  return R{smem_u32(ring_mem), smem_u32(bars), smem_u32(bars + R::kSlots)};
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
// An item with no payload ("hole"): complete the phase without transactions.
template <class R>
__device__ __forceinline__ void ring_fill_empty(const R &ring, uint32_t item) {
  mbar_arrive(ring.full_bar(item));
}

}  // namespace attention_b3_8::ATTENTION_NS
