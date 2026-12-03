#pragma once
#include "include/sm100/collective/shared_down_tile.cuh"
#include "include/sm100/collective/upgate_pipeline.cuh"
#include "include/sm100/common/routed_tc.cuh"
#include "include/sm100/common/tma.cuh"

namespace mega_moe_b1::kernels {
__device__ inline void routed_upgate_mapped_issue(Context &c);
// Shared FC2 producer: requests the CTA's weights as soon as its up/gate ring
// retires, then acquires the twelve shared FC1 publications once per CTA.
__device__ inline void produce_shared_down(Context &c, KernelArgs const &k, int role) {
  produce_shared_down_tile(c, k, role);
}
// Shared FC1 producer. The shared weights were warmed in L2 by the router-job
// CTAs; later demand loads read the same public bytes, merely L2-resident.
// The shared chain (FC1 -> cross-CTA hand-off -> FC2) starts as soon as the
// input pack is published, inside the router window, where it competes with
// no routed weight stream yet.
__device__ inline void produce_shared_upgate(Context &c, KernelArgs const &k, int role) {
  // Producer warp 0 (otherwise idle during up/gate) acquires the eight
  // input-pack publications and releases them through a one-shot barrier.
  // Only the input transfers and the input scales wait for it: the weights
  // and their scales depend on no stage of this invocation, so the first ring
  // cycle streams while the input pack is still in flight.
  if (c.producer.ptid < 32) {
    if (c.producer.ptid < T)
      wait_local(k.a, kInputReady, c.producer.ptid, c.local_epoch);
    __syncwarp();
    if (c.producer.ptid == 0)
      arrive_bar(smem_address(c.smem + kSharedInputBar));
  }
  produce_upgate(c, k, (role - kRouted) * kSharedChannels);
}
// Routed FC1 producer. Producer warp 1 issues the MMAs; lane zero of warp 0
// owns every weight transfer. Routed producers already joined after their own
// route selection; routed weights depend on no input-pack publication.
__device__ inline void produce_routed_upgate(Context &c, KernelArgs const &k, int role) {
  if (c.producer.ptid >= 32 && c.producer.ptid < 64) {
    routed_upgate_mapped_issue(c);
    return;
  }
  if (c.producer.ptid != 0)
    return;
  constexpr int kpages = H / kUpgateK, slots = kUpgateMegaSlots;
  int const first_row = slab(role) * kSlabChannels;
  uint32_t const full = smem_address(c.smem + kUpgateFull),
                 empty = smem_address(c.smem + kUpgateEmpty);
  // Sequential K per output tile keeps each weight row's 256B chunks
  // adjacent in time; both tiles accumulate into independent TMEM banks for
  // a single final drain. FC2 weights and scales load only on demand into
  // retiring FC1 slots.
  uint32_t item = 0;
  for (int tile = 0; tile < kRoutedTiles; ++tile) {
    for (int page_index = 0; page_index < kpages; ++page_index, ++item) {
      uint32_t slot = item % slots, phase = (item / slots) & 1;
      // Bound the requests in flight below the slot count; the slot's own
      // retirement is still awaited.
      // The bound counts arrivals (FULL): a late first MMA never throttles
      // the stream. Item prior's phase is the only one of its slot's FULL
      // issued so far.
      if (item >= uint32_t(kUpgateInFlight)) {
        uint32_t const prior = item - uint32_t(kUpgateInFlight);
        wait_bar(full + (prior % slots) * 8, (prior / slots) & 1);
      }
      wait_bar(empty + slot * 8, phase ^ 1);
      if (page_index % kUpgateQuadItems == 0)
        stage_routed_quad_scales(c.smem, k, role, first_row + tile * kRoutedTileRows,
                                 page_index / kUpgateQuadItems, int(item) / kUpgateQuadItems);
      stage_routed_upgate(upgate_slot(c.smem, item, slots), k, role,
                          first_row + tile * kRoutedTileRows, page_index * kUpgateK,
                          full + slot * 8);
      // No proxy fence: this thread writes no shared memory through the
      // generic proxy (the slot is filled by TMA only), and a fence here
      // would wait for every global store in flight in the CTA (the router
      // job's NVLink record pushes at FC1 start).
      arrive_bar(full + slot * 8, 4);
    }
  }
}
} // namespace mega_moe_b1::kernels
