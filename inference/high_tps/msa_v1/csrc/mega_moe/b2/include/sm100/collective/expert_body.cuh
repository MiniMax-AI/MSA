#pragma once
#include "include/sm100/collective/shared_down_tile.cuh"
#include "include/sm100/collective/upgate_pipeline.cuh"
#include "include/sm100/common/routed_tc.cuh"
#include "include/sm100/common/tma.cuh"

namespace mega_moe_b2::kernels {
__device__ inline void routed_upgate_mapped_issue(Context &c);
// Shared FC2 producer: requests the CTA's weights as soon as its up/gate ring
// retires, then acquires the twelve shared FC1 publications once per CTA.
__device__ inline void produce_shared_down(Context &c, KernelArgs const &k, int role) {
  produce_shared_down_tile(c, k, role);
}
// Shared FC1 producer. The shared weights were warmed in L2 by the router-job
// CTAs; later demand loads read the same public bytes, merely L2-resident.
// The shared FC1 stream starts at the input acquire, inside the router window,
// where it competes with no routed weight stream yet (with two requests the
// shared chain has ample slack before the combine needs it).
__device__ inline void produce_shared_upgate(Context &c, KernelArgs const &k, int role) {
  // Dedicated pollers acquire the stage inputs once per CTA and the producer
  // barrier extends the gpu-scope acquires to every producer.
  if (c.producer.ptid < T)
    wait_local(k.a, kInputReady, c.producer.ptid, c.local_epoch);
  producer_sync();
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
  constexpr int kpages = H / kUpgateK;
  int const first_row = slab(role) * kSlabChannels;
  uint32_t const full = smem_address(c.smem + kUpgateFull),
                 empty = smem_address(c.smem + kUpgateEmpty);
  // Sequential K per output tile keeps each weight row's 256B chunks
  // adjacent in time; every tile accumulates into its own TMEM bank and
  // carries both units' rows of its channels, so both requests' CTAs stream a
  // shared expert's rows in the same time window. FC2 weights and scales load
  // only on demand into retiring FC1 slots.
  int const experts[kUnits] = {route_expert(0, selected(role)), route_expert(1, selected(role))};
  static_assert(kUnits == 2);
  for (uint32_t item = 0; item < uint32_t(kFc1Tiles * kpages); ++item) {
    Fc1Item const it = fc1_item(item);
    int const tile_row = first_row + it.tile * kFc1TileChannels;
    uint32_t slot = fc1_slot(item), phase = fc1_use(item) & 1;
    // Bound the requests in flight to kUpgateInFlight (at most the slot
    // count); the slot's own retirement is still awaited.
    // The bound counts arrivals (FULL): a late first MMA never throttles
    // the stream. Item prior's phase is the only one of its slot's FULL
    // issued so far.
    if (item >= uint32_t(kUpgateInFlight)) {
      uint32_t const prior = item - uint32_t(kUpgateInFlight);
      wait_bar(full + fc1_slot(prior) * 8, fc1_use(prior) & 1);
    }
    wait_bar(empty + slot * 8, phase ^ 1);
    if (it.page % kUpgateQuadItems == 0)
      stage_routed_quad_scales(c.smem, k, experts, tile_row, it.page / kUpgateQuadItems, it.quad);
    stage_routed_upgate(upgate_slot(c.smem, item), k, experts, tile_row, it.page * kUpgateK,
                        full + slot * 8);
    // No proxy fence: this thread writes no shared memory through the generic
    // proxy (the slot is filled by TMA only).
    arrive_bar(full + slot * 8, 4);
  }
}
} // namespace mega_moe_b2::kernels
