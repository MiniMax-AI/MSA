#pragma once
#include "include/sm100/collective/shared_down_tile.cuh"
#include "include/sm100/collective/upgate_pipeline.cuh"
#include "include/sm100/common/routed_tc.cuh"
#include "include/sm100/common/tma.cuh"

namespace moe_b1::kernels {
__device__ inline void routed_upgate_mapped_issue(Context &c);
// Shared FC2 producer: requests the CTA's weights at FC2 kernel entry and
// stages their scale banks; the shared intermediate is requested after the
// wait (load_shared_down_input).
__device__ inline void produce_shared_down(Context &c, KernelArgs const &k, int role) {
  produce_shared_down_tile(c, k, role);
}
// Shared FC1 producer. The shared weights were warmed in L2 by the route
// kernel; later demand loads read the same public bytes, merely L2-resident.
__device__ inline void produce_shared_upgate(Context &c, KernelArgs const &k, int role) {
  // Producer thread 0 (otherwise idle during up/gate) waits for the select
  // kernel (its input pack) and releases it through a one-shot barrier. Only
  // the input transfers and the input scales wait for it: the weights and
  // their scales depend on no stage of this call, so the first ring cycle
  // streams while the route stage is still running.
  if (c.producer.ptid == 0) {
    pdl_wait();
    // This CTA's launch_dependents (see fc1_kernel): after the wait.
    pdl_release();
    arrive_bar(smem_address(c.smem + kSharedInputBar));
  }
  produce_upgate(c, k, (role - kRouted) * kSharedChannels);
}
// Routed FC1 producer. Producer warp 1 issues the MMAs; lane zero of warp 0
// owns every weight transfer, after it has built the call's block schedule.
// FC2 L2 warm-up at the FC1 tail. FC2 CTAs land on the SMs FC1 CTAs leave,
// in launch order (the twelve shared CTAs, then routed roles 0..127): the
// SMs of idle and early-finishing FC1 CTAs (and of the shared FC1 CTAs) take
// the first ones, so the last `late` routed roles land only when the busiest
// FC1 CTAs (`most` blocks) exit, and start their weight stream then. When the
// busiest CTAs carry the full kUpgateMaxBlocks blocks, busiest CTA r warms
// the first kFc2WarmTiles tiles (values and raw scales; public,
// call-invariant weight bytes read later by the FC2 CTA's demand loads) of
// late role kRouted - late + r in L2, once its second-to-last weight item has
// landed: its last item is then its only request in flight, so the warm-up
// queues behind the FC1 stream instead of competing with it.
constexpr int kFc2WarmTiles = 4;
static_assert(kFc2WarmTiles <= K * kChunkTiles);
__device__ inline void fc2_tail_warmup(Context const &c, KernelArgs const &k, int role, int blocks,
                                       uint32_t items) {
  int const *const w = reinterpret_cast<int const *>(c.smem + kUpgateSched);
  int const most = w[1], busiest = w[2], routed = w[3];
  // FC2 CTAs landing before the busiest FC1 CTAs exit: one per SM of the
  // other FC1 CTAs (routed and shared) beyond the FC2 kernel's shared CTAs.
  int const late = busiest - (routed - kRouted);
  if (blocks != most || most != kUpgateMaxBlocks || role >= late)
    return;
  // Item items-2's FULL phase is the latest of its slot issued (items >= 6).
  uint32_t const landed = items - 2;
  wait_bar(smem_address(c.smem + kUpgateFull) + (landed % kUpgateMegaSlots) * 8,
           (landed / kUpgateMegaSlots) & 1);
  int const q = kRouted - late + role;
  int const *const ids = reinterpret_cast<int const *>(c.smem + kUpgateRouteIds) + token(q) * K;
#pragma unroll 1
  for (int i = 0; i < kFc2WarmTiles; ++i) {
    size_t const r =
        size_t(ids[i / kChunkTiles]) * H + chunk(q) * kChunkRows + (i % kChunkTiles) * 128;
    prefetch_l2_bulk(k.a.routed_fc2 + r * (I / 2), 128 * (I / 2));
    prefetch_l2_bulk(k.a.routed_fc2_sf + r * (I / 16), 128 * (I / 16));
  }
}
__device__ inline int upgate_sched_count(uint8_t const *smem) {
  return reinterpret_cast<int const *>(smem + kUpgateSched)[0];
}
__device__ inline void produce_routed_upgate(Context &c, KernelArgs const &k, int role) {
  if (c.producer.ptid >= 32 && c.producer.ptid < 64) {
    routed_upgate_mapped_issue(c);
    return;
  }
  if (c.producer.ptid != 0)
    return;
  constexpr int slots = kUpgateMegaSlots;
  uint32_t const full = smem_address(c.smem + kUpgateFull),
                 empty = smem_address(c.smem + kUpgateEmpty);
  uint32_t const in_flight = c.producer.deep ? kUpgateInFlight : kUpgateShallow;
  // This thread published the schedule itself (build_upgate_schedule).
  int const blocks = upgate_sched_count(c.smem);
  int const *const sched = reinterpret_cast<int const *>(c.smem + kUpgateSched) + 4;
  uint32_t item = 0;
  int quad = 0;
  for (int tile = 0; tile < upgate_tile_count(blocks); ++tile) {
    UpgateTile const tl = upgate_tile(tile);
    int const expert0 = sched[4 * tl.first], row0 = sched[4 * tl.first + 1];
    for (int it = 0; it < tl.items; ++it, ++item) {
      uint32_t const slot = item % slots, phase = (item / slots) & 1;
      // Bound the requests in flight at or below the slot count; the slot's
      // own retirement is still awaited. Item prior's phase is the only one
      // of its slot's FULL issued so far (prior > item - slots).
      if (item >= in_flight) {
        uint32_t const prior = item - in_flight;
        wait_bar(full + (prior % slots) * 8, (prior / slots) & 1);
      }
      wait_bar(empty + slot * 8, phase ^ 1);
      int const page0 = 2 * it;
      if (page0 % kUpgateQuadPages == 0) {
        // The tile's next quad of weight scales; a staging buffer is
        // refilled only after all formatters read the quad two back.
        uint32_t const ready = smem_address(c.smem + kUpgateQuadReady) + (quad & 1) * 8;
        if (quad >= 2)
          wait_bar(smem_address(c.smem + kUpgateQuadFree) + (quad & 1) * 8, ((quad >> 1) - 1) & 1);
        expect_bytes(ready, kUpgateQuadBlockBytes);
        uint8_t *const dst = c.smem + kUpgateQuadScale + (quad & 1) * kUpgateQuadBytes;
        stage_routed_quad_scales(dst, k, expert0, row0, page0 / kUpgateQuadPages, ready);
        ++quad;
      }
      uint8_t *const page = upgate_slot(c.smem, item, slots);
      expect_page(full + slot * 8, kUpgateSlotBytes);
      // The block's two consecutive pages.
      stage_routed_upgate(page, k, expert0, row0, page0 * kUpgateK, full + slot * 8);
      stage_routed_upgate(page + kUpgateHalfBytes, k, expert0, row0, (page0 + 1) * kUpgateK,
                          full + slot * 8);
      // No proxy fence: this thread writes no shared memory through the
      // generic proxy (the slot is filled by TMA only).
      arrive_bar(full + slot * 8, 4);
    }
  }
  fc2_tail_warmup(c, k, role, blocks, item);
}
} // namespace moe_b1::kernels
