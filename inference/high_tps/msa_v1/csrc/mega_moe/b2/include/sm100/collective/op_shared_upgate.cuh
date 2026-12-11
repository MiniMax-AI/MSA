#pragma once
#include "include/sm100/collective/expert_body.cuh"
namespace mega_moe_b2::kernels {
// 384 channels contain twelve complete groups of thirty-two, one per shared
// CTA: every MXFP8 scale group of the shared intermediate is CTA-local, so
// its UE8M0 amax is a single warp reduction with no cross-CTA exchange.
static_assert(kSharedChannels == 32 && I / 32 == kShared);
// The CTA bridge holds the gate/up exchange ([token][channel]) and then the
// activated values of all T tokens.
constexpr int kSharedBridgeActivated = T * kSharedChannels;
static_assert(kBridgeOffset + 2 * T * kSharedChannels * 4 <= kRingOffset);
__device__ inline void quantize_shared32(Context const &c, Args const &a, int row) {
  // Warp w quantizes tokens w and w + 8; lane j owns channel row + j.
  int const lane = c.tid & 31;
#pragma unroll
  for (int t = c.tid / 32; t < T; t += kConsumers / 32) {
    float const value = c.bridge[kSharedBridgeActivated + t * kSharedChannels + lane];
    shared_tc::quantize(value, a.shared_mid + size_t(t) * I, a.shared_mid_sf + size_t(t) * (I / 32),
                        row + lane);
  }
}

__device__ inline void op_shared_upgate(Context &c, Args const &a, int role) {
  // Producers acquire this invocation's input-pack flags before staging input and
  // scales. Each issuer acquires their completion-tracked FULL barrier below;
  // the epilogue joins both issuers before reading their accumulators.
  constexpr int pages = H / (128 * kSharedGuPagesPerSlot);
  static_assert(pages % (2 * kSharedGuRingSlots) == 0);
  static_assert(kSharedGuResumeItems % (2 * kSlots) == 0);
  int const row = (role - kRouted) * kSharedChannels;
  if ((c.tid < 32 || (c.tid >= 64 && c.tid < 96)) && down_elect_one()) {
    // Two elected issuer threads split the four independent K32-phase chains;
    // each chain stays within one thread so its same-accumulator MMA pairing
    // preserves its accumulation order.
    int const half = c.tid < 32 ? 0 : 2;
    Consumer issued = c.consumer;
    for (int cycle = 0; cycle < pages / kSharedGuRingSlots; ++cycle) {
#pragma unroll
      for (int slot = 0; slot < kSharedGuRingSlots; ++slot) {
        wait_bar(issued.ring.full + slot * 8, cycle & 1);
        // FULL needs both scale producers' completion-tracked commits and
        // every TMA byte. The after-fence orders that acquire before MMA.
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        uint8_t const *page = issued.ring.payload + slot * kSharedGuSlotBytes;
        uint32_t const empty = issued.ring.empty + slot * 8;
        if (!half)
          arrive_bar(empty, kConsumers - 2);
#pragma unroll
        for (int sub = 0; sub < kSharedGuPagesPerSlot; ++sub)
          issue_upgate_ready_page(page, c.tmem, slot * kSharedGuPagesPerSlot + sub, sub,
                                  cycle != 0 || slot != 0 || sub != 0, half);
        // TC completion from both issuers supplies the final empty credits, so
        // producers may refill only after every native MMA read has finished.
        shared_tc::commit(empty);
        ++issued.item;
      }
    }
    if (!half) {
      // The last slot's EMPTY flip needs both issuers' final commits, each of
      // which tracks completion of every prior MMA from its thread.
      uint32_t const last = issued.item - 1;
      wait_bar(issued.ring.empty + (last % kSharedGuRingSlots) * 8,
               (last / kSharedGuRingSlots) & 1);
    }
  }
  c.consumer.item = kSharedGuResumeItems;
  consumer_sync();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  // Accumulator lanes 0..31 hold the gate rows and 32..63 the up rows; lane
  // quarters 2..3 are unused rows of the M128 tile. Warp w reads lane quarter
  // w % 4 for tokens t0..t0+7, t0 = 8 * (w / 4).
  int const warp = c.tid >> 5, q = warp & 3, t0 = 8 * (warp >> 2);
  int const ch = c.tid & 31;
  bool const up = q == 1, active = q < 2;
  uint32_t const address = c.tmem + (uint32_t(q) << 21) + t0;
  // Sum the four K32-phase accumulator chains in FP32, in a fixed order.
  float p[4][8];
#pragma unroll
  for (int acc = 0; acc < 4; ++acc)
    shared_tc::load_acc8(address + upgate_acc_column(acc), p[acc]);
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
  float v[8];
#pragma unroll
  for (int i = 0; i < 8; ++i)
    v[i] = (p[0][i] + p[1][i]) + (p[2][i] + p[3][i]);
  // The gate warp keeps tokens t0..t0+3 and hands t0+4..t0+7 to the up warp,
  // which keeps t0+4..t0+7 and hands it t0..t0+3.
  int const keep = up ? 4 : 0, send = up ? 0 : 4;
  if (active) {
#pragma unroll
    for (int i = 0; i < 4; ++i)
      c.bridge[(t0 + send + i) * kSharedChannels + ch] = up ? v[i] : v[4 + i];
  }
  consumer_sync();
  if (active) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int const t = t0 + keep + i;
      float const own = up ? v[4 + i] : v[i], other = c.bridge[t * kSharedChannels + ch];
      // Keep gate/up exchange separate from activation output so outstanding
      // exchange reads never race this store.
      c.bridge[kSharedBridgeActivated + t * kSharedChannels + ch] =
          up ? shared_tc::activation(other, own) : shared_tc::activation(own, other);
    }
  }
  consumer_sync();
  quantize_shared32(c, a, row);
  asm volatile("fence.proxy.async.global;" ::: "memory");
  publish_local(c, a, kGuReady, role);
}
} // namespace mega_moe_b2::kernels
