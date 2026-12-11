#pragma once
#include "include/sm100/collective/op_router_pack.cuh"
#include "include/sm100/collective/shared_down_tile.cuh"

namespace mega_moe_b1::kernels {
// The shared expert's weights and weight-scale codes depend on no stage of
// this invocation. Their L2 warm-up is spread over the router-job CTAs, each
// issuing its share after its own router pages have landed; the shared CTAs'
// demand loads later read the same public bytes.
__device__ inline void shared_warmup(KernelArgs const &k, int first, int stride) {
  constexpr int kGroups = H / (128 * kSharedGuPagesPerSlot);
  constexpr int kFc1Items = kShared * kGroups;
  constexpr int kScaleItems = kShared * 3, kFc2Items = kShared * kSharedTiles;
  constexpr uint32_t kFc1ScaleBytes = kSharedChannels * (H / 32);
  constexpr uint32_t kFc2ScaleBytes = kSharedRows * (I / 32);
  static_assert(kFc1ScaleBytes % 16 == 0 && kFc2ScaleBytes % 16 == 0);
  for (int i = first; i < kFc1Items + kScaleItems + kFc2Items; i += stride) {
    if (i < kFc1Items) {
      prefetch_shared16_pair(&k.maps.map[SharedFc1Value], i / kGroups,
                             (i % kGroups) * kSharedGuPagesPerSlot);
    } else if (i < kFc1Items + kScaleItems) {
      int const id = (i - kFc1Items) / 3, part = (i - kFc1Items) % 3;
      if (part == 0)
        prefetch_l2_bulk(k.a.shared_fc1_sf + size_t(id) * kFc1ScaleBytes, kFc1ScaleBytes);
      else if (part == 1)
        prefetch_l2_bulk(k.a.shared_fc1_sf + size_t(I) * (H / 32) + size_t(id) * kFc1ScaleBytes,
                         kFc1ScaleBytes);
      else
        prefetch_l2_bulk(k.a.shared_fc2_sf + size_t(id) * kFc2ScaleBytes, kFc2ScaleBytes);
    } else {
      int const j = i - kFc1Items - kScaleItems;
      prefetch_down_full(&k.maps.map[SharedFc2Value],
                         (j / kSharedTiles) * kSharedRows + (j % kSharedTiles) * 128);
    }
  }
}
// Router job (owner group only): 4 experts x 8 tokens over one K512 split, full
// FP32 FMA products and FP32 accumulation of the exact BF16 token values. Warp w owns
// the K64 slice [64w, 64w+64) of the split (warps 0-3 page 0, 4-7 page 1);
// lane (h = lane/16, e = (lane/4)%4, kq = lane%4) owns expert e (page row e)
// for tokens 4h..4h+3 at K positions kq + 4j. The fixed reduction order is:
// sequential j per lane, the kq pair tree within the warp, then the eight
// warp partials in warp order.
//
// The job depends on no stage of this invocation except the generation tag of
// its records, so its consumer warps run it ahead of the CTA startup join:
// every record-storing thread takes the same relaxed completion-word snapshot
// as the preamble (ready + 1) itself, and the FP32 compute starts as soon as
// the pages land.
__device__ inline void op_router_prejoin(uint8_t *smem, KernelArgs const &k, int job, int tid) {
  Args const &a = k.a;
  uint32_t const epoch = tid < 128 ? load_relaxed_gpu(a.ready[a.rank]) + 1u : 0u;
  // Producer warp 0 has initialized both page barriers and the retire barrier.
  asm volatile("bar.sync 10, 288;" ::: "memory");
  int const warp = tid / 32, lane = tid & 31, kq = lane & 3;
  int const e4 = (lane / 4) % kRouterJobExperts, half = lane / 16;
  static_assert(kRouterJobExperts == 4);
  int const stage = warp / 4, kbase = (warp & 3) * 64;
  wait_bar(smem_address(smem + kRouterBar) + stage * 8, 0);
  uint8_t const *const page = smem + kRingOffset + stage * kSlotBytes;
  // K position kbase + kq + 4j of expert e4 is word kbase + kq + 4j of its
  // padded page row e4.
  uint8_t const *const wbase = page + e4 * (kFusedRouterStride * 4) + (kbase + kq) * 4;
  uint8_t const *const xv = page + (half ? kFusedRouterXHi : kFusedRouterXLo) + (kbase + kq) * 16;
  // acc[p]: expert e4, token pair (4h + 2p, 4h + 2p + 1).
  uint64_t acc[2] = {};
#pragma unroll 4
  for (int j = 0; j < 16; ++j) {
    uint32_t const b0 = *reinterpret_cast<uint32_t const *>(wbase + j * 16);
    uint64_t const wa = uint64_t(b0) | (uint64_t(b0) << 32);
    uint4 const v = *reinterpret_cast<uint4 const *>(xv + j * 64);
    uint64_t const x[2] = {uint64_t(v.x) | (uint64_t(v.y) << 32),
                           uint64_t(v.z) | (uint64_t(v.w) << 32)};
#pragma unroll
    for (int p = 0; p < 2; ++p)
      asm("fma.rn.f32x2 %0,%1,%2,%0;" : "+l"(acc[p]) : "l"(wa), "l"(x[p]));
  }
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int d = 1; d <= 2; d <<= 1) {
      uint32_t const lo = __shfl_xor_sync(0xffffffffu, uint32_t(acc[i]), d);
      uint32_t const hi = __shfl_xor_sync(0xffffffffu, uint32_t(acc[i] >> 32), d);
      uint64_t const other = uint64_t(lo) | (uint64_t(hi) << 32);
      asm("add.rn.f32x2 %0,%0,%1;" : "+l"(acc[i]) : "l"(other));
    }
  }
  // Warp partials [warp][expert][token], then a fixed warp-order sum.
  float *const partials = reinterpret_cast<float *>(smem + kRingOffset + kFusedRouterPartials);
  if (kq == 0)
    *reinterpret_cast<uint4 *>(partials + warp * 128 + e4 * 8 + 4 * half) = make_uint4(
        uint32_t(acc[0]), uint32_t(acc[0] >> 32), uint32_t(acc[1]), uint32_t(acc[1] >> 32));
  consumer_sync();
  if (tid < 128) {
    // Each of the four warps forms all 32 of the job's logits (lane: expert
    // e, token t) in the fixed warp order; warp w pushes them to ranks 2w and
    // 2w + 1.
    int const e = lane % kRouterJobExperts, t = lane / kRouterJobExperts;
    float logit = partials[e * 8 + t];
#pragma unroll
    for (int w = 1; w < 8; ++w)
      logit += partials[w * 128 + e * 8 + t];
    size_t const index =
        size_t(job % kRouterSplits) * T * E + t * E + router_job_expert(a, job / kRouterSplits) + e;
#pragma unroll
    for (int d = 0; d < 2; ++d)
      router_remote_store(router_remote(a, 2 * (tid / 32) + d, epoch) + index,
                          __float_as_uint(logit), epoch);
  }
  // Every consumer has finished reading the entry-staged pages; release
  // them to this CTA's FC1 producer, which overlays them.
  consumer_sync();
  if (tid == 0)
    arrive_bar(smem_address(smem + kRouterRetired));
}

} // namespace mega_moe_b1::kernels
