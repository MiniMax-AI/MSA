#pragma once
#include "include/sm100/collective/op_router_pack.cuh"
#include "include/sm100/collective/shared_down_tile.cuh"

namespace mega_moe_b2::kernels {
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
// Router job chain: one expert x one token pair of the request over all of K,
// full FP32 FMA products and FP32 accumulation of the exact BF16 token values,
// in the fixed order of the twelve-split form: chain (split s, K64 slice w,
// kq) accumulates K positions 512s + 64w + kq + 4i (i = 0..15) sequentially
// from zero; the four kq chains of a slice join as (kq0 + kq1) + (kq2 + kq3).
// Thread t of the CTA (all twelve warps) computes chain t (slice t / 4); the
// four lanes of a slice are adjacent, so the kq pair tree is a shuffle tree,
// and a warp's eight slices lie in one K1536 chunk. Lane group g = lane / 4
// runs its chain g steps late (step n adds K position i = n - g), so the
// eight slices of a warp read distinct shared memory banks of the dense
// operands; every chain still adds i = 0..15 in order.
__device__ inline void router_chains(uint8_t *smem, int tid) {
  static_assert(kRouterSlices * 4 == kThreads);
  int const slice = tid >> 2, kq = tid & 3, skew = (tid >> 2) & 7;
  wait_bar(router_chunk_bar(smem, slice / (kRouterChunkK / 64)), 0);
  float const *const weight = reinterpret_cast<float const *>(smem + kRouterW);
  uint16_t const *const x0 = reinterpret_cast<uint16_t const *>(smem + kRouterX);
  uint16_t const *const x1 = x0 + H;
  int const base = slice * 64 + kq;
  uint64_t acc = 0;
#pragma unroll
  for (int n = 0; n < 16 + 7; ++n) {
    int const i = (n - skew) & 15;
    uint32_t const active = uint32_t(n - skew) < 16u ? 1u : 0u;
    uint32_t const b0 = __float_as_uint(weight[base + 4 * i]);
    uint64_t const wa = uint64_t(b0) | (uint64_t(b0) << 32);
    uint64_t const x = uint64_t(uint32_t(x0[base + 4 * i]) << 16) |
                       (uint64_t(uint32_t(x1[base + 4 * i]) << 16) << 32);
    asm("{ .reg .pred p; setp.ne.u32 p,%3,0; @p fma.rn.f32x2 %0,%1,%2,%0; }"
        : "+l"(acc)
        : "l"(wa), "l"(x), "r"(active));
  }
#pragma unroll
  for (int d = 1; d <= 2; d <<= 1) {
    uint32_t const lo = __shfl_xor_sync(0xffffffffu, uint32_t(acc), d);
    uint32_t const hi = __shfl_xor_sync(0xffffffffu, uint32_t(acc >> 32), d);
    uint64_t const other = uint64_t(lo) | (uint64_t(hi) << 32);
    asm("add.rn.f32x2 %0,%0,%1;" : "+l"(acc) : "l"(other));
  }
  if (kq == 0)
    reinterpret_cast<uint64_t *>(smem + kRouterPartials)[slice] = acc;
}
// Router job reduction: a split's eight slice partials add in slice order;
// the logit is the split sums added in split order from zero.
//
// The job depends on no stage of this invocation except the generation tag of
// its records, so its warps run it ahead of the CTA startup join: the
// record-storing warp takes the same relaxed completion-word snapshot as the
// preamble (ready + 1) itself, and the FP32 compute starts as soon as the
// operands land.
__device__ inline void op_router_prejoin(uint8_t *smem, KernelArgs const &k, int job, int tid) {
  Args const &a = k.a;
  // Consumer warp 4 pushes the job's record: the FC1 epilogue warps 0-3 then
  // hold no outstanding NVLink store when their input-quantization proxy
  // fence (a CTA membar in SASS) executes.
  bool const pusher = tid >= 128 && tid < 160;
  uint32_t const epoch = pusher ? load_relaxed_gpu(a.ready[a.rank]) + 1u : 0u;
  // Producer warp 0 has initialized the operand and retire barriers.
  asm volatile("bar.sync 10, 288;" ::: "memory");
  router_chains(smem, tid);
  uint64_t *const partials = reinterpret_cast<uint64_t *>(smem + kRouterPartials);
  // Every chain of all twelve warps (and every read of the staged operands)
  // is complete.
  asm volatile("bar.sync 11, 384;" ::: "memory");
  if (pusher) {
    // Lanes 0..23: split s = lane / 2's sum for token lane % 2 in slice
    // order; then every lane adds the twelve split sums of token lane % 2 in
    // split order from zero.
    int const lane = tid - 128;
    float const *const p = reinterpret_cast<float const *>(partials);
    float split_sum = 0.f;
    if (lane < 2 * kRouterSplits) {
      int const s = lane >> 1, t = lane & 1;
      split_sum = p[(8 * s) * 2 + t];
#pragma unroll
      for (int w = 1; w < 8; ++w)
        split_sum += p[(8 * s + w) * 2 + t];
    }
    float logit = 0.f;
#pragma unroll
    for (int s = 0; s < kRouterSplits; ++s)
      logit += __shfl_sync(0xffffffffu, split_sum, 2 * s + (lane & 1));
    uint32_t const l0 = __float_as_uint(__shfl_sync(0xffffffffu, logit, 0));
    uint32_t const l1 = __float_as_uint(__shfl_sync(0xffffffffu, logit, 1));
    // Every read of the staged operands and partials is complete: release
    // them to this CTA's FC1 producer, which overlays them.
    __syncwarp();
    if (lane == 0)
      arrive_bar(smem_address(smem + kRouterRetired));
    if (lane < WORLD)
      combine_st_rec(router_record(a, lane, epoch, group_of(a) * (Q / 2) + (job & 3),
                                   router_job_expert(a, job)),
                     l0, l1, epoch, epoch);
  }
}

} // namespace mega_moe_b2::kernels
