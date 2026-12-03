#pragma once

#include "deprecated/common/kernel/include/sm100_m3_decode_storage.hpp"
#include "deprecated/moe_tp4_mega_v0/kernel/include/sm100_m3_decode_routed_expert_fc1_config.hpp"

namespace cutlass::m3_decode::collective {

template <class Traits>
struct Sm100M3DecodeRoutedExpertFc1RouteActivation : Sm100M3DecodeRoutedExpertFc1Config<Traits> {
  using Base = Sm100M3DecodeRoutedExpertFc1Config<Traits>;
  using Base::blocked_scale_offset;
  using Base::kActivationBytes;
  using Base::kActivationBytesPerCta;
  using Base::kActivationScaleColumns;
  using Base::kActivationScaleColumnsPerCta;
  using Base::kActiveExpertBound;
  using Base::kHiddenPerCta;
  using Base::kRouteCount;
  using Base::kTopK;
  using typename Base::Nvfp4Quant;
  using typename Base::Params;
  using typename Base::RouterConfig;
  using typename Base::RouterStorage;
  using typename Base::ScheduleStorage;
  using typename Base::SmemOverlay;
  using typename Base::Storage;
  template <bool PublishTaggedReady = false>
  CUTE_DEVICE static void build_schedule(Params const &params, ScheduleStorage &storage,
                                         int thread_idx, uint64_t *tagged_ready_address = nullptr,
                                         uint64_t generation_prefix = 0) {
    if (thread_idx >= cutlass::NumThreadsPerWarp) {
      return;
    }
    constexpr unsigned kWarpMask = 0xffffffffu;
    int const lane = thread_idx;
    auto const *topk_indices = static_cast<int32_t const *>(params.router_topk_idx_ptr);
    auto const *topk_weights = static_cast<float const *>(params.router_topk_weight_ptr);
    int logical_route_count = Traits::kMoeQueryTokens * kTopK;
    if constexpr (Traits::kKernelPath == Sm100M3DecodeKernelPath::kMonolithic &&
                  Traits::kMaskPaddedMoeRoutes) {
      logical_route_count = params.logical_q_len * kTopK;
    }
    int const first_valid_route = Traits::kMoeQueryTokens * kTopK - logical_route_count;
    bool const valid_route = lane >= first_valid_route && lane < Traits::kMoeQueryTokens * kTopK;
    int const route_expert = valid_route ? topk_indices[lane] : -1;
    float const route_scale = valid_route ? topk_weights[lane] : 0.0f;

    *reinterpret_cast<uint32_t *>(storage.expert_counts + lane * 4) = 0;
    CUTLASS_PRAGMA_UNROLL
    for (int index = 0; index < 4; ++index) {
      storage.expert_slots[lane * 4 + index] = -1;
    }
    storage.active_expert_ids[lane] = -1;
    storage.expert_route_offsets[lane] = 0;
    if (lane == 0) {
      storage.expert_route_offsets[kActiveExpertBound] = 0;
    }
    __syncwarp(kWarpMask);

    unsigned const peers = __match_any_sync(kWarpMask, route_expert);
    int const leader = __ffs(static_cast<int>(peers)) - 1;
    if (valid_route && lane == leader) {
      storage.expert_counts[route_expert] = static_cast<uint8_t>(__popc(peers));
    }
    __syncwarp(kWarpMask);

    uint32_t const packed_counts =
        *reinterpret_cast<uint32_t const *>(storage.expert_counts + lane * 4);
    int counts[4];
    int local_route_count = 0;
    int local_active_count = 0;
    CUTLASS_PRAGMA_UNROLL
    for (int index = 0; index < 4; ++index) {
      counts[index] = static_cast<int>((packed_counts >> (index * 8)) & 0xffu);
      local_route_count += counts[index];
      local_active_count += counts[index] != 0;
    }

    int route_prefix = local_route_count;
    int active_prefix = local_active_count;
    CUTLASS_PRAGMA_UNROLL
    for (int delta = 1; delta < cutlass::NumThreadsPerWarp; delta *= 2) {
      int const prior_routes = __shfl_up_sync(kWarpMask, route_prefix, delta);
      int const prior_active = __shfl_up_sync(kWarpMask, active_prefix, delta);
      if (lane >= delta) {
        route_prefix += prior_routes;
        active_prefix += prior_active;
      }
    }
    int route_cursor = route_prefix - local_route_count;
    int active_cursor = active_prefix - local_active_count;
    CUTLASS_PRAGMA_UNROLL
    for (int index = 0; index < 4; ++index) {
      int const expert = lane * 4 + index;
      if (counts[index] != 0) {
        storage.expert_slots[expert] = active_cursor;
        storage.active_expert_ids[active_cursor] = expert;
        storage.expert_route_offsets[active_cursor] = route_cursor;
        route_cursor += counts[index];
        ++active_cursor;
      }
    }
    int const active_count = __shfl_sync(kWarpMask, active_prefix, cutlass::NumThreadsPerWarp - 1);
    if (lane == 0) {
      storage.expert_route_offsets[active_count] = logical_route_count;
      *static_cast<int32_t *>(params.routed_route_count_ptr) = logical_route_count;
    }
    __syncwarp(kWarpMask);

    unsigned const prior_lane_mask = (1u << lane) - 1u;
    int const local_route = __popc(peers & prior_lane_mask);
    int const slot = valid_route ? storage.expert_slots[route_expert] : 0;
    int const destination = storage.expert_route_offsets[slot] + local_route;
    int const token = lane / kTopK;
    int const topk = lane - token * kTopK;
    static_cast<int32_t *>(params.routed_active_expert_ids_ptr)[lane] =
        storage.active_expert_ids[lane];
    static_cast<int32_t *>(params.routed_expert_route_offsets_ptr)[lane] =
        storage.expert_route_offsets[lane];
    if (lane == 0) {
      static_cast<int32_t *>(params.routed_expert_route_offsets_ptr)[kActiveExpertBound] =
          storage.expert_route_offsets[kActiveExpertBound];
    }
    if (valid_route) {
      static_cast<int32_t *>(params.routed_route_token_ids_ptr)[destination] = token;
      static_cast<int32_t *>(params.routed_route_topk_ids_ptr)[destination] = topk;
      static_cast<int32_t *>(params.routed_route_expert_ids_ptr)[destination] = route_expert;
      static_cast<int32_t *>(params.routed_route_active_slots_ptr)[destination] = slot;
      // Preserve the BF16 Router weight handoff before FC2 accumulation.
      static_cast<float *>(params.routed_route_scales_ptr)[destination] =
          __bfloat162float(__float2bfloat16_rn(route_scale));
    }
    // Publish only after every route field consumed by K1 or K2 is visible.
    __syncwarp(kWarpMask);
    if (lane == 0) {
      store_schedule_release(static_cast<uint32_t *>(params.routed_active_expert_count_ptr),
                             static_cast<uint32_t>(active_count));
      if constexpr (PublishTaggedReady) {
        store_schedule_release(tagged_ready_address,
                               generation_prefix | static_cast<uint64_t>(active_count + 1));
      }
    }
  }

  CUTE_DEVICE static void quantize_activation_slice(Params const &params,
                                                    RouterStorage const &router_storage,
                                                    int thread_idx) {
    if (thread_idx >= kActivationScaleColumnsPerCta) {
      return;
    }
    int const cta = m3_decode_logical_block_idx();
    int const token = cta / 8;
    int const rank = cta % 8;
    int const local_hidden = thread_idx * 16;
    int const global_hidden = rank * kHiddenPerCta + local_hidden;
    auto const *residual = reinterpret_cast<__nv_bfloat16 const *>(
        reinterpret_cast<uint8_t const *>(&router_storage) + RouterConfig::kResidualHandoffOffset);
    auto const *gamma = static_cast<__nv_bfloat16 const *>(params.rms_weight_ptr);

    float values[16];
    float absmax = 0.0f;
    CUTLASS_PRAGMA_UNROLL
    for (int index = 0; index < 16; ++index) {
      float const value = __bfloat162float(residual[local_hidden + index]) *
                          router_storage.norm_scale *
                          (1.0f + __bfloat162float(gamma[global_hidden + index]));
      values[index] = value;
      absmax = fmaxf(absmax, fabsf(value));
    }
    float const scale_f32 = fminf(absmax * (1.0f / 6.0f), 448.0f);
    uint8_t const scale = Nvfp4Quant::float_to_e4m3(scale_f32);
    float const scale_rt = Nvfp4Quant::e4m3_to_float(scale);
    float inverse_scale = Nvfp4Quant::reciprocal_approx(scale_rt);
    inverse_scale = fminf(inverse_scale, 3.4028234663852886e38f);
    if (!(scale_rt > 0.0f)) {
      inverse_scale = 0.0f;
    }

    uint64_t packed;
    auto *packed_bytes = reinterpret_cast<uint8_t *>(&packed);
    CUTLASS_PRAGMA_UNROLL
    for (int index = 0; index < 8; ++index) {
      packed_bytes[index] = Nvfp4Quant::pack_e2m1x2_canonical(
          values[index * 2] * inverse_scale, values[index * 2 + 1] * inverse_scale);
    }

    auto *activation = static_cast<uint8_t *>(params.routed_activation_ptr);
    auto *activation_sf = static_cast<uint8_t *>(params.routed_activation_sf_ptr);
    int const payload_offset =
        token * kActivationBytes + rank * kActivationBytesPerCta + thread_idx * 8;
    *reinterpret_cast<uint64_t *>(activation + payload_offset) = packed;

    int const scale_column = rank * kActivationScaleColumnsPerCta + thread_idx;
    activation_sf[token * kActivationScaleColumns + scale_column] = scale;
  }

  CUTE_DEVICE static SmemOverlay smem_overlay(Storage &storage) { return SmemOverlay{&storage}; }

  CUTE_DEVICE static uint32_t load_schedule_acquire(uint32_t const *address) {
    uint32_t value;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(value) : "l"(address) : "memory");
    return value;
  }

  CUTE_DEVICE static void store_schedule_release(uint32_t *address, uint32_t value) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" : : "l"(address), "r"(value) : "memory");
  }

  CUTE_DEVICE static void store_schedule_release(uint64_t *address, uint64_t value) {
    asm volatile("st.release.gpu.global.u64 [%0], %1;" : : "l"(address), "l"(value) : "memory");
  }
};

} // namespace cutlass::m3_decode::collective
