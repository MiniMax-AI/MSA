#pragma once

#include "deprecated/moe_tp4_mega_v0/kernel/include/sm100_m3_decode_routed_expert_fc1_mainloop.hpp"

namespace cutlass::m3_decode::collective {

template <class Traits>
struct Sm100M3DecodeRoutedExpertFc1Epilogue : Sm100M3DecodeRoutedExpertFc1Mainloop<Traits> {
  using Base = Sm100M3DecodeRoutedExpertFc1Mainloop<Traits>;
  using Base::accumulator_full_barrier;
  using Base::bind_tmem_base;
  using Base::blocked_scale_offset;
  using Base::full_phase;
  using Base::kAccumulatorStages;
  using Base::kActivationScaleRows;
  using Base::kEpilogueBarrierId;
  using Base::kEpilogueThreads;
  using Base::kMidBytes;
  using Base::kMidScaleColumns;
  using Base::kRouteTileN;
  using Base::kTileM;
  using Base::kTileN;
  using Base::make_scale_tensors;
  using typename Base::ElementAccumulator;
  using typename Base::Nvfp4Quant;
  using typename Base::Params;
  using typename Base::SmemOverlay;
  using typename Base::Storage;
  using typename Base::TiledMma;
  CUTE_DEVICE static void copy_accumulator_to_smem(Storage &storage, SmemOverlay overlay,
                                                   uint32_t tmem_base, int epilogue_thread,
                                                   int tile_event) {
    int const accumulator_stage = tile_event % kAccumulatorStages;
    Sm100M3DecodeBarrier::wait(accumulator_full_barrier(storage, accumulator_stage),
                               full_phase<kAccumulatorStages>(tile_event));
    auto tensors = make_scale_tensors(overlay, 0, 0);
    bind_tmem_base(tensors, tmem_base, accumulator_stage);

    constexpr int kAccumulatorBitsPerRow = kTileN * cutlass::sizeof_bits<ElementAccumulator>::value;
    auto tmem_load =
        cute::TMEM::op_repeater<cute::SM100_TMEM_LOAD_32dp32b1x, kAccumulatorBitsPerRow>();
    auto tiled_copy = cute::make_tmem_copy(tmem_load, tensors.acc);
    auto bridge = cute::make_tensor(
        cute::make_smem_ptr(overlay.accumulator_bridge()),
        cute::make_layout(cute::make_shape(cute::Int<kTileM>{}, cute::Int<kTileN>{}),
                          cute::make_stride(cute::Int<1>{}, cute::Int<kTileM>{})));
    auto tiled_mma = TiledMma{};
    auto mma_slice = tiled_mma.get_slice(0);
    auto partitioned_bridge = mma_slice.partition_C(bridge);
    auto copy_slice = tiled_copy.get_slice(epilogue_thread);
    auto tmem_source = copy_slice.partition_S(tensors.acc);
    auto smem_destination = copy_slice.partition_D(partitioned_bridge);
    auto registers = cute::make_tensor<ElementAccumulator>(cute::shape(smem_destination));
    cute::copy(tiled_copy, tmem_source, registers);
    cutlass::arch::fence_view_async_tmem_load();
    cute::copy(registers, smem_destination);
  }

  CUTE_DEVICE static float subgroup_max_16(float value) {
    value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, 8, 16));
    value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, 4, 16));
    value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, 2, 16));
    return fmaxf(value, __shfl_xor_sync(0xffffffffu, value, 1, 16));
  }

  CUTE_DEVICE static void quantize_mid_tile(Params const &params, SmemOverlay overlay,
                                            int expert_slot, int expert_id, int m_tile,
                                            int thread_idx) {
    int const group = thread_idx / 16;
    int const lane = thread_idx % 16;
    int const scale_block = group % 4;
    auto const *offsets = static_cast<int32_t const *>(params.routed_expert_route_offsets_ptr);
    int const route_count = offsets[expert_slot + 1] - offsets[expert_slot];
    CUTLASS_PRAGMA_NO_UNROLL
    for (int route = group / 4; route < route_count; route += 2) {
      int const channel = scale_block * 16 + lane;
      float const *accumulator = overlay.accumulator_bridge();
      float gate = accumulator[channel + route * kTileM];
      float up = accumulator[channel + 64 + route * kTileM];
      float const alpha = static_cast<float const *>(params.routed_fc1_alpha_ptr)[expert_id];
      gate *= alpha;
      up *= alpha;
      constexpr float kLimit = 7.0f;
      constexpr float kNegativeAlphaLog2e = -1.702f * 1.4426950408889634f;
      gate = fminf(gate, kLimit);
      up = fminf(fmaxf(up, -kLimit), kLimit);
      float const value = (up + 1.0f) * gate *
                          Nvfp4Quant::reciprocal_approx(1.0f + exp2f(gate * kNegativeAlphaLog2e));
      float const absmax = subgroup_max_16(fabsf(value));
      float const scale_f32 = fminf(absmax * (1.0f / 6.0f), 448.0f);
      bool const force_unit_scale =
          static_cast<float const *>(params.routed_fc1_alpha_ptr)[127] < 0.0f;
      uint8_t const scale = Nvfp4Quant::float_to_e4m3(force_unit_scale ? 1.0f : scale_f32);
      float const scale_rt = Nvfp4Quant::e4m3_to_float(scale);
      float inverse_scale = Nvfp4Quant::reciprocal_approx(scale_rt);
      inverse_scale = fminf(inverse_scale, 3.4028234663852886e38f);
      if (!(scale_rt > 0.0f)) {
        inverse_scale = 0.0f;
      }
      float const quantized = value * inverse_scale;
      float const next = __shfl_down_sync(0xffffffffu, quantized, 1, 16);
      int const mid_row = expert_slot * kRouteTileN + route;
      int const output_channel = m_tile * 64 + channel;
      if ((lane & 1) == 0) {
        static_cast<uint8_t *>(params.routed_mid_ptr)[mid_row * kMidBytes + output_channel / 2] =
            Nvfp4Quant::pack_e2m1x2_canonical(quantized, next);
      }
      if (lane == 0) {
        int const scale_row = expert_slot * kActivationScaleRows + route;
        int const scale_column = output_channel / 16;
        static_cast<uint8_t *>(params.routed_mid_sf_ptr)[blocked_scale_offset(
            scale_row, scale_column, kMidScaleColumns)] = scale;
      }
    }
  }
};

} // namespace cutlass::m3_decode::collective
